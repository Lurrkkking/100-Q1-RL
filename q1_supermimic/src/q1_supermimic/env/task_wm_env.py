"""Differentiable TaskWorldModelEnv for Q1 Velocity Tracking (+ optional online AMP).

Completely decoupled from MotionLoader, motion_time, motion anchor, ReturnSampler,
and latent BC. Uses the exact same ``compute_q1_task_reward`` and
``extract_q1_amp_features`` as the real ``Q1VelocityEnv``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.utils.forward_kinematics import ForwardKinematics
from supermimic.models import Dynamics
from supermimic.replay_buffer import ReplayBuffer
from supermimic.representations import GenCoordRepresentation
from tensordict import TensorDict

from q1_supermimic.amp.amp_features import extract_q1_amp_features
from q1_supermimic.env.task_reward import (
    Q1TaskRewardCfg,
    compute_phase_clock,
    compute_q1_fk_bodies,
    compute_q1_soft_termination,
    compute_q1_task_reward,
)

if TYPE_CHECKING:
    from q1_supermimic.algo.q1_models import FastLatentDynamics
    from q1_supermimic.amp.amp_module import AMPModule


class TaskWorldModelEnv:
    """Differentiable world-model rollout environment for Q1 velocity tracking.

    Supports both:
      - Fleet V1/V2 fixed-context rollouts (``latent_dynamics=None``), and
      - Fleet V3 Slow-Fast rollouts (``latent_dynamics`` provided): ``z_slow`` stays fixed
        over the imagined rollout while ``z_fast`` is recursively predicted by
        ``latent_dynamics(rep_t, a_t, z_slow, z_fast_t)`` at the EXACT same timestep as
        ``dynamics(rep_t, a_t, aux_t, concat(z_slow, z_fast_t))``, preserving the complete
        differentiable BPTT gradient graph through both transitions.
    """

    def __init__(
        self,
        dynamics: Dynamics,
        representation: GenCoordRepresentation,
        fk: ForwardKinematics,
        default_joint_pos: torch.Tensor,
        soft_joint_pos_limits: torch.Tensor,
        posture_weights: torch.Tensor,
        reward_cfg: Q1TaskRewardCfg,
        history_length: int,
        amp_module: AMPModule | None = None,
        use_phase_clock_obs: bool = False,
        actor_uses_context: bool = False,
        latent_dynamics: FastLatentDynamics | None = None,
    ) -> None:
        self.dynamics = dynamics
        self.latent_dynamics = latent_dynamics
        self.representation = representation
        self.fk = fk
        self.default_joint_pos = default_joint_pos
        self.soft_joint_pos_limits = soft_joint_pos_limits
        self.posture_weights = posture_weights
        self.reward_cfg = reward_cfg
        self.history_length = history_length
        self.amp_module = amp_module
        self.use_phase_clock_obs = bool(use_phase_clock_obs)
        self.actor_uses_context = bool(actor_uses_context)
        self.dt = representation.dt
        self.z_slow: torch.Tensor | None = None
        self.z_fast: torch.Tensor | None = None

        # Analytically calibrated per-step reward upper bound (task + optional AMP)
        self.max_task_step_reward = reward_cfg.max_step_reward(self.dt)
        self.max_amp_step_reward = (
            self.dt * amp_module.cfg.max_amp_rate()
            if (amp_module is not None and amp_module.cfg.enabled)
            else 0.0
        )
        self.max_step_reward = self.max_task_step_reward + self.max_amp_step_reward

    @property
    def amp_enabled(self) -> bool:
        return self.amp_module is not None and self.amp_module.cfg.enabled

    @property
    def slow_fast_enabled(self) -> bool:
        return self.latent_dynamics is not None

    def reset(self, batch: TensorDict) -> TensorDict:
        """Reset imagination state, command, context, and proprio history from replay batch."""
        full_states = batch["state"]
        self.aux_state = self.representation.extract_aux_state(full_states).detach()
        self.rep_state = self.representation.represent(full_states).detach()
        self.joint_state = self.representation.joint_state(self.rep_state)
        self.last_actions = batch["prev_action"].detach()
        if self.latent_dynamics is not None:
            self.z_slow = batch["z_slow"].detach()
            self.z_fast = batch["z_fast"].detach()
            self.sim_ctx = torch.cat([self.z_slow, self.z_fast], dim=-1)
        else:
            self.z_slow = None
            self.z_fast = None
            self.sim_ctx = batch["sim_ctx"].detach()
        self.commands = batch["command"].detach()
        if "gait_phase" in batch.keys():
            self.gait_phase = batch["gait_phase"].detach()
        else:
            self.gait_phase = torch.zeros(full_states.shape[0], device=full_states.device)

        if self.amp_enabled:
            self._prev_amp_feat = extract_q1_amp_features(
                self.aux_state, self.rep_state, self.fk, self.default_joint_pos
            ).detach()
        else:
            self._prev_amp_feat = None

        if self.history_length > 1:
            self._past_sensors = self._warmstart_past_sensors(batch)
        self._latest_sensor = self._synth_sensor()
        return self.get_observations()

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance one differentiable imagined step.

        Returns ``(next_obs, total_reward, term_prob, task_reward, amp_reward)``.
        """
        if self.latent_dynamics is not None:
            assert self.z_slow is not None and self.z_fast is not None
            rep_curr = self.rep_state
            aux_curr = self.aux_state
            z_fast_curr = self.z_fast
            ctx_curr = torch.cat([self.z_slow, z_fast_curr], dim=-1)
            # Both transitions MUST consume the exact same timestep (rep_curr, actions, z_slow, z_fast_curr)
            next_aux, next_rep = self.dynamics(rep_curr, actions, aux_curr, ctx_curr)
            next_z_fast = self.latent_dynamics(rep_curr, actions, self.z_slow, z_fast_curr)
            self.aux_state = next_aux
            self.rep_state = next_rep
            # Preserve complete BPTT gradient path (NEVER detach predicted z_fast!)
            self.z_fast = next_z_fast
            self.sim_ctx = torch.cat([self.z_slow, self.z_fast], dim=-1)
        else:
            self.aux_state, self.rep_state = self.dynamics(
                self.rep_state, actions, self.aux_state, self.sim_ctx
            )
        self.joint_state = self.representation.joint_state(self.rep_state)

        # Single differentiable FK pass shared by task reward and AMP features
        body_kin = compute_q1_fk_bodies(self.aux_state, self.rep_state, self.fk)
        if self.reward_cfg.use_gait_phase_reward or self.use_phase_clock_obs:
            self.gait_phase = (self.gait_phase + self.reward_cfg.gait_freq * self.dt) % 1.0

        term_prob = compute_q1_soft_termination(self.rep_state, self.reward_cfg)
        task_reward, _ = compute_q1_task_reward(
            aux_state=self.aux_state,
            rep_state=self.rep_state,
            action=actions,
            last_action=self.last_actions,
            cmd=self.commands,
            fk=self.fk,
            default_joint_pos=self.default_joint_pos,
            soft_joint_pos_limits=self.soft_joint_pos_limits,
            posture_weights=self.posture_weights,
            cfg=self.reward_cfg,
            dt=self.dt,
            body_kinematics=body_kin,
            gait_phase=self.gait_phase if self.reward_cfg.use_gait_phase_reward else None,
        )

        if self.amp_enabled:
            assert self.amp_module is not None and self._prev_amp_feat is not None
            curr_amp_feat = extract_q1_amp_features(
                self.aux_state,
                self.rep_state,
                self.fk,
                self.default_joint_pos,
                body_kinematics=body_kin,
            )
            amp_reward = self.amp_module.compute_reward(
                self._prev_amp_feat, curr_amp_feat, self.commands, self.dt
            )
            self._prev_amp_feat = curr_amp_feat
            total_reward = task_reward + amp_reward
        else:
            amp_reward = torch.zeros_like(task_reward)
            total_reward = task_reward

        self.last_actions = actions

        if self.history_length > 1:
            self._past_sensors = torch.cat(
                [self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1
            )
        self._latest_sensor = self._synth_sensor()

        return self.get_observations(), total_reward, term_prob, task_reward, amp_reward

    def _synth_sensor(self) -> torch.Tensor:
        return self.representation.compute_actor_sensor(
            self.rep_state,
            self.sim_ctx,
            aux_state=self.aux_state,
            joint_state=self.joint_state,
            last_action=self.last_actions,
            noisy=True,
        )

    def get_observations(self) -> TensorDict:
        history = self._latest_sensor.unsqueeze(1)
        if self.history_length > 1:
            history = torch.cat([self._past_sensors, history], dim=1)
        if self.use_phase_clock_obs:
            phase_clock = compute_phase_clock(self.gait_phase, self.commands)
            critic = torch.cat([self.rep_state, self.commands, phase_clock, self.sim_ctx], dim=-1)
            fields = {"history": history, "command": self.commands, "phase_clock": phase_clock, "critic": critic}
        else:
            critic = torch.cat([self.rep_state, self.commands, self.sim_ctx], dim=-1)
            fields = {"history": history, "command": self.commands, "critic": critic}
        if self.actor_uses_context:
            fields["context"] = self.sim_ctx
        return TensorDict(
            fields,
            batch_size=[history.shape[0]],
            device=history.device,
        )

    def _warmstart_past_sensors(self, batch: TensorDict) -> torch.Tensor:
        noisy = self.representation.add_proprio_noise(batch["sensor_window"][:, :-1])
        pad = batch["pad_mask"][:, :-1]
        first_real = (~pad).int().argmax(dim=1)
        shared = noisy[torch.arange(len(noisy), device=noisy.device), first_real]
        return torch.where(pad.unsqueeze(-1), shared.unsqueeze(1), noisy)


def sample_task_start(
    buffer: ReplayBuffer, history_length: int, batch_size: int
) -> TensorDict:
    """Sample imagination start states from ReplayBuffer with causal proprio history."""
    if history_length == 1:
        return buffer.sample(1, batch_size).squeeze(1)
    window, padded = buffer.sample_causal(history_length, batch_size)
    return window[:, -1].set("sensor_window", window["actor_obs"]).set("pad_mask", padded)
