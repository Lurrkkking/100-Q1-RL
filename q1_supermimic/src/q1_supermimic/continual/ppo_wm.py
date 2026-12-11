"""PPO-WM (rsl_rl PPO on frozen TaskWorldModelEnv) & Critic-Stabilized BPTT+Critic.

Strictly isolated continual-learning policy-optimization module for controlled
mechanism comparison against existing SuperMimic BPTT (`train_anchored_bptt`).

Design & Contract Guarantees:
  1. Reuses `rsl_rl.algorithms.PPO`, `rsl_rl.storage.RolloutStorage`, and
     `rsl_rl.modules.distribution.GaussianDistribution` directly (matching the
     historical upstream SuperMimic `PpoRunner` lineage dropped in commit `deaf759`),
     while fixing its critical soft-done `.byte()` truncation and post-fall OOD bugs.
  2. `StochasticQ1ActorWrapper` wraps the exact pretrained `Q1TaskActor` (bit-identical
     deterministic output `action_bound * tanh(raw / action_bound)`) and adds ONLY a
     diagonal log-std Gaussian head. Actor `obs_normalizer` & `cmd_normalizer` remain
     strictly frozen (no-op `update_normalization`) matching `train_anchored_bptt`.
  3. Action sampling / clipping / log_prob contract:
       - Policy outputs `a_raw ~ N(mu(s), diag(std^2))` where `mu(s) = Q1TaskActor(s)`.
       - `RolloutStorage` stores `a_raw`, and `log_prob(a_raw)` / `KL` / `entropy` are
         computed strictly on `a_raw` (exact unbiased policy density).
       - `TaskWorldModelPPOAdapter.step(a_raw)` deterministically clips
         `a_env = clamp(a_raw, -action_bound, action_bound)` before stepping the WM,
         and records `clip_frac` telemetry.
  4. Termination & Bootstrap contract:
       - Uses exact `compute_q1_hard_termination(rep_state, reward_cfg)` + finite/bound
         divergence guard as `uint8` `dones` (0/1) — NEVER truncating continuous soft
         probabilities into `.byte()`.
       - Fallen env slots (`dones == 1`) receive zero future value bootstrap in GAE
         (`next_is_not_terminal = 0`) and are IMMEDIATELY partial-reset in-place from
         their assigned replay stratum (preserving exact 25% SIM_GT / 25% SIM_RTS /
         50% New mix and preventing post-fall OOD WM hallucination).
       - Surviving env slots at horizon end (`step = H-1, dones == 0`) are cleanly
         bootstrapped by `critic(last_obs)` inside `rsl_rl` `compute_returns` with
         optional `v_max` return clamping.
  5. Strict gradient & weight isolation:
       - `dynamics`, `latent_dynamics`, `history_encoder`, `fast_encoder`, `rep`,
         `amp_module.discriminator`, and `ref_bundle` are strictly frozen (`eval()` +
         `requires_grad_(False)`).
       - PPO-WM runs the entire imagined rollout inside `torch.no_grad()`, so zero
         gradients EVER pass through the world model.
  6. Zero target-load GT leakage: only conventional SIM replay + Real-Style estimated
     pool (`sim_comp` or `sim_rts`) ever enter training start states or anchoring.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rsl_rl.algorithms import PPO
from rsl_rl.modules.distribution import GaussianDistribution
from rsl_rl.storage import RolloutStorage
from supermimic.learners.policy_learner import gae_returns
from tensordict import TensorDict

from q1_supermimic.algo.q1_learners import _build_q1_optimizers, _optimize_step, add_encoder_sensor_noise
from q1_supermimic.algo.q1_models import Q1TaskActor, build_q1_critic
from q1_supermimic.algo.symmetry import (
    mirror_q1_actor_obs,
    mirror_q1_command,
    mirror_q1_dof,
    mirror_q1_enc_frame,
    mirror_q1_rep_state,
)
from q1_supermimic.continual.pool import (
    STEP_CONVENTION_PRE,
    ExperiencePool,
    sample_bptt_starts,
)
from q1_supermimic.continual.realstyle_sim import (
    RealStyleQ1Stepper,
    RealStyleSimCfg,
    build_realstyle_mjmodel,
    make_realstyle_eval_schedule,
)
from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.env.task_reward import (
    compute_q1_hard_termination,
    compute_q1_task_reward,
)
from q1_supermimic.env.task_wm_env import TaskWorldModelEnv


# ---------------------------------------------------------------------------
# 1. rsl_rl-compatible Stochastic Actor & Critic Wrappers
# ---------------------------------------------------------------------------
class StochasticQ1ActorWrapper(nn.Module):
    """Wraps a pretrained `Q1TaskActor` with an `rsl_rl` GaussianDistribution interface.

    - Deterministic forward (`stochastic_output=False`) is 100% bit-identical to `Q1TaskActor`.
    - Keeps `obs_normalizer` and `cmd_normalizer` frozen in `eval()` mode at all times.
    """

    is_recurrent: bool = False

    def __init__(
        self,
        base_actor: Q1TaskActor,
        *,
        init_std: float = 0.12,
        std_range: tuple[float, float] = (0.03, 0.40),
        std_type: str = "log",
        learn_std: bool = True,
    ) -> None:
        super().__init__()
        self.base_actor = base_actor
        self.action_dim = int(base_actor.action_dim)
        self.action_bound = float(base_actor.action_bound)
        self.distribution = GaussianDistribution(
            output_dim=self.action_dim,
            init_std=float(init_std),
            std_range=std_range,
            std_type=std_type,
            learn_std=learn_std,
        )
        # Keep pretrained normalizers permanently frozen (matching train_anchored_bptt)
        self.base_actor.obs_normalizer.eval()
        self.base_actor.cmd_normalizer.eval()
        for p in self.base_actor.obs_normalizer.parameters():
            p.requires_grad_(False)
        for p in self.base_actor.cmd_normalizer.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True) -> "StochasticQ1ActorWrapper":
        super().train(mode)
        # Always keep normalizer buffers frozen even during training
        self.base_actor.obs_normalizer.eval()
        self.base_actor.cmd_normalizer.eval()
        return self

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: Any = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        del masks, hidden_state
        mean = self.base_actor(obs).float()
        if stochastic_output:
            self.distribution.update(mean)
            return self.distribution.sample()
        return mean

    def deterministic_mean(self, obs: TensorDict) -> torch.Tensor:
        return self.base_actor(obs).float()

    def reset(self, dones: torch.Tensor | None = None, hidden_state: Any = None) -> None:
        del dones, hidden_state

    def get_hidden_state(self) -> Any:
        return None

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        del dones

    @property
    def output_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def output_std(self) -> torch.Tensor:
        return self.distribution.std

    @property
    def output_entropy(self) -> torch.Tensor:
        return self.distribution.entropy

    @property
    def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
        return self.distribution.params

    def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(outputs)

    def get_kl_divergence(
        self,
        old_params: tuple[torch.Tensor, ...],
        new_params: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        return self.distribution.kl_divergence(old_params, new_params)

    def update_normalization(self, obs: TensorDict) -> None:
        # Strict no-op: keep pretrained D_group_10500 normalizers frozen!
        del obs


class Q1CriticWrapper(nn.Module):
    """Wraps existing `build_q1_critic` MLP with the `rsl_rl` critic model interface."""

    is_recurrent: bool = False

    def __init__(self, base_critic: nn.Module, *, v_max: float | None = None) -> None:
        super().__init__()
        self.base_critic = base_critic
        self.v_max = float(v_max) if v_max is not None else None

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: Any = None,
    ) -> torch.Tensor:
        del masks, hidden_state
        val = self.base_critic(obs["critic"]).float()
        if self.v_max is not None:
            val = val.clamp(max=self.v_max)
        return val

    def reset(self, dones: torch.Tensor | None = None, hidden_state: Any = None) -> None:
        del dones, hidden_state

    def get_hidden_state(self) -> Any:
        return None

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        del dones

    def update_normalization(self, obs: TensorDict) -> None:
        del obs


# ---------------------------------------------------------------------------
# 2. World-Model Virtual Environment Adapter for On-Policy PPO
# ---------------------------------------------------------------------------
@dataclass
class PPOWMEnvCfg:
    num_envs: int = 2048
    horizon: int = 24
    new_start_fraction: float = 0.50
    sim_rts_start_fraction: float = 0.25
    min_age: int = 16
    align_slow_anchor: bool = False
    slow_interval: int = 24
    state_div_limit: float = 50.0  # Safety guard if WM diverges numerically
    reset_on_done: bool = True     # Partial in-place reset of fallen envs
    use_torch_compile: bool = False
    # Optional mid-imagination gentle command switching on NEW-load slots only (default OFF)
    new_cmd_switch_prob: float = 0.0
    cmd_switch_step_range: tuple[int, int] = (12, 20)
    # Optional paired mirrored observation/latent rollout for pure-Actor mirror_loss (default OFF)
    enable_mirror_obs: bool = False


class TaskWorldModelPPOAdapter:
    """Vectorized virtual environment wrapping frozen `TaskWorldModelEnv` for PPO.

    - Preserves exact 25% SIM_GT / 25% SIM_RTS / 50% New slot stratification across
      both full resets and partial mid-rollout resets on falls.
    - Runs strictly inside `torch.no_grad()` so ZERO gradients flow through WM or Encoders.
    - Enforces deterministic action clipping `[-action_bound, +action_bound]` inside the
      environment while preserving unbiased `a_raw` log_prob in PPO storage.
    """

    def __init__(
        self,
        bundle,
        rep,
        tmp_env,
        hist_pool: ExperiencePool,
        new_pool: ExperiencePool,
        cfg: PPOWMEnvCfg,
        *,
        sim_rts_pool: ExperiencePool | None = None,
        extra_anchored_pools: list[tuple[ExperiencePool, float]] | None = None,
        seed: int = 142,
    ) -> None:
        assert hist_pool.step_convention == STEP_CONVENTION_PRE
        assert new_pool.step_convention == STEP_CONVENTION_PRE
        if sim_rts_pool is not None:
            assert sim_rts_pool.step_convention == STEP_CONVENTION_PRE

        self.bundle = bundle
        self.rep = rep
        self.hist_pool = hist_pool
        self.sim_rts_pool = sim_rts_pool
        self.new_pool = new_pool
        self.extra_anchored_pools: list[tuple[ExperiencePool, float]] = list(extra_anchored_pools or [])
        for ep, _ in self.extra_anchored_pools:
            assert ep.step_convention == STEP_CONVENTION_PRE
        self.cfg = cfg
        self.device = hist_pool.device
        self.num_envs = int(cfg.num_envs)
        self.num_actions = int(bundle.actor.action_dim)
        self.action_bound = float(bundle.actor.action_bound)

        self.slow_enc = bundle.history_encoder.eval()
        self.fast_enc = bundle.fast_encoder.eval()
        self.L_s = int(self.slow_enc.history_length)
        self.L_f = int(self.fast_enc.history_length)
        self.H_a = int(bundle.history_length)

        # Strictly freeze WM, LatentDynamics, Encoders, Representation, and AMP
        for mod in (bundle.dynamics, bundle.latent_dynamics, self.slow_enc, self.fast_enc, rep):
            mod.eval()
            mod.requires_grad_(False)
        if bundle.amp_module is not None:
            bundle.amp_module.discriminator.eval()
            bundle.amp_module.discriminator.requires_grad_(False)

        self.wm_env = TaskWorldModelEnv(
            dynamics=bundle.dynamics,
            representation=rep,
            fk=tmp_env.fk,
            default_joint_pos=tmp_env.default_joint_pos,
            soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
            posture_weights=tmp_env.posture_weights,
            reward_cfg=bundle.env_cfg.reward,
            history_length=bundle.history_length,
            amp_module=bundle.amp_module,
            use_phase_clock_obs=False,
            actor_uses_context=True,
            latent_dynamics=bundle.latent_dynamics,
            use_torch_compile=cfg.use_torch_compile,
        )
        self.max_step_reward = float(self.wm_env.max_step_reward)

        # Fixed slot stratification:
        # [0..n_old) -> SIM_GT, [n_old..n_old+n_rts) -> SIM_RTS,
        # [n_old+n_rts..n_sim_total) -> extra_anchored_pools (graduated/nominal anchors),
        # [n_sim_total..num_envs) -> unanchored New target pool
        self.n_new = int(round(self.num_envs * cfg.new_start_fraction))
        self.n_rts = (
            int(round(self.num_envs * cfg.sim_rts_start_fraction))
            if (sim_rts_pool is not None and cfg.sim_rts_start_fraction > 0.0)
            else 0
        )
        self.n_extra_anc: list[int] = [int(round(self.num_envs * float(frac))) for _, frac in self.extra_anchored_pools]
        self.n_old = self.num_envs - self.n_new - self.n_rts - sum(self.n_extra_anc)
        if self.n_old < 0:
            raise ValueError(
                f"Invalid start fractions: new={cfg.new_start_fraction}, rts={cfg.sim_rts_start_fraction}, "
                f"extra_anc={[f for _, f in self.extra_anchored_pools]}"
            )
        self.n_sim_total = self.n_old + self.n_rts + sum(self.n_extra_anc)
        self._extra_slices: list[tuple[int, int, ExperiencePool]] = []
        cur_off = self.n_old + self.n_rts
        for (ep, _), cnt in zip(self.extra_anchored_pools, self.n_extra_anc, strict=True):
            self._extra_slices.append((cur_off, cur_off + cnt, ep))
            cur_off += cnt

        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.use_amp_autocast = str(self.device).startswith("cuda")
        # Fixed per-slot source mask: True for old SIM_GT/SIM_RTS slots (anchor domain), False for new-load slots
        self.old_slot_mask = (torch.arange(self.num_envs, device=self.device) < self.n_sim_total).unsqueeze(-1)

        # Mid-imagination command switch state (active only when cfg.new_cmd_switch_prob > 0)
        self._rollout_step: int = 0
        self._switch_steps: torch.Tensor | None = None
        self._switch_cmds: torch.Tensor | None = None
        self._mild_start_cmds = torch.tensor(
            [
                [-0.35, 0.0, 0.0],
                [+0.45, 0.0, 0.0],
                [0.0, +0.28, 0.0],
                [0.0, -0.28, 0.0],
                [0.0, 0.0, +0.45],
                [0.0, 0.0, -0.45],
            ],
            dtype=torch.float32,
            device=self.device,
        )

        # Diagnostics counters
        self.total_steps_executed: int = 0
        self.total_hard_dones: int = 0
        self.total_div_dones: int = 0
        self.total_clipped_elements: int = 0
        self.total_action_elements: int = 0
        self.total_cmd_switches: int = 0

        # Paired mirrored slow/fast latents (active only when cfg.enable_mirror_obs=True)
        self.enable_mirror_obs: bool = bool(cfg.enable_mirror_obs)
        self._z_slow_mir: torch.Tensor | None = None
        self._z_fast_mir: torch.Tensor | None = None

    def _attach_slot_mask(self, obs: TensorDict) -> TensorDict:
        obs["is_old_slot"] = self.old_slot_mask
        if self.enable_mirror_obs:
            assert self._z_slow_mir is not None and self._z_fast_mir is not None
            obs["mirror_history"] = mirror_q1_actor_obs(obs["history"])
            obs["mirror_command"] = mirror_q1_command(obs["command"])
            obs["mirror_context"] = torch.cat([self._z_slow_mir, self._z_fast_mir], dim=-1)
        return obs

    @torch.no_grad()
    def _plan_new_cmd_switches(self, init_cmds: torch.Tensor) -> None:
        """Schedule mid-rollout zero-stop or gentle-reversal command switches on new-load slots only."""
        p_sw = float(self.cfg.new_cmd_switch_prob)
        if p_sw <= 0.0 or self.n_new <= 0:
            self._switch_steps = None
            self._switch_cmds = None
            return

        lo_s, hi_s = int(self.cfg.cmd_switch_step_range[0]), int(self.cfg.cmd_switch_step_range[1])
        sw_steps = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        sw_cmds = init_cmds.clone()

        n_new = self.n_new
        sl_new = slice(self.n_sim_total, self.num_envs)
        pick = torch.rand((n_new,), generator=self.gen, device=self.device) < p_sw
        if pick.any():
            sel_steps = torch.randint(lo_s, hi_s + 1, (n_new,), generator=self.gen, device=self.device)
            sw_steps[sl_new] = torch.where(pick, sel_steps, sw_steps[sl_new])

            cur_new = init_cmds[sl_new]
            # 50% zero-speed stop, 50% gentle reversal (or mild motion start if currently standing)
            is_stop = torch.rand((n_new,), generator=self.gen, device=self.device) < 0.5
            is_moving = cur_new.norm(dim=-1) >= 0.08
            rev_cmd = torch.stack(
                [
                    (-0.75 * cur_new[:, 0]).clamp(-0.40, 0.50),
                    (-0.75 * cur_new[:, 1]).clamp(-0.30, 0.30),
                    (-0.75 * cur_new[:, 2]).clamp(-0.50, 0.50),
                ],
                dim=-1,
            )
            mild_idx = torch.randint(0, self._mild_start_cmds.shape[0], (n_new,), generator=self.gen, device=self.device)
            mild_cmd = self._mild_start_cmds[mild_idx]
            non_stop_cmd = torch.where(is_moving.unsqueeze(-1), rev_cmd, mild_cmd)
            tgt_cmd = torch.where(is_stop.unsqueeze(-1), torch.zeros_like(cur_new), non_stop_cmd)
            sw_cmds[sl_new] = torch.where(pick.unsqueeze(-1), tgt_cmd, cur_new)

        self._switch_steps = sw_steps
        self._switch_cmds = sw_cmds

    @torch.no_grad()
    def _sample_pool_td(self, pool: ExperiencePool, batch_n: int) -> TensorDict:
        st = sample_bptt_starts(
            pool,
            batch_n,
            self.L_s,
            self.L_f,
            self.H_a,
            self.cfg.min_age,
            True,
            self.gen,
            align_slow_anchor=self.cfg.align_slow_anchor,
            slow_interval=self.cfg.slow_interval,
        )
        eh = add_encoder_sensor_noise(
            st["enc_history"],
            self.rep,
            self.slow_enc.cfg.torque_noise_std,
            self.slow_enc.cfg.imu_acc_noise_std,
        )
        fh = add_encoder_sensor_noise(
            st["fast_enc_history"],
            self.rep,
            self.fast_enc.cfg.torque_noise_std,
            self.fast_enc.cfg.imu_acc_noise_std,
        )
        with torch.autocast("cuda", torch.bfloat16, enabled=self.use_amp_autocast):
            z_s = self.slow_enc(eh, st["enc_valid_mask"]).float()
            z_f = self.fast_enc(fh, st["fast_enc_valid_mask"]).float()
        fields: dict[str, torch.Tensor] = {
            "state": st["state"],
            "prev_action": st["prev_action"],
            "command": st["command"],
            "sensor_window": st["sensor_window"],
            "pad_mask": st["pad_mask"],
            "z_slow": z_s,
            "z_fast": z_f,
            "sim_ctx": torch.cat([z_s, z_f], dim=-1),
        }
        if self.enable_mirror_obs:
            eh_mir = mirror_q1_enc_frame(eh)
            fh_mir = mirror_q1_enc_frame(fh)
            with torch.autocast("cuda", torch.bfloat16, enabled=self.use_amp_autocast):
                z_s_mir = self.slow_enc(eh_mir, st["enc_valid_mask"]).float()
                z_f_mir = self.fast_enc(fh_mir, st["fast_enc_valid_mask"]).float()
            fields["z_slow_mir"] = z_s_mir
            fields["z_fast_mir"] = z_f_mir
        return TensorDict(
            fields,
            batch_size=[batch_n],
            device=self.device,
        )

    @torch.no_grad()
    def reset(self) -> TensorDict:
        """Reset all `num_envs` slots from their stratified replay pools."""
        parts: list[TensorDict] = []
        if self.n_old > 0:
            parts.append(self._sample_pool_td(self.hist_pool, self.n_old))
        if self.n_rts > 0 and self.sim_rts_pool is not None:
            parts.append(self._sample_pool_td(self.sim_rts_pool, self.n_rts))
        for lo_e, hi_e, ep in self._extra_slices:
            cnt = hi_e - lo_e
            if cnt > 0:
                parts.append(self._sample_pool_td(ep, cnt))
        if self.n_new > 0:
            parts.append(self._sample_pool_td(self.new_pool, self.n_new))
        td_start = torch.cat(parts, dim=0)
        if self.enable_mirror_obs:
            self._z_slow_mir = td_start["z_slow_mir"].detach().clone()
            self._z_fast_mir = td_start["z_fast_mir"].detach().clone()
        self._rollout_step = 0
        obs = self.wm_env.reset(td_start)
        self._plan_new_cmd_switches(self.wm_env.commands)
        return self._attach_slot_mask(obs)

    @torch.no_grad()
    def reset_indices(self, done_mask: torch.Tensor) -> None:
        """Partial in-place reset ONLY for `done_mask` env slots, preserving stratum ownership."""
        done_ids = torch.nonzero(done_mask, as_tuple=False).squeeze(-1)
        if done_ids.numel() == 0:
            return

        # Partition done_ids by stratum so each slot resets from its own pool
        m_old = done_ids < self.n_old
        m_rts = (done_ids >= self.n_old) & (done_ids < self.n_old + self.n_rts)
        m_new = done_ids >= self.n_sim_total

        id_groups: list[torch.Tensor] = []
        td_groups: list[TensorDict] = []
        if m_old.any():
            ids_o = done_ids[m_old]
            id_groups.append(ids_o)
            td_groups.append(self._sample_pool_td(self.hist_pool, int(ids_o.numel())))
        if m_rts.any() and self.sim_rts_pool is not None:
            ids_r = done_ids[m_rts]
            id_groups.append(ids_r)
            td_groups.append(self._sample_pool_td(self.sim_rts_pool, int(ids_r.numel())))
        for lo_e, hi_e, ep in self._extra_slices:
            m_e = (done_ids >= lo_e) & (done_ids < hi_e)
            if m_e.any():
                ids_e = done_ids[m_e]
                id_groups.append(ids_e)
                td_groups.append(self._sample_pool_td(ep, int(ids_e.numel())))
        if m_new.any():
            ids_n = done_ids[m_new]
            id_groups.append(ids_n)
            td_groups.append(self._sample_pool_td(self.new_pool, int(ids_n.numel())))

        ids = torch.cat(id_groups, dim=0)
        batch = torch.cat(td_groups, dim=0)

        w = self.wm_env
        full_states = batch["state"]
        aux_new = w.representation.extract_aux_state(full_states).detach()
        rep_new = w.representation.represent(full_states).detach()
        joint_new = w.representation.joint_state(rep_new)
        last_act_new = batch["prev_action"].detach()
        zs_new = batch["z_slow"].detach()
        zf_new = batch["z_fast"].detach()
        ctx_new = torch.cat([zs_new, zf_new], dim=-1)
        cmd_new = batch["command"].detach()

        w.aux_state[ids] = aux_new
        w.rep_state[ids] = rep_new
        w.joint_state[ids] = joint_new
        w.last_actions[ids] = last_act_new
        if w.latent_dynamics is not None:
            assert w.z_slow is not None and w.z_fast is not None
            w.z_slow[ids] = zs_new
            w.z_fast[ids] = zf_new
        if self.enable_mirror_obs:
            assert self._z_slow_mir is not None and self._z_fast_mir is not None
            self._z_slow_mir[ids] = batch["z_slow_mir"].detach()
            self._z_fast_mir[ids] = batch["z_fast_mir"].detach()
        w.sim_ctx[ids] = ctx_new
        w.commands[ids] = cmd_new
        w.gait_phase[ids] = 0.0

        if w.amp_enabled and w._prev_amp_feat is not None:
            w._prev_amp_feat[ids] = w._reset_amp_feat_fn(aux_new, rep_new).detach()

        if w.history_length > 1:
            w._past_sensors[ids] = w._warmstart_past_sensors(batch)

        if self._switch_steps is not None:
            self._switch_steps[ids] = -1

        w._latest_sensor[ids] = w.representation.compute_actor_sensor(
            rep_new,
            ctx_new,
            aux_state=aux_new,
            joint_state=joint_new,
            last_action=last_act_new,
            noisy=True,
        )

    @torch.no_grad()
    def step(
        self, raw_actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Execute one `no_grad` imagined step with exact clipping, hard done, and partial reset.

        Returns:
          `(next_obs, total_reward, dones_uint8, info_dict)`
        """
        a_clipped = raw_actions.clamp(-self.action_bound, self.action_bound)
        clipped_mask = raw_actions.abs() > self.action_bound
        n_clip = int(clipped_mask.sum().item())
        self.total_clipped_elements += n_clip
        self.total_action_elements += int(raw_actions.numel())

        # Advance paired mirrored fast latent BEFORE wm_env.step mutates rep_state
        if self.enable_mirror_obs and self.wm_env.latent_dynamics is not None:
            assert self._z_slow_mir is not None and self._z_fast_mir is not None
            rep_m = mirror_q1_rep_state(self.wm_env.rep_state.detach())
            act_m = mirror_q1_dof(a_clipped.detach())
            with torch.autocast("cuda", torch.bfloat16, enabled=self.use_amp_autocast):
                self._z_fast_mir = self.wm_env.latent_dynamics(
                    rep_m, act_m, self._z_slow_mir, self._z_fast_mir
                ).float().detach()

        next_obs, total_reward, soft_term_prob, task_reward, amp_reward = self.wm_env.step(a_clipped)

        # Hard physical termination + numerical divergence guard
        hard_term = compute_q1_hard_termination(self.wm_env.rep_state, self.wm_env.reward_cfg)
        non_finite = (
            ~torch.isfinite(self.wm_env.rep_state).all(dim=-1)
            | ~torch.isfinite(total_reward)
            | (self.wm_env.rep_state.abs().amax(dim=-1) > self.cfg.state_div_limit)
        )
        done_bool = hard_term | non_finite

        # Sanitize rewards on numerically diverged steps so NaNs never enter GAE
        if non_finite.any():
            total_reward = torch.where(non_finite, torch.zeros_like(total_reward), total_reward)
            task_reward = torch.where(non_finite, torch.zeros_like(task_reward), task_reward)
            amp_reward = torch.where(non_finite, torch.zeros_like(amp_reward), amp_reward)

        dones_u8 = done_bool.to(torch.uint8)
        self.total_steps_executed += self.num_envs
        self.total_hard_dones += int(hard_term.sum().item())
        self.total_div_dones += int(non_finite.sum().item())

        # Partial in-place reset of fallen env slots BEFORE returning next_obs
        # (Note: GAE uses `1 - dones[t] == 0` for these slots, so next_obs is NEVER
        # bootstrapped into the fallen episode; it starts a clean new episode at t+1!)
        self._rollout_step += 1
        need_refresh_obs = False
        if self.cfg.reset_on_done and done_bool.any():
            self.reset_indices(done_bool)
            need_refresh_obs = True

        # Optional mid-imagination gentle command switch on surviving new-load slots
        if self._switch_steps is not None and self._switch_cmds is not None:
            sw_mask = (self._switch_steps == self._rollout_step) & (~done_bool)
            if sw_mask.any():
                self.wm_env.commands[sw_mask] = self._switch_cmds[sw_mask]
                self._switch_steps[sw_mask] = -1
                self.total_cmd_switches += int(sw_mask.sum().item())
                need_refresh_obs = True

        if need_refresh_obs:
            next_obs = self.wm_env.get_observations()
        next_obs = self._attach_slot_mask(next_obs)

        info = {
            "task_reward_mean": float(task_reward.mean().item()),
            "amp_reward_mean": float(amp_reward.mean().item()),
            "total_reward_old_mean": float(total_reward[: self.n_sim_total].mean().item()) if self.n_sim_total > 0 else 0.0,
            "total_reward_new_mean": float(total_reward[self.n_sim_total :].mean().item()) if self.n_new > 0 else 0.0,
            "soft_term_mean": float(soft_term_prob.mean().item()),
            "hard_done_frac": float(done_bool.float().mean().item()),
            "div_done_frac": float(non_finite.float().mean().item()),
            "clip_frac": float(n_clip / max(raw_actions.numel(), 1)),
        }
        return next_obs, total_reward, dones_u8, info


# ---------------------------------------------------------------------------
# 3. rsl_rl PPO Subclass with Optional SIM Action Anchoring & v_max Return Clamp
# ---------------------------------------------------------------------------
class AnchoredRslRlPPO(PPO):
    """Thin subclass of `rsl_rl.algorithms.PPO` adding:
      1. Optional `v_max` return clamping in `compute_returns` (preventing WM outlier value spikes).
      2. Optional deterministic SIM-only action anchor loss (`anchor_weight * MSE(mu_sim - mu_ref)`),
         matching `train_anchored_bptt`'s exact SIM replay retention anchor (never touches new load).
      3. Optional separate Actor / Critic initial learning rates & clean diagnostic telemetry
         (mean KL, clip fraction, std mean, anchor MSE).
    """

    def __init__(
        self,
        actor: StochasticQ1ActorWrapper,
        critic: Q1CriticWrapper,
        storage: RolloutStorage,
        *,
        v_max: float | None = None,
        anchor_weight: float = 0.0,
        anchor_fn: Callable[[], tuple[torch.Tensor, torch.Tensor]] | None = None,
        mirror_loss_weight: float = 0.0,
        actor_lr: float | None = None,
        critic_lr: float | None = None,
        lr_min: float = 1e-5,
        lr_max: float = 1e-3,
        kl_mode: str = "global",
        min_actor_lr: float | None = None,
        max_actor_lr: float | None = None,
        **ppo_kwargs,
    ) -> None:
        if kl_mode not in ("global", "max_sub"):
            raise ValueError(f"Unsupported kl_mode={kl_mode!r}; expected 'global' or 'max_sub'")
        super().__init__(actor=actor, critic=critic, storage=storage, **ppo_kwargs)
        self.v_max = float(v_max) if v_max is not None else None
        self.anchor_weight = float(anchor_weight)
        self.anchor_fn = anchor_fn
        self.mirror_loss_weight = float(mirror_loss_weight)
        self.min_actor_lr = float(lr_min if min_actor_lr is None else min_actor_lr)
        self.lr_min = self.min_actor_lr
        self.lr_max = float(lr_max)
        self.kl_mode = str(kl_mode)
        self.max_actor_lr = float(max_actor_lr) if max_actor_lr is not None else None
        self.actor_lr_cap = self.lr_max if self.max_actor_lr is None else min(self.lr_max, self.max_actor_lr)
        self.actor_lr_floor = self.min_actor_lr

        # Allow distinct actor/critic LRs (using Adam, exact same optimizer family as rsl_rl)
        if actor_lr is not None or critic_lr is not None:
            a_lr = min(self.actor_lr_cap, float(actor_lr if actor_lr is not None else self.learning_rate))
            c_lr = float(critic_lr if critic_lr is not None else self.learning_rate)
            self.actor_lr = a_lr
            self.critic_lr = c_lr
            self.critic_lr_ratio = c_lr / max(a_lr, 1e-12)
            self.learning_rate = a_lr
            self.optimizer = torch.optim.Adam(
                [
                    {"params": [p for p in self.actor.parameters() if p.requires_grad], "lr": a_lr},
                    {"params": [p for p in self.critic.parameters() if p.requires_grad], "lr": c_lr},
                ]
            )
        else:
            self.learning_rate = min(self.actor_lr_cap, self.learning_rate)
            self.actor_lr = self.learning_rate
            self.critic_lr = self.learning_rate
            self.critic_lr_ratio = 1.0

    def compute_returns(self, obs: TensorDict) -> None:
        """Exact `rsl_rl` GAE return computation with optional `v_max` clamp."""
        st = self.storage
        critic_hidden_state = self.critic.get_hidden_state()
        last_values = self.critic(obs).detach()
        self.critic.reset(hidden_state=critic_hidden_state)

        advantage = 0
        for step in reversed(range(st.num_transitions_per_env)):
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            next_is_not_terminal = 1.0 - st.dones[step].float()
            delta = st.rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
            advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
            st.returns[step] = advantage + st.values[step]

        if self.v_max is not None:
            st.returns.clamp_(max=self.v_max)

        st.advantages = st.returns - st.values
        if not self.normalize_advantage_per_mini_batch and st.advantages.numel() > 1:
            st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)

    def update_critic_only(self, *, use_clipped: bool = False, num_epochs: int | None = None) -> float:
        """Fit ONLY Critic on stored rollout (used for Post-WM critic pre-calibration)."""
        mean_v_loss = 0.0
        n_upd = 0
        epochs = int(num_epochs) if num_epochs is not None else self.num_learning_epochs
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, epochs):
            values = self.critic(batch.observations)
            if use_clipped and self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()
            self.optimizer.zero_grad()
            value_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            mean_v_loss += float(value_loss.item())
            n_upd += 1
        self.storage.clear()
        return mean_v_loss / max(n_upd, 1)

    def update(self) -> dict[str, float]:
        """Run `rsl_rl` PPO epochs with detailed KL / ratio-clip / anchor telemetry."""
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_kl = 0.0
        mean_kl_old = 0.0
        mean_kl_new = 0.0
        mean_kl_eff = 0.0
        mean_ratio_clip_frac = 0.0
        mean_anchor_mse = 0.0
        mean_mirror_loss = 0.0
        mean_mirror_rmse = 0.0

        anc_cache: tuple[TensorDict, torch.Tensor] | None = (
            self.anchor_fn() if (self.anchor_weight > 0.0 and self.anchor_fn is not None) else None
        )
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for mb_idx, batch in enumerate(generator):
            if self.normalize_advantage_per_mini_batch and batch.advantages.numel() > 1:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)

            self.actor(batch.observations, stochastic_output=True)
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(batch.observations)
            distribution_params = self.actor.output_distribution_params
            entropy = self.actor.output_entropy

            with torch.inference_mode():
                kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)
                kl_all = float(torch.mean(kl).item())
                if "is_old_slot" in batch.observations.keys():
                    old_mask = batch.observations["is_old_slot"].squeeze(-1).bool()
                    new_mask = ~old_mask
                    kl_old = float(kl[old_mask].mean().item()) if old_mask.any() else kl_all
                    kl_new = float(kl[new_mask].mean().item()) if new_mask.any() else kl_all
                else:
                    kl_old = kl_all
                    kl_new = kl_all
                kl_eff = max(kl_old, kl_new) if self.kl_mode == "max_sub" else kl_all

                mean_kl += kl_all
                mean_kl_old += kl_old
                mean_kl_new += kl_new
                mean_kl_eff += kl_eff

                if self.desired_kl is not None and self.schedule == "adaptive":
                    if kl_eff > self.desired_kl * 2.0:
                        self.learning_rate = max(self.actor_lr_floor, self.learning_rate / 1.5)
                    elif kl_eff < self.desired_kl / 2.0 and kl_eff > 0.0:
                        self.learning_rate = min(self.actor_lr_cap, self.learning_rate * 1.5)
                    else:
                        self.learning_rate = min(self.actor_lr_cap, self.learning_rate)
                    self.actor_lr = self.learning_rate
                    if len(self.optimizer.param_groups) == 2:
                        self.optimizer.param_groups[0]["lr"] = self.actor_lr
                        self.critic_lr = min(self.lr_max * 2.0, self.actor_lr * self.critic_lr_ratio)
                        self.optimizer.param_groups[1]["lr"] = self.critic_lr
                    else:
                        self.critic_lr = self.actor_lr
                        for pg in self.optimizer.param_groups:
                            pg["lr"] = self.actor_lr

            # Clipped PPO surrogate loss
            ratio = torch.exp(actions_log_prob - batch.old_actions_log_prob.squeeze(-1))
            adv = batch.advantages.squeeze(-1)
            surrogate = -adv * ratio
            surrogate_clipped = -adv * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
            with torch.no_grad():
                mean_ratio_clip_frac += float(((ratio - 1.0).abs() > self.clip_param).float().mean().item())

            # Value loss
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            # Optional SIM-only deterministic action anchor (preserves unloaded & old-6 retention)
            if anc_cache is not None and self.anchor_weight > 0.0:
                td_sim_all, a_ref_all = anc_cache
                n_anc = int(td_sim_all.batch_size[0])
                chunk = max(1, n_anc // self.num_mini_batches)
                lo_a = (mb_idx % self.num_mini_batches) * chunk
                hi_a = n_anc if ((mb_idx % self.num_mini_batches) == self.num_mini_batches - 1) else (lo_a + chunk)
                a_cur = self.actor.deterministic_mean(td_sim_all[lo_a:hi_a])
                anc_mse = (a_cur - a_ref_all[lo_a:hi_a]).pow(2).mean()
                loss = loss + self.anchor_weight * anc_mse
                mean_anchor_mse += float(anc_mse.detach().item())

            # Optional pure-Actor paired-latent mirror symmetry loss (zero grad to Critic/WM/Encoders)
            if self.mirror_loss_weight > 0.0 and "mirror_context" in batch.observations.keys():
                mu_orig = self.actor.deterministic_mean(batch.observations)
                td_mir = TensorDict(
                    {
                        "history": batch.observations["mirror_history"],
                        "command": batch.observations["mirror_command"],
                        "context": batch.observations["mirror_context"],
                    },
                    batch_size=batch.observations.batch_size,
                    device=batch.observations.device,
                )
                mu_mir = self.actor.deterministic_mean(td_mir)
                mir_mse = F.mse_loss(mu_orig, mirror_q1_dof(mu_mir))
                loss = loss + self.mirror_loss_weight * mir_mse
                mir_val = float(mir_mse.detach().item())
                mean_mirror_loss += mir_val
                mean_mirror_rmse += float(math.sqrt(max(mir_val, 0.0)))

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += float(value_loss.item())
            mean_surrogate_loss += float(surrogate_loss.item())
            mean_entropy += float(entropy.mean().item())

        num_updates = self.num_learning_epochs * self.num_mini_batches
        self.storage.clear()
        return {
            "value": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
            "kl": mean_kl / num_updates,
            "kl_all": mean_kl / num_updates,
            "kl_old": mean_kl_old / num_updates,
            "kl_new": mean_kl_new / num_updates,
            "kl_eff": mean_kl_eff / num_updates,
            "ratio_clip_frac": mean_ratio_clip_frac / num_updates,
            "anchor_mse": mean_anchor_mse / num_updates,
            "mirror_loss": mean_mirror_loss / num_updates,
            "mirror_rmse": mean_mirror_rmse / num_updates,
            "lr": float(self.actor_lr),
            "actor_lr": float(self.actor_lr),
            "critic_lr": float(self.critic_lr),
            "std_mean": float(self.actor.distribution.std.mean().detach().item())
            if self.actor.distribution._distribution is not None
            else float(torch.exp(self.actor.distribution.log_std_param).mean().item()),
        }


# ---------------------------------------------------------------------------
# 4. PPO-WM Trainer
# ---------------------------------------------------------------------------
@dataclass
class PPOWMCfg:
    num_envs: int = 2048
    horizon: int = 24
    num_iterations: int = 180              # 180 * 49,152 = 8.85M trans (~100s wall-clock ≈ BPTT60 time!)
    critic_warmup_iters: int = 2           # Pre-calibrate critic on shifted Post-WM z_slow/z_fast before actor step 1
    critic_warmup_epochs: int = 8          # Extra critic fitting epochs per warmup rollout for low-sample convergence
    num_learning_epochs: int = 4
    num_mini_batches: int = 4
    clip_param: float = 0.2
    gamma: float = 0.99
    lam: float = 0.95
    value_loss_coef: float = 1.0
    entropy_coef: float = 0.001
    actor_lr: float = 1.5e-4
    critic_lr: float = 3.0e-4
    lr_min: float = 1e-5
    lr_max: float = 5e-4
    desired_kl: float = 0.01
    schedule: str = "adaptive"
    kl_mode: str = "global"                # "global" (legacy default) or "max_sub" (max(kl_old, kl_new))
    min_actor_lr: float | None = None      # Optional floor on actor_lr (None -> defaults to lr_min=1e-5; e.g. 1e-6)
    max_actor_lr: float | None = None      # Optional safety cap on actor_lr (e.g. 1e-4)
    max_grad_norm: float = 1.0
    use_clipped_value_loss: bool = True
    init_std: float = 0.12
    std_min: float = 0.03
    std_max: float = 0.35
    learn_std: bool = True
    # Start-state mixture (exact parity with ContinualBPTTCfg!)
    new_start_fraction: float = 0.50
    sim_rts_start_fraction: float = 0.25
    # Optional SIM-only action anchor (matches BPTT anchor_new_fraction=0.0, anchor_sim_rts_fraction=0.50)
    anchor_weight: float = 2.0
    anchor_batch: int = 512
    anchor_sim_rts_fraction: float = 0.50
    mirror_loss_weight: float = 0.0
    min_age: int = 16
    align_slow_anchor: bool = False
    slow_interval: int = 24
    reset_on_done: bool = True
    use_torch_compile: bool = False
    new_cmd_switch_prob: float = 0.0
    cmd_switch_step_range: tuple[int, int] = (12, 20)
    log_all_iters: bool = False
    seed: int = 142


def _make_sim_anchor_fn(
    bundle,
    ref_bundle,
    rep,
    hist_pool: ExperiencePool,
    sim_rts_pool: ExperiencePool | None,
    *,
    anchor_batch: int,
    anchor_sim_rts_fraction: float,
    min_age: int,
    align_slow_anchor: bool,
    slow_interval: int,
    gen: torch.Generator,
    device: str,
) -> Callable[[], tuple[TensorDict, torch.Tensor]]:
    """Build SIM-only deterministic action anchor sampler (identical to `train_anchored_bptt`).

    Target actions `a_ref` are computed strictly in float32 from the frozen original baseline
    `ref_bundle` (original D_group_10500 Slow/Fast Encoders + Actor), never contaminated by
    Post-WM encoder drift. Current policy input `td_cur` uses the active Post-WM encoders so
    the Actor learns to stay anchored to baseline actions even under slight encoder shift.
    """
    if ref_bundle.actor is bundle.actor:
        raise ValueError("ref_bundle.actor must be a distinct frozen baseline module, not aliased to bundle.actor!")
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    actor_ref = ref_bundle.actor.eval()
    slow_ref = ref_bundle.history_encoder.eval()
    fast_ref = ref_bundle.fast_encoder.eval()
    for m in (actor_ref, slow_ref, fast_ref):
        m.requires_grad_(False)

    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)
    H_a = int(bundle.history_length)
    anc_rts = (
        int(round(anchor_batch * anchor_sim_rts_fraction))
        if (sim_rts_pool is not None and anchor_sim_rts_fraction > 0.0)
        else 0
    )
    anc_old = anchor_batch - anc_rts

    @torch.no_grad()
    def _sample() -> tuple[TensorDict, torch.Tensor]:
        parts = []
        if anc_old > 0:
            parts.append(
                sample_bptt_starts(
                    hist_pool, anc_old, L_s, L_f, H_a, min_age, True, gen,
                    align_slow_anchor=align_slow_anchor, slow_interval=slow_interval,
                )
            )
        if anc_rts > 0 and sim_rts_pool is not None:
            parts.append(
                sample_bptt_starts(
                    sim_rts_pool, anc_rts, L_s, L_f, H_a, min_age, True, gen,
                    align_slow_anchor=align_slow_anchor, slow_interval=slow_interval,
                )
            )
        anc = {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}
        sw_n = rep.add_proprio_noise(anc["sensor_window"])
        eh_n = add_encoder_sensor_noise(
            anc["enc_history"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std
        )
        fh_n = add_encoder_sensor_noise(
            anc["fast_enc_history"], rep, fast_enc.cfg.torque_noise_std, fast_enc.cfg.imu_acc_noise_std
        )
        zs_ref = slow_ref(eh_n, anc["enc_valid_mask"]).float()
        zf_ref = fast_ref(fh_n, anc["fast_enc_valid_mask"]).float()
        zs_cur = slow_enc(eh_n, anc["enc_valid_mask"]).float()
        zf_cur = fast_enc(fh_n, anc["fast_enc_valid_mask"]).float()
        td_ref = TensorDict(
            {"history": sw_n, "command": anc["command"], "context": torch.cat([zs_ref, zf_ref], dim=-1)},
            batch_size=[anchor_batch],
            device=device,
        )
        a_ref = actor_ref(td_ref).float().detach()
        td_cur = TensorDict(
            {"history": sw_n, "command": anc["command"], "context": torch.cat([zs_cur, zf_cur], dim=-1)},
            batch_size=[anchor_batch],
            device=device,
        )
        return td_cur, a_ref

    return _sample


def _make_multi_anchor_fn(
    bundle,
    rep,
    anchor_specs: list[tuple[ExperiencePool, float, Any]],
    *,
    anchor_batch: int,
    min_age: int,
    align_slow_anchor: bool,
    slow_interval: int,
    gen: torch.Generator,
    device: str,
) -> Callable[[], tuple[TensorDict, torch.Tensor]]:
    """Multi-domain action anchor sampler where each graduated pool anchors to its own frozen ref bundle."""
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)
    H_a = int(bundle.history_length)

    w_sum = sum(float(w) for _, w, _ in anchor_specs)
    counts = [int(round(anchor_batch * float(w) / max(w_sum, 1e-12))) for _, w, _ in anchor_specs]
    diff = int(anchor_batch) - sum(counts)
    if diff != 0:
        counts[max(range(len(counts)), key=lambda i: counts[i])] += diff

    frozen_specs: list[tuple[ExperiencePool, int, Any, Any, Any]] = []
    for (pool, _, rb), cnt in zip(anchor_specs, counts, strict=True):
        if cnt <= 0:
            continue
        if rb.actor is bundle.actor:
            raise ValueError("Anchor ref_bundle.actor must be a distinct frozen baseline module!")
        a_ref = rb.actor.eval()
        s_ref = rb.history_encoder.eval()
        f_ref = rb.fast_encoder.eval()
        for m in (a_ref, s_ref, f_ref):
            m.requires_grad_(False)
        frozen_specs.append((pool, cnt, a_ref, s_ref, f_ref))

    @torch.no_grad()
    def _sample() -> tuple[TensorDict, torch.Tensor]:
        td_cur_parts: list[TensorDict] = []
        a_ref_parts: list[torch.Tensor] = []
        for pool, cnt, a_ref_mod, s_ref_mod, f_ref_mod in frozen_specs:
            anc = sample_bptt_starts(
                pool, cnt, L_s, L_f, H_a, min_age, True, gen,
                align_slow_anchor=align_slow_anchor, slow_interval=slow_interval,
            )
            sw_n = rep.add_proprio_noise(anc["sensor_window"])
            eh_n = add_encoder_sensor_noise(
                anc["enc_history"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std
            )
            fh_n = add_encoder_sensor_noise(
                anc["fast_enc_history"], rep, fast_enc.cfg.torque_noise_std, fast_enc.cfg.imu_acc_noise_std
            )
            zs_ref = s_ref_mod(eh_n, anc["enc_valid_mask"]).float()
            zf_ref = f_ref_mod(fh_n, anc["fast_enc_valid_mask"]).float()
            zs_cur = slow_enc(eh_n, anc["enc_valid_mask"]).float()
            zf_cur = fast_enc(fh_n, anc["fast_enc_valid_mask"]).float()
            td_ref = TensorDict(
                {"history": sw_n, "command": anc["command"], "context": torch.cat([zs_ref, zf_ref], dim=-1)},
                batch_size=[cnt],
                device=device,
            )
            a_ref_parts.append(a_ref_mod(td_ref).float().detach())
            td_cur_parts.append(
                TensorDict(
                    {"history": sw_n, "command": anc["command"], "context": torch.cat([zs_cur, zf_cur], dim=-1)},
                    batch_size=[cnt],
                    device=device,
                )
            )
        td_all = torch.cat(td_cur_parts, dim=0)
        a_all = torch.cat(a_ref_parts, dim=0)
        perm = torch.randperm(int(a_all.shape[0]), generator=gen, device=device)
        return td_all[perm], a_all[perm]

    return _sample


def train_ppo_wm(
    bundle,
    ref_bundle,
    rep,
    tmp_env,
    payload: dict[str, Any],
    hist_pool: ExperiencePool,
    new_pool: ExperiencePool,
    cfg: PPOWMCfg,
    *,
    sim_rts_pool: ExperiencePool | None = None,
    extra_anchored_pools: list[tuple[ExperiencePool, float, Any]] | None = None,
    save_iters: tuple[int, ...] = (),
    save_callback: Callable[[int, Any, torch.nn.Module, dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Train `Q1TaskActor` + `Critic` with on-policy `rsl_rl` PPO inside frozen `TaskWorldModelEnv`.

    Timing & Resource Accounting:
      - `train_wall_s` strictly accumulates ONLY GPU training time (rollout + GAE + PPO update
        + critic warmup), pausing around `save_callback` so evaluation time NEVER contaminates
        training time or Pareto curves!
      - `imagined_transitions` strictly counts EVERY imagined WM step (including critic warmup).
      - Peak GPU VRAM is measured cleanly across training (excluding callbacks).
    """
    device = hist_pool.device
    torch.manual_seed(int(cfg.seed))
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(int(cfg.seed))

    cfg_d = payload["config"]
    eff_ctx = bundle.history_encoder.output_dim + bundle.fast_encoder.output_dim
    base_critic = build_q1_critic(
        rep_state_dim=rep.rep_state_dim,
        cmd_dim=3,
        phase_dim=0,
        context_dim=eff_ctx,
        hidden_dims=tuple(cfg_d["critic_hidden_dims"]),
    ).to(device)
    base_critic.load_state_dict(payload["critic"])

    env_cfg = PPOWMEnvCfg(
        num_envs=cfg.num_envs,
        horizon=cfg.horizon,
        new_start_fraction=cfg.new_start_fraction,
        sim_rts_start_fraction=cfg.sim_rts_start_fraction,
        min_age=cfg.min_age,
        align_slow_anchor=cfg.align_slow_anchor,
        slow_interval=cfg.slow_interval,
        reset_on_done=cfg.reset_on_done,
        use_torch_compile=cfg.use_torch_compile,
        new_cmd_switch_prob=cfg.new_cmd_switch_prob,
        cmd_switch_step_range=cfg.cmd_switch_step_range,
        enable_mirror_obs=(cfg.mirror_loss_weight > 0.0),
    )
    extra_adapter_pools = [(p, f) for (p, f, _) in extra_anchored_pools] if extra_anchored_pools else None
    adapter = TaskWorldModelPPOAdapter(
        bundle,
        rep,
        tmp_env,
        hist_pool,
        new_pool,
        env_cfg,
        sim_rts_pool=sim_rts_pool,
        extra_anchored_pools=extra_adapter_pools,
        seed=cfg.seed,
    )
    v_max = adapter.max_step_reward / (1.0 - cfg.gamma)

    actor_w = StochasticQ1ActorWrapper(
        bundle.actor,
        init_std=cfg.init_std,
        std_range=(cfg.std_min, cfg.std_max),
        std_type="log",
        learn_std=cfg.learn_std,
    ).to(device)
    critic_w = Q1CriticWrapper(base_critic, v_max=v_max).to(device)

    # Probe observation shape for RolloutStorage allocation
    obs_template = adapter.reset()
    storage = RolloutStorage(
        training_type="rl",
        num_envs=cfg.num_envs,
        num_transitions_per_env=cfg.horizon,
        obs=obs_template,
        actions_shape=[adapter.num_actions],
        device=device,
    )

    anc_gen = torch.Generator(device=device).manual_seed(int(cfg.seed) + 3333)
    if cfg.anchor_weight > 0.0 and extra_anchored_pools:
        anc_specs: list[tuple[ExperiencePool, float, Any]] = []
        if adapter.n_old > 0:
            anc_specs.append((hist_pool, float(adapter.n_old), ref_bundle))
        if adapter.n_rts > 0 and sim_rts_pool is not None:
            anc_specs.append((sim_rts_pool, float(adapter.n_rts), ref_bundle))
        for (ep, _, erb), cnt in zip(extra_anchored_pools, adapter.n_extra_anc, strict=True):
            if cnt > 0:
                anc_specs.append((ep, float(cnt), erb))
        anchor_fn = _make_multi_anchor_fn(
            bundle,
            rep,
            anc_specs,
            anchor_batch=cfg.anchor_batch,
            min_age=cfg.min_age,
            align_slow_anchor=cfg.align_slow_anchor,
            slow_interval=cfg.slow_interval,
            gen=anc_gen,
            device=device,
        )
    elif cfg.anchor_weight > 0.0:
        anchor_fn = _make_sim_anchor_fn(
            bundle,
            ref_bundle,
            rep,
            hist_pool,
            sim_rts_pool,
            anchor_batch=cfg.anchor_batch,
            anchor_sim_rts_fraction=cfg.anchor_sim_rts_fraction,
            min_age=cfg.min_age,
            align_slow_anchor=cfg.align_slow_anchor,
            slow_interval=cfg.slow_interval,
            gen=anc_gen,
            device=device,
        )
    else:
        anchor_fn = None

    alg = AnchoredRslRlPPO(
        actor=actor_w,
        critic=critic_w,
        storage=storage,
        num_learning_epochs=cfg.num_learning_epochs,
        num_mini_batches=cfg.num_mini_batches,
        clip_param=cfg.clip_param,
        gamma=cfg.gamma,
        lam=cfg.lam,
        value_loss_coef=cfg.value_loss_coef,
        entropy_coef=cfg.entropy_coef,
        learning_rate=cfg.actor_lr,
        max_grad_norm=cfg.max_grad_norm,
        use_clipped_value_loss=cfg.use_clipped_value_loss,
        schedule=cfg.schedule,
        desired_kl=cfg.desired_kl,
        normalize_advantage_per_mini_batch=False,
        use_mixed_precision=False,
        device=device,
        v_max=v_max,
        anchor_weight=cfg.anchor_weight,
        anchor_fn=anchor_fn,
        mirror_loss_weight=cfg.mirror_loss_weight,
        actor_lr=cfg.actor_lr,
        critic_lr=cfg.critic_lr,
        lr_min=cfg.lr_min,
        lr_max=cfg.lr_max,
        kl_mode=cfg.kl_mode,
        min_actor_lr=cfg.min_actor_lr,
        max_actor_lr=cfg.max_actor_lr,
    )

    # One-time Triton JIT compile warmup when use_torch_compile=True (timed separately, zero model update)
    is_cuda = str(device).startswith("cuda")
    compile_warmup_s = 0.0
    if cfg.use_torch_compile and is_cuda:
        torch.cuda.synchronize(device)
        t_c0 = time.perf_counter()
        with torch.no_grad():
            o_w = adapter.reset()
            a_w = actor_w(o_w, stochastic_output=False)
            adapter.step(a_w)
            adapter.step(a_w)
        # Reset diagnostic counters after dummy compile steps
        adapter.total_steps_executed = 0
        adapter.total_hard_dones = 0
        adapter.total_div_dones = 0
        adapter.total_clipped_elements = 0
        adapter.total_action_elements = 0
        adapter.total_cmd_switches = 0
        torch.cuda.synchronize(device)
        compile_warmup_s = time.perf_counter() - t_c0

    # Reset peak VRAM stats BEFORE training starts
    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    train_wall_s = 0.0
    rollout_wall_s = 0.0
    update_wall_s = 0.0
    imagined_transitions = 0
    peak_vram_mb = 0.0

    def _sync_vram() -> None:
        nonlocal peak_vram_mb
        if is_cuda:
            cur_peak = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            peak_vram_mb = max(peak_vram_mb, cur_peak)

    # Step 0 callback (exact Post-WM pre-Actor baseline)
    saved_callbacks: dict[str, Any] = {}
    if save_callback is not None and 0 in save_iters:
        bundle.actor.eval()
        saved_callbacks["iter0"] = save_callback(
            0,
            bundle,
            base_critic,
            {
                "iter": 0,
                "imagined_transitions": 0,
                "train_wall_s": 0.0,
                "rollout_wall_s": 0.0,
                "update_wall_s": 0.0,
                "rollout_throughput_tps": 0.0,
                "train_throughput_tps": 0.0,
                "peak_vram_mb": round(peak_vram_mb, 1),
            },
        )

    # Optional Critic-only warmup on shifted Post-WM context (strictly counted in transitions & time!)
    warmup_v_losses: list[float] = []
    if cfg.critic_warmup_iters > 0:
        if is_cuda:
            torch.cuda.synchronize(device)
        t_w0 = time.perf_counter()
        for _ in range(cfg.critic_warmup_iters):
            alg.eval_mode()
            alg.storage.clear()
            with torch.no_grad():
                obs = adapter.reset()
                for _ in range(cfg.horizon):
                    actions = alg.act(obs)
                    obs, rewards, dones, _ = adapter.step(actions)
                    alg.process_env_step(obs, rewards, dones, {})
                alg.compute_returns(obs)
            imagined_transitions += cfg.num_envs * cfg.horizon
            alg.train_mode()
            v_l = alg.update_critic_only(use_clipped=False, num_epochs=cfg.critic_warmup_epochs)
            warmup_v_losses.append(round(v_l, 5))
        if is_cuda:
            torch.cuda.synchronize(device)
        dt_w = time.perf_counter() - t_w0
        train_wall_s += dt_w
        _sync_vram()

    logs: list[dict[str, Any]] = []
    log_every = max(1, cfg.num_iterations // 20)

    for it in range(1, cfg.num_iterations + 1):
        # --- 1. On-policy imagined rollout (strictly no_grad!) ---
        if is_cuda:
            torch.cuda.synchronize(device)
        t_r0 = time.perf_counter()

        alg.eval_mode()
        alg.storage.clear()
        rew_sum_all = 0.0
        rew_sum_old = 0.0
        rew_sum_new = 0.0
        task_rew_sum = 0.0
        amp_rew_sum = 0.0
        hard_done_sum = 0.0
        soft_term_sum = 0.0
        clip_frac_sum = 0.0

        with torch.no_grad():
            obs = adapter.reset()
            for _ in range(cfg.horizon):
                actions = alg.act(obs)
                obs, rewards, dones, info = adapter.step(actions)
                alg.process_env_step(obs, rewards, dones, {})
                rew_sum_all += float(rewards.mean().item())
                rew_sum_old += info["total_reward_old_mean"]
                rew_sum_new += info["total_reward_new_mean"]
                task_rew_sum += info["task_reward_mean"]
                amp_rew_sum += info["amp_reward_mean"]
                hard_done_sum += info["hard_done_frac"]
                soft_term_sum += info["soft_term_mean"]
                clip_frac_sum += info["clip_frac"]
            alg.compute_returns(obs)
            mean_ret = float(alg.storage.returns[0].mean().item())
            mean_val = float(alg.storage.values[0].mean().item())
            ret_old = float(alg.storage.returns[0, : adapter.n_sim_total].mean().item()) if adapter.n_sim_total > 0 else 0.0
            ret_new = float(alg.storage.returns[0, adapter.n_sim_total :].mean().item()) if adapter.n_new > 0 else 0.0

        if is_cuda:
            torch.cuda.synchronize(device)
        dt_r = time.perf_counter() - t_r0
        rollout_wall_s += dt_r
        imagined_transitions += cfg.num_envs * cfg.horizon

        # --- 2. PPO update (Actor + Critic ONLY; zero WM grads!) ---
        t_u0 = time.perf_counter()
        alg.train_mode()
        loss_dict = alg.update()
        if is_cuda:
            torch.cuda.synchronize(device)
        dt_u = time.perf_counter() - t_u0
        update_wall_s += dt_u
        train_wall_s += dt_r + dt_u
        _sync_vram()

        roll_tps = imagined_transitions / max(rollout_wall_s, 1e-6)
        train_tps = imagined_transitions / max(train_wall_s, 1e-6)

        if cfg.log_all_iters or it in (1, 2, 5, 10, 15, cfg.num_iterations) or (it % log_every == 0) or (it in save_iters):
            logs.append(
                {
                    "iter": int(it),
                    "imagined_transitions": int(imagined_transitions),
                    "train_wall_s": round(train_wall_s, 3),
                    "rollout_wall_s": round(rollout_wall_s, 3),
                    "update_wall_s": round(update_wall_s, 3),
                    "rollout_throughput_tps": round(roll_tps, 1),
                    "train_throughput_tps": round(train_tps, 1),
                    "peak_vram_mb": round(peak_vram_mb, 1),
                    "img_return": round(mean_ret, 4),
                    "img_return_old": round(ret_old, 4),
                    "img_return_new": round(ret_new, 4),
                    "img_value_0": round(mean_val, 4),
                    "step_rew_mean": round(rew_sum_all / cfg.horizon, 5),
                    "task_rew_mean": round(task_rew_sum / cfg.horizon, 5),
                    "amp_rew_mean": round(amp_rew_sum / cfg.horizon, 5),
                    "hard_done_step_frac": round(hard_done_sum / cfg.horizon, 5),
                    "soft_term_step_mean": round(soft_term_sum / cfg.horizon, 5),
                    "action_clip_frac": round(clip_frac_sum / cfg.horizon, 6),
                    "value_loss": round(loss_dict["value"], 5),
                    "surrogate_loss": round(loss_dict["surrogate"], 5),
                    "entropy": round(loss_dict["entropy"], 4),
                    "kl": round(loss_dict["kl"], 5),
                    "kl_all": round(loss_dict["kl_all"], 5),
                    "kl_old": round(loss_dict["kl_old"], 5),
                    "kl_new": round(loss_dict["kl_new"], 5),
                    "kl_eff": round(loss_dict["kl_eff"], 5),
                    "ratio_clip_frac": round(loss_dict["ratio_clip_frac"], 4),
                    "anchor_mse": round(loss_dict["anchor_mse"], 5),
                    "mirror_loss": round(loss_dict["mirror_loss"], 6),
                    "mirror_rmse": round(loss_dict["mirror_rmse"], 5),
                    "lr": round(loss_dict["lr"], 6),
                    "actor_lr": round(loss_dict["actor_lr"], 6),
                    "critic_lr": round(loss_dict["critic_lr"], 6),
                    "std_mean": round(loss_dict["std_mean"], 4),
                }
            )

        if save_callback is not None and it in save_iters:
            bundle.actor.eval()
            meta = {
                "iter": int(it),
                "imagined_transitions": int(imagined_transitions),
                "train_wall_s": round(train_wall_s, 3),
                "rollout_wall_s": round(rollout_wall_s, 3),
                "update_wall_s": round(update_wall_s, 3),
                "rollout_throughput_tps": round(roll_tps, 1),
                "train_throughput_tps": round(train_tps, 1),
                "peak_vram_mb": round(peak_vram_mb, 1),
                "std_mean": round(loss_dict["std_mean"], 4),
                "kl": round(loss_dict["kl"], 5),
                "kl_all": round(loss_dict["kl_all"], 5),
                "kl_old": round(loss_dict["kl_old"], 5),
                "kl_new": round(loss_dict["kl_new"], 5),
                "kl_eff": round(loss_dict["kl_eff"], 5),
                "actor_lr": round(loss_dict["actor_lr"], 6),
                "critic_lr": round(loss_dict["critic_lr"], 6),
                "anchor_mse": round(loss_dict["anchor_mse"], 5),
                "mirror_loss": round(loss_dict["mirror_loss"], 6),
                "mirror_rmse": round(loss_dict["mirror_rmse"], 5),
                "img_return": round(mean_ret, 4),
                "img_return_new": round(ret_new, 4),
            }
            saved_callbacks[f"iter{it}"] = save_callback(it, bundle, base_critic, meta)

    return {
        "train_wall_s": round(train_wall_s, 3),
        "compile_warmup_s": round(compile_warmup_s, 3),
        "rollout_wall_s": round(rollout_wall_s, 3),
        "update_wall_s": round(update_wall_s, 3),
        "imagined_transitions": int(imagined_transitions),
        "rollout_throughput_tps": round(imagined_transitions / max(rollout_wall_s, 1e-6), 1),
        "train_throughput_tps": round(imagined_transitions / max(train_wall_s, 1e-6), 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "warmup_value_losses": warmup_v_losses,
        "adapter_totals": {
            "total_steps_executed": adapter.total_steps_executed,
            "total_hard_dones": adapter.total_hard_dones,
            "total_div_dones": adapter.total_div_dones,
            "total_cmd_switches": adapter.total_cmd_switches,
            "overall_clip_frac": round(adapter.total_clipped_elements / max(adapter.total_action_elements, 1), 8),
        },
        "ppo_log": logs,
        "saved_callbacks": saved_callbacks,
        "critic": base_critic,
        "actor_wrapper": actor_w,
    }


# ---------------------------------------------------------------------------
# 5. Critic-Stabilized Short-Horizon BPTT+Critic (SHAC-style) Trainer
# ---------------------------------------------------------------------------
@dataclass
class BPTTCriticCfg:
    """Critic-stabilized Short-Horizon BPTT (SHAC-style) configuration.

    Addresses three specific failure modes of existing `train_anchored_bptt (H=24)`:
      1. Post-WM stale Critic shock (6x TD MSE spike at step 1) -> Critic warmup
         before Actor takes its first step (transitions & wall time honestly counted).
      2. Long-horizon `H=24` WM Jacobian compounding -> Shorter differentiable Actor
         unroll (`actor_horizon = 8`, matching `wm_horizon = 8`) bootstrapped by a
         Polyak-EMA Twin Target Critic `min(V_tgt1, V_tgt2)` to prevent critic
         overestimation and moving-target exploitation!
      3. Full 24-step Critic GAE training (`critic_horizon = 24`): steps `actor_horizon..23`
         continue under `torch.no_grad()` so every step collects the exact same `512 x 24`
         rollout transitions and Critic receives full 24-step GAE targets with clipped
         value loss and EMA target updates.
    """

    bptt_steps: int = 60
    bptt_batch: int = 512
    actor_horizon: int = 8                 # Differentiable BPTT horizon (matches wm_horizon=8)
    critic_horizon: int = 24               # Full GAE rollout horizon (steps actor_horizon..23 are no_grad)
    critic_warmup_steps: int = 12          # Pre-fit Twin Critic on Post-WM before Actor step 1
    use_twin_target_critic: bool = True    # Twin target critic ensemble to reduce bootstrap variance
    twin_reduce: str = "mean"              # "mean" (unbiased variance reduction) or "min" (conservative)
    target_ema_tau: float = 0.20           # Polyak EMA rate for target critic(s)
    use_lambda_actor_return: bool = False  # False = clean terminal V_tgt(s_H) bootstrap; True = TD(lam) actor return
    actor_lam: float = 0.95
    actor_lr: float = 1e-4
    critic_lr: float = 2e-4
    gamma: float = 0.99
    lam: float = 0.95
    beta2: float = 0.95
    grad_clip_norm: float = 1.0
    grad_clip_value: float = 0.1
    critic_epochs: int = 4
    critic_minibatches: int = 4
    use_clipped_value_loss: bool = True
    value_clip_param: float = 0.2
    # Exact same start-state mix & SIM action anchor as existing BPTT!
    new_start_fraction: float = 0.50
    sim_rts_start_fraction: float = 0.25
    anchor_weight: float = 2.0
    anchor_batch: int = 512
    anchor_sim_rts_fraction: float = 0.50
    min_age: int = 16
    align_slow_anchor: bool = False
    slow_interval: int = 24
    use_torch_compile: bool = False
    seed: int = 142


def train_bptt_critic(
    bundle,
    ref_bundle,
    rep,
    tmp_env,
    payload: dict[str, Any],
    hist_pool: ExperiencePool,
    new_pool: ExperiencePool,
    cfg: BPTTCriticCfg,
    *,
    sim_rts_pool: ExperiencePool | None = None,
    save_steps: tuple[int, ...] = (),
    save_callback: Callable[[int, Any, torch.nn.Module, dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Train Actor with Short-Horizon BPTT + Warmed Twin/EMA Target Critic & full 24-step GAE."""
    assert hist_pool.step_convention == STEP_CONVENTION_PRE
    assert new_pool.step_convention == STEP_CONVENTION_PRE
    if sim_rts_pool is not None:
        assert sim_rts_pool.step_convention == STEP_CONVENTION_PRE
    assert 1 <= cfg.actor_horizon <= cfg.critic_horizon

    device = hist_pool.device
    torch.manual_seed(int(cfg.seed))
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(int(cfg.seed))

    cfg_d = payload["config"]
    eff_ctx = bundle.history_encoder.output_dim + bundle.fast_encoder.output_dim

    def _new_critic() -> nn.Sequential:
        c = build_q1_critic(
            rep_state_dim=rep.rep_state_dim,
            cmd_dim=3,
            phase_dim=0,
            context_dim=eff_ctx,
            hidden_dims=tuple(cfg_d["critic_hidden_dims"]),
        ).to(device)
        c.load_state_dict(payload["critic"])
        return c

    critic1 = _new_critic()
    critic2 = _new_critic() if cfg.use_twin_target_critic else None
    if critic2 is not None:
        # Small symmetry-breaking perturbation on the final layer so twin critics diversify cleanly
        with torch.no_grad():
            g_pert = torch.Generator(device=device).manual_seed(int(cfg.seed) + 999)
            critic2[-1].weight.add_(1e-3 * torch.randn(critic2[-1].weight.shape, generator=g_pert, device=device))

    tgt1 = copy.deepcopy(critic1).eval()
    tgt2 = copy.deepcopy(critic2).eval() if critic2 is not None else None
    for p in tgt1.parameters():
        p.requires_grad_(False)
    if tgt2 is not None:
        for p in tgt2.parameters():
            p.requires_grad_(False)

    wm_env = TaskWorldModelEnv(
        dynamics=bundle.dynamics,
        representation=rep,
        fk=tmp_env.fk,
        default_joint_pos=tmp_env.default_joint_pos,
        soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
        posture_weights=tmp_env.posture_weights,
        reward_cfg=bundle.env_cfg.reward,
        history_length=bundle.history_length,
        amp_module=bundle.amp_module,
        use_phase_clock_obs=False,
        actor_uses_context=True,
        latent_dynamics=bundle.latent_dynamics,
        use_torch_compile=cfg.use_torch_compile,
    )

    actor = bundle.actor.train()
    actor.obs_normalizer.eval()
    actor.cmd_normalizer.eval()
    for p in actor.parameters():
        p.requires_grad_(True)
    for p in actor.obs_normalizer.parameters():
        p.requires_grad_(False)
    for p in actor.cmd_normalizer.parameters():
        p.requires_grad_(False)

    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    for mod in (bundle.dynamics, bundle.latent_dynamics, slow_enc, fast_enc, rep):
        mod.eval()
        mod.requires_grad_(False)
    if bundle.amp_module is not None:
        bundle.amp_module.discriminator.eval()
        bundle.amp_module.discriminator.requires_grad_(False)

    actor_params = [p for p in actor.parameters() if p.requires_grad]
    critic_mods = [critic1] + ([critic2] if critic2 is not None else [])
    critic_params = [p for m in critic_mods for p in m.parameters()]
    actor_opts = _build_q1_optimizers([actor], cfg.actor_lr, betas=(0.9, cfg.beta2), device=device)
    critic_opts = _build_q1_optimizers(critic_mods, cfg.critic_lr, device=device)
    v_max = wm_env.max_step_reward / (1.0 - cfg.gamma)

    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)
    H_a = int(bundle.history_length)
    b_new = int(round(cfg.bptt_batch * cfg.new_start_fraction))
    b_rts = (
        int(round(cfg.bptt_batch * cfg.sim_rts_start_fraction))
        if (sim_rts_pool is not None and cfg.sim_rts_start_fraction > 0.0)
        else 0
    )
    b_old = cfg.bptt_batch - b_new - b_rts
    b_sim_total = b_old + b_rts

    gen = torch.Generator(device=device).manual_seed(int(cfg.seed))
    anc_gen = torch.Generator(device=device).manual_seed(int(cfg.seed) + 3333)
    anchor_fn = (
        _make_sim_anchor_fn(
            bundle,
            ref_bundle,
            rep,
            hist_pool,
            sim_rts_pool,
            anchor_batch=cfg.anchor_batch,
            anchor_sim_rts_fraction=cfg.anchor_sim_rts_fraction,
            min_age=cfg.min_age,
            align_slow_anchor=cfg.align_slow_anchor,
            slow_interval=cfg.slow_interval,
            gen=anc_gen,
            device=device,
        )
        if cfg.anchor_weight > 0.0
        else None
    )

    is_cuda = str(device).startswith("cuda")
    use_amp = is_cuda

    def _sample_starts_td() -> TensorDict:
        parts = []
        if b_old > 0:
            parts.append(
                sample_bptt_starts(
                    hist_pool, b_old, L_s, L_f, H_a, cfg.min_age, True, gen,
                    align_slow_anchor=cfg.align_slow_anchor, slow_interval=cfg.slow_interval,
                )
            )
        if b_rts > 0 and sim_rts_pool is not None:
            parts.append(
                sample_bptt_starts(
                    sim_rts_pool, b_rts, L_s, L_f, H_a, cfg.min_age, True, gen,
                    align_slow_anchor=cfg.align_slow_anchor, slow_interval=cfg.slow_interval,
                )
            )
        if b_new > 0:
            parts.append(
                sample_bptt_starts(
                    new_pool, b_new, L_s, L_f, H_a, cfg.min_age, True, gen,
                    align_slow_anchor=cfg.align_slow_anchor, slow_interval=cfg.slow_interval,
                )
            )
        st = {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}
        with torch.no_grad():
            eh = add_encoder_sensor_noise(
                st["enc_history"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std
            )
            fh = add_encoder_sensor_noise(
                st["fast_enc_history"], rep, fast_enc.cfg.torque_noise_std, fast_enc.cfg.imu_acc_noise_std
            )
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                z_s = slow_enc(eh, st["enc_valid_mask"]).float().detach()
                z_f = fast_enc(fh, st["fast_enc_valid_mask"]).float().detach()
        return TensorDict(
            {
                "state": st["state"],
                "prev_action": st["prev_action"],
                "command": st["command"],
                "sensor_window": st["sensor_window"],
                "pad_mask": st["pad_mask"],
                "z_slow": z_s,
                "z_fast": z_f,
                "sim_ctx": torch.cat([z_s, z_f], dim=-1),
            },
            batch_size=[cfg.bptt_batch],
            device=device,
        )

    def _eval_target_v(critic_obs: torch.Tensor) -> torch.Tensor:
        v1 = tgt1(critic_obs).clamp(max=v_max)
        if tgt2 is not None:
            v2 = tgt2(critic_obs).clamp(max=v_max)
            return torch.minimum(v1, v2) if cfg.twin_reduce == "min" else 0.5 * (v1 + v2)
        return v1

    def _fit_critics_from_rollout(
        rollout: list[TensorDict],
        last_obs: TensorDict,
        *,
        sync_target: bool = False,
        is_warmup: bool = False,
    ) -> float:
        steps_td = torch.stack(rollout)
        with torch.no_grad():
            if is_warmup:
                # During warmup, bootstrap from online critic1 directly (no stale target lag)
                vals_tgt = critic1(steps_td["critic"]).clamp(max=v_max)
                last_v_tgt = critic1(last_obs["critic"]).clamp(max=v_max)
            else:
                vals_tgt = _eval_target_v(steps_td["critic"])
                last_v_tgt = _eval_target_v(last_obs["critic"])
            old_v1 = critic1(steps_td["critic"]).clamp(max=v_max)
            old_v2 = critic2(steps_td["critic"]).clamp(max=v_max) if critic2 is not None else None
        returns = gae_returns(
            vals_tgt,
            last_v_tgt,
            steps_td["reward"].unsqueeze(-1),
            steps_td["done"].unsqueeze(-1),
            cfg.gamma,
            cfg.lam,
        ).clamp(max=v_max)

        flat_c = steps_td["critic"].reshape(-1, steps_td["critic"].shape[-1])
        flat_r = returns.reshape(-1, 1)
        flat_ov1 = old_v1.reshape(-1, 1)
        flat_ov2 = old_v2.reshape(-1, 1) if old_v2 is not None else None

        use_clip = (not is_warmup) and bool(cfg.use_clipped_value_loss)
        for cm in critic_mods:
            cm.requires_grad_(True)
        n_c = flat_c.shape[0]
        mb = max(1, n_c // cfg.critic_minibatches)
        last_loss = 0.0
        for _ in range(cfg.critic_epochs):
            perm = torch.randperm(n_c, generator=gen, device=device)
            for i in range(0, n_c, mb):
                ii = perm[i : i + mb]
                with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                    p1 = critic1(flat_c[ii]).float()
                    if use_clip:
                        p1_c = flat_ov1[ii] + (p1 - flat_ov1[ii]).clamp(-cfg.value_clip_param, cfg.value_clip_param)
                        l1 = 0.5 * torch.maximum((p1 - flat_r[ii]).pow(2), (p1_c - flat_r[ii]).pow(2)).mean()
                    else:
                        l1 = 0.5 * (p1 - flat_r[ii]).pow(2).mean()
                    c_loss = l1
                    if critic2 is not None and flat_ov2 is not None:
                        p2 = critic2(flat_c[ii]).float()
                        if use_clip:
                            p2_c = flat_ov2[ii] + (p2 - flat_ov2[ii]).clamp(-cfg.value_clip_param, cfg.value_clip_param)
                            l2 = 0.5 * torch.maximum((p2 - flat_r[ii]).pow(2), (p2_c - flat_r[ii]).pow(2)).mean()
                        else:
                            l2 = 0.5 * (p2 - flat_r[ii]).pow(2).mean()
                        c_loss = l1 + l2
                _optimize_step(critic_opts, c_loss, critic_params, max_norm=cfg.grad_clip_norm)
                last_loss = float(l1.detach().item())

        # Polyak EMA target update (hard sync during warmup)
        tau = 1.0 if (sync_target or is_warmup) else float(cfg.target_ema_tau)
        with torch.no_grad():
            for pt, p in zip(tgt1.parameters(), critic1.parameters(), strict=True):
                pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
            if tgt2 is not None and critic2 is not None:
                for pt, p in zip(tgt2.parameters(), critic2.parameters(), strict=True):
                    pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
        return last_loss

    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    train_wall_s = 0.0
    rollout_wall_s = 0.0
    imagined_transitions = 0
    peak_vram_mb = 0.0

    def _sync_vram() -> None:
        nonlocal peak_vram_mb
        if is_cuda:
            peak_vram_mb = max(peak_vram_mb, torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))

    saved_callbacks: dict[str, Any] = {}
    if save_callback is not None and 0 in save_steps:
        actor.eval()
        saved_callbacks["step0"] = save_callback(
            0,
            bundle,
            critic1,
            {
                "step": 0,
                "imagined_transitions": 0,
                "train_wall_s": 0.0,
                "train_throughput_tps": 0.0,
                "peak_vram_mb": round(peak_vram_mb, 1),
            },
        )
        actor.train()
        actor.obs_normalizer.eval()
        actor.cmd_normalizer.eval()

    # 1. Critic pre-calibration warmup on frozen Post-WM (strictly counted in transitions & wall time!)
    warmup_losses: list[float] = []
    if cfg.critic_warmup_steps > 0:
        if is_cuda:
            torch.cuda.synchronize(device)
        t_w0 = time.perf_counter()
        for w_idx in range(cfg.critic_warmup_steps):
            td_start = _sample_starts_td()
            with torch.no_grad():
                obs = wm_env.reset(td_start)
                rollout = []
                for _ in range(cfg.critic_horizon):
                    with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                        actions = actor(obs).float()
                    next_obs, reward, term_prob, _, _ = wm_env.step(actions)
                    rollout.append(
                        TensorDict(
                            {"critic": obs["critic"], "reward": reward, "done": term_prob},
                            batch_size=reward.shape,
                        )
                    )
                    obs = next_obs
            imagined_transitions += cfg.bptt_batch * cfg.critic_horizon
            wl = _fit_critics_from_rollout(rollout, obs, sync_target=True, is_warmup=True)
            warmup_losses.append(round(wl, 5))
        if is_cuda:
            torch.cuda.synchronize(device)
        train_wall_s += time.perf_counter() - t_w0
        _sync_vram()

    # 2. Main Short-Horizon BPTT + Twin/EMA Target Critic loop
    logs: list[dict[str, Any]] = []
    for step in range(1, cfg.bptt_steps + 1):
        if is_cuda:
            torch.cuda.synchronize(device)
        t_s0 = time.perf_counter()

        td_start = _sample_starts_td()
        obs = wm_env.reset(td_start)
        rollout: list[TensorDict] = []

        # Differentiable short-horizon rollout (t = 0 .. actor_horizon - 1)
        diff_rewards: list[torch.Tensor] = []
        diff_terms: list[torch.Tensor] = []
        diff_next_vals: list[torch.Tensor] = []
        for t in range(cfg.actor_horizon):
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                actions = actor(obs).float()
            next_obs, reward, term_prob, _, _ = wm_env.step(actions)
            rollout.append(
                TensorDict(
                    {"critic": obs["critic"], "reward": reward, "done": term_prob},
                    batch_size=reward.shape,
                ).detach()
            )
            diff_rewards.append(reward)
            diff_terms.append(term_prob)
            if cfg.use_lambda_actor_return or t == cfg.actor_horizon - 1:
                v_next = _eval_target_v(next_obs["critic"]).squeeze(-1)
                diff_next_vals.append(v_next)
            obs = next_obs

        # Compute differentiable actor return (λ-return or terminal-bootstrap short-horizon return)
        if cfg.use_lambda_actor_return:
            # Differentiable Dreamer/TD(λ) return over actor_horizon steps!
            # G_H = V_tgt(s_H); G_t = r_t + gamma * (1 - p_t) * ((1 - lam) * V_tgt(s_{t+1}) + lam * G_{t+1})
            g_ret = diff_next_vals[-1]
            for t in reversed(range(cfg.actor_horizon)):
                not_done = 1.0 - diff_terms[t]
                v_tp1 = diff_next_vals[t]
                if t == cfg.actor_horizon - 1:
                    g_ret = diff_rewards[t] + cfg.gamma * not_done * v_tp1
                else:
                    g_ret = diff_rewards[t] + cfg.gamma * not_done * (
                        (1.0 - cfg.actor_lam) * v_tp1 + cfg.actor_lam * g_ret
                    )
            ret = g_ret
            survival_end = torch.ones_like(ret)
            for tp in diff_terms:
                survival_end = survival_end * (1.0 - tp)
        else:
            ret = torch.zeros(cfg.bptt_batch, device=device)
            survival_end = torch.ones_like(ret)
            for t in range(cfg.actor_horizon):
                ret = ret + (cfg.gamma ** t) * survival_end * diff_rewards[t]
                survival_end = survival_end * (1.0 - diff_terms[t])
            ret = ret + (cfg.gamma ** cfg.actor_horizon) * diff_next_vals[-1] * survival_end

        loss_rl = (-ret).mean()

        # Action anchoring on SIM replay ONLY (identical to existing BPTT)
        loss_anc = torch.zeros((), device=device)
        if cfg.anchor_weight > 0.0 and anchor_fn is not None:
            td_cur, a_ref = anchor_fn()
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                a_cur = actor(td_cur).float()
            loss_anc = (a_cur - a_ref).pow(2).mean()

        loss_actor = loss_rl + cfg.anchor_weight * loss_anc
        _optimize_step(
            actor_opts, loss_actor, actor_params, max_norm=cfg.grad_clip_norm, clip_value=cfg.grad_clip_value
        )

        # Continue detached rollout from actor_horizon..critic_horizon so Critic gets full 24-step GAE!
        rem_steps = cfg.critic_horizon - cfg.actor_horizon
        if rem_steps > 0:
            with torch.no_grad():
                # Detach WM internal states so zero graph lingers
                wm_env.aux_state = wm_env.aux_state.detach()
                wm_env.rep_state = wm_env.rep_state.detach()
                wm_env.joint_state = wm_env.joint_state.detach()
                wm_env.last_actions = wm_env.last_actions.detach()
                wm_env.sim_ctx = wm_env.sim_ctx.detach()
                if wm_env.z_fast is not None:
                    wm_env.z_fast = wm_env.z_fast.detach()
                if wm_env._prev_amp_feat is not None:
                    wm_env._prev_amp_feat = wm_env._prev_amp_feat.detach()
                if wm_env.history_length > 1:
                    wm_env._past_sensors = wm_env._past_sensors.detach()
                wm_env._latest_sensor = wm_env._latest_sensor.detach()
                obs = wm_env.get_observations()
                for _ in range(rem_steps):
                    with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                        actions = actor(obs).float()
                    next_obs, reward, term_prob, _, _ = wm_env.step(actions)
                    rollout.append(
                        TensorDict(
                            {"critic": obs["critic"], "reward": reward, "done": term_prob},
                            batch_size=reward.shape,
                        )
                    )
                    obs = next_obs

        last_c_loss = _fit_critics_from_rollout(rollout, obs, sync_target=False)

        if is_cuda:
            torch.cuda.synchronize(device)
        dt_s = time.perf_counter() - t_s0
        train_wall_s += dt_s
        rollout_wall_s += dt_s
        imagined_transitions += cfg.bptt_batch * cfg.critic_horizon
        _sync_vram()

        tps = imagined_transitions / max(train_wall_s, 1e-6)
        if step in (1, cfg.bptt_steps // 2, cfg.bptt_steps) or step in save_steps:
            logs.append(
                {
                    "step": int(step),
                    "imagined_transitions": int(imagined_transitions),
                    "train_wall_s": round(train_wall_s, 3),
                    "train_throughput_tps": round(tps, 1),
                    "peak_vram_mb": round(peak_vram_mb, 1),
                    "img_return": round(float(ret.detach().mean().item()), 4),
                    "img_return_old": round(float(ret[:b_sim_total].detach().mean().item()), 4) if b_sim_total > 0 else 0.0,
                    "img_return_new": round(float(ret[b_sim_total:].detach().mean().item()), 4) if b_new > 0 else 0.0,
                    "anchor_mse": round(float(loss_anc.detach().item()), 5),
                    "critic_loss": round(last_c_loss, 5),
                    "survival_end": round(float(survival_end.detach().mean().item()), 4),
                }
            )

        if save_callback is not None and step in save_steps:
            actor.eval()
            meta = {
                "step": int(step),
                "imagined_transitions": int(imagined_transitions),
                "train_wall_s": round(train_wall_s, 3),
                "train_throughput_tps": round(tps, 1),
                "peak_vram_mb": round(peak_vram_mb, 1),
                "img_return": round(float(ret.detach().mean().item()), 4),
                "anchor_mse": round(float(loss_anc.detach().item()), 5),
                "critic_loss": round(last_c_loss, 5),
            }
            saved_callbacks[f"step{step}"] = save_callback(step, bundle, critic1, meta)
            actor.train()
            actor.obs_normalizer.eval()
            actor.cmd_normalizer.eval()

    return {
        "train_wall_s": round(train_wall_s, 3),
        "imagined_transitions": int(imagined_transitions),
        "train_throughput_tps": round(imagined_transitions / max(train_wall_s, 1e-6), 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "warmup_critic_losses": warmup_losses,
        "bptt_critic_log": logs,
        "saved_callbacks": saved_callbacks,
        "critic": critic1,
        "critic2": critic2,
    }


# ---------------------------------------------------------------------------
# 6. Closed-Loop Target-Load Imagined vs Real-Style Return Gap Diagnostic
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_target_policy_imagined_vs_real_gap(
    bundle,
    rep,
    tmp_env,
    condition: str,
    cfg: RealStyleSimCfg = RealStyleSimCfg(),
    *,
    horizon: int = 24,
    gamma: float = 0.99,
    seed: int = 777,
    device: str = "cuda:0",
    cached_model=None,
) -> dict[str, Any]:
    """Evaluate CURRENT policy's closed-loop imagined return vs true real-style return on target load.

    Unlike open-loop fixed-action probes, this directly detects policy model-exploitation
    on the target load by rolling out the CURRENT policy closed-loop inside BOTH:
      (A) frozen `TaskWorldModelEnv` (starting from exact real-style state + encoder context), and
      (B) true 200 Hz `RealStyleQ1Stepper` physics from the exact same start states,
    scoring both with the identical `compute_q1_task_reward` (+ optional AMP) over `horizon` steps.
    """
    model = cached_model if cached_model is not None else build_realstyle_mjmodel(condition, cfg=cfg, include_visuals=False)
    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    dyn = bundle.dynamics.eval()
    ldyn = bundle.latent_dynamics.eval()

    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)
    h_len = int(bundle.history_length)
    ctx_int = max(1, int(slow_enc.cfg.context_update_interval_steps))
    act_scale = float(bundle.env_cfg.action_scale)
    bound = float(bundle.env_cfg.action_bound)
    actor_uses_ctx = getattr(actor, "context_dim", 0) > 0

    reg_list = ("fwd_05", "fwd_08", "bwd_04", "lat_l", "lat_r", "start_stop_fwd", "cmd_switch_omni")
    pick_steps = (80, 145)

    wm_env = TaskWorldModelEnv(
        dynamics=dyn,
        representation=rep,
        fk=tmp_env.fk,
        default_joint_pos=tmp_env.default_joint_pos,
        soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
        posture_weights=tmp_env.posture_weights,
        reward_cfg=bundle.env_cfg.reward,
        history_length=h_len,
        amp_module=None,  # Pure task reward for clean 1:1 comparison with real physics
        use_phase_clock_obs=False,
        actor_uses_context=actor_uses_ctx,
        latent_dynamics=ldyn,
        use_torch_compile=False,
    )

    wm_rets: list[float] = []
    real_rets: list[float] = []
    norm_factor = float(sum(gamma ** k for k in range(horizon)))
    fork_devs = [device] if str(device).startswith("cuda") else []
    with torch.random.fork_rng(devices=fork_devs):
        torch.manual_seed(int(seed) + 5555)
        if str(device).startswith("cuda"):
            torch.cuda.manual_seed_all(int(seed) + 5555)
        for ri, reg in enumerate(reg_list):
            stepper = RealStyleQ1Stepper(model, cfg=cfg, seed=seed + ri * 31)
            stepper.reset()
            cmds = make_realstyle_eval_schedule(reg, 220)
            obs72_0, enc97_0, _, _ = stepper.get_onboard_obs(allow_stale=False)
            hist = torch.from_numpy(obs72_0).to(device).view(1, 1, 72).repeat(1, h_len, 1)
            enc_hist = torch.from_numpy(enc97_0).to(device).view(1, 1, 97).repeat(1, L_s, 1)
            enc_mask = torch.zeros((1, L_s), dtype=torch.bool, device=device)
            enc_mask[:, -1] = True
            z_slow = torch.zeros((1, slow_enc.output_dim), device=device)
            smoother = CausalContextSmoother(
                1,
                slow_enc.output_dim,
                enabled=slow_enc.cfg.context_smoothing_enabled,
                beta=slow_enc.cfg.context_smoothing_beta,
                num_anchors=slow_enc.cfg.context_smoothing_num_anchors,
                device=device,
            )
            ctx_steps = 0
            ctx_need = True

            snaps: list[dict[str, Any]] = []
            for t in range(220):
                obs72_t, enc97_t, _, _ = stepper.get_onboard_obs(allow_stale=(t > 0))
                if t > 0:
                    hist = torch.cat([hist[:, 1:], torch.from_numpy(obs72_t).to(device).view(1, 1, 72)], dim=1)
                    enc_hist = torch.cat([enc_hist[:, 1:], torch.from_numpy(enc97_t).to(device).view(1, 1, 97)], dim=1)
                    enc_mask = torch.cat([enc_mask[:, 1:], torch.ones((1, 1), dtype=torch.bool, device=device)], dim=1)
                if ctx_need or ctx_steps >= ctx_int:
                    z_slow = smoother.push_and_compute(torch.tensor([0], device=device), slow_enc(enc_hist, enc_mask).float())
                    ctx_steps = 0
                    ctx_need = False
                z_fast = fast_enc(enc_hist[:, -L_f:], enc_mask[:, -L_f:]).float()
                cmd_t = torch.from_numpy(cmds[t]).to(device).view(1, 3)
                td_d = {"history": hist, "command": cmd_t}
                if actor_uses_ctx:
                    td_d["context"] = torch.cat([z_slow, z_fast], dim=-1)
                act_t = actor(TensorDict(td_d, batch_size=[1], device=device)).float()[0].cpu().numpy()
                act_t = np.clip(act_t, -bound, bound)

                pre_s57 = stepper.get_true_state57()
                pre_last_act = stepper.last_action.copy()
                res = stepper.step_50hz(act_t, action_scale=act_scale, action_bound=bound)
                post_s57 = stepper.get_true_state57()
                ctx_steps += 1

                # Score true real-style post-step reward using identical compute_q1_task_reward
                s_post_t = torch.from_numpy(post_s57).to(device).unsqueeze(0)
                rep_post = rep.represent(s_post_t)
                aux_post = rep.extract_aux_state(s_post_t)
                r_true_t, _ = compute_q1_task_reward(
                    aux_state=aux_post,
                    rep_state=rep_post,
                    action=torch.from_numpy(act_t.astype(np.float32)).to(device).unsqueeze(0),
                    last_action=torch.from_numpy(pre_last_act.astype(np.float32)).to(device).unsqueeze(0),
                    cmd=cmd_t,
                    fk=tmp_env.fk,
                    default_joint_pos=tmp_env.default_joint_pos,
                    soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
                    posture_weights=tmp_env.posture_weights,
                    cfg=bundle.env_cfg.reward,
                    dt=0.02,
                )
                snaps.append(
                    {
                        "s57": pre_s57,
                        "last_action": pre_last_act.astype(np.float32),
                        "hist": hist.clone(),
                        "z_slow": z_slow.clone(),
                        "z_fast": z_fast.clone(),
                        "cmd": cmds[t].copy(),
                        "r_true": float(r_true_t[0].item()),
                        "terminated": bool(res["terminated"]),
                    }
                )
                if res["terminated"]:
                    break

            for t0 in pick_steps:
                if t0 + horizon > len(snaps):
                    continue
                sp = snaps[t0]
                # True closed-loop discounted return (survival masked on fall)
                r_real = 0.0
                alive = 1.0
                for k in range(horizon):
                    r_real += (gamma ** k) * alive * snaps[t0 + k]["r_true"]
                    if snaps[t0 + k]["terminated"]:
                        alive = 0.0

                # Imagined closed-loop discounted return of CURRENT policy from exact same start state
                td0 = TensorDict(
                    {
                        "state": torch.from_numpy(sp["s57"]).to(device).unsqueeze(0),
                        "prev_action": torch.from_numpy(sp["last_action"]).to(device).unsqueeze(0),
                        "command": torch.from_numpy(sp["cmd"]).to(device).unsqueeze(0),
                        "sensor_window": sp["hist"],
                        "pad_mask": torch.zeros((1, h_len), dtype=torch.bool, device=device),
                        "z_slow": sp["z_slow"],
                        "z_fast": sp["z_fast"],
                        "sim_ctx": torch.cat([sp["z_slow"], sp["z_fast"]], dim=-1),
                    },
                    batch_size=[1],
                    device=device,
                )
                obs_i = wm_env.reset(td0)
                r_wm = 0.0
                surv_i = 1.0
                for k in range(horizon):
                    # Follow exact same command schedule over the horizon
                    wm_env.commands = torch.from_numpy(snaps[t0 + k]["cmd"]).to(device).unsqueeze(0)
                    obs_i = wm_env.get_observations()
                    a_i = actor(obs_i).float()
                    obs_i, _, tp_i, tr_i, _ = wm_env.step(a_i)
                    r_wm += (gamma ** k) * surv_i * float(tr_i[0].item())
                    surv_i *= float(1.0 - tp_i[0].item())

                wm_rets.append(r_wm)
                real_rets.append(r_real)

    if not wm_rets:
        return {
            "n_starts": 0,
            "horizon": horizon,
            "wm_mean_return": 0.0,
            "true_mean_return": 0.0,
            "signed_per_step_gap_wm_minus_true": 0.0,
            "abs_per_step_gap": 0.0,
        }

    w_arr = np.asarray(wm_rets, dtype=np.float64)
    r_arr = np.asarray(real_rets, dtype=np.float64)
    return {
        "n_starts": len(wm_rets),
        "horizon": int(horizon),
        "wm_mean_return": round(float(w_arr.mean()), 4),
        "true_mean_return": round(float(r_arr.mean()), 4),
        "signed_per_step_gap_wm_minus_true": round(float(np.mean((w_arr - r_arr) / norm_factor)), 4),
        "abs_per_step_gap": round(float(np.mean(np.abs(w_arr - r_arr) / norm_factor)), 4),
    }
