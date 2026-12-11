"""Standalone Q1 22-DoF Velocity Tracking Environment on mjlab / MuJoCo Warp.

Zero dependency on MotionLoader, motion_time, motion anchor, ReturnSampler, or latent BC.
Calls the exact same ``compute_q1_task_reward`` and ``compute_q1_hard_termination``
functions as ``TaskWorldModelEnv`` so real env and imagination are 100% aligned.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import mujoco
import torch
from mjlab.entity import Entity
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz
from supermimic.representations import GenCoordRepresentation, PROPRIO_NOISE_HALF_WIDTHS
from supermimic.utils.gencoord_helpers import compute_gencoord_state

from q1_supermimic.assets.q1_asset import (
    Q1_ACTION_BOUND,
    Q1_ACTION_SCALE,
    Q1_CANONICAL_JOINT_NAMES,
    Q1_EFFORT_LIMITS_CANON,
    Q1_FK_BODY_NAMES,
    Q1_INIT_POS_Z,
    get_q1_entity_cfg,
)
from q1_supermimic.env.q1_dr import Q1DRCfg, Q1DomainRandomizer, Q1RealStyleDRCfg, Q1RealStyleDRHandler
from q1_supermimic.env.task_reward import (
    Q1_POSTURE_WEIGHTS,
    Q1TaskRewardCfg,
    compute_phase_clock,
    compute_q1_hard_termination,
    compute_q1_task_reward,
)


@dataclass
class Q1VelocityEnvCfg:
    """Configuration for Q1 22-DoF nominal flat-terrain velocity tracking."""

    num_envs: int = 1024
    physics_dt: float = 0.005  # 200 Hz
    decimation: int = 4        # 50 Hz policy (step_dt = 0.02 s)
    episode_length_s: float = 20.0
    use_ideal_pd: bool = True
    include_visuals: bool = False

    # Action contract: q_target = q_default + action_scale * clamp(action, -action_bound, action_bound)
    action_scale: float = Q1_ACTION_SCALE
    action_bound: float = Q1_ACTION_BOUND

    # Velocity command ranges (root body frame [vx, vy, wz])
    cmd_vx_range: tuple[float, float] = (-0.6, 1.0)
    cmd_vy_range: tuple[float, float] = (-0.5, 0.5)
    cmd_wz_range: tuple[float, float] = (-0.8, 0.8)
    standing_cmd_prob: float = 0.15
    single_axis_cmd_prob: float = 0.30
    cmd_resample_interval_s: float = 6.0

    # Mild nominal reset randomization (plus training-only initial velocity diversity
    # so the World Model observes stepping & momentum recovery from iteration 1;
    # deterministic eval always resets at zero velocity).
    init_pos_z: float = Q1_INIT_POS_Z
    init_roll_pitch_noise: float = 0.04
    init_yaw_range: tuple[float, float] = (-math.pi, math.pi)
    init_joint_pos_noise: float = 0.12
    init_joint_vel_noise: float = 0.15
    init_vel_rand_prob: float = 0.50
    init_vx_noise: float = 0.45
    init_vy_noise: float = 0.25
    init_wz_noise: float = 0.40

    # MuJoCo Warp solver sizing
    nconmax: int = 48
    njmax: int = 200
    solver_iterations: int = 12
    ls_iterations: int = 30

    reward: Q1TaskRewardCfg = field(default_factory=Q1TaskRewardCfg)
    dr: Q1DRCfg = field(default_factory=Q1DRCfg)
    # Independent Real-Style hardware DR switch (default False -> zero change to legacy D_group)
    enable_realstyle_dr: bool = False
    realstyle_dr: Q1RealStyleDRCfg = field(default_factory=Q1RealStyleDRCfg)

    @property
    def step_dt(self) -> float:
        return self.physics_dt * self.decimation

    @property
    def max_episode_length(self) -> int:
        return int(round(self.episode_length_s / self.step_dt))


def make_q1_gencoord_representation(
    default_joint_pos: torch.Tensor,
    soft_joint_pos_limits: torch.Tensor,
    fk: ForwardKinematics,
    step_dt: float = 0.02,
    decimation: int = 4,
    device: str = "cuda:0",
) -> GenCoordRepresentation:
    """Build SuperMimic's vanilla GenCoordRepresentation for Q1 without MotionCommand."""
    num_joints = int(default_joint_pos.shape[0])
    assert num_joints == 22, f"Expected 22 joints for Q1, got {num_joints}"
    rep = GenCoordRepresentation(num_joints, default_joint_pos.to(device)).to(device)
    rep.actor_obs_mode = "proprio"
    rep.dt = step_dt
    rep.substep_coeff = (decimation + 1) / (2 * decimation)
    rep.fk = fk
    rep._soft_joint_pos_limits = soft_joint_pos_limits.to(device)
    rep.register_buffer(
        "_proprio_noise_bounds",
        rep.proprio_noise_bounds(num_joints, device),
        persistent=False,
    )
    return rep


class Q1VelocityEnv:
    """Vectorized GPU MuJoCo Warp velocity-tracking environment for Q1 (22 DoF)."""

    def __init__(self, cfg: Q1VelocityEnvCfg, device: str = "cuda:0") -> None:
        self.cfg = cfg
        self.device = device
        self.num_envs = cfg.num_envs
        self.num_joints = 22
        self.num_actions = 22
        self.step_dt = cfg.step_dt
        self.max_episode_length = cfg.max_episode_length

        scene_cfg = SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={
                "robot": get_q1_entity_cfg(
                    use_ideal_pd=cfg.use_ideal_pd,
                    include_visuals=cfg.include_visuals,
                )
            },
            num_envs=self.num_envs,
            env_spacing=2.0,
        )
        self.scene = Scene(scene_cfg, device=device)
        mj_model = self.scene.compile()

        sim_cfg = SimulationCfg(
            nconmax=cfg.nconmax,
            njmax=cfg.njmax,
            mujoco=MujocoCfg(
                timestep=cfg.physics_dt,
                iterations=cfg.solver_iterations,
                ls_iterations=cfg.ls_iterations,
            ),
        )
        self.sim = Simulation(num_envs=self.num_envs, cfg=sim_cfg, model=mj_model, device=device)
        self.scene.initialize(self.sim.mj_model, self.sim.model, self.sim.data)
        self.robot: Entity = self.scene["robot"]

        # Verify exact canonical 22-DoF joint ordering
        if tuple(self.robot.joint_names) != Q1_CANONICAL_JOINT_NAMES:
            raise RuntimeError(
                f"Joint name order mismatch!\nGot: {self.robot.joint_names}\n"
                f"Expected: {Q1_CANONICAL_JOINT_NAMES}"
            )

        # Differentiable FK for tracked feet & elbows (shared by task reward and AMP)
        fk_body_rows = torch.tensor(
            [self.robot.body_names.index(b) for b in Q1_FK_BODY_NAMES],
            dtype=torch.long,
            device=device,
        )
        self.fk = ForwardKinematics(
            self.sim.mj_model,
            self.robot.indexing.body_ids,
            self.robot.indexing.joint_q_adr,
            fk_body_rows,
            device=device,
        )

        self.default_joint_pos = self.robot.data.default_joint_pos[0].to(device).clone()  # (22,)
        self.soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[0].to(device).clone()  # (22, 2)
        self.hard_joint_pos_limits = self.robot.data.joint_pos_limits[0].to(device).clone()  # (22, 2)
        self.effort_limits = torch.tensor(Q1_EFFORT_LIMITS_CANON, dtype=torch.float32, device=device)
        self.posture_weights = torch.tensor(Q1_POSTURE_WEIGHTS, dtype=torch.float32, device=device)
        self.action_scale = torch.full((1, self.num_actions), cfg.action_scale, dtype=torch.float32, device=device)
        self.action_offset = self.default_joint_pos.unsqueeze(0).clone()

        # Resolve MuJoCo accelerometer sensor slice (specific force in pelvis IMU site frame)
        acc_sid = mujoco.mj_name2id(self.sim.mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "robot/imu_lin_acc")
        if acc_sid < 0:
            acc_sid = mujoco.mj_name2id(self.sim.mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_lin_acc")
        if acc_sid < 0:
            raise RuntimeError("Missing MuJoCo sensor 'imu_lin_acc' on Q1 model")
        self._imu_acc_adr = int(self.sim.mj_model.sensor_adr[acc_sid])

        # Optional physically consistent Moderate DR (fixed per env or per episode)
        self.dr: Q1DomainRandomizer | None = None
        if cfg.dr.enabled or cfg.dr.eval_preset is not None:
            dr_cfg_eff = cfg.dr
            if (
                cfg.enable_realstyle_dr
                and cfg.dr.eval_preset is None
                and cfg.dr.realstyle_base_friction_range is None
            ):
                dr_cfg_eff = replace(
                    cfg.dr,
                    realstyle_base_friction_range=cfg.realstyle_dr.floor_friction_base_range,
                )
            self.dr = Q1DomainRandomizer(self.sim, self.robot, dr_cfg_eff, device=device)
            self.dr.apply()

        # Optional CUDA-Graph-compatible 200 Hz Real-Style Hardware DR (isolated behind enable_realstyle_dr)
        self._ctrl_ids = self.robot.indexing.ctrl_ids.to(device=device, dtype=torch.long)
        self._joint_v_adr = self.robot.indexing.joint_v_adr.to(device=device, dtype=torch.long)
        self.realstyle_dr: Q1RealStyleDRHandler | None = None
        if cfg.enable_realstyle_dr:
            lfoot_bid = int(self.robot.indexing.body_ids[self.robot.body_names.index("left_ankle_roll_link")].item())
            rfoot_bid = int(self.robot.indexing.body_ids[self.robot.body_names.index("right_ankle_roll_link")].item())
            self.realstyle_dr = Q1RealStyleDRHandler(
                num_envs=self.num_envs,
                physics_dt=cfg.physics_dt,
                default_joint_pos=self.default_joint_pos,
                effort_limits=self.effort_limits,
                lfoot_bid=lfoot_bid,
                rfoot_bid=rfoot_bid,
                cfg=cfg.realstyle_dr,
                device=device,
            )

        # Runtime state buffers
        self.commands = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=device)
        self.gait_phase = torch.zeros(self.num_envs, dtype=torch.float32, device=device)
        self.last_action = torch.zeros((self.num_envs, self.num_actions), dtype=torch.float32, device=device)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.episode_id = torch.zeros(self.num_envs, dtype=torch.int32, device=device)
        self.robot_id = torch.arange(self.num_envs, dtype=torch.int32, device=device)
        self.cmd_timer = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self._cmd_resample_steps = max(1, int(round(cfg.cmd_resample_interval_s / self.step_dt)))
        self._fixed_commands: torch.Tensor | None = None

        # Telemetry & deployable sensor buffers from last control interval (200 -> 50 Hz mean)
        self.last_reward_terms: dict[str, torch.Tensor] = {}
        self.last_applied_torque = torch.zeros((self.num_envs, self.num_actions), dtype=torch.float32, device=device)

        # Always initialize physics into a valid reset pose (never buried at z=0)
        self.reset()

    def set_fixed_commands(self, commands: torch.Tensor | None) -> None:
        """Fix per-env commands ``(num_envs, 3)`` for deterministic evaluation, or None for random."""
        if commands is None:
            self._fixed_commands = None
        else:
            cmd = commands.to(device=self.device, dtype=torch.float32)
            if cmd.ndim == 1:
                cmd = cmd.unsqueeze(0).expand(self.num_envs, 3)
            self._fixed_commands = cmd.clone()
            self.commands.copy_(self._fixed_commands)

    def _sample_commands(self, env_ids: torch.Tensor) -> None:
        if self._fixed_commands is not None:
            self.commands[env_ids] = self._fixed_commands[env_ids]
            self.cmd_timer[env_ids] = 0
            return
        n = env_ids.numel()
        if n == 0:
            return
        lo_x, hi_x = self.cfg.cmd_vx_range
        lo_y, hi_y = self.cfg.cmd_vy_range
        lo_w, hi_w = self.cfg.cmd_wz_range
        vx = torch.empty(n, device=self.device).uniform_(lo_x, hi_x)
        vy = torch.empty(n, device=self.device).uniform_(lo_y, hi_y)
        wz = torch.empty(n, device=self.device).uniform_(lo_w, hi_w)
        cmd = torch.stack([vx, vy, wz], dim=-1)
        # Keep a fraction of pure single-axis commands (pure forward/back, lateral, turn)
        # so the policy cleanly disentangles vx, vy, wz control axes.
        u = torch.rand(n, device=self.device)
        stand_mask = u < self.cfg.standing_cmd_prob
        single_mask = (u >= self.cfg.standing_cmd_prob) & (
            u < self.cfg.standing_cmd_prob + self.cfg.single_axis_cmd_prob
        )
        if single_mask.any():
            axis = torch.randint(0, 3, (n,), device=self.device)
            keep = torch.nn.functional.one_hot(axis, num_classes=3).to(cmd.dtype)
            cmd = torch.where(single_mask.unsqueeze(-1), cmd * keep, cmd)
        cmd[stand_mask] = 0.0
        self.commands[env_ids] = cmd
        self.cmd_timer[env_ids] = 0

    def reset(self, env_ids: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
            self.sim.reset()
        self._reset_idx(env_ids)
        return self.get_observations()

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        n = env_ids.numel()
        if n == 0:
            return
        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] = self.scene.env_origins[env_ids]
        root_state[:, 2] += self.cfg.init_pos_z

        if self._fixed_commands is None:
            r = torch.empty(n, device=self.device).uniform_(-self.cfg.init_roll_pitch_noise, self.cfg.init_roll_pitch_noise)
            p = torch.empty(n, device=self.device).uniform_(-self.cfg.init_roll_pitch_noise, self.cfg.init_roll_pitch_noise)
            y = torch.empty(n, device=self.device).uniform_(*self.cfg.init_yaw_range)
            root_state[:, 3:7] = quat_from_euler_xyz(r, p, y)
            q = self.default_joint_pos.unsqueeze(0).expand(n, -1).clone()
            q += torch.empty_like(q).uniform_(-self.cfg.init_joint_pos_noise, self.cfg.init_joint_pos_noise)
            q = torch.clamp(q, self.soft_joint_pos_limits[:, 0], self.soft_joint_pos_limits[:, 1])
            qd = torch.empty_like(q).uniform_(-self.cfg.init_joint_vel_noise, self.cfg.init_joint_vel_noise)
        else:
            q = self.default_joint_pos.unsqueeze(0).expand(n, -1).clone()
            qd = torch.zeros_like(q)

        root_state[:, 7:13] = 0.0
        if self._fixed_commands is None and self.cfg.init_vel_rand_prob > 0.0:
            v_mask = (torch.rand(n, device=self.device) < self.cfg.init_vel_rand_prob).float()
            vx0 = torch.empty(n, device=self.device).uniform_(-0.30, self.cfg.init_vx_noise) * v_mask
            vy0 = torch.empty(n, device=self.device).uniform_(-self.cfg.init_vy_noise, self.cfg.init_vy_noise) * v_mask
            wz0 = torch.empty(n, device=self.device).uniform_(-self.cfg.init_wz_noise, self.cfg.init_wz_noise) * v_mask
            v_body0 = torch.stack([vx0, vy0, torch.zeros_like(vx0)], dim=-1)
            w_body0 = torch.stack([torch.zeros_like(wz0), torch.zeros_like(wz0), wz0], dim=-1)
            root_state[:, 7:10] = quat_apply(root_state[:, 3:7], v_body0)
            root_state[:, 10:13] = quat_apply(root_state[:, 3:7], w_body0)
        if self.dr is not None and self.cfg.dr.randomize_on_reset:
            self.dr.apply(env_ids)

        self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)
        self.robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)
        if self.realstyle_dr is not None:
            self.sim.data.qfrc_applied[env_ids, :] = 0.0
        self.sim.forward()
        self.scene.update(0.0)
        if self.realstyle_dr is not None:
            d_r = self.robot.data
            a_raw = self.sim.data.sensordata[env_ids, self._imu_acc_adr : self._imu_acc_adr + 3]
            self.realstyle_dr.reset_envs(
                env_ids,
                q_true=d_r.joint_pos[env_ids],
                dq_true=d_r.joint_vel[env_ids],
                w_true=d_r.root_link_ang_vel_b[env_ids],
                a_true=a_raw,
                quat_true=d_r.root_link_quat_w[env_ids],
            )

        self.last_action[env_ids] = 0.0
        self.last_applied_torque[env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        self.episode_id[env_ids] += 1
        if self._fixed_commands is None:
            self.gait_phase[env_ids] = torch.rand(n, device=self.device)
        else:
            self.gait_phase[env_ids] = 0.0
        self._sample_commands(env_ids)

    def get_full_state(self) -> torch.Tensor:
        """Return GenCoord full_state ``(num_envs, 57)``:
        ``[root_pos(3), root_quat(4), qj(22), root_lin_vel_w(3), root_ang_vel_w(3), vj(22)]``.
        """
        d = self.robot.data
        root_pos = d.root_link_pos_w - self.scene.env_origins
        return torch.cat(
            [
                root_pos,
                d.root_link_quat_w,
                d.joint_pos,
                d.root_link_lin_vel_w,
                d.root_link_ang_vel_w,
                d.joint_vel,
            ],
            dim=-1,
        )

    def get_actor_proprio(self) -> torch.Tensor:
        """Return deploy-shape proprio ``(num_envs, 72)``:
        ``[projected_gravity(3), base_ang_vel(3), qj - q_def(22), vj(22), last_action(22)]``.
        """
        if self.realstyle_dr is not None:
            return self.realstyle_dr.get_actor_proprio(self.last_action)
        d = self.robot.data
        return torch.cat(
            [
                d.projected_gravity_b,
                d.root_link_ang_vel_b,
                d.joint_pos - self.default_joint_pos.unsqueeze(0),
                d.joint_vel,
                self.last_action,
            ],
            dim=-1,
        )

    def get_imu_accel(self) -> torch.Tensor:
        """Return accelerometer specific force ``(num_envs, 3)`` at ``imu_in_pelvis``."""
        if self.realstyle_dr is not None:
            return self.realstyle_dr.last_4sub_acc_mean.clone()
        return self.sim.data.sensordata[:, self._imu_acc_adr : self._imu_acc_adr + 3].clone()

    def get_pre_200hz_sensors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return instantaneous 200 Hz sensor tuple ``(q, dq, w_b, a_b, quat)`` for offline SIM_RTS."""
        if self.realstyle_dr is not None:
            rs = self.realstyle_dr
            return (
                rs.cur_q.clone(),
                rs.cur_dq.clone(),
                rs.cur_w_b.clone(),
                rs.cur_a_b.clone(),
                rs.cur_quat.clone(),
            )
        d = self.robot.data
        return (
            d.joint_pos.clone(),
            d.joint_vel.clone(),
            d.root_link_ang_vel_b.clone(),
            self.get_imu_accel(),
            d.root_link_quat_w.clone(),
        )

    def get_observations(self) -> dict[str, torch.Tensor]:
        return {
            "full_state": self.get_full_state(),
            "actor": self.get_actor_proprio(),
            "motor_torque": self.last_applied_torque.clone(),
            "imu_accel": self.get_imu_accel(),
            "command": self.commands.clone(),
            "timestamp": self.episode_length_buf.float() * self.step_dt,
            "episode_id": self.episode_id.clone(),
            "robot_id": self.robot_id.clone(),
            "gait_phase": self.gait_phase.clone(),
            "phase_clock": compute_phase_clock(self.gait_phase, self.commands),
        }

    def step(
        self, raw_actions: torch.Tensor, *, capture_200hz: bool = False
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Step physics by ``decimation`` substeps (200 Hz -> 50 Hz) and auto-reset done envs.

        Returns ``(next_obs, reward, terminated, truncated, extras)``.
        ``extras["post_step_full_state"]`` holds the true post-step state BEFORE auto-reset
        (for exact 1-step transition / AMP / WM verification).
        When ``capture_200hz=True``, ``extras["sub_200hz"]`` holds GPU tensors of shape
        ``(num_envs, decimation, ...)`` for offline SIM_RTS reconstruction (never used online).
        """
        actions = torch.clamp(raw_actions.to(device=self.device, dtype=torch.float32), -self.cfg.action_bound, self.cfg.action_bound)
        prev_action = self.last_action.clone()
        pre_step_cmd = self.commands.clone()

        q_target = self.default_joint_pos.unsqueeze(0) + self.cfg.action_scale * actions
        max_tau = torch.zeros_like(actions)
        tau_sum = torch.zeros_like(actions)
        if capture_200hz:
            dec = int(self.cfg.decimation)
            sub_q = torch.empty((self.num_envs, dec, self.num_actions), dtype=torch.float32, device=self.device)
            sub_dq = torch.empty((self.num_envs, dec, self.num_actions), dtype=torch.float32, device=self.device)
            sub_w_b = torch.empty((self.num_envs, dec, 3), dtype=torch.float32, device=self.device)
            sub_a_b = torch.empty((self.num_envs, dec, 3), dtype=torch.float32, device=self.device)
            sub_quat = torch.empty((self.num_envs, dec, 4), dtype=torch.float32, device=self.device)
        if self.realstyle_dr is None:
            for s_idx in range(self.cfg.decimation):
                self.robot.set_joint_position_target(q_target)
                self.scene.write_data_to_sim()
                self.sim.step()
                self.scene.update(self.cfg.physics_dt)
                cur_tau = self.robot.data.actuator_force
                tau_sum = tau_sum + cur_tau
                max_tau = torch.maximum(max_tau, cur_tau.abs())
                if capture_200hz:
                    d_sub = self.robot.data
                    sub_q[:, s_idx] = d_sub.joint_pos
                    sub_dq[:, s_idx] = d_sub.joint_vel
                    sub_w_b[:, s_idx] = d_sub.root_link_ang_vel_b
                    sub_a_b[:, s_idx] = self.get_imu_accel()
                    sub_quat[:, s_idx] = d_sub.root_link_quat_w
            # Actual actuator-applied torque aggregated from 200 Hz substeps to 50 Hz via mean
            self.last_applied_torque = tau_sum / float(self.cfg.decimation)
        else:
            rs = self.realstyle_dr
            rs.snapshot_prev_frame()
            acc_sum = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
            q_m = dq_m = w_m = a_m = quat_m = g_b_m = None
            for s_idx in range(self.cfg.decimation):
                d_cur = self.robot.data
                tau_act, tau_fric = rs.substep_actuate(q_target, d_cur.joint_pos, d_cur.joint_vel)
                self.sim.data.ctrl[:, self._ctrl_ids] = tau_act
                self.sim.data.qfrc_applied[:, self._joint_v_adr] = -tau_fric
                self.sim.step()
                self.scene.update(self.cfg.physics_dt)
                d_sub = self.robot.data
                a_true = self.sim.data.sensordata[:, self._imu_acc_adr : self._imu_acc_adr + 3]
                q_m, dq_m, w_m, a_m, quat_m, g_b_m, tau_m = rs.substep_sense(
                    q_true=d_sub.joint_pos,
                    dq_true=d_sub.joint_vel,
                    w_true=d_sub.root_link_ang_vel_b,
                    a_true=a_true,
                    quat_true=d_sub.root_link_quat_w,
                    cfrc_ext=self.sim.data.cfrc_ext,
                )
                tau_sum = tau_sum + tau_m
                acc_sum = acc_sum + a_m
                max_tau = torch.maximum(max_tau, tau_act.abs())
                if capture_200hz:
                    sub_q[:, s_idx] = q_m
                    sub_dq[:, s_idx] = dq_m
                    sub_w_b[:, s_idx] = w_m
                    sub_a_b[:, s_idx] = a_m
                    sub_quat[:, s_idx] = quat_m
            inv_dec = 1.0 / float(self.cfg.decimation)
            self.last_applied_torque = tau_sum * inv_dec
            assert q_m is not None and dq_m is not None and w_m is not None and a_m is not None and quat_m is not None and g_b_m is not None
            rs.finalize_step(
                q_m=q_m,
                dq_m=dq_m,
                w_m=w_m,
                a_m=a_m,
                quat_m=quat_m,
                g_b_m=g_b_m,
                acc_4sub_mean=acc_sum * inv_dec,
                tau_4sub_mean=self.last_applied_torque,
            )
        self.last_action = actions.clone()
        self.episode_length_buf += 1
        self.cmd_timer += 1
        if self.cfg.reward.use_gait_phase_reward:
            self.gait_phase = (self.gait_phase + self.cfg.reward.gait_freq * self.step_dt) % 1.0
        post_gait_phase = self.gait_phase.clone()

        # Post-step state BEFORE reset (exact match with TaskWorldModelEnv.step!)
        post_full_state = self.get_full_state()
        post_aux = post_full_state[:, :7]
        post_rep = compute_gencoord_state(post_full_state)

        # Shared single-source task reward and hard termination
        reward, reward_terms = compute_q1_task_reward(
            aux_state=post_aux,
            rep_state=post_rep,
            action=actions,
            last_action=prev_action,
            cmd=pre_step_cmd,
            fk=self.fk,
            default_joint_pos=self.default_joint_pos,
            soft_joint_pos_limits=self.soft_joint_pos_limits,
            posture_weights=self.posture_weights,
            cfg=self.cfg.reward,
            dt=self.step_dt,
            gait_phase=post_gait_phase if self.cfg.reward.use_gait_phase_reward else None,
        )
        self.last_reward_terms = reward_terms

        terminated = compute_q1_hard_termination(post_rep, self.cfg.reward)
        truncated = (self.episode_length_buf >= self.max_episode_length) & ~terminated
        done = terminated | truncated

        # Periodic in-episode command resampling for surviving envs
        resample_ids = torch.nonzero((self.cmd_timer >= self._cmd_resample_steps) & ~done, as_tuple=False).squeeze(-1)
        if resample_ids.numel() > 0:
            self._sample_commands(resample_ids)

        # Auto-reset terminated/truncated envs
        reset_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
        if reset_ids.numel() > 0:
            self._reset_idx(reset_ids)

        next_obs = self.get_observations()
        extras = {
            "post_step_full_state": post_full_state,
            "post_step_rep_state": post_rep,
            "post_step_gait_phase": post_gait_phase,
            "reward_terms": reward_terms,
            "max_substep_torque": max_tau,
            "pre_step_command": pre_step_cmd,
        }
        if capture_200hz:
            extras["sub_200hz"] = {
                "q": sub_q,
                "dq": sub_dq,
                "w_b": sub_w_b,
                "a_b": sub_a_b,
                "quat": sub_quat,
            }
        return next_obs, reward, terminated, truncated, extras

    def close(self) -> None:
        pass
