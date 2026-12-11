"""Real-Style 200 Hz MuJoCo Simulation Environment, Paired GT/E1/RTS/Comp Collector, and Diagnostics.

Calibrated strictly from measured Q1 real-robot audits (`SIM_REAL_DYNAMICS_DATA_AUDIT.md`,
`REAL_VELOCITY_SUPERVISION_RECALIBRATION.md`, and raw 200 Hz `.q1bin` logs):
  - 200 Hz MuJoCo physics (`dt = 0.005 s`, `decimation = 4`) + 50 Hz deterministic Actor.
  - Exact onboard observation construction (`actor72`, `enc97` with `CausalContextSmoother`
    and 24-step slow refresh).
  - Calibrated electromechanical timing:
      * 1-substep (5 ms) command transport hold (`action_delay_substeps=1`), matching real
        200 Hz `Δq_tgt -> Δeffort` (+5 ms) and `Δq_tgt -> Δdq` (+10 ms) peaks.
      * 1st-order actuator torque lag (`torque_lag_tau_s=0.008`), matching real 2–12 Hz
        `tau_pd -> effort` gain rolloff (`0.83 / 0.68`) and extra phase lag (`-8°..-10°`).
      * Realistic 200 Hz sensor timestamp jitter (`sensor_dt = 5.0 ± 0.75 ms`) and 1%
        stale-observation tail (`pol_tick - obs_joint_rx` P99 ≈ 25 ms).
  - Calibrated per-joint actuator response (from Table 4.2 of `SIM_REAL_DYNAMICS_DATA_AUDIT.md`):
      * Per-joint effective PD gain scaling (`kp_scale`, `kd_scale`), small static torque
        bias, and motor-current readout noise (`effort_noise_std=0.18 Nm`).
      * [APPROXIMATE ASSUMPTION — NOT BENCH-IDENTIFIED]: Joint Coulomb friction
        (`dof_frictionloss`) and viscous backdrive damping (`dof_damping`) approximate the
        unidentified gearbox friction/compliance responsible for knee & arm `effort -> ddq`
        attenuation. Correlation in real logs is NOT interpreted as a direct causal transfer
        function; all approximate parameters are explicitly flagged in `cfg.to_dict()`.
  - Calibrated IMU noise, bias, and foot-impact chassis vibration:
      * Per-episode accel/gyro bias, white sensor noise, realistic AHRS tilt error
        (`proj_gravity RMSE ≈ 0.003–0.006`), and foot-contact-coupled 26 Hz damped structural
        ringing reproducing real 200 Hz walking `hp15_dyn ≈ [1.2, 1.0, 1.7] m/s²` and low
        standing noise `hp15_st ≈ [0.06, 0.05, 0.05] m/s²`.
  - Real command time-series replay directly from verified `real_train22` / `real_holdout4`
    sessions, with ZERO extra exploration noise (reproducing deterministic closed-loop limits).

Strictly read-only on all historical data and onboard code. Never leaks target-load GT into
training labels, Actor inputs, or Encoder history.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
from supermimic.utils.gencoord_helpers import compute_gencoord_state, decompose_rep_state
from tensordict import TensorDict

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.assets.q1_asset import (
    Q1_ACTION_SCALE,
    Q1_CANONICAL_JOINT_NAMES,
    Q1_DEFAULT_JOINT_ANGLES,
    Q1_EFFORT_LIMITS_CANON,
    Q1_INIT_POS_Z,
    Q1_URDF_PATH,
    build_q1_mjspec,
)
from q1_supermimic.continual.diagnostics import PROPULSION_JOINT_INDICES, _compare_jacobians
from q1_supermimic.continual.payload_eval import (
    EFFORT_LIM_CANON,
    KD_CANON,
    KP_CANON,
    Q_DEF_CANON,
    _quat_pitch_roll_yaw,
    _quat_to_rotmat,
    make_command_schedule,
)
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    ExperiencePool,
    compute_episode_starts,
    extract_wm_windows,
)
from q1_supermimic.continual.trainer import rollout_wm_slow_fast
from q1_supermimic.env.task_reward import Q1_ZERO_JOINT_FOOT_WIDTH_M, compute_q1_task_reward
from q1_supermimic.state_estimation.complementary_imu import (
    COMP_RTS_IMU_FC1P5_LP15_CFG,
    CompIMUCfg,
)
from q1_supermimic.state_estimation.rts_smoother import RTS_ADAPT_S15_CFG, RTSCfg
from q1_supermimic.state_estimation.sim_e1_adapter import (
    run_authoritative_e1_on_200hz_sim,
    run_comp_on_200hz_sim,
    run_rts_on_200hz_sim,
)

REAL_INDEX_JSON = Path("/root/autodl-tmp/fleet_v4_real_aware/real_data_audit/verified_policy_version_index.json")

# ---------------------------------------------------------------------------
# Per-joint calibrated real-robot actuator & transmission profile (22 DoF)
# Order: Q1_CANONICAL_JOINT_NAMES
#   0..5   : left leg  (hip_p, hip_r, hip_y, knee, ankle_p, ankle_r)
#   6..11  : right leg (hip_p, hip_r, hip_y, knee, ankle_p, ankle_r)
#   12..13 : waist     (roll, yaw)
#   14..17 : left arm  (sh_p, sh_r, sh_y, elbow)
#   18..21 : right arm (sh_p, sh_r, sh_y, elbow)
# ---------------------------------------------------------------------------
# Measured from SIM_REAL_DYNAMICS_DATA_AUDIT.md Table 4.2 (pd_act_to_eff_tp1_slope ratio real/sim)
DEFAULT_REAL_KP_SCALE = (
    0.90, 0.95, 0.96, 0.80, 0.97, 0.93,  # left leg
    0.94, 0.96, 0.89, 0.88, 0.98, 0.94,  # right leg
    0.95, 0.74,                          # waist
    0.84, 0.77, 0.65, 0.80,              # left arm
    0.90, 0.88, 0.65, 0.80,              # right arm
)
DEFAULT_REAL_KD_SCALE = (
    0.92, 0.96, 0.96, 0.85, 0.97, 0.94,
    0.95, 0.96, 0.90, 0.90, 0.98, 0.95,
    0.95, 0.78,
    0.88, 0.82, 0.75, 0.85,
    0.92, 0.90, 0.75, 0.85,
)
# Measured from Table 4.2 pd_act_to_eff_tp1_offset_nm
DEFAULT_REAL_TORQUE_BIAS_NM = (
    -0.10, +0.12, -0.10, -0.21, +0.01, +0.02,
    +0.06, -0.26, +0.18, -0.06, +0.05, -0.07,
    -0.02, -0.03,
    -0.05, -0.04, +0.02, +0.04,
    +0.03, +0.07, +0.03, -0.04,
)
# [APPROXIMATE ASSUMPTION — NOT BENCH-IDENTIFIED]:
# Joint Coulomb friction (Nm) & extra viscous damping (Nm*s/rad) modeling gearbox friction &
# compliance that reduce real effort->ddq coupling (esp. knees and right/left arms).
DEFAULT_APPROX_FRICTIONLOSS_NM = (
    0.55, 0.30, 0.30, 1.50, 0.25, 0.25,
    0.50, 0.30, 0.30, 1.25, 0.25, 0.25,
    0.25, 0.50,
    0.40, 0.45, 0.25, 0.55,
    0.70, 0.75, 0.35, 0.60,
)
DEFAULT_APPROX_EXTRA_DAMPING = (
    0.15, 0.08, 0.08, 0.32, 0.06, 0.06,
    0.14, 0.08, 0.08, 0.26, 0.06, 0.06,
    0.08, 0.16,
    0.14, 0.18, 0.10, 0.22,
    0.26, 0.28, 0.14, 0.24,
)


@dataclass
class RealStyleSimCfg:
    """Configurable Real-Style 200 Hz SIM hardware realism model.

    Separates directly measured Q1 real-robot properties from explicitly flagged
    approximate physical assumptions.
    """

    name: str = "realstyle_v1"
    enabled: bool = True

    # --- Measured Timing & Electromechanical Response (audit Sec 2.1–2.2) ---
    action_delay_substeps: int = 1        # 5 ms hold of prev target (matches 200Hz Δq_tgt->Δeff +5ms, Δdq +10ms)
    torque_lag_tau_s: float = 0.008       # 1st-order actuator lag (~8 ms -> matches 2-12 Hz gain & -8°..-10° phase)
    sensor_dt_jitter_std_s: float = 0.00075  # Matches 200Hz sensor_dt P05=3.84ms, P50=5.00ms, P95=6.19ms
    stale_obs_prob: float = 0.010         # Matches 1% stale-observation tail (P99 pol_tick - obs_rx = 25 ms)

    # --- Measured Per-Joint Actuator Effective Gain & Offset (audit Sec 4.2) ---
    kp_scale: tuple[float, ...] = DEFAULT_REAL_KP_SCALE
    kd_scale: tuple[float, ...] = DEFAULT_REAL_KD_SCALE
    torque_bias_nm: tuple[float, ...] = DEFAULT_REAL_TORQUE_BIAS_NM
    effort_readout_noise_std_nm: float = 0.18

    # --- [APPROXIMATE ASSUMPTIONS] Unidentified Mechanical Transmission & Floor ---
    approx_joint_frictionloss_nm: tuple[float, ...] = DEFAULT_APPROX_FRICTIONLOSS_NM
    approx_joint_extra_damping: tuple[float, ...] = DEFAULT_APPROX_EXTRA_DAMPING
    approx_floor_friction: float = 0.62   # Nominal real indoor floor friction (overridden to 0.55 for heavy6kg)

    # --- Measured Sensor Noise, Bias, & IMU Chassis Impact Ringing (audit Sec 4.1 & raw q1bin) ---
    q_noise_std_rad: float = 0.0008
    q_ep_bias_std_rad: float = 0.0015
    dq_noise_std_rads: float = 0.055
    gyro_noise_std_rads: float = 0.015
    gyro_ep_bias_std_rads: float = 0.004
    acc_base_noise_std: tuple[float, float, float] = (0.18, 0.15, 0.15)
    acc_ep_bias_std: float = 0.030
    # Contact-coupled structural ringing (damped 2nd-order oscillator driven by foot contact impulse)
    impact_ring_freq_hz: float = 26.0
    impact_ring_zeta: float = 0.18
    impact_ring_gain: tuple[float, float, float] = (0.014, 0.011, 0.024)  # m/s^2 per N of |ΔF_z|
    impact_ring_white_gain: tuple[float, float, float] = (0.0035, 0.0028, 0.0055)  # broadband tremor per N
    impact_ring_clip: float = 7.5
    # Realistic AHRS dynamic tilt error (rad), matching real proj_gravity RMSE ~ 0.003–0.006
    ahrs_tilt_noise_std_rad: float = 0.0040
    ahrs_tilt_ar_rho: float = 0.85

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["approximate_assumptions_note"] = (
            "approx_joint_frictionloss_nm, approx_joint_extra_damping, approx_floor_friction, "
            "and impact_ring_* are approximate physical models reproducing measured real-robot "
            "effort->ddq coupling, slip rate, and >15 Hz IMU ringing; they were NOT directly "
            "bench-identified on hardware."
        )
        return d


IDEAL_SIM_CFG = RealStyleSimCfg(
    name="ideal_sim",
    enabled=False,
    action_delay_substeps=0,
    torque_lag_tau_s=0.0,
    sensor_dt_jitter_std_s=0.0,
    stale_obs_prob=0.0,
    kp_scale=(1.0,) * 22,
    kd_scale=(1.0,) * 22,
    torque_bias_nm=(0.0,) * 22,
    effort_readout_noise_std_nm=0.0,
    approx_joint_frictionloss_nm=(0.0,) * 22,
    approx_joint_extra_damping=(0.0,) * 22,
    approx_floor_friction=0.80,
    q_noise_std_rad=0.0,
    q_ep_bias_std_rad=0.0,
    dq_noise_std_rads=0.0,
    gyro_noise_std_rads=0.0,
    gyro_ep_bias_std_rads=0.0,
    acc_base_noise_std=(0.0, 0.0, 0.0),
    acc_ep_bias_std=0.0,
    impact_ring_gain=(0.0, 0.0, 0.0),
    impact_ring_white_gain=(0.0, 0.0, 0.0),
    ahrs_tilt_noise_std_rad=0.0,
)


def _add_box_inertia(
    base_mass: float,
    base_ipos: np.ndarray,
    base_inertia: np.ndarray,
    add_mass: float,
    add_pos: np.ndarray,
    box_dims: tuple[float, float, float],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Combine rigid body mass, CoM, and diagonal inertia via exact parallel-axis theorem."""
    m_tot = base_mass + add_mass
    c_new = (base_mass * base_ipos + add_mass * add_pos) / m_tot
    dx, dy, dz = box_dims
    I_box = np.diag([
        add_mass * (dy * dy + dz * dz) / 12.0,
        add_mass * (dx * dx + dz * dz) / 12.0,
        add_mass * (dx * dx + dy * dy) / 12.0,
    ])
    I_base = np.diag(base_inertia)

    def _shift(I_local: np.ndarray, m: float, r: np.ndarray) -> np.ndarray:
        return I_local + m * (float(np.dot(r, r)) * np.eye(3) - np.outer(r, r))

    I_tot = _shift(I_base, base_mass, base_ipos - c_new) + _shift(I_box, add_mass, add_pos - c_new)
    eigvals, _ = np.linalg.eigh(I_tot)
    return float(m_tot), c_new, np.maximum(eigvals, 1e-6)


def build_realstyle_mjmodel(
    condition: str,
    cfg: RealStyleSimCfg = RealStyleSimCfg(),
    *,
    include_visuals: bool = False,
) -> mujoco.MjModel:
    """Build 200 Hz MuJoCo Q1 model for any of the 4 target conditions with optional real-style transmission.

    Supported `condition`:
      - `unloaded`             : 16.344 kg nominal robot
      - `heavy6kg`             : exact historical `shift_heavy_6kg_com`
                                 (friction=0.55, base_com_offset=(0.04,0,0.01),
                                  torso +6.0 kg at (0.06,0,0.18), box 0.16x0.14x0.18)
      - `rear_pendulum_2p5kg`  : +2.5 kg 2-DoF rear swinging pendulum (hook -0.10,0,0.16; L=0.18)
      - `front_pendulum_2p5kg` : +2.5 kg 2-DoF front swinging pendulum (hook +0.08,0,0.16; L=0.26, collision-free)
      - `rear_rigid_2p5kg`     : +2.5 kg rigid rear payload (-0.10,0,-0.02)
      - `front_pendulum_coll_2p5kg` : front pendulum WITH leg collision (optional diagnostic)
    """
    valid = (
        "unloaded",
        "heavy6kg",
        "rear_pendulum_2p5kg",
        "front_pendulum_2p5kg",
        "rear_rigid_2p5kg",
        "front_pendulum_coll_2p5kg",
    )
    if condition not in valid:
        raise ValueError(f"Unknown condition={condition!r}; expected one of {valid}")

    spec = build_q1_mjspec(Q1_URDF_PATH, include_visuals=include_visuals)
    spec.compiler.fusestatic = False
    spec.option.timestep = 0.005
    spec.option.iterations = 12
    spec.option.ls_iterations = 30

    floor_fric = 0.55 if condition == "heavy6kg" else (float(cfg.approx_floor_friction) if cfg.enabled else 0.80)

    if include_visuals:
        tex = spec.add_texture(
            name="bg",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
            rgb1=(0.20, 0.34, 0.50),
            rgb2=(0.50, 0.62, 0.74),
            mark=mujoco.mjtMark.mjMARK_EDGE,
            markrgb=(0.82, 0.88, 0.94),
            width=512,
            height=512,
        )
        mat = spec.add_material(name="bgm", texrepeat=(20, 20), reflectance=0.25)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "bg"
        spec.worldbody.add_geom(
            name="ground_plane",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=(40.0, 40.0, 0.1),
            pos=(0.0, 0.0, 0.0),
            material="bgm",
            friction=(floor_fric, 0.005, 0.0001),
            contype=1,
            conaffinity=1,
            condim=3,
        )
        spec.worldbody.add_light(
            name="l0", pos=(1.5, -1.5, 4.0), dir=(-0.25, 0.25, -1.0), diffuse=(0.85, 0.85, 0.85), castshadow=False
        )
        pel = spec.body("pelvis")
        pel.add_camera(
            name="side_track",
            pos=(0.05, -1.85, 0.30),
            xyaxes=(1, 0, 0, 0, 0.12, 0.99),
            mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
        )
    else:
        spec.worldbody.add_geom(
            name="ground_plane",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=(40.0, 40.0, 0.1),
            pos=(0.0, 0.0, 0.0),
            friction=(floor_fric, 0.005, 0.0001),
            contype=1,
            conaffinity=1,
            condim=3,
        )

    j_idx_map = {jn: i for i, jn in enumerate(Q1_CANONICAL_JOINT_NAMES)}
    for j in spec.joints:
        if j.name in j_idx_map:
            j.armature = 0.004

    with_leg_coll = condition == "front_pendulum_coll_2p5kg"
    for body in spec.bodies:
        if body.name == "world":
            continue
        for g in body.geoms:
            if not g.name.endswith("_collision"):
                continue
            bn = body.name
            if bn in ("left_knee_link", "left_ankle_roll_link"):
                g.contype, g.conaffinity = (2, 5 | (256 if with_leg_coll else 0))
            elif bn in ("right_knee_link", "right_ankle_roll_link"):
                g.contype, g.conaffinity = (4, 3 | (256 if with_leg_coll else 0))
            elif bn == "left_elbow_link":
                g.contype, g.conaffinity = 8, 97
            elif bn == "right_elbow_link":
                g.contype, g.conaffinity = 16, 161
            elif bn == "pelvis":
                g.contype, g.conaffinity = 32, 25
            elif bn in ("left_hip_roll_link", "left_hip_yaw_link"):
                g.contype, g.conaffinity = (64, 9 | (256 if with_leg_coll else 0))
            elif bn in ("right_hip_roll_link", "right_hip_yaw_link"):
                g.contype, g.conaffinity = (128, 17 | (256 if with_leg_coll else 0))
            else:
                g.contype, g.conaffinity = 0, 1
            if bn in ("left_ankle_roll_link", "right_ankle_roll_link"):
                g.condim = 3
                g.priority = 1
                g.friction = (floor_fric, 0.005, 0.0001)
            else:
                g.condim = 1
                g.priority = 0
                g.friction = (0.5, 0.005, 0.0001)

    torso = spec.body("torso_link")
    if condition == "heavy6kg":
        # Exact match to TARGET_SHIFTS["shift_heavy_6kg_com"]:
        # torso +6.0 kg box (0.16, 0.14, 0.18) at (+0.06, 0.0, +0.18) + pelvis base_com_offset (+0.04, 0, +0.01)
        pb = torso.add_body(name="payload_body", pos=(0.06, 0.0, 0.18))
        pb.explicitinertial = True
        pb.mass = 6.0
        dx, dy, dz = 0.16, 0.14, 0.18
        pb.inertia = (
            6.0 * (dy * dy + dz * dz) / 12.0,
            6.0 * (dx * dx + dz * dz) / 12.0,
            6.0 * (dx * dx + dy * dy) / 12.0,
        )
        if include_visuals:
            pb.add_geom(
                name="payload_box",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(dx * 0.5, dy * 0.5, dz * 0.5),
                rgba=(0.88, 0.22, 0.18, 0.90),
                mass=0.0,
                contype=0,
                conaffinity=0,
            )
    elif condition == "rear_rigid_2p5kg":
        pb = torso.add_body(name="payload_body", pos=(-0.10, 0.0, -0.02))
        pb.explicitinertial = True
        pb.mass = 2.5
        pb.inertia = (
            2.5 * (0.14**2 + 0.14**2) / 12.0,
            2.5 * (0.10**2 + 0.14**2) / 12.0,
            2.5 * (0.10**2 + 0.14**2) / 12.0,
        )
    elif condition in ("rear_pendulum_2p5kg", "front_pendulum_2p5kg", "front_pendulum_coll_2p5kg"):
        is_rear = condition == "rear_pendulum_2p5kg"
        hx = -0.10 if is_rear else 0.08
        plen = 0.18 if is_rear else 0.26
        mass_kg = 2.5
        if include_visuals:
            torso.add_geom(
                name="boom",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=(0.0, 0.0, 0.16, hx, 0.0, 0.16),
                size=(0.01, 0, 0),
                rgba=(0.25, 0.25, 0.28, 1),
                mass=0.0,
                contype=0,
                conaffinity=0,
            )
        piv = torso.add_body(name="pend_pivot", pos=(hx, 0.0, 0.16))
        piv.explicitinertial = True
        piv.mass = 0.02
        piv.inertia = (1e-4, 1e-4, 1e-4)
        piv.add_joint(
            name="pend_pitch_joint",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=(0.0, 1.0, 0.0),
            damping=0.06,
            limited=True,
            range=(-0.95, 0.95),
        )
        piv.add_joint(
            name="pend_roll_joint",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=(1.0, 0.0, 0.0),
            damping=0.06,
            limited=True,
            range=(-0.95, 0.95),
        )
        if include_visuals:
            piv.add_geom(
                name="tether",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=(0, 0, 0, 0, 0, -plen),
                size=(0.008, 0, 0),
                rgba=(0.95, 0.5, 0.1, 1),
                mass=0.0,
                contype=0,
                conaffinity=0,
            )
        pb = piv.add_body(name="payload_body", pos=(0.0, 0.0, -plen))
        pb.explicitinertial = True
        pb.mass = mass_kg
        r = 0.06
        pb.inertia = (0.4 * mass_kg * r * r,) * 3
        pb.add_geom(
            name="payload_geom",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=(r, 0.0, 0.0),
            rgba=((0.95, 0.25, 0.15, 1) if is_rear else (0.15, 0.72, 1.0, 1)),
            mass=0.0,
            contype=256 if with_leg_coll else 0,
            conaffinity=(2 | 4 | 64 | 128) if with_leg_coll else 0,
            condim=3,
            friction=(0.4, 0.005, 0.0001),
        )

    m = spec.compile()
    if cfg.enabled:
        for ji, jn in enumerate(Q1_CANONICAL_JOINT_NAMES):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
            dadr = int(m.jnt_dofadr[jid])
            m.dof_frictionloss[dadr] = float(cfg.approx_joint_frictionloss_nm[ji])
            m.dof_damping[dadr] += float(cfg.approx_joint_extra_damping[ji])
    if condition == "heavy6kg":
        # Apply exact pelvis CoM offset (+0.04, 0.0, +0.01) matching TARGET_SHIFTS["shift_heavy_6kg_com"]
        pel_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        m.body_ipos[pel_id] += np.array([0.04, 0.0, 0.01], dtype=np.float64)
        mujoco.mj_setConst(m, mujoco.MjData(m))
    return m


def _small_angle_rotmat(rx: float, ry: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    return np.array(
        [
            [cy, sx * sy, cx * sy],
            [0.0, cx, -sx],
            [-sy, sx * cy, cx * cy],
        ],
        dtype=np.float64,
    )


def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    n = np.linalg.norm(q)
    return q / max(n, 1e-12)


class RealStyleQ1Stepper:
    """Single-robot 200 Hz MuJoCo simulator with calibrated real-robot actuation & sensing."""

    def __init__(self, model: mujoco.MjModel, cfg: RealStyleSimCfg, seed: int = 42):
        self.model = model
        self.data = mujoco.MjData(model)
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

        self.qpos_idx = np.array(
            [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in Q1_CANONICAL_JOINT_NAMES],
            dtype=np.int32,
        )
        self.dof_idx = np.array(
            [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in Q1_CANONICAL_JOINT_NAMES],
            dtype=np.int32,
        )
        self.lfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.rfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.lknee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_knee_link")
        self.rknee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_knee_link")
        self.payload_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "payload_body")
        self.payload_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "payload_geom")
        self.ground_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground_plane")

        # Foot geoms for contact normal force tracking (to drive impact chassis vibration)
        self.foot_geom_ids = set()
        for gid in range(model.ngeom):
            bid = int(model.geom_bodyid[gid])
            if bid in (self.lfoot_id, self.rfoot_id):
                self.foot_geom_ids.add(gid)

        def _s_slice(name: str) -> slice:
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            adr = int(model.sensor_adr[sid])
            dim = int(model.sensor_dim[sid])
            return slice(adr, adr + dim)

        self.sl_gyro = _s_slice("imu_ang_vel")
        self.sl_acc = _s_slice("imu_lin_acc")

        self.kp_eff = KP_CANON * np.asarray(cfg.kp_scale, dtype=np.float64)
        self.kd_eff = KD_CANON * np.asarray(cfg.kd_scale, dtype=np.float64)
        self.tau_bias = np.asarray(cfg.torque_bias_nm, dtype=np.float64) if cfg.enabled else np.zeros(22, dtype=np.float64)
        self.tau_alpha = (
            1.0 - math.exp(-0.005 / float(cfg.torque_lag_tau_s))
            if (cfg.enabled and cfg.torque_lag_tau_s > 1e-6)
            else 1.0
        )

        # Internal dynamical states (reset per episode)
        self.last_action = np.zeros(22, dtype=np.float64)
        self.tau_act = np.zeros(22, dtype=np.float64)
        self.last_logged_tau = np.zeros(22, dtype=np.float64)
        self.prev_foot_fz = 0.0
        self.ring_x = np.zeros(3, dtype=np.float64)
        self.ring_v = np.zeros(3, dtype=np.float64)
        self.ahrs_err = np.zeros(2, dtype=np.float64)
        self.q_bias = np.zeros(22, dtype=np.float64)
        self.acc_bias = np.zeros(3, dtype=np.float64)
        self.gyro_bias = np.zeros(3, dtype=np.float64)
        self.prev_sensor_frame: dict[str, np.ndarray] | None = None
        self.cur_sensor_frame: dict[str, np.ndarray] | None = None
        self.last_4sub_acc_mean = np.array([0.0, 0.0, 9.81], dtype=np.float64)

    def reset(self) -> dict[str, np.ndarray]:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = (0.0, 0.0, Q1_INIT_POS_Z)
        self.data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        self.data.qpos[self.qpos_idx] = Q_DEF_CANON
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.last_action = np.zeros(22, dtype=np.float64)
        self.tau_act = np.zeros(22, dtype=np.float64)
        self.last_logged_tau = np.zeros(22, dtype=np.float64)
        self.prev_foot_fz = self._foot_normal_force()
        self.ring_x = np.zeros(3, dtype=np.float64)
        self.ring_v = np.zeros(3, dtype=np.float64)
        self.ahrs_err = np.zeros(2, dtype=np.float64)

        if self.cfg.enabled:
            self.q_bias = self.rng.normal(0.0, self.cfg.q_ep_bias_std_rad, size=22)
            self.acc_bias = self.rng.normal(0.0, self.cfg.acc_ep_bias_std, size=3)
            self.gyro_bias = self.rng.normal(0.0, self.cfg.gyro_ep_bias_std_rads, size=3)
        else:
            self.q_bias = np.zeros(22, dtype=np.float64)
            self.acc_bias = np.zeros(3, dtype=np.float64)
            self.gyro_bias = np.zeros(3, dtype=np.float64)

        f0 = self._sample_200hz_sensor(is_reset=True)
        self.cur_sensor_frame = f0
        self.prev_sensor_frame = f0
        self.last_4sub_acc_mean = f0["a_b"].copy()
        return f0

    def _foot_normal_force(self) -> float:
        fz = 0.0
        cf = np.zeros(6, dtype=np.float64)
        for ci in range(int(self.data.ncon)):
            c = self.data.contact[ci]
            if c.geom1 in self.foot_geom_ids or c.geom2 in self.foot_geom_ids:
                mujoco.mj_contactForce(self.model, self.data, ci, cf)
                fz += abs(float(cf[0]))
        return fz

    def _sample_200hz_sensor(self, *, is_reset: bool = False) -> dict[str, np.ndarray]:
        q_true = self.data.qpos[self.qpos_idx].copy()
        dq_true = self.data.qvel[self.dof_idx].copy()
        quat_true = self.data.qpos[3:7].copy()
        w_true = self.data.sensordata[self.sl_gyro].copy()
        a_true = self.data.sensordata[self.sl_acc].copy()

        if not self.cfg.enabled:
            return {
                "q": q_true,
                "dq": dq_true,
                "quat": quat_true,
                "w_b": w_true,
                "a_b": a_true,
                "tau": self.tau_act.copy(),
            }

        # 1. Foot-impact coupled chassis ringing (2nd-order damped oscillator at 200 Hz)
        fz = self._foot_normal_force()
        dfz = 0.0 if is_reset else abs(fz - self.prev_foot_fz)
        self.prev_foot_fz = fz

        dt = 0.005
        wn = 2.0 * math.pi * float(self.cfg.impact_ring_freq_hz)
        zeta = float(self.cfg.impact_ring_zeta)
        imp_gain = np.asarray(self.cfg.impact_ring_gain, dtype=np.float64)
        wh_gain = np.asarray(self.cfg.impact_ring_white_gain, dtype=np.float64)

        # Signed impulse excitation proportional to contact-force change |ΔF_z|
        impulse = self.rng.normal(0.0, 1.0, size=3) * (imp_gain * dfz)
        # Semi-implicit Euler update of structural resonance
        acc_osc = -2.0 * zeta * wn * self.ring_v - (wn * wn) * self.ring_x
        self.ring_v = self.ring_v + acc_osc * dt + impulse * wn
        self.ring_x = self.ring_x + self.ring_v * dt
        tremor = self.rng.normal(0.0, 1.0, size=3) * (wh_gain * fz)
        a_vib = np.clip(self.ring_x + tremor, -self.cfg.impact_ring_clip, self.cfg.impact_ring_clip)

        # 2. AHRS small dynamic tilt error (AR(1) process on roll/pitch)
        rho = float(self.cfg.ahrs_tilt_ar_rho)
        innov_std = float(self.cfg.ahrs_tilt_noise_std_rad) * math.sqrt(max(1.0 - rho * rho, 1e-6))
        self.ahrs_err = rho * self.ahrs_err + self.rng.normal(0.0, innov_std, size=2)
        R_true = _quat_to_rotmat(quat_true)
        R_meas = R_true @ _small_angle_rotmat(float(self.ahrs_err[0]), float(self.ahrs_err[1]))
        quat_meas = _rotmat_to_quat_wxyz(R_meas)
        if np.dot(quat_meas, quat_true) < 0.0:
            quat_meas = -quat_meas

        # 3. Sensor white noise + biases
        q_meas = q_true + self.q_bias + self.rng.normal(0.0, self.cfg.q_noise_std_rad, size=22)
        dq_meas = dq_true + self.rng.normal(0.0, self.cfg.dq_noise_std_rads, size=22)
        w_meas = w_true + self.gyro_bias + self.rng.normal(0.0, self.cfg.gyro_noise_std_rads, size=3)
        a_meas = (
            a_true
            + self.acc_bias
            + self.rng.normal(0.0, np.asarray(self.cfg.acc_base_noise_std, dtype=np.float64), size=3)
            + a_vib
        )
        tau_meas = self.tau_act + self.rng.normal(0.0, self.cfg.effort_readout_noise_std_nm, size=22)
        return {
            "q": q_meas,
            "dq": dq_meas,
            "quat": quat_meas,
            "w_b": w_meas,
            "a_b": a_meas,
            "tau": tau_meas,
        }

    def get_true_state57(self) -> np.ndarray:
        """Return exact 57D GenCoord ground-truth state [p_w(3), quat(4), q(22), v_w(3), w_w(3), dq(22)].

        MuJoCo free-joint `qvel[3:6]` is body-frame angular velocity `w_b`, while canonical GenCoord
        `state_57[32:35]` (matching `Q1VelocityEnv.get_full_state` and `run_rts_on_200hz_sim`) stores
        world-frame angular velocity `w_w = R @ w_b`.
        """
        R = _quat_to_rotmat(self.data.qpos[3:7])
        w_b = self.data.qvel[3:6]
        w_w = R @ w_b
        return np.concatenate(
            [
                self.data.qpos[0:3],
                self.data.qpos[3:7],
                self.data.qpos[self.qpos_idx],
                self.data.qvel[0:3],
                w_w,
                self.data.qvel[self.dof_idx],
            ]
        ).astype(np.float32)

    def get_onboard_obs(self, *, allow_stale: bool = True) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], bool]:
        """Construct onboard 72D Actor obs and 97D Encoder frame from measured sensors (zero GT!)."""
        use_stale = bool(
            allow_stale
            and self.cfg.enabled
            and self.cfg.stale_obs_prob > 0.0
            and self.prev_sensor_frame is not None
            and (self.rng.random() < self.cfg.stale_obs_prob)
        )
        sf = self.prev_sensor_frame if use_stale else self.cur_sensor_frame
        assert sf is not None
        R = _quat_to_rotmat(sf["quat"])
        g_b = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        q_rel = sf["q"] - Q_DEF_CANON
        obs72 = np.concatenate([g_b, sf["w_b"], q_rel, sf["dq"], self.last_action]).astype(np.float32)
        enc97 = np.concatenate([obs72, self.last_logged_tau, self.last_4sub_acc_mean]).astype(np.float32)
        return obs72, enc97, sf, use_stale

    def step_50hz(
        self,
        raw_action: np.ndarray,
        *,
        action_scale: float = Q1_ACTION_SCALE,
        action_bound: float = 8.0,
    ) -> dict[str, Any]:
        """Advance 4 x 5 ms MuJoCo substeps (200 Hz) with real-style delay, lag, and sensing."""
        act = np.clip(np.asarray(raw_action, dtype=np.float64), -action_bound, action_bound)
        q_tgt_prev = Q_DEF_CANON + action_scale * self.last_action
        q_tgt_new = Q_DEF_CANON + action_scale * act
        hold_n = int(self.cfg.action_delay_substeps) if self.cfg.enabled else 0

        self.prev_sensor_frame = self.cur_sensor_frame
        sub_q = np.zeros((4, 22), dtype=np.float64)
        sub_dq = np.zeros((4, 22), dtype=np.float64)
        sub_w_b = np.zeros((4, 3), dtype=np.float64)
        sub_a_b = np.zeros((4, 3), dtype=np.float64)
        sub_quat = np.zeros((4, 4), dtype=np.float64)
        sub_tau = np.zeros((4, 22), dtype=np.float64)
        sub_gt_v_b = np.zeros((4, 3), dtype=np.float64)
        n_pay_contacts = 0

        for s in range(4):
            q_tgt = q_tgt_prev if s < hold_n else q_tgt_new
            q_now = self.data.qpos[self.qpos_idx]
            dq_now = self.data.qvel[self.dof_idx]
            tau_cmd = np.clip(
                self.kp_eff * (q_tgt - q_now) - self.kd_eff * dq_now + self.tau_bias,
                -EFFORT_LIM_CANON,
                EFFORT_LIM_CANON,
            )
            self.tau_act = (1.0 - self.tau_alpha) * self.tau_act + self.tau_alpha * tau_cmd
            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self.dof_idx] = self.tau_act
            mujoco.mj_step(self.model, self.data)

            if self.payload_geom_id >= 0 and self.data.ncon > 0:
                for ci in range(int(self.data.ncon)):
                    c = self.data.contact[ci]
                    if c.geom1 == self.payload_geom_id or c.geom2 == self.payload_geom_id:
                        n_pay_contacts += 1

            sf = self._sample_200hz_sensor(is_reset=False)
            sub_q[s] = sf["q"]
            sub_dq[s] = sf["dq"]
            sub_w_b[s] = sf["w_b"]
            sub_a_b[s] = sf["a_b"]
            sub_quat[s] = sf["quat"]
            sub_tau[s] = sf["tau"]
            R_gt = _quat_to_rotmat(self.data.qpos[3:7])
            sub_gt_v_b[s] = R_gt.T @ self.data.qvel[0:3]

        self.cur_sensor_frame = {
            "q": sub_q[-1],
            "dq": sub_dq[-1],
            "w_b": sub_w_b[-1],
            "a_b": sub_a_b[-1],
            "quat": sub_quat[-1],
            "tau": sub_tau[-1],
        }
        self.last_logged_tau = sub_tau.mean(axis=0)
        self.last_4sub_acc_mean = sub_a_b.mean(axis=0)
        self.last_action = act.copy()

        # Hard termination matching Q1VelocityEnv / payload_eval
        R_gt = _quat_to_rotmat(self.data.qpos[3:7])
        g_b_gt = R_gt.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        z = float(self.data.qpos[2])
        terminated = bool((z < 0.25) or (g_b_gt[2] > -0.35))

        return {
            "terminated": terminated,
            "n_payload_leg_contacts": n_pay_contacts,
            "sub_q": sub_q,
            "sub_dq": sub_dq,
            "sub_w_b": sub_w_b,
            "sub_a_b": sub_a_b,
            "sub_quat": sub_quat,
            "sub_tau": sub_tau,
            "sub_gt_v_b": sub_gt_v_b,
        }


# ---------------------------------------------------------------------------
# Real Command Replay Schedules (from verified_policy_version_index.json)
# ---------------------------------------------------------------------------
CORE_REAL_COMMAND_SESSIONS: dict[str, list[str]] = {
    # Matches g3_heavy_load (3 sessions, 3,458 frames: fwd_bwd, lat_lr, yaw_lr)
    "heavy6kg": [
        "q1_ep9_1796702729775",
        "q1_ep1_1796702807572",
        "q1_ep2_1796702840571",
    ],
    # Matches rear_g1 (3 sessions, 3,400 frames: fwd_bwd_lat, lat_lr, yaw_lr)
    "rear_pendulum_2p5kg": [
        "q1_ep4_1796708451332",
        "q1_ep5_1796708476449",
        "q1_ep6_1796708505522",
    ],
    # Matches front_suspended (3 sessions, 3,092 frames covering fwd/bwd/lat/yaw)
    "front_pendulum_2p5kg": [
        "q1_ep10_1796708651203",
        "q1_ep12_1796708739676",
        "q1_ep1_1796710858906",
    ],
}


def load_real_command_sequences(
    mode: str,
    condition: str = "heavy6kg",
) -> list[dict[str, Any]]:
    """Load real 50 Hz command time series from `verified_policy_version_index.json`.

    Modes:
      - `scale_a`  : single core load realistic volume (~3,100–3,458 frames, 3 sessions)
      - `scale_b`  : full real_train22 pool volume (22 sessions, ~22,638 frames)
      - `holdout4` : exact 4 real holdout sessions (~5,209 frames, for independent validation/audit)
    """
    idx = json.loads(REAL_INDEX_JSON.read_text(encoding="utf-8"))
    by_id = {r["session_id"]: r for r in idx}

    if mode == "scale_a":
        sids = CORE_REAL_COMMAND_SESSIONS[condition]
        entries = [by_id[s] for s in sids]
    elif mode == "scale_b":
        entries = [r for r in idx if r["split"] == "train"]
    elif mode == "holdout4":
        entries = [r for r in idx if r["split"] in ("holdout", "holdout_r3")]
    else:
        raise ValueError(f"Unknown command replay mode={mode!r}")

    seqs: list[dict[str, Any]] = []
    for e in entries:
        with np.load(e["npz_path"], allow_pickle=True) as z:
            cmd = z["command"]
            if cmd.ndim == 3 and cmd.shape[0] == 1:
                cmd = cmd[0]
            cmd = np.asarray(cmd, dtype=np.float32)
        seqs.append(
            {
                "session_id": e["session_id"],
                "load_group": e["load_group"],
                "regime": e["regime"],
                "command": cmd,
                "n_steps": int(cmd.shape[0]),
            }
        )
    return seqs


@torch.no_grad()
def collect_realstyle_paired_dataset(
    bundle: Any,
    condition: str,
    cmd_sequences: list[dict[str, Any]],
    cfg: RealStyleSimCfg = RealStyleSimCfg(),
    *,
    rts_cfg: RTSCfg = RTS_ADAPT_S15_CFG,
    comp_cfg: CompIMUCfg = COMP_RTS_IMU_FC1P5_LP15_CFG,
    seed: int = 2026,
    device: str = "cuda:0",
    rts_device: str = "cuda:0",
) -> dict[str, Any]:
    """Collect variable-length real-command-replayed sessions and export SAME-TRAJECTORY GT/E1/RTS/COMP.

    Returns a dict with:
      - `sessions`: list of per-session dicts (each having `sim_gt`, `sim_e1`, `sim_rts`, `sim_comp`, `stream_200hz`)
      - `pools`: padded `(B, T_max, ...)` dicts (`sim_gt`, `sim_e1`, `sim_rts`, `sim_comp`) ready for
        `build_pool_from_dict(...)` with strict shared valid/crop masks and zero GT leakage.
      - `meta`: collection telemetry (fall count, stale obs fraction, valid frame count, cfg).
    """
    model = build_realstyle_mjmodel(condition, cfg=cfg, include_visuals=False)

    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    h_len = int(bundle.history_length)
    enc_len = int(slow_enc.history_length)
    fast_len = int(fast_enc.history_length)
    ctx_int = max(1, int(slow_enc.cfg.context_update_interval_steps))
    bound = float(bundle.env_cfg.action_bound)
    act_scale = float(bundle.env_cfg.action_scale)
    actor_uses_ctx = getattr(actor, "context_dim", 0) > 0

    sessions_out: list[dict[str, Any]] = []
    total_frames = 0
    total_valid_rts = 0
    total_falls = 0
    total_stale = 0

    for si, seq in enumerate(cmd_sequences):
        cmd_seq = seq["command"]  # (T, 3)
        T = int(cmd_seq.shape[0])
        stepper = RealStyleQ1Stepper(model, cfg=cfg, seed=seed + si * 97)
        f0 = stepper.reset()

        gt_s57 = np.zeros((T, 57), dtype=np.float32)
        actor72 = np.zeros((T, 72), dtype=np.float32)
        enc97 = np.zeros((T, 97), dtype=np.float32)
        act_buf = np.zeros((T, 22), dtype=np.float32)
        prev_act_buf = np.zeros((T, 22), dtype=np.float32)
        cmd_buf = np.zeros((T, 3), dtype=np.float32)
        term_buf = np.zeros(T, dtype=bool)
        trunc_buf = np.zeros(T, dtype=bool)
        reset_50 = np.zeros(T, dtype=bool)
        reset_50[0] = True
        stale_50 = np.zeros(T, dtype=bool)

        q_50 = np.zeros((T, 22), dtype=np.float64)
        dq_50 = np.zeros((T, 22), dtype=np.float64)
        w_b_50 = np.zeros((T, 3), dtype=np.float64)
        quat_50 = np.zeros((T, 4), dtype=np.float64)

        T200 = 1 + T * 4
        q_200 = np.zeros((T200, 22), dtype=np.float64)
        dq_200 = np.zeros((T200, 22), dtype=np.float64)
        w_b_200 = np.zeros((T200, 3), dtype=np.float64)
        a_b_200 = np.zeros((T200, 3), dtype=np.float64)
        quat_200 = np.zeros((T200, 4), dtype=np.float64)
        tau_200 = np.zeros((T200, 22), dtype=np.float64)
        gt_vb_200 = np.zeros((T200, 3), dtype=np.float64)
        reset_200 = np.zeros(T200, dtype=bool)
        reset_200[0] = True

        # Generate realistic 200 Hz timestamp jitter (long-term mean 5.0 ms)
        if cfg.enabled and cfg.sensor_dt_jitter_std_s > 0.0:
            dts = np.clip(
                stepper.rng.normal(0.005, cfg.sensor_dt_jitter_std_s, size=T200 - 1),
                0.0032,
                0.0075,
            )
            dts *= (0.005 * (T200 - 1)) / float(dts.sum())
            t_200 = np.concatenate([[0.0], np.cumsum(dts)])
        else:
            t_200 = np.arange(T200, dtype=np.float64) * 0.005

        q_200[0] = f0["q"]
        dq_200[0] = f0["dq"]
        w_b_200[0] = f0["w_b"]
        a_b_200[0] = f0["a_b"]
        quat_200[0] = f0["quat"]
        tau_200[0] = f0["tau"]
        gt_vb_200[0] = _quat_to_rotmat(stepper.data.qpos[3:7]).T @ stepper.data.qvel[0:3]

        obs72_0, enc97_0, _, _ = stepper.get_onboard_obs(allow_stale=False)
        hist = torch.from_numpy(obs72_0).to(device).view(1, 1, 72).repeat(1, h_len, 1)
        enc_hist = torch.from_numpy(enc97_0).to(device).view(1, 1, 97).repeat(1, enc_len, 1)
        enc_mask = torch.zeros((1, enc_len), dtype=torch.bool, device=device)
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

        for t in range(T):
            obs72_t, enc97_t, sf_t, is_stale = stepper.get_onboard_obs(allow_stale=(t > 0 and not reset_50[t]))
            stale_50[t] = is_stale

            if t == 0 or reset_50[t]:
                hist = torch.from_numpy(obs72_t).to(device).view(1, 1, 72).repeat(1, h_len, 1)
                enc_hist = torch.from_numpy(enc97_t).to(device).view(1, 1, 97).repeat(1, enc_len, 1)
                enc_mask = torch.zeros((1, enc_len), dtype=torch.bool, device=device)
                enc_mask[:, -1] = True
                smoother.reset(torch.tensor([True], device=device))
                ctx_steps = 0
                ctx_need = True
            else:
                hist = torch.cat([hist[:, 1:], torch.from_numpy(obs72_t).to(device).view(1, 1, 72)], dim=1)
                enc_hist = torch.cat([enc_hist[:, 1:], torch.from_numpy(enc97_t).to(device).view(1, 1, 97)], dim=1)
                enc_mask = torch.cat([enc_mask[:, 1:], torch.ones((1, 1), dtype=torch.bool, device=device)], dim=1)

            if ctx_need or ctx_steps >= ctx_int:
                z_raw = slow_enc(enc_hist, enc_mask).float()
                z_slow = smoother.push_and_compute(torch.tensor([0], device=device), z_raw)
                ctx_steps = 0
                ctx_need = False
            z_fast = fast_enc(enc_hist[:, -fast_len:], enc_mask[:, -fast_len:]).float()

            cmd_t = torch.from_numpy(cmd_seq[t]).to(device).view(1, 3)
            td_dict = {"history": hist, "command": cmd_t}
            if actor_uses_ctx:
                td_dict["context"] = torch.cat([z_slow, z_fast], dim=-1)
            act_t = actor(TensorDict(td_dict, batch_size=[1], device=device)).float()[0].cpu().numpy()
            act_t = np.clip(act_t, -bound, bound)

            # Record PRE-step transition state (t) & action (t)
            gt_s57[t] = stepper.get_true_state57()
            actor72[t] = obs72_t
            enc97[t] = enc97_t
            act_buf[t] = act_t.astype(np.float32)
            prev_act_buf[t] = obs72_t[50:72]
            cmd_buf[t] = cmd_seq[t]
            q_50[t] = sf_t["q"]
            dq_50[t] = sf_t["dq"]
            w_b_50[t] = sf_t["w_b"]
            quat_50[t] = sf_t["quat"]

            step_res = stepper.step_50hz(act_t, action_scale=act_scale, action_bound=bound)
            term = bool(step_res["terminated"])
            term_buf[t] = term
            ctx_steps += 1

            base_i = t * 4 + 1
            q_200[base_i : base_i + 4] = step_res["sub_q"]
            dq_200[base_i : base_i + 4] = step_res["sub_dq"]
            w_b_200[base_i : base_i + 4] = step_res["sub_w_b"]
            a_b_200[base_i : base_i + 4] = step_res["sub_a_b"]
            quat_200[base_i : base_i + 4] = step_res["sub_quat"]
            tau_200[base_i : base_i + 4] = step_res["sub_tau"]
            gt_vb_200[base_i : base_i + 4] = step_res["sub_gt_v_b"]

            if term:
                total_falls += 1
                if t + 1 < T:
                    f_rst = stepper.reset()
                    reset_50[t + 1] = True
                    reset_200[(t + 1) * 4] = True
                    q_200[(t + 1) * 4] = f_rst["q"]
                    dq_200[(t + 1) * 4] = f_rst["dq"]
                    w_b_200[(t + 1) * 4] = f_rst["w_b"]
                    a_b_200[(t + 1) * 4] = f_rst["a_b"]
                    quat_200[(t + 1) * 4] = f_rst["quat"]
                    tau_200[(t + 1) * 4] = f_rst["tau"]
                    gt_vb_200[(t + 1) * 4] = _quat_to_rotmat(stepper.data.qpos[3:7]).T @ stepper.data.qvel[0:3]

        trunc_buf[-1] = True
        sample_idx_50 = np.arange(T, dtype=np.int64) * 4

        # Run full native 200 Hz E1, RTS, and Comp pipelines on the EXACT SAME 200 Hz stream
        e1_out = run_authoritative_e1_on_200hz_sim(
            q_200=q_200[None],
            dq_200=dq_200[None],
            w_b_200=w_b_200[None],
            a_b_200=a_b_200[None],
            quat_200=quat_200[None],
            t_200=t_200[None],
            reset_200=reset_200[None],
            sample_idx_50=sample_idx_50,
            q_50=q_50[None],
            dq_50=dq_50[None],
            w_b_50=w_b_50[None],
            quat_50=quat_50[None],
            reset_50=reset_50[None],
            dt_50=0.02,
        )
        rts_out = run_rts_on_200hz_sim(
            q_200=q_200[None],
            dq_200=dq_200[None],
            w_b_200=w_b_200[None],
            a_b_200=a_b_200[None],
            quat_200=quat_200[None],
            t_200=t_200[None],
            reset_200=reset_200[None],
            sample_idx_50=sample_idx_50,
            q_50=q_50[None],
            dq_50=dq_50[None],
            w_b_50=w_b_50[None],
            quat_50=quat_50[None],
            reset_50=reset_50[None],
            dt_50=0.02,
            rts_cfg=rts_cfg,
            device=rts_device,
            dtype=torch.float64,
        )
        comp_out = run_comp_on_200hz_sim(
            q_200=q_200[None],
            dq_200=dq_200[None],
            w_b_200=w_b_200[None],
            a_b_200=a_b_200[None],
            quat_200=quat_200[None],
            t_200=t_200[None],
            reset_200=reset_200[None],
            sample_idx_50=sample_idx_50,
            q_50=q_50[None],
            dq_50=dq_50[None],
            w_b_50=w_b_50[None],
            quat_50=quat_50[None],
            reset_50=reset_50[None],
            dt_50=0.02,
            comp_cfg=comp_cfg,
            rts_precomputed=rts_out["rts_raw"],
            include_e1=False,
            device=rts_device,
            dtype=torch.float64,
        )

        # Shared strict legal mask between RTS & Comp (and excluding stale frames >8ms per real contract!)
        valid_rts = rts_out["valid_50"][0].cpu().numpy().astype(bool)
        valid_comp = comp_out["valid_50"][0].cpu().numpy().astype(bool)
        valid_shared = valid_rts & valid_comp & (~stale_50)
        conf_shared = rts_out["conf_50"][0].cpu().numpy().astype(np.float32)

        starts = compute_episode_starts(torch.from_numpy(reset_50[None]))[0].numpy()

        shared_sess = {
            "session_id": seq["session_id"],
            "regime": seq["regime"],
            "enc97": enc97,
            "actor72": actor72,
            "action": act_buf,
            "prev_action": prev_act_buf,
            "command": cmd_buf,
            "starts": starts,
            "terminated": term_buf,
            "truncated": trunc_buf,
            "stale_obs": stale_50,
            "est_v_b_e1": e1_out["v_b"][0].astype(np.float32),
            "est_v_b_rts": rts_out["v_b_50"][0].cpu().numpy().astype(np.float32),
            "est_v_b_comp": comp_out["v_b_comp_50"][0].cpu().numpy().astype(np.float32),
            "est_v_b_std": rts_out["v_b_std_50"][0].cpu().numpy().astype(np.float32),
            "est_contact_prob": rts_out["contact_prob_50"][0].cpu().numpy().astype(np.float32),
            "est_slip": rts_out["slip_50"][0].cpu().numpy().astype(bool),
            "est_reinit": rts_out["reinit_50"][0].cpu().numpy().astype(bool),
        }

        sessions_out.append(
            {
                "shared": shared_sess,
                "gt_state_57": gt_s57,
                "e1_state_57": e1_out["state_57"][0].astype(np.float32),
                "rts_state_57": rts_out["state_57"][0].cpu().numpy().astype(np.float32),
                "comp_state_57": comp_out["state_57"][0].cpu().numpy().astype(np.float32),
                "valid_shared": valid_shared,
                "conf_shared": conf_shared,
                "valid_e1": e1_out["valid"][0].astype(bool) & (~stale_50),
                "conf_e1": e1_out["conf"][0].astype(np.float32),
                "stream_200hz": {
                    "t_200": t_200,
                    "q_200": q_200.astype(np.float32),
                    "dq_200": dq_200.astype(np.float32),
                    "w_b_200": w_b_200.astype(np.float32),
                    "a_b_200": a_b_200.astype(np.float32),
                    "quat_200": quat_200.astype(np.float32),
                    "tau_200": tau_200.astype(np.float32),
                    "gt_vb_200": gt_vb_200.astype(np.float32),
                    "reset_200": reset_200,
                },
            }
        )
        total_frames += T
        total_valid_rts += int(valid_shared.sum())
        total_stale += int(stale_50.sum())

    # Pack into padded (B, T_max, ...) pool dicts identical to build_pool_from_npz_sessions contract
    B = len(sessions_out)
    T_max = max(s["gt_state_57"].shape[0] for s in sessions_out)

    def _pack(state_key: str, provenance: str, est_name: str) -> dict[str, Any]:
        s57 = torch.zeros((B, T_max, 57), dtype=torch.float32)
        e97 = torch.zeros((B, T_max, 97), dtype=torch.float32)
        a72 = torch.zeros((B, T_max, 72), dtype=torch.float32)
        act = torch.zeros((B, T_max, 22), dtype=torch.float32)
        pact = torch.zeros((B, T_max, 22), dtype=torch.float32)
        cmd = torch.zeros((B, T_max, 3), dtype=torch.float32)
        starts_t = torch.zeros((B, T_max), dtype=torch.long)
        term_t = torch.zeros((B, T_max), dtype=torch.bool)
        trunc_t = torch.ones((B, T_max), dtype=torch.bool)
        valid_t = torch.zeros((B, T_max), dtype=torch.bool)
        conf_t = torch.zeros((B, T_max), dtype=torch.float32)
        vb_e1 = torch.zeros((B, T_max, 3), dtype=torch.float32)
        vb_rts = torch.zeros((B, T_max, 3), dtype=torch.float32)
        vb_comp = torch.zeros((B, T_max, 3), dtype=torch.float32)
        cp = torch.zeros((B, T_max, 2), dtype=torch.float32)
        slip = torch.zeros((B, T_max, 2), dtype=torch.bool)
        reinit = torch.zeros((B, T_max), dtype=torch.bool)
        lengths = []

        for b, s in enumerate(sessions_out):
            sh = s["shared"]
            L = int(s[state_key].shape[0])
            lengths.append(L)
            s57[b, :L] = torch.from_numpy(s[state_key])
            e97[b, :L] = torch.from_numpy(sh["enc97"])
            a72[b, :L] = torch.from_numpy(sh["actor72"])
            act[b, :L] = torch.from_numpy(sh["action"])
            pact[b, :L] = torch.from_numpy(sh["prev_action"])
            cmd[b, :L] = torch.from_numpy(sh["command"])
            starts_t[b, :L] = torch.from_numpy(sh["starts"])
            if L < T_max:
                starts_t[b, L:] = L  # Padded tail never joins real episode
            term_t[b, :L] = torch.from_numpy(sh["terminated"])
            trunc_t[b, :L] = torch.from_numpy(sh["truncated"])
            if state_key == "gt_state_57":
                valid_t[b, :L] = torch.from_numpy(s["valid_shared"])
                conf_t[b, :L] = 1.0
            elif state_key == "e1_state_57":
                valid_t[b, :L] = torch.from_numpy(s["valid_e1"])
                conf_t[b, :L] = torch.from_numpy(s["conf_e1"])
            else:
                valid_t[b, :L] = torch.from_numpy(s["valid_shared"])
                conf_t[b, :L] = torch.from_numpy(s["conf_shared"])
            vb_e1[b, :L] = torch.from_numpy(sh["est_v_b_e1"])
            vb_rts[b, :L] = torch.from_numpy(sh["est_v_b_rts"])
            vb_comp[b, :L] = torch.from_numpy(sh["est_v_b_comp"])
            cp[b, :L] = torch.from_numpy(sh["est_contact_prob"])
            slip[b, :L] = torch.from_numpy(sh["est_slip"])
            reinit[b, :L] = torch.from_numpy(sh["est_reinit"])

        return {
            "state_57": s57,
            "enc97": e97,
            "actor72": a72,
            "action": act,
            "prev_action": pact,
            "command": cmd,
            "starts": starts_t,
            "terminated": term_t,
            "truncated": trunc_t,
            "valid": valid_t,
            "conf": conf_t,
            "est_v_b_e1": vb_e1,
            "est_v_b_rts": vb_rts,
            "est_v_b_comp": vb_comp,
            "est_contact_prob": cp,
            "est_slip": slip,
            "est_reinit": reinit,
            "session_lengths": lengths,
            "session_ids": [s["shared"]["session_id"] for s in sessions_out],
            "condition": condition,
            "estimator_type": est_name,
            "step_convention": STEP_CONVENTION_PRE,
            "provenance": provenance,
            "realstyle_cfg": cfg.to_dict(),
        }

    pools = {
        "sim_gt": _pack("gt_state_57", PROVENANCE_SIM_GT, "REALSTYLE_SIM_GT"),
        "sim_e1": _pack("e1_state_57", PROVENANCE_REAL_EST, "REALSTYLE_SIM_E1"),
        "sim_rts": _pack("rts_state_57", PROVENANCE_REAL_EST, "REALSTYLE_SIM_RTS"),
        "sim_comp": _pack("comp_state_57", PROVENANCE_REAL_EST, comp_cfg.name),
    }

    # Strict pairing sanity assertions: RTS and COMP MUST share 100% identical observations/actions/windows
    assert torch.equal(pools["sim_rts"]["enc97"], pools["sim_comp"]["enc97"])
    assert torch.equal(pools["sim_rts"]["action"], pools["sim_comp"]["action"])
    assert torch.equal(pools["sim_rts"]["prev_action"], pools["sim_comp"]["prev_action"])
    assert torch.equal(pools["sim_rts"]["command"], pools["sim_comp"]["command"])
    assert torch.equal(pools["sim_rts"]["valid"], pools["sim_comp"]["valid"])
    assert torch.equal(pools["sim_rts"]["starts"], pools["sim_comp"]["starts"])
    # q (7:29) and dq (35:57) and quat (3:7) and w_b (32:35) MUST be identical between RTS and COMP
    for sl in (slice(3, 7), slice(7, 29), slice(32, 35), slice(35, 57)):
        assert torch.allclose(pools["sim_rts"]["state_57"][..., sl], pools["sim_comp"]["state_57"][..., sl], atol=1e-6)

    meta = {
        "condition": condition,
        "n_sessions": B,
        "total_frames": total_frames,
        "total_valid_frames": total_valid_rts,
        "valid_frac": round(total_valid_rts / max(total_frames, 1), 4),
        "total_falls": total_falls,
        "stale_obs_frac": round(total_stale / max(total_frames, 1), 4),
        "slip_rate": round(float(pools["sim_rts"]["est_slip"].any(-1)[pools["sim_rts"]["valid"]].float().mean().item()), 4),
        "realstyle_cfg": cfg.to_dict(),
    }
    return {"sessions": sessions_out, "pools": pools, "meta": meta}


# ---------------------------------------------------------------------------
# Independent Real-Style Closed-Loop Evaluator
# ---------------------------------------------------------------------------
REALSTYLE_EVAL_REGIMES = (
    "stand",
    "fwd_05",
    "fwd_08",
    "bwd_04",
    "lat_l",
    "lat_r",
    "yaw_p",
    "yaw_m",
    "start_stop_fwd",
    "start_stop_bwd",
    "cmd_switch_omni",
)


def make_realstyle_eval_schedule(regime: str, n_steps: int) -> np.ndarray:
    if regime == "cmd_switch_omni":
        # Sharp command switching: 0 -> +0.6 -> -0.4 -> lat +0.35 -> lat -0.35 -> yaw +0.6 -> 0
        cmds = np.zeros((n_steps, 3), dtype=np.float32)
        seg = max(1, n_steps // 6)
        cmds[0:seg, 0] = 0.60
        cmds[seg : 2 * seg, 0] = -0.40
        cmds[2 * seg : 3 * seg, 1] = 0.35
        cmds[3 * seg : 4 * seg, 1] = -0.35
        cmds[4 * seg : 5 * seg, 2] = 0.60
        cmds[5 * seg :, :] = 0.0
        return cmds
    return make_command_schedule(regime, n_steps)


@torch.no_grad()
def eval_policy_realstyle_closed_loop(
    bundle: Any,
    condition: str,
    cfg: RealStyleSimCfg = RealStyleSimCfg(),
    *,
    regimes: tuple[str, ...] = REALSTYLE_EVAL_REGIMES,
    eval_steps: int = 300,
    seed: int = 9001,
    device: str = "cuda:0",
    cached_model: mujoco.MjModel | None = None,
) -> dict[str, Any]:
    """Evaluate policy in independent Real-Style 200 Hz MuJoCo environment across all regimes."""
    model = cached_model if cached_model is not None else build_realstyle_mjmodel(condition, cfg=cfg, include_visuals=False)

    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    h_len = int(bundle.history_length)
    enc_len = int(slow_enc.history_length)
    fast_len = int(fast_enc.history_length)
    ctx_int = max(1, int(slow_enc.cfg.context_update_interval_steps))
    bound = float(bundle.env_cfg.action_bound)
    act_scale = float(bundle.env_cfg.action_scale)
    actor_uses_ctx = getattr(actor, "context_dim", 0) > 0

    per_regime: dict[str, Any] = {}
    for ri, reg in enumerate(regimes):
        stepper = RealStyleQ1Stepper(model, cfg=cfg, seed=seed + ri * 131)
        stepper.reset()
        cmds = make_realstyle_eval_schedule(reg, eval_steps)

        obs72_0, enc97_0, _, _ = stepper.get_onboard_obs(allow_stale=False)
        hist = torch.from_numpy(obs72_0).to(device).view(1, 1, 72).repeat(1, h_len, 1)
        enc_hist = torch.from_numpy(enc97_0).to(device).view(1, 1, 97).repeat(1, enc_len, 1)
        enc_mask = torch.zeros((1, enc_len), dtype=torch.bool, device=device)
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

        vx_list, vy_list, wz_list = [], [], []
        vx_errs, vy_errs, wz_errs, vx_ov = [], [], [], []
        trans_errs = []  # error within 25 steps (0.5 s) after any command step change
        pitches, rolls, heights, foot_widths = [], [], [], []
        fell = False
        steps_done = 0

        # Detect command step changes for transient error tracking
        cmd_chg = np.zeros(eval_steps, dtype=bool)
        cmd_chg[0] = np.linalg.norm(cmds[0]) > 1e-3
        cmd_chg[1:] = np.linalg.norm(np.diff(cmds, axis=0), axis=-1) > 0.05
        in_transient = np.zeros(eval_steps, dtype=bool)
        for ci in np.flatnonzero(cmd_chg):
            in_transient[ci : min(eval_steps, ci + 25)] = True

        for t in range(eval_steps):
            obs72_t, enc97_t, _, _ = stepper.get_onboard_obs(allow_stale=(t > 0))
            if t > 0:
                hist = torch.cat([hist[:, 1:], torch.from_numpy(obs72_t).to(device).view(1, 1, 72)], dim=1)
                enc_hist = torch.cat([enc_hist[:, 1:], torch.from_numpy(enc97_t).to(device).view(1, 1, 97)], dim=1)
                enc_mask = torch.cat([enc_mask[:, 1:], torch.ones((1, 1), dtype=torch.bool, device=device)], dim=1)

            if ctx_need or ctx_steps >= ctx_int:
                z_raw = slow_enc(enc_hist, enc_mask).float()
                z_slow = smoother.push_and_compute(torch.tensor([0], device=device), z_raw)
                ctx_steps = 0
                ctx_need = False
            z_fast = fast_enc(enc_hist[:, -fast_len:], enc_mask[:, -fast_len:]).float()

            cmd_t = torch.from_numpy(cmds[t]).to(device).view(1, 3)
            td_dict = {"history": hist, "command": cmd_t}
            if actor_uses_ctx:
                td_dict["context"] = torch.cat([z_slow, z_fast], dim=-1)
            act_t = actor(TensorDict(td_dict, batch_size=[1], device=device)).float()[0].cpu().numpy()
            act_t = np.clip(act_t, -bound, bound)

            res = stepper.step_50hz(act_t, action_scale=act_scale, action_bound=bound)
            ctx_steps += 1
            steps_done += 1

            # Evaluate against TRUE MuJoCo physics (independent GT!)
            R_gt = _quat_to_rotmat(stepper.data.qpos[3:7])
            v_b = R_gt.T @ stepper.data.qvel[0:3]
            w_b = R_gt.T @ stepper.data.qvel[3:6]
            pitch, roll, _ = _quat_pitch_roll_yaw(stepper.data.qpos[3:7])

            vx_list.append(float(v_b[0]))
            vy_list.append(float(v_b[1]))
            wz_list.append(float(w_b[2]))
            ex = float(v_b[0] - cmds[t, 0])
            ey = float(v_b[1] - cmds[t, 1])
            ew = float(w_b[2] - cmds[t, 2])
            vx_errs.append(ex)
            vy_errs.append(ey)
            wz_errs.append(ew)
            vx_ov.append(max(0.0, float(v_b[0] - max(float(cmds[t, 0]), 0.0))))
            if in_transient[t]:
                trans_errs.append(math.sqrt(ex * ex + ey * ey))
            pitches.append(pitch)
            rolls.append(roll)
            heights.append(float(stepper.data.qpos[2]))

            p_lf = stepper.data.xpos[stepper.lfoot_id]
            p_rf = stepper.data.xpos[stepper.rfoot_id]
            y_axis = R_gt[:, 1]
            foot_widths.append(abs(float(np.dot(p_lf - p_rf, y_axis))))

            if res["terminated"]:
                fell = True
                break

        ex_arr = np.asarray(vx_errs, dtype=np.float64)
        ey_arr = np.asarray(vy_errs, dtype=np.float64)
        ew_arr = np.asarray(wz_errs, dtype=np.float64)
        p_arr = np.asarray(pitches, dtype=np.float64)
        r_arr = np.asarray(rolls, dtype=np.float64)
        fw_arr = np.asarray(foot_widths, dtype=np.float64)
        tail = slice(max(0, len(ex_arr) - 75), len(ex_arr))

        per_regime[reg] = {
            "surv_s": round(steps_done * 0.02, 2),
            "fell": fell,
            "vx_rmse": round(float(np.sqrt(np.mean(ex_arr**2))), 4),
            "vy_rmse": round(float(np.sqrt(np.mean(ey_arr**2))), 4),
            "wz_rmse": round(float(np.sqrt(np.mean(ew_arr**2))), 4),
            "transient_vxy_rmse": round(float(np.sqrt(np.mean(np.asarray(trans_errs) ** 2))), 4) if trans_errs else 0.0,
            "tail_vx_rmse": round(float(np.sqrt(np.mean(ex_arr[tail] ** 2))), 4),
            "max_vx_overshoot": round(float(np.max(vx_ov)), 4),
            "max_abs_pitch_deg": round(float(np.max(np.abs(p_arr))), 2),
            "max_abs_roll_deg": round(float(np.max(np.abs(r_arr))), 2),
            "min_z_m": round(float(np.min(heights)), 4),
            "foot_width_mean_m": round(float(np.mean(fw_arr)), 4),
            "foot_width_below_d0_pct": round(float(np.mean(fw_arr < Q1_ZERO_JOINT_FOOT_WIDTH_M) * 100.0), 2),
            "mean_vy_achieved": round(float(np.mean(vy_list[50:])) if len(vy_list) > 50 else 0.0, 4),
            "mean_wz_achieved": round(float(np.mean(wz_list[50:])) if len(wz_list) > 50 else 0.0, 4),
        }

    vals = list(per_regime.values())
    # L/R lateral & yaw symmetry
    lat_asym = 0.0
    if "lat_l" in per_regime and "lat_r" in per_regime:
        vl = abs(per_regime["lat_l"]["mean_vy_achieved"])
        vr = abs(per_regime["lat_r"]["mean_vy_achieved"])
        lat_asym = abs(vl - vr) / max(0.5 * (vl + vr), 1e-3) * 100.0
    yaw_asym = 0.0
    if "yaw_p" in per_regime and "yaw_m" in per_regime:
        wl = abs(per_regime["yaw_p"]["mean_wz_achieved"])
        wr = abs(per_regime["yaw_m"]["mean_wz_achieved"])
        yaw_asym = abs(wl - wr) / max(0.5 * (wl + wr), 1e-3) * 100.0

    summary = {
        "condition": condition,
        "mean_surv_s": round(float(np.mean([v["surv_s"] for v in vals])), 3),
        "fall_pct": round(float(np.mean([100.0 if v["fell"] else 0.0 for v in vals])), 1),
        "mean_vx_rmse": round(float(np.mean([v["vx_rmse"] for v in vals])), 4),
        "mean_vy_rmse": round(float(np.mean([v["vy_rmse"] for v in vals])), 4),
        "mean_wz_rmse": round(float(np.mean([v["wz_rmse"] for v in vals])), 4),
        "mean_transient_vxy_rmse": round(
            float(np.mean([v["transient_vxy_rmse"] for k, v in per_regime.items() if k != "stand"])), 4
        ),
        "mean_tail_vx_rmse": round(float(np.mean([v["tail_vx_rmse"] for v in vals])), 4),
        "max_vx_overshoot": round(float(np.max([v["max_vx_overshoot"] for v in vals])), 4),
        "max_abs_pitch_deg": round(float(np.max([v["max_abs_pitch_deg"] for v in vals])), 2),
        "max_abs_roll_deg": round(float(np.max([v["max_abs_roll_deg"] for v in vals])), 2),
        "foot_width_mean_m": round(float(np.mean([v["foot_width_mean_m"] for v in vals])), 4),
        "foot_width_below_d0_pct": round(float(np.mean([v["foot_width_below_d0_pct"] for v in vals])), 2),
        "lat_lr_asym_pct": round(float(lat_asym), 2),
        "yaw_lr_asym_pct": round(float(yaw_asym), 2),
    }
    return {"summary": summary, "per_regime": per_regime}


# ---------------------------------------------------------------------------
# True Physical Jacobian, H8/H24 Return Gradient & Pred-vs-True Gap under Target New Load
# ---------------------------------------------------------------------------
def _step_realstyle_deterministic_from_state(
    model: mujoco.MjModel,
    cfg: RealStyleSimCfg,
    qpos0: np.ndarray,
    qvel0: np.ndarray,
    last_action0: np.ndarray,
    tau_act0: np.ndarray,
    action_seq: np.ndarray,
    action_scale: float,
    action_bound: float,
) -> list[np.ndarray]:
    """Noise-free deterministic rollout of the exact target-load real-style physics for FD Jacobians."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos0
    data.qvel[:] = qvel0
    mujoco.mj_forward(model, data)

    qpos_idx = np.array(
        [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in Q1_CANONICAL_JOINT_NAMES],
        dtype=np.int32,
    )
    dof_idx = np.array(
        [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in Q1_CANONICAL_JOINT_NAMES],
        dtype=np.int32,
    )
    kp_eff = KP_CANON * np.asarray(cfg.kp_scale, dtype=np.float64)
    kd_eff = KD_CANON * np.asarray(cfg.kd_scale, dtype=np.float64)
    tau_bias = np.asarray(cfg.torque_bias_nm, dtype=np.float64) if cfg.enabled else np.zeros(22, dtype=np.float64)
    tau_alpha = (
        1.0 - math.exp(-0.005 / float(cfg.torque_lag_tau_s))
        if (cfg.enabled and cfg.torque_lag_tau_s > 1e-6)
        else 1.0
    )
    hold_n = int(cfg.action_delay_substeps) if cfg.enabled else 0

    la = last_action0.copy()
    tau_act = tau_act0.copy()
    states_57: list[np.ndarray] = []

    for k in range(action_seq.shape[0]):
        act = np.clip(action_seq[k], -action_bound, action_bound)
        q_tgt_prev = Q_DEF_CANON + action_scale * la
        q_tgt_new = Q_DEF_CANON + action_scale * act
        for s in range(4):
            q_tgt = q_tgt_prev if s < hold_n else q_tgt_new
            q_now = data.qpos[qpos_idx]
            dq_now = data.qvel[dof_idx]
            tau_cmd = np.clip(
                kp_eff * (q_tgt - q_now) - kd_eff * dq_now + tau_bias,
                -EFFORT_LIM_CANON,
                EFFORT_LIM_CANON,
            )
            tau_act = (1.0 - tau_alpha) * tau_act + tau_alpha * tau_cmd
            data.qfrc_applied[:] = 0.0
            data.qfrc_applied[dof_idx] = tau_act
            mujoco.mj_step(model, data)
        la = act.copy()
        R = _quat_to_rotmat(data.qpos[3:7])
        w_b = R.T @ data.qvel[3:6]
        s57 = np.concatenate(
            [data.qpos[0:3], data.qpos[3:7], data.qpos[qpos_idx], data.qvel[0:3], w_b, data.qvel[dof_idx]]
        ).astype(np.float32)
        states_57.append(s57)
    return states_57


def eval_target_load_jacobian_retgrad_and_gap(
    bundle: Any,
    rep: Any,
    tmp_env: Any,
    condition: str,
    cfg: RealStyleSimCfg = RealStyleSimCfg(),
    *,
    n_probes: int = 8,
    return_horizons: tuple[int, ...] = (8, 24),
    eps: float = 0.01,
    gamma: float = 0.99,
    seed: int = 777,
    device: str = "cuda:0",
    cached_probes: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate WM vs TRUE real-style target-load physics:
      1. 1-step Jacobian `J_dvx`, `J_dvy`, `J_dq_prop` consistency vs physical FD on target load.
      2. H8 and H24 Return Gradient `d(Return)/d(a_0)` cosine similarity vs physical FD on target load.
      3. H24 Imagined return vs True simulation return gap on target load.

    `cached_probes` allows sharing the exact same probe states + MuJoCo FD ground truths across
    all 5 experimental arms for fair, zero-variance comparison and fast execution.
    """
    model = build_realstyle_mjmodel(condition, cfg=cfg, include_visuals=False)
    max_h = max(return_horizons)
    L_s = int(bundle.history_encoder.history_length)
    L_f = int(bundle.fast_encoder.history_length)
    h_len = int(bundle.history_length)
    act_scale = float(bundle.env_cfg.action_scale)
    bound = float(bundle.env_cfg.action_bound)
    A_dim = 22
    prop_idx = list(PROPULSION_JOINT_INDICES)

    if cached_probes is None:
        # Roll out the policy (typically D_group_10500 baseline) in real-style target load to sample valid dynamic probes
        probes: list[dict[str, Any]] = []
        reg_list = ("fwd_05", "bwd_04", "lat_l", "start_stop_fwd", "cmd_switch_omni")
        stepper = RealStyleQ1Stepper(model, cfg=cfg, seed=seed)
        actor = bundle.actor.eval()
        slow_enc = bundle.history_encoder.eval()
        fast_enc = bundle.fast_encoder.eval()
        ctx_int = max(1, int(slow_enc.cfg.context_update_interval_steps))
        actor_uses_ctx = getattr(actor, "context_dim", 0) > 0

        for ri, reg in enumerate(reg_list):
            if len(probes) >= n_probes:
                break
            stepper.reset()
            cmds = make_realstyle_eval_schedule(reg, 260)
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

            # Record full trajectory so we have future `max_h` actions & commands
            snaps: list[dict[str, Any]] = []
            for t in range(260):
                obs72_t, enc97_t, _, _ = stepper.get_onboard_obs(allow_stale=(t > 0))
                if t > 0:
                    hist = torch.cat([hist[:, 1:], torch.from_numpy(obs72_t).to(device).view(1, 1, 72)], dim=1)
                    enc_hist = torch.cat([enc_hist[:, 1:], torch.from_numpy(enc97_t).to(device).view(1, 1, 97)], dim=1)
                    enc_mask = torch.cat([enc_mask[:, 1:], torch.ones((1, 1), dtype=torch.bool, device=device)], dim=1)
                if ctx_need or ctx_steps >= ctx_int:
                    with torch.no_grad():
                        z_slow = smoother.push_and_compute(torch.tensor([0], device=device), slow_enc(enc_hist, enc_mask).float())
                    ctx_steps = 0
                    ctx_need = False
                with torch.no_grad():
                    z_fast = fast_enc(enc_hist[:, -L_f:], enc_mask[:, -L_f:]).float()
                    td_d = {"history": hist, "command": torch.from_numpy(cmds[t]).to(device).view(1, 3)}
                    if actor_uses_ctx:
                        td_d["context"] = torch.cat([z_slow, z_fast], dim=-1)
                    act_t = actor(TensorDict(td_d, batch_size=[1], device=device)).float()[0].cpu().numpy()
                act_t = np.clip(act_t, -bound, bound)

                snaps.append(
                    {
                        "qpos": stepper.data.qpos.copy(),
                        "qvel": stepper.data.qvel.copy(),
                        "s57": stepper.get_true_state57(),
                        "last_action": stepper.last_action.copy(),
                        "tau_act": stepper.tau_act.copy(),
                        "enc_hist": enc_hist[0].cpu().numpy(),
                        "enc_mask": enc_mask[0].cpu().numpy(),
                        "action": act_t.astype(np.float64),
                        "cmd": cmds[t].copy(),
                    }
                )
                res = stepper.step_50hz(act_t, action_scale=act_scale, action_bound=bound)
                ctx_steps += 1
                if res["terminated"]:
                    break

            # Pick valid probe indices dynamically (handles both full 260-step rollouts and shorter ~55-step +6kg rollouts)
            max_pick = len(snaps) - max_h - 1
            if max_pick < 16:
                continue
            if max_pick >= 155:
                pick_ts = (90, 155)
            elif max_pick >= 60:
                pick_ts = (30, max_pick - 2)
            else:
                pick_ts = (max(16, max_pick // 2), max_pick)
            for t_pick in dict.fromkeys(pick_ts):
                if len(probes) >= n_probes:
                    break
                if t_pick + max_h >= len(snaps):
                    continue
                sp = snaps[t_pick]
                a_seq = np.stack([snaps[t_pick + k]["action"] for k in range(max_h)], axis=0)
                c_seq = np.stack([snaps[t_pick + k]["cmd"] for k in range(max_h)], axis=0)

                # Compute true noise-free target-load rollout & central-FD Jacobians + return gradients
                base_s57_list = _step_realstyle_deterministic_from_state(
                    model, cfg, sp["qpos"], sp["qvel"], sp["last_action"], sp["tau_act"], a_seq, act_scale, bound
                )
                base_s57_t = torch.from_numpy(np.stack(base_s57_list, axis=0)).to(device)
                base_rep = rep.represent(base_s57_t)
                base_aux = rep.extract_aux_state(base_s57_t)

                def _disc_returns(rep_seq: torch.Tensor, aux_seq: torch.Tensor, a_seq_np: np.ndarray) -> dict[int, float]:
                    ret = 0.0
                    outs: dict[int, float] = {}
                    pa = torch.from_numpy(sp["last_action"].astype(np.float32)).to(device).unsqueeze(0)
                    for k in range(max_h):
                        ak = torch.from_numpy(a_seq_np[k].astype(np.float32)).to(device).unsqueeze(0)
                        ck = torch.from_numpy(c_seq[k].astype(np.float32)).to(device).unsqueeze(0)
                        with torch.no_grad():
                            rk, _ = compute_q1_task_reward(
                                aux_state=aux_seq[k : k + 1],
                                rep_state=rep_seq[k : k + 1],
                                action=ak,
                                last_action=pa,
                                cmd=ck,
                                fk=tmp_env.fk,
                                default_joint_pos=tmp_env.default_joint_pos,
                                soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
                                posture_weights=tmp_env.posture_weights,
                                cfg=bundle.env_cfg.reward,
                                dt=0.02,
                            )
                        ret += (gamma**k) * float(rk[0].item())
                        pa = ak
                        if (k + 1) in return_horizons:
                            outs[k + 1] = ret
                    return outs

                true_rets = _disc_returns(base_rep, base_aux, a_seq)
                fd_J_vb1 = np.zeros((3, A_dim), dtype=np.float32)
                fd_J_qp1 = np.zeros((len(prop_idx), A_dim), dtype=np.float32)
                fd_g_rets = {rh: np.zeros(A_dim, dtype=np.float32) for rh in return_horizons}

                for j in range(A_dim):
                    ap = a_seq.copy()
                    am = a_seq.copy()
                    ap[0, j] += eps
                    am[0, j] -= eps
                    sp_list = _step_realstyle_deterministic_from_state(
                        model, cfg, sp["qpos"], sp["qvel"], sp["last_action"], sp["tau_act"], ap, act_scale, bound
                    )
                    sm_list = _step_realstyle_deterministic_from_state(
                        model, cfg, sp["qpos"], sp["qvel"], sp["last_action"], sp["tau_act"], am, act_scale, bound
                    )
                    rp_t = rep.represent(torch.from_numpy(np.stack(sp_list, axis=0)).to(device))
                    rm_t = rep.represent(torch.from_numpy(np.stack(sm_list, axis=0)).to(device))
                    ap_aux = rep.extract_aux_state(torch.from_numpy(np.stack(sp_list, axis=0)).to(device))
                    am_aux = rep.extract_aux_state(torch.from_numpy(np.stack(sm_list, axis=0)).to(device))

                    _, _, vp1, _, qp1, _ = decompose_rep_state(rp_t[0:1])
                    _, _, vm1, _, qm1, _ = decompose_rep_state(rm_t[0:1])
                    fd_J_vb1[:, j] = ((vp1[0] - vm1[0]) / (2.0 * eps)).cpu().numpy()
                    fd_J_qp1[:, j] = ((qp1[0, prop_idx] - qm1[0, prop_idx]) / (2.0 * eps)).cpu().numpy()

                    rets_p = _disc_returns(rp_t, ap_aux, ap)
                    rets_m = _disc_returns(rm_t, am_aux, am)
                    for rh in return_horizons:
                        fd_g_rets[rh][j] = (rets_p[rh] - rets_m[rh]) / (2.0 * eps)

                probes.append(
                    {
                        "s57": sp["s57"],
                        "last_action": sp["last_action"].astype(np.float32),
                        "enc_hist": sp["enc_hist"],
                        "enc_mask": sp["enc_mask"],
                        "a_seq": a_seq.astype(np.float32),
                        "c_seq": c_seq.astype(np.float32),
                        "true_rets": true_rets,
                        "fd_J_vb1": fd_J_vb1,
                        "fd_J_qp1": fd_J_qp1,
                        "fd_g_rets": fd_g_rets,
                    }
                )
        cached_probes = probes

    # Evaluate candidate bundle WM on the exact probe bank
    dyn = bundle.dynamics.eval()
    ldyn = bundle.latent_dynamics.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    for mod in (dyn, ldyn, slow_enc, fast_enc):
        mod.requires_grad_(False)

    n_p = len(cached_probes)
    wm_J_vb1 = torch.zeros((n_p, 3, A_dim), device=device)
    wm_J_qp1 = torch.zeros((n_p, len(prop_idx), A_dim), device=device)
    fd_J_vb1_t = torch.zeros((n_p, 3, A_dim), device=device)
    fd_J_qp1_t = torch.zeros((n_p, len(prop_idx), A_dim), device=device)
    wm_g_rets = {rh: torch.zeros((n_p, A_dim), device=device) for rh in return_horizons}
    fd_g_rets_t = {rh: torch.zeros((n_p, A_dim), device=device) for rh in return_horizons}
    wm_ret24_list, true_ret24_list = [], []

    for i, pr in enumerate(cached_probes):
        s0 = torch.from_numpy(pr["s57"]).to(device).unsqueeze(0)
        enc_h = torch.from_numpy(pr["enc_hist"]).to(device).unsqueeze(0)
        enc_m = torch.from_numpy(pr["enc_mask"]).to(device).unsqueeze(0)
        with torch.no_grad():
            z_s = slow_enc(enc_h, enc_m).float()
            z_f0 = fast_enc(enc_h[:, -L_f:], enc_m[:, -L_f:]).float()
            rep0 = rep.represent(s0)
            aux0 = rep.extract_aux_state(s0)

        a0 = torch.from_numpy(pr["a_seq"][0:1]).to(device).clone().requires_grad_(True)
        a_rest = torch.from_numpy(pr["a_seq"][1:]).to(device).unsqueeze(0)
        a_seq_t = torch.cat([a0.unsqueeze(1), a_rest], dim=1)

        pred_rep, pred_aux, _ = rollout_wm_slow_fast(dyn, ldyn, rep0, aux0, a_seq_t, z_s, z_f0)

        # 1-step Jacobians
        _, _, pv1, _, pq1, _ = decompose_rep_state(pred_rep[:, 0])
        for c in range(3):
            wm_J_vb1[i, c] = torch.autograd.grad(pv1[0, c], a0, retain_graph=True)[0][0].detach()
        for ji, pj in enumerate(prop_idx):
            wm_J_qp1[i, ji] = torch.autograd.grad(pq1[0, pj], a0, retain_graph=True)[0][0].detach()

        # Return gradients + imagined return
        ret_i = torch.zeros((), device=device)
        pa = torch.from_numpy(pr["last_action"]).to(device).unsqueeze(0)
        c_seq_t = torch.from_numpy(pr["c_seq"]).to(device).unsqueeze(0)
        for k in range(max_h):
            ak = a_seq_t[:, k]
            rk, _ = compute_q1_task_reward(
                aux_state=pred_aux[:, k],
                rep_state=pred_rep[:, k],
                action=ak,
                last_action=pa,
                cmd=c_seq_t[:, k],
                fk=tmp_env.fk,
                default_joint_pos=tmp_env.default_joint_pos,
                soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
                posture_weights=tmp_env.posture_weights,
                cfg=bundle.env_cfg.reward,
                dt=0.02,
            )
            ret_i = ret_i + (gamma**k) * rk[0]
            pa = ak
            if (k + 1) in wm_g_rets:
                is_last = (k + 1) == max_h
                wm_g_rets[k + 1][i] = torch.autograd.grad(ret_i, a0, retain_graph=not is_last)[0][0].detach()
            if (k + 1) == max_h:
                wm_ret24_list.append(float(ret_i.detach().item()))
                true_ret24_list.append(float(pr["true_rets"][max_h]))

        fd_J_vb1_t[i] = torch.from_numpy(pr["fd_J_vb1"]).to(device)
        fd_J_qp1_t[i] = torch.from_numpy(pr["fd_J_qp1"]).to(device)
        for rh in return_horizons:
            fd_g_rets_t[rh][i] = torch.from_numpy(pr["fd_g_rets"][rh]).to(device)

    ret_grad_out: dict[str, Any] = {}
    for rh in return_horizons:
        ret_grad_out[f"h{rh}"] = _compare_jacobians(wm_g_rets[rh].unsqueeze(1), fd_g_rets_t[rh].unsqueeze(1))

    wm_r24 = np.asarray(wm_ret24_list, dtype=np.float64)
    tr_r24 = np.asarray(true_ret24_list, dtype=np.float64)
    # Normalize per-step return gap so scale matches `eval_pred_vs_true_reward_gap`
    norm_factor = float(sum(gamma**k for k in range(max_h)))
    signed_gap = float(np.mean((wm_r24 - tr_r24) / norm_factor))
    abs_gap = float(np.mean(np.abs(wm_r24 - tr_r24) / norm_factor))

    result = {
        "condition": condition,
        "n_probes": n_p,
        "J_dvx_vs_target_fd": _compare_jacobians(wm_J_vb1[:, 0:1, :], fd_J_vb1_t[:, 0:1, :]),
        "J_dvy_vs_target_fd": _compare_jacobians(wm_J_vb1[:, 1:2, :], fd_J_vb1_t[:, 1:2, :]),
        "J_dq_prop_vs_target_fd": _compare_jacobians(wm_J_qp1, fd_J_qp1_t),
        "return_grads_vs_target_fd": ret_grad_out,
        "imagined_vs_true_return": {
            "horizon": max_h,
            "wm_mean_return": round(float(wm_r24.mean()), 4),
            "true_mean_return": round(float(tr_r24.mean()), 4),
            "signed_per_step_gap_wm_minus_true": round(signed_gap, 4),
            "abs_per_step_gap": round(abs_gap, 4),
        },
    }
    return result, cached_probes
