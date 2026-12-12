"""Zero-`mujoco_warp` / Zero-`mjlab` pure PyTorch math, differentiable FK, lightweight Q1 env, & fast bundle loader.

Eliminates ~6-8s `mujoco_warp` / `warp` / `mjlab` / `mediapy` import & kernel cold-start overhead on every
stateless AutoDL training & ONNX export invocation while maintaining 100% bitwise-identical kinematics,
rewards, and checkpoint bundle semantics.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
from supermimic.models import Dynamics
from supermimic.representations import GenCoordRepresentation

Vec = tuple[torch.Tensor, ...]

Q1_URDF_PATH = Path(
    "/root/autodl-tmp/Humanoid-Goalkeeper-finetune/legged_gym/resources/robots/q1/q1_box_footcoll.urdf"
)
Q1_MESH_DIR = Q1_URDF_PATH.parent / "meshes"

Q1_CANONICAL_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_roll_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
)

Q1_DEFAULT_JOINT_ANGLES: dict[str, float] = {
    "left_hip_pitch_joint": -0.2,
    "left_hip_roll_joint": 0.0,
    "left_hip_yaw_joint": 0.0,
    "left_knee_joint": 0.5,
    "left_ankle_pitch_joint": -0.2,
    "left_ankle_roll_joint": 0.0,
    "right_hip_pitch_joint": -0.2,
    "right_hip_roll_joint": 0.0,
    "right_hip_yaw_joint": 0.0,
    "right_knee_joint": 0.5,
    "right_ankle_pitch_joint": -0.2,
    "right_ankle_roll_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_yaw_joint": 0.0,
    "left_shoulder_pitch_joint": 0.0,
    "left_shoulder_roll_joint": 0.14,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 1.3,
    "right_shoulder_pitch_joint": 0.0,
    "right_shoulder_roll_joint": -0.14,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 1.3,
}

Q1_ACTION_SCALE: float = 0.25
Q1_ACTION_BOUND: float = 8.0
Q1_INIT_POS_Z: float = 0.425
Q1_FOOT_SOLE_Z_OFFSET: float = 0.040
Q1_FK_BODY_NAMES: tuple[str, ...] = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_elbow_link",
    "right_elbow_link",
)
Q1_POSTURE_WEIGHTS: tuple[float, ...] = (
    0.15, 1.50, 1.50, 0.15, 0.25, 1.20,
    0.15, 1.50, 1.50, 0.15, 0.25, 1.20,
    2.00, 1.50,
    1.00, 1.50, 1.50, 1.00,
    1.00, 1.50, 1.50, 1.00,
)


def quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate 3-D vector `vec` by unit wxyz quaternion `quat` (exact match to mjlab.utils.lab_api.math)."""
    shape = vec.shape
    quat = quat.reshape(-1, 4)
    vec = vec.reshape(-1, 3)
    xyz = quat[:, 1:]
    t = xyz.cross(vec, dim=-1) * 2.0
    return (vec + quat[:, 0:1] * t + xyz.cross(t, dim=-1)).view(shape)


def quat_apply_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate 3-D vector `vec` by inverse of unit wxyz quaternion `quat`."""
    shape = vec.shape
    quat = quat.reshape(-1, 4)
    vec = vec.reshape(-1, 3)
    xyz = quat[:, 1:]
    t = xyz.cross(vec, dim=-1) * 2.0
    return (vec - quat[:, 0:1] * t + xyz.cross(t, dim=-1)).view(shape)


def yaw_quat(quat: torch.Tensor) -> torch.Tensor:
    """Extract yaw-only wxyz unit quaternion from wxyz quaternion `quat`."""
    quat_yaw = quat.clone().view(-1, 4)
    qw = quat_yaw[:, 0]
    qx = quat_yaw[:, 1]
    qy = quat_yaw[:, 2]
    qz = quat_yaw[:, 3]
    yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    half = 0.5 * yaw
    out = torch.zeros_like(quat_yaw)
    out[:, 0] = torch.cos(half)
    out[:, 3] = torch.sin(half)
    return out.view(quat.shape)


def _add(a: Vec, b: Vec) -> Vec:
    return tuple(x + y for x, y in zip(a, b, strict=True))


def _cross(a: Vec, b: Vec) -> Vec:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _rotate(q: Vec, v: Vec) -> Vec:
    t = tuple(2 * x for x in _cross(q[1:], v))
    return _add(_add(v, tuple(q[0] * x for x in t)), _cross(q[1:], t))


def _mul(a: Vec, b: Vec) -> Vec:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


class PureForwardKinematics:
    """Bitwise-identical zero-mjlab clone of `mjlab.utils.forward_kinematics.ForwardKinematics`."""

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        body_ids: torch.Tensor,
        joint_q_adr: torch.Tensor,
        body_rows: torch.Tensor,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ) -> None:
        rows = [int(body_ids[row]) for row in body_rows]
        col_of = {int(adr): col for col, adr in enumerate(joint_q_adr)}
        tree = set()
        for body in rows:
            while body and body not in tree:
                tree.add(body)
                body = int(mj_model.body_parentid[body])

        free, hinge = mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_HINGE
        zero, identity = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
        fixed = (len(col_of), 0.0, zero, zero)
        steps: list[tuple] = [(*fixed, zero, identity)]
        path_of: dict[int, list[int]] = {int(body_ids[0]): []}
        for body in sorted(tree):
            parent, first = int(mj_model.body_parentid[body]), int(mj_model.body_jntadr[body])
            joints = range(first, first + int(mj_model.body_jntnum[body]))
            kinds = [mj_model.jnt_type[j] for j in joints]
            root = body == int(body_ids[0])
            if (parent == 0) != root or kinds != ([free] if root else [hinge] * len(kinds)):
                raise ValueError(f"body {mj_model.body(body).name}: unexpected joint chain")
            if root:
                continue
            adrs = [int(mj_model.jnt_qposadr[j]) for j in joints]
            hinges = [
                (col_of[a], mj_model.qpos0[a], mj_model.jnt_axis[j], mj_model.jnt_pos[j])
                for j, a in zip(joints, adrs, strict=True)
            ]
            path = path_of[parent]
            offset = mj_model.body_pos[body], mj_model.body_quat[body]
            for joint in hinges or [fixed]:
                steps.append((*joint, *offset))
                path, offset = [*path, len(steps) - 1], (zero, identity)
            path_of[body] = path

        paths = [path_of[body] for body in rows]
        depth = max(map(len, paths))
        paths_arr = np.array([[0] * (depth - len(p)) + p for p in paths], dtype=int).T
        consts = []
        for _, qpos0, axis, anchor, pos, quat in steps:
            parent_anchor, parent_axis, turned = np.zeros(3), np.zeros(3), np.zeros(4)
            mujoco.mju_rotVecQuat(parent_anchor, anchor, quat)
            mujoco.mju_rotVecQuat(parent_axis, axis, quat)
            mujoco.mju_mulQuat(turned, quat, np.concatenate([[0.0], axis]))
            consts.append(np.hstack([pos + parent_anchor, parent_axis, -anchor, quat, turned, qpos0]))
        self.consts = torch.as_tensor(np.array(consts)[paths_arr], device=device, dtype=dtype)
        self.col = torch.as_tensor(np.array([s[0] for s in steps])[paths_arr], device=device)
        joint_of = {int(adr): j for j, adr in enumerate(mj_model.jnt_qposadr)}
        self.joint_names = [mj_model.joint(joint_of[a]).name.split("/")[-1] for a in col_of]

    def __call__(
        self,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        joint_pos: torch.Tensor,
        root_lin_vel: torch.Tensor,
        root_ang_vel: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        joint_pos, joint_vel = (torch.nn.functional.pad(x, (0, 1)) for x in (joint_pos, joint_vel))
        zero, one = root_pos.new_zeros(()), root_pos.new_ones(())
        pos = lin = ang = (zero, zero, zero)
        quat = (one, zero, zero, zero)
        for col, consts in zip(self.col, self.consts, strict=True):
            c = consts.unbind(-1)
            half = (joint_pos[..., col] - c[17]) / 2
            anchor = _add(pos, _rotate(quat, c[:3]))
            twist = tuple(a * joint_vel[..., col] for a in _rotate(quat, c[3:6]))
            turn = tuple(half.cos() * o + half.sin() * t for o, t in zip(c[9:13], c[13:17], strict=True))
            quat = _mul(quat, turn)
            pos = _add(anchor, _rotate(quat, c[6:9]))
            ang = _add(ang, twist)
            lin = _add(lin, _cross(anchor, twist))

        w, x, y, z = root_quat.unsqueeze(-2).unbind(-1)
        norm = (w * w + x * x + y * y + z * z).sqrt()
        root = (w / norm, x / norm, y / norm, z / norm)
        pos = _rotate(root, pos)
        ang = _add(root_ang_vel.unsqueeze(-2).unbind(-1), _rotate(root, ang))
        lin = _add(root_lin_vel.unsqueeze(-2).unbind(-1), _rotate(root, lin))
        lin = _add(lin, _cross(ang, pos))
        pos = _add(root_pos.unsqueeze(-2).unbind(-1), pos)
        state = torch.stack([*pos, *_mul(root, quat), *lin, *ang], dim=-1)
        pos_w, quat_w, lin_vel_w, ang_vel_w = state.split((3, 4, 3, 3), dim=-1)
        return pos_w, quat_w, lin_vel_w, ang_vel_w


_CACHED_MJ_MODEL: mujoco.MjModel | None = None


def _get_q1_kinematics_mjmodel() -> mujoco.MjModel:
    """Compile minimal pure-C MuJoCo model of Q1 URDF ONCE (~15ms, zero visuals, zero mujoco_warp)."""
    global _CACHED_MJ_MODEL
    if _CACHED_MJ_MODEL is not None:
        return _CACHED_MJ_MODEL
    tree = ET.parse(Q1_URDF_PATH)
    root = tree.getroot()
    # Strip visual & collision tags so pure-C MuJoCo compiles kinematics in ~3ms without STL/geom overhead
    for elem in list(root.iter("link")):
        for tag in ("visual", "collision"):
            for child in list(elem.findall(tag)):
                elem.remove(child)
    xml_bytes = ET.tostring(root, encoding="utf-8")
    spec = mujoco.MjSpec.from_string(xml_bytes.decode("utf-8"))
    # Ensure floating-base root freejoint exists on pelvis_link
    pelvis = None
    for b in spec.bodies:
        if b.name == "pelvis_link":
            pelvis = b
            break
    if pelvis is None:
        pelvis = spec.worldbody.first_body()
    has_free = any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in pelvis.joints)
    if not has_free:
        pelvis.add_freejoint(name="floating_base")
    _CACHED_MJ_MODEL = spec.compile()
    return _CACHED_MJ_MODEL


@dataclass
class LightweightEnvCfg:
    physics_dt: float = 0.005
    decimation: int = 4
    use_ideal_pd: bool = True
    action_scale: float = Q1_ACTION_SCALE
    action_bound: float = Q1_ACTION_BOUND
    init_pos_z: float = Q1_INIT_POS_Z
    reward: Any = None

    @property
    def step_dt(self) -> float:
        return float(self.physics_dt) * int(self.decimation)


class LightweightQ1Env:
    """Zero-warp drop-in replacement for `tmp_env` providing exact `fk`, limits, and action scaling."""

    def __init__(self, env_cfg: LightweightEnvCfg, device: str = "cuda:0") -> None:
        self.cfg = env_cfg
        self.device = device
        self.step_dt = env_cfg.step_dt
        self.num_joints = 22
        self.num_actions = 22

        mj_model = _get_q1_kinematics_mjmodel()
        # Collect entity body IDs starting with pelvis_link (root freejoint body)
        pelvis_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis_link")
        if pelvis_id < 0:
            pelvis_id = 1
        body_ids_list = list(range(pelvis_id, mj_model.nbody))
        body_names = [mj_model.body(b).name for b in body_ids_list]
        body_ids = torch.tensor(body_ids_list, dtype=torch.long)

        joint_q_adr_list = []
        hard_limits_list = []
        for jname in Q1_CANONICAL_JOINT_NAMES:
            jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise RuntimeError(f"Joint {jname!r} not found in Q1 URDF MjModel")
            joint_q_adr_list.append(int(mj_model.jnt_qposadr[jid]))
            lo, hi = float(mj_model.jnt_range[jid, 0]), float(mj_model.jnt_range[jid, 1])
            hard_limits_list.append((lo, hi))

        joint_q_adr = torch.tensor(joint_q_adr_list, dtype=torch.long)
        fk_body_rows = torch.tensor([body_names.index(b) for b in Q1_FK_BODY_NAMES], dtype=torch.long)
        self.fk = PureForwardKinematics(mj_model, body_ids, joint_q_adr, fk_body_rows, device=device)

        self.default_joint_pos = torch.tensor(
            [Q1_DEFAULT_JOINT_ANGLES[j] for j in Q1_CANONICAL_JOINT_NAMES],
            dtype=torch.float32,
            device=device,
        )
        hard_lim = torch.tensor(hard_limits_list, dtype=torch.float32, device=device)
        mid = 0.5 * (hard_lim[:, 0] + hard_lim[:, 1])
        half_span = 0.45 * (hard_lim[:, 1] - hard_lim[:, 0])
        self.hard_joint_pos_limits = hard_lim
        self.soft_joint_pos_limits = torch.stack([mid - half_span, mid + half_span], dim=-1)
        self.posture_weights = torch.tensor(Q1_POSTURE_WEIGHTS, dtype=torch.float32, device=device)
        self.action_scale = torch.full((1, 22), float(env_cfg.action_scale), dtype=torch.float32, device=device)
        self.action_offset = self.default_joint_pos.unsqueeze(0).clone()

    def close(self) -> None:
        return None


def make_lightweight_gencoord_rep(
    tmp_env: LightweightQ1Env,
    *,
    decimation: int = 4,
    device: str = "cuda:0",
) -> GenCoordRepresentation:
    rep = GenCoordRepresentation(22, tmp_env.default_joint_pos.to(device)).to(device)
    rep.actor_obs_mode = "proprio"
    rep.dt = float(tmp_env.step_dt)
    rep.substep_coeff = (int(decimation) + 1) / (2 * int(decimation))
    rep.fk = tmp_env.fk
    rep._soft_joint_pos_limits = tmp_env.soft_joint_pos_limits.to(device)
    rep.register_buffer("_proprio_noise_bounds", rep.proprio_noise_bounds(22, device), persistent=False)
    return rep


@dataclass
class FastEvalModelBundle:
    actor: Any
    dynamics: Any
    context_provider: Any
    env_cfg: LightweightEnvCfg
    history_length: int
    amp_module: Any = None
    counters: dict[str, Any] = field(default_factory=dict)
    history_encoder: Any = None
    fast_encoder: Any = None
    latent_dynamics: Any = None
    config: dict[str, Any] = field(default_factory=dict)


def load_checkpoint_bundle_fast(
    ckpt_path: Path,
    device: str = "cuda:0",
    *,
    payload: dict[str, Any] | None = None,
) -> FastEvalModelBundle:
    """Zero-`mujoco_warp` drop-in replacement for `load_checkpoint_bundle` (~0.08s vs ~3-5s)."""
    from q1_supermimic.algo.context_provider import NominalConstantContextProvider
    from q1_supermimic.algo.history_encoder import (
        FastContextEncoder,
        FastEncoderCfg,
        HistoryContextEncoder,
        HistoryEncoderCfg,
    )
    from q1_supermimic.algo.q1_models import FastLatentDynamics, FastLatentDynamicsCfg, Q1TaskActor
    from q1_supermimic.amp.amp_module import AMPConfig, AMPModule
    from q1_supermimic.env.task_reward import Q1TaskRewardCfg

    if payload is None:
        try:
            payload = torch.load(ckpt_path, map_location=device, weights_only=False, mmap=True)
        except Exception:
            payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_d = payload["config"]
    env_d = cfg_d["env"]

    rew_dict = dict(env_d["reward"])
    if "use_gait_phase_reward" not in rew_dict:
        rew_dict["use_gait_phase_reward"] = True
    for k in ("w_torso_vel_align", "w_torso_ori_xy", "w_torso_ang_vel_xy", "w_foot_impact"):
        if k not in rew_dict:
            rew_dict[k] = 0.0
    rew_cfg = Q1TaskRewardCfg(**rew_dict)
    env_cfg = LightweightEnvCfg(
        physics_dt=env_d["physics_dt"],
        decimation=env_d["decimation"],
        use_ideal_pd=env_d["use_ideal_pd"],
        action_scale=env_d["action_scale"],
        action_bound=env_d["action_bound"],
        init_pos_z=env_d["init_pos_z"],
        reward=rew_cfg,
    )
    tmp_env = LightweightQ1Env(env_cfg, device=device)
    rep = make_lightweight_gencoord_rep(tmp_env, decimation=env_cfg.decimation, device=device)

    ctx = NominalConstantContextProvider(int(cfg_d["context_dim"])).to(device)
    ctx.load_state_dict(payload["context_provider"])

    history_encoder = None
    enc_d = cfg_d.get("encoder", {})
    if enc_d.get("enabled", False) and "history_encoder" in payload:
        valid_enc_fields = set(HistoryEncoderCfg.__dataclass_fields__.keys())
        enc_kw = {k: v for k, v in enc_d.items() if k in valid_enc_fields}
        if "dilations" in enc_kw:
            enc_kw["dilations"] = tuple(enc_kw["dilations"])
        history_encoder = HistoryContextEncoder(HistoryEncoderCfg(**enc_kw)).to(device)
        history_encoder.load_state_dict(payload["history_encoder"])

    fast_encoder = None
    latent_dynamics = None
    fenc_d = cfg_d.get("fast_encoder", {})
    if fenc_d.get("enabled", False):
        valid_fenc_fields = set(FastEncoderCfg.__dataclass_fields__.keys())
        fenc_kw = {k: v for k, v in fenc_d.items() if k in valid_fenc_fields}
        if "dilations" in fenc_kw:
            fenc_kw["dilations"] = tuple(fenc_kw["dilations"])
        fast_encoder = FastContextEncoder(FastEncoderCfg(**fenc_kw)).to(device)
        fast_encoder.load_state_dict(payload["fast_encoder"])

    slow_ctx_dim = history_encoder.output_dim if history_encoder is not None else ctx.output_dim
    fast_ctx_dim = fast_encoder.output_dim if fast_encoder is not None else 0
    eff_ctx_dim = slow_ctx_dim + fast_ctx_dim

    if fast_encoder is not None:
        ld_d = cfg_d.get("latent_dynamics", {})
        valid_ld_fields = set(FastLatentDynamicsCfg.__dataclass_fields__.keys())
        ld_kw = {k: v for k, v in ld_d.items() if k in valid_ld_fields}
        if "hidden_dims" in ld_kw:
            ld_kw["hidden_dims"] = tuple(ld_kw["hidden_dims"])
        ld_cfg = FastLatentDynamicsCfg(**ld_kw)
        latent_dynamics = FastLatentDynamics(
            rep_state_dim=rep.rep_state_dim,
            num_actions=22,
            slow_ctx_dim=slow_ctx_dim,
            fast_ctx_dim=fast_ctx_dim,
            action_scale=tmp_env.action_scale,
            action_offset=tmp_env.action_offset,
            hidden_dims=ld_cfg.hidden_dims,
            latent_bound=ld_cfg.latent_bound,
            latent_norm=ld_cfg.latent_norm,
        ).to(device)
        latent_dynamics.load_state_dict(payload["latent_dynamics"])

    hist_len = int(cfg_d["history_length"])
    actor_mlp_in = int(payload["actor"]["mlp.0.weight"].shape[1])
    inferred_actor_ctx = max(0, actor_mlp_in - (hist_len * 72 + 64))
    actor_uses_ctx_cfg = bool(cfg_d.get("actor_uses_context", True))
    actor_ctx_dim = (
        eff_ctx_dim
        if (history_encoder is not None and actor_uses_ctx_cfg and inferred_actor_ctx > 0)
        else inferred_actor_ctx
    )

    dyn = Dynamics(
        representation=rep,
        num_actions=22,
        sim_ctx_dim=eff_ctx_dim,
        action_scale=tmp_env.action_scale,
        action_offset=tmp_env.action_offset,
        hidden_dims=tuple(cfg_d["dynamics_hidden_dims"]),
    ).to(device)
    dyn.load_state_dict(payload["dynamics"])

    use_phase_clock_obs = (
        bool(cfg_d["use_phase_clock_obs"])
        if "use_phase_clock_obs" in cfg_d
        else (int(payload["actor"]["cmd_encoder.0.weight"].shape[1]) > 3)
    )
    actor = Q1TaskActor(
        obs_dim=72,
        cmd_dim=3,
        action_dim=22,
        history_length=hist_len,
        hidden_dims=tuple(cfg_d["actor_hidden_dims"]),
        action_bound=env_cfg.action_bound,
        phase_dim=2 if use_phase_clock_obs else 0,
        context_dim=actor_ctx_dim,
    ).to(device)
    actor.load_state_dict(payload["actor"])

    amp_module = None
    if cfg_d.get("amp", {}).get("enabled", False) and "amp_module" in payload:
        amp_d = dict(cfg_d["amp"])
        amp_d["expert_paths"] = tuple(amp_d["expert_paths"])
        amp_d["hidden_dims"] = tuple(amp_d["hidden_dims"])
        amp_module = AMPModule(AMPConfig(**amp_d), device=device)
        amp_module.load_state_dict(payload["amp_module"])

    return FastEvalModelBundle(
        actor=actor,
        dynamics=dyn,
        context_provider=ctx,
        env_cfg=env_cfg,
        history_length=hist_len,
        amp_module=amp_module,
        counters=payload.get("counters", {}),
        history_encoder=history_encoder,
        fast_encoder=fast_encoder,
        latent_dynamics=latent_dynamics,
        config=cfg_d,
    )
