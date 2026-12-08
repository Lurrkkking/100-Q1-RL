"""Dataset loading for state-estimation benchmarks: strict separation of estimator INPUTS vs GT.

``load_run`` returns two dicts:
  inputs : only deployable signals (q, dq, tau, gyro, acc, emulated AHRS orientation, timestamps,
           applied actions) with an optional sensor-noise variant applied deterministically.
  gt     : simulator ground truth (root state, foot-sphere contact/slip) — evaluation/supervision ONLY.
Commands are returned separately in ``meta_arrays`` for analysis only (never estimator input).

Splits are by (preset, policy-variant, env index) => whole trajectories, never frames.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from pathlib import Path

import torch

from .e1_ekf import quat_wxyz_to_R

SUB = 4                 # physics substeps per control step
DT_SUB = 0.005
SPHERE_R = 0.008
GT_CONTACT_Z = 0.002    # sphere-bottom height [m] below which a sphere is in GT contact

ID_PRESETS = ["nominal", "friction_low", "friction_high", "torso_payload", "arm_payload", "leg_payload"]
HELDOUT_PRESETS = ["heldout_low_friction", "heldout_heavy_combined"]
EXTREME_PRESETS = ["ood_ice_friction", "ood_heavy_torso_3p5kg", "ood_asym_limb_heavy", "ood_extreme_combined"]


@dataclass(frozen=True)
class NoiseCfg:
    name: str
    gyro_white: float = 0.0
    gyro_bias: float = 0.0
    acc_white: float = 0.0
    acc_bias: float = 0.0
    q_white: float = 0.0
    dq_white: float = 0.0
    tau_white: float = 0.0
    ahrs_white_deg: float = 0.0
    ahrs_bias_deg: float = 0.0
    imu_delay_sub: int = 0   # IMU samples delayed relative to joints (in 5 ms substeps)


NOISE = {
    "clean": NoiseCfg("clean"),
    "nominal": NoiseCfg("nominal", 0.01, 0.005, 0.05, 0.05, 0.0005, 0.02, 0.25, 0.3, 0.5, 0),
    "heavy": NoiseCfg("heavy", 0.03, 0.015, 0.15, 0.15, 0.0015, 0.10, 1.0, 1.0, 1.5, 2),
}


def split_of(preset: str, cmd_mode: int, env_idx_in_block: int) -> str:
    if preset in HELDOUT_PRESETS or preset in EXTREME_PRESETS:
        return "test_ood"
    if cmd_mode == 2:
        return "test_dynswitch"
    k = env_idx_in_block % 4
    return {0: "train", 1: "train", 2: "val", 3: "test"}[k]


def _rot_small(axis_angle: torch.Tensor) -> torch.Tensor:
    from .e1_ekf import so3_exp
    return so3_exp(axis_angle)


def _yaw_R(yaw: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(yaw), torch.sin(yaw)
    z, o = torch.zeros_like(yaw), torch.ones_like(yaw)
    return torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, o], -1)], -2)


def load_run(path: Path | str, noise: str = "clean", seed: int = 0, env_sel: torch.Tensor | None = None):
    blob = torch.load(path, weights_only=False)
    d, meta = blob["data"], blob["meta"]
    E = d["sens/q"].shape[0]
    sel = torch.arange(E) if env_sel is None else env_sel
    g = torch.Generator().manual_seed(
        seed * 7919 + zlib.crc32(meta["preset"].encode()) % 10007 + (1 if meta["policy_noise"] else 0)
        + 31 * zlib.crc32(noise.encode()) % 997)
    nc = NOISE[noise]
    f = lambda k: d[k][sel].to(torch.float64)
    q, dq, tau, gyro, acc = f("sens/q"), f("sens/dq"), f("sens/tau"), f("sens/gyro"), f("sens/acc")
    B, TS = q.shape[:2]
    quat_gt = f("gt/root_quat")
    R_gt = quat_wxyz_to_R(quat_gt)

    def rn(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float64)

    # Emulated vendor AHRS: true attitude * per-episode bias * white noise, with arbitrary yaw offset.
    yaw_off = (torch.rand(B, generator=g, dtype=torch.float64) * 2 - 1) * math.pi
    bias = rn(B, 3) * math.radians(nc.ahrs_bias_deg); bias[:, 2] = 0
    white = rn(B, TS, 3) * math.radians(nc.ahrs_white_deg); white[..., 2] = 0
    R_ahrs = _yaw_R(yaw_off)[:, None] @ R_gt @ _rot_small(bias)[:, None] @ _rot_small(white)

    gyro_n = gyro + rn(B, 1, 3) * nc.gyro_bias + rn(B, TS, 3) * nc.gyro_white
    acc_n = acc + rn(B, 1, 3) * nc.acc_bias + rn(B, TS, 3) * nc.acc_white
    if nc.imu_delay_sub > 0:
        k = nc.imu_delay_sub
        gyro_n = torch.cat([gyro_n[:, :1].expand(B, k, 3), gyro_n[:, :-k]], 1)
        acc_n = torch.cat([acc_n[:, :1].expand(B, k, 3), acc_n[:, :-k]], 1)
        R_ahrs = torch.cat([R_ahrs[:, :1].expand(B, k, 3, 3), R_ahrs[:, :-k]], 1)
    inputs = {
        "t": torch.arange(TS, dtype=torch.float64)[None].expand(B, TS) * DT_SUB,
        "q": q + rn(B, TS, 22) * nc.q_white,
        "dq": dq + rn(B, TS, 22) * nc.dq_white,
        "tau": tau + rn(B, TS, 22) * nc.tau_white,
        "gyro": gyro_n,
        "acc": acc_n,
        "R_ahrs": R_ahrs,
        "action": d["ctrl/action"][sel].to(torch.float64),
        "prev_action": d["ctrl/prev_action"][sel].to(torch.float64),
    }
    ctrl_reset = d["ctrl/reset"][sel]
    sub_reset = torch.zeros(B, TS, dtype=torch.bool)
    sub_reset[:, ::SUB] = ctrl_reset
    inputs["reset_sub"] = sub_reset
    inputs["reset_ctrl"] = ctrl_reset

    sp = f("gt/sphere_pos_w")      # (B,TS,8,3)
    sv = f("gt/sphere_vel_w")
    bottom_z = sp[..., 2] - SPHERE_R
    sc = bottom_z < GT_CONTACT_Z   # (B,TS,8)
    foot_c = torch.stack([sc[..., :4].any(-1), sc[..., 4:].any(-1)], -1)
    hspd = sv[..., :2].norm(dim=-1)
    slip = torch.stack([(hspd[..., :4] * sc[..., :4]).amax(-1), (hspd[..., 4:] * sc[..., 4:]).amax(-1)], -1)
    v_w = f("gt/root_lin_vel_w")
    w_w = f("gt/root_ang_vel_w")
    Rt = R_gt.transpose(-1, -2)
    gt = {
        "root_pos": f("gt/root_pos"), "quat": quat_gt, "R": R_gt,
        "v_w": v_w, "v_b": (Rt @ v_w.unsqueeze(-1)).squeeze(-1), "w_b": (Rt @ w_w.unsqueeze(-1)).squeeze(-1),
        "foot_contact": foot_c, "foot_slip": slip, "sphere_bottom_z": bottom_z,
        "post_full_state": d["gt/post_full_state"][sel].to(torch.float64),
        "reward_gt": d["ctrl/reward_gt"][sel].to(torch.float64),
        "r_track_lin_gt": d["ctrl/r_track_lin_gt"][sel].to(torch.float64),
        "terminated": d["ctrl/terminated"][sel],
    }
    cmd_mode = d["meta/cmd_mode"][sel]
    regime_idx = d["meta/regime_idx"][sel]
    n_fixed = len(meta["regimes"]) * int((d["meta/regime_idx"] >= 0).sum() // len(meta["regimes"]))
    block_idx = []
    for e in sel.tolist():
        cm = int(d["meta/cmd_mode"][e])
        if cm == 0:
            per = int((d["meta/regime_idx"] == d["meta/regime_idx"][e]).sum())
            block_idx.append(e % per)
        elif cm == 1:
            block_idx.append(e - n_fixed)
        else:
            block_idx.append(e)
    splits = [split_of(meta["preset"], int(cm), bi) for cm, bi in zip(cmd_mode.tolist(), block_idx)]
    meta_arrays = {"command": d["ctrl/command"][sel].to(torch.float64), "cmd_mode": cmd_mode,
                   "regime_idx": regime_idx, "split": splits}
    return inputs, gt, meta_arrays, meta


def ctrl_index(T_ctrl: int) -> torch.Tensor:
    """Substep index aligned with the post-step state of each control step (last substep)."""
    return torch.arange(T_ctrl) * SUB + (SUB - 1)
