"""Q1 AMP reference motion dataset loader with strict schema & default_dof_pos audit."""
from __future__ import annotations

from pathlib import Path

import torch
from mjlab.utils.forward_kinematics import ForwardKinematics

from q1_supermimic.amp.amp_features import (
    Q1_AMP_FEATURE_DIM,
    Q1_AMP_TRANSITION_DIM,
    extract_q1_amp_features_from_full_state,
)
from q1_supermimic.assets.q1_asset import Q1_CANONICAL_JOINT_NAMES, Q1_DEFAULT_JOINT_ANGLES

# Curated clean Q1 nominal locomotion reference clips (50 Hz, aligned to Q1_DEFAULT_JOINT_ANGLES)
# covering standing (0 m/s), walking (~0.37 m/s), and moderate jogging (~0.94 m/s) for vx in [0, 1.0].
# Excluded after visual+numeric audit:
#   - stand_ref_motion_final_amp_q1.pt: narrow foot spacing (~0.088 m) conflicts with min_feet_lat_dist=0.10 m.
#   - run_stage1_amp_q1_BG_Moderate_speed_running_00168_1s_5p5s.pt: high-speed sprint (up to 2.37 m/s, |wz|=2.79)
#     outside nominal walking command range [-0.5, 1.0] m/s.
DEFAULT_Q1_AMP_PATHS: tuple[str, ...] = (
    "/root/autodl-tmp/supermimic_ws/env_runtime/datasets/q1_amp/standv2_final_amp_q1.pt",
    "/root/autodl-tmp/supermimic_ws/env_runtime/datasets/q1_amp/walk_ref_motion_final_amp_q1.pt",
    "/root/autodl-tmp/Humanoid-Goalkeeper-finetune/legged_gym/resources/datasets/q1_goalkeeper/run_stage1_amp_q1_BG_Moderate_speed_running_00001_2s_5s.pt",
)


# Exact Q1 22-DoF L/R mirror map under XZ-plane reflection (y -> -y):
# - Swap left leg [0..5] <-> right leg [6..11] and left arm [14..17] <-> right arm [18..21].
# - Preserve pitch (Y-axis) joint signs (+1); negate roll (X-axis) and yaw (Z-axis) signs (-1),
#   including waist_roll [12] and waist_yaw [13].
Q1_MIRROR_DOF_PERM: tuple[int, ...] = (
    6, 7, 8, 9, 10, 11,      # left leg  <- right leg
    0, 1, 2, 3, 4, 5,        # right leg <- left leg
    12, 13,                  # waist_roll, waist_yaw
    18, 19, 20, 21,          # left arm  <- right arm
    14, 15, 16, 17,          # right arm <- left arm
)
Q1_MIRROR_DOF_SIGN: tuple[float, ...] = (
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,   # left leg:  pitch(+), roll(-), yaw(-), knee(+), apitch(+), aroll(-)
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,   # right leg
    -1.0, -1.0,                        # waist_roll(-), waist_yaw(-)
    1.0, -1.0, -1.0, 1.0,              # left arm:  spitch(+), sroll(-), syaw(-), elbow(+)
    1.0, -1.0, -1.0, 1.0,              # right arm
)


def mirror_q1_full_state(full_state: torch.Tensor) -> torch.Tensor:
    """Reflect Q1 GenCoord ``full_state`` ``(..., 57)`` across the XZ plane (left <-> right).

    Layout: ``[root_pos(3), root_quat_wxyz(4), dof_pos(22), root_lin_vel_w(3), root_ang_vel_w(3), dof_vel(22)]``.
    """
    device = full_state.device
    dtype = full_state.dtype
    perm = torch.tensor(Q1_MIRROR_DOF_PERM, device=device, dtype=torch.long)
    sign = torch.tensor(Q1_MIRROR_DOF_SIGN, device=device, dtype=dtype)

    rp = full_state[..., 0:3].clone()
    rp[..., 1] = -rp[..., 1]

    # Reflection across XZ plane maps quat (w, x, y, z) -> (w, -x, +y, -z) (flips roll & yaw, keeps pitch)
    rq = full_state[..., 3:7].clone()
    rq[..., 1] = -rq[..., 1]
    rq[..., 3] = -rq[..., 3]

    dp = full_state[..., 7:29].index_select(-1, perm) * sign

    rlv = full_state[..., 29:32].clone()
    rlv[..., 1] = -rlv[..., 1]

    # Angular velocity is an axial vector: det(M) * M * w = (-wx, +wy, -wz)
    rav = full_state[..., 32:35].clone()
    rav[..., 0] = -rav[..., 0]
    rav[..., 2] = -rav[..., 2]

    dv = full_state[..., 35:57].index_select(-1, perm) * sign
    return torch.cat([rp, rq, dp, rlv, rav, dv], dim=-1)


def mirror_q1_amp_features(feat: torch.Tensor) -> torch.Tensor:
    """Reflect 78-D Q1 AMP frame features ``(..., 78)`` directly across the XZ plane (left <-> right)."""
    device = feat.device
    dtype = feat.dtype
    perm = torch.tensor(Q1_MIRROR_DOF_PERM, device=device, dtype=torch.long)
    sign = torch.tensor(Q1_MIRROR_DOF_SIGN, device=device, dtype=dtype)

    out = feat.clone()
    # [0]: root_height unchanged
    # [1:4]: projected_gravity_body -> (gx, -gy, gz)
    out[..., 2] = -out[..., 2]
    # [4:7]: root_lin_vel_heading -> (vx, -vy, vz)
    out[..., 5] = -out[..., 5]
    # [7:10]: root_ang_vel_heading -> (-wx, +wy, -wz)
    out[..., 7] = -out[..., 7]
    out[..., 9] = -out[..., 9]
    # [10:32]: dof_pos_rel, [32:54]: dof_vel
    out[..., 10:32] = feat[..., 10:32].index_select(-1, perm) * sign
    out[..., 32:54] = feat[..., 32:54].index_select(-1, perm) * sign
    # [54:60] foot_pos_h, [60:66] foot_vel_h, [66:72] elbow_pos_h, [72:78] elbow_vel_h:
    # swap left (0:3) <-> right (3:6) and negate y component
    for base in (54, 60, 66, 72):
        left = feat[..., base : base + 3].clone()
        right = feat[..., base + 3 : base + 6].clone()
        left[..., 1] = -left[..., 1]
        right[..., 1] = -right[..., 1]
        out[..., base : base + 3] = right
        out[..., base + 3 : base + 6] = left
    return out


class Q1AMPDataset:
    """Holds validated Q1 50Hz AMP expert transition clips on GPU with clip-balanced sampling."""

    def __init__(
        self,
        paths: tuple[str, ...] | list[str] = DEFAULT_Q1_AMP_PATHS,
        device: str = "cuda:0",
        fk: ForwardKinematics | None = None,
        mirror_augment: bool = True,
    ) -> None:
        if not paths:
            raise ValueError("Q1AMPDataset requires at least one reference .pt path")
        self.device = device
        self.paths = [str(Path(p).resolve()) for p in paths]
        self.fk_aligned = fk is not None
        self.mirror_augment = bool(mirror_augment)
        expected_def = torch.tensor(
            [Q1_DEFAULT_JOINT_ANGLES[n] for n in Q1_CANONICAL_JOINT_NAMES],
            dtype=torch.float32,
        )
        expected_def_dev = expected_def.to(device)

        self.clips: list[torch.Tensor] = []
        self.clip_names: list[str] = []
        self.clip_stats: list[dict] = []

        for p in self.paths:
            payload = torch.load(p, map_location="cpu", weights_only=False)
            if tuple(payload["joint_names"]) != Q1_CANONICAL_JOINT_NAMES:
                raise ValueError(f"{p}: joint_names mismatch!")
            if abs(float(payload["fps"]) - 50.0) > 1e-3:
                raise ValueError(f"{p}: expected 50 Hz clip, got fps={payload['fps']}")
            def_pos = payload["default_dof_pos"].float()
            if not torch.allclose(def_pos, expected_def, atol=1e-4):
                raise ValueError(
                    f"{p}: default_dof_pos does not match Q1_DEFAULT_JOINT_ANGLES "
                    f"(max diff={(def_pos - expected_def).abs().max().item():.4f})"
                )
            raw_feat = payload["amp_features"].float()
            raw_pairs = payload["amp_pairs"].float()
            if raw_pairs.ndim != 2 or raw_pairs.shape[1] != Q1_AMP_TRANSITION_DIM:
                raise ValueError(f"{p}: expected [M, {Q1_AMP_TRANSITION_DIM}], got {tuple(raw_pairs.shape)}")
            if not torch.isfinite(raw_pairs).all():
                raise ValueError(f"{p}: non-finite values in amp_pairs")

            # Re-extract 78-D features through the exact MuJoCo FK used by sim & WM
            # to eliminate any GMR-vs-URDF pelvis-to-link Z-offset shortcut (1.9–4.6 cm).
            raw_vs_fk_diff = 0.0
            full_state: torch.Tensor | None = None
            if fk is not None and all(
                k in payload
                for k in ("root_pos", "root_quat", "dof_pos", "dof_vel", "root_lin_vel_world", "root_ang_vel_world")
            ):
                with torch.no_grad():
                    rp = payload["root_pos"].float().to(device)
                    rq_raw = payload["root_quat"].float().to(device)
                    rq = rq_raw[:, [3, 0, 1, 2]] if payload.get("root_quat_format", "xyzw") == "xyzw" else rq_raw
                    dp = payload["dof_pos"].float().to(device)
                    rlv = payload["root_lin_vel_world"].float().to(device)
                    rav = payload["root_ang_vel_world"].float().to(device)
                    dv = payload["dof_vel"].float().to(device)
                    full_state = torch.cat([rp, rq, dp, rlv, rav, dv], dim=-1)
                    feat_dev = extract_q1_amp_features_from_full_state(full_state, fk, expected_def_dev)
                    pairs_dev = torch.cat([feat_dev[:-1], feat_dev[1:]], dim=-1).contiguous()
                    raw_vs_fk_diff = float((feat_dev.cpu() - raw_feat).abs().max().item())
                    feat = feat_dev.cpu()
            else:
                feat = raw_feat
                pairs_dev = raw_pairs.to(device).contiguous()

            self._append_clip(Path(p).name, pairs_dev, feat, raw_vs_fk_diff)

            if self.mirror_augment:
                with torch.no_grad():
                    if full_state is not None and fk is not None:
                        mir_full = mirror_q1_full_state(full_state)
                        mir_feat_dev = extract_q1_amp_features_from_full_state(mir_full, fk, expected_def_dev)
                        mir_pairs_dev = torch.cat([mir_feat_dev[:-1], mir_feat_dev[1:]], dim=-1).contiguous()
                        mir_feat = mir_feat_dev.cpu()
                    else:
                        mir_feat = mirror_q1_amp_features(raw_feat)
                        mir_pairs_dev = torch.cat([mir_feat[:-1], mir_feat[1:]], dim=-1).to(device).contiguous()
                self._append_clip(f"{Path(p).stem}_mirror{Path(p).suffix}", mir_pairs_dev, mir_feat, 0.0)

        # Concatenated flat table + clip-balanced sampling probabilities
        self._all_pairs = torch.cat(self.clips, dim=0)
        weights = []
        for c in self.clips:
            weights.append(torch.full((c.shape[0],), 1.0 / (len(self.clips) * c.shape[0]), device=device))
        self._sample_probs = torch.cat(weights, dim=0)
        self.total_pairs = int(self._all_pairs.shape[0])

    def _append_clip(
        self,
        name: str,
        pairs_dev: torch.Tensor,
        feat: torch.Tensor,
        raw_vs_fk_diff: float,
    ) -> None:
        self.clips.append(pairs_dev)
        self.clip_names.append(name)
        self.clip_stats.append({
            "name": name,
            "num_pairs": int(pairs_dev.shape[0]),
            "vx_mean": round(float(feat[:, 4].mean().item()), 4),
            "vy_mean": round(float(feat[:, 5].mean().item()), 4),
            "wz_mean": round(float(feat[:, 9].mean().item()), 4),
            "vx_range": [round(float(feat[:, 4].min().item()), 3), round(float(feat[:, 4].max().item()), 3)],
            "vy_range": [round(float(feat[:, 5].min().item()), 3), round(float(feat[:, 5].max().item()), 3)],
            "wz_range": [round(float(feat[:, 9].min().item()), 3), round(float(feat[:, 9].max().item()), 3)],
            "z_mean": round(float(feat[:, 0].mean().item()), 3),
            "gmr_vs_mujoco_fk_max_diff": round(raw_vs_fk_diff, 5),
        })

    def sample(self, batch_size: int) -> torch.Tensor:
        """Sample ``(batch_size, 156)`` expert pairs balanced uniformly across clips."""
        idx = torch.multinomial(self._sample_probs, batch_size, replacement=True)
        return self._all_pairs[idx]
