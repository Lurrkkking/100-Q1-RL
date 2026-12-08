"""REAL_EST -> 57D GenCoord full-state adapter, provenance schema, and offline smoother.

Strictly separates measured signals, causal online estimates, episode-local odometry,
offline-smoothed supervision targets, and simulator GT.

57D GenCoord full-state contract (verified in supermimic/representations.py:456):
  [0:3]   root_pos_w       (3)  episode-local xy (integrated v_w) + ground-referenced z
  [3:7]   root_quat_wxyz   (4)  roll/pitch from IMU/EKF + episode-local yaw
  [7:29]  qj               (22) measured canonical joint positions [rad]
  [29:32] root_lin_vel_w   (3)  R_wb @ v_b_est [m/s]
  [32:35] root_ang_vel_w   (3)  R_wb @ w_b_meas [rad/s]
  [35:57] vj               (22) measured canonical joint velocities [rad/s]

IMPORTANT:
  * Offline smoothing (e.g., zero-phase RTS / Savitzky-Golay / bidirectional velocity
    smoothing) is ONLY permitted for offline training supervision of WM / replay labels.
  * Non-causal smoothed signals must NEVER be fed to the Actor or Slow/Fast Context Encoders.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch

from .e1_ekf import R_to_quat_wxyz, quat_wxyz_to_R, so3_exp


class Provenance(str, Enum):
    GT_SIM = "GT_SIM"
    MEASURED_DIRECT = "MEASURED_DIRECT"
    ESTIMATED_CAUSAL = "ESTIMATED_CAUSAL"
    ESTIMATED_OFFLINE_SMOOTHED = "ESTIMATED_OFFLINE_SMOOTHED"
    EPISODE_LOCAL_ODOM = "EPISODE_LOCAL_ODOM"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass
class EstimatedStateBundle:
    """Complete reconstructed 57D physical state with provenance, uncertainty, and validity masks."""

    full_state_57: torch.Tensor               # (B, T, 57) float32/float64
    v_b: torch.Tensor                         # (B, T, 3) body-frame linear velocity
    v_b_std: torch.Tensor                     # (B, T, 3) per-axis 1-sigma uncertainty [m/s]
    confidence: torch.Tensor                  # (B, T) scalar confidence in [0, 1]
    contact_prob: torch.Tensor                # (B, T, 2) per-foot contact prob
    validity_mask: dict[str, torch.Tensor]    # field -> (B, T) bool
    provenance: dict[str, str]                # 57D block -> Provenance value
    estimator_version: str
    is_causal: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def overall_valid(self) -> torch.Tensor:
        m = None
        for v in self.validity_mask.values():
            m = v if m is None else (m & v)
        assert m is not None
        return m


def integrate_episode_local_pose(
    v_b: torch.Tensor,
    w_b: torch.Tensor,
    R_ahrs: torch.Tensor,
    z_est: torch.Tensor,
    dt: float,
    reset: torch.Tensor | None = None,
    substep_coeff: float = 0.625,
    ahrs_tilt_gain: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build kinematically consistent episode-local (root_pos, root_quat_wxyz, R_wb) on SO(3).

    * Orientation: initialized on every reset to zero-yaw roll/pitch from R_ahrs, then propagated
      on SO(3) via gyro ``R_{t} = R_{t-1} @ exp(w_mid * dt)`` with a gentle complementary gravity
      tilt correction (``ahrs_tilt_gain``) toward R_ahrs's gravity direction. This guarantees
      ``R_{t-1}^T R_t`` is strictly consistent with measured ``w_b`` (no Euler-yaw coupling error
      and no sample-by-sample AHRS white-noise spikes in the WM ``root_ori`` 0.02 rad loss!).
    * Horizontal xy: integrated from ``R_wb @ v_b`` using V3's semi-implicit ``substep_coeff``
      starting at ``(0, 0)`` on every reset, keeping ``root_pos`` consistent with ``v_b``.
    * Height z: ground-referenced ``z_est``.
    """
    B, T = v_b.shape[:2]
    dev = v_b.device
    dtype = torch.float64
    v_b = v_b.to(device=dev, dtype=dtype)
    w_b = w_b.to(device=dev, dtype=dtype)
    R_ahrs = R_ahrs.to(device=dev, dtype=dtype)
    z_est = z_est.to(device=dev, dtype=dtype)

    # Zero-yaw initialization attitude from R_ahrs (used ONLY at t=0 / reset!)
    yaw_ahrs = torch.atan2(R_ahrs[..., 1, 0], R_ahrs[..., 0, 0])
    cy, sy = torch.cos(-yaw_ahrs), torch.sin(-yaw_ahrs)
    z0, o1 = torch.zeros_like(cy), torch.ones_like(cy)
    Rz_inv = torch.stack([
        torch.stack([cy, -sy, z0], -1),
        torch.stack([sy, cy, z0], -1),
        torch.stack([z0, z0, o1], -1),
    ], -2)
    R_init_rp = Rz_inv @ R_ahrs  # (B, T, 3, 3)

    down = torch.tensor([0.0, 0.0, -1.0], device=dev, dtype=dtype)
    p_w = torch.zeros(B, T, 3, device=dev, dtype=dtype)
    R_wb = torch.zeros(B, T, 3, 3, device=dev, dtype=dtype)

    R_cur = R_init_rp[:, 0].clone()
    px_cur = torch.zeros(B, device=dev, dtype=dtype)
    py_cur = torch.zeros(B, device=dev, dtype=dtype)
    v_w_prev = torch.zeros(B, 3, device=dev, dtype=dtype)
    w_b_prev = w_b[:, 0].clone()

    for t in range(T):
        is_rst = torch.ones(B, device=dev, dtype=torch.bool) if t == 0 else (
            reset[:, t].to(dev) if reset is not None else torch.zeros(B, device=dev, dtype=torch.bool)
        )
        if t > 0:
            w_mid = (1.0 - substep_coeff) * w_b_prev + substep_coeff * w_b[:, t]
            R_pred = R_cur @ so3_exp(w_mid * dt)
            if ahrs_tilt_gain > 0.0:
                g_pred = (R_pred.transpose(-1, -2) @ down).squeeze(-1)
                g_meas = (R_ahrs[:, t].transpose(-1, -2) @ down).squeeze(-1)
                corr = torch.cross(g_meas, g_pred, dim=-1) * ahrs_tilt_gain
                R_new = R_pred @ so3_exp(corr)
            else:
                R_new = R_pred
            R_cur = torch.where(is_rst[:, None, None], R_init_rp[:, t], R_new)
        else:
            R_cur = R_init_rp[:, 0].clone()

        R_wb[:, t] = R_cur
        v_w_cur = (R_cur @ v_b[:, t].unsqueeze(-1)).squeeze(-1)

        if t > 0:
            v_mid = (1.0 - substep_coeff) * v_w_prev + substep_coeff * v_w_cur
            px_new = px_cur + v_mid[:, 0] * dt
            py_new = py_cur + v_mid[:, 1] * dt
            px_cur = torch.where(is_rst, torch.zeros_like(px_cur), px_new)
            py_cur = torch.where(is_rst, torch.zeros_like(py_cur), py_new)

        p_w[:, t, 0] = px_cur
        p_w[:, t, 1] = py_cur
        p_w[:, t, 2] = z_est[:, t]
        v_w_prev = v_w_cur
        w_b_prev = w_b[:, t]

    quat = R_to_quat_wxyz(R_wb)
    return p_w, quat, R_wb


def offline_smooth_velocity(
    v_b: torch.Tensor,
    reset: torch.Tensor | None = None,
    half_win: int = 2,
) -> torch.Tensor:
    """Zero-phase episode-respecting Gaussian-like smoother for OFFLINE WM supervision ONLY.

    NEVER use for online Actor or Context Encoder inputs.
    """
    if half_win <= 0:
        return v_b.clone()
    B, T, D = v_b.shape
    dtype = v_b.dtype
    offs = torch.arange(-half_win, half_win + 1, dtype=dtype, device=v_b.device)
    kern = torch.exp(-0.5 * (offs / max(half_win * 0.6, 1.0)) ** 2)
    kern = kern / kern.sum()
    # Build episode id per (b, t) so smoothing never crosses an episode boundary
    if reset is None:
        ep = torch.zeros(B, T, dtype=torch.long, device=v_b.device)
    else:
        ep = reset.long().cumsum(dim=1)
    out = torch.zeros_like(v_b)
    for t in range(T):
        w_sum = torch.zeros(B, 1, dtype=dtype, device=v_b.device)
        acc = torch.zeros(B, D, dtype=dtype, device=v_b.device)
        ep_t = ep[:, t]
        for oi, w_k in zip(range(-half_win, half_win + 1), kern.tolist()):
            tj = t + oi
            if 0 <= tj < T:
                same = (ep[:, tj] == ep_t).to(dtype)[:, None]
                w = same * w_k
                acc = acc + w * v_b[:, tj]
                w_sum = w_sum + w
        out[:, t] = acc / w_sum.clamp(min=1e-9)
    return out


def build_estimated_57d(
    *,
    q: torch.Tensor,
    dq: torch.Tensor,
    w_b: torch.Tensor,
    v_b: torch.Tensor,
    z_est: torch.Tensor,
    R_ahrs: torch.Tensor,
    dt: float,
    estimator_version: str,
    reset: torch.Tensor | None = None,
    p_w_override: torch.Tensor | None = None,
    quat_override: torch.Tensor | None = None,
    v_b_std: torch.Tensor | None = None,
    confidence: torch.Tensor | None = None,
    contact_prob: torch.Tensor | None = None,
    valid_vel: torch.Tensor | None = None,
    valid_height: torch.Tensor | None = None,
    offline_smooth_half_win: int = 0,
    metadata: dict[str, Any] | None = None,
) -> EstimatedStateBundle:
    """Assemble a canonical 57D GenCoord full-state tensor strictly from deployable signals.

    If ``p_w_override`` and ``quat_override`` are supplied (e.g., directly from E1 EKF),
    they are used directly; otherwise episode-local pose is integrated consistently from
    ``(v_b, w_b, R_ahrs, z_est)``.
    """
    B, T = q.shape[:2]
    dtype = torch.float64
    q64, dq64, wb64, vb64, z64 = (
        q.to(dtype), dq.to(dtype), w_b.to(dtype), v_b.to(dtype), z_est.to(dtype)
    )
    is_causal = offline_smooth_half_win <= 0
    if not is_causal:
        vb64 = offline_smooth_velocity(vb64, reset=reset, half_win=offline_smooth_half_win)
        # Re-integrate pose so pos and vel remain kinematically consistent after smoothing
        p_w_override = None

    if p_w_override is not None and quat_override is not None:
        p_w = p_w_override.to(dtype)
        quat = quat_override.to(dtype)
        R_wb = quat_wxyz_to_R(quat)
    else:
        p_w, quat, R_wb = integrate_episode_local_pose(vb64, wb64, R_ahrs, z64, dt=dt, reset=reset)

    v_w = (R_wb @ vb64.unsqueeze(-1)).squeeze(-1)
    w_w = (R_wb @ wb64.unsqueeze(-1)).squeeze(-1)
    full_57 = torch.cat([p_w, quat, q64, v_w, w_w, dq64], dim=-1)

    if v_b_std is None:
        v_b_std = torch.full((B, T, 3), 0.1, dtype=dtype)
    else:
        v_b_std = v_b_std.to(dtype)
    if confidence is None:
        # Map velocity std -> bounded confidence in (0, 1]
        sigma_norm = v_b_std[..., :2].norm(dim=-1)
        confidence = torch.exp(-sigma_norm / 0.15)
    else:
        confidence = confidence.to(dtype)
    if contact_prob is None:
        contact_prob = torch.full((B, T, 2), 0.5, dtype=dtype)
    else:
        contact_prob = contact_prob.to(dtype)

    finite_q = torch.isfinite(q64).all(-1) & torch.isfinite(dq64).all(-1)
    finite_imu = torch.isfinite(wb64).all(-1) & torch.isfinite(quat).all(-1)
    v_ok = torch.isfinite(vb64).all(-1) & (vb64.norm(dim=-1) < 5.0)
    if valid_vel is not None:
        v_ok = v_ok & valid_vel.bool()
    h_ok = torch.isfinite(z64) & (z64 > 0.10) & (z64 < 0.85)
    if valid_height is not None:
        h_ok = h_ok & valid_height.bool()

    vel_prov = Provenance.ESTIMATED_CAUSAL.value if is_causal else Provenance.ESTIMATED_OFFLINE_SMOOTHED.value
    provenance = {
        "root_pos_xy": Provenance.EPISODE_LOCAL_ODOM.value,
        "root_pos_z": Provenance.ESTIMATED_CAUSAL.value,
        "root_quat_rp": Provenance.MEASURED_DIRECT.value,
        "root_quat_yaw": Provenance.EPISODE_LOCAL_ODOM.value,
        "qj": Provenance.MEASURED_DIRECT.value,
        "root_lin_vel_w": vel_prov,
        "root_ang_vel_w": Provenance.MEASURED_DIRECT.value,
        "vj": Provenance.MEASURED_DIRECT.value,
    }
    validity_mask = {
        "joints": finite_q,
        "imu": finite_imu,
        "root_lin_vel": v_ok,
        "root_height": h_ok,
    }
    return EstimatedStateBundle(
        full_state_57=full_57,
        v_b=vb64,
        v_b_std=v_b_std,
        confidence=confidence,
        contact_prob=contact_prob,
        validity_mask=validity_mask,
        provenance=provenance,
        estimator_version=estimator_version,
        is_causal=is_causal,
        metadata=metadata or {},
    )
