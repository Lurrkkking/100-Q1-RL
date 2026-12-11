"""Trajectory-level exact XZ-plane Left/Right Mirror Augmentation for PRE-step ExperiencePools.

Reuses the 8 audited symmetry operators from `q1_supermimic.algo.symmetry` (single source of truth).
Strictly isolates mirrored trajectories with disjoint `rts_chunk_id` and `episode_id` so zero
cross-trajectory or cross-chunk window leakage can ever occur.

NOTE: Only physically L/R symmetric loads (e.g., `rear_pendulum_2p5kg`, `front_pendulum_2p5kg`,
`unloaded`, `nominal/friction_low/friction_high/torso_payload`) should be mirror-augmented.
Physically asymmetric loads (`arm_payload`, `leg_payload`) must NOT be mirrored.
"""
from __future__ import annotations

from typing import Any

import torch

from q1_supermimic.algo.symmetry import (
    mirror_q1_actor_obs,
    mirror_q1_actor_td,
    mirror_q1_amp_features,
    mirror_q1_command,
    mirror_q1_dof,
    mirror_q1_enc_frame,
    mirror_q1_full_state,
    mirror_q1_rep_state,
)
from q1_supermimic.continual.pool import STEP_CONVENTION_PRE

POLAR_3D_KEYS: tuple[str, ...] = (
    "est_v_b_e1",
    "est_v_b_rts",
    "est_v_b_comp",
    "imu_accel",
)
LR_PAIR_KEYS: tuple[str, ...] = (
    "est_contact_prob",
    "est_slip",
)
DOF_22_EXTRA_KEYS: tuple[str, ...] = (
    "motor_torque",
)
PASSTHROUGH_TENSOR_KEYS: tuple[str, ...] = (
    "starts",
    "terminated",
    "truncated",
    "valid",
    "sample_valid",
    "conf",
    "timestamp",
    "context_refresh_anchor",
    "est_reinit",
    "stale_obs",
    "obs_delay_ms",
)


def _mirror_polar3(x: torch.Tensor) -> torch.Tensor:
    sign = torch.tensor([1.0, -1.0, 1.0], device=x.device, dtype=x.dtype)
    return x * sign


def _mirror_lr_pair(x: torch.Tensor) -> torch.Tensor:
    idx = torch.tensor([1, 0], device=x.device, dtype=torch.long)
    return x.index_select(-1, idx)


def ensure_pool_chunk_ids(pool_dict: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return strictly per-trajectory, per-segment positive `(rts_chunk_id, episode_id)` of shape `(B, T)`.

    Padded tail slots beyond `session_lengths[b]` (if present) receive ID `0`.
    """
    starts = pool_dict["starts"].long()
    B, T = starts.shape
    if (
        "rts_chunk_id" in pool_dict
        and torch.is_tensor(pool_dict["rts_chunk_id"])
        and "episode_id" in pool_dict
        and torch.is_tensor(pool_dict["episode_id"])
    ):
        return pool_dict["rts_chunk_id"].long().clone(), pool_dict["episode_id"].long().clone()

    term = pool_dict["terminated"].bool()
    trunc = (
        pool_dict["truncated"].bool()
        if "truncated" in pool_dict and torch.is_tensor(pool_dict["truncated"])
        else torch.zeros((B, T), dtype=torch.bool)
    )
    reinit = (
        pool_dict["est_reinit"].bool()
        if "est_reinit" in pool_dict and torch.is_tensor(pool_dict["est_reinit"])
        else torch.zeros((B, T), dtype=torch.bool)
    )
    lengths = pool_dict.get("session_lengths")

    rts_cid = torch.zeros((B, T), dtype=torch.long)
    ep_id = torch.zeros((B, T), dtype=torch.long)
    cur_cid = 0
    cur_ep = 0
    for b in range(B):
        L = int(lengths[b]) if lengths is not None else T
        if L <= 0:
            continue
        cur_cid += 1
        cur_ep += 1
        for t in range(L):
            if t > 0:
                ep_break = bool(
                    (starts[b, t] != starts[b, t - 1])
                    or term[b, t - 1]
                    or trunc[b, t - 1]
                )
                rts_break = ep_break or bool(reinit[b, t])
                if ep_break:
                    cur_ep += 1
                if rts_break:
                    cur_cid += 1
            ep_id[b, t] = cur_ep
            rts_cid[b, t] = cur_cid
    return rts_cid, ep_id


def mirror_pool_dict(
    pool_dict: dict[str, Any],
    *,
    rts_chunk_id_offset: int = 0,
    episode_id_offset: int = 0,
    session_id_suffix: str = "",
) -> dict[str, Any]:
    """Return an exact XZ-plane left/right mirrored copy of a PRE-step pool dict.

    When `rts_chunk_id_offset == 0` and `episode_id_offset == 0`, applying `mirror_pool_dict`
    twice is an exact mathematical involution (`error == 0.0` across all tensors).
    """
    conv = pool_dict.get("step_convention")
    if conv is not None and str(conv).upper() not in ("PRE", "PRE_STEP", "PRE-STEP"):
        raise ValueError(f"mirror_pool_dict requires PRE_STEP convention, got {conv!r}")

    out: dict[str, Any] = {}
    # Copy metadata/non-tensor keys first
    for k, v in pool_dict.items():
        if not torch.is_tensor(v):
            if k == "session_ids" and isinstance(v, list) and session_id_suffix:
                out[k] = [f"{s}{session_id_suffix}" for s in v]
            elif isinstance(v, list):
                out[k] = list(v)
            elif isinstance(v, dict):
                out[k] = dict(v)
            else:
                out[k] = v

    # Core 6 trajectory tensors via audited operators from q1_supermimic.algo.symmetry
    out["state_57"] = mirror_q1_full_state(pool_dict["state_57"])
    out["enc97"] = mirror_q1_enc_frame(pool_dict["enc97"])
    out["actor72"] = mirror_q1_actor_obs(pool_dict["actor72"])
    out["action"] = mirror_q1_dof(pool_dict["action"])
    out["prev_action"] = mirror_q1_dof(pool_dict["prev_action"])
    out["command"] = mirror_q1_command(pool_dict["command"])

    # Passthrough masks / timing / confidence tensors
    for k in PASSTHROUGH_TENSOR_KEYS:
        if k in pool_dict and torch.is_tensor(pool_dict[k]):
            out[k] = pool_dict[k].clone()

    # Optional auxiliary physical tensors
    for k in POLAR_3D_KEYS:
        if k in pool_dict and torch.is_tensor(pool_dict[k]):
            out[k] = _mirror_polar3(pool_dict[k])
    for k in LR_PAIR_KEYS:
        if k in pool_dict and torch.is_tensor(pool_dict[k]):
            out[k] = _mirror_lr_pair(pool_dict[k])
    for k in DOF_22_EXTRA_KEYS:
        if k in pool_dict and torch.is_tensor(pool_dict[k]):
            out[k] = mirror_q1_dof(pool_dict[k])

    # Chunk & episode IDs (preserve 0 for padded slots; shift positive IDs when offset > 0)
    rts_cid, ep_id = ensure_pool_chunk_ids(pool_dict)
    if rts_chunk_id_offset != 0:
        rts_cid = torch.where(rts_cid > 0, rts_cid + int(rts_chunk_id_offset), rts_cid)
    if episode_id_offset != 0:
        ep_id = torch.where(ep_id > 0, ep_id + int(episode_id_offset), ep_id)
    out["rts_chunk_id"] = rts_cid
    out["episode_id"] = ep_id
    out["step_convention"] = STEP_CONVENTION_PRE
    return out


def augment_pool_dict_with_mirror(pool_dict: dict[str, Any]) -> dict[str, Any]:
    """Concatenate original trajectories and their exact L/R mirrored copies (2x data) along dim=0.

    Guarantees:
      - Strictly disjoint positive `rts_chunk_id` and `episode_id` between original & mirrored halves.
      - Exact symmetry of `vy` and `wz` command/state distributions across valid frames.
      - Zero cross-trajectory window leakage under `ExperiencePool`.
    """
    orig_cid, orig_ep = ensure_pool_chunk_ids(pool_dict)
    max_cid = int(orig_cid.max().item())
    max_ep = int(orig_ep.max().item())

    base_d = dict(pool_dict)
    base_d["rts_chunk_id"] = orig_cid
    base_d["episode_id"] = orig_ep

    mir_d = mirror_pool_dict(
        base_d,
        rts_chunk_id_offset=max_cid,
        episode_id_offset=max_ep,
        session_id_suffix="__mirror",
    )

    B = int(base_d["state_57"].shape[0])
    out: dict[str, Any] = {}
    for k, v in base_d.items():
        if torch.is_tensor(v) and k in mir_d and torch.is_tensor(mir_d[k]):
            if v.ndim >= 1 and v.shape[0] == B:
                out[k] = torch.cat([v, mir_d[k]], dim=0)
            else:
                out[k] = v.clone()
        elif k == "session_lengths" and isinstance(v, list):
            out[k] = list(v) + list(mir_d["session_lengths"])
        elif k == "session_ids" and isinstance(v, list):
            out[k] = list(v) + list(mir_d["session_ids"])
        elif isinstance(v, dict):
            out[k] = dict(v)
        elif isinstance(v, list):
            out[k] = list(v)
        else:
            out[k] = v

    out["is_mirrored_traj"] = torch.cat(
        [torch.zeros(B, dtype=torch.bool), torch.ones(B, dtype=torch.bool)], dim=0
    )
    out["mirror_augmented"] = True
    out["n_original_trajs"] = B
    out["step_convention"] = STEP_CONVENTION_PRE
    return out


__all__ = [
    "mirror_q1_dof",
    "mirror_q1_command",
    "mirror_q1_actor_obs",
    "mirror_q1_enc_frame",
    "mirror_q1_rep_state",
    "mirror_q1_full_state",
    "mirror_q1_amp_features",
    "mirror_q1_actor_td",
    "ensure_pool_chunk_ids",
    "mirror_pool_dict",
    "augment_pool_dict_with_mirror",
]
