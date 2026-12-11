"""Canonical PRE-step ExperiencePool, legacy POST-step adapter, and single-source transition builders.

Canonical time contract (``STEP_CONVENTION_PRE``):
  At every trajectory index ``(b, t)``:
    - ``state_57[b, t]``   : physical 57D full state s_t BEFORE action a_t is applied.
    - ``actor72[b, t]``    : pre-step 72D actor proprio at s_t; slice ``[50:72]`` equals ``prev_action[b, t] = a_{t-1}``.
    - ``enc97[b, t]``      : pre-step 97D encoder sensor frame observed at s_t (``[actor72, motor_torque, imu_accel]``).
    - ``prev_action[b, t]``: action a_{t-1} applied prior to s_t (zeros at episode start in sim).
    - ``command[b, t]``    : velocity command c_t active when choosing a_t from s_t.
    - ``action[b, t]``     : action a_t executed from s_t, producing physical transition ``s_t --(a_t)--> s_{t+1}``.
    - ``terminated[b, t]`` : True iff executing a_t from s_t terminated the episode (so t -> t+1 is NOT contiguous).
    - ``truncated[b, t]``  : True iff executing a_t from s_t truncated/ended the episode/session (so t -> t+1 is NOT contiguous).
    - ``starts[b, t]``     : index of first frame in the current contiguous episode segment containing t.
    - ``valid[b, t]``      : True iff frame t is valid for supervision/sampling.
    - ``conf[b, t]``       : per-frame supervision confidence in ``[0, 1]``.

Training, evaluation, and WM->BPTT diagnostics MUST all call ``extract_wm_windows`` and
``extract_bptt_starts`` so there is a single source of truth for transition indexing.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

STEP_CONVENTION_PRE = "PRE_STEP"
STEP_CONVENTION_POST = "POST_STEP"
VALID_STEP_CONVENTIONS = (STEP_CONVENTION_PRE, STEP_CONVENTION_POST)

_STEP_CONVENTION_ALIASES: dict[str, str] = {
    "PRE": STEP_CONVENTION_PRE,
    "PRE_STEP": STEP_CONVENTION_PRE,
    "PRE-STEP": STEP_CONVENTION_PRE,
    "POST": STEP_CONVENTION_POST,
    "POST_STEP": STEP_CONVENTION_POST,
    "POST-STEP": STEP_CONVENTION_POST,
}


def normalize_step_convention(val: str | None) -> str | None:
    """Normalize explicit step convention aliases ('PRE'/'PRE_STEP', 'POST'/'POST_STEP')."""
    if val is None:
        return None
    key = str(val).strip().upper()
    if key not in _STEP_CONVENTION_ALIASES:
        raise ValueError(
            f"Unsupported step_convention={val!r}; expected one of {tuple(_STEP_CONVENTION_ALIASES)}"
        )
    return _STEP_CONVENTION_ALIASES[key]

PROVENANCE_SIM_GT = "SIM_GT"
PROVENANCE_REAL_MOCAP = "REAL_MOCAP"
PROVENANCE_REAL_EST = "REAL_EST"
PROVENANCE_IDS: dict[str, int] = {
    PROVENANCE_SIM_GT: 0,
    PROVENANCE_REAL_MOCAP: 1,
    PROVENANCE_REAL_EST: 2,
}


def compute_episode_starts(reset: torch.Tensor) -> torch.Tensor:
    """Compute per-step episode start index ``starts[b, t]`` from boolean ``reset[b, t]``."""
    B, T = reset.shape
    reset_b = reset.bool().clone()
    reset_b[:, 0] = True
    t_idx = torch.arange(T, device=reset.device, dtype=torch.long)[None, :].expand(B, T)
    markers = torch.where(reset_b, t_idx, torch.zeros_like(t_idx))
    return torch.cummax(markers, dim=1).values


class ExperiencePool:
    """In-memory trajectory pool enforcing the canonical PRE-step contract and strict boundary isolation."""

    def __init__(
        self,
        *,
        state_57: torch.Tensor,
        enc97: torch.Tensor,
        actor72: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        command: torch.Tensor,
        starts: torch.Tensor,
        terminated: torch.Tensor,
        provenance: str,
        step_convention: str = STEP_CONVENTION_PRE,
        truncated: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        sample_valid: torch.Tensor | None = None,
        timestamp: torch.Tensor | None = None,
        episode_id: torch.Tensor | None = None,
        rts_chunk_id: torch.Tensor | None = None,
        context_refresh_anchor: torch.Tensor | None = None,
        step_dt: float = 0.02,
        max_dt_gap: float | None = None,
        metadata: dict[str, Any] | None = None,
        device: str = "cuda:0",
    ) -> None:
        if provenance not in PROVENANCE_IDS:
            raise ValueError(f"Unsupported provenance={provenance!r}; expected one of {tuple(PROVENANCE_IDS)}")
        if step_convention != STEP_CONVENTION_PRE:
            raise ValueError(
                f"ExperiencePool requires canonical step_convention={STEP_CONVENTION_PRE!r}, got {step_convention!r}. "
                "Convert legacy POST_STEP archives explicitly via adapt_post_step_dict() first."
            )

        self.provenance = provenance
        self.provenance_id = PROVENANCE_IDS[provenance]
        self.step_convention = step_convention
        self.step_dt = float(step_dt)
        self.max_dt_gap = float(1.5 * self.step_dt if max_dt_gap is None else max_dt_gap)
        self.metadata = dict(metadata or {})
        self.device = device

        self.state_57 = state_57.float().to(device)
        self.enc97 = enc97.float().to(device)
        self.actor72 = actor72.float().to(device)
        self.action = action.float().to(device)
        self.prev_action = prev_action.float().to(device)
        self.command = command.float().to(device)
        self.starts = starts.long().to(device)
        self.terminated = terminated.bool().to(device)

        B, T = self.starts.shape
        if self.state_57.shape != (B, T, 57):
            raise ValueError(f"state_57 shape {tuple(self.state_57.shape)} != ({B}, {T}, 57)")
        if self.enc97.shape != (B, T, 97):
            raise ValueError(f"enc97 shape {tuple(self.enc97.shape)} != ({B}, {T}, 97)")
        if self.actor72.shape != (B, T, 72):
            raise ValueError(f"actor72 shape {tuple(self.actor72.shape)} != ({B}, {T}, 72)")
        if self.action.shape != (B, T, 22) or self.prev_action.shape != (B, T, 22):
            raise ValueError(f"action/prev_action shape mismatch: {tuple(self.action.shape)}, {tuple(self.prev_action.shape)}")
        if self.command.shape != (B, T, 3):
            raise ValueError(f"command shape {tuple(self.command.shape)} != ({B}, {T}, 3)")

        self.truncated = (
            torch.zeros((B, T), dtype=torch.bool, device=device)
            if truncated is None
            else truncated.bool().to(device)
        )
        self.conf = (
            torch.ones((B, T), dtype=torch.float32, device=device)
            if conf is None
            else conf.float().to(device)
        )
        self.valid = (
            torch.ones((B, T), dtype=torch.bool, device=device)
            if valid is None
            else valid.bool().to(device)
        )
        # Strict separation between context_valid (causal history validity) and sample_valid
        # (supervision / BPTT / Anchor sampling eligibility). sample_valid is ALWAYS a subset of valid.
        self.context_valid = self.valid
        self.sample_valid = (
            self.valid.clone()
            if sample_valid is None
            else (self.valid & sample_valid.bool().to(device))
        )
        self.timestamp = None if timestamp is None else timestamp.double().to(device)
        self.episode_id = None if episode_id is None else episode_id.long().to(device)
        self.rts_chunk_id = None if rts_chunk_id is None else rts_chunk_id.long().to(device)
        if self.rts_chunk_id is not None:
            if self.rts_chunk_id.shape != (B, T):
                raise ValueError(f"rts_chunk_id shape {tuple(self.rts_chunk_id.shape)} != ({B}, {T})")
            self.sample_valid = self.sample_valid & (self.rts_chunk_id > 0)
        self.context_refresh_anchor = (
            None if context_refresh_anchor is None else context_refresh_anchor.bool().to(device)
        )

        # Precompute exact per-transition continuity mask link_ok[b, t] for t -> t+1
        # and prefix-sum bad_csum[b, t] (length T+1) for O(1) window boundary checks.
        self.link_ok = self._build_link_ok()
        bad_link = (~self.link_ok).long()
        self.bad_csum = torch.cat([bad_link.new_zeros((B, 1)), bad_link.cumsum(dim=1)], dim=1)  # (B, T+1)

        # Prefix-sums of context-invalid and sample-invalid frames for O(1) window checks.
        bad_valid = (~self.valid).long()
        self.invalid_csum = torch.cat([bad_valid.new_zeros((B, 1)), bad_valid.cumsum(dim=1)], dim=1)  # (B, T+1)
        bad_sample = (~self.sample_valid).long()
        self.sample_invalid_csum = torch.cat(
            [bad_sample.new_zeros((B, 1)), bad_sample.cumsum(dim=1)], dim=1
        )  # (B, T+1)

        self._wm_index_cache: dict[tuple[int, int, bool], tuple[torch.Tensor, torch.Tensor]] = {}
        self._bptt_index_cache: dict[tuple[int, bool], tuple[torch.Tensor, torch.Tensor]] = {}

    def _build_link_ok(self) -> torch.Tensor:
        """Boolean mask ``(B, T)`` where entry ``(b, t)`` is True iff ``t -> t+1`` is strictly
        same-episode, done-free, and timestamp-contiguous. Last column ``t = T-1`` is always False.
        """
        B, T = self.starts.shape
        link = torch.zeros((B, T), dtype=torch.bool, device=self.device)
        if T <= 1:
            return link
        same_start = self.starts[:, 1:] == self.starts[:, :-1]
        not_ended = ~(self.terminated[:, :-1] | self.truncated[:, :-1])
        ok = same_start & not_ended
        if self.episode_id is not None:
            ok = ok & (self.episode_id[:, 1:] == self.episode_id[:, :-1])
        if self.rts_chunk_id is not None:
            ok = (
                ok
                & (self.rts_chunk_id[:, 1:] == self.rts_chunk_id[:, :-1])
                & (self.rts_chunk_id[:, :-1] > 0)
                & (self.rts_chunk_id[:, 1:] > 0)
            )
        if self.timestamp is not None:
            dt = self.timestamp[:, 1:] - self.timestamp[:, :-1]
            ok = ok & (dt > 0.0) & (dt <= self.max_dt_gap)
        link[:, :-1] = ok
        return link

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.starts.shape[0]), int(self.starts.shape[1]))

    @property
    def n_transitions(self) -> int:
        return int(self.starts.numel())

    @property
    def is_real(self) -> bool:
        return self.provenance in (PROVENANCE_REAL_MOCAP, PROVENANCE_REAL_EST)

    def valid_wm_starts(
        self,
        horizon: int,
        min_age: int,
        respect_valid: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return all valid ``(b, t0)`` start indices for a ``horizon``-step WM rollout.

        Guarantees:
          - ``t0 >= min_age`` and ``t0 + horizon < T``.
          - Every forward transition ``t0 -> t0+1 -> ... -> t0+horizon`` has ``link_ok == True``
            (never crosses episode boundary, termination, truncation, or timestamp gap).
          - Every backward causal transition ``t0 - min_age -> ... -> t0`` has ``link_ok == True``
            and ``t0 - starts[b, t0] >= min_age``.
          - When ``respect_valid=True``, every frame in ``[t0 .. t0 + horizon]`` has ``valid == True``
            (and ``t0`` has at least ``min_age`` contiguous preceding frames).
        """
        key = (int(horizon), int(min_age), bool(respect_valid))
        if key in self._wm_index_cache:
            return self._wm_index_cache[key]

        B, T = self.starts.shape
        H = int(horizon)
        age = int(min_age)
        if H < 1 or T <= age + H:
            empty = torch.empty((0,), dtype=torch.long, device=self.device)
            return empty, empty

        t_cand = torch.arange(age, T - H, device=self.device, dtype=torch.long)  # (N_t,)
        # Forward continuity across [t0 .. t0+H]: bad_csum[:, t0 + H] == bad_csum[:, t0]
        fwd_ok = self.bad_csum[:, t_cand + H] == self.bad_csum[:, t_cand]
        # Backward causal history continuity across [t0 - age .. t0]
        bwd_ok = self.bad_csum[:, t_cand] == self.bad_csum[:, t_cand - age]
        # Episode start age check
        age_ok = (t_cand[None, :] - self.starts[:, t_cand]) >= age
        ok = fwd_ok & bwd_ok & age_ok
        if respect_valid:
            # All frames [t0 .. t0 + H] (inclusive, H+1 frames) must be eligible for supervision (sample_valid)
            val_ok = (self.sample_invalid_csum[:, t_cand + H + 1] - self.sample_invalid_csum[:, t_cand]) == 0
            ok = ok & val_ok

        bb, idx_t = torch.nonzero(ok, as_tuple=True)
        tt = t_cand[idx_t]
        self._wm_index_cache[key] = (bb, tt)
        return bb, tt

    def valid_bptt_starts(
        self,
        min_age: int,
        respect_valid: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return all valid ``(b, t0)`` start indices for BPTT imagination & action anchoring.

        Guarantees:
          - ``t0 >= min_age`` and ``t0 < T``.
          - ``t0`` is NOT terminated and NOT truncated.
          - ``t0 - starts[b, t0] >= min_age`` and backward causal history ``[t0 - min_age .. t0]``
            is strictly contiguous (``bad_csum[:, t0] == bad_csum[:, t0 - min_age]``).
          - When ``respect_valid=True``, ``valid[:, t0]`` is True.
        """
        key = (int(min_age), bool(respect_valid))
        if key in self._bptt_index_cache:
            return self._bptt_index_cache[key]

        B, T = self.starts.shape
        age = int(min_age)
        if T <= age:
            empty = torch.empty((0,), dtype=torch.long, device=self.device)
            return empty, empty

        t_cand = torch.arange(age, T, device=self.device, dtype=torch.long)
        bwd_ok = self.bad_csum[:, t_cand] == self.bad_csum[:, t_cand - age]
        age_ok = (t_cand[None, :] - self.starts[:, t_cand]) >= age
        not_ended = ~(self.terminated[:, t_cand] | self.truncated[:, t_cand])
        ok = bwd_ok & age_ok & not_ended
        if respect_valid:
            ok = ok & self.sample_valid[:, t_cand]

        bb, idx_t = torch.nonzero(ok, as_tuple=True)
        tt = t_cand[idx_t]
        self._bptt_index_cache[key] = (bb, tt)
        return bb, tt

    def gather_causal_window(
        self,
        tensor: torch.Tensor,
        b: torch.Tensor,
        t: torch.Tensor,
        length: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather ``(N, length, D)`` strictly causal window ending at ``(b, t)`` (inclusive).

        NEVER crosses ``starts``, ``terminated``, ``truncated``, ``episode_id``, or timestamp gaps.
        Any pre-boundary slot has ``valid_mask = False`` and its value clamped to the earliest
        contiguous valid frame in the same episode segment (matching ``FleetReplayBuffer``).
        """
        L = int(length)
        offs = torch.arange(-L + 1, 1, device=self.device, dtype=torch.long)  # [-(L-1) .. 0]
        tt = t[:, None] + offs[None, :]                                       # (N, L)
        in_range = tt >= 0
        tt_clamped = tt.clamp(min=0)
        b_exp = b[:, None]

        # Contiguous from slot k to anchor t iff bad_csum[b, tt_clamped] == bad_csum[b, t]
        # and starts[b, tt_clamped] == starts[b, t] and in_range.
        t_bad = self.bad_csum[b, t][:, None]
        k_bad = self.bad_csum[b_exp, tt_clamped]
        t_st = self.starts[b, t][:, None]
        k_st = self.starts[b_exp, tt_clamped]
        valid_mask = in_range & (k_bad == t_bad) & (k_st == t_st)
        # Anchor frame (rightmost slot) is always valid
        valid_mask[:, -1] = True
        # Enforce strict contiguous suffix ending at anchor
        valid_mask = torch.cummin(valid_mask.flip(-1).int(), dim=-1).values.flip(-1).bool()

        first_valid_t = torch.where(valid_mask, tt_clamped, t[:, None]).amin(dim=-1, keepdim=True)
        safe_t = torch.where(valid_mask, tt_clamped, first_valid_t)
        win = tensor[b_exp, safe_t]
        return win, valid_mask

    def locate_slow_anchor(
        self,
        b: torch.Tensor,
        t0: torch.Tensor,
        interval_steps: int = 24,
    ) -> torch.Tensor:
        """Locate most recent contiguous ``context_refresh_anchor`` within ``[t0 - interval + 1, t0]``."""
        if self.context_refresh_anchor is None:
            return t0
        H = max(1, int(interval_steps))
        lb = torch.arange(H, device=self.device, dtype=torch.long)
        cand_t = t0[:, None] - lb[None, :]
        in_range = cand_t >= 0
        cand_clamped = cand_t.clamp(min=0)
        b_exp = b[:, None]
        t0_bad = self.bad_csum[b, t0][:, None]
        c_bad = self.bad_csum[b_exp, cand_clamped]
        is_anc = self.context_refresh_anchor[b_exp, cand_clamped] & in_range & (c_bad == t0_bad)
        has_anc = is_anc.any(dim=1)
        first_off = is_anc.long().argmax(dim=1)
        return torch.where(has_anc, t0 - first_off, t0)

    def verify_pre_step_contract(self, *, strict: bool = True, tol: float = 1e-2) -> dict[str, Any]:
        """Audit PRE-step contract invariants on this pool.

        Checks:
          1. ``actor72[..., 50:72]`` matches ``prev_action`` (NOT ``action``!).
          2. On contiguous valid transitions (``link_ok``), ``prev_action[t+1]`` matches ``action[t]``.
          3. Reports valid counts, episode/termination counts, and timestamp dt stats if present.
        """
        v = self.valid
        if not v.any():
            raise ValueError(f"Pool (prov={self.provenance}) has zero valid frames")

        a72_last = self.actor72[..., 50:72]
        diff_a72_prev = (a72_last - self.prev_action).abs()[v]
        diff_a72_act = (a72_last - self.action).abs()[v]

        max_a72_prev = float(diff_a72_prev.max().item())
        mean_a72_prev = float(diff_a72_prev.mean().item())
        mean_a72_act = float(diff_a72_act.mean().item())

        # Check prev_action[t+1] vs action[t] on contiguous valid transitions
        link_v = self.link_ok[:, :-1] & self.valid[:, :-1] & self.valid[:, 1:]
        if link_v.any():
            diff_pa_next = (self.prev_action[:, 1:] - self.action[:, :-1]).abs()[link_v]
            mean_pa_next = float(diff_pa_next.mean().item())
            p99_pa_next = float(torch.quantile(diff_pa_next.reshape(-1), 0.99).item())
            max_pa_next = float(diff_pa_next.max().item())
        else:
            mean_pa_next = p99_pa_next = max_pa_next = float("nan")

        dt_stats: dict[str, float] | None = None
        if self.timestamp is not None and self.starts.shape[1] > 1:
            dt = self.timestamp[:, 1:] - self.timestamp[:, :-1]
            if link_v.any():
                dt_ok = dt[link_v]
                dt_stats = {
                    "min_s": round(float(dt_ok.min().item()), 6),
                    "median_s": round(float(dt_ok.median().item()), 6),
                    "max_s": round(float(dt_ok.max().item()), 6),
                }

        bb_wm8, _ = self.valid_wm_starts(8, 16, respect_valid=True)
        bb_bptt, _ = self.valid_bptt_starts(16, respect_valid=True)

        report: dict[str, Any] = {
            "step_convention": self.step_convention,
            "provenance": self.provenance,
            "shape": list(self.shape),
            "n_transitions": self.n_transitions,
            "valid_frac": round(float(self.valid.float().mean().item()), 6),
            "link_ok_count": int(self.link_ok.sum().item()),
            "terminated_count": int(self.terminated.sum().item()),
            "truncated_count": int(self.truncated.sum().item()),
            "legal_wm8_starts": int(bb_wm8.numel()),
            "legal_bptt_starts": int(bb_bptt.numel()),
            "actor72_vs_prev_action_mean": round(mean_a72_prev, 6),
            "actor72_vs_prev_action_max": round(max_a72_prev, 6),
            "actor72_vs_action_mean": round(mean_a72_act, 6),
            "prev_action_next_vs_action_mean": round(mean_pa_next, 6),
            "prev_action_next_vs_action_p99": round(p99_pa_next, 6),
            "prev_action_next_vs_action_max": round(max_pa_next, 6),
            "dt_stats": dt_stats,
        }

        if strict:
            if max_a72_prev > tol and mean_a72_prev > tol:
                raise AssertionError(
                    f"PRE_STEP contract violation: actor72[...,50:72] does not match prev_action "
                    f"(mean={mean_a72_prev:.6f}, max={max_a72_prev:.6f}, vs action mean={mean_a72_act:.6f}). "
                    "Likely mislabeled POST_STEP dataset!"
                )
            if mean_a72_act > 1e-4 and mean_a72_prev >= mean_a72_act:
                raise AssertionError(
                    f"PRE_STEP contract violation: actor72[...,50:72] is closer to action ({mean_a72_act:.6f}) "
                    f"than prev_action ({mean_a72_prev:.6f})!"
                )
            if np.isfinite(mean_pa_next) and mean_pa_next > max(tol, 0.05):
                raise AssertionError(
                    f"PRE_STEP contract violation: prev_action[t+1] does not match action[t] on contiguous links "
                    f"(mean={mean_pa_next:.6f}, p99={p99_pa_next:.6f}, max={max_pa_next:.6f})!"
                )
        return report


def extract_wm_windows(
    pool: ExperiencePool,
    b: torch.Tensor,
    t0: torch.Tensor,
    H: int,
    L_s: int,
    L_f: int,
    *,
    align_slow_anchor: bool = False,
    slow_interval: int = 24,
    include_pair: bool = False,
    min_age: int = 16,
    pair_delta_min: int = 32,
    pair_delta_max: int = 96,
    gen: torch.Generator | None = None,
    action_lag: int = 0,
) -> dict[str, torch.Tensor]:
    """SINGLE-SOURCE WM transition window builder shared by training, eval, and diagnostics.

    Canonical PRE-step alignment (``action_lag == 0``):
      - ``seq_s = state_57[b, t0 : t0 + H + 1]``  (B, H+1, 57)
      - ``seq_a = action[b, t0 : t0 + H]``        (B, H, 22)
      So step ``k`` transitions ``seq_s[:, k], seq_a[:, k] -> seq_s[:, k+1]``.

    ``action_lag != 0`` is ONLY for causal lag diagnostics (clamped safely to ``[0, T-1]``).
    """
    assert pool.step_convention == STEP_CONVENTION_PRE
    B = int(b.shape[0])
    T = int(pool.starts.shape[1])
    offs_h = torch.arange(H + 1, device=pool.device, dtype=torch.long)

    t_s = t0[:, None] + offs_h[None, :]
    t_a = (t0[:, None] + offs_h[:-1][None, :] + int(action_lag)).clamp(0, T - 1)

    seq_s = pool.state_57[b[:, None], t_s]       # (B, H+1, 57)
    seq_a = pool.action[b[:, None], t_a]         # (B, H, 22)

    slow_t0 = pool.locate_slow_anchor(b, t0, interval_steps=slow_interval) if align_slow_anchor else t0
    swin, smask = pool.gather_causal_window(pool.enc97, b, slow_t0, L_s)

    # Fast encoder sequence of length L_f + H ending at t0 + H:
    # Unfolding by L_f gives exact causal fast windows ending at t0, t0+1, ..., t0+H.
    fseq_raw, fseq_mask = pool.gather_causal_window(pool.enc97, b, t0 + H, L_f + H)

    c_seq = pool.conf[b[:, None], t_s].amin(dim=1)
    v_seq = pool.sample_valid[b[:, None], t_s].all(dim=1)
    prov_id = torch.full((B,), pool.provenance_id, dtype=torch.long, device=pool.device)

    out: dict[str, torch.Tensor] = {
        "seq_s": seq_s,
        "seq_a": seq_a,
        "swin": swin,
        "smask": smask,
        "fseq_raw": fseq_raw,
        "fseq_mask": fseq_mask,
        "conf": c_seq,
        "valid": v_seq,
        "prov_id": prov_id,
    }

    if include_pair:
        if gen is None:
            delta = torch.randint(pair_delta_min, pair_delta_max + 1, (B,), device=pool.device)
        else:
            delta = torch.randint(pair_delta_min, pair_delta_max + 1, (B,), generator=gen, device=pool.device)
        t_prev = slow_t0 - delta
        in_range = t_prev >= (pool.starts[b, slow_t0] + min_age)
        t_prev_safe = torch.where(in_range, t_prev, slow_t0)
        same_seg = (pool.bad_csum[b, slow_t0] == pool.bad_csum[b, t_prev_safe]) & (
            pool.starts[b, slow_t0] == pool.starts[b, t_prev_safe]
        )
        p_valid = (in_range & same_seg).float()
        pwin, pmask = pool.gather_causal_window(pool.enc97, b, t_prev_safe, L_s)
        out["pwin"] = pwin
        out["pmask"] = pmask
        out["p_valid"] = p_valid

    return out


def sample_wm_slice(
    pool: ExperiencePool,
    batch: int,
    H: int,
    L_s: int,
    L_f: int,
    min_age: int,
    respect_valid: bool,
    gen: torch.Generator,
    *,
    align_slow_anchor: bool = False,
    slow_interval: int = 24,
    pair_delta_min: int = 32,
    pair_delta_max: int = 96,
) -> dict[str, torch.Tensor]:
    bb, tt = pool.valid_wm_starts(H, min_age, respect_valid=respect_valid)
    if bb.numel() == 0:
        raise RuntimeError(
            f"No valid WM windows found (H={H}, min_age={min_age}, respect_valid={respect_valid}, prov={pool.provenance})"
        )
    idx = torch.randint(0, len(bb), (batch,), generator=gen, device=pool.device)
    return extract_wm_windows(
        pool,
        bb[idx],
        tt[idx],
        H,
        L_s,
        L_f,
        align_slow_anchor=align_slow_anchor,
        slow_interval=slow_interval,
        include_pair=True,
        min_age=min_age,
        pair_delta_min=pair_delta_min,
        pair_delta_max=pair_delta_max,
        gen=gen,
    )


def extract_bptt_starts(
    pool: ExperiencePool,
    b: torch.Tensor,
    t0: torch.Tensor,
    L_s: int,
    L_f: int,
    H_a: int,
    *,
    align_slow_anchor: bool = False,
    slow_interval: int = 24,
) -> dict[str, torch.Tensor]:
    """SINGLE-SOURCE BPTT imagination & action-anchor start builder."""
    assert pool.step_convention == STEP_CONVENTION_PRE
    slow_t0 = pool.locate_slow_anchor(b, t0, interval_steps=slow_interval) if align_slow_anchor else t0
    swin, smask = pool.gather_causal_window(pool.enc97, b, slow_t0, L_s)
    fwin, fmask = pool.gather_causal_window(pool.enc97, b, t0, L_f)
    sensor_win, act_valid = pool.gather_causal_window(pool.actor72, b, t0, H_a)
    pad_mask = ~act_valid
    return {
        "state": pool.state_57[b, t0],
        "prev_action": pool.prev_action[b, t0],
        "command": pool.command[b, t0],
        "sensor_window": sensor_win,
        "pad_mask": pad_mask,
        "enc_history": swin,
        "enc_valid_mask": smask,
        "fast_enc_history": fwin,
        "fast_enc_valid_mask": fmask,
    }


def sample_bptt_starts(
    pool: ExperiencePool,
    batch: int,
    L_s: int,
    L_f: int,
    H_a: int,
    min_age: int,
    respect_valid: bool,
    gen: torch.Generator,
    *,
    align_slow_anchor: bool = False,
    slow_interval: int = 24,
) -> dict[str, torch.Tensor]:
    bb, tt = pool.valid_bptt_starts(min_age, respect_valid=respect_valid)
    if bb.numel() == 0:
        raise RuntimeError(
            f"No valid BPTT starts found (min_age={min_age}, respect_valid={respect_valid}, prov={pool.provenance})"
        )
    idx = torch.randint(0, len(bb), (batch,), generator=gen, device=pool.device)
    return extract_bptt_starts(
        pool,
        bb[idx],
        tt[idx],
        L_s,
        L_f,
        H_a,
        align_slow_anchor=align_slow_anchor,
        slow_interval=slow_interval,
    )


def adapt_post_step_dict(d: dict[str, Any]) -> dict[str, Any]:
    """Explicitly convert a legacy POST-step replay dictionary to canonical PRE-step contract.

    Legacy POST-step archives (e.g. 10000-ckpt ``sim_gt_replay.pt``) stored at slot ``t``:
      - ``state[t]`` = post-step state AFTER ``action_old[t]``
      - ``actor72[t, 50:72] == action_old[t]``
      - ``action_old[t+1]`` = action applied FROM ``state[t]`` to reach ``state[t+1]``
      - ``command_old[t+1]`` = command active when ``action_old[t+1]`` was executed
      - ``terminated_old[t]`` = whether ``state[t]`` itself was terminal (reset occurred before ``t+1``)

    Converting to canonical PRE-step preserves all ``state_57 / enc97 / actor72`` frames and sets:
      - ``prev_action[t] = action_old[t]`` (matches ``actor72[t, 50:72]`` exactly)
      - ``action[t] = action_old[t+1]``
      - ``command[t] = command_old[t+1]``
      - ``terminated[t] = terminated_old[t+1]``
      - ``truncated[t] = True`` at episode boundaries & last slot ``T-1``
      - ``valid[t] = valid_old[t] & (~terminated_old[t]) & (starts[t+1] == starts[t])``, ``valid[:, -1] = False``
    """
    starts = d["starts"].long()
    B, T = starts.shape
    old_action = d["action"].float()
    old_cmd = d["command"].float()
    old_term = d["terminated"].bool()
    old_valid = d["valid"].bool() if "valid" in d and torch.is_tensor(d["valid"]) else torch.ones((B, T), dtype=torch.bool)

    new_prev_action = old_action.clone()
    new_action = torch.zeros_like(old_action)
    new_cmd = old_cmd.clone()
    new_term = torch.ones((B, T), dtype=torch.bool)
    new_trunc = torch.ones((B, T), dtype=torch.bool)
    new_valid = torch.zeros((B, T), dtype=torch.bool)

    if T > 1:
        same_next_ep = (starts[:, 1:] == starts[:, :-1]) & (~old_term[:, :-1])
        new_action[:, :-1] = old_action[:, 1:]
        new_cmd[:, :-1] = old_cmd[:, 1:]
        new_term[:, :-1] = old_term[:, 1:]
        new_trunc[:, :-1] = ~same_next_ep
        new_valid[:, :-1] = old_valid[:, :-1] & same_next_ep

    out = dict(d)
    out["action"] = new_action
    out["prev_action"] = new_prev_action
    out["command"] = new_cmd
    out["terminated"] = new_term
    out["truncated"] = new_trunc
    out["valid"] = new_valid
    out["step_convention"] = STEP_CONVENTION_PRE
    out["adapted_from"] = STEP_CONVENTION_POST
    return out


def build_pool_from_dict(
    d: dict[str, Any],
    *,
    label_mode: str = "SIM_GT",
    step_convention: str | None = None,
    n_transitions: int | None = None,
    device: str = "cuda:0",
    verify_contract: bool = True,
) -> ExperiencePool:
    """Load an ``ExperiencePool`` from a ``.pt`` replay dict with explicit ``step_convention`` handling."""
    conv = normalize_step_convention(step_convention if step_convention is not None else d.get("step_convention"))
    if conv is None:
        raise ValueError(
            "Replay dictionary lacks 'step_convention' metadata and no explicit step_convention was passed. "
            "Pass step_convention='PRE_STEP' or step_convention='POST_STEP' explicitly."
        )

    work_d = adapt_post_step_dict(d) if conv == STEP_CONVENTION_POST else d

    B_tot, T = work_d["starts"].shape
    if n_transitions is None:
        K = B_tot
    else:
        if n_transitions % T != 0:
            raise ValueError(f"n_transitions={n_transitions} must be a multiple of T={T}")
        K = n_transitions // T
        if K > B_tot:
            raise ValueError(f"Requested {n_transitions} transitions > available {B_tot * T}")
    sl = slice(0, K)

    if label_mode == PROVENANCE_SIM_GT:
        st_key = "state_57" if "state_57" in work_d else "gt_state_57"
        st = work_d[st_key][sl]
        cf = work_d["conf"][sl] if "conf" in work_d and torch.is_tensor(work_d["conf"]) else None
        va = work_d["valid"][sl] if "valid" in work_d and torch.is_tensor(work_d["valid"]) else None
        prov = PROVENANCE_SIM_GT
    elif label_mode == PROVENANCE_REAL_MOCAP:
        st = work_d["state_57"][sl]
        cf = work_d["conf"][sl] if "conf" in work_d and torch.is_tensor(work_d["conf"]) else None
        va = work_d["valid"][sl] if "valid" in work_d and torch.is_tensor(work_d["valid"]) else None
        prov = PROVENANCE_REAL_MOCAP
    elif label_mode in ("E3_97d", "E3_75d", PROVENANCE_REAL_EST):
        prefix = "e3_97d_" if label_mode == "E3_97d" else ("e3_75d_" if label_mode == "E3_75d" else "")
        st = work_d[f"{prefix}state_57"][sl]
        cf = work_d[f"{prefix}conf"][sl] if f"{prefix}conf" in work_d else None
        va = work_d[f"{prefix}valid"][sl] if f"{prefix}valid" in work_d else None
        if va is not None and "valid" in work_d and prefix != "":
            va = va.bool() & work_d["valid"][sl].bool()
        prov = PROVENANCE_REAL_EST
    else:
        raise ValueError(f"Unsupported label_mode={label_mode!r}")

    trunc = work_d["truncated"][sl] if "truncated" in work_d and torch.is_tensor(work_d["truncated"]) else None
    ts = work_d["timestamp"][sl] if "timestamp" in work_d and torch.is_tensor(work_d["timestamp"]) else None
    ep_id = work_d["episode_id"][sl] if "episode_id" in work_d and torch.is_tensor(work_d["episode_id"]) else None
    rts_cid = (
        work_d["rts_chunk_id"][sl]
        if "rts_chunk_id" in work_d and torch.is_tensor(work_d["rts_chunk_id"])
        else None
    )
    ctx_anc = (
        work_d["context_refresh_anchor"][sl]
        if "context_refresh_anchor" in work_d and torch.is_tensor(work_d["context_refresh_anchor"])
        else None
    )

    meta = dict(work_d.get("metadata", {})) if isinstance(work_d.get("metadata"), dict) else {}
    if "adapted_from" in work_d:
        meta["adapted_from"] = work_d["adapted_from"]

    pool = ExperiencePool(
        state_57=st,
        enc97=work_d["enc97"][sl],
        actor72=work_d["actor72"][sl],
        action=work_d["action"][sl],
        prev_action=work_d["prev_action"][sl],
        command=work_d["command"][sl],
        starts=work_d["starts"][sl],
        terminated=work_d["terminated"][sl],
        truncated=trunc,
        conf=cf,
        valid=va,
        timestamp=ts,
        episode_id=ep_id,
        rts_chunk_id=rts_cid,
        context_refresh_anchor=ctx_anc,
        provenance=prov,
        step_convention=STEP_CONVENTION_PRE,
        metadata=meta,
        device=device,
    )
    if verify_contract:
        pool.verify_pre_step_contract(strict=True)
    return pool


def build_pool_from_npz_sessions(
    npz_paths: list[Path],
    *,
    provenance: str,
    step_convention: str | None = None,
    device: str = "cuda:0",
    t_slices: list[slice | None] | None = None,
    sample_valid_ranges: list[tuple[int, int] | None] | None = None,
    verify_contract: bool = True,
) -> ExperiencePool:
    """Load and concatenate one or more real-robot ``.npz`` replay sessions with strict session isolation.

    Never overrides ``provenance`` to ``SIM_GT``; preserves ``timestamp``, ``episode_id``,
    ``truncated``, ``terminated``, ``conf``, ``valid``, and ``context_refresh_anchor``.
    Explicitly marks session ends as ``truncated=True`` and assigns unique ``episode_id`` per
    session so windows can NEVER cross session boundaries.
    """
    if not npz_paths:
        raise ValueError("npz_paths must be non-empty")
    if provenance not in PROVENANCE_IDS:
        raise ValueError(f"Unsupported provenance={provenance!r}")

    slices = t_slices if t_slices is not None else [None] * len(npz_paths)
    if len(slices) != len(npz_paths):
        raise ValueError("t_slices length must match npz_paths length")
    sv_ranges = sample_valid_ranges if sample_valid_ranges is not None else [None] * len(npz_paths)
    if len(sv_ranges) != len(npz_paths):
        raise ValueError("sample_valid_ranges length must match npz_paths length")

    parts: dict[str, list[np.ndarray]] = {
        "state_57": [],
        "enc97": [],
        "actor72": [],
        "action": [],
        "prev_action": [],
        "command": [],
        "starts": [],
        "terminated": [],
        "truncated": [],
        "conf": [],
        "valid": [],
        "sample_valid": [],
    }
    has_ts = True
    has_anc = True
    ts_parts: list[np.ndarray] = []
    ep_parts: list[np.ndarray] = []
    anc_parts: list[np.ndarray] = []
    session_meta_list: list[dict[str, Any]] = []

    offset = 0
    ep_counter = 1
    for p, sl, svr in zip(npz_paths, slices, sv_ranges, strict=True):
        p = Path(p)
        meta_path = p.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        raw_conv = meta.get("step_convention", step_convention)
        sess_conv = normalize_step_convention(raw_conv)
        if sess_conv is None:
            raise ValueError(
                f"Session {p} lacks 'step_convention' in {meta_path} and no explicit step_convention passed."
            )
        if sess_conv != STEP_CONVENTION_PRE:
            raise ValueError(
                f"Real-robot NPZ session {p} has step_convention={raw_conv!r}; expected {STEP_CONVENTION_PRE!r}."
            )
        session_meta_list.append({"npz": str(p), "step_convention": sess_conv})

        a = np.load(p)
        s = sl if sl is not None else slice(None)
        T_full = int(a["starts"].shape[1])
        start_idx = 0 if s.start is None else int(s.start)
        st = a["starts"][:, s].astype(np.int64).copy()
        if st.size == 0:
            raise ValueError(f"Empty slice {s} on session {p} (T={T_full})")
        # Rebase starts cleanly relative to slice start, clamping any segment start that preceded slice start to 0
        st = np.maximum(st - start_idx, 0) + offset
        T_sl = int(st.shape[1])

        for k in ("state_57", "enc97", "actor72", "action", "prev_action", "command"):
            parts[k].append(a[k][:, s].astype(np.float32).copy())
        parts["starts"].append(st)
        parts["terminated"].append(a["terminated"][:, s].astype(bool).copy())

        if "truncated" in a.files:
            trunc = a["truncated"][:, s].astype(bool).copy()
        else:
            trunc = np.zeros((1, T_sl), dtype=bool)
        # Strictly mark final tick of every session/slice as truncated to forbid cross-session bridges
        trunc[:, -1] = True
        parts["truncated"].append(trunc)

        parts["conf"].append(
            a["conf"][:, s].astype(np.float32).copy() if "conf" in a.files else np.ones((1, T_sl), dtype=np.float32)
        )
        v_arr = a["valid"][:, s].astype(bool).copy() if "valid" in a.files else np.ones((1, T_sl), dtype=bool)
        parts["valid"].append(v_arr)
        if svr is not None:
            sv_lo, sv_hi = int(svr[0]), int(svr[1])
            orig_idx = np.arange(start_idx, start_idx + T_sl, dtype=np.int64)[None, :]
            sv_mask = (orig_idx >= sv_lo) & (orig_idx <= sv_hi)
            parts["sample_valid"].append(v_arr & sv_mask)
        else:
            parts["sample_valid"].append(v_arr.copy())

        # Unique episode_id per session (+ preserve internal episode_id splits if any)
        if "episode_id" in a.files:
            raw_ep = a["episode_id"][:, s].astype(np.int64)
            uniq_vals = np.unique(raw_ep)
            ep_remapped = np.zeros_like(raw_ep)
            for uv in uniq_vals:
                ep_remapped[raw_ep == uv] = ep_counter
                ep_counter += 1
            ep_parts.append(ep_remapped)
        else:
            ep_parts.append(np.full((1, T_sl), ep_counter, dtype=np.int64))
            ep_counter += 1

        if "timestamp" in a.files:
            ts_parts.append(a["timestamp"][:, s].astype(np.float64).copy())
        else:
            has_ts = False

        if "context_refresh_anchor" in a.files:
            anc_parts.append(a["context_refresh_anchor"][:, s].astype(bool).copy())
        else:
            has_anc = False

        offset += T_sl

    pool = ExperiencePool(
        state_57=torch.from_numpy(np.concatenate(parts["state_57"], axis=1)),
        enc97=torch.from_numpy(np.concatenate(parts["enc97"], axis=1)),
        actor72=torch.from_numpy(np.concatenate(parts["actor72"], axis=1)),
        action=torch.from_numpy(np.concatenate(parts["action"], axis=1)),
        prev_action=torch.from_numpy(np.concatenate(parts["prev_action"], axis=1)),
        command=torch.from_numpy(np.concatenate(parts["command"], axis=1)),
        starts=torch.from_numpy(np.concatenate(parts["starts"], axis=1)),
        terminated=torch.from_numpy(np.concatenate(parts["terminated"], axis=1)),
        truncated=torch.from_numpy(np.concatenate(parts["truncated"], axis=1)),
        conf=torch.from_numpy(np.concatenate(parts["conf"], axis=1)),
        valid=torch.from_numpy(np.concatenate(parts["valid"], axis=1)),
        sample_valid=torch.from_numpy(np.concatenate(parts["sample_valid"], axis=1)),
        timestamp=torch.from_numpy(np.concatenate(ts_parts, axis=1)) if has_ts else None,
        episode_id=torch.from_numpy(np.concatenate(ep_parts, axis=1)),
        context_refresh_anchor=torch.from_numpy(np.concatenate(anc_parts, axis=1)) if has_anc else None,
        provenance=provenance,
        step_convention=STEP_CONVENTION_PRE,
        metadata={"sessions": session_meta_list},
        device=device,
    )
    if verify_contract:
        pool.verify_pre_step_contract(strict=True)
    return pool
