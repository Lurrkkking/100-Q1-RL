"""Fleet-ready Replay Buffer with dynamic causal 64-frame history construction (P6).

Data contract explicitly separates deployable sensors, executed actions, velocity commands,
privileged/mocap full physical state, provenance, and trajectory boundary metadata without
duplicating 64-frame windows per transition (saving ~30x GPU VRAM).

Strict boundary invariant:
  - Causal history windows NEVER cross ``terminated``, ``truncated``, ``episode_id``,
    ``robot_id``, or timestamp discontinuities (``dt > 1.5 * step_dt``).
  - Forward WM rollout sequences NEVER cross any episode, robot, or time discontinuity.
  - ``robot_id`` is stored strictly for data management and boundary isolation — NEVER fed
    to any neural network.
"""
from __future__ import annotations

import torch
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from tensordict import TensorDict

# Provenance enum for ``state_provenance`` (uint8):
PROVENANCE_SIM_GT: int = 0       # MuJoCo / mjlab ground-truth full physical state
PROVENANCE_REAL_MOCAP: int = 1   # Future real-robot motion-capture fused full state
PROVENANCE_REAL_EST: int = 2     # Future real-robot onboard state estimator (no mocap)


def build_fleet_replay_schema(
    *,
    full_state_dim: int = 57,
    proprio_dim: int = 72,
    action_dim: int = 22,
    sim_ctx_dim: int = 1,
    include_gait_phase: bool = False,
    enable_rts_supervision: bool = False,
) -> dict[str, FieldSpec]:
    """Canonical Fleet-ready ReplayBuffer schema (contiguous per-step storage)."""
    schema: dict[str, FieldSpec] = {
        # Deployable sensor channels (recombined dynamically into [B, 64, 97] encoder input)
        "actor_obs": FieldSpec(proprio_dim, torch.float32),        # 72: [g_b, w_b, q_rel, dq, prev_act]
        "motor_torque": FieldSpec(action_dim, torch.float32),      # 22: actual applied torque (200->50 Hz mean)
        "imu_accel": FieldSpec(3, torch.float32),                  # 3:  IMU accelerometer specific force
        # Control & task command
        "action": FieldSpec(action_dim, torch.float32),            # 22: executed action a_t
        "prev_action": FieldSpec(action_dim, torch.float32),       # 22: previous action a_{t-1}
        "command": FieldSpec(3, torch.float32),                    # 3:  velocity command [vx, vy, wz]
        # Full physical state supervision (sim GT now; mocap-fused state on real fleet)
        "state": FieldSpec(full_state_dim, torch.float32),         # 57: GenCoord full state
        "state_provenance": FieldSpec(0, torch.uint8),             # 0=sim_gt, 1=real_mocap, 2=real_est
        # Trajectory identity & timing metadata (NEVER fed to models)
        "timestamp": FieldSpec(0, torch.float32),                  # seconds since env/episode start
        "episode_id": FieldSpec(0, torch.int32),                   # monotonic per-env episode counter
        "robot_id": FieldSpec(0, torch.int32),                     # robot / env identity (data mgmt only)
        "model_version": FieldSpec(0, torch.int32),                # policy/encoder iteration version
        # Boundary & context refresh markers
        "terminated": FieldSpec(0, torch.bool),
        "truncated": FieldSpec(0, torch.bool),
        "context_refresh_anchor": FieldSpec(0, torch.bool),        # True on context refresh steps
        # Fallback nominal constant context (used only when encoder.enabled=False)
        "sim_ctx": FieldSpec(sim_ctx_dim, torch.float32),
    }
    if include_gait_phase:
        schema["gait_phase"] = FieldSpec(0, torch.float32)
    if enable_rts_supervision:
        # Offline SIM_RTS 57D full-state supervision paired 1:1 with SIM_GT `state`.
        # Strictly offline WM supervision ONLY — NEVER fed to online Actor or Encoders!
        schema["state_rts"] = FieldSpec(full_state_dim, torch.float32)
        schema["rts_valid"] = FieldSpec(0, torch.bool)
        # Monotonic chunk ID preventing SIM_RTS windows from straddling episode-local pose seams
        schema["rts_chunk_id"] = FieldSpec(0, torch.int32)
    return schema


class FleetReplayBuffer(ReplayBuffer):
    """Contiguous circular buffer supporting dynamic 64-frame causal history + 8-step WM windows."""

    def __init__(
        self,
        *,
        buffer_size: int,
        num_envs: int,
        step_dt: float = 0.02,
        full_state_dim: int = 57,
        proprio_dim: int = 72,
        action_dim: int = 22,
        sim_ctx_dim: int = 1,
        include_gait_phase: bool = False,
        enable_rts_supervision: bool = False,
        device: str = "cuda:0",
    ) -> None:
        self.enable_rts_supervision = bool(enable_rts_supervision)
        schema = build_fleet_replay_schema(
            full_state_dim=full_state_dim,
            proprio_dim=proprio_dim,
            action_dim=action_dim,
            sim_ctx_dim=sim_ctx_dim,
            include_gait_phase=include_gait_phase,
            enable_rts_supervision=self.enable_rts_supervision,
        )
        super().__init__(schema=schema, buffer_size=buffer_size, num_envs=num_envs, device=device)
        self.step_dt = float(step_dt)
        self.max_dt_gap = 1.5 * self.step_dt
        # Monotonic generation counter for deterministic continuity/validity caching
        # (invalidated on every insert, reset, clear, or checkpoint restore).
        self._generation: int = 0
        self._cache_gen: int = -1
        self._cached_base: int = 0
        self._cached_link_ok: torch.Tensor | None = None
        self._cached_bad_csum: torch.Tensor | None = None
        self._cached_wm_valid: dict[int, tuple[torch.Tensor, torch.Tensor, bool]] = {}
        self._cached_wm_rts_valid: dict[int, tuple[torch.Tensor, torch.Tensor, bool]] = {}
        self._cached_amp_valid: tuple[torch.Tensor, torch.Tensor, bool] | None = None
        self._cached_anchor_valid: tuple[torch.Tensor, torch.Tensor, bool] | None = None
        self._false_rts_buf = (
            torch.zeros(num_envs, dtype=torch.bool, device=device) if self.enable_rts_supervision else None
        )
        self._zero_chunk_buf = (
            torch.zeros(num_envs, dtype=torch.int32, device=device) if self.enable_rts_supervision else None
        )
        self._rts_chunk_counter: int = 0

    def invalidate_cache(self) -> None:
        """Invalidate all cached continuity & eligibility masks (call after any buffer mutation)."""
        self._generation += 1
        self._cache_gen = -1
        self._cached_link_ok = None
        self._cached_bad_csum = None
        self._cached_wm_valid.clear()
        self._cached_wm_rts_valid.clear()
        self._cached_amp_valid = None
        self._cached_anchor_valid = None

    def insert(self, data: TensorDict) -> None:
        if self.enable_rts_supervision and "state_rts" not in data.keys():
            assert self._false_rts_buf is not None and self._zero_chunk_buf is not None
            data = data.clone(False)
            data["state_rts"] = data["state"]
            data["rts_valid"] = self._false_rts_buf
            data["rts_chunk_id"] = self._zero_chunk_buf
        super().insert(data)
        self.invalidate_cache()

    def write_rts_states(
        self,
        slots_1d: torch.Tensor,
        state_rts: torch.Tensor,
        rts_valid: torch.Tensor,
        expected_episode_id: torch.Tensor | None = None,
    ) -> int:
        """Write offline SIM_RTS states into exact circular buffer slots with a unique chunk ID."""
        if not self.enable_rts_supervision:
            raise RuntimeError("write_rts_states called while enable_rts_supervision=False")
        slots = slots_1d.to(device=self.device, dtype=torch.long)
        s_rts = state_rts.to(device=self.device, dtype=torch.float32)
        v_rts = rts_valid.to(device=self.device, dtype=torch.bool)
        if expected_episode_id is not None:
            ep_exp = expected_episode_id.to(device=self.device, dtype=self._storage["episode_id"].dtype)
            ep_cur = self._storage["episode_id"][:, slots]
            v_rts = v_rts & (ep_cur == ep_exp)
        self._rts_chunk_counter += 1
        cid = int(self._rts_chunk_counter)
        self._storage["state_rts"][:, slots] = s_rts
        self._storage["rts_valid"][:, slots] = v_rts
        self._storage["rts_chunk_id"][:, slots] = torch.where(
            v_rts,
            torch.full_like(self._storage["rts_chunk_id"][:, slots], cid),
            torch.zeros_like(self._storage["rts_chunk_id"][:, slots]),
        )
        self._cached_wm_rts_valid.clear()
        return int(v_rts.sum().item())

    def clear(self) -> None:
        if hasattr(super(), "clear"):
            super().clear()  # type: ignore[misc]
        else:
            self.num_transitions = 0
            self._step = 0
        self.invalidate_cache()

    def reset(self) -> None:
        if hasattr(super(), "reset"):
            super().reset()  # type: ignore[misc]
        else:
            self.num_transitions = 0
            self._step = 0
        self.invalidate_cache()

    def _ensure_continuity_cache(self) -> tuple[int, torch.Tensor, torch.Tensor]:
        """Return cached ``(base, link_ok_bool, bad_csum)`` for the current buffer generation."""
        if self._cache_gen == self._generation and self._cached_link_ok is not None and self._cached_bad_csum is not None:
            return self._cached_base, self._cached_link_ok, self._cached_bad_csum
        E, T, n = self.num_envs, self.buffer_size, self.num_transitions
        base = self._step if n == T else 0
        link_ok = self._is_contiguous_transition(base)  # (E, T) bool
        bad_link = 1 - link_ok.long()
        bad_csum = torch.cat([bad_link.new_zeros(E, 1), bad_link.cumsum(1)], dim=1)  # (E, T+1)
        self._cache_gen = self._generation
        self._cached_base = base
        self._cached_link_ok = link_ok
        self._cached_bad_csum = bad_csum
        self._cached_wm_valid.clear()
        self._cached_wm_rts_valid.clear()
        self._cached_amp_valid = None
        self._cached_anchor_valid = None
        return base, link_ok, bad_csum

    def _get_wm_rts_validity(self, rollout_steps: int) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Return cached ``(csum, total, has_any_valid)`` for complete legal SIM_RTS WM windows.

        Requires BOTH contiguous episode transitions across ``[age .. age + H]`` AND
        ``rts_valid == True`` on ALL ``H + 1`` frames of the window (zero frame-level GT/RTS mixing).
        """
        base, _, bad_csum = self._ensure_continuity_cache()
        if not self.enable_rts_supervision:
            E, T = self.num_envs, self.buffer_size
            z = torch.zeros((E, T), dtype=torch.long, device=self.device)
            return z, z[:, -1], False
        if rollout_steps in self._cached_wm_rts_valid:
            return self._cached_wm_rts_valid[rollout_steps]
        E, T, n = self.num_envs, self.buffer_size, self.num_transitions
        dev = self.device
        ages = torch.arange(T, device=dev)
        slots = (base + ages) % T
        next_slots = (base + (ages + 1).clamp(max=T - 1)) % T
        rts_ok = self._storage["rts_valid"][:, slots]  # (E, T) bool
        rts_bad = (~rts_ok).long()
        rts_bad_csum = torch.cat([rts_bad.new_zeros(E, 1), rts_bad.cumsum(1)], dim=1)  # (E, T+1)

        # Prevent any SIM_RTS window from straddling two independently integrated RTS chunks!
        cid_cur = self._storage["rts_chunk_id"][:, slots]
        cid_nxt = self._storage["rts_chunk_id"][:, next_slots]
        same_chunk = (cid_cur > 0) & (cid_cur == cid_nxt)
        same_chunk[:, -1] = False
        seam_bad = (~same_chunk).long()
        seam_bad_csum = torch.cat([seam_bad.new_zeros(E, 1), seam_bad.cumsum(1)], dim=1)  # (E, T+1)

        c = torch.cat([bad_csum, bad_csum.new_zeros(E, rollout_steps)], dim=1)
        rc = torch.cat([rts_bad_csum, rts_bad_csum.new_zeros(E, rollout_steps + 1)], dim=1)
        sc = torch.cat([seam_bad_csum, seam_bad_csum.new_zeros(E, rollout_steps)], dim=1)
        win_len = rollout_steps + 1
        valid_start = (
            (c[:, rollout_steps : rollout_steps + T] == c[:, :T])
            & (rc[:, win_len : win_len + T] == rc[:, :T])
            & (sc[:, rollout_steps : rollout_steps + T] == sc[:, :T])
            & (ages + rollout_steps < n)
        )
        csum = valid_start.cumsum(dim=1, dtype=torch.long)
        total = csum[:, -1]
        has_valid = bool((total > 0).any().item())
        entry = (csum, total, has_valid)
        self._cached_wm_rts_valid[rollout_steps] = entry
        return entry

    def _get_wm_validity(self, rollout_steps: int) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Return cached ``(csum, total, has_any_valid)`` for multi-step WM sampling."""
        base, _, bad_csum = self._ensure_continuity_cache()
        if rollout_steps in self._cached_wm_valid:
            return self._cached_wm_valid[rollout_steps]
        E, T, n = self.num_envs, self.buffer_size, self.num_transitions
        dev = self.device
        c = torch.cat([bad_csum, bad_csum.new_zeros(E, rollout_steps)], dim=1)
        ages = torch.arange(T, device=dev)
        valid_start = (c[:, rollout_steps : rollout_steps + T] == c[:, :T]) & (ages + rollout_steps < n)
        csum = valid_start.cumsum(dim=1, dtype=torch.long)
        total = csum[:, -1]
        has_valid = bool((total > 0).any().item())
        entry = (csum, total, has_valid)
        self._cached_wm_valid[rollout_steps] = entry
        return entry

    def _get_amp_validity(self) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Return cached ``(csum, total, has_any_valid)`` for 2-step AMP pair sampling."""
        _, link_ok, _ = self._ensure_continuity_cache()
        if self._cached_amp_valid is not None:
            return self._cached_amp_valid
        T, n, dev = self.buffer_size, self.num_transitions, self.device
        valid = link_ok & (torch.arange(T, device=dev)[None, :] + 1 < n)
        csum = valid.cumsum(dim=1, dtype=torch.long)
        total = csum[:, -1]
        has_valid = bool((total > 0).any().item())
        self._cached_amp_valid = (csum, total, has_valid)
        return self._cached_amp_valid

    def _get_anchor_validity(self) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Return cached ``(csum, total, has_any_anchor)`` for policy start anchor sampling."""
        base, _, _ = self._ensure_continuity_cache()
        if self._cached_anchor_valid is not None:
            return self._cached_anchor_valid
        T, n, dev = self.buffer_size, self.num_transitions, self.device
        ages = torch.arange(T, device=dev)
        slots = (base + ages) % T
        is_anchor = self._storage["context_refresh_anchor"][:, slots] & (ages[None, :] < n)
        csum = is_anchor.cumsum(dim=1, dtype=torch.long)
        total = csum[:, -1]
        has_anc = bool((total > 0).any().item())
        self._cached_anchor_valid = (csum, total, has_anc)
        return self._cached_anchor_valid

    def _is_contiguous_transition(self, base: int) -> torch.Tensor:
        """Compute ``(E, T)`` bool mask where entry ``age`` is True iff transition ``age -> age+1``
        is strictly inside the same episode, same robot, done-free, and timestamp-contiguous.
        """
        T = self.buffer_size
        dev = self.device
        ages = torch.arange(T, device=dev)
        slots = (base + ages) % T
        next_slots = (base + (ages + 1).clamp(max=T - 1)) % T

        ended = (self._storage["terminated"][:, slots] | self._storage["truncated"][:, slots]).bool()
        same_ep = self._storage["episode_id"][:, slots] == self._storage["episode_id"][:, next_slots]
        same_rob = self._storage["robot_id"][:, slots] == self._storage["robot_id"][:, next_slots]
        dt = self._storage["timestamp"][:, next_slots] - self._storage["timestamp"][:, slots]
        good_dt = (dt > 0.0) & (dt <= self.max_dt_gap)
        valid_link = (~ended) & same_ep & same_rob & good_dt
        valid_link[:, -1] = False
        return valid_link

    def _gather_causal_enc_history(
        self,
        env_idx: torch.Tensor,
        anchor_age: torch.Tensor,
        enc_history_len: int,
        base: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dynamically gather ``(B, L, 97)`` clean causal encoder history & ``(B, L)`` valid mask
        ending at ``anchor_age`` (strictly ``<= anchor_age``, ZERO future leakage).

        Clamps invalid pre-episode / cross-boundary slots to the oldest valid frame in the
        same episode, while setting ``valid_mask = False`` on those padded slots.
        """
        B = env_idx.shape[0]
        L = enc_history_len
        T = self.buffer_size
        dev = self.device

        offsets = torch.arange(L, device=dev) - (L - 1)  # [-(L-1), ..., 0], newest last
        ages = anchor_age[:, None] + offsets[None, :]     # (B, L)
        clamped_ages = ages.clamp(min=0)
        slots = (base + clamped_ages) % T                 # (B, L)
        e_exp = env_idx[:, None]                          # (B, 1)

        # Boundary checks relative to anchor (newest slot = index -1)
        ep_ids = self._storage["episode_id"][e_exp, slots]
        rob_ids = self._storage["robot_id"][e_exp, slots]
        ts = self._storage["timestamp"][e_exp, slots]
        ended = (self._storage["terminated"][e_exp, slots] | self._storage["truncated"][e_exp, slots]).bool()

        # Transition k -> k+1 (for k = 0..L-2) is contiguous iff:
        #   ages[k] >= 0, not ended[k], same episode & robot, 0 < dt <= max_dt_gap
        dt_step = ts[:, 1:] - ts[:, :-1]
        link_ok = (
            (ages[:, :-1] >= 0)
            & (~ended[:, :-1])
            & (ep_ids[:, :-1] == ep_ids[:, 1:])
            & (rob_ids[:, :-1] == rob_ids[:, 1:])
            & (dt_step > 0.0)
            & (dt_step <= self.max_dt_gap)
        )  # (B, L-1)

        # Suffix reachability from newest frame (index -1 is always valid)
        ones = torch.ones((B, 1), dtype=torch.bool, device=dev)
        step_valid = torch.cat([link_ok, ones], dim=1)  # (B, L)
        valid_mask = torch.cummin(step_valid.flip(-1).int(), dim=-1).values.flip(-1).bool()

        # Clamp invalid slots to the earliest valid in-episode slot
        first_valid_age = torch.where(valid_mask, ages, anchor_age[:, None]).amin(dim=-1, keepdim=True)
        final_slots = (base + torch.where(valid_mask, ages, first_valid_age)) % T

        proprio = self._storage["actor_obs"][e_exp, final_slots]        # (B, L, 72)
        torque = self._storage["motor_torque"][e_exp, final_slots]      # (B, L, 22)
        imu_acc = self._storage["imu_accel"][e_exp, final_slots]        # (B, L, 3)
        enc_hist = torch.cat([proprio, torque, imu_acc], dim=-1)        # (B, L, 97)
        return enc_hist, valid_mask

    def _locate_slow_anchor_age(
        self,
        env_idx: torch.Tensor,
        query_age: torch.Tensor,
        interval_steps: int,
        base: int,
        bad_csum: torch.Tensor,
    ) -> torch.Tensor:
        """Locate the most recent in-episode ``context_refresh_anchor`` within
        ``[query_age - interval_steps + 1, query_age]`` (strictly ``<= query_age``).

        Guarantees exact Sample-and-Hold Slow Context alignment with real 24-step deployment.
        Falls back cleanly to ``query_age`` if no anchor marker exists in the lookback window.
        """
        H = max(1, int(interval_steps))
        T = self.buffer_size
        dev = self.device

        lb = torch.arange(H, device=dev)  # [0, 1, ..., H-1], 0 = query_age itself
        cand_anchor_age = query_age[:, None] - lb[None, :]  # (B, H)
        cand_in_range = cand_anchor_age >= 0
        cand_clamped = cand_anchor_age.clamp(min=0)
        cand_slots = (base + cand_clamped) % T
        e_exp = env_idx[:, None]
        q_bad = bad_csum[env_idx, query_age][:, None]  # (B, 1)
        c_bad = bad_csum[e_exp, cand_clamped]          # (B, H)
        is_anc = (
            self._storage["context_refresh_anchor"][e_exp, cand_slots]
            & cand_in_range
            & (c_bad == q_bad)
        )
        has_anc = is_anc.any(dim=1)
        first_offset = is_anc.long().argmax(dim=1)  # smallest lookback offset (most recent anchor)
        return torch.where(has_anc, query_age - first_offset, query_age)

    def _gather_smoothed_anchor_histories(
        self,
        env_idx: torch.Tensor,
        query_age: torch.Tensor,
        enc_history_len: int,
        num_anchors: int,
        interval_steps: int,
        base: int,
        bad_csum: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reconstruct ``K`` past in-episode refresh anchor windows for exact V2b causal smoothing.

        For each ``(env_idx[b], query_age[b])``:
          1. Locates the most recent ``context_refresh_anchor`` within ``[query_age - interval + 1, query_age]``
             in the same contiguous episode (exact sample-and-hold anchor active at ``query_age``).
          2. Steps backward by ``0, interval, 2*interval, ..., (K-1)*interval`` within the SAME
             contiguous episode (zero cross-episode / reset / robot / timestamp leak).
          3. Gathers clean 64-frame causal encoder histories for all ``K`` anchors so the CURRENT
             Encoder recomputes ``z_used`` with zero stale Replay latents.

        Returns:
            - ``anchor_histories``: ``(B, K, L, 97)`` float32
            - ``anchor_valid_masks``: ``(B, K, L)`` bool
            - ``anchor_present``: ``(B, K)`` bool (contiguous prefix starting with True at k=0)
        """
        B = env_idx.shape[0]
        K = max(1, int(num_anchors))
        H = max(1, int(interval_steps))
        dev = self.device
        e_exp = env_idx[:, None]

        # 1. Locate most recent in-episode context_refresh_anchor within lookback [0 .. H-1]
        last_anchor_age = self._locate_slow_anchor_age(env_idx, query_age, H, base, bad_csum)

        # 2. Past K anchors spaced by H steps backward from last_anchor_age
        k_steps = torch.arange(K, device=dev) * H  # [0, H, 2H, ..., (K-1)*H]
        a_ages = last_anchor_age[:, None] - k_steps[None, :]  # (B, K)
        in_range = a_ages >= 0
        a_clamped = a_ages.clamp(min=0)
        la_bad = bad_csum[env_idx, last_anchor_age][:, None]  # (B, 1)
        ak_bad = bad_csum[e_exp, a_clamped]                   # (B, K)
        present = in_range & (ak_bad == la_bad)
        present[:, 0] = True
        # Enforce strict contiguous prefix [True, ..., True, False, ...]
        present = torch.cummin(present.int(), dim=1).values.bool()

        # Replace absent anchor ages with last_anchor_age (masked out by weight=0)
        safe_ages = torch.where(present, a_clamped, last_anchor_age[:, None])  # (B, K)
        flat_e = env_idx[:, None].expand(B, K).reshape(-1)
        flat_a = safe_ages.reshape(-1)
        flat_h, flat_m = self._gather_causal_enc_history(flat_e, flat_a, enc_history_len, base)
        return (
            flat_h.view(B, K, enc_history_len, -1),
            flat_m.view(B, K, enc_history_len),
            present,
        )

    def _sample_causal_temporal_pairs(
        self,
        env_idx: torch.Tensor,
        start_age: torch.Tensor,
        enc_history_len: int,
        delta_min: int,
        delta_max: int,
        base: int,
        bad_csum: torch.Tensor,
        cross_cmd_boost: float = 2.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly backward causal temporal pair sampler for V2a consistency loss (P1.2).

        For each WM anchor ``(env_idx[b], start_age[b])``:
          - Searches ``Delta in [delta_min, delta_max]`` backward (``prev_age = start_age - Delta``).
          - Requires BOTH ``H_{start_age}`` and ``H_{prev_age}`` to have FULL ``enc_history_len``
            valid frames (strictly excluding cold-start histories: ``prev_age >= enc_history_len - 1``).
          - Requires EVERY transition from ``prev_age - (enc_history_len - 1)`` to ``start_age``
            to be strictly same-episode, same-robot, done-free, and timestamp-contiguous.
          - Upweights pairs across different velocity commands (``cross_cmd_boost``) while covering
            all gait phases.
          - 100% vectorized, zero host syncs, fixed shapes (CUDA-Graph-safe even when 0 pairs valid).
        """
        B = env_idx.shape[0]
        T = self.buffer_size
        L = enc_history_len
        dev = self.device

        d_lo = max(1, int(delta_min))
        d_hi = max(d_lo, int(delta_max))
        deltas = torch.arange(d_lo, d_hi + 1, device=dev)  # (D_cand,)
        prev_ages = start_age[:, None] - deltas[None, :]   # (B, D_cand)
        earliest_needed = prev_ages - (L - 1)              # (B, D_cand)
        in_range = earliest_needed >= 0
        earliest_clamped = earliest_needed.clamp(min=0)
        e_exp = env_idx[:, None]
        # Single O(1) prefix-sum check guarantees ZERO breaks across [prev_age-(L-1) .. start_age]
        s_bad = bad_csum[env_idx, start_age][:, None]
        e_bad = bad_csum[e_exp, earliest_clamped]
        valid_cand = in_range & (e_bad == s_bad)           # (B, D_cand)

        pair_valid = valid_cand.any(dim=1)                 # (B,)

        # Optional mild upweighting of cross-command pairs inside the same dynamics/episode
        weights = valid_cand.float()
        if cross_cmd_boost > 1.0:
            s_slot = (base + start_age) % T
            p_slots = (base + prev_ages.clamp(min=0)) % T
            cmd_s = self._storage["command"][env_idx, s_slot][:, None, :]  # (B, 1, 3)
            cmd_p = self._storage["command"][e_exp, p_slots]               # (B, D_cand, 3)
            diff_cmd = (cmd_p - cmd_s).norm(dim=-1) > 0.05                 # (B, D_cand)
            weights = torch.where(valid_cand & diff_cmd, weights * float(cross_cmd_boost), weights)

        # Gumbel-max categorical sampling without host sync (falls back safely when all weights=0)
        gumbel = -torch.log(-torch.log(torch.rand_like(weights).clamp(min=1e-7, max=1.0 - 1e-7)))
        logits = torch.where(valid_cand, torch.log(weights.clamp(min=1e-8)) + gumbel, torch.full_like(weights, -1e9))
        chosen_idx = logits.argmax(dim=1)                  # (B,)
        chosen_delta = deltas[chosen_idx]                  # (B,)
        chosen_prev_age = torch.where(pair_valid, start_age - chosen_delta, start_age)

        pair_hist, pair_mask = self._gather_causal_enc_history(env_idx, chosen_prev_age, L, base)
        return pair_hist, pair_mask, pair_valid, torch.where(pair_valid, chosen_delta, torch.zeros_like(chosen_delta))

    def audit_temporal_pair_coverage(
        self,
        *,
        rollout_steps: int = 8,
        enc_history_len: int = 64,
        delta_min: int = 64,
        delta_max: int = 128,
    ) -> dict[str, float | int]:
        """Offline P1.2 buffer audit: quantify valid WM starts, valid temporal pairs, and cmd diversity."""
        E, T, n = self.num_envs, self.buffer_size, self.num_transitions
        dev = self.device
        base = self._step if n == T else 0
        link_ok = self._is_contiguous_transition(base).long()
        bad_link = 1 - link_ok
        bad_csum = torch.cat([bad_link.new_zeros(E, 1), bad_link.cumsum(1)], dim=1)  # (E, T+1)

        c = torch.cat([bad_csum, bad_link.new_zeros(E, rollout_steps)], dim=1)
        ages = torch.arange(T, device=dev)
        valid_wm = (c[:, rollout_steps : rollout_steps + T] == c[:, :T]) & (ages[None, :] + rollout_steps < n)

        # Count how many valid WM starts have at least one valid full-64-frame pair at delta_min
        min_needed = enc_history_len - 1 + delta_min
        prev_earliest = (ages - min_needed).clamp(min=0)
        has_pair = valid_wm & (ages[None, :] >= min_needed) & (bad_csum[:, :T] == bad_csum[:, prev_earliest])

        # Also estimate exact pair count & cross-command fraction via a large sample
        n_wm = int(valid_wm.sum().item())
        n_with_pair = int(has_pair.sum().item())
        sample_td = self.sample_wm_batch(
            rollout_steps=rollout_steps,
            batch_size=min(8192, max(1024, E)),
            enc_history_len=enc_history_len,
            include_enc_history=True,
            include_temporal_pair=True,
            pair_delta_min=delta_min,
            pair_delta_max=delta_max,
        )
        pv = sample_td["pair_valid"]
        valid_deltas = sample_td["pair_delta"][pv].float()
        full_hist_ok = bool(
            (sample_td["enc_valid_mask"][pv].all() and sample_td["pair_enc_valid_mask"][pv].all()).item()
        ) if pv.any() else True

        return {
            "buffer_size": T,
            "num_envs": E,
            "num_transitions": n,
            "valid_wm_starts": n_wm,
            "valid_wm_starts_with_pair": n_with_pair,
            "pair_coverage_frac": round(n_with_pair / max(n_wm, 1), 4),
            "sample_pair_valid_frac": round(float(pv.float().mean().item()), 4),
            "sample_delta_mean": round(float(valid_deltas.mean().item()), 2) if pv.any() else 0.0,
            "sample_delta_min": int(valid_deltas.min().item()) if pv.any() else 0,
            "sample_delta_max": int(valid_deltas.max().item()) if pv.any() else 0,
            "all_pairs_full_64_valid_no_cold_start": full_hist_ok,
        }

    def sample_wm_batch(
        self,
        *,
        rollout_steps: int,
        batch_size: int,
        enc_history_len: int = 64,
        include_enc_history: bool = True,
        include_temporal_pair: bool = False,
        pair_delta_min: int = 64,
        pair_delta_max: int = 128,
        cross_cmd_boost: float = 2.0,
        smoothing_num_anchors: int = 1,
        smoothing_interval_steps: int = 24,
        align_slow_anchor: bool = False,
        include_fast_sequence: bool = False,
        fast_history_len: int = 16,
        sim_rts_fraction: float = 0.0,
    ) -> TensorDict:
        """Sample ``batch_size`` valid multi-step WM sequences of length ``rollout_steps + 1``.

        For ``rollout_steps = 8``, returns:
          - ``state``: ``(B, 9, 57)`` (``s_0`` start + ``s_1..s_8`` 8-step ground truth)
          - ``action``: ``(B, 8, 22)`` (``a_0..a_7`` executed actions)
          - ``sim_ctx``: ``(B, C)`` (fallback constant context when encoder disabled)
          - When ``include_enc_history=True``:
            - ``enc_history``: ``(B, enc_history_len, 97)`` ending at ``slow_anchor_age`` (``<= t_0``
              when ``align_slow_anchor=True`` matching 24-step S&H, or ``t_0`` for legacy V2)
            - ``enc_valid_mask``: ``(B, enc_history_len)`` bool
          - When ``include_temporal_pair=True`` (V2a / V3):
            - ``pair_enc_history``, ``pair_enc_valid_mask``, ``pair_valid``, ``pair_delta``
              (strictly backward from ``slow_anchor_age``)
          - When ``smoothing_num_anchors > 1`` (V2b):
            - ``enc_anchor_histories``, ``enc_anchor_valid_masks``, ``enc_anchor_present``
          - When ``include_fast_sequence=True`` (V3 Slow-Fast):
            - ``fast_seq_history``: ``(B, fast_history_len + rollout_steps, 97)`` ending at ``t_0 + H``
            - ``fast_seq_valid_mask``: ``(B, fast_history_len + rollout_steps)`` bool
              Because ``[t_0 .. t_0 + H]`` is strictly contiguous, unfolding with window
              ``fast_history_len`` yields exact causal ``H^{fast}_{t_0}`` (idx 0) and future
              target histories ``H^{fast}_{t_0+1} .. H^{fast}_{t_0+H}`` (idx 1..H).
        """
        L_seq = rollout_steps + 1  # e.g., 8 rollout steps -> 9 consecutive frames [0..8]
        B, E, T = batch_size, self.num_envs, self.buffer_size
        dev, n = self.device, self.num_transitions
        if L_seq > T:
            raise ValueError(f"rollout_steps+1 ({L_seq}) exceeds buffer_size ({T})")

        base, _, bad_csum = self._ensure_continuity_cache()
        csum, total, has_valid = self._get_wm_validity(rollout_steps)
        if not has_valid:
            raise RuntimeError(f"FleetReplayBuffer: no valid WM sequences (rollout_steps={rollout_steps}, n={n})")

        use_rts_mix = self.enable_rts_supervision and sim_rts_fraction > 0.0
        b_rts = 0
        if use_rts_mix:
            rts_csum, rts_total, has_rts = self._get_wm_rts_validity(rollout_steps)
            if has_rts:
                b_rts = min(B, max(0, int(round(B * float(sim_rts_fraction)))))
        b_gt = B - b_rts

        ar_seq = torch.arange(L_seq, device=dev)[None, :]
        if b_rts > 0:
            if b_gt > 0:
                env_gt = torch.multinomial((total > 0).float(), b_gt, replacement=True)
                u_gt = (torch.rand(b_gt, device=dev) * total[env_gt].float()).long()
                age_gt = torch.searchsorted(csum[env_gt], u_gt[:, None], right=True).squeeze(-1)
                slots_gt = (base + age_gt[:, None] + ar_seq) % T
                state_gt = self._storage["state"][env_gt[:, None], slots_gt]
            else:
                env_gt = torch.empty((0,), dtype=torch.long, device=dev)
                age_gt = torch.empty((0,), dtype=torch.long, device=dev)
                state_gt = torch.empty((0, L_seq, self._storage["state"].shape[-1]), dtype=torch.float32, device=dev)

            env_rts = torch.multinomial((rts_total > 0).float(), b_rts, replacement=True)
            u_rts = (torch.rand(b_rts, device=dev) * rts_total[env_rts].float()).long()
            age_rts = torch.searchsorted(rts_csum[env_rts], u_rts[:, None], right=True).squeeze(-1)
            slots_rts = (base + age_rts[:, None] + ar_seq) % T
            state_rts = self._storage["state_rts"][env_rts[:, None], slots_rts]

            env_idx = torch.cat([env_gt, env_rts], dim=0)
            start_age = torch.cat([age_gt, age_rts], dim=0)
            seq_slots = (base + start_age[:, None] + ar_seq) % T
            state_seq = torch.cat([state_gt, state_rts], dim=0)
            is_rts = torch.cat(
                [
                    torch.zeros(b_gt, dtype=torch.bool, device=dev),
                    torch.ones(b_rts, dtype=torch.bool, device=dev),
                ],
                dim=0,
            )
        else:
            env_idx = torch.multinomial((total > 0).float(), B, replacement=True)
            u = (torch.rand(B, device=dev) * total[env_idx].float()).long()
            start_age = torch.searchsorted(csum[env_idx], u[:, None], right=True).squeeze(-1)
            seq_slots = (base + start_age[:, None] + ar_seq) % T
            state_seq = self._storage["state"][env_idx[:, None], seq_slots]
            is_rts = torch.zeros(B, dtype=torch.bool, device=dev)

        e_exp = env_idx[:, None]

        fields: dict[str, torch.Tensor] = {
            "state": state_seq,                                                 # (B, H+1, 57) complete GT or RTS
            "action": self._storage["action"][e_exp, seq_slots[:, :-1]],        # (B, H, 22)
            "sim_ctx": self._storage["sim_ctx"][env_idx, seq_slots[:, 0]],      # (B, C)
        }
        if self.enable_rts_supervision:
            # Diagnostic-only flag (NEVER fed to Dynamics/Encoder/Actor/Critic)
            fields["is_rts"] = is_rts
        if include_enc_history:
            if align_slow_anchor:
                slow_age = self._locate_slow_anchor_age(
                    env_idx, start_age, smoothing_interval_steps, base, bad_csum
                )
            else:
                slow_age = start_age
            enc_hist, enc_mask = self._gather_causal_enc_history(env_idx, slow_age, enc_history_len, base)
            fields["enc_history"] = enc_hist
            fields["enc_valid_mask"] = enc_mask
            if include_temporal_pair:
                p_hist, p_mask, p_valid, p_delta = self._sample_causal_temporal_pairs(
                    env_idx,
                    slow_age,
                    enc_history_len,
                    pair_delta_min,
                    pair_delta_max,
                    base,
                    bad_csum,
                    cross_cmd_boost=cross_cmd_boost,
                )
                fields["pair_enc_history"] = p_hist
                fields["pair_enc_valid_mask"] = p_mask
                fields["pair_valid"] = p_valid
                fields["pair_delta"] = p_delta
            if smoothing_num_anchors > 1:
                a_hists, a_masks, a_present = self._gather_smoothed_anchor_histories(
                    env_idx,
                    start_age,
                    enc_history_len,
                    smoothing_num_anchors,
                    smoothing_interval_steps,
                    base,
                    bad_csum,
                )
                fields["enc_anchor_histories"] = a_hists
                fields["enc_anchor_valid_masks"] = a_masks
                fields["enc_anchor_present"] = a_present
        if include_fast_sequence:
            fast_seq_len = int(fast_history_len) + rollout_steps
            fast_seq_hist, fast_seq_mask = self._gather_causal_enc_history(
                env_idx, start_age + rollout_steps, fast_seq_len, base
            )
            fields["fast_seq_history"] = fast_seq_hist
            fields["fast_seq_valid_mask"] = fast_seq_mask
        return TensorDict(fields, batch_size=[B], device=dev)

    def sample_policy_start(
        self,
        *,
        actor_history_len: int,
        batch_size: int,
        enc_history_len: int = 64,
        include_enc_history: bool = True,
        anchor_prob: float = 0.85,
        smoothing_num_anchors: int = 1,
        smoothing_interval_steps: int = 24,
        align_slow_anchor: bool = False,
        include_fast_history: bool = False,
        fast_history_len: int = 16,
    ) -> TensorDict:
        """Sample imagination start states, prioritizing true ``context_refresh_anchor`` frames.

        Dynamically constructs:
          - ``sensor_window`` ``(B, actor_history_len, 72)`` + ``pad_mask`` ``(B, actor_history_len)``
          - ``enc_history`` ``(B, enc_history_len, 97)`` + ``enc_valid_mask`` ``(B, enc_history_len)``
            (aligned to S&H slow anchor when ``align_slow_anchor=True``)
          - When ``include_fast_history=True`` (V3 Slow-Fast):
            ``fast_enc_history`` ``(B, fast_history_len, 97)`` + ``fast_enc_valid_mask`` ``(B, fast_history_len)``
            strictly at ``start_age`` (50 Hz)
          - When ``smoothing_num_anchors > 1`` (V2b):
            ``enc_anchor_histories``, ``enc_anchor_valid_masks``, ``enc_anchor_present``
        """
        B, E, T = batch_size, self.num_envs, self.buffer_size
        dev, n = self.device, self.num_transitions
        if n < 1:
            raise RuntimeError("sample_policy_start on empty buffer")
        base, _, bad_csum = self._ensure_continuity_cache()

        # Draw uniformly across filled frames, or preferentially from context refresh anchors (zero host sync!)
        env_idx = torch.randint(E, (B,), device=dev)
        start_age = torch.randint(n, (B,), device=dev)

        if include_enc_history and anchor_prob > 0.0:
            csum, total, has_anc = self._get_anchor_validity()
            if has_anc:
                use_anchor = torch.rand(B, device=dev) < anchor_prob
                a_env = torch.multinomial((total > 0).float(), B, replacement=True)
                u = (torch.rand(B, device=dev) * total[a_env].float()).long()
                a_age = torch.searchsorted(csum[a_env], u[:, None], right=True).squeeze(-1)
                env_idx = torch.where(use_anchor, a_env, env_idx)
                start_age = torch.where(use_anchor, a_age, start_age)

        # Gather actor proprio history (+ fast history at start_age) using strict boundary logic
        L_cur = actor_history_len
        if include_fast_history:
            L_cur = max(L_cur, fast_history_len)
        if include_enc_history and not align_slow_anchor:
            L_cur = max(L_cur, enc_history_len)
        cur_hist, cur_valid_mask = self._gather_causal_enc_history(env_idx, start_age, L_cur, base)

        anchor_slot = (base + start_age) % T
        fields: dict[str, torch.Tensor] = {
            "state": self._storage["state"][env_idx, anchor_slot],
            "prev_action": self._storage["prev_action"][env_idx, anchor_slot],
            "command": self._storage["command"][env_idx, anchor_slot],
            "sim_ctx": self._storage["sim_ctx"][env_idx, anchor_slot],
        }
        if "gait_phase" in self._storage.keys():
            fields["gait_phase"] = self._storage["gait_phase"][env_idx, anchor_slot]
        if actor_history_len > 1:
            fields["sensor_window"] = cur_hist[:, -actor_history_len:, :72]
            fields["pad_mask"] = ~cur_valid_mask[:, -actor_history_len:]
        if include_fast_history:
            fields["fast_enc_history"] = cur_hist[:, -fast_history_len:, :]
            fields["fast_enc_valid_mask"] = cur_valid_mask[:, -fast_history_len:]
        if include_enc_history:
            if align_slow_anchor:
                slow_age = self._locate_slow_anchor_age(
                    env_idx, start_age, smoothing_interval_steps, base, bad_csum
                )
                slow_h, slow_m = self._gather_causal_enc_history(env_idx, slow_age, enc_history_len, base)
                fields["enc_history"] = slow_h
                fields["enc_valid_mask"] = slow_m
            else:
                fields["enc_history"] = cur_hist[:, -enc_history_len:, :]
                fields["enc_valid_mask"] = cur_valid_mask[:, -enc_history_len:]
            if smoothing_num_anchors > 1:
                a_hists, a_masks, a_present = self._gather_smoothed_anchor_histories(
                    env_idx,
                    start_age,
                    enc_history_len,
                    smoothing_num_anchors,
                    smoothing_interval_steps,
                    base,
                    bad_csum,
                )
                fields["enc_anchor_histories"] = a_hists
                fields["enc_anchor_valid_masks"] = a_masks
                fields["enc_anchor_present"] = a_present
        return TensorDict(fields, batch_size=[B], device=dev)

    def sample_amp_pairs(self, batch_size: int) -> TensorDict:
        """Sample valid real consecutive 2-step transitions ``(s_t, s_{t+1}, cmd_t)`` for AMP."""
        B, T = batch_size, self.buffer_size
        dev, n = self.device, self.num_transitions
        base, _, _ = self._ensure_continuity_cache()
        csum, total, has_valid = self._get_amp_validity()
        if not has_valid:
            raise RuntimeError(f"FleetReplayBuffer: no valid 2-step AMP pairs (n={n})")
        env_idx = torch.multinomial((total > 0).float(), B, replacement=True)
        u = (torch.rand(B, device=dev) * total[env_idx].float()).long()
        age0 = torch.searchsorted(csum[env_idx], u[:, None], right=True).squeeze(-1)
        s0 = (base + age0) % T
        s1 = (base + age0 + 1) % T
        return TensorDict(
            {
                "state_prev": self._storage["state"][env_idx, s0],
                "state_next": self._storage["state"][env_idx, s1],
                "command": self._storage["command"][env_idx, s0],
            },
            batch_size=[B],
            device=dev,
        )
