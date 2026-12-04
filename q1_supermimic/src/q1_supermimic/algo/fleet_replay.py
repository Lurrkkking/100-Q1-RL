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
        device: str = "cuda:0",
    ) -> None:
        schema = build_fleet_replay_schema(
            full_state_dim=full_state_dim,
            proprio_dim=proprio_dim,
            action_dim=action_dim,
            sim_ctx_dim=sim_ctx_dim,
            include_gait_phase=include_gait_phase,
        )
        super().__init__(schema=schema, buffer_size=buffer_size, num_envs=num_envs, device=device)
        self.step_dt = float(step_dt)
        self.max_dt_gap = 1.5 * self.step_dt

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

    def sample_wm_batch(
        self,
        *,
        rollout_steps: int,
        batch_size: int,
        enc_history_len: int = 64,
        include_enc_history: bool = True,
    ) -> TensorDict:
        """Sample ``batch_size`` valid multi-step WM sequences of length ``rollout_steps + 1``.

        For ``rollout_steps = 8``, returns:
          - ``state``: ``(B, 9, 57)`` (``s_0`` start + ``s_1..s_8`` 8-step ground truth)
          - ``action``: ``(B, 8, 22)`` (``a_0..a_7`` executed actions)
          - ``sim_ctx``: ``(B, C)`` (fallback constant context when encoder disabled)
          - When ``include_enc_history=True``:
            - ``enc_history``: ``(B, enc_history_len, 97)`` ending at ``t_0`` (strictly ``<= t_0``)
            - ``enc_valid_mask``: ``(B, enc_history_len)`` bool
        """
        L_seq = rollout_steps + 1  # e.g., 8 rollout steps -> 9 consecutive frames [0..8]
        B, E, T = batch_size, self.num_envs, self.buffer_size
        dev, n = self.device, self.num_transitions
        if L_seq > T:
            raise ValueError(f"rollout_steps+1 ({L_seq}) exceeds buffer_size ({T})")

        base = self._step if n == T else 0
        # A start age `a` has a valid rollout of `rollout_steps` iff all links [a .. a+rollout_steps-1]
        # are contiguous and a + rollout_steps < n.
        link_ok = self._is_contiguous_transition(base).long()  # (E, T)
        bad_link = 1 - link_ok
        c = torch.cat([bad_link.new_zeros(E, 1), bad_link.cumsum(1), bad_link.new_zeros(E, rollout_steps)], dim=1)
        ages = torch.arange(T, device=dev)
        valid_start = (c[:, rollout_steps : rollout_steps + T] == c[:, :T]) & (ages + rollout_steps < n)

        csum = valid_start.cumsum(dim=1, dtype=torch.long)
        total = csum[:, -1]
        if not (total > 0).any():
            raise RuntimeError(f"FleetReplayBuffer: no valid WM sequences (rollout_steps={rollout_steps}, n={n})")

        env_idx = torch.multinomial((total > 0).float(), B, replacement=True)
        u = (torch.rand(B, device=dev) * total[env_idx].float()).long()
        start_age = torch.searchsorted(csum[env_idx], u[:, None], right=True).squeeze(-1)

        seq_slots = (base + start_age[:, None] + torch.arange(L_seq, device=dev)[None, :]) % T
        e_exp = env_idx[:, None]

        fields: dict[str, torch.Tensor] = {
            "state": self._storage["state"][e_exp, seq_slots],                  # (B, H+1, 57)
            "action": self._storage["action"][e_exp, seq_slots[:, :-1]],        # (B, H, 22)
            "sim_ctx": self._storage["sim_ctx"][env_idx, seq_slots[:, 0]],      # (B, C)
        }
        if include_enc_history:
            enc_hist, enc_mask = self._gather_causal_enc_history(env_idx, start_age, enc_history_len, base)
            fields["enc_history"] = enc_hist
            fields["enc_valid_mask"] = enc_mask
        return TensorDict(fields, batch_size=[B], device=dev)

    def sample_policy_start(
        self,
        *,
        actor_history_len: int,
        batch_size: int,
        enc_history_len: int = 64,
        include_enc_history: bool = True,
        anchor_prob: float = 0.85,
    ) -> TensorDict:
        """Sample imagination start states, prioritizing true ``context_refresh_anchor`` frames.

        Dynamically constructs BOTH:
          - ``sensor_window`` ``(B, actor_history_len, 72)`` + ``pad_mask`` ``(B, actor_history_len)``
          - ``enc_history`` ``(B, enc_history_len, 97)`` + ``enc_valid_mask`` ``(B, enc_history_len)``
        """
        B, E, T = batch_size, self.num_envs, self.buffer_size
        dev, n = self.device, self.num_transitions
        if n < 1:
            raise RuntimeError("sample_policy_start on empty buffer")
        base = self._step if n == T else 0

        # Draw uniformly across filled frames, or preferentially from context refresh anchors
        env_idx = torch.randint(E, (B,), device=dev)
        start_age = torch.randint(n, (B,), device=dev)

        if include_enc_history and anchor_prob > 0.0:
            ages = torch.arange(T, device=dev)
            slots = (base + ages) % T
            is_anchor = self._storage["context_refresh_anchor"][:, slots] & (ages[None, :] < n)
            csum = is_anchor.cumsum(dim=1, dtype=torch.long)
            total = csum[:, -1]
            if (total > 0).any():
                use_anchor = torch.rand(B, device=dev) < anchor_prob
                n_anc = int(use_anchor.sum().item())
                if n_anc > 0:
                    a_env = torch.multinomial((total > 0).float(), n_anc, replacement=True)
                    u = (torch.rand(n_anc, device=dev) * total[a_env].float()).long()
                    a_age = torch.searchsorted(csum[a_env], u[:, None], right=True).squeeze(-1)
                    env_idx[use_anchor] = a_env
                    start_age[use_anchor] = a_age

        # Gather actor proprio history window (reuses the exact same strict boundary logic!)
        L_max = max(actor_history_len, enc_history_len if include_enc_history else actor_history_len)
        full_enc_hist, full_valid_mask = self._gather_causal_enc_history(env_idx, start_age, L_max, base)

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
            fields["sensor_window"] = full_enc_hist[:, -actor_history_len:, :72]
            fields["pad_mask"] = ~full_valid_mask[:, -actor_history_len:]
        if include_enc_history:
            fields["enc_history"] = full_enc_hist[:, -enc_history_len:, :]
            fields["enc_valid_mask"] = full_valid_mask[:, -enc_history_len:]
        return TensorDict(fields, batch_size=[B], device=dev)

    def sample_amp_pairs(self, batch_size: int) -> TensorDict:
        """Sample valid real consecutive 2-step transitions ``(s_t, s_{t+1}, cmd_t)`` for AMP."""
        B, E, T = batch_size, self.num_envs, self.buffer_size
        dev, n = self.device, self.num_transitions
        base = self._step if n == T else 0
        link_ok = self._is_contiguous_transition(base) & (torch.arange(T, device=dev)[None, :] + 1 < n)
        csum = link_ok.cumsum(dim=1, dtype=torch.long)
        total = csum[:, -1]
        if not (total > 0).any():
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
