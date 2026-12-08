"""Strictly Onboard-Only Q1FLC001 `.q1bin` Binary Reader (ZERO LuMo / Mocap Dependency).

Decodes raw onboard binary chunks written by C++ `OnboardChunkLogger` (`chunk_XXXXXX.q1bin`)
using ONLY onboard proprioception, IMU, policy observations, and applied joint targets.
Explicitly ignores any mocap / LuMo sidecar files so offline velocity supervision exports are
structurally guaranteed to be 100% mocap-free.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from q1_supermimic.assets.q1_asset import (
    Q1_ACTION_SCALE,
    Q1_CANONICAL_JOINT_NAMES,
    Q1_DEFAULT_JOINT_ANGLES,
)

Q1BIN_MAGIC = b"Q1FLC001"
POLICY_DT_S: float = 0.02
DEFAULT_JOINT_POS_NP = np.array(
    [Q1_DEFAULT_JOINT_ANGLES[n] for n in Q1_CANONICAL_JOINT_NAMES], dtype=np.float64
)

OVERRIDE_SAFETY_CLAMP: int = 1
OVERRIDE_SLEW_LIMITED: int = 2
OVERRIDE_ACTION_CONTRACT_MISMATCH: int = 4

POLICY_REC_DTYPE = np.dtype(
    [
        ("tick_mono_ns", "<i8"),
        ("tick_wall_ns", "<i8"),
        ("tick_id", "<i8"),
        ("episode_id", "<i4"),
        ("obs_72", "<f4", (72,)),
        ("motor_torque_22", "<f4", (22,)),
        ("imu_acc_3", "<f4", (3,)),
        ("cmd_3", "<f4", (3,)),
        ("raw_action_22", "<f4", (22,)),
        ("proc_action_22", "<f4", (22,)),
        ("applied_target_22", "<f4", (22,)),
        ("slow_refresh", "u1"),
        ("valid", "u1"),
        ("mode_code", "u1"),
        ("action_ok", "u1"),
        ("safety_flags", "<u4"),
    ],
    align=False,
)

SENSOR_REC_DTYPE = np.dtype(
    [
        ("joint_src_ns", "<i8"),
        ("joint_rx_ns", "<i8"),
        ("imu_src_ns", "<i8"),
        ("imu_rx_ns", "<i8"),
        ("data_age_ms", "<f4"),
        ("is_fresh_joint", "u1"),
        ("is_fresh_imu", "u1"),
        ("valid", "u1"),
        ("reserved", "u1"),
        ("q", "<f4", (22,)),
        ("dq", "<f4", (22,)),
        ("effort", "<f4", (22,)),
        ("quat", "<f4", (4,)),
        ("ang_vel", "<f4", (3,)),
        ("lin_acc", "<f4", (3,)),
    ],
    align=False,
)

APPLIED_CMD_REC_DTYPE = np.dtype(
    [
        ("send_mono_ns", "<i8"),
        ("policy_tick_id", "<i8"),
        ("mode_code", "u1"),
        ("reserved", "u1", (3,)),
        ("override_flags", "<u4"),
        ("applied_target_22", "<f4", (22,)),
    ],
    align=False,
)


def read_q1bin_chunk_onboard(path: Path) -> dict[str, np.ndarray]:
    """Decode one `chunk_XXXXXX.q1bin` file into onboard-only NumPy arrays."""
    raw = Path(path).read_bytes()
    if len(raw) < 24 or raw[:8] != Q1BIN_MAGIC:
        raise ValueError(f"Invalid Q1FLC001 header in {path}")
    version, n_pol, n_sen, n_cmd = struct.unpack_from("<4I", raw, 8)
    if version != 1:
        raise ValueError(f"Unsupported Q1FLC001 version {version} in {path}")

    off = 24
    pol_bytes = n_pol * POLICY_REC_DTYPE.itemsize
    sen_bytes = n_sen * SENSOR_REC_DTYPE.itemsize
    cmd_bytes = n_cmd * APPLIED_CMD_REC_DTYPE.itemsize
    if off + pol_bytes + sen_bytes + cmd_bytes != len(raw):
        raise ValueError(
            f"Size mismatch in {path}: expected {off + pol_bytes + sen_bytes + cmd_bytes}, got {len(raw)}"
        )

    pol = np.frombuffer(raw, dtype=POLICY_REC_DTYPE, count=n_pol, offset=off)
    off += pol_bytes
    sen = np.frombuffer(raw, dtype=SENSOR_REC_DTYPE, count=n_sen, offset=off)
    off += sen_bytes
    cmd = np.frombuffer(raw, dtype=APPLIED_CMD_REC_DTYPE, count=n_cmd, offset=off)

    return {
        "p_tick_mono_ns": pol["tick_mono_ns"].copy(),
        "p_tick_wall_ns": pol["tick_wall_ns"].copy(),
        "p_tick_id": pol["tick_id"].copy(),
        "p_episode_id": pol["episode_id"].copy(),
        "p_obs_72": pol["obs_72"].copy(),
        "p_torque_22": pol["motor_torque_22"].copy(),
        "p_imu_acc_3": pol["imu_acc_3"].copy(),
        "p_cmd_3": pol["cmd_3"].copy(),
        "p_raw_action_22": pol["raw_action_22"].copy(),
        "p_proc_action_22": pol["proc_action_22"].copy(),
        "p_applied_target_22": pol["applied_target_22"].copy(),
        "p_slow_refresh": pol["slow_refresh"].copy(),
        "p_valid": pol["valid"].copy(),
        "p_mode_code": pol["mode_code"].copy(),
        "p_action_ok": pol["action_ok"].copy(),
        "p_safety_flags": pol["safety_flags"].copy(),
        "s_joint_src_ns": sen["joint_src_ns"].copy(),
        "s_joint_rx_ns": sen["joint_rx_ns"].copy(),
        "s_imu_src_ns": sen["imu_src_ns"].copy(),
        "s_imu_rx_ns": sen["imu_rx_ns"].copy(),
        "s_age_ms": sen["data_age_ms"].copy(),
        "s_fresh_joint": sen["is_fresh_joint"].copy(),
        "s_fresh_imu": sen["is_fresh_imu"].copy(),
        "s_valid": sen["valid"].copy(),
        "s_q": sen["q"].copy(),
        "s_dq": sen["dq"].copy(),
        "s_effort": sen["effort"].copy(),
        "s_quat": sen["quat"].copy(),
        "s_ang_vel": sen["ang_vel"].copy(),
        "s_lin_acc": sen["lin_acc"].copy(),
        "c_send_mono_ns": cmd["send_mono_ns"].copy(),
        "c_policy_tick_id": cmd["policy_tick_id"].copy(),
        "c_mode_code": cmd["mode_code"].copy(),
        "c_override_flags": cmd["override_flags"].copy(),
        "c_target_22": cmd["applied_target_22"].copy(),
    }


@dataclass
class OnboardSession:
    """Strictly onboard-only parsed session (50 Hz policy + 200 Hz sensor + 200 Hz applied cmd)."""

    meta: dict[str, Any]
    session_id: str
    robot_id: str
    model_version: str
    provenance: str
    # 50 Hz policy stream
    tick_mono_ns: np.ndarray
    tick_id: np.ndarray
    episode_id: np.ndarray
    obs_72: np.ndarray
    motor_torque_22: np.ndarray
    imu_acc_3: np.ndarray
    command_3: np.ndarray
    raw_action_22: np.ndarray
    proc_action_22: np.ndarray
    applied_target_22: np.ndarray
    slow_refresh: np.ndarray
    valid_policy: np.ndarray
    mode_code: np.ndarray
    action_ok_flag: np.ndarray
    # 200 Hz sensor stream
    s_rx_mono_ns: np.ndarray
    s_imu_rx_ns: np.ndarray
    s_q: np.ndarray
    s_dq: np.ndarray
    s_effort: np.ndarray
    s_quat: np.ndarray
    s_ang_vel: np.ndarray
    s_lin_acc: np.ndarray
    s_valid: np.ndarray
    # 200 Hz applied cmd stream
    c_send_mono_ns: np.ndarray
    c_policy_tick_id: np.ndarray
    c_override_flags: np.ndarray
    c_target_22: np.ndarray


def load_q1bin_session_onboard(session_dir: Path) -> OnboardSession:
    """Load a staged Q1 session strictly from `session_meta.json` + `chunks/*.q1bin` (ignores LuMo)."""
    sdir = Path(session_dir)
    meta_path = sdir / "session_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing session_meta.json in {sdir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    chunks_dir = sdir / "chunks"
    chunk_entries = meta.get("chunks", [])
    if not chunk_entries:
        raise ValueError(f"No chunks listed in {meta_path}")

    buckets: dict[str, list[np.ndarray]] = {}
    for entry in chunk_entries:
        cpath = chunks_dir / entry["chunk_name"]
        if not cpath.exists():
            raise FileNotFoundError(f"Missing raw chunk: {cpath}")
        d = read_q1bin_chunk_onboard(cpath)
        for k, v in d.items():
            buckets.setdefault(k, []).append(v)

    def cat(k: str) -> np.ndarray:
        return np.concatenate(buckets[k], axis=0)

    return OnboardSession(
        meta=meta,
        session_id=str(meta.get("session_id", sdir.name)),
        robot_id=str(meta.get("robot_id", "q1_01")),
        model_version=str(meta.get("model_version", "unknown")),
        provenance=str(meta.get("provenance", "REAL")),
        tick_mono_ns=cat("p_tick_mono_ns"),
        tick_id=cat("p_tick_id"),
        episode_id=cat("p_episode_id"),
        obs_72=cat("p_obs_72"),
        motor_torque_22=cat("p_torque_22"),
        imu_acc_3=cat("p_imu_acc_3"),
        command_3=cat("p_cmd_3"),
        raw_action_22=cat("p_raw_action_22"),
        proc_action_22=cat("p_proc_action_22"),
        applied_target_22=cat("p_applied_target_22"),
        slow_refresh=cat("p_slow_refresh").astype(bool),
        valid_policy=cat("p_valid").astype(bool),
        mode_code=cat("p_mode_code"),
        action_ok_flag=cat("p_action_ok").astype(bool),
        s_rx_mono_ns=cat("s_joint_rx_ns"),
        s_imu_rx_ns=cat("s_imu_rx_ns"),
        s_q=cat("s_q"),
        s_dq=cat("s_dq"),
        s_effort=cat("s_effort"),
        s_quat=cat("s_quat"),
        s_ang_vel=cat("s_ang_vel"),
        s_lin_acc=cat("s_lin_acc"),
        s_valid=cat("s_valid").astype(bool),
        c_send_mono_ns=cat("c_send_mono_ns"),
        c_policy_tick_id=cat("c_policy_tick_id"),
        c_override_flags=cat("c_override_flags"),
        c_target_22=cat("c_target_22"),
    )


def extract_onboard_200hz_stream(sess: OnboardSession) -> dict[str, np.ndarray]:
    """Build deduplicated 200 Hz sensor arrays + exact PRE-step 50 Hz index map `ci_50`."""
    s_ts = sess.s_rx_mono_ns
    valid_s = (
        sess.s_valid.astype(bool)
        & (s_ts > 0)
        & np.all(np.isfinite(sess.s_q), axis=-1)
        & np.all(np.isfinite(sess.s_dq), axis=-1)
        & np.all(np.isfinite(sess.s_quat), axis=-1)
        & np.all(np.isfinite(sess.s_ang_vel), axis=-1)
        & np.all(np.isfinite(sess.s_lin_acc), axis=-1)
    )
    idx_v = np.flatnonzero(valid_s)
    if idx_v.size < 20:
        raise ValueError(f"Insufficient valid 200 Hz sensor frames ({idx_v.size}) in {sess.session_id}")
    _, u_rel = np.unique(s_ts[idx_v], return_index=True)
    uidx = idx_v[np.sort(u_rel)]
    ord_i = np.argsort(s_ts[uidx])
    uidx = uidx[ord_i]
    t_200 = (s_ts[uidx] - s_ts[uidx[0]]).astype(np.float64) * 1e-9
    keep = np.concatenate([[True], np.diff(t_200) > 1e-6])
    uidx = uidx[keep]
    t_200 = t_200[keep]
    s_ts_u = s_ts[uidx]

    # Causal PRE-step match: latest sensor frame arrived at or before policy tick
    ci_50 = np.clip(np.searchsorted(s_ts_u, sess.tick_mono_ns, side="right") - 1, 0, len(t_200) - 1)
    obs_age_ms = (sess.tick_mono_ns - s_ts_u[ci_50]).astype(np.float64) * 1e-6

    reset_200 = np.zeros(len(t_200), dtype=bool)
    reset_200[0] = True
    reset_50 = np.zeros(len(sess.tick_mono_ns), dtype=bool)
    reset_50[0] = True
    max_gap_ns = int(round(1.5 * POLICY_DT_S * 1e9))
    for i in range(1, len(sess.tick_mono_ns)):
        dt_ns = int(sess.tick_mono_ns[i] - sess.tick_mono_ns[i - 1])
        if (
            sess.episode_id[i] != sess.episode_id[i - 1]
            or sess.mode_code[i] != sess.mode_code[i - 1]
            or dt_ns <= 0
            or dt_ns > max_gap_ns
        ):
            reset_50[i] = True
            reset_200[ci_50[i]] = True

    # Normalize quaternions with hemisphere continuity
    quat_200 = sess.s_quat[uidx].astype(np.float64)
    qn = np.linalg.norm(quat_200, axis=-1, keepdims=True)
    quat_200 = quat_200 / np.maximum(qn, 1e-12)
    for k in range(1, len(quat_200)):
        if float(np.dot(quat_200[k - 1], quat_200[k])) < 0.0:
            quat_200[k] = -quat_200[k]

    return {
        "t_200": t_200[None, :],
        "q_200": sess.s_q[uidx].astype(np.float64)[None, :, :],
        "dq_200": sess.s_dq[uidx].astype(np.float64)[None, :, :],
        "w_b_200": sess.s_ang_vel[uidx].astype(np.float64)[None, :, :],
        "a_b_200": sess.s_lin_acc[uidx].astype(np.float64)[None, :, :],
        "quat_200": quat_200[None, :, :],
        "reset_200": reset_200[None, :],
        "ci_50": ci_50,
        "reset_50": reset_50,
        "obs_age_ms_50": obs_age_ms,
        "quat_50": quat_200[ci_50],
    }


def check_onboard_action_consistency(
    sess: OnboardSession,
    *,
    max_action_diff: float = 0.05,
    min_dt_s: float = 0.015,
    max_dt_s: float = 0.025,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Onboard-only PRE-step action, dt, and substep consistency audit (zero LuMo)."""
    N = int(sess.tick_id.shape[0])
    a_pol = (sess.applied_target_22.astype(np.float64) - DEFAULT_JOINT_POS_NP[None, :]) / Q1_ACTION_SCALE
    worst_diff = np.max(np.abs(a_pol - sess.proc_action_22.astype(np.float64)), axis=-1).astype(np.float32)

    slew_ticks: set[int] = set()
    hard_ticks: set[int] = set()
    substep_counts = np.zeros(N, dtype=np.int32)
    has_cmd = sess.c_policy_tick_id.size > 0
    if has_cmd:
        tid_to_i = {int(tid): i for i, tid in enumerate(sess.tick_id.tolist())}
        grouped: dict[int, list[np.ndarray]] = {}
        for j in range(sess.c_policy_tick_id.size):
            tid = int(sess.c_policy_tick_id[j])
            flg = int(sess.c_override_flags[j])
            if flg & OVERRIDE_SLEW_LIMITED:
                slew_ticks.add(tid)
            if flg & (OVERRIDE_SAFETY_CLAMP | OVERRIDE_ACTION_CONTRACT_MISMATCH):
                hard_ticks.add(tid)
            if tid in tid_to_i:
                grouped.setdefault(tid, []).append(sess.c_target_22[j])
        for tid, tlist in grouped.items():
            idx = tid_to_i[tid]
            substep_counts[idx] = len(tlist)
            sub_diffs = [
                float(
                    np.max(
                        np.abs(
                            (u.astype(np.float64) - DEFAULT_JOINT_POS_NP) / Q1_ACTION_SCALE
                            - sess.proc_action_22[idx].astype(np.float64)
                        )
                    )
                )
                for u in tlist
            ]
            worst_diff[idx] = max(worst_diff[idx], max(sub_diffs))

    value_ok = (worst_diff <= max_action_diff) & sess.action_ok_flag
    for i in range(N):
        tid = int(sess.tick_id[i])
        if tid in hard_ticks or tid in slew_ticks:
            value_ok[i] = False

    transition_dt_s = np.full(N, POLICY_DT_S, dtype=np.float32)
    same_next = np.zeros(N, dtype=bool)
    if N >= 2:
        dt_arr = (sess.tick_mono_ns[1:] - sess.tick_mono_ns[:-1]).astype(np.float64) * 1e-9
        same_next[:-1] = (sess.episode_id[1:] == sess.episode_id[:-1]) & (sess.mode_code[1:] == sess.mode_code[:-1])
        transition_dt_s[:-1] = np.where(same_next[:-1], dt_arr, POLICY_DT_S).astype(np.float32)

    dt_ok = np.ones(N, dtype=bool)
    dt_ok[:-1] = (~same_next[:-1]) | ((transition_dt_s[:-1] >= min_dt_s) & (transition_dt_s[:-1] <= max_dt_s))

    prev_ok = np.ones(N, dtype=bool)
    if N >= 2 and has_cmd:
        d_prev = np.max(np.abs(sess.obs_72[1:, 50:72] - sess.proc_action_22[:-1]), axis=-1)
        prev_ok[:-1] = (~same_next[:-1]) | (d_prev <= max_action_diff)

    sub_ok = np.ones(N, dtype=bool)
    full4 = np.ones(N, dtype=bool)
    if has_cmd:
        nz = substep_counts[substep_counts > 0]
        eff_min = 2 if (nz.size > 0 and float(np.median(nz)) >= 3.0) else 1
        sub_ok = substep_counts >= eff_min
        full4 = substep_counts >= 4

    consistent = value_ok & dt_ok & prev_ok & sub_ok
    return consistent, substep_counts, transition_dt_s, full4


__all__ = [
    "Q1BIN_MAGIC",
    "POLICY_DT_S",
    "DEFAULT_JOINT_POS_NP",
    "OnboardSession",
    "read_q1bin_chunk_onboard",
    "load_q1bin_session_onboard",
    "extract_onboard_200hz_stream",
    "check_onboard_action_consistency",
]
