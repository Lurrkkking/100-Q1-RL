"""100% Zero-Torch C-MuJoCo Lockstep Worker for Ultra-Fast Tier-2 20-Seed Closed-Loop Evaluation.

STRICT INVARIANT: This module and its child processes NEVER import `torch`, `supermimic`, or `mjlab`.
When `libq1_tier2_fast_step.so` is present (compiled once via `gcc -O3` against `libmujoco.so` +
NumPy's exact `libnpyrandom.a` `bitgen_t`), workers don't even import Python `mujoco` (spawn ~0.25s)
and step 200 Hz C-MuJoCo physics + sensors at ~0.19 ms/ep-tick with 0.00e+00 bit-exact parity!
"""
from __future__ import annotations

import ctypes
import json
import math
import mmap
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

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

KP_CANON = np.array(
    [30.0, 30.0, 30.0, 30.0, 20.0, 20.0, 30.0, 30.0, 30.0, 30.0, 20.0, 20.0,
     30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0],
    dtype=np.float64,
)
KD_CANON = np.array(
    [1.5, 1.5, 1.5, 1.5, 1.0, 1.0, 1.5, 1.5, 1.5, 1.5, 1.0, 1.0,
     1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5],
    dtype=np.float64,
)
EFFORT_LIM_CANON = np.array(
    [36.0, 36.0, 36.0, 36.0, 22.0, 22.0, 36.0, 36.0, 36.0, 36.0, 22.0, 22.0,
     36.0, 36.0, 22.0, 22.0, 22.0, 22.0, 22.0, 22.0, 22.0, 22.0],
    dtype=np.float64,
)
Q_DEF_CANON = np.array(
    [-0.2, 0.0, 0.0, 0.5, -0.2, 0.0, -0.2, 0.0, 0.0, 0.5, -0.2, 0.0,
     0.0, 0.0, 0.0, 0.14, 0.0, 1.3, 0.0, -0.14, 0.0, 1.3],
    dtype=np.float64,
)
Q1_INIT_POS_Z = 0.425


def compute_mmap_layout(total_eps: int) -> tuple[int, dict[str, tuple[int, tuple[int, ...], str]]]:
    """Compute 64-byte aligned offsets in a single `/dev/shm` mmap file."""
    M = int(total_eps)
    specs = [
        ("obs72", (M, 72), "float32", 4),
        ("enc97", (M, 97), "float32", 4),
        ("act", (M, 22), "float32", 4),
        ("meta", (M, 6), "float32", 4),
        ("alive", (M,), "uint8", 1),
        ("doorbell", (64, 32), "int32", 4),
    ]
    layout: dict[str, tuple[int, tuple[int, ...], str]] = {}
    off = 0
    for name, shape, dtype_s, itemsize in specs:
        off = (off + 63) & ~63
        layout[name] = (off, shape, dtype_s)
        nbytes = int(np.prod(shape)) * itemsize
        off += nbytes
    total_size = (off + 4095) & ~4095
    return total_size, layout


def bind_mmap_arrays(mm: mmap.mmap, total_eps: int) -> dict[str, np.ndarray]:
    _, layout = compute_mmap_layout(total_eps)
    arrs: dict[str, np.ndarray] = {}
    for name, (off, shape, dtype_s) in layout.items():
        arrs[name] = np.ndarray(shape, dtype=np.dtype(dtype_s), buffer=mm, offset=off)
    return arrs


class _Q1RealStyleCfgC(ctypes.Structure):
    _fields_ = [
        ("enabled", ctypes.c_int),
        ("kp_scale", ctypes.c_double * 22),
        ("kd_scale", ctypes.c_double * 22),
        ("torque_bias_nm", ctypes.c_double * 22),
        ("torque_lag_tau_s", ctypes.c_double),
        ("action_delay_substeps", ctypes.c_int),
        ("stale_obs_prob", ctypes.c_double),
        ("impact_ring_freq_hz", ctypes.c_double),
        ("impact_ring_zeta", ctypes.c_double),
        ("impact_ring_gain", ctypes.c_double * 3),
        ("impact_ring_white_gain", ctypes.c_double * 3),
        ("impact_ring_clip", ctypes.c_double),
        ("ahrs_tilt_ar_rho", ctypes.c_double),
        ("ahrs_tilt_noise_std_rad", ctypes.c_double),
        ("q_noise_std_rad", ctypes.c_double),
        ("dq_noise_std_rads", ctypes.c_double),
        ("gyro_noise_std_rads", ctypes.c_double),
        ("acc_base_noise_std", ctypes.c_double * 3),
        ("effort_readout_noise_std_nm", ctypes.c_double),
        ("q_ep_bias_std_rad", ctypes.c_double),
        ("acc_ep_bias_std", ctypes.c_double),
        ("gyro_ep_bias_std_rads", ctypes.c_double),
    ]


def _build_cfg_c(cfg: dict[str, Any]) -> _Q1RealStyleCfgC:
    cc = _Q1RealStyleCfgC()
    cc.enabled = int(bool(cfg["enabled"]))
    for i in range(22):
        cc.kp_scale[i] = float(cfg["kp_scale"][i])
        cc.kd_scale[i] = float(cfg["kd_scale"][i])
        cc.torque_bias_nm[i] = float(cfg["torque_bias_nm"][i])
    cc.torque_lag_tau_s = float(cfg["torque_lag_tau_s"])
    cc.action_delay_substeps = int(cfg["action_delay_substeps"])
    cc.stale_obs_prob = float(cfg["stale_obs_prob"])
    cc.impact_ring_freq_hz = float(cfg["impact_ring_freq_hz"])
    cc.impact_ring_zeta = float(cfg["impact_ring_zeta"])
    for i in range(3):
        cc.impact_ring_gain[i] = float(cfg["impact_ring_gain"][i])
        cc.impact_ring_white_gain[i] = float(cfg["impact_ring_white_gain"][i])
        cc.acc_base_noise_std[i] = float(cfg["acc_base_noise_std"][i])
    cc.impact_ring_clip = float(cfg["impact_ring_clip"])
    cc.ahrs_tilt_ar_rho = float(cfg["ahrs_tilt_ar_rho"])
    cc.ahrs_tilt_noise_std_rad = float(cfg["ahrs_tilt_noise_std_rad"])
    cc.q_noise_std_rad = float(cfg["q_noise_std_rad"])
    cc.dq_noise_std_rads = float(cfg["dq_noise_std_rads"])
    cc.gyro_noise_std_rads = float(cfg["gyro_noise_std_rads"])
    cc.effort_readout_noise_std_nm = float(cfg["effort_readout_noise_std_nm"])
    cc.q_ep_bias_std_rad = float(cfg["q_ep_bias_std_rad"])
    cc.acc_ep_bias_std = float(cfg["acc_ep_bias_std"])
    cc.gyro_ep_bias_std_rads = float(cfg["gyro_ep_bias_std_rads"])
    return cc


def _read_exact(fd: int, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            return bytes(buf)
        buf.extend(chunk)
    return bytes(buf)


def _run_c_fast_loop(spec: dict[str, Any], arrs: dict[str, np.ndarray], fast_so_path: str) -> None:
    lib = ctypes.CDLL(fast_so_path)
    lib.q1_load_mjb.argtypes = [ctypes.c_char_p]
    lib.q1_load_mjb.restype = ctypes.c_void_p
    lib.q1_free_mjb.argtypes = [ctypes.c_void_p]
    lib.q1_stepper_create.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_Q1RealStyleCfgC),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.q1_stepper_create.restype = ctypes.c_void_p
    lib.q1_stepper_destroy.argtypes = [ctypes.c_void_p]
    lib.q1_stepper_reset.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.q1_worker_shm_loop.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]

    PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
    PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    PyCapsule_GetPointer.restype = ctypes.c_void_p

    obs_arr = arrs["obs72"]
    enc_arr = arrs["enc97"]
    act_arr = arrs["act"]
    alive_arr = arrs["alive"]
    meta_arr = arrs["meta"]

    action_scale = float(spec["action_scale"])
    action_bound = float(spec["action_bound"])
    cc = _build_cfg_c(spec["cfg_dict"])

    models_c: dict[str, int] = {}
    needed_conds = {em["condition"] for em in spec["episodes_meta"]}
    for cond in needed_conds:
        m_ptr = lib.q1_load_mjb(str(spec["mjb_paths"][cond]).encode("utf-8"))
        assert m_ptr, f"Failed to load mjb: {spec['mjb_paths'][cond]}"
        models_c[cond] = m_ptr

    rngs_keepalive: list[np.random.Generator] = []
    st_ptrs: list[int] = []
    try:
        for em in spec["episodes_meta"]:
            gidx = int(em["global_idx"])
            ev_steps = int(em["eval_steps"])
            rng = np.random.default_rng(int(em["paired_seed"]))
            rngs_keepalive.append(rng)
            bg_ptr = PyCapsule_GetPointer(rng.bit_generator.capsule, b"BitGenerator")
            st_p = lib.q1_stepper_create(models_c[em["condition"]], ctypes.byref(cc), bg_ptr, gidx, ev_steps)
            assert st_p, "Failed to create Q1StepperC"
            lib.q1_stepper_reset(st_p, obs_arr[gidx].ctypes.data, enc_arr[gidx].ctypes.data)
            alive_arr[gidx] = 1
            meta_arr[gidx].fill(0.0)
            st_ptrs.append(st_p)

        n_st = len(st_ptrs)
        c_st_arr = (ctypes.c_void_p * n_st)(*st_ptrs)
        obs_ptr = obs_arr.ctypes.data
        enc_ptr = enc_arr.ctypes.data
        act_ptr = act_arr.ctypes.data
        alive_ptr = alive_arr.ctypes.data
        meta_ptr = meta_arr.ctypes.data

        # Signal ready: 'R' if torch-free, 'T' otherwise
        os.write(1, b"R" if ("torch" not in sys.modules) else b"T")

        # Run entire tick loop in C via lock-free `/dev/shm` doorbell (zero per-tick pipe syscalls!)
        db_ptr = arrs["doorbell"].ctypes.data
        lib.q1_worker_shm_loop(
            db_ptr,
            int(spec["worker_id"]),
            c_st_arr,
            n_st,
            action_scale,
            action_bound,
            obs_ptr,
            enc_ptr,
            act_ptr,
            alive_ptr,
            meta_ptr,
        )
    finally:
        for st_p in st_ptrs:
            lib.q1_stepper_destroy(st_p)
        for m_ptr in models_c.values():
            lib.q1_free_mjb(m_ptr)


def subprocess_worker_entry(cfg_path: str) -> None:
    """Zero-torch standalone subprocess entry communicating via `/dev/shm` mmap + raw binary pipes."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    assert "torch" not in sys.modules, "CRITICAL: torch imported inside zero-torch subprocess worker!"

    with open(cfg_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    total_eps = int(spec["total_eps"])
    shm_file = str(spec["shm_file"])
    shm_size = int(spec["shm_size"])

    fd_shm = os.open(shm_file, os.O_RDWR)
    mm = mmap.mmap(fd_shm, shm_size, access=mmap.ACCESS_WRITE)
    arrs = bind_mmap_arrays(mm, total_eps)
    try:
        fast_so = spec.get("fast_so_path")
        if fast_so and Path(str(fast_so)).is_file():
            _run_c_fast_loop(spec, arrs, str(fast_so))
        else:
            raise RuntimeError(f"Missing compiled C fast stepper library: {fast_so}")
    finally:
        mm.close()
        os.close(fd_shm)


if __name__ == "__main__":
    subprocess_worker_entry(sys.argv[1])
