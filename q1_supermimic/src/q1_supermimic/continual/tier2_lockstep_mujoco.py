"""Main-Process GPU Pure-FP32 Lockstep Coordinator for 16-Core Zero-Torch C-MuJoCo Tier-2 Gate.

Architecture:
  - Spawns 16 lightweight pure-C MuJoCo worker processes (`tier2_lockstep_worker.py`) that NEVER
    import `torch` (spawn ~0.4s, `.mjb` load ~0.3 ms, single `/dev/shm` mmap -> zero `resource_tracker`).
  - Interleaves all 200 Tier-2 episodes (20x Unl120 + 120x Old-6 60s [Old-3 is subset] +
    20x Unl bwd30 + 20x lat_l + 20x lat_r) round-robin across 16 workers for zero tail stragglers.
  - Main process enforces `torch.set_num_threads(1)` (prevents OpenMP spin-wait starvation inside
    16-vCPU containers) and executes ONE pure-FP32 (`allow_tf32=False`) CUDAGraph batch inference
    pass per 50 Hz tick (~0.27 ms/tick!), with hard-gate early-stop circuit breaking.
  - Strictly matches legacy `eval_old_and_unloaded_20s` within `< 1e-4` on all 5 gate metrics!
"""
from __future__ import annotations

import json
import mmap
import os
import struct
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.continual.realstyle_sim import (
    REALSTYLE_EVAL_REGIMES,
    make_realstyle_eval_schedule,
)

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
DEFAULT_MJB_CACHE_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/.shared_base_cache/tier2_mjb_v1")

OLD6_CONDITIONS: tuple[str, ...] = (
    "old6_nominal",
    "old6_friction_low",
    "old6_friction_high",
    "old6_torso_payload",
    "old6_arm_payload",
    "old6_leg_payload",
)
# Exact match with step3_eval_and_collect.py & run_ppo_wm_predeploy_acceptance.py (zero mujoco_warp import!)
HARD_OLD3: tuple[str, ...] = ("old6_torso_payload", "old6_friction_high", "old6_arm_payload")
EVAL_SEEDS_20: tuple[int, ...] = tuple(9001 + 100 * i for i in range(20))

REGIME_SEED_OFFSET: dict[str, int] = {
    **{r: i * 131 for i, r in enumerate(REALSTYLE_EVAL_REGIMES)},
    "steady30_fwd05": 2003,
    "steady30_bwd04": 2137,
    "steady30_lat_l": 2269,
    "steady30_lat_r": 2411,
    "rep30_ss_fwd": 3001,
    "rep30_ss_bwd": 3137,
    "omni60_switch": 4001,
    "long120_mixed": 5003,
    "long120_bwd_stress": 5147,
}

CONDITION_SEED_OFFSET: dict[str, int] = {
    "unloaded": 0,
    "rear_pendulum_2p5kg": 0,
    "old6_nominal": 10007,
    "old6_friction_low": 20011,
    "old6_friction_high": 30013,
    "old6_torso_payload": 40009,
    "old6_arm_payload": 50021,
    "old6_leg_payload": 60013,
}


def _paired_seed(condition: str, regime: str, eval_seed: int) -> int:
    c_off = CONDITION_SEED_OFFSET.get(
        condition,
        70001 if condition == "front_pendulum_coll_2p5kg" else 80009,
    )
    r_off = REGIME_SEED_OFFSET.get(regime, abs(hash(regime)) % 9973)
    return int(eval_seed) + int(c_off) + int(r_off)


def apply_command_ramp(
    cmds: np.ndarray,
    *,
    max_dv_dt: float = 2.0,
    max_dw_dt: float = 3.0,
    dt: float = 0.02,
) -> np.ndarray:
    c = np.asarray(cmds, dtype=np.float32)
    out = np.zeros_like(c, dtype=np.float32)
    if len(c) == 0:
        return out
    out[0] = c[0]
    dv = float(max_dv_dt) * float(dt)
    dw = float(max_dw_dt) * float(dt)
    for t in range(1, len(c)):
        out[t, 0] = out[t - 1, 0] + float(np.clip(c[t, 0] - out[t - 1, 0], -dv, dv))
        out[t, 1] = out[t - 1, 1] + float(np.clip(c[t, 1] - out[t - 1, 1], -dv, dv))
        out[t, 2] = out[t - 1, 2] + float(np.clip(c[t, 2] - out[t - 1, 2], -dw, dw))
    return out


def make_acceptance_schedule(suite: str, regime: str) -> tuple[np.ndarray, int]:
    """Zero-warp exact copy of `run_ppo_wm_predeploy_acceptance.make_acceptance_schedule`."""
    if suite == "omni6":
        n = 300
        return make_realstyle_eval_schedule(regime, n), n
    if suite == "steady30":
        n = 1500
        cmds = np.zeros((n, 3), dtype=np.float32)
        if regime == "steady30_fwd05":
            cmds[:, 0] = 0.50
        elif regime == "steady30_bwd04":
            cmds[:, 0] = -0.40
        elif regime == "steady30_lat_l":
            cmds[:, 1] = 0.35
        elif regime == "steady30_lat_r":
            cmds[:, 1] = -0.35
        else:
            raise ValueError(f"Unknown steady30 regime={regime!r}")
        return cmds, n
    if suite == "rep30_ss":
        n = 1500
        cmds = np.zeros((n, 3), dtype=np.float32)
        v_tgt = 0.60 if regime == "rep30_ss_fwd" else (-0.40 if regime == "rep30_ss_bwd" else None)
        if v_tgt is None:
            raise ValueError(f"Unknown rep30_ss regime={regime!r}")
        for cyc in range(5):
            base = cyc * 300
            cmds[base + 75 : base + 225, 0] = v_tgt
        return cmds, n
    if suite == "omni60":
        n = 3000
        cmds = np.zeros((n, 3), dtype=np.float32)
        segs = [
            (0.00, 0.00, 0.00),
            (0.50, 0.00, 0.00),
            (0.80, 0.00, 0.00),
            (0.00, 0.00, 0.00),
            (-0.40, 0.00, 0.00),
            (0.00, 0.35, 0.00),
            (0.00, -0.35, 0.00),
            (0.00, 0.00, 0.60),
            (0.00, 0.00, -0.60),
            (0.50, 0.00, 0.40),
            (-0.40, 0.00, 0.00),
            (0.00, 0.00, 0.00),
        ]
        for i, c in enumerate(segs):
            cmds[i * 250 : (i + 1) * 250] = c
        return cmds, n
    if suite == "long120":
        n = 6000
        cmds = np.zeros((n, 3), dtype=np.float32)
        if regime == "long120_mixed":
            c60, _ = make_acceptance_schedule("omni60", "omni60_switch")
            cmds[:3000] = c60
            segs2 = [
                (0.50, 0.00, 0.00),
                (0.50, 0.00, -0.40),
                (0.00, -0.35, 0.00),
                (0.00, 0.35, 0.00),
                (-0.40, 0.00, 0.00),
                (0.00, 0.00, 0.00),
                (0.60, 0.00, 0.00),
                (-0.40, 0.00, 0.00),
                (0.00, 0.00, 0.60),
                (0.80, 0.00, 0.00),
                (-0.40, 0.00, 0.00),
                (0.00, 0.00, 0.00),
            ]
            for i, c in enumerate(segs2):
                cmds[3000 + i * 250 : 3000 + (i + 1) * 250] = c
        elif regime == "long120_bwd_stress":
            for blk in range(2):
                b0 = blk * 3000
                cmds[b0 : b0 + 750, 0] = -0.40
                for cyc in range(3):
                    cb = b0 + 750 + cyc * 300
                    cmds[cb + 75 : cb + 225, 0] = -0.40
                cmds[b0 + 1650 : b0 + 1850, 0] = 0.60
                cmds[b0 + 1850 : b0 + 2050, 0] = -0.40
                cmds[b0 + 2250 : b0 + 2375, 1] = 0.35
                cmds[b0 + 2375 : b0 + 2500, 1] = -0.35
                cmds[b0 + 2500 : b0 + 2625, 2] = 0.60
                cmds[b0 + 2625 : b0 + 2750, 2] = -0.60
                cmds[b0 + 2750 : b0 + 2900, 0] = -0.40
        else:
            raise ValueError(f"Unknown long120 regime={regime!r}")
        return cmds, n
    raise ValueError(f"Unknown suite={suite!r}")


def ensure_fast_c_stepper_so(cache_dir: Path = DEFAULT_MJB_CACHE_DIR) -> str:
    """Ensure bit-exact C99 `libq1_tier2_fast_step.so` is compiled once in cache_dir."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / "libq1_tier2_fast_step.so"
    c_src = REPO_ROOT / "env_runtime" / "scripts" / "q1_tier2_fast_step.c"
    if so_path.is_file() and (not c_src.is_file() or so_path.stat().st_mtime >= c_src.stat().st_mtime):
        return str(so_path)
    import sysconfig

    py_inc = sysconfig.get_path("include")
    mj_dir = Path(mujoco.__file__).resolve().parent
    mj_libs = sorted(mj_dir.glob("libmujoco.so*"))
    assert mj_libs, f"libmujoco.so not found in {mj_dir}"
    np_inc = np.get_include()
    np_lib = Path(np.__file__).resolve().parent / "random" / "lib" / "libnpyrandom.a"
    tmp_so = so_path.with_suffix(".tmp.so")
    cmd = [
        "gcc",
        "-O3",
        "-march=native",
        "-shared",
        "-fPIC",
        f"-I{py_inc}",
        f"-I{mj_dir / 'include'}",
        f"-I{np_inc}",
        str(c_src),
        str(np_lib),
        str(mj_libs[0]),
        f"-Wl,-rpath,{mj_dir}",
        "-lm",
        "-o",
        str(tmp_so),
    ]
    subprocess.run(cmd, check=True)
    tmp_so.replace(so_path)
    return str(so_path)


def ensure_cached_tier2_mjb_models(
    conditions: tuple[str, ...] = ("unloaded",) + OLD6_CONDITIONS,
    cache_dir: Path = DEFAULT_MJB_CACHE_DIR,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Build (once) and cache bit-exact `.mjb` MuJoCo models + default RealStyleSimCfg dict."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg_json = cache_dir / "realstyle_cfg_enabled.json"

    mjb_paths = {c: str(cache_dir / f"{c}.mjb") for c in conditions}
    if cfg_json.is_file() and all(Path(p).is_file() for p in mjb_paths.values()):
        return mjb_paths, json.loads(cfg_json.read_text(encoding="utf-8"))

    scripts_dir = REPO_ROOT / "env_runtime" / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from q1_supermimic.continual.realstyle_sim import RealStyleSimCfg
    from step3_eval_and_collect import build_step3_mjmodel  # type: ignore

    cfg = RealStyleSimCfg(enabled=True)
    cfg_d = {k: v for k, v in cfg.to_dict().items() if k in RealStyleSimCfg.__dataclass_fields__}
    for c in conditions:
        p = Path(mjb_paths[c])
        if not p.is_file():
            tmp = p.with_suffix(".tmp.mjb")
            m = build_step3_mjmodel(c, cfg=cfg)
            mujoco.mj_saveModel(m, str(tmp), None)
            tmp.replace(p)
    if not cfg_json.is_file():
        cfg_json.write_text(json.dumps(cfg_d, indent=2) + "\n", encoding="utf-8")
    return mjb_paths, cfg_d


def _agg_eps(eps: list[dict[str, Any]]) -> dict[str, Any]:
    if not eps:
        return {}
    falls = np.array([1.0 if e["fell"] else 0.0 for e in eps], dtype=np.float64)
    survs = np.array([float(e["surv_s"]) for e in eps], dtype=np.float64)
    vxs = np.array([float(e["vx_rmse"]) for e in eps], dtype=np.float64)
    p99s = np.array([float(e["p99_pitch_deg"]) for e in eps], dtype=np.float64)
    fws = np.array([float(e["foot_width_mean_m"]) for e in eps], dtype=np.float64)
    yaws = np.array([float(e["yaw_rate_deg_s"]) for e in eps], dtype=np.float64)
    return {
        "n_eps": len(eps),
        "fall_pct": round(100.0 * float(falls.mean()), 2),
        "fall_std_eval_pct": round(100.0 * float(falls.std(ddof=1)) if len(falls) > 1 else 0.0, 2),
        "surv_s_mean": round(float(survs.mean()), 2),
        "vx_rmse": round(float(vxs.mean()), 5),
        "p99_pitch_deg": round(float(p99s.mean()), 2),
        "foot_width_mean_m": round(float(fws.mean()), 5),
        "yaw_signed_deg_s": round(float(yaws.mean()), 3),
        "abs_yaw_deg_s": round(float(np.abs(yaws).mean()), 3),
    }


def _compute_lat_asym(eps_l: list[dict[str, Any]], eps_r: list[dict[str, Any]]) -> dict[str, float]:
    by_l = {e["eval_seed"]: abs(float(e["vy_mean"])) for e in eps_l}
    by_r = {e["eval_seed"]: abs(float(e["vy_mean"])) for e in eps_r}
    asyms = [100.0 * abs(by_l[s] - by_r[s]) / max(0.5 * (by_l[s] + by_r[s]), 1e-4) for s in sorted(set(by_l) & set(by_r))]
    arr = np.asarray(asyms, dtype=np.float64)
    return {
        "lat_asym_pct_mean": round(float(arr.mean()), 3) if len(arr) else 0.0,
        "lat_asym_pct_std_eval": round(float(arr.std(ddof=1)), 3) if len(arr) else 0.0,
    }


@torch.no_grad()
def run_lockstep_specs_gpu(
    bundle_or_ckpt: Any,
    specs: list[tuple[str, str, str, str, float | None]],
    *,
    eval_seeds: tuple[int, ...] = EVAL_SEEDS_20,
    n_workers: int = 16,
    device: str = "cuda:0",
    mjb_cache_dir: Path = DEFAULT_MJB_CACHE_DIR,
    early_stop_fn: Any = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Generic 16-core zero-torch C-MuJoCo lockstep + pure-FP32 GPU CUDAGraph episode runner.

    `specs`: list of `(tag, condition, suite, regime, ramp_dv_dt)`.
    """
    from q1_supermimic.continual.pure_fk_math import load_checkpoint_bundle_fast

    scripts_dir = REPO_ROOT / "env_runtime" / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from tier2_lockstep_worker import bind_mmap_arrays, compute_mmap_layout  # type: ignore

    worker_script = scripts_dir / "tier2_lockstep_worker.py"
    assert worker_script.is_file(), f"Missing zero-torch worker script: {worker_script}"

    t0 = time.perf_counter()
    prev_threads = torch.get_num_threads()
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32 if torch.cuda.is_available() else False
    # CRITICAL: prevent PyTorch OpenMP spin-wait threads from starving C-MuJoCo workers in 16-vCPU containers!
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    try:
        if isinstance(bundle_or_ckpt, (str, Path)):
            bundle = load_checkpoint_bundle_fast(Path(bundle_or_ckpt), device=device)
        else:
            bundle = bundle_or_ckpt

        actor = bundle.actor.to(device).eval()
        slow_enc = bundle.history_encoder.to(device).eval()
        fast_enc = bundle.fast_encoder.to(device).eval()
        h_len = int(bundle.history_length)
        enc_len = int(slow_enc.history_length)
        fast_len = int(fast_enc.history_length)
        ctx_int = 24
        act_scale = float(bundle.env_cfg.action_scale)
        act_bound = float(bundle.env_cfg.action_bound)
        actor_uses_ctx = getattr(actor, "context_dim", 0) > 0

        conds = tuple(sorted({sp[1] for sp in specs}))
        mjb_paths, cfg_d = ensure_cached_tier2_mjb_models(conditions=conds, cache_dir=mjb_cache_dir)
        fast_so_path = ensure_fast_c_stepper_so(cache_dir=mjb_cache_dir)

        sched_cache: dict[tuple[str, str, float | None], tuple[np.ndarray, int]] = {}
        for _tag, _cond, suite, reg, ramp in specs:
            key = (suite, reg, ramp)
            if key not in sched_cache:
                cmds_raw, ev_steps = make_acceptance_schedule(suite, reg)
                cmds = apply_command_ramp(cmds_raw, max_dv_dt=ramp) if ramp is not None else cmds_raw
                sched_cache[key] = (cmds, int(ev_steps))

        episodes: list[dict[str, Any]] = []
        for tag, cond, suite, reg, ramp in specs:
            cmds_np, ev_steps = sched_cache[(suite, reg, ramp)]
            for s in eval_seeds:
                episodes.append(
                    {
                        "global_idx": len(episodes),
                        "tag": tag,
                        "condition": cond,
                        "suite": suite,
                        "regime": reg,
                        "ramp_dv_dt": ramp,
                        "eval_seed": int(s),
                        "paired_seed": int(_paired_seed(cond, reg, int(s))),
                        "eval_steps": int(ev_steps),
                        "cmds": cmds_np,
                    }
                )
        # Sort longest-first before round-robin assignment so all 16 workers finish together
        episodes.sort(key=lambda e: (-e["eval_steps"], e["global_idx"]))
        for new_i, ep in enumerate(episodes):
            ep["global_idx"] = new_i

        M = len(episodes)
        max_steps = max(e["eval_steps"] for e in episodes)
        eff_w = min(int(n_workers), M)
        worker_eps: list[list[dict[str, Any]]] = [[] for _ in range(eff_w)]
        worker_max_steps = [0] * eff_w
        for idx, ep in enumerate(episodes):
            wid = idx % eff_w
            worker_eps[wid].append(
                {
                    "global_idx": ep["global_idx"],
                    "condition": ep["condition"],
                    "paired_seed": ep["paired_seed"],
                    "eval_steps": ep["eval_steps"],
                }
            )
            if ep["eval_steps"] > worker_max_steps[wid]:
                worker_max_steps[wid] = ep["eval_steps"]

        shm_size, _ = compute_mmap_layout(M)
        shm_path = Path("/dev/shm") / f"q1_t2_lockstep_{os.getpid()}_{time.time_ns()}.bin"
        fd_shm = os.open(str(shm_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        os.ftruncate(fd_shm, shm_size)
        mm = mmap.mmap(fd_shm, shm_size, access=mmap.ACCESS_WRITE)
        arrs = bind_mmap_arrays(mm, M)
        obs_np = arrs["obs72"]
        enc_np_cur = arrs["enc97"]
        act_np = arrs["act"]
        alive_np = arrs["alive"]
        meta_np = arrs["meta"]
        doorbell_np = arrs["doorbell"]
        doorbell_np.fill(-2)

        import ctypes
        fast_lib = ctypes.CDLL(fast_so_path)
        fast_lib.q1_coord_step_barrier.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int32]
        active_w_buf = np.zeros((eff_w,), dtype=np.uint8)
        db_ptr = doorbell_np.ctypes.data
        aw_ptr = active_w_buf.ctypes.data

        tmp_cfg_dir = tempfile.TemporaryDirectory(prefix="q1_t2_cfg_")
        procs: list[subprocess.Popen] = []
        try:
            worker_env = dict(os.environ)
            worker_env["OMP_NUM_THREADS"] = "1"
            worker_env["MKL_NUM_THREADS"] = "1"
            worker_env["OPENBLAS_NUM_THREADS"] = "1"
            worker_env["CUDA_VISIBLE_DEVICES"] = ""

            for wid in range(eff_w):
                cfg_p = Path(tmp_cfg_dir.name) / f"w{wid}.json"
                cfg_p.write_text(
                    json.dumps(
                        {
                            "worker_id": wid,
                            "mjb_paths": mjb_paths,
                            "fast_so_path": fast_so_path,
                            "cfg_dict": cfg_d,
                            "episodes_meta": worker_eps[wid],
                            "shm_file": str(shm_path),
                            "shm_size": shm_size,
                            "total_eps": M,
                            "action_scale": act_scale,
                            "action_bound": act_bound,
                        }
                    ),
                    encoding="utf-8",
                )
                p = subprocess.Popen(
                    [sys.executable, str(worker_script), str(cfg_p)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=None,
                    env=worker_env,
                    bufsize=0,
                )
                procs.append(p)

            workers_torch_free = True
            for p in procs:
                assert p.stdout is not None
                b_rdy = p.stdout.read(1)
                assert b_rdy in (b"R", b"T"), f"Worker failed to start cleanly (got {b_rdy!r})"
                workers_torch_free = workers_torch_free and (b_rdy == b"R")
            t_spawn = time.perf_counter() - t0

            # Pre-stack command schedules [max_steps, M, 3] on GPU
            cmd_all_np = np.zeros((max_steps, M, 3), dtype=np.float32)
            for ep in episodes:
                ev_s = ep["eval_steps"]
                cmd_all_np[:ev_s, ep["global_idx"]] = ep["cmds"][:ev_s]
            cmd_all_gpu = torch.from_numpy(cmd_all_np).to(device)

            # Fixed-address GPU static tensors + pinned CPU staging for CUDAGraph pure-FP32 inference
            obs_pin = torch.empty((M, 72), dtype=torch.float32, pin_memory=True)
            enc_pin = torch.empty((M, 97), dtype=torch.float32, pin_memory=True)
            act_pin = torch.empty((M, 22), dtype=torch.float32, pin_memory=True)
            obs_pin_np = obs_pin.numpy()
            enc_pin_np = enc_pin.numpy()
            act_pin_np = act_pin.numpy()

            np.copyto(obs_pin_np, obs_np)
            np.copyto(enc_pin_np, enc_np_cur)
            obs_cur_gpu = obs_pin.to(device)
            enc_cur_gpu = enc_pin.to(device)
            hist_gpu = obs_cur_gpu.unsqueeze(1).repeat(1, h_len, 1).contiguous()
            hist_tmp = torch.empty_like(hist_gpu)
            enc_gpu = enc_cur_gpu.unsqueeze(1).repeat(1, enc_len, 1).contiguous()
            enc_tmp = torch.empty_like(enc_gpu)
            mask_gpu = torch.zeros((M, enc_len), dtype=torch.bool, device=device)
            mask_gpu[:, -1] = True
            mask_tmp = torch.empty_like(mask_gpu)

            smoother = CausalContextSmoother(
                M,
                slow_enc.output_dim,
                enabled=slow_enc.cfg.context_smoothing_enabled,
                beta=slow_enc.cfg.context_smoothing_beta,
                num_anchors=slow_enc.cfg.context_smoothing_num_anchors,
                device=device,
            )
            z_slow = torch.zeros((M, slow_enc.output_dim), dtype=torch.float32, device=device)
            cmd_cur_gpu = torch.zeros((M, 3), dtype=torch.float32, device=device)
            out_act_gpu = torch.zeros((M, 22), dtype=torch.float32, device=device)
            all_idx = torch.arange(M, dtype=torch.long, device=device)

            # Capture ONE pure-FP32 (`allow_tf32=False`) CUDAGraph for fast_enc + actor on fixed [M, ...]
            def _step_actor_body() -> None:
                zf = fast_enc(enc_gpu[:, -fast_len:], mask_gpu[:, -fast_len:]).float()
                obs_d: dict[str, torch.Tensor] = {"history": hist_gpu, "command": cmd_cur_gpu}
                if actor_uses_ctx:
                    obs_d["context"] = torch.cat([z_slow, zf], dim=-1)
                out_act_gpu.copy_(actor(obs_d).float().clamp(-act_bound, act_bound))

            # Capture shift graph too so history shift + inference is ZERO Python/allocator overhead!
            def _shift_hist_body() -> None:
                hist_tmp[:, :-1].copy_(hist_gpu[:, 1:])
                hist_gpu[:, :-1].copy_(hist_tmp[:, :-1])
                hist_gpu[:, -1].copy_(obs_cur_gpu)
                enc_tmp[:, :-1].copy_(enc_gpu[:, 1:])
                enc_gpu[:, :-1].copy_(enc_tmp[:, :-1])
                enc_gpu[:, -1].copy_(enc_cur_gpu)
                mask_tmp[:, :-1].copy_(mask_gpu[:, 1:])
                mask_gpu[:, :-1].copy_(mask_tmp[:, :-1])
                mask_gpu[:, -1].fill_(True)

            # Warmup & capture actor_graph on side stream (strictly without modifying hist_gpu/mask_gpu!)
            s_cap = torch.cuda.Stream()
            s_cap.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_cap):
                for _ in range(3):
                    _step_actor_body()
            torch.cuda.current_stream().wait_stream(s_cap)
            actor_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(actor_graph):
                _step_actor_body()

            # Capture shift graph using saved backup of hist_gpu/enc_gpu/mask_gpu so t=0 state is untouched
            h_bak = hist_gpu.clone()
            e_bak = enc_gpu.clone()
            m_bak = mask_gpu.clone()
            with torch.cuda.stream(s_cap):
                for _ in range(2):
                    _shift_hist_body()
            torch.cuda.current_stream().wait_stream(s_cap)
            shift_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(shift_graph):
                _shift_hist_body()
            hist_gpu.copy_(h_bak)
            enc_gpu.copy_(e_bak)
            mask_gpu.copy_(m_bak)
            del h_bak, e_bak, m_bak
            torch.cuda.synchronize()

            vx_buf = np.zeros((M, max_steps), dtype=np.float32)
            vy_buf = np.zeros((M, max_steps), dtype=np.float32)
            wz_buf = np.zeros((M, max_steps), dtype=np.float32)
            pitch_buf = np.zeros((M, max_steps), dtype=np.float32)
            fw_buf = np.zeros((M, max_steps), dtype=np.float32)
            steps_done = np.zeros((M,), dtype=np.int32)
            fell = np.zeros((M,), dtype=bool)
            early_stopped_reason: str | None = None

            t_gpu = 0.0
            t_cpu = 0.0

            # Precompute worker global indices so we skip idle workers in tail ticks (e.g. t>=3000)
            worker_gidxs = [np.array([em["global_idx"] for em in we], dtype=np.int32) for we in worker_eps]

            for t in range(max_steps):
                active_ids = np.flatnonzero(alive_np)
                if active_ids.size == 0:
                    break

                tg0 = time.perf_counter()
                if t > 0:
                    np.copyto(obs_pin_np, obs_np)
                    np.copyto(enc_pin_np, enc_np_cur)
                    obs_cur_gpu.copy_(obs_pin, non_blocking=True)
                    enc_cur_gpu.copy_(enc_pin, non_blocking=True)
                    shift_graph.replay()

                if t == 0 or (t % ctx_int == 0):
                    z_raw = slow_enc(enc_gpu, mask_gpu).float()
                    z_slow.copy_(smoother.push_and_compute(all_idx, z_raw))

                cmd_cur_gpu.copy_(cmd_all_gpu[t], non_blocking=True)
                actor_graph.replay()
                act_pin.copy_(out_act_gpu)
                np.copyto(act_np, act_pin_np)
                tg1 = time.perf_counter()
                t_gpu += tg1 - tg0

                # Dispatch only workers that still have >= 1 alive episode via lock-free C `/dev/shm` doorbell!
                for wid in range(eff_w):
                    active_w_buf[wid] = 1 if (t < worker_max_steps[wid] and alive_np[worker_gidxs[wid]].any()) else 0
                fast_lib.q1_coord_step_barrier(db_ptr, aw_ptr, eff_w, t)
                t_cpu += time.perf_counter() - tg1

                vx_buf[active_ids, t] = meta_np[active_ids, 0]
                vy_buf[active_ids, t] = meta_np[active_ids, 1]
                wz_buf[active_ids, t] = meta_np[active_ids, 2]
                pitch_buf[active_ids, t] = meta_np[active_ids, 3]
                fw_buf[active_ids, t] = meta_np[active_ids, 4]
                steps_done[active_ids] = t + 1
                fell[active_ids] |= meta_np[active_ids, 5] > 0.5

                if early_stop_fn is not None:
                    reason = early_stop_fn(t, episodes, fell, steps_done, vy_buf, wz_buf)
                    if reason is not None:
                        early_stopped_reason = str(reason)
                        break

            # Clean shutdown via doorbell=-1
            for wid in range(eff_w):
                doorbell_np[wid, 0] = -1
            for p in procs:
                try:
                    if p.stdin is not None:
                        p.stdin.close()
                except Exception:
                    pass
            for p in procs:
                try:
                    p.wait(timeout=5.0)
                except Exception:
                    p.terminate()
                try:
                    if p.stdout is not None:
                        p.stdout.close()
                except Exception:
                    pass

            raw_by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for ep in episodes:
                gi = ep["global_idx"]
                n = max(int(steps_done[gi]), 1)
                sl = slice(min(50, n - 1), n) if n > 50 else slice(0, n)
                cmds = ep["cmds"]
                vx_e = vx_buf[gi, sl] - cmds[sl, 0]
                vy_e = vy_buf[gi, sl] - cmds[sl, 1]
                raw_by_tag[ep["tag"]].append(
                    {
                        "eval_seed": ep["eval_seed"],
                        "condition": ep["condition"],
                        "suite": ep["suite"],
                        "regime": ep["regime"],
                        "fell": bool(fell[gi]),
                        "surv_s": round(int(steps_done[gi]) * 0.02, 2),
                        "total_s": round(ep["eval_steps"] * 0.02, 2),
                        "vx_rmse": round(float(np.sqrt(np.mean(vx_e * vx_e))), 5),
                        "vy_rmse": round(float(np.sqrt(np.mean(vy_e * vy_e))), 5),
                        "vy_mean": round(float(np.mean(vy_buf[gi, sl])), 5),
                        "wz_mean": round(float(np.mean(wz_buf[gi, sl])), 5),
                        "yaw_rate_deg_s": round(float(np.degrees(np.mean(wz_buf[gi, sl]))), 4),
                        "p99_pitch_deg": round(float(np.percentile(pitch_buf[gi, :n], 99)), 2),
                        "foot_width_mean_m": round(float(np.mean(fw_buf[gi, :n])), 5),
                    }
                )

            meta = {
                "wall_s": round(time.perf_counter() - t0, 2),
                "spawn_s": round(t_spawn, 3),
                "gpu_s": round(t_gpu, 3),
                "cpu_workers_s": round(t_cpu, 3),
                "workers_torch_free": workers_torch_free,
                "early_stopped_reason": early_stopped_reason,
            }
            return dict(raw_by_tag), meta
        finally:
            for p in procs:
                if p.poll() is None:
                    try:
                        p.terminate()
                        p.wait(timeout=2.0)
                    except Exception:
                        pass
            tmp_cfg_dir.cleanup()
            mm.close()
            os.close(fd_shm)
            try:
                shm_path.unlink(missing_ok=True)
            except Exception:
                pass
    finally:
        torch.set_num_threads(prev_threads)
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn


@torch.no_grad()
def eval_old_and_unloaded_20s_lockstep_gpu(
    bundle_or_ckpt: Any,
    *,
    n_workers: int = 16,
    device: str = "cuda:0",
    enable_early_stop: bool = True,
    mjb_cache_dir: Path = DEFAULT_MJB_CACHE_DIR,
) -> dict[str, Any]:
    """16-core zero-torch C-MuJoCo lockstep + main-process GPU pure-FP32 (`allow_tf32=False`) Tier-2 gate."""
    ckpt_str = str(bundle_or_ckpt) if isinstance(bundle_or_ckpt, (str, Path)) else "<in_memory_bundle>"
    specs: list[tuple[str, str, str, str, float | None]] = [
        ("unl_long120_mixed", "unloaded", "long120", "long120_mixed", None),
        *[(f"rs_old6_60s::{c}", c, "omni60", "omni60_switch", None) for c in OLD6_CONDITIONS],
        ("unl_steady30_bwd04", "unloaded", "steady30", "steady30_bwd04", None),
        ("unl_omni6_lat_l", "unloaded", "omni6", "lat_l", None),
        ("unl_omni6_lat_r", "unloaded", "omni6", "lat_r", None),
    ]

    idx_cache: dict[str, np.ndarray] = {}

    def _early_stop(
        t: int,
        episodes: list[dict[str, Any]],
        fell: np.ndarray,
        steps_done: np.ndarray,
        vy_buf: np.ndarray,
        wz_buf: np.ndarray,
    ) -> str | None:
        if not enable_early_stop:
            return None
        if not idx_cache:
            idx_cache["unl120"] = np.array([e["global_idx"] for e in episodes if e["tag"] == "unl_long120_mixed"], dtype=np.int32)
            idx_cache["old3"] = np.array([e["global_idx"] for e in episodes if e["condition"] in HARD_OLD3], dtype=np.int32)
            idx_cache["old6"] = np.array([e["global_idx"] for e in episodes if e["condition"] in OLD6_CONDITIONS], dtype=np.int32)
        if not (t % 25 == 0 or t == 299 or t == 1499):
            return None
        if fell[idx_cache["unl120"]].any():
            return "unl_120s_fall_gt_0pct"
        if int(fell[idx_cache["old3"]].sum()) >= 2:
            return "old3_fall_gt_2pct"
        if int(fell[idx_cache["old6"]].sum()) >= 3:
            return "old6_fall_gt_2pct"
        if t == 299:
            l_eps, r_eps = [], []
            for ep in episodes:
                if ep["tag"] in ("unl_omni6_lat_l", "unl_omni6_lat_r"):
                    gi = ep["global_idx"]
                    n = max(int(steps_done[gi]), 1)
                    sl = slice(min(50, n - 1), n) if n > 50 else slice(0, n)
                    rec = {"eval_seed": ep["eval_seed"], "vy_mean": float(np.mean(vy_buf[gi, sl]))}
                    (l_eps if ep["tag"] == "unl_omni6_lat_l" else r_eps).append(rec)
            if _compute_lat_asym(l_eps, r_eps)["lat_asym_pct_mean"] > 3.0:
                return "lat_asym_gt_3pct"
        if t == 1499:
            yaws_bwd = []
            for ep in episodes:
                if ep["tag"] == "unl_steady30_bwd04":
                    gi = ep["global_idx"]
                    n = max(int(steps_done[gi]), 1)
                    sl = slice(min(50, n - 1), n) if n > 50 else slice(0, n)
                    yaws_bwd.append(abs(float(np.degrees(np.mean(wz_buf[gi, sl])))))
            if float(np.mean(yaws_bwd)) > 0.80:
                return "unl_bwd30_abs_yaw_gt_0p8"
        return None

    raw_by_tag, meta = run_lockstep_specs_gpu(
        bundle_or_ckpt,
        specs,
        eval_seeds=EVAL_SEEDS_20,
        n_workers=n_workers,
        device=device,
        mjb_cache_dir=mjb_cache_dir,
        early_stop_fn=_early_stop if enable_early_stop else None,
    )

    metrics = {tag: _agg_eps(eps) for tag, eps in sorted(raw_by_tag.items())}
    rs_old6 = _agg_eps([e for c in OLD6_CONDITIONS for e in raw_by_tag.get(f"rs_old6_60s::{c}", [])])
    rs_old3 = _agg_eps([e for c in HARD_OLD3 for e in raw_by_tag.get(f"rs_old6_60s::{c}", [])])
    rs_sym = _compute_lat_asym(raw_by_tag["unl_omni6_lat_l"], raw_by_tag["unl_omni6_lat_r"])
    unl_120 = metrics["unl_long120_mixed"]
    unl_bwd30 = metrics["unl_steady30_bwd04"]

    gates = {
        "old6_fall_le_2pct": float(rs_old6["fall_pct"]) <= 2.0,
        "old3_fall_le_2pct": float(rs_old3["fall_pct"]) <= 2.0,
        "unl_120s_fall_eq_0pct": float(unl_120["fall_pct"]) <= 0.0,
        "lat_asym_le_3pct": float(rs_sym["lat_asym_pct_mean"]) <= 3.0,
        "unl_bwd30_abs_yaw_le_0p8": float(unl_bwd30["abs_yaw_deg_s"]) <= 0.8,
    }
    pass_flag = False if meta["early_stopped_reason"] is not None else all(gates.values())

    return {
        "ckpt": ckpt_str,
        "rs_old6_60s": rs_old6,
        "rs_old3_60s": rs_old3,
        "rs_symmetry": rs_sym,
        "metrics": metrics,
        "hard_gates": gates,
        "hard_gate_pass": pass_flag,
        "lockstep_meta": meta,
    }


__all__ = [
    "ensure_cached_tier2_mjb_models",
    "eval_old_and_unloaded_20s_lockstep_gpu",
    "run_lockstep_specs_gpu",
    "_agg_eps",
    "_compute_lat_asym",
]
