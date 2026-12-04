"""P5 Throughput & VRAM benchmark on RTX 4090 D across num_envs scales."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

OUT_DIR = Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_bench")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_one(num_envs: int, amp_enabled: bool) -> dict:
    code = f"""
import json, time, torch
from pathlib import Path
from q1_supermimic.algo.q1_runner import Q1SuperMimicRunner, Q1TrainCfg

cfg = Q1TrainCfg(
    output_root="/root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_bench",
    run_name="tmp_e{num_envs}_amp{int(amp_enabled)}",
    max_iterations=80,
    warmup_collect_steps=20,
    wm_pretrain_iters=0,
    log_interval=80,
    eval_interval=999999,
    save_interval=999999,
    save_replay=False,
)
cfg.env.num_envs = {num_envs}
cfg.buffer_size = 256
cfg.amp.enabled = {amp_enabled}
cfg.wm.batch_size = 2048
cfg.wm.num_batches = 6
cfg.policy.batch_size = 2048
cfg.policy.num_batches = 1

torch.cuda.reset_peak_memory_stats()
runner = Q1SuperMimicRunner(cfg)
obs = runner.env.reset()
runner._seed_sim_history(obs["actor"])
for _ in range(20):
    runner.collect_step(add_exploration=True)

# Warm up CUDA graphs (6 iters)
for i in range(6):
    runner.iteration += 1
    runner.collect_step(add_exploration=True)
    runner.update_step(train_policy=True)

torch.cuda.synchronize()
t0 = time.time()
n_iters = 50
start_steps = runner.total_env_steps
start_wm = runner.total_wm_updates
start_pol = runner.total_policy_updates
for i in range(n_iters):
    runner.iteration += 1
    runner.collect_step(add_exploration=True)
    runner.update_step(train_policy=True)
torch.cuda.synchronize()
dt = time.time() - t0
peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
res = {{
    "num_envs": {num_envs},
    "amp_enabled": {amp_enabled},
    "n_iters": n_iters,
    "wall_s": round(dt, 3),
    "ms_per_iter": round(1000.0 * dt / n_iters, 2),
    "transitions_per_s": round((runner.total_env_steps - start_steps) / dt, 1),
    "wm_updates_per_s": round((runner.total_wm_updates - start_wm) / dt, 2),
    "policy_updates_per_s": round((runner.total_policy_updates - start_pol) / dt, 2),
    "peak_vram_mib": round(peak_vram_mib, 1),
    "wm_graph": bool(runner.wm_learner.graph_captured),
    "pol_graph": bool(runner.policy_learner.graph_captured),
}}
print("BENCH_JSON:" + json.dumps(res), flush=True)
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("BENCH_JSON:"):
            return json.loads(line[len("BENCH_JSON:"):])
    raise RuntimeError(f"Bench failed (num_envs={num_envs}, amp={amp_enabled}):\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}")


def main() -> None:
    results = []
    configs = [
        (512, False),
        (1024, False),
        (2048, False),
        (4096, False),
        (2048, True),
        (4096, True),
    ]
    for ne, amp in configs:
        print(f"Benchmarking num_envs={ne}, amp={amp} ...", flush=True)
        r = run_one(ne, amp)
        results.append(r)
        print(
            f"  num_envs={ne:4d} amp={str(amp):5s} | {r['transitions_per_s']:8.1f} trans/s | "
            f"WM={r['wm_updates_per_s']:6.1f} upd/s | Pol={r['policy_updates_per_s']:6.1f} upd/s | "
            f"{r['ms_per_iter']:6.1f} ms/it | VRAM={r['peak_vram_mib']:7.1f} MiB | "
            f"graphs=({r['wm_graph']}/{r['pol_graph']})",
            flush=True,
        )
    out_path = OUT_DIR / "throughput_benchmark.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved benchmark to {out_path}", flush=True)


if __name__ == "__main__":
    main()
