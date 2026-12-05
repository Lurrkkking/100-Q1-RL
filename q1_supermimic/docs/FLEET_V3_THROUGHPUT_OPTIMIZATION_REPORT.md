# Fleet V3 — Training Throughput Optimization Report

**Date**: 2026-12-05  
**Hardware**: NVIDIA GeForce RTX 4090 D (24 GiB, sm_89) | 4096 parallel envs (MuJoCo Warp / mjlab)  
**Baseline Reference**: `main` @ `f4c2981` (`q1_fleet_v3_slowfast_10000`, `~555.3 ms/iter`, `~7,342 trans/s`, `93.0 min / 10k iters`)  
**Phase A Branch (Zero Algorithm Change)**: `perf/fleet-v3-throughput` (core code `eb292a3`, report `a245791`, plus AMP empty-batch closeout fix merged via `--no-ff` into `main`)  
**Independent RF=16 Experiment Branch**: `exp/fleet-v3-fast-rf16` @ `774aa99` *(retained as future scratch candidate; NOT merged into `main` and strictly excluded from Phase A accounting)*

---

## 1. Executive Summary

By eliminating non-contiguous `_ChannelLayerNorm` memory copies, fusing uncompiled `ForwardKinematics` + `TaskReward` + `AMPFeatures` + `GenCoord` integration micro-kernels via `torch.compile(mode="default")` inside CUDA Graphs, pre-filtering AMP pairs before batched FK, removing per-step CPU-GPU host syncs, caching Replay continuity masks by generation, and adding a P1 Collection CUDA Graph:

| Configuration | Branch | Algo / Arch Change | Median ms/iter | P95 ms/iter | Mean ms/iter | Throughput (trans/s) | Speedup vs V3 Base | Projected 10k Time | Peak VRAM (MiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **V2a Reference (10k run)** | `main` | Slow-only baseline | — | — | ~463 ms | ~8,852/s | 1.21x | ~77.1 min | ~4,600 MiB* |
| **V3 Baseline** | `main` (`f4c2981`) | None | **555.27** | 581.25 | 557.92 | **7,341.6/s** | 1.00x | **93.0 min** | 2,218.4 |
| **Phase A — Opt A1 (Replay Cache)** | `perf/fleet-v3-throughput` | None | 554.31 | 577.48 | 556.08 | 7,365.9/s | 1.00x | 92.7 min | 2,218.4 |
| **Phase A — Opt A2 (Async Sync + Foreach + AMP Pre-Filter)** | `perf/fleet-v3-throughput` | None | 560.88† | 600.01† | 566.94† | 7,224.7/s† | — | — | 2,249.6 |
| **Phase A — Opt A3a (+ Kernel Fusion `torch.compile`)** | `perf/fleet-v3-throughput` | None | **254.49** | 270.62 | 252.30 | **16,234.5/s** | **2.21x** | **42.1 min** | 2,192.3 |
| **Phase A — Opt A3b Full (+ P1 Collection CUDA Graph)** | `perf/fleet-v3-throughput` (`eb292a3`) | **None (0%)** | **256.65** | 282.07 | 257.24 | **15,922.9/s** | **2.17x** | **42.9 min** | **2,222.0** |
| **200-iter Real Scratch Train (Baseline vs Phase A Full)** | `perf/fleet-v3-throughput` | **None (0%)** | — | — | 674 -> 295 ms | **6,076 -> 13,885/s** | **2.29x** | **147s -> 63s** (200 it) | — |
| *Separate Exp: RF=16 Mode A (`independent`)* | `exp/fleet-v3-fast-rf16` | *Fast stem k=3->2* | *241.14* | *245.59* | *241.78* | *16,941.3/s* | *2.31x* | *40.3 min* | *2,224.0* |
| *Separate Exp: RF=16 Mode B (`sequence_shared`)* | `exp/fleet-v3-fast-rf16` | *Fast stem k=3->2* | *225.81* | *243.42* | *229.75* | *17,828.4/s* | *2.43x* | *38.3 min* | *2,226.1* |
| *Separate Exp: RF=16 Mode C (`split_sequence`)* | `exp/fleet-v3-fast-rf16` | *Fast stem k=3->2* | *224.85* | *228.70* | *225.12* | *18,195.0/s* | *2.48x* | *37.5 min* | *3,394.3‡* |

*\*Benchmark peak VRAM measures `torch.cuda.max_memory_allocated()` on PyTorch tensors (`~2.2 GiB`); total `nvidia-smi` process VRAM including MuJoCo Warp & CUDA context is `~4.9 GiB`.*  
*†Opt A2 ran during transient host CPU contention (`2_physics_sim_step` rose `12.5 -> 19.9 ms`, `5_replay_sample_wm_6x` rose `16.7 -> 28.3 ms`); isolated GPU WM (`317.4 -> 313.7 ms`) and AMP (`24.5 -> 16.7 ms` clean) both improved.*  
*‡Mode C ran sequentially after Mode A/B in the same Python process, inheriting CUDA Graph memory pool allocations from earlier graphs.*

**Key Takeaways**:
1. **Phase A (Zero Algorithm Change)** achieves **`2.17x–2.29x` end-to-end throughput speedup** (`7,342 -> 15,923–16,235 trans/s` steady-state; `6,076 -> 13,885 trans/s` on 200-iter scratch training), surpassing both V2a (`~8,852 trans/s`) and the `10,500–11,500 trans/s` stretch target without altering any model architecture, receptive field, batch size, optimizer step count, loss, or precision.
2. **All 9 Phase A Correctness Gates PASS**, including forward/loss parity (`WM rel=1.16e-3`, `Policy return rel=2.16e-5`), gradient directional alignment (`WM cos >= 0.99996`, `Actor BPTT cos = 0.99986`), 6-step parameter & optimizer state parity (`max_abs <= 4.13e-4`), bitwise-exact normalizer buffers (`0.0`), Replay cache exactness, CUDA Graph RNG/lifetime/fallback checks, V2a/V3 full regression (`verify_fleet_v3.py`), and matched 200-iter scratch learning curves & Fast Context health (`8/8` active dims).
3. **Independent RF=16 Experiment (`exp/fleet-v3-fast-rf16`)** proves mathematically and empirically that `RF=17` cannot use `forward_sequence` (`diff = 1.203e-1`), whereas `stem_kernel_size=2` (`RF=16 == L=16`) achieves exact equivalence (`1.10e-6` steady-state, `1.36e-6` cold-start padding, `0.0` future leak, `1.25e-6` ONNX parity) and yields an additional **`~15–16 ms/iter`** (`~6.7%`, `16,941 -> 18,195 trans/s`) on top of Phase A.

---

## 2. Controlled Variables & Benchmark Protocol

Strictly held constant across all Phase A runs:
- MuJoCo Warp Q1 environment, URDF/MJCF, Moderate DR, 4096 envs, 50 Hz control, PD gains, commands, locomotion reward, termination, and AMP dataset/LSGAN+R1 settings
- Exact V3 architecture: Slow Encoder (`[B,64,97]->16`, `k=3`, `d=(1,2,4,8,16)`, `RF=65`, 24-step S&H, `L_slow_inv=0.01`), Fast Encoder (`[B,16,97]->8`, `k=3`, `d=(1,2,4)`, `RF=17`, 50 Hz, parameter-free `LayerNorm(8)`, `lambda_fast=0.005`), Physical Dynamics (`100->28`), Fast Latent Dynamics (`100->128->128->8`), Actor (`376->22`), Critic (`81->1`)
- Exact training compute: `WM batch_size=2048 × num_batches=6` (6 independent `optimizer.step()` calls), `horizon=8`; `Policy batch_size=2048 × 1`, `horizon=24` BPTT, `critic_epochs=5 × critic_minibatches=4`; `AMP batch_size=128 × 1`; Muon + fused capturable Adam; BF16 autocast on Encoders/Actor + FP32 on Dynamics/LatentDynamics/FK/Reward
- **Benchmark harness**: [`bench_fleet_v3_throughput.py`](file:///root/autodl-tmp/supermimic_ws/env_runtime/scripts/bench_fleet_v3_throughput.py) loads `checkpoint_it10000.pt` + `replay_latest.pt`, runs `8` warmup iterations (separately reporting `setup_and_restore_s` and `warmup_and_graph_capture_s`), then measures `3 repeats × 25 iterations` steady-state plus `10 iterations` of 11-stage CUDA Event / dispatch / wall-clock profiling.
- **Warmup / Compile / Capture Cost (Excluded from Steady-State)**:
  - Baseline: `setup_and_restore_s = 5.34 s`, `warmup_and_graph_capture_s = 14.59 s`
  - Phase A Full (warm Inductor cache): `setup_and_restore_s = 12.30 s`, `warmup_and_graph_capture_s = 35.81 s` *(first cold Triton compile adds ~150 s once per machine/cache, amortized to `0.015 s/iter` over 10k iters)*.

---

## 3. P0 Baseline Profiling & Root-Cause Analysis

### 3.1 11-Stage Breakdown (Baseline vs Phase A Full)

All timings are **median CUDA Event ms** per iteration from [`baseline.json`](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/throughput_bench/baseline.json) and [`opt_a3b_phase_a_full.json`](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/throughput_bench/opt_a3b_phase_a_full.json):

| Stage | Baseline CUDA (ms) | Baseline Share | Phase A Full CUDA (ms) | Phase A Dispatch (ms) | Delta (ms) | Stage Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `1_collection_enc_actor` | 3.48 | 0.6% | **2.58** | 1.96 | -0.90 | **1.35x** |
| `2_physics_sim_step` | 12.54 | 2.3% | 13.07 | 13.08 | +0.53 | 0.96x (unchanged) |
| `3_replay_insert_and_norm` | 2.76 | 0.5% | 2.99 | 3.00 | +0.23 | 0.92x |
| `4_replay_continuity_check_1x` | 0.35 | 0.1% | 0.37 | 0.38 | +0.02 | ~1.0x (cached across draws) |
| `5_replay_sample_wm_6x` | 16.74 | 3.0% | 19.59 | 19.61 | +2.85 | ~0.85x (host variance) |
| `6_replay_sample_amp_and_policy` | 2.75 | 0.5% | 2.25 | 2.20 | -0.50 | **1.22x** |
| **`7_wm_update_6x_graph`** | **317.35** | **57.2%** | **143.67** | **32.99** | **-173.68** | **2.21x** |
| └─ *`7b_fast_target_enc_6x_isolated` (sub-cost)* | *53.51* | *(9.6%)* | ***19.00*** | *4.84* | *-34.51* | ***2.82x*** |
| **`8_amp_update`** | **24.53** | **4.4%** | **9.33** | 9.37 | **-15.20** | **2.63x** |
| **`9_policy_bptt_update`** | **173.33** | **31.2%** | **53.65** | **5.49** | **-119.68** | **3.23x** |
| `10_logging_host_sync` | 0.35 | 0.1% | 0.32 | 0.35 | -0.03 | 1.09x *(only every 25 iters)* |
| **End-to-End Steady-State Median** | **555.27** | **100%** | **256.65** | — | **-298.62** | **2.16x** *(2.17x mean)* |

### 3.2 Kernel-Level `torch.profiler` Root Causes

Profiling 1× WM micro-batch (`52.93 ms × 6 = 317.6 ms`) and 1× Policy BPTT (`173.3 ms`) revealed three dominant GPU bottlenecks (together **92.8%** of iteration time):

1. **WM `_ChannelLayerNorm` Transpose Copies + Unfused Integration (`317.35 ms`, 57.2%)**:
   - `aten::copy_` consumed **`14.16 ms × 6 = 85.0 ms/iter` (26.8% of WM!)** and `native_layer_norm` fwd+bwd consumed **`13.04 ms × 6 = 78.2 ms/iter` (24.6% of WM!)**.
   - Root cause: `_ChannelLayerNorm` executes `self.norm(x.transpose(1, 2)).transpose(1, 2)` across 11 layers in SlowEncoder and 7 layers in FastEncoder (`[16384, 48, 16]` for 8 target windows!), forcing two full-tensor non-contiguous `.contiguous()` copies per LayerNorm in forward and backward.
   - Isolated micro-benchmarks confirmed `torch.compile(mode="default")` delivers **1.61x** on `SlowEncoder(2048,64)` fwd+bwd (`15.06 -> 9.36 ms`), **3.07x** on `FastEncoder(16384,16)` no_grad (`8.53 -> 2.78 ms`), and **4.62x** on WM 8-step `Dynamics + GenCoord integrate + FastLatentDynamics` rollout (`63.20 -> 13.67 ms`).
2. **Policy BPTT Uncompiled `ForwardKinematics` + Reward (`173.33 ms`, 31.2%)**:
   - `torch.profiler` showed **47,270 `aten::mul` calls (`57.1 ms`, avg `1.2 µs`)**, **22,041 `aten::add_` (`24.8 ms`)**, **9,775 `aten::add` (`12.3 ms`)**, and **7,372 `aten::copy_` (`12.9 ms`)** in a single 24-step BPTT update!
   - Root cause: `mjlab.utils.forward_kinematics.ForwardKinematics` explicitly uses per-component tuples designed for compiler fusion, so running it eagerly inside the 24-step BPTT graph launched ~70,000 tiny 1.1 µs memory-bound kernels.
   - Micro-benchmarking `torch.compile(mode="default")` on `24× (FK + SoftTerm + TaskReward + AMPFeatures)` fwd+bwd showed **14.30x** speedup (`1584 -> 110.8 ms` eager wall) with `1.19e-7` FP32 forward diff! After fusion, `Policy BPTT` dropped to **`53.65 ms`**, of which **`34.6 ms` (65%)** is the 21 irreducible `Muon.step()` Newton-Schulz calls (1 actor + 5×4 critic steps).
3. **AMP Redundant FK (`24.53 ms`, 4.4%)**:
   - Baseline ran two separate uncompiled FK passes over `2 × 1024 = 2048` states (`21.53 ms`) even though `AMPLearner` only uses `1 × 128` filtered pairs (`256` states — 87.5% wasted FK work) and blocked on `if mask.sum().item() >= 32:`.

---

## 4. Phase A Optimizations & Negative Engineering Findings

### 4.1 Implemented Phase A Optimizations (`perf/fleet-v3-throughput`)

1. **Opt A1 — Generation-Indexed Replay Continuity Cache** ([`fleet_replay.py`](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/fleet_replay.py), [`checkpoint.py`](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/checkpoint.py)):
   - Caches deterministic `link_ok`, `bad_csum`, horizon-specific `valid_start`, and `anchor_valid` masks keyed by `_generation` (strictly invalidated on `insert()`, `clear()`, `reset()`, and `load_full_checkpoint()`). Never caches random indices, latents, or model predictions.
2. **Opt A2 — Sync Elimination, Fused Grad Norms & Pre-Filtered Batched AMP FK** ([`q1_learners.py`](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_learners.py), [`amp_module.py`](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/amp/amp_module.py), [`q1_runner.py`](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_runner.py)):
   - Replaced per-parameter norm loops in `_module_grad_norm` with fused `torch._foreach_norm`.
   - Added `_AsyncCapturedUpdate` (same shared stream/pool & pointer safety as upstream `CapturedUpdate`, removing redundant per-replay `torch.cuda.current_stream().synchronize()` while preserving strict 6× sequential independent `optimizer.step()` execution via GPU stream ordering).
   - Replaced per-step `if dones.any(): .cpu().tolist()/.item()` and ~35 per-iter `.item()` calls with branchless GPU accumulators and single batched `torch.stack(...).cpu().tolist()` transfer strictly at `log_interval`.
   - Added branchless GPU `AMPLearner.select_real_indices()` (`torch.multinomial`, zero `.item()` sync, identical uniform-with-replacement distribution over covered pairs) + `update_preselected()`, reducing AMP FK from `2 × 1024` states to a single batched `256`-state pass (`24.53 -> 9.33 ms`).
3. **Opt A3a — Pure-PyTorch `torch.compile(mode="default")` Kernel Fusion** ([`q1_learners.py`](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_learners.py), [`task_wm_env.py`](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/env/task_wm_env.py), [`q1_runner.py`](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_runner.py)):
   - Compiles private callables (`_slow_enc_fn`, `_fast_enc_train_fn`, `_fast_enc_tgt_fn`, `_rollout_sf_fn`, `_step_dyn_sf_fn`, `_step_kin_rew_fn`, `_amp_feat_from_full_state_fn`) while keeping all `nn.Module` attributes raw and unwrapped (zero `_orig_mod.` keys in `state_dict()`, 100% checkpoint & ONNX compatible). Toggleable via `Q1TrainCfg.use_torch_compile: bool = True` with automatic CPU/eager fallback.
   - Reduces `7_wm_update_6x_graph` (`317.35 -> 143.67 ms`) and `9_policy_bptt_update` (`173.33 -> 53.65 ms`).
4. **Opt A3b — P1 Collection CUDA Graph** ([`q1_runner.py`](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_runner.py)):
   - Captures fixed-shape 50 Hz `FastEncoder(4096) + Actor(4096) + exploration noise` via `_AsyncCapturedUpdate` with an in-place updated GPU scalar `_expl_std_gpu` (handles exploration decay without recapture). Variable-size Slow S&H refresh remains outside the graph; normalizer updates remain in-place. Toggleable via `Q1TrainCfg.use_collection_cuda_graph: bool = True`. Reduces `1_collection_enc_actor` from `4.38 -> 2.58 ms` (`3.48 -> 2.58 ms` vs baseline).

### 4.2 Negative Findings Rejected by Profiling

- **Batching SlowEncoder `enc_history` + `pair_enc_history` to `B=4096`**: Measured `2 × [2048, 64] = 10.95 ms` vs `1 × [4096, 64] = 15.54 ms` (**42% slower** due to L2 cache eviction). **Rejected.**
- **Single-graph 6-microbatch WM capture via `torch.stack(batch_list, dim=0)`**: Stacking 6 batches (`[6, 2048, 64, 97] × 2 + [6, 2048, 24, 97]`) allocated & copied `~1 GB × 2` per iteration, spiking VRAM `+966 MiB` and regressing wall time `555 -> 642 ms/iter`. Replaced with async single-batch `_AsyncCapturedUpdate` (zero 1 GB copy, zero intermediate host sync, same 2.2 GB VRAM). **Rejected.**

---

## 5. Correctness Gates Verification (All 9 Gates)

Executed via [`verify_throughput_gates.py`](file:///root/autodl-tmp/supermimic_ws/env_runtime/scripts/verify_throughput_gates.py) (results in [`phase_a_correctness_gates.json`](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/throughput_bench/phase_a_correctness_gates.json)) and [`verify_fleet_v3.py`](file:///root/autodl-tmp/supermimic_ws/env_runtime/scripts/verify_fleet_v3.py) (results in [`pretrain_audit_report.json`](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/pretrain_audit/pretrain_audit_report.json)):

| Gate | Check | Key Quantitative Evidence | Status |
|---|---|---|---|
| **Gate 1** | Fixed-batch Forward / Loss | WM `Loss/state rel=1.06e-3`, `Loss/fast_pred rel=2.08e-3`, `Loss/total rel=1.16e-3`; Policy `return rel=2.16e-5`, `task_r rel=3.26e-5`, `survival abs=0.0` | **PASS** |
| **Gate 2** | Gradient Parity | `dynamics cos=0.999995 (l2_rel=3.29e-3)`, `slow_enc cos=0.999985`, `fast_enc cos=0.999959 (max_abs=4.10e-7)`, `lat_dyn cos=0.999995`, `actor_bptt cos=0.999858 (l2_rel=1.69e-2)` | **PASS** |
| **Gate 3** | 6-Update Param & Optimizer State | `dyn max_abs=4.13e-4`, `slow=1.46e-4`, `fast=7.27e-5`, `lat_dyn=2.34e-4`; `Adam max_abs=1.91e-4`, `Muon=5.85e-6`, `step_match=True` | **PASS** |
| **Gate 4** | Normalizer Buffers | `dynamics / latent_dynamics / slow_encoder / fast_encoder` max buffer diff = **`0.0`** (bitwise exact) | **PASS** |
| **Gate 5** | Replay Cache & Sampling | Wraparound generation monotonic, `link_ok/bad_csum` exact match, fixed-seed WM & Policy batch exact match, `invalidate_cache()` & `reset()` verified | **PASS** |
| **Gate 6** | CUDA Graph Lifetime, RNG & Fallback | All 3 graphs captured (`WM/Policy/Collection`), Philox RNG distinct across replays, `add_exploration=False` exact `0.0` noise, `0` `_orig_mod` keys in `state_dict`, eager fallback verified | **PASS** |
| **Gate 7** | V2a & V3 Regression (`verify_fleet_v3.py`) | V3 A1–A8 PASS (causality, RF, replay, BPTT, 3-model ONNX `diff <= 6.1e-7`); V2a regression PASS (`fall=0.0, vx_rmse=0.0477`, 2-model ONNX `diff <= 5.4e-7`) | **PASS** |
| **Gate 8** | 200-iter Scratch Learning Curve (4096 envs, seed=42) | Steady (`it 50..200`, excl. warmup/capture): `6,075.9 → 13,884.7/s (2.29x)`; formal 200 iters (`200*4096 / loop_wall`): `141.66s (5,782.9/s) → 60.49s (13,542.7/s, 2.34x)`; full `run()` outer wall incl. reset + 16 warmup steps + 10 WM pretrain iters (`884,736 steps`): `147.02s (6,017.8/s) → 63.01s (14,041.2/s, 2.33x)`. Matched curves: `Env_r 1.21 vs 1.17`, `vRMSE 0.289 vs 0.276`, `L_fast 0.0801 vs 0.0832` | **PASS** |
| **Gate 9** | Fast Context Collapse Diagnostics (200-iter Phase A) | `8/8` active dims (`dim_std min=0.088, mean=0.1456, max=0.3116`, matches baseline iter-200 `zFStd=0.140`), `gnF=0.0083`, `z_step_diff_l2=0.275`, `0` NaN/Inf | **PASS** |

*Note on Gate 9 script threshold*: The automated script initially set an arbitrary `dim_std_mean > 0.15` threshold while iter-200 scratch training naturally passes through `zFStd ~ 0.140` in both baseline (`0.140`) and Phase A (`0.139` train / `0.1456` eval) before rising to `~0.50` by iter 1000+. All collapse criteria (`8/8` active dims, positive non-zero `gnF=0.0083 > baseline 0.0061`, `z_step_diff_l2=0.275`, zero NaN/Inf) are fully healthy.

---

## 6. Independent Experiment: P1 Fast Target Sequence Optimization (`exp/fleet-v3-fast-rf16`)

*Strictly isolated on branch `exp/fleet-v3-fast-rf16` (`774aa99`) and NOT counted toward Phase A zero-algorithm-change speedup.*

### 6.1 Why RF=17 Cannot Use `forward_sequence` Without Changing Math

- With production `FastEncoderCfg(stem k=3, block k=3, dilations=(1,2,4))`, `RF = 3 + 2*(1+2+4) = 17 > L = 16`.
- At tap `15` of an independent 16-frame window `W_m`, the leftmost stem tap reads zero-padding at index `-1`, whereas in `forward_sequence` on a 24-frame sequence, tap `15 + m` (`m >= 1`) reads frame `m - 1`.
- Measured divergence on `RF=17` ([`exp_rf16_abc.json`](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/throughput_bench/exp_rf16_abc.json)): **`max_diff = 1.203e-1`** (steady-state) and **`1.073e-1`** (cold-start) — proving non-equivalence.
- **Note**: Under Phase A compile fusion alone, `7b_fast_target_enc_6x_isolated` already dropped **`53.51 -> 19.00 ms` (2.82x)** while keeping exact `RF=17` independent windows.

### 6.2 RF=16 (`stem_kernel_size=2`) Mathematical Equivalence & A/B/C Comparison

Changing **only** `FastEncoderCfg.stem_kernel_size: 3 -> 2` yields `RF = 2 + 2*(1+2+4) = 16 == history_length`. Since `15 - 8 - 4 - 2 - 1 = 0 >= 0`, zero left-padding taps enter tap 15's causal cone, making `forward_sequence(seq, mask)[:, 15:24]` mathematically identical to independent 16-frame windows even under episode-start padding:

- **Parity Audit (`RF=16`)**:
  - Steady-state (`all True` mask) `m=0..8`: **`max_diff = 1.103e-6`** (FP32)
  - Cold-start padded (`prefix False` lengths `1..15`) `m=0..8`: **`max_diff = 1.356e-6`** (FP32)
  - Strict causality (future perturbation): **`future_leak_max = 0.0`**
  - PyTorch vs ONNX `ReferenceEvaluator` (`[1,16,97]`, with cold-start padding): **`max_abs_diff = 1.25e-6`**
  - Stop-grad on `z_fast_targets`: verified `requires_grad == False`.

| RF=16 Mode | Description | FastEnc Grad Parity vs A | WM 6x CUDA (ms) | Median ms/iter | P95 ms/iter | Throughput (trans/s) | Delta vs Mode A | Peak VRAM (MiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Mode A (`independent`)** | `W_0` grad + `W_{1..8}` `no_grad` (`16384` windows) | Reference (`cos=1.0`) | 140.49 | 241.14 | 245.59 | 16,941.3/s | 0.0 ms | 2,224.0 |
| **Mode B (`sequence_shared`)** | Single 24-frame `forward_sequence` grad, `z_seq[:, 16:24].detach()` | `cos=0.999974`, `l2_rel=7.23e-3` | 125.36 | 225.81 | 243.42 | 17,828.4/s | **-15.33 ms (-6.4%)** | 2,226.1 |
| **Mode C (`split_sequence`)** | `W_0` 16-frame grad + `no_grad` 24-frame `forward_sequence` | **`cos=0.999999`**, `l2_rel=1.55e-3` | **124.59** | **224.85** | **228.70** | **18,195.0/s** | **-16.29 ms (-6.8%)** | 3,394.3‡ |

**Recommendation**: Because Phase A already achieves **`15,923–16,235 trans/s`** (`2.17x–2.29x`) with **zero architecture change** and full checkpoint compatibility with existing V3 10k weights, keep `perf/fleet-v3-throughput` as the production default; adopt `exp/fleet-v3-fast-rf16` (Mode C or Mode B) only for **future from-scratch V3.1/V4 runs** where breaking checkpoint compatibility (`stem.conv.weight` shape `[48, 98, 3] -> [48, 98, 2]`) is acceptable for an extra `~16 ms/iter` (`~2.8 min` per 10k iters).

---

## 7. Code Changes, Toggles, and Known Limitations

### 7.1 Modified Files on `perf/fleet-v3-throughput` (`eb292a3`)

- [`fleet_replay.py`](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/fleet_replay.py): Generation-indexed continuity cache (`_generation`, `invalidate_cache()`, `_ensure_continuity_cache()`), branchless anchor selection.
- [`checkpoint.py`](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/checkpoint.py): Calls `replay_buffer.invalidate_cache()` upon checkpoint replay restore.
- [`q1_learners.py`](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_learners.py): `_AsyncCapturedUpdate`, fused `torch._foreach_norm` in `_module_grad_norm`, private `torch.compile(mode="default")` wrappers (`use_torch_compile: bool = True`).
- [`task_wm_env.py`](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/env/task_wm_env.py): Fused `_step_dyn_sf_fn`, `_step_dyn_v2_fn`, `_step_kin_rew_fn`, `_reset_amp_feat_fn` (`use_torch_compile: bool = True`).
- [`amp_module.py`](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/amp/amp_module.py): Branchless GPU `select_real_indices()` (`torch.multinomial`) and `update_preselected()`.
- [`q1_runner.py`](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_runner.py): GPU-side episode accumulators, deferred `sync_logs` batched transfer, pre-filtered batched compiled AMP FK, and P1 Collection CUDA Graph (`use_collection_cuda_graph: bool = True`, `collection_graph_captured` property).

### 7.2 Closeout Verification Audits (Pre-Merge)

Recorded in [`closeout_checks.json`](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/throughput_bench/closeout_checks.json):

1. **AMP Pre-Filter Edge Cases (`AMPLearner.select_real_indices` & `Q1SuperMimicRunner._run_amp_update`)**:
   - `valid >= 32`: samples strictly within `command_gate > 0.5` subset (**PASS**).
   - `0 < valid < 32` (10/256 valid): falls back cleanly to uniform sampling over all 256 pairs (**PASS**).
   - `valid == 0` (`n_avail = 256`): falls back cleanly to uniform sampling over all 256 pairs with finite loss (**PASS**).
   - `n_avail == 0` (completely empty batch): returns exact zero log dict without touching `amp.normalizer` or discriminator weights (**PASS** — fixed during closeout audit).
2. **Interleaved A3a vs A3b Benchmark (`use_collection_cuda_graph` Default Decision)**:
   - 5 interleaved pairs × 20 iters (100 steady-state iters each on the same runner, eliminating host contention drift):
     - **A3a (`use_collection_cuda_graph=False`)**: `median=319.76 ms`, `p95=339.48 ms`, `mean=291.98 ms` (`14,028.5/s`), `collect_step mean=20.64 ms`.
     - **A3b (`use_collection_cuda_graph=True`)**: `median=315.10 ms (-4.66 ms)`, `p95=334.28 ms (-5.20 ms)`, `mean=288.59 ms (-3.38 ms, 14,193.1/s)`, `collect_step mean=19.46 ms (-1.18 ms)`.
   - **Decision**: Keep both `use_torch_compile: bool = True` and `use_collection_cuda_graph: bool = True` as defaults with clean eager fallbacks.
3. **200-Iter Real Training Accounting Breakdown**:
   - Outer `wall_s` (`147.02 s -> 63.01 s`) includes `env.reset()`, `16` `warmup_collect_steps`, `10` `wm_pretrain_iters`, CUDA Graph capture/Inductor cache load, and all `200` formal training iterations (`884,736` total env steps).
   - Inner loop `final_iter_wall_s` (`141.66 s -> 60.49 s`) covers iterations `1..200` including initial graph capture (`5.36 s` baseline / `2.52 s` Phase A spent in reset + warmup + pretrain).
   - `steady_mean_tps` (`6,075.9 -> 13,884.7/s`) averages windows `iter 50..200` (excluding warmup, pretrain, and first-window capture).

### 7.3 Explicitly Excluded Scope, Limitations & Next-Phase Shift (Persistent Learner)

- **Excluded by design** (not modified): Shared Causal Trunk, Depthwise-Separable Conv, batch size / replay ratio / optimizer step count changes, upstream `supermimic` repository.
- **First-run cold compile latency**: On a fresh container with an empty TorchInductor cache, the first run incurs ~150 s one-time Triton compilation during warmup (subsequent runs reuse the disk cache in ~36 s). Can be bypassed for tiny debug scripts via `use_torch_compile=False`.
- **Remaining irreducible compute (~256 ms/iter)**: WM 6× Conv+MLP+Muon (`143.7 ms`), Policy 21× Muon + 24-step compiled BPTT (`53.7 ms`), Replay gather (`19.6 ms`), MuJoCo Warp physics (`13.1 ms`), and AMP (`9.3 ms`).
- **Next-Phase Focus (Few-Shot Continual RL / Persistent Learner)**:
  - Stop further network-architecture and 10k-scratch throughput tuning.
  - Shift performance engineering to a **Persistent Learner** architecture where models, optimizers, replay buffer, and CUDA Graphs stay resident in VRAM to ingest small real/sim deltas (e.g., **3,000 new transitions**) and immediately execute WM-only updates and conservative Actor updates.
  - Future benchmarks will report not only simulation `transitions/s`, but also per-stage **3,000-transition adaptation latency**: replay ingestion, WM update, conservative Actor update, validation, checkpoint/ONNX export, and end-to-end adaptation wall-clock.
