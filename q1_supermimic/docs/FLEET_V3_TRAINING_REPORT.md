# Fleet V3 Scratch Training Report

> 本报告记录 Fleet V3 Slow–Fast Context Differentiable World Model 的 10,000-iter 完整 Scratch 训练过程，并与配置完全匹配的 V2a 10k Scratch 基线进行严格同预算对比。  
> **注**：单卡 RTX 4090 D 约束下，本轮正式对比均为单 seed（`seed=42`），未进行多 seed 方差重复，文中明确标注。

---

## 1. 训练配置与 Checkpoint 路径

| 项目 | Fleet V3（正式模型） | Fleet V2a（完全匹配基线） |
|---|---|---|
| Run Name | `q1_fleet_v3_slowfast_10000` | `q1_fleet_v2a_walkamp_upright_10000` |
| Run Directory | `/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/q1_fleet_v3_slowfast_10000` | `/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/q1_fleet_v2a_walkamp_upright_10000` |
| Final Checkpoint | [checkpoint_it10000.pt](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/q1_fleet_v3_slowfast_10000/checkpoints/checkpoint_it10000.pt)（含 `it05000` 与 `replay_latest.pt`） | [checkpoint_it10000.pt](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/q1_fleet_v2a_walkamp_upright_10000/checkpoints/checkpoint_it10000.pt) |
| Exported ONNX（V3 三件套） | [q1_fleet_v3_actor.onnx](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/q1_fleet_v3_slowfast_10000/q1_fleet_v3_actor.onnx) (`1422.5 KiB, diff=6.11e-7`)<br>[q1_fleet_v3_slow_encoder.onnx](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/q1_fleet_v3_slowfast_10000/q1_fleet_v3_slow_encoder.onnx) (`456.1 KiB, diff=2.38e-7, 24-step S&H`)<br>[q1_fleet_v3_fast_encoder.onnx](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/q1_fleet_v3_slowfast_10000/q1_fleet_v3_fast_encoder.onnx) (`201.4 KiB, diff=3.58e-7, 50 Hz`) | V2a 2 模型（Actor + Slow Encoder） |
| 硬件 / 环境数 / Seed | RTX 4090 D (24 GB) / `4096 envs` / `seed=42` | RTX 4090 D (24 GB) / `4096 envs` / `seed=42` |
| 控制变量（Env / DR / Reward / AMP） | 100% 一致（Moderate DR + Walk/Stand AMP scale=5.0 + HEAD reward） | 100% 一致 |
| 架构与额外配置差异 | Slow `64×97→16`（24-step S&H, `L_slow_inv=0.01`, `align_slow_anchor=True`）+ Fast `16×97→8`（50 Hz, `LayerNorm(8)`, `λ_fast=0.005`）+ `FastLatentDynamics (100→128→128→8)` | Slow `64×97→16`（24-step S&H, `L_slow_inv=0.01`, `align_slow_anchor=False`） |
| 初始化 | 全网络从 Scratch 初始化（`resume_from=None`, `reinit_actor_on_resume=False`） | 全网络从 Scratch 初始化 |

---

## 2. 计算预算、吞吐与资源统计

| 统计项 | Fleet V3 (`10k`) | Fleet V2a (`10k`) | 对比 |
|---|---:|---:|---|
| Wall-Clock Time | `5,622.1 s`（`93.7 min`） | `4,854.2 s`（`80.9 min`） | `+15.8%`（待吞吐优化专项回收） |
| Total Env Steps | `41,025,536` | `41,025,536` | 严格一致 |
| WM Batch Updates | `60,180`（`30×6 + 10000×6`） | `60,180` | 严格一致 |
| Policy BPTT Updates | `10,000` | `10,000` | 严格一致 |
| AMP Updates | `10,030` | `10,030` | 严格一致 |
| Steady Throughput | `7,325.3 transitions/s` | `8,851.8 transitions/s` | `-17.2%` |
| WM / Policy Update Rate | `10.73 / 1.79 updates/s` | `12.97 / 2.16 updates/s` | 双 CUDA Graph 全程稳定运行 |
| Peak GPU VRAM | `4,882.5 MiB`（`4.77 GiB`） | `4,356.9 MiB`（`4.25 GiB`） | `+525.6 MiB`（占 24 GB 卡 20%） |

---

## 3. 完整训练曲线与分模块梯度范数

### 3.1 Fleet V3 Loss、潜变量与四模块梯度范数演化

> 注：`LayerNorm(8)` 输出的 `||z_fast||_2 ≡ √8 ≈ 2.828` 为数学恒等式，**不作为防塌缩指标**；下表以跨样本 batch std（`zF_std`）、单步时变 L2 差（`zF_d1`）、梯度范数及预测误差为真实诊断依据。

| Iter | `L_physical` | `L_slow_inv` (raw) | `L_fast_pred` (raw / weighted) | `zS_std` (Slow) | `zF_std` (Fast) | `zF_d1` (50 Hz 步差) | `gn_dyn` | `gn_slow` | `gn_fast` | `gn_lat_dyn` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.01155 | 0.00000 | 0.1195 / 0.00060 | 0.0307 | 0.1726 | 0.318 | 4.135 | 0.0938 | 0.0049 | 0.0256 |
| 500 | 0.00507 | 0.00163 | 0.0493 / 0.00025 | 0.0665 | 0.1577 | 0.261 | 3.421 | 0.0862 | 0.0094 | 0.0203 |
| 1000 | 0.00504 | 0.00209 | 0.0598 / 0.00030 | 0.0890 | 0.4186 | 0.428 | 2.223 | 0.0677 | 0.0161 | 0.0882 |
| 2000 | 0.00343 | 0.00142 | 0.0403 / 0.00020 | 0.0817 | 0.8035 | 0.437 | 1.493 | 0.0367 | 0.0076 | 0.0544 |
| 3000 | 0.00546 | 0.00118 | 0.0397 / 0.00020 | 0.0873 | 0.8915 | 0.869 | 1.623 | 0.0318 | 0.0040 | 0.0177 |
| 4000 | 0.00478 | 0.00089 | 0.0999 / 0.00050 | 0.0935 | 0.8699 | 0.737 | 1.055 | 0.0267 | 0.0004 | 0.0031 |
| 5000 | 0.00381 | 0.00232 | 0.2340 / 0.00117 | 0.1052 | 0.8329 | 0.838 | 0.485 | 0.0253 | 0.0004 | 0.0051 |
| 6000 | 0.00314 | 0.00090 | 0.0377 / 0.00019 | 0.0962 | 0.2981 | 0.392 | 0.383 | 0.0228 | 0.0002 | 0.0009 |
| 8000 | 0.00272 | 0.00096 | 0.0547 / 0.00027 | 0.0954 | 0.5494 | 0.436 | 0.166 | 0.0168 | 0.0001 | 0.0017 |
| **10000** | **0.00268** | **0.00179** | **0.2315 / 0.00116** | **0.1192** | **0.3875** | **0.356** | **0.086** | **0.0214** | **0.00004** | **0.0053** |

### 3.2 训练期运控指标对比（Fleet V3 vs 匹配 V2a Scratch 基线）

| Iter | V3 `env_r` | V2a `env_r` | V3 `ep_fall` | V2a `ep_fall` | V3 `env_lin_rmse` | V2a `env_lin_rmse` | V3 `L_physical` | V2a `L_physical` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 2.55 | 2.33 | 1.000 | 1.000 | 0.268 | 0.277 | 0.00507 | 0.00534 |
| 1000 | 2.72 | 2.72 | 1.000 | 1.000 | 0.276 | 0.270 | 0.00504 | 0.00493 |
| 2000 | 4.06 | 4.56 | 0.631 | 0.486 | 0.205 | 0.124 | 0.00343 | 0.00508 |
| 3000 | 5.19 | 5.01 | 0.026 | 0.015 | **0.094** | 0.105 | 0.00546 | 0.00406 |
| 4000 | 5.20 | 5.19 | 0.013 | 0.008 | **0.094** | 0.103 | 0.00478 | 0.00340 |
| 5000 | 5.44 | 5.40 | **0.005** | 0.020 | **0.081** | 0.087 | 0.00381 | 0.00279 |
| 6000 | 5.62 | 5.51 | **0.003** | 0.005 | **0.075** | 0.085 | 0.00314 | 0.00239 |
| 8000 | 5.71 | 5.58 | 0.016 | 0.003 | **0.077** | 0.088 | 0.00272 | 0.00231 |
| 10000 | 5.17 | 5.68 | 0.010 | 0.005 | **0.075** | 0.086 | 0.00268 | 0.00221 |

### 3.3 在线周期评估曲线（`eval_history.jsonl`，Nominal 7 速度工况）

| Eval Iter | Survival (s) | Fall Rate | `vx / vy / wz RMSE` | `actRate` | `real_r` | `img_gap` | `WM_h8 (v / qj)` | `FastLatent RMSE (h1 / h8 / h24)` |
|---:|---:|---:|---|---:|---:|---:|---|---|
| 2000 | 5.86 | 0.107 | `0.245 / 0.125 / 0.126` | 0.391 | 4.35 | +0.28 | `0.0181 / 0.0038` | `0.121 / 0.138 / 0.180` |
| 4000 | 6.00 | **0.000** | `0.044 / 0.042 / 0.065` | 0.467 | 5.93 | -0.02 | `0.0105 / 0.0034` | `0.245 / 0.240 / 0.259` |
| 6000 | 6.00 | **0.000** | **`0.038 / 0.028 / 0.041`** | 0.423 | 6.20 | +0.03 | `0.0073 / 0.0027` | `0.172 / 0.181 / 0.156` |
| 8000 | 6.00 | **0.000** | `0.038 / 0.031 / 0.044` | 0.394 | 6.20 | +0.03 | `0.0054 / 0.0027` | `0.184 / 0.193 / 0.251` |
| **10000** | **6.00** | **0.000** | `0.042 / 0.029 / 0.049` | **0.400** | **6.15** | **+0.04** | `0.0060 / 0.0029` | 详见独立评估报告 |
| *参考 V2a 10k* | *6.00* | *0.000* | *`0.038 / 0.028 / 0.044`* | *0.388* | *6.23* | *+0.07* | *`0.0043 / 0.0022`* | *N/A* |

---

## 4. 训练诊断与诚实观察

1. **彻底消除初版 tanh 饱和塌缩**：初版 `4·tanh(·/4) + λ=0.05`（已归档至 `archive_failed_tanh_lam005/`）在 `it=300–400` 即塌缩至 `zF_std=0.0002, gn_f=0.0000`；新版 `LayerNorm(8) + λ=0.005` 全程 10,000 iter 保持 `zF_std ∈ [0.13, 0.89]`、`zF_d1 ∈ [0.26, 0.87]`，完全没有发生常量塌缩。
2. **中后期 `L_fast_pred` 周期性起伏与 `gn_fast` 衰减（诚实记录）**：
   - `it=4000` 之后随着物理 WM 收敛，`WM/grad_norm_dynamics` 从 `4.14` 降至 `0.086`，`WM/grad_norm_fast_encoder` 同步从 `0.0161` 衰减至 `0.0001–0.0004`（末期 `0.00004`）；
   - 同时由于 `FastEncoder` 使用无参数 `LayerNorm(8)` 且 `L_fast_pred` 使用实时编码器输出作为 moving target（无 EMA target encoder），训练中后期 `L_fast_pred` 偶发在 `0.02–0.38` 之间周期性波动（当 `FastEncoder` 在单位超球面上缓慢旋转时，`FastLatentDynamics` 滞后几个 batch 追赶），随后快速回落。这一现象不影响物理 WM 与运控收敛，但提示未来若要进一步稳定多步潜变量预测，可考虑对 Fast target 引入温和 EMA 或 cosine lr schedule。
3. **训练收敛速度与 V2a 对比**：早期 `it=2000` 时 V3 略慢于 V2a（`fall=0.631 vs 0.486`），但自 `it=3000` 起在 4096 环境在线速度跟踪上反超 V2a（`env_lin_rmse: 0.075 vs 0.086`），至 `it=6000` 已达到与 V2a 10k 相当的 Nominal 评估精度，全过程零 NaN/Inf。

---

## 5. 完整复现 CLI

```bash
source /root/autodl-tmp/supermimic_ws/env_supermimic.sh
PY=/root/autodl-tmp/supermimic_ws/supermimic/.venv/bin/python

MUJOCO_GL=egl $PY -m q1_supermimic.scripts.train \
  --output-root /root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3 \
  --run-name q1_fleet_v3_slowfast_10000 \
  --seed 42 --env.num-envs 4096 --env.dr.enabled --buffer-size 256 \
  --replay-ratio 24.0 --max-iterations 10000 --warmup-collect-steps 16 \
  --wm-pretrain-iters 30 --encoder.enabled --fast-encoder.enabled \
  --actor-uses-context --wm.consistency-loss-weight 0.01 \
  --wm.fast-pred-loss-weight 0.005 --amp.enabled \
  --log-interval 100 --eval-interval 2000 --save-interval 5000 \
  --save-replay --use-cuda-graph
```
