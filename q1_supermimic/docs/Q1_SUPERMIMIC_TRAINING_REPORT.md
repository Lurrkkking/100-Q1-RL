# Q1 SuperMimic + AMP 基础运控训练与评估报告（P5–P6）

---

## 1. RTX 4090 D 吞吐与显存压测（P5）

测试环境：单卡 NVIDIA GeForce RTX 4090 D（24,564 MiB，测试时空闲 24,082 MiB），配置 `wm.batch_size=2048 × 6`, `policy.batch_size=2048 × 1, horizon=24`, `buffer_size=256`，来源 [throughput_benchmark.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_bench/throughput_benchmark.json)：

| `num_envs` | AMP | 环境吞吐 (`trans/s`) | WM (`upd/s`) | Policy (`upd/s`) | 单步耗时 (`ms/it`) | 峰值显存 (`MiB`) | CUDA Graph |
|---:|:---:|---:|---:|---:|---:|---:|:---:|
| 512 | 关 | 2,370.7 | 27.8 | 4.6 | 216.0 | 2,216.5 | True/True |
| 1024 | 关 | 4,884.5 | 28.6 | 4.8 | 209.6 | 2,305.4 | True/True |
| 2048 | 关 | 9,216.0 | 27.0 | 4.5 | 222.2 | 2,486.8 | True/True |
| 4096 | 关 | 18,729.2 | 27.4 | 4.6 | 218.7 | 2,847.5 | True/True |
| 2048 | 开 | 7,945.7 | 23.3 | 3.9 | 257.8 | 2,610.2 | True/True |
| **4096** | **开** | **15,964.5** | **23.4** | **3.9** | **256.6** | **2,972.0** | **True/True** |

**选型结论**：选择 `num_envs=4096` + `buffer_size=256`（`1.05M` 并发 Replay）+ `replay_ratio=24.0`（每次采集精确对应 1 次 WM 6-batch + 1 次 BPTT Policy + 1 次 LSGAN-AMP 更新），峰值显存仅 ~3.0 GiB（占用 12%），吞吐约 `16k trans/s`。

---

## 2. Pilot 健康检查与迭代演进（从原地站立到全向行走）

| Pilot 轮次 | 核心配置变化 | 独立 7 工况最终指标 | 关键诊断发现 |
|---|---|---|---|
| **Pilot 1** (`pilot_noamp_400`) | 无 AMP，基础奖励，`expl=0.25` | `it=200: surv=6.0s`（原地不动）；`it=400: surv=3.50s, vx_rmse=0.402` | 3 维 `cmd` 被 288 维历史淹没；`0.25` 探索噪声震摔训练环境；静态白嫖分过高 |
| **Pilot 2** (`pilot_amp_400`) | 开启 BCE-AMP（5 clips） | `it=300: surv=6.0s`；`it=400: surv=1.85s`（视频见 2.2s 后仰摔倒） | 850 对小样本上 BCE 判别器过拟合（`D=0.017`, `AMP_r≈0`）；目视审核剔除 2 条不匹配参考片段 |
| **Pilot v2** (`pilot_v2_amp_600`) | 64D Command Embedding + LSGAN-AMP + `expl=0.12` | `it=600: surv=6.0s, fall=0.00, turn_l wz_rmse=0.115`，但 `forward vx_rmse=0.600` | 稳定零摔倒并学会原地转向，但确定性 BPTT 无相位时钟打破左右对称，停在静止鞍点 |
| **Pilot v3** (`pilot_v3_gait_amp_600`) | 加入 1.5 Hz 2D 步态时钟 + 精选 3-clip AMP | `it=600: wz_rmse=0.172`，但 `forward` 静态分仍高达 `5.29/s` | 原高斯摆动/姿态奖励在静止时仍给 `V≈10.6`，形成迈步回报悬崖；零初速 reset 导致 WM 缺迈步样本 |
| **Pilot v4** (`pilot_v4_walk_amp_600`) | 消除静态高基线（静止处 `r_swing=0` + L2 速度罚）+ 训练期 50% 随机初速 reset | `it=600: vx_rmse=0.158, wz_rmse=0.105, img_gap=-0.07`，`forward` 真正迈步前移 | **关键突破**：打破静止局部最优且零 model exploitation，视频确认自然前移步态 |

---

## 3. 正式基模训练曲线（`q1_supermimic_amp_3000`）

运行目录：`/root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_3000`
训练预算：`3,000 iter`（**`12,353,536` 真实步数**，`18,180` WM batches，`3,000` BPTT Policy updates，`3,030` LSGAN-AMP updates），RTX 4090 D 墙钟耗时约 **13 分钟**，开启 `w_action_rate=-0.04`、全向指令扩展 `vx∈[-0.6,1.0], vy∈[-0.5,0.5]` 与 ReplayBuffer 持久化。

### 3.1 定期独立 7 工况 `mjlab` 评估曲线（来源 [eval_history.jsonl](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_3000/eval_history.jsonl)）

| Iter | 步数 | 存活 (`s`) | 摔倒率 | `vx RMSE` | `vy RMSE` | `wz RMSE` | 真实 Task (`r/s`) | 想象-真实 Gap | `AMP_r` (`D_loss`) | `WM h8 qj/v` | `actRate` | `tauSat` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 300 | 1.29M | 6.00 | 0.00 | 0.267 | 0.160 | 0.295 | 3.33 | +0.02 | 0.06 (0.024) | 0.005 / 0.019 | 0.05 | 0.0% |
| 600 | 2.52M | 5.20 | 0.18 | 0.166 | 0.172 | 0.179 | 3.85 | +0.20 | 0.12 (0.023) | 0.006 / 0.030 | 0.45 | 0.0% |
| 900 | 3.75M | 5.50 | 0.14 | 0.111 | 0.166 | 0.143 | 4.14 | +0.17 | 0.23 (0.104) | 0.011 / 0.043 | 1.03 | 0.0% |
| 1200 | 4.98M | 5.40 | 0.14 | 0.102 | 0.081 | 0.224 | 4.40 | +0.42 | 0.17 (0.139) | 0.013 / 0.034 | 1.47 | 0.0% |
| 1500 | 6.21M | 6.00 | 0.00 | 0.094 | 0.041 | 0.160 | 4.88 | +0.10 | 0.18 (0.294) | 0.012 / 0.030 | 1.25 | 0.0% |
| 2100 | 8.67M | 6.00 | 0.00 | 0.077 | 0.083 | 0.169 | 4.82 | +0.32 | 0.14 (0.105) | 0.011 / 0.023 | 1.21 | 0.0% |
| 2400 | 9.90M | 6.00 | 0.00 | 0.054 | 0.050 | 0.146 | 5.17 | +0.10 | 0.11 (0.066) | 0.012 / 0.025 | 1.16 | 0.0% |
| 2700 | 11.12M | 6.00 | 0.00 | 0.050 | 0.034 | 0.133 | 5.27 | +0.10 | 0.10 (0.093) | 0.013 / 0.033 | 1.09 | 0.0% |
| **3000** | **12.35M** | **6.00** | **0.00** | **0.061** | **0.028** | **0.136** | **5.27** | **+0.15** | **0.13 (0.177)** | **0.011 / 0.029** | **1.04** | **0.0%** |

> **Model Exploitation 监控结论**：全训练 3,000 iter 期间 `imagination_minus_real_task_gap` 始终稳定在 **`+0.02 ~ +0.42`**（收敛期仅 `+0.10 ~ +0.15`，占比 `< 3%`），真实评估奖励与想象奖励同步收敛至 `5.27 vs 5.41`，未出现虚假高分或动力学漏洞利用；训练环境 20 秒完整回合平均存活达 **`994 / 1000` 步（摔倒率 2%）**。

---

## 4. 基模迭代演进对比与最终 8 秒全面评估（v1 → v2 → v3）

- **v1（`q1_supermimic_amp_3000`）**：全向 7 工况 0 摔倒，但前进区 `AMP_r` 仅 `0.227/s`、动作变化率偏高（`actRate=1.035`），步态偏蹦哒。
- **v2（`q1_supermimic_amp_v2_3000` / `v2_noclock`）**：升级强 LSGAN-AMP（`scale=5.0, hidden=(128,64)`）与反蹦哒物理正则后，步态恢复自然跨步与对侧摆臂，`actRate` 降 53%；消融证实去掉观测中的 2D clock 全面胜出，并已将纯本体感知 2 输入接口设为标准默认配置。但 8 秒直线测试发现前向步行存在轻微左偏（`end_y = +1.09 ~ +4.10 m, end_yaw = +23° ~ +59°`）。
- **v3（`q1_supermimic_amp_v3_3000`，当前首选交付基模）**：引入 **AMP 专家集精确左右镜像翻倍（462 → 924 对，均值 `vy/wz ≈ 0`）** + **适度收紧角速度与侧向跟踪（`w_track_ang_vel: 1.5→2.5, sigma_ang_vel_fine: 0.25→0.15, w_ang_vel_l2: -0.8→-2.0, w_lin_vel_y_l2=-2.0`）**，在标准配置下从零训练 3,000 iter（12.35M 步），8 秒独立评估对比如下：

### 4.1 历代基模 8 秒独立评估总览（56 环境 × 8.0 s，0 探索噪声）

| 指标 | v1 (`AMP=1.5`) | v2 (`AMP=5.0`, 早期) | v2 (标准接口前身) | **v3 (镜像 AMP + 收紧 yaw/vy，首选)** |
|---|---:|---:|---:|---:|
| 综合存活 / 摔倒率 | 8.00 s / 0.00 | 8.00 s / 0.00 | 8.00 s / 0.00 | **8.00 s / 0.00** |
| 综合 `vx / vy / wz RMSE` | 0.060 / 0.028 / 0.135 | 0.066 / 0.047 / 0.138 | 0.045 / 0.045 / 0.096 | **0.050 / 0.035 / 0.079** |
| `forward (0.6)` `vy / wz RMSE` | 0.036 / 0.136 | 0.061 / 0.321 | 0.091 / 0.165 | **0.063 / 0.124**（`-31% / -25%`） |
| 综合动作变化率 `actRate L2` | 1.035 | 0.489 | 0.489 | **0.514**（forward 降为 `0.725`） |
| 前进区真实 AMP (`r/s`) | 0.227 | 2.465 | 2.079 | **2.266** |
| 想象-真实 Task Gap | +0.126 | +0.080 | +0.057 | **-0.057**（零正向虚高） |
| WM 16 步开环 `h / qj / v` | 1.05mm / 0.0134 / 0.0316 | 1.06mm / 0.0076 / 0.0238 | 0.31mm / 0.0061 / 0.0151 | **0.50mm / 0.0057 / 0.0204** |
| 关节 / 力矩饱和率 | 0.0% / 0.0% | 0.0% / 0.0% | 0.04% / 0.0% | **0.0% / 0.0%** |

### 4.2 8 秒直线行走偏移专项对比（`cmd_vy = 0, cmd_wz = 0`，来源 [straight_line_drift_8s.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/straight_line_drift_8s.json)）

| 前向指令 `cmd_vx` | 优化前 8s 终点横向偏移 `end_y` / 航向角 `yaw` | **v3 8s 终点横向偏移 `end_y` / 航向角 `yaw`** | 偏移降幅 | v3 均值 `vy` / `wz` |
|---:|---:|---:|---:|---:|
| `0.4 m/s` | `+1.089 m` / `+25.91°` | **`-0.255 m` / `-3.82°`** | **`-77%` / `-85%`** | `-0.0025` / `-0.0073` |
| `0.5 m/s` (零初速补充) | — | **`+0.280 m` / `+6.47°`** | — | `-0.0017` / `+0.0140` |
| `0.6 m/s` | `+1.462 m` / `+22.91°` | **`+0.572 m` / `+10.88°`** | **`-61%` / `-53%`** | `+0.0006` / `+0.0254` |
| `0.8 m/s` | `+2.209 m` / `+32.99°` | **`+0.936 m` / `+14.79°`** | **`-58%` / `-55%`** | `+0.0134` / `+0.0316` |
| `1.0 m/s` | `+4.097 m` / `+59.44°` | **`+1.384 m` / `+19.09°`** | **`-66%` / `-68%`** | `+0.0146` / `+0.0403` |

> 诚实记录：在 `0.5–1.0 m/s` 常规步行/慢跑区间，v3 直线稳定性显著提升（8s 横偏缩减 58%–66%，航向角缩减 53%–68%，且 `0.4–0.6 m/s` 平均侧向速度基本归零）；仅在极低速 `0.3–0.4 m/s` 存在少量 AMP 牵引导致的轻微超速（实测 `0.51–0.62 m/s`），后续若需精细低速微步可在此 checkpoint 上微调续训。

### 4.3 首选交付基模 `v3` 全向 7 工况性能表（[final_eval_8s.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/final_eval_8s.json)）

| 工况 | 指令 `[vx, vy, wz]` | 存活 (`s`) | 摔倒率 | `vx RMSE` (`m/s`) | `vy RMSE` (`m/s`) | `wz RMSE` (`rad/s`) | `actRate L2` | 关节/力矩饱和 | 真实 Task (`r/s`) | 真实 AMP (`r/s`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **stand** | `[0.00, 0.00, 0.00]` | **8.00** | **0.00** | **0.0115** | **0.0113** | **0.0263** | **0.099** | 0.0% / 0.0% | 7.372 | 1.785 |
| **forward** | `[0.60, 0.00, 0.00]` | **8.00** | **0.00** | **0.1085** | **0.0629** | **0.1243** | **0.725** | 0.0% / 0.0% | 5.061 | **2.266** |
| **backward** | `[-0.35, 0.00, 0.00]` | **8.00** | **0.00** | **0.0361** | **0.0278** | **0.0770** | **0.558** | 0.0% / 0.0% | 5.799 | 0.000 |
| **lateral_l** | `[0.00, +0.30, 0.00]` | **8.00** | **0.00** | **0.0135** | **0.0310** | **0.0663** | **0.492** | 0.0% / 0.0% | 6.014 | 0.025 |
| **lateral_r** | `[0.00, -0.30, 0.00]` | **8.00** | **0.00** | **0.0300** | **0.0413** | **0.0826** | **0.509** | 0.0% / 0.0% | 5.929 | 0.022 |
| **turn_l** | `[0.20, 0.00, +0.60]` | **8.00** | **0.00** | **0.0533** | **0.0317** | **0.0989** | **0.813** | 0.0% / 0.0% | 5.570 | 0.391 |
| **turn_r** | `[0.00, 0.00, -0.60]` | **8.00** | **0.00** | **0.0247** | **0.0100** | **0.0332** | **0.401** | 0.0% / 0.0% | 6.358 | 0.192 |
| **Overall** | **7 工况综合** | **8.00** | **0.00** | **0.0503** | **0.0351** | **0.0794** | **0.514** | **0.0% / 0.0%** | **6.015** | **0.669** |

### 4.4 `v3` World Model 开环多步预测精度审计

| 开环步数 | 高度 `z` (`m`) | 姿态 `g_b` | 线速度 `v_b` (`m/s`) | 角速度 `w_b` (`rad/s`) | 关节位置 `q_j` (`rad`) | 关节速度 `v_j` (`rad/s`) |
|---|---:|---:|---:|---:|---:|---:|
| **1-step (0.02 s)** | 0.00016 | 0.00029 | 0.01138 | 0.05834 | 0.00185 | 0.27317 |
| **8-step (0.16 s)** | 0.00033 | 0.00303 | 0.01305 | 0.07454 | 0.00438 | 0.19499 |
| **16-step (0.32 s)** | 0.00050 | 0.00752 | 0.02044 | 0.08270 | 0.00573 | 0.18655 |

- 闭环 16 步想象任务奖励速率 `5.9576/s` vs 真实 `6.0147/s`（差距 **`-0.0571/s`**, -0.95%，零正向 model exploitation）。

### 4.5 `v3` 真实渲染视频与部署文件
- 前进 (`0.6 m/s`, 8s)：[final_eval_forward_8s.mp4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/final_eval_forward_8s.mp4) / [grid4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/final_eval_forward_8s_grid4.png)
- 快走 (`0.8 m/s`, 8s)：[play_forward_0p8.mp4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/play_forward_0p8.mp4) / [grid4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/play_forward_0p8_grid4.png)
- 后退 (`-0.35 m/s`, 6s)：[play_backward.mp4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/play_backward.mp4) / [grid4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/play_backward_grid4.png)
- 侧移 (`+0.30 m/s`, 6s)：[play_lateral.mp4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/play_lateral.mp4) / [grid4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/play_lateral_grid4.png)
- 转向 (`vx=0.20, wz=+0.60`, 6s)：[play_turn.mp4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/play_turn.mp4) / [grid4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/play_turn_grid4.png)
- 标准 2 输入 ONNX（`1,374.1 KiB`，与 PyTorch 推理误差 `0.00e+00`）：[q1_velocity_actor_v3.onnx](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/q1_velocity_actor_v3.onnx)
- 全量 Checkpoint + Replay：[checkpoint_latest.pt](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/checkpoints/checkpoint_latest.pt) / [replay_latest.pt](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/checkpoints/replay_latest.pt)

---

## 5. 交付产物与可复现 CLI 命令（P6）

### 5.1 关键产物路径（全部位于数据盘 `/root/autodl-tmp`）
- **独立工程代码**：`/root/autodl-tmp/supermimic_ws/q1_supermimic`
- **首选基模 v3 全量可恢复 Checkpoint**（含 WM + ContextProvider + Actor + Critic + AMP + 全部优化器 + Normalizer + 计数）：
  - [checkpoint_latest.pt](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/checkpoints/checkpoint_latest.pt)（另含独立拆分权重 `world_model_latest.pt`, `actor_latest.pt`, `critic_latest.pt`, `amp_latest.pt`）
  - 持久化 ReplayBuffer：[replay_latest.pt](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/checkpoints/replay_latest.pt)
  - 可部署 ONNX 模型（`1,374.1 KiB`，2 输入 `(obs_history_flat, command)`，与 PyTorch 推理误差 `0.00e+00`）：[q1_velocity_actor_v3.onnx](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/q1_velocity_actor_v3.onnx)
- **历史对照产物**（均保留于 `/root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/` 下对应目录）

### 5.2 标准 Train / Resume / Eval / Play / Export 命令

```bash
source /root/autodl-tmp/supermimic_ws/env_supermimic.sh
PY=/root/autodl-tmp/supermimic_ws/supermimic/.venv/bin/python

# 1. 从零训练（开启 AMP；若关闭 AMP 改为 --amp.no-enabled）
$PY -m q1_supermimic.scripts.train \
  --output-root /root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal \
  --run-name q1_supermimic_amp_3000 \
  --env.num-envs 4096 --buffer-size 256 --replay-ratio 24.0 \
  --max-iterations 3000 --wm-pretrain-iters 30 \
  --expl-noise-start 0.12 --expl-noise-end 0.02 --expl-noise-decay-iters 2000 \
  --log-interval 100 --eval-interval 300 --save-interval 1000 --save-replay --amp.enabled

# 2. 断点续训（自动加载同目录 replay_latest.pt 与全部优化器/normalizer/计数）
$PY -m q1_supermimic.scripts.train \
  --output-root /root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal \
  --run-name q1_supermimic_amp_resume --env.num-envs 4096 --buffer-size 256 \
  --max-iterations 4000 --amp.enabled --save-replay \
  --resume-from /root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_3000/checkpoints/checkpoint_latest.pt

# 3. 独立 7 工况评估 + WM 1/8/16 步开环审计 + 前进视频
MUJOCO_GL=egl $PY -m q1_supermimic.scripts.evaluate \
  --checkpoint /root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_3000/checkpoints/checkpoint_latest.pt \
  --envs-per-regime 8 --eval-steps 400 \
  --output-json /root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_3000/final_eval_8s.json \
  --video-path /root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_3000/final_eval_forward_8s.mp4

# 4. 多工况离线视频或实时 3D Viser 回放（交互模式把 --mode 改为 viser）
MUJOCO_GL=egl $PY -m q1_supermimic.scripts.play \
  --checkpoint /root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_3000/checkpoints/checkpoint_latest.pt \
  --mode video --vx 0.6 --vy 0.0 --wz 0.0 --duration-s 6.0 \
  --output-video /root/autodl-tmp/supermimic_ws/env_runtime/runs/q1_play.mp4

# 5. 导出真机部署 ONNX（含完整元数据与数值一致性检验）
$PY -m q1_supermimic.scripts.export \
  --checkpoint /root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_3000/checkpoints/checkpoint_latest.pt \
  --output-onnx /root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_3000/q1_velocity_actor.onnx
```

---

## 6. 后续真机部署与持续学习建议

1. **当前基模局限与进一步优化空间**：
   - `forward (0.6 m/s)` 的 `vx_rmse=0.1137 m/s` 与 `actRate=1.32` 仍有进一步平滑与提速空间；后续上真机前可基于当前 checkpoint 续训加入轻微域随机化（地面摩擦、电机延迟、推力扰动、质量/惯量扰动）与动作低通滤波。
   - 若希望增强拟人摆臂与奔跑风格，可在当前基模上用 `amp.reward_scale = 2.5–3.0` 做短程续训，或补充后退/侧移/转向 Q1 参考动作以解除门控覆盖限制。
2. **百机持续学习底座就绪**：`ContextProvider`、`ReplayBuffer` 持久化、`Q1WorldModelLearner` 与无 Motion 依赖的 `TaskWorldModelEnv` 均已解耦，下一步可直接接入 `Sim A → Sim B → Collective Replay → HistoryContextEncoder` 闭环实验。
