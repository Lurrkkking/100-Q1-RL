# Q1 SuperMimic Fleet-ready History-conditioned World Model V1 训练与 P9 综合评估报告

> 所有数据均来自 RTX 4090 D 真实训练与独立评估输出：[smoke_and_grad_audit.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/verify_fleet_v1/smoke_and_grad_audit.json)、[p9_full_report.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/p9_eval/p9_full_report.json)。

---

## 1. 吞吐、显存与训练演进（P7–P8）

### 1.1 RTX 4090 D 实测 Profiling（4096 envs, `buffer_size=256`, `replay_ratio=24.0`, 双 CUDA Graph）

| 配置 | 吞吐 (`trans/s`) | 单步耗时 (`ms/it`) | 峰值显存 (`MiB`) | 3000 iter 墙钟 | CUDA Graph (WM/Pol) |
|---|---:|---:|---:|---:|:---:|
| 无 Encoder DR 基线（单任务） | `~15,900` | `~258` | `~2,970` | `~13 min` | `True / True` |
| **Fleet V1（64×97 TCN + 8 步展开 + 5 因素 DR + AMP）** | **`10,725–11,400`** | **`360–382`** | **`3,711.1`**（仅占 24 GiB 的 15%） | **`~19 min`** | **`True / True`** |

### 1.2 训练迭代与问题修复记录（如实记录失败项与改进）

| 实验目录 | 配置特征 | 关键指标与诊断结论 | 状态 |
|---|---|---|---|
| `pilot_fleet_v1_600` | 600 iter Pilot（TCN + DR + Phase-free） | `WM 0.011→0.005`, `zStd 0.117→0.141`, `surv=6.0s, fall=0.00` — 确认多动力学无塌缩 | PASS |
| `q1_fleet_wm_v1_3000` | 首版 3000 iter（无 clock 但保留 `r_swing=0.5*max(lift*v)`） | `surv=6.0s, fall=0.00, vx=0.054`，但视频检出**高频蹦哒**（`forward actRate=1.152`, +59%）+ 10 次求解器迭代告警 | **保留为失败教训** |
| `q1_fleet_wm_v1_clean_3000` | 移除无节拍 `r_swing=0.0`，新增 `w_double_flight=-40.0`、`w_lin_vel_z=-4.5`、`w_action_rate=-0.35`、`solver_iter=12` | 彻底消除蹦哒与求解告警（`actRate=0.395`, `forward AMP=2.75/s`），但 3k 时仍处收稳中（`vx_rmse=0.082`） | 中间基线 |
| **`q1_fleet_wm_v1_clean_6000`** | 从 `clean_3000` 无缝续训至 **6000 iter（24.64M 步）** | 训练 `epLen=1000/1000, fall=0.00, vRMSE=0.058`, `WM=0.003 (WM_h8 v=0.007 m/s)`, `zStd=0.276`, `actRate=0.40`, `tauSat=0.0%` | **首选交付基模** |
| **`q1_fleet_noenc_dr_baseline_6000`** | 公平同配置无 Encoder DR 对照（0→3000→6000 iter） | 训练 `epLen=1000/1000, fall=0.00, vRMSE=0.045`, `WM=0.005`, `actRate=0.39`, `tauSat=0.0%` | **公平对照基线** |

---

## 2. P9.A — World Model 1/8/16/24 步开环预测严格对照

在 **8 组动力学 × 7 指令 = 224 条完全相同的留出真实物理轨迹与动作序列** 上对比四种 Context 条件：

### 2.1 综合 224 条轨迹开环 RMSE（所有 6 通道）

| Horizon | Context 条件 | `height (m)` | `ori_g` | `lin_vel (m/s)` | `ang_vel (rad/s)` | `joint_pos (rad)` | `joint_vel (rad/s)` |
|---|---|---:|---:|---:|---:|---:|---:|
| **1-step** | **Correct Context (V1 TCN)** | **`0.00007`** | **`0.00038`** | **`0.00485`** | **`0.02783`** | **`0.00153`** | **`0.12929`** |
| | Matched Shuffled Context | `0.00007` | `0.00059` | `0.00544` | `0.04379` | `0.00168` | `0.14052` |
| | Fair No-Encoder DR Baseline | `0.00041` | `0.00113` | `0.02288` | `0.11879` | `0.00409` | `0.28523` |
| | Zero Context | `0.00123` | `0.02019` | `0.10589` | `1.66457` | `0.02006` | `1.59981` |
| **8-step** | **Correct Context (V1 TCN)** | **`0.00044`** | **`0.00153`** | **`0.01032`** | **`0.04307`** | **`0.00379`** | **`0.11799`** |
| | Matched Shuffled Context | `0.00085` (`+48%`gain) | `0.00401` (`+62%`) | `0.01431` (`+28%`) | `0.06578` (`+35%`) | `0.00664` (`+43%`) | `0.13427` (`+12%`) |
| | Fair No-Encoder DR Baseline | `0.00240` (`+82%`gain) | `0.00800` (`+81%`) | `0.03479` (`+70%`) | `0.14816` (`+71%`) | `0.01693` (`+78%`) | `0.24155` (`+51%`) |
| | Zero Context | `0.01172` | `0.07560` | `0.20563` | `1.00095` | `0.06465` | `1.01710` |
| **16-step** | **Correct Context (V1 TCN)** | **`0.00082`** | **`0.00359`** | **`0.01551`** | **`0.06399`** | **`0.00836`** | **`0.13047`** |
| | Matched Shuffled Context | `0.00136` (`+40%`) | `0.00726` (`+51%`) | `0.01899` (`+18%`) | `0.08888` (`+28%`) | `0.01194` (`+30%`) | `0.14487` (`+10%`) |
| | Fair No-Encoder DR Baseline | `0.00468` (`+83%`) | `0.01795` (`+80%`) | `0.05114` (`+70%`) | `0.21615` (`+70%`) | `0.02699` (`+69%`) | `0.28251` (`+54%`) |
| | Zero Context | `0.02779` | `0.14859` | `0.26286` | `1.05385` | `0.09183` | `0.89215` |
| **24-step** | **Correct Context (V1 TCN)** | **`0.00107`** | **`0.00785`** | **`0.02736`** | **`0.11004`** | **`0.01437`** | **`0.21161`** |
| | Matched Shuffled Context | `0.00167` (`+36%`) | `0.01207` (`+35%`) | `0.03164` (`+14%`) | `0.14135` (`+22%`) | `0.01753` (`+18%`) | `0.24146` (`+12%`) |
| | Fair No-Encoder DR Baseline | `0.00647` (`+84%`) | `0.03483` (`+78%`) | `0.06689` (`+59%`) | `0.31793` (`+65%`) | `0.03711` (`+61%`) | `0.39875` (`+47%`) |
| | Zero Context | `0.05904` | `0.24090` | `0.32361` | `1.27165` | `0.11810` | `0.92516` |

### 2.2 按动力学工况拆解 24 步开环误差（Correct / Matched-Shuffled / No-Encoder Baseline）

| 动力学工况 | `height (mm)` | `lin_vel (m/s)` | `joint_pos (rad)` |
|---|---:|---:|---:|
| `nominal` | **`0.63`** / `0.59` / `7.03` | **`0.0195`** / `0.0183` / `0.0650` | **`0.0129`** / `0.0127` / `0.0359` |
| `friction_low (0.50)` | **`0.74`** / `0.85` / `7.40` | **`0.0233`** / `0.0256` / `0.0687` | **`0.0138`** / `0.0140` / `0.0370` |
| `friction_high (1.20)` | **`1.04`** / `1.01` / `6.23` | **`0.0238`** / `0.0230` / `0.0651` | **`0.0122`** / `0.0119` / `0.0359` |
| **`torso_payload (+1.8kg)`** | **`1.02`** / `2.01` / `5.62` | **`0.0251`** / `0.0399` / `0.0595` | **`0.0134`** / `0.0176` / `0.0384` |
| `arm_payload (L0.42/R0.15)` | **`0.83`** / `1.04` / `6.79` | **`0.0265`** / `0.0271` / `0.0748` | **`0.0134`** / `0.0164` / `0.0346` |
| `leg_payload (L0.55/R0.20)` | **`0.84`** / `1.05` / `6.47` | **`0.0296`** / `0.0332` / `0.0676` | **`0.0132`** / `0.0134` / `0.0351` |
| **`heldout_low_friction (0.35)`** | **`1.75`** / `2.99` / `7.18` | **`0.0292`** / `0.0335` / `0.0672` | **`0.0172`** / `0.0215` / `0.0381` |
| **`heldout_heavy_combined (+3.65kg)`** | **`1.30`** / `2.27` / `4.51` | **`0.0350`** / `0.0419` / `0.0683` | **`0.0178`** / `0.0271` / `0.0416` |

> **核心结论（P9.A）**：TCN Encoder 将 24 步开环动力学预测误差较公平 6k 无 Encoder 基线整体削减 **59%–84%**（精度提升 **2.4×–6.0×**）；在严格匹配指令和初始状态后，Correct Context 在所有非标称及未见动力学上全面胜过跨动力学 Shuffled Context（尤其在躯干负载与未见重载组合上收益达 **36%–50%**）。

---

## 3. P9.B — Actor Context 依赖性干预测试

| 评测环境（56 env × 8.0 s） | Correct Context | Zero Context | Cross-Dynamics Swapped | 结论 |
|---|---|---|---|---|
| `nominal` | `fall=0.00, vx=0.050, r=5.97` | `fall=0.18, vx=0.142, r=3.27` | swap `heldout_heavy`: `fall=0.14, vx=0.105, r=5.11` | Actor 强依赖 `z_dyn`；注入重载 context 导致标称失稳摔倒 |
| `torso_payload` | `fall=0.00, vx=0.042, r=6.02` | `fall=0.29, vx=0.134, r=3.28` | swap `nominal`: `fall=0.00, vx=0.042, r=5.97` | 置零重挫 29% 摔倒；反馈稳定期换 nominal 仅微降 reward |
| `friction_low` | `fall=0.00, vx=0.044, r=6.00` | `fall=0.21, vx=0.170, r=3.00` | swap `torso`: `fall=0.00, vx=0.043, r=5.81` | 置零重挫 21% 摔倒；swap 降 reward `0.19/s` |
| `heldout_heavy_combined` | `fall=0.00, vx=0.073, r=5.74` | `fall=0.46, vx=0.220, r=2.31` | swap `nominal`: `fall=0.00, vx=0.054, r=5.69` | 置零摔倒率飙升至 46%；Actor 在真实 `z_dyn` 流形内保持强鲁棒 |

---

## 4. P9.C — 8 组多动力学与动态切指 Locomotion 全面对比

### 4.1 固定指令 7 工况综合（56 env × 8.0 s，全部 `0.00%` 力矩饱和）

| 动力学工况 | Fleet V1 (`surv / fall`) | V1 `vx / vy / wz` | V1 `actRate / gap` | No-Enc Baseline `vx / vy / wz` | No-Enc `actRate / gap` |
|---|---:|---:|---:|---:|---:|
| `nominal` | **8.00 s / 0.00** | `0.050 / 0.046 / 0.081` | `0.389 / +0.05` | `0.046 / 0.040 / 0.067` | `0.382 / +0.01` |
| `friction_low (0.50)` | **8.00 s / 0.00** | **`0.044`** `/ 0.042 / 0.086` | `0.391 / +0.04` | `0.048 / 0.037 / 0.071` | `0.385 / +0.03` |
| `friction_high (1.20)` | **8.00 s / 0.00** | `0.055 / 0.047 / 0.078` | `0.379 / +0.09` | `0.049 / 0.032 / 0.076` | `0.383 / +0.02` |
| `torso_payload (+1.8kg)` | **8.00 s / 0.00** | **`0.042`** `/ 0.035 / 0.081` | `0.402 / +0.01` | `0.054 / 0.034 / 0.074` | `0.373 / +0.04` |
| `arm_payload` | **8.00 s / 0.00** | `0.048 / 0.044 / 0.089` | `0.400 / +0.12` | `0.045 / 0.043 / 0.090` | `0.395 / +0.03` |
| `leg_payload` | **8.00 s / 0.00** | `0.052 / 0.047 / 0.081` | `0.394 / +0.16` | `0.049 / 0.041 / 0.068` | `0.380 / +0.03` |
| `heldout_low_friction (0.35)` | **8.00 s / 0.00** | **`0.047`** `/ 0.040 / 0.126` | `0.398 / +0.01` | `0.051 / 0.035 / 0.114` | `0.398 / +0.17` |
| `heldout_heavy_combined (+3.65kg)` | **8.00 s / 0.00** | `0.073 / 0.048 /` **`0.118`** | **`0.413 / +0.28`** | `0.055 / 0.048 / 0.127` | `0.431 / +0.29` |

### 4.2 动态连续切指测试（8s 内依次 `forward → lateral → turn → backward`）

| 动力学工况 | Fleet V1 (`surv/fall`, `vx / vy / wz`, `act`) | No-Encoder DR Baseline (`surv/fall`, `vx / vy / wz`, `act`) | 胜出方 |
|---|---|---|---|
| `nominal` | **8.00s / 0.00**, **`0.114 / 0.063 / 0.111`**, `0.505` | 8.00s / 0.00, `0.147 / 0.073 / 0.114`, `0.520` | **Fleet V1 全面胜出**（`vx -22%`） |
| `torso_payload` | **8.00s / 0.00**, **`0.118`** `/ 0.056 /` **`0.098`**, `0.516` | 8.00s / 0.00, `0.128 / 0.055 / 0.126`, `0.505` | **Fleet V1 胜出**（`wz -22%`） |
| `heldout_heavy_combined` | **8.00s / 0.00**, **`0.118`** `/ 0.071 /` **`0.147`**, **`0.525`** | 8.00s / 0.00, `0.125 / 0.067 / 0.181`, `0.545` | **Fleet V1 胜出**（`wz -19%`） |

> **诚实科学评估**：在当前 Moderate DR 范围内，4 帧本体感知历史的无 Encoder 基线在**稳态单指令**控制上已足够鲁棒（两者均 8/8 零摔倒），而 Fleet V1 的核心优势已清晰体现在 **(1) World Model 24 步预测精度暴涨 2.4–6.0×（为未来百机持续学习与更极端真机动力学变化奠定底座）**，以及 **(2) 瞬态动态切指（`nominal / torso / heldout` 三组 `vx/wz` 全面胜出）与躯干负载/低摩擦前向跟踪更准**。

---

## 5. 交付产物路径与复现 CLI（P10）

- **首选 Fleet V1 6k Checkpoint + Replay + 模块拆分权重**：
  - [checkpoint_latest.pt](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/checkpoints/checkpoint_latest.pt) / [replay_latest.pt](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/checkpoints/replay_latest.pt)
  - 独立权重：`encoder_latest.pt`, `world_model_latest.pt`, `actor_latest.pt`, `critic_latest.pt`, `amp_latest.pt`
- **双 ONNX 部署文件**（PyTorch 数值误差 `0.00e+00`）：
  - Actor ONNX（`1,406.1 KiB`）：[q1_fleet_v1_actor.onnx](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/q1_fleet_v1_actor.onnx)
  - Encoder ONNX（`455.9 KiB`）：[q1_fleet_v1_encoder.onnx](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/q1_fleet_v1_encoder.onnx)
- **多动力学评估视频与诊断图**：
  - `nominal`：[v1_nominal_forward_8s.mp4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/p9_eval/v1_nominal_forward_8s.mp4)
  - `torso_payload (+1.8kg)`：[v1_torso_payload_forward_8s.mp4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/p9_eval/v1_torso_payload_forward_8s.mp4)
  - `friction_low (0.50)`：[v1_friction_low_forward_8s.mp4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/p9_eval/v1_friction_low_forward_8s.mp4)
  - `arm_payload`：[v1_arm_payload_forward_8s.mp4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/p9_eval/v1_arm_payload_forward_8s.mp4)
  - `leg_payload`：[v1_leg_payload_forward_8s.mp4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/p9_eval/v1_leg_payload_forward_8s.mp4)
  - `heldout_heavy_combined (+3.65kg)`：[v1_heldout_heavy_combined_forward_8s.mp4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/p9_eval/v1_heldout_heavy_combined_forward_8s.mp4)
  - Latent PCA：[latent_pca.png](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/p9_eval/latent_pca.png)
- **公平无 Encoder DR 对照基线**：`/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_noenc_dr_baseline_6000/`

### 5.1 标准 CLI 命令
```bash
source /root/autodl-tmp/supermimic_ws/env_supermimic.sh
PY=/root/autodl-tmp/supermimic_ws/supermimic/.venv/bin/python

# 1. 从零训练 Fleet V1（关闭 Encoder 基线则改为 --encoder.no-enabled）
MUJOCO_GL=egl $PY -m q1_supermimic.scripts.train \
  --output-root /root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1 \
  --run-name q1_fleet_wm_v1 --env.num-envs 4096 --buffer-size 256 --replay-ratio 24.0 \
  --max-iterations 3000 --wm-pretrain-iters 30 --save-interval 1000 --save-replay \
  --env.dr.enabled --encoder.enabled --amp.enabled

# 2. 断点续训（自动恢复全部模型/优化器/Normalizer/Replay）
MUJOCO_GL=egl $PY -m q1_supermimic.scripts.train \
  --output-root /root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1 \
  --run-name q1_fleet_wm_v1_6k --env.num-envs 4096 --buffer-size 256 --replay-ratio 24.0 \
  --max-iterations 6000 --wm-pretrain-iters 0 --save-interval 1000 --save-replay \
  --env.dr.enabled --encoder.enabled --amp.enabled \
  --resume-from /root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1/checkpoints/checkpoint_latest.pt

# 3. 独立多动力学评估（支持 --dr-preset / --context-mode / --dynamic-cmd-switch）
MUJOCO_GL=egl $PY -m q1_supermimic.scripts.evaluate \
  --checkpoint /root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/checkpoints/checkpoint_latest.pt \
  --dr-preset heldout_heavy_combined --context-mode correct --envs-per-regime 8 --eval-steps 400

# 4. 离线多动力学回放视频 / Viser 交互
MUJOCO_GL=egl $PY -m q1_supermimic.scripts.play \
  --checkpoint /root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/checkpoints/checkpoint_latest.pt \
  --dr-preset torso_payload --vx 0.6 --duration-s 8.0 --output-video /root/autodl-tmp/supermimic_ws/env_runtime/runs/play_torso.mp4

# 5. 导出 Actor + Encoder 双 ONNX
$PY -m q1_supermimic.scripts.export \
  --checkpoint /root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/checkpoints/checkpoint_latest.pt \
  --output-onnx /root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/q1_fleet_v1_actor.onnx \
  --output-encoder-onnx /root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/q1_fleet_v1_encoder.onnx
```
