# Fleet V2 运动自然度与步态对称性深度评估报告（P4.3 & P6）

> 证据来源：[p4_full_report.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval/p4_full_report.json)、[p6_amp8_eval/p4_full_report.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p6_amp8_eval/p4_full_report.json)、[context_refresh_action_diagnostics.png](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval/context_refresh_action_diagnostics.png)、同步 2×2 对比视频集 `/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval/videos/`。

---

## 1. 全模型 P4.3 运动自然度总表（8 组 DR 预设均值 + Nominal 专项）

| 模型 | `act Mean / P95 / P99` | 刷新/保持比 (`Nom`) | 隔离替换 `Δa` | `Joint Acc / Jerk` | `Foot Slip (m/s)` | `Clearance (cm)` | `Step Freq / Stride` | `Double Flight` | `Roll / Pitch (°)` | `L/R Duty Sym / Vel Ratio` | 统一 `sAMP` (`Nom`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1_6k` | `0.382 / 0.959 / 1.474` | `2.29×` (`2.30×`) | `0.667` | `16.6 / 1084` | `0.198` | `3.7` | `1.05 Hz / 0.38m` | `0.00%` | `2.66 / 1.60` | `0.988 / 1.06` | `0.426` |
| `v1_cont_9k` | `0.459 / 1.040 / 1.545` | `2.49×` (`2.55×`) | `1.083` | `18.7 / 1189` | `0.254` | `2.9` | `0.69 Hz / 0.41m` | `0.00%` | `2.37 / 1.98` | `0.967 / 1.48` | `0.255` |
| **`noenc_6k`** | `0.365 / 0.812 / 1.148` | `0.99×` (`1.06×`) | `0.000` | `16.5 / 1062` | `0.230` | **`5.1`** | `0.49 Hz / 0.49m` | `0.00%` | `1.35 / 0.87` | `0.989 / 1.26` | `0.508` |
| `v2a_9k` | `0.361 / 0.826 / 1.156` | `1.19×` (`1.24×`) | `0.182` | `15.4 / 964` | `0.264` | `3.2` | `0.78 Hz / 0.42m` | `0.00%` | `2.01 / 1.01` | `0.977 / 1.54` | **`0.527`** |
| `v2b_9k` | **`0.324 / 0.714 / 0.935`** | **`1.01×` (`0.99×`)** | **`0.017`** | **`13.6 / 857`** | `0.242` | `2.8` | `0.76 Hz / 0.41m` | `0.00%` | `1.17 / 0.44` | `0.988 / 1.29` | `0.255` |
| **`fleet_a_12k`** | `0.389 / 0.849 /` **`1.108`** | **`1.05×` (`1.04×`)** | `0.063` | `18.1 / 1103` | **`0.190`** | `3.1` | `1.70 Hz / 0.30m` | `0.00%` | **`0.66`** `/ 0.84` | `0.978 /` **`1.12`** | `0.294` |
| `fleet_b_12k` | `0.435 / 0.957 / 1.183` | `1.01×` (`1.11×`) | `0.000` | `21.7 / 1367` | `0.253` | `3.4` | `0.72 Hz / 0.33m` | `0.00%` | `0.72 /` **`0.32`** | `0.996 / 1.21` | `0.234` |
| `fleet_a_p6_amp8` (P6) | `0.396 / 0.827 / 1.172` | `1.10×` | `0.108` | `18.6 / 1141` | `0.207` | `2.8` | `1.58 Hz / 0.31m` | `0.00%` | `1.07 / 0.65` | `0.991 /` **`1.04`** | **`0.527`** |

---

## 2. Context 刷新前后 ±5 步动作曲线分解（Nominal）

由 [context_refresh_action_diagnostics.png](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval/context_refresh_action_diagnostics.png) 可见：
- `v1_6k` 与 `v1_cont_9k` 在刷新步 `offset = 0` 处呈现尖锐毛刺（分别飙升至 **`0.81`** 与 **`1.08`**，而前后保持步仅 `0.35–0.47`），其中隔离 Context 替换贡献了 `0.647` 与 `1.082` 的瞬时动作阶跃；
- `v2b_9k`（`0.99×`, `swap=0.014`）与 **`fleet_a_12k`（`1.04×`, `swap=0.061`）** 在 `offset ∈ [-5, +5]` 上完全平坦，与无 Encoder 的 `noenc_6k`（pseudo-anchor `1.06×`）几乎重合，**彻底消除了每 0.48 s 的周期性视觉抖动**。

---

## 3. 肉眼发现的“左右腿不对称 / 右膝僵直”专项运动学解剖

本轮视频人工审查发现了仅凭平均 `actRate` 与 `vx_rmse` 无法暴露的严重步态缺陷，经 `nominal forward 0.6 m/s` 逐脚/逐膝定量解剖后彻底定位根因：

| 模型 | 左脚 (`sw% / 抬高 / p95摆速 / 膝角范围`) | 右脚 (`sw% / 抬高 / p95摆速 / 膝角范围`) | 诊断结论 |
|---|---|---|---|
| `noenc_6k` | `39.8% / 7.2cm / 2.04 / 0.07..1.46 rad` | `39.4% / 7.3cm / 1.96 / 0.03..1.40 rad` | 双腿高度对称（`1.04×`） |
| `v1_6k`（父模型） | `38.2% / 5.7cm / 1.97` | `32.9% / 6.9cm / 2.32` | 已存在早期不对称吸引子 |
| `v1_cont_9k`（续训旧 Actor） | `20.1% / 3.6cm / 2.53` | **`3.2% / 2.6cm / 1.62`** | 右脚退化为贴地蹭步（`1.56×`） |
| `v2a_9k`（续训旧 Actor） | `32.1% / 6.2cm / 2.37` | **`4.8% / 2.2cm / 1.64`** | 虽消除刷新跳变，但继承了右脚蹭步 |
| `v2b_9k`（续训旧 Actor） | `22.1% / 3.6cm / 1.85 / 0.12..1.08` | `16.1% / 3.0cm / 1.67 /` **`0.11..0.20`** | 平滑度极佳，但右膝僵直卡死 |
| **`fleet_a_12k`（全新 Actor）** | 对称交替跨步，无右膝僵直，躯干直立自然摆臂 | `svR = 1.09` (nom) / `1.12` (8-preset) | **完全解锁 `v1_6k` 跛脚吸引子** |
| **`fleet_b_12k`（全新 Actor）** | `22.5% / 3.1cm / 1.70 / 0.49..1.21` | `33.3% / 4.4cm / 1.72 / 0.34..1.11` | 双膝对称弯曲（`0.99×`），但偏微蹲僵硬 |

**工程教训**：V1 阶段每 `0.48 s`（接近单步周期）的 `Δz=1.80` 阶跃不仅造成瞬时抖动，还在 6000 iter 内将 Actor 权重锁定进左右不对称的局部极小；仅靠对旧 Actor 续训难以跳出，必须在 Encoder 净化后**重新初始化 Actor** 才能完全恢复自然对称步态。

---

## 4. 隔离 P6 消融（`AMP scale: 5.0 → 8.0`）评估

在 Context 跳变已解决的 `fleet_a_12k` 上单独提高 `--amp.reward-scale 8.0` 续训 +1500 iter（`q1_fleet_a_p6_amp8_13500`，严格不与 Encoder 收益混同）：
- **正向变化**：训练中 `AMP_r` 由 `0.25/s` 升至 `0.56–0.73/s`，统一评估器 `sAMP` 由 `0.272` 翻倍至 **`0.527`**，8 预设 `vx_rmse` 降至 `0.0409`，左右摆速比进一步收至 `1.04`；
- **负面/退化项（如实报告）**：`P99 actRate` 反而升高（`1.108 → 1.172`），`jerk` 升高（`1108 → 1141`），`foot_slip` 增加（`0.190 → 0.207`），`foot_clearance` 略降（`3.1 → 2.8 cm`），`torso_roll` 增大（`0.66° → 1.07°`），且动态切指转向误差 `DYN nom wz` 恶化（`0.062 → 0.091`）。人工目视对比亦认为 `fleet_a_12k`（`scale=5`）整体观感更稳健自然。
- **结论**：不采用 P6 `scale=8` 覆盖主模型，保持 `AMP scale=5` 的 `fleet_a_12k` 为首选。

---

## 5. 同步对比视频清单（6 大工况，统一视角/初始态/时长/25 fps）

全部视频位于 `/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval/videos/`（四宫格同步：`v1_6k` / `noenc_6k` / `fleet_a_12k` / `fleet_b_12k`）：
1. [cmp_nominal_forward.mp4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval/videos/cmp_nominal_forward.mp4)（关键帧：[cmp_nominal_forward_mid.png](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval/videos/cmp_nominal_forward_mid.png)）
2. [cmp_nominal_lateral.mp4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval/videos/cmp_nominal_lateral.mp4)
3. [cmp_nominal_backward.mp4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval/videos/cmp_nominal_backward.mp4)
4. [cmp_nominal_turning.mp4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval/videos/cmp_nominal_turning.mp4)
5. [cmp_torso_payload_forward.mp4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval/videos/cmp_torso_payload_forward.mp4)
6. [cmp_heldout_heavy_forward.mp4](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval/videos/cmp_heldout_heavy_forward.mp4)（关键帧：[cmp_heldout_heavy_forward_mid.png](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval/videos/cmp_heldout_heavy_forward_mid.png)）

此外 P6 专项 3 路同步对比视频（`noenc_6k / fleet_a_12k / fleet_a_p6_amp8`）保存在 `/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p6_amp8_eval/videos/`。目视关键帧确认：`fleet_a_12k` 在标称与未见 `+3.65kg` 重载低摩擦组合下均保持直立躯干、自然对侧摆臂、零高频蹦哒与零刷新抽搐。
