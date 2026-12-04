# Fleet-A vs Fleet-B 严格配对对比报告（P3）

> 证据来源：[verify_fleet_v2_report.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/verify_fleet_v2/verify_fleet_v2_report.json)、[p4_full_report.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval/p4_full_report.json)、[onpolicy_wm_ab_check.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval/onpolicy_wm_ab_check.json)。

---

## 1. 实验设计：100% 公平配对隔离 Actor Context 接口（P3.1）

**Fleet-B（方案 B）≠ 无 Encoder 基线**：
- **Encoder**：保持 `64×97 → 16D` Causal TCN（与方案 A 完全一致）；
- **World Model (`Dynamics`)**：保持 `54 + 22 + 16 = 92D`（仍使用高精度 Context-conditioned WM）；
- **Critic**：保持 `54 + 3 + 16 = 73D`；
- **Actor**：仅输入 `4×72` 本体感知历史 + `3D` 速度指令（逻辑 **291D**，MLP 输入 352D，`context_dim = 0`），导出为纯 **2 输入 ONNX**（`1,374.2 KiB`，`0.00e+00` 误差）。

**严格配对控制变量**：
为杜绝拿 9k 成熟 A Actor 对比未充分训练 B Actor 的不公平比较，从已验收的 `q1_fleet_v2a_lam010_9000` 同一 checkpoint 与同一 `replay_latest.pt` 出发，采用 `--reinit-actor-on-resume`（复制相同 `obs_normalizer / cmd_normalizer`，同 `seed=42` 重新初始化 Actor 权重与优化器），并行同预算训练 `+3000 iter`（`9000 → 12000`，`λ_inv = 0.010`, `AMP scale = 5.0`）：
- **`fleet_a_12k` (`q1_fleet_a_reinit_12000`)**：`actor_uses_context = True`（307D Actor）
- **`fleet_b_12k` (`q1_fleet_b_reinit_12000`)**：`actor_uses_context = False`（291D Actor）

---

## 2. 配对定量结果对比

### 2.1 稳态运控、运动自然度与刷新跳变（8 组 DR 预设均值）

| 指标 | `noenc_6k` (无 Enc 基线) | **`fleet_a_12k` (方案 A 重训)** | **`fleet_b_12k` (方案 B 重训)** | 胜出方 |
|---|---:|---:|---:|---|
| 8 预设 `maxFall` | `0.00` | **`0.00`** | **`0.00`** | 平手（全零摔倒） |
| 8 预设 `vx / vy / wz RMSE` | `0.0495 / 0.0386 / 0.0859` | `0.0452 / 0.0242 / 0.0551` | **`0.0400 / 0.0223 / 0.0520`** | Fleet-B 稳态微优（`~5–11%`） |
| **动作变化率 `Mean / P95 / P99`** | `0.365 / 0.812 / 1.148` | **`0.389 / 0.849 / 1.108`** | `0.435 / 0.957 / 1.183` | **Fleet-A 明显更平顺（Mean -11%, P95 -11%）** |
| **关节加速度 / Jerk RMS** | `16.5 / 1062` | **`18.1 / 1103`** | `21.7 / 1367` | **Fleet-A 显著更柔和（Jerk -19%）** |
| **刷新 / 保持动作比** | `0.99×` (pseudo) | **`1.05×`** (`1.04×` nom) | `1.01×` (`1.11×` nom, pseudo) | 均已达标（无跳变） |
| 隔离 Context 替换 `Δa` | `0.000` | `0.063`（极小平滑调制） | **`0.000`**（结构零依赖） | Fleet-B 结构归零 |
| **足端打滑 `foot_slip (m/s)`** | `0.230` | **`0.190`**（全场最低） | `0.253` | **Fleet-A 显著更低（-25%）** |
| **躯干 Roll / Pitch 波动 (°)** | `1.35 / 0.87` | **`0.66`** / `0.84` | `0.72` / **`0.32`** | 均大幅优于 `noenc_6k` |
| **左右摆速对称比 `svR`** | `1.26` | **`1.12`**（`1.09` nom） | `1.21`（`1.25` nom） | **Fleet-A 更对称** |
| 统一固定 AMP 分 (`sAMP` nom) | `0.508` | **`0.294`** | `0.234` | **Fleet-A 更高** |

### 2.2 动态连续切指（`forward → lateral → turn → backward`）

| 动力学工况 | `noenc_6k` (`vx / vy / wz`) | **`fleet_a_12k` (`vx / vy / wz`)** | `fleet_b_12k` (`vx / vy / wz`) | 胜出方 |
|---|---:|---:|---:|---|
| `nominal` | `0.1472 / 0.0729 / 0.1141` | **`0.1056 / 0.0456 / 0.0619`** | `0.1272 / 0.0527 / 0.0632` | **Fleet-A 全面胜出（vx -17%）** |
| `torso_payload` | `0.1275 / 0.0553 / 0.1263` | **`0.1098 / 0.0419 / 0.0658`** | `0.1252 / 0.0534 / 0.0762` | **Fleet-A 全面胜出（vy -22%, wz -14%）** |
| `heldout_heavy_combined` | `0.1246 / 0.0665 / 0.1807` | **`0.1120 / 0.0540 / 0.1108`** | `0.1252 / 0.0575 / 0.1171` | **Fleet-A 全面胜出（vx -11%）** |

### 2.3 World Model 精度与 Off-Policy 分布漂移诚实分析

| 评估分布 | 模型 | `nominal` h24 (`h / v / qj`) | `torso_payload` h24 (`h / v / qj`) | `heldout_heavy` h24 (`h / v / qj`) |
|---|---|---|---|---|
| **On-policy 留出轨迹**（自身策略采集） | **`fleet_a_12k`** | **`0.86mm / 0.0159 / 0.0112`** | **`0.88mm / 0.0144 / 0.0110`** | `1.00mm / 0.0226 / 0.0135` |
| **On-policy 留出轨迹**（自身策略采集） | **`fleet_b_12k`** | `1.12mm / 0.0184 / 0.0106` | `0.98mm / 0.0166 / 0.0107` | **`0.94mm / 0.0198 / 0.0104`** |
| **Off-policy 共享轨迹**（旧 `v1_6k` 采集） | **`fleet_a_12k`** | `h=4.31mm, v=0.0535, qj=0.0247` (`SNR=1.27`) | — | — |
| **Off-policy 共享轨迹**（旧 `v1_6k` 采集） | **`fleet_b_12k`** | `h=4.90mm, v=0.0931, qj=0.0325` (`SNR=0.86`) | — | — |

**重要工程发现（如实披露）**：
1. **两者均保留了极高精度的 On-policy 24 步 World Model**（`0.86–1.12 mm`, `0.014–0.023 m/s`，想象-真实奖励差 `img_gap = +0.013 / +0.018`），且在 `v1_6k` 采集的旧轨迹集上出现明显 **off-policy 分布漂移**（因重初始化 Actor 改变了步态运动学分布，256 步在线环缓冲迅速被新步态覆盖，导致 WM 遗忘旧步态区域）。
2. **Fleet-B 为何动作更硬、Jerk 更高（`1367 vs 1103`）且动态切指全面落后于 Fleet-A？**
   - 当 Actor 无法直接获取干净的 16D `z_dyn` 时，仅凭 4 帧（`0.08 s`）本体感知历史的 291D 策略必须在多动力学 DR 环境下依靠**更高增益的反馈纠偏**才能维持跟踪，导致 `actRate`（`0.435 vs 0.389`）、`jerk`（`+24%`）、`foot_slip`（`+33%`）全面偏高，且在视频中呈现微蹲、双臂外展僵硬姿态；
   - 反观 `fleet_a_12k`，在 V2a 消除 `z_dyn` 相位跳变后（`ratio = 1.04×`, `swap = 0.061`），Actor 以极轻柔的前馈动力学调制替代高增益反馈，从而在**自然度、柔顺度、抗打滑、动态切指与 off-policy WM 泛化**上全面反超 Fleet-B。

---

## 3. P3 最终裁决

**在 `z_dyn` 经过时序一致性净化并重初始化 Actor 后，方案 A（`fleet_a_12k`）在控制柔顺度、视觉自然度、动态切指适应性与 off-policy WM 保持上均明确优于方案 B（`fleet_b_12k`）**。方案 B 并非不可行（仍达到 `0%` 摔倒与高精度 on-policy WM），且部署端无需运行 Encoder ONNX（2 输入极简接口），适合作为无力矩/加速度计传感通道时的**轻量化降级备选**；但对于未来百机持续学习与大范围动力学迁移，**保留干净的 Actor Direct Context（方案 A）具备明确且不可替代的收益**。
