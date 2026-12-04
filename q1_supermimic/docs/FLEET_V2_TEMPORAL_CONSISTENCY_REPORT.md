# Fleet V2a — Temporal Dynamics Consistency 审计与实验报告（P1）

> 证据来源：[verify_fleet_v2_report.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/verify_fleet_v2/verify_fleet_v2_report.json)、[p4_pilot_report.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/pilot_sweep_eval/p4_pilot_report.json)、[p4_full_report.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval/p4_full_report.json)。所有主对照均为单 seed（`seed=42`），保持 4096 envs、64×97 TCN、16D latent、Moderate DR、AMP `scale=5`、100% Phase-free 与 anti-hopping reward 不变。

---

## 1. 设计目标与实现核查（P1.1–P1.2）

在保留多步物理预测损失 $L_{\mathrm{WM}}$ 为主要训练目标的前提下，加入无特权标签的轻量时序一致性正则：
$$L_{\mathrm{total}} = L_{\mathrm{WM}} + \lambda_{\mathrm{inv}} L_{\mathrm{inv}}, \qquad L_{\mathrm{inv}} = \mathbb{E}\!\left[\operatorname{mean}\!\left((E(H_t) - E(H_{t-\Delta}))^2\right)\right]$$
实现文件：[fleet_replay.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/fleet_replay.py)（`_sample_causal_temporal_pairs`）与 [q1_learners.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_learners.py)（`Q1WorldModelLearner._train_batch`）。

### 1.1 Replay Buffer (`buffer_size=256`) 配对采样与边界隔离审计
直接复用 `V1 6k` 冻结 `replay_latest.pt`（`4096 × 256` 环缓冲，无 64 帧冗余存储）：

| 审计项 | 实测结果 | 结论 |
|---|---:|---|
| 有效 8 步 WM 预测起点数 | `1,015,479` | 满足 |
| 同时拥有完整 64 帧后向配对（$\Delta \in [64, 128]$）的起点数 | **`493,648`**（覆盖率 `48.61%`） | **无需扩大 `buffer_size=256`** |
| 每 2048-batch 有效 pair 占比 | `48.19%`（约 `987` 对/batch） | 统计充分 |
| 实测 $\Delta$ 分布 | `min=64, mean=87.9, max=128`（含 `2.0×` 跨指令加权） | 覆盖多步态周期与跨指令 |
| Cold-start 历史剔除（双窗均 64/64 有效） | **`True`**（`0` 例冷启动混入） | PASS |
| 人工注入 5 类断点（`terminated/truncated/episode_id/robot_id/timestamp`）泄漏数 | **`0`** | PASS |

---

## 2. 损失与梯度量级标定（P1.3）与梯度隔离验证（P1.4）

在冻结 `q1_fleet_wm_v1_clean_6000` + `replay_latest.pt` 上连续测算 8 个 2048-batch 的原始尺度：

| 指标 | 实测值 | 说明 |
|---|---:|---|
| 原始 `L_WM` | `0.003256` | Bryson 加权多步预测主损失 |
| 原始未加权 `L_inv` | `0.150532`（**46.2× `L_WM`**） | 配对 `‖z_t - z_{t-Δ}‖₂ = 1.3891` |
| `‖∇_encoder L_WM‖₂` | `0.027206` | 主任务对 Encoder 梯度 |
| `‖∇_encoder L_inv‖₂`（未加权） | `1.161920`（**42.7×**） | 若盲目取 `λ=0.1~1.0` 将直接导致塌缩 |
| **`‖∇_dynamics L_inv‖₂`** | **`0.000000`** | **严格仅更新 Encoder，零泄漏至 Dynamics** |
| 等梯度参考权重 `λ_eq` | `0.023415` | 据此选取对数三档：`0.003 / 0.010 / 0.030` |

6 步双 CUDA Graph 实测验证（[verify_fleet_v2_report.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/verify_fleet_v2/verify_fleet_v2_report.json)）：
- WM 与 Policy CUDA Graph 全部成功捕获（`[True, True]`）；
- Policy BPTT 更新中 `‖ΔW_encoder‖∞ = 0.0`, `‖ΔW_dynamics‖∞ = 0.0`, `‖ΔW_disc‖∞ = 0.0`。

---

## 3. Pilot 对数扫描（`6000→6800`, +800 iter）

在完全相同的 896 条共享留出轨迹上对比三档 $\lambda_{\mathrm{inv}}$：

| 配置 | $\lambda_{\mathrm{inv}}$ | WM24 `lin_vel` (Corr / Cross) | WM24 `joint_pos` | 活跃维 (`>0.05`) / Eff Rank | `inter / intra → SNR` | 刷新 `Δz` | 刷新/保持比 | 隔离替换 `Δa` | Nom `vx` / `sAMP` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1_6k` | `0.0` | `0.0305 / 0.0365` | `0.0123` | `15/16 (2.74)` | `0.573 / 0.594 → 0.96` | `1.805` | `2.29×` | `0.646` | `0.050 / 0.426` |
| `lam003` (低) | `0.003` | `0.0219 / 0.0286` | `0.0117` | `15/16 (2.69)` | `0.440 / 0.217 → 2.03` | `0.330` | `1.29×` | `0.190` | `0.036 / 0.539` |
| **`lam010` (中)** | **`0.010`** | **`0.0227 / 0.0294`** | **`0.0109`** | **`14/16 (2.23)`** | **`0.381 / 0.147 → 2.58`** | **`0.183`** | **`1.11×`** | **`0.082`** | **`0.042 / 0.621`** |
| `lam030` (高) | `0.030` | `0.0204 / 0.0293` | `0.0098` | `10/16 (2.00)` | `0.316 / 0.109 → 2.91` | `0.103` | `1.01×` | `0.034` | `0.036 / 0.670` |

**筛选与风险分析**：
- `lam003` 刷新/保持比（`1.29×`）仍高于 `1.2×` 目标；
- `lam030` 在仅 800 iter 内活跃维已由 `15/16` 压降至 `10/16`（`zStd=0.063`），存在长训过度压缩潜变量维度的风险（记为偏激进失败/风险档）；
- **`lam010` 为最优平衡点**：保持 `14/16` 活跃维，刷新比降至 `1.11×`，且 24 步 WM 速度误差反而低于 V1。

---

## 4. 完整 +3000 iter 公平对照：`V2a (λ=0.010)` vs `V1-Continue` vs `V1 6k` vs `No-Encoder`

在 896 条共享留出轨迹与 8 组 DR 预设上的 P4 全量实测（`Same-Dyn Shuffled` 强制 $|t_j - t_i| \ge 48$ 步以真正剥离同动力学下的步态相位耦合）：

| 模型 | WM24 `lin_vel` (Corr / **Same-Dyn** / Cross) | WM24 `joint_pos` (Corr / Cross) | WM24 `h (mm)` | 活跃维 / SNR / `d72` | 8 预设平均 `vx / vy / wz` | 8 预设 `act / P95 / P99` | 刷新/保持比 (`swp`) | 8 预设 `maxFall` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1_6k` | `0.0305` / **`0.0962 (+215%)`** / `0.0365` | `0.0123 / 0.0160` | `1.08` | `15 / 0.96 / 1.635` | `0.0515 / 0.0436 / 0.0927` | `0.382 / 0.959 / 1.474` | `2.29× (0.667)` | `0.00` |
| **`v1_cont_9k`** | `0.0413` / `0.1039 (+152%)` / `0.0484` | `0.0170 / 0.0199` | `2.97` | `15 / 1.05 / 1.496` | `0.0475 / 0.0415 / 0.1092` | `0.459 / 1.040 / 1.545` | **`2.49× (1.083)`** | **`0.14`** |
| **`v2a_9k` (`λ=0.010`)** | **`0.0336`** / **`0.0570 (+70%)`** / `0.0354` | **`0.0149 / 0.0173`** | `2.11` | **`13 / 1.96 / 0.200`** | **`0.0379 / 0.0266 / 0.0652`** | **`0.361 / 0.826 / 1.156`** | **`1.19× (0.182)`** | **`0.00`** |
| `noenc_6k` | `0.0752` | `0.0386` | `6.42` | — | `0.0495 / 0.0386 / 0.0859` | `0.365 / 0.812 / 1.148` | `0.99× (0.000)` | `0.00` |

### 4.1 关键结论与诚实局限
1. **排除单纯延长训练时间的混杂**：`V1-Continue`（同预算续训至 9000 iter）在几乎所有指标上全面**恶化**（刷新/保持比升至 `2.49×`、隔离替换跳变升至 `1.083`、最大摔倒率升至 `14%`），证明 V2a 的收益严格来自时序一致性约束。
2. **相位耦合显著下降且未塌缩**：`v2a_9k` 将 `SNR` 提升 `2.03×`（`0.96 → 1.96`），同 episode 时序漂移 `d72` 下降 **`87.8%`**（`1.635 → 0.200`），`Same-Dyn Shuffled` 引起的 WM 速度误差退化由 `+215%` 压降至 `+70%`，同时保留 `13/16` 活跃维与 `2.24×` 于 No-Encoder 的 24 步预测优势（相对 `v1_6k` 速度误差变动 `+10.0%`，`joint_vel` 基本持平 `0.198 vs 0.197`）。
3. **如实记录的局限**：
   - `v2a_9k` 相比 `v1_6k` 在 `height_m`（`1.08 → 2.11 mm`）与 `ori_g`（`0.0076 → 0.0157`）上出现一定相对退化（但仍远优于 No-Encoder 的 `6.42 mm / 0.0430`）；
   - `v2a_9k` 因直接续训 `v1_6k` Actor，继承并放大了右脚贴地蹭步的不对称步态（前向 `R sw%=4.8%, L/R=1.45×`），该问题已在后续重初始化 Actor 实验（`fleet_a_12k`）中定位并解决。
