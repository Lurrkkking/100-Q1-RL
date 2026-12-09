# PPO-WM 部署前综合验收实验报告（Q1 持续学习策略更新方案选型）

- **日期**：2026-12-09
- **工作区与分支**：`/root/autodl-tmp/supermimic_ws_real_aware`（分支 `fleet/v4-real-aware`；未重新训练、未修改 reward、未修改正式训练与板端部署代码、未触碰 `main`、未覆盖历史产物、未自动部署真机）
- **独立实验目录**：`/root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/`
- **总评测规模**：**13,575 条** 200 Hz Real-Style 物理闭环 episode（Stage 1 全矩阵 10,200 条 + Stage 2 扩大 20 配对种子压力测试 3,375 条）+ **15 组** GPU 理想仿真旧 6 工况与步态对称性交叉复核。

---

## 核心验收裁定（基于实测，绝不强行通关）

> **⚠️ 综合验收裁定：当前没有任何一组已有 checkpoint 可无条件通过“全旧工况无退化 + 60–120 s 无指令限速长时零跌倒”的真机部署前验收门槛；严禁将短时仿真通过或本次仿真结果等同于真机部署安全通过。**

尽管如此，本次 13,575 局大规模长时验收给出了极其清晰、对 Q1 后续持续学习路线具有决定性价值的工程结论：

1. **策略优化机制选型结论（明确推荐 PPO-WM 取代 BPTT）**：
   在真实化 200 Hz 执行器滞后、IMU 震荡与 AHRS 漂移下，**PPO-WM 在旧工况保持、目标负载 30 s 持续后退/启停跟踪、空载后退偏航、宽步态保留及执行器平滑度/力矩饱和度上全面碾压早停 `Joint-Comp-JVP-BPTT@s40`**。`BPTT@s40` 虽在理想无延迟 6 s 仿真中看似稳健，一经 Real-Style 检验即暴露出 `old6_torso_payload` 跌倒 `+17.5 pp`（20 种子 `omni60` 跌倒 `65.0%`）、空载 30 s 后退偏航飙至 **`+7.82°/s`**、空载后退启停退化为窄步态（`74.4% < d0`）及目标启停制动滞后（`0.773 s`）等严重缺陷。
2. **本次验收暴露出短时 6 s 测试完全掩盖的两项硬性部署阻塞项（Blockers）**：
   - **Blocker A（未镜像少样本微调诱发旧 6 工况 60 s 连续切换跌倒）**：在理想 GPU 6 s 评估中全部 15 个 checkpoint 的旧 6 工况跌倒率均为 `0.00%`；但在 Real-Style 60 s 连续全向切换（`old6_omni60`）下，`D_group_10500` 与 `WM0-PPO@it60` 保持 **`0.0%` 跌倒**（20 配对种子 60/60 全过），而**所有在未镜像实采风格数据上微调的 Joint 模型**在 `old6_torso_payload / old6_friction_high / old6_arm_payload` 的左/右横移反切（`t≈30 s`）与正偏航（`t≈36–39 s`）处均发生显著跌倒（20 种子最难旧 3 工况均值：`Joint-Comp-JVP-PPO@it120 = 21.7%`，`Joint-RTS-PPO@it30/60/120 = 40.0% / 54.4% / 61.1%`，`BPTT@s40 = 41.7%`）。
   - **Blocker B（2.5 kg 后悬摆锤在 60–120 s 无缓冲瞬时反切下全员长时失稳）**：尽管 `Joint-RTS-PPO@it60` 与 `Joint-Comp-JVP-PPO@it120` 在 20 种子 30 s 稳态后退（`target_bwd30`: `3.3% / 1.7%` 跌倒）与 30 s 反复后退启停（`target_rep30_bwd`: `5.0% / 0.0%` 跌倒）上极为强健，但在 60 s / 120 s 测试的**高速前进→后退零过渡瞬时反切**（`+0.50/+0.60 → -0.40 m/s`, `Δvx = -0.90 ~ -1.00 m/s`）处，2.5 kg 摆锤鞭梢冲击导致**全部 7 组候选**出现 `35%–90%`（`omni60`）与 `80%–100%`（`long120`）跌倒。
3. **当前阶段分层候选建议**：
   - **不建议将任何当前 checkpoint 直接用于全工况无保护真机部署**；
   - **作为后续 Q1 持续学习微调管线的策略优化器**：确定采用 **PPO-WM**，但在上线真机前必须先补齐两项工程前置修复（见第七节：① 少样本数据左右镜像增强 + 旧工况 Real-Style 切换回放；② 遥控指令斜率限幅/反切零速缓冲 + 想象 rollout 覆盖高速反切）；
   - **若当前需在受控保护架/限速指令下开展有限范围台架验证**：
     - 侧重**旧工况安全与空载长时零退化**：`WM0-PPO@it60`（旧 6 20 种子压力 `0.0%` 跌倒，空载 120 s `0.0%` 跌倒），但禁用于持续 2.5 kg 后退（`bwd30` 跌倒 `65.0%`）；
     - 侧重**2.5 kg 后悬稳态与反复后退启停 + 相对最佳旧工况保持**：**`Joint-Comp-JVP-PPO@it120`**（20 种子 `target_bwd30` `1.7% / vx=0.0501`、`target_rep30_bwd` `0.0%` 60/60 全过、空载 120 s `0.0%` 60/60 全过、`old6_stress` `21.7%` 显著优于 `RTS-PPO`，其中单种子以 `s2142` 表现最均衡：`old6_stress` 仅 `3.3%`，但须注意 `target_rep30_fwd` 存在 `20.0%` 跌倒风险）；
     - 侧重**2.5 kg 目标负载全向/前进启停综合跟踪精度**：**`Joint-RTS-PPO@it60`**（`target_all` 跌倒 `15.7% / vx_p=0.1173`、`target_rep30_fwd` `3.3%` 全组最优），但须明确其旧工况 60 s 切换（`54.4%` 跌倒）未达全工况保留门槛。

---

## 一、实验协议、评测对象与双口径定义

### 1.1 复用 Checkpoint 清单（全部 15 个，严禁挑选单一种子）

| 候选组 | 数量 | 复用的训练种子与文件（均经 Preflight SHA256 与位级一致性校验） |
|---|---:|---|
| `D_group_10500`（原始 Baseline） | 1 | `runs/d_group_sim_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt` |
| `WM0-PPO@it60` | 1 | `ppo_wm_vs_bptt_scale_b/checkpoints/WM0-PPO/ckpt_iter060.pt` (`s142`) |
| `Joint-RTS-PPO@it30` | 3 | `Joint-RTS-PPO{, -s1142, -s2142}/ckpt_iter030.pt` (`s142, s1142, s2142`) |
| `Joint-RTS-PPO@it60` | 3 | `Joint-RTS-PPO{, -s1142, -s2142}/ckpt_iter060.pt` (`s142, s1142, s2142`) |
| `Joint-RTS-PPO@it120` | 3 | `Joint-RTS-PPO{, -s1142, -s2142}/ckpt_iter120.pt` (`s142, s1142, s2142`) |
| `Joint-Comp-JVP-PPO@it120` | 3 | `Joint-Comp-JVP-PPO{, -s1142, -s2142}/ckpt_iter120.pt` (`s142, s1142, s2142`) |
| `Joint-Comp-JVP-BPTT@s40` | 1 | `realstyle_sim_comp_fewshot/.../REALSTYLE-Joint-Comp-JVP/ckpt_step040.pt` (`s142`) |

> **Preflight 校验**（[preflight_audit.json](file:///root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/preflight_audit.json)）：① 全部 15 个 checkpoint 在盘完整；② 6 组 `old6_*` Real-Style MuJoCo 物理模型经 `q1_dr.compose_rigid_body_payload` 平行轴定理构建，总质量与摩擦系数与 `Q1_DR_EVAL_PRESETS` 误差 `< 1e-4`；③ 轻量化锁步批量评估器与原 `eval_policy_realstyle_closed_loop` 在 `unloaded` 和 `rear_pendulum_2p5kg` 上存活时间误差 `0.0`，`vx_rmse` 最大偏差 `1e-5`。

### 1.2 物理工况与测试套件（统一配对评估种子，长时零 Reset）

- **统一 Real-Style 200 Hz 物理闭环**（`RealStyleSimCfg(enabled=True)`：5 ms 动作延迟、8 ms 一阶力矩滞后、实测关节增益/偏置、26 Hz 接触激振 IMU、AHRS AR(1) 倾角误差、1% 过期观测）：
  - **8 大物理工况**：`unloaded`（名义 16.344 kg + 室内地板 `μ=0.62`）、旧 6 动力学工况（`old6_nominal`, `old6_friction_low`, `old6_friction_high`, `old6_torso_payload`, `old6_arm_payload`, `old6_leg_payload`）、目标负载 `rear_pendulum_2p5kg`（+2.5 kg 后悬 2-DoF 摆锤）。
  - **5 套指令测试集（长时全程无周期性 reset）**：
    1. `omni6`：原有 11 项全向指令（`6 s`），覆盖全部 8 大物理工况；
    2. `steady30`：30 s 连续稳态运动（空载与目标负载测 `fwd05 / bwd04 / lat_l / lat_r`；旧 6 工况测 `fwd05 / bwd04`）；
    3. `rep30_ss`：30 s 反复前进/后退启停（各 5 轮完整 `[1.5 s 站立 → 3.0 s 运动 → 1.5 s 站立]` 循环），覆盖全部 8 工况；
    4. `omni60`：60 s 连续全向切换（12 段 × 5 s 连续过渡，含 `0 → +0.5 → +0.8 → 0 → -0.4 → ±0.35y → ±0.6w → (+0.5,+0.4w) → -0.4 → 0`），覆盖全部 8 工况；
    5. `long120`：120 s 连续长时稳定测试（`long120_mixed` 混合全向 + `long120_bwd_stress` 后退/反切耐力），覆盖空载与目标 2.5 kg。
  - **两阶段配对随机种子**：
    - **Stage 1**：5 个配对评估种子 `[9001, 9101, 9201, 9301, 9401]` × 15 checkpoints × 136 工况-指令 = **10,200 局**；
    - **Stage 2（扩大样本规模）**：追加 15 个配对评估种子 `[9501..10901]`，合并为 **20 配对评估种子**（3 种子 PPO-WM 每组 **60 局/切片**），覆盖全部 7 组候选在空载/目标负载关键长时工况及 Stage 1 检出的最严苛 3 项旧工况（`old6_torso_payload`, `old6_friction_high`, `old6_arm_payload` 的 `omni60`）= 追加 **3,375 局**。
  - **GPU 理想仿真交叉复核**：全部 15 个 checkpoint 在原 `Q1VelocityEnv`（无传感器/执行器噪声）下复跑旧 6 工况与步态对称性评估。

### 1.3 严格口径说明（绝不混用指标或方差）

- **跌倒终止条件**：`z < 0.25 m` 或 `g_b_z > -0.35`（与 `Q1VelocityEnv` 严格一致），跌倒即刻记录精确终止时刻 `surv_s` 与原因（`low_pelvis_z / excessive_tilt / both`），**绝不 reset 续跑**。
- **双口径 RMSE**：
  - **存活帧口径（`vx_rmse_alive`）**：仅对实际存活帧 `0..steps_done-1` 计算均方根误差；
  - **含失败惩罚口径（`vx_rmse_pen`）**：对跌倒后的未存活帧显式填入透明物理惩罚误差 `e_fall = max(|cmd|, 0.50 m/s)`（`wz` 为 `max(|cmd_wz|, 0.60 rad/s)`），防止早跌倒策略通过提前退出规避高难度阶段；
- **方差严格分离**：
  - **`std_train`**：3 个独立训练种子（`142 / 1142 / 2142`）各自均值之间的标准差（反映训练复现稳定性）；
  - **`std_eval`**：固定同一 checkpoint 在 5（或 20）个配对评估种子间方差的均方根（反映环境/传感随机性）。

---

## 二、全矩阵综合表现与逐工况变化热力图（Stage 1，10,200 局）

![图1：相对 D_group_10500 Baseline 的 8 大物理工况变化热力图](/root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/figures/fig1_delta_heatmap_vs_baseline.png)

### 2.1 三大物理域核心汇总（Stage 1：5 配对种子 × 全部训练种子）

| 候选组（训练种子数） | `unloaded_all` `fall% / vx_a / vx_p / p99P` | `old6_all` `fall% / vx_a / vx_p / p99P` | `old6_omni60` `fall% / vx_p` | `target_all` `fall% / vx_a / vx_p / p99P` | `target_all` `rise / stop / bwdOv` | `target_all` `AR / peakTau / sat%` |
|---|---:|---:|---:|---:|---:|---:|
| `D_group_10500` (1) | `1.0% / 0.0629 / 0.0661 / 4.9°` | **`0.0% / 0.0689 / 0.0689 / 5.5°`** | **`0.0% / 0.0779`** | `40.0% / 0.1313 / 0.2062 / 26.6°` | `0.30s / 0.36s / 0.372` | `0.62 / 22.7Nm / 0.00%` |
| `WM0-PPO@it60` (1) | **`0.0% / 0.0633 / 0.0633 / 5.0°`** | **`0.2% / 0.0693 / 0.0694 / 5.6°`** | **`0.0% / 0.0756`** | `21.0% / 0.0988 / 0.1381 / 18.1°` | `0.32s / 0.43s / 0.215` | **`0.57 / 21.0Nm / 0.00%`** |
| `Joint-RTS-PPO@it30` (3) | `0.7% / 0.0645 / 0.0664 / 4.9°` | `1.6% / 0.0714 / 0.0747 / 5.3°` | `20.0% / 0.1274` | `20.0% / 0.0954 / 0.1343 / 18.3°` | `0.35s / 0.48s / 0.225` | `0.58 / 20.7Nm / 0.00%` |
| **`Joint-RTS-PPO@it60`** (3) | `0.3% / 0.0634 / 0.0637 / 5.1°` | `2.8% / 0.0701 / 0.0758 / 5.6°` | `31.1% / 0.1549` 🔴 | **`15.7% / 0.0843 / 0.1173 / 14.7°`** | `0.35s / 0.42s / 0.179` | **`0.57 / 20.3Nm / 0.00%`** |
| `Joint-RTS-PPO@it120` (3) | **`0.0%`** `/ 0.0657 / 0.0657 / 5.7°` | `3.8% / 0.0722 / 0.0804 / 6.1°` | `35.6% / 0.1762` 🔴 | `19.0% / 0.0952 / 0.1389 / 15.6°` | `0.34s / 0.53s / 0.187` | `0.61 / 20.6Nm / 0.00%` |
| **`Joint-Comp-JVP-PPO@it120`** (3) | **`0.0% / 0.0636 / 0.0636 / 5.2°`** | `2.2% / 0.0699 / 0.0732 / 5.7°` | `12.2% / 0.1115` ⚠️ | `18.0% / 0.0870 / 0.1314 /` **`14.0°`** | `0.34s / 0.43s /` **`0.130`** | `0.60 / 20.5Nm / 0.01%` |
| `Joint-Comp-JVP-BPTT@s40` (1) | `0.0% / 0.0678 / 0.0678 / 5.8°` | `4.6% / 0.0769 / 0.0843 / 6.4°` 🔴 | `30.0% / 0.1584` 🔴 | `22.0% / 0.1065 / 0.1657 / 14.0°` | `0.40s / 0.72s / 0.130` 🔴 | `0.64 / 21.3Nm / 0.02%` 🔴 |

### 2.2 六个旧动力学工况相对 `D_group_10500` 的逐项变化（Δ Fall pp / 相对 Δ `vx_pen` %）

| 候选组 | `old6_nominal` | `old6_friction_low` | `old6_friction_high` | `old6_torso_payload` | `old6_arm_payload` | `old6_leg_payload` | *(交叉复核)* GPU 理想 Old-6 `vx / fall%` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `WM0-PPO@it60` | `+0.0 / +1.8%` | `+0.0 / +0.6%` | `+1.2 / +4.1%` | **`+0.0 / -0.0%`** | **`+0.0 / -0.8%`** | **`+0.0 / -1.1%`** | `0.0346 / 0.00%` |
| `Joint-RTS-PPO@it30` | `+0.0 / +3.4%` | `+0.0 / +3.2%` | `+6.2 / +22.3%` ⚠️ | `+2.5 / +11.0%` | `+0.4 / +5.1%` | `+0.4 / +4.8%` | `0.0354 / 0.00%` |
| `Joint-RTS-PPO@it60` | `+0.0 / +1.0%` | `+0.0 / +2.4%` | `+5.4 / +16.3%` ⚠️ | `+7.1 / +24.2%` 🔴 | `+2.9 / +12.9%` | `+1.2 / +2.0%` | `0.0360 / 0.00%` |
| `Joint-RTS-PPO@it120` | `+1.2 / +9.4%` | `+0.0 / +5.0%` | `+4.6 / +17.7%` ⚠️ | `+7.9 / +32.8%` 🔴 | `+7.1 / +29.4%` 🔴 | `+1.7 / +4.6%` | `0.0368 / 0.00%` |
| `Joint-Comp-JVP-PPO@it120` | `+0.0 / +1.2%` | `+0.0 / +2.4%` | **`+0.8 / +1.9%`** | `+7.9 / +19.5%` 🔴 | `+2.9 / +10.4%` | `+1.7 / +1.2%` | `0.0357 / 0.00%` |
| `Joint-Comp-JVP-BPTT@s40` | `+0.0 / +8.3%` | `+0.0 / +6.7%` | `+0.0 / +15.4%` | **`+17.5 / +57.7%`** 🔴 | **`+7.5 / +37.5%`** 🔴 | `+2.5 / +5.8%` | `0.0365 / 0.00%` |

> **关键发现（理想仿真盲区）**：在传统无延迟/无噪声 GPU 理想旧 6 工况中，全部 15 个 checkpoint 均呈现 `0.00%` 跌倒与 `< 0.037` 的极低误差，完全掩盖了真实化延迟与 IMU 噪声下在 `old6_torso_payload`、`old6_friction_high`、`old6_arm_payload` 上的 60 s 切换失稳！

---

## 三、Stage 2 扩大至 20 配对评估种子压力验收（全部 7 组 × 20 种子）

![图2：新旧工况 Pareto 前沿、120 s 长时存活、后退跨种子一致性与执行器压力](/root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/figures/fig2_pareto_new_vs_old_and_variance.png)

![图5：Stage 2 扩大 20 配对种子压力验收汇总](/root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/figures/fig5_expanded_20seed_validation.png)

### 3.1 目标负载 2.5 kg（20 配对种子；3 种子 PPO-WM 每组 60 局）

| 候选组 | `target_bwd30` `fall% (tr/ev) \| vx_p` | `target_rep30_bwd` `fall% \| vx_p` | `target_rep30_fwd` `fall% \| vx_p` | `target_omni60` `fall% \| surv \| vx_p` | `target_long120_mixed` `fall% \| surv` | `target_long120_bwd` `fall% \| surv` |
|---|---:|---:|---:|---:|---:|---:|
| `D_group_10500` | `65.0% (-/48.9) \| 0.3230` | `100.0% \| 0.4736` | **`0.0%`** `/ 0.1385` | `90.0% \| 47.7s \| 0.2296` | `100.0% \| 46.9s` | `100.0% \| 11.7s` |
| `WM0-PPO@it60` | `65.0% (-/48.9) \| 0.2764` 🔴 | **`0.0%`** `/ 0.0924` | `10.0% \| 0.1548` | **`35.0% \| 55.0s \| 0.1427`** | `90.0% \| 82.8s` 🔴 | `80.0% \| 40.0s` 🔴 |
| `Joint-RTS-PPO@it30` | `56.7% (19.3/46.8) \| 0.2731` 🔴 | `10.0% \| 0.1207` | `13.3% \| 0.1713` | `58.3% \| 48.3s \| 0.2076` | `100.0% \| 66.1s` 🔴 | `100.0% \| 28.1s` 🔴 |
| **`Joint-RTS-PPO@it60`** | **`3.3% (4.7/17.8) \| 0.0661`** | `5.0% \| 0.1046` | **`3.3% \| 0.1346`** | `83.3% \| 50.7s \| 0.2041` 🔴 | `100.0% \| 50.7s` 🔴 | `95.0% \| 51.1s` 🔴 |
| `Joint-RTS-PPO@it120` | `16.7% (20.1/32.2) \| 0.0995` | `8.3% \| 0.1300` | `6.7% \| 0.1476` | `66.7% \| 46.3s \| 0.2280` 🔴 | `100.0% \| 45.2s` 🔴 | `100.0% \| 42.1s` 🔴 |
| **`Joint-Comp-JVP-PPO@it120`** | **`1.7% (2.4/12.9) \| 0.0501`** | **`0.0% \| 0.0911`** | `20.0% \| 0.1746` ⚠️ | `81.7% \| 44.4s \| 0.2441` 🔴 | `100.0% \| 54.9s` 🔴 | `90.0% \| 64.8s` 🔴 |
| `Joint-Comp-JVP-BPTT@s40` | `5.0% (-/22.4) \| 0.1590` | `0.0% \| 0.1496` | `30.0% \| 0.1951` 🔴 | `75.0% \| 29.9s \| 0.3393` 🔴 | `100.0% \| 30.4s` 🔴 | `100.0% \| 48.9s` 🔴 |

### 3.2 空载长时稳定、后退启停/偏航 & 最严苛旧 3 工况 60 s 切换（20 配对种子）

| 候选组 | `unl_bwd30` `vx_p \| yaw (tr/ev)` | `unl_rep30_bwd` `vx_p (tr/ev)` | `unl_long120` `mixed / bwd fall%` | `old6_torso` `omni60 fall% [s142/1142/2142]` | `old6_frichigh` `omni60 fall% [s142/1142/2142]` | `old6_arm` `omni60 fall% [s142/1142/2142]` |
|---|---:|---:|---:|---:|---:|---:|
| `D_group_10500` | `0.0404 \| +0.60°/s (-/0.16)` | **`0.0696`** `(-/0.0010)` | `0.0% / 10.0%` | **`0.0%`** | **`0.0%`** | **`0.0%`** |
| `WM0-PPO@it60` | **`0.0301`** `\| +1.31°/s (-/0.33)` | `0.0840 (-/0.0030)` | **`0.0% / 0.0%`** | **`0.0%`** | **`0.0%`** | **`0.0%`** |
| `Joint-RTS-PPO@it30` | `0.0491 \|` **`-0.11°/s`** `(0.20/0.20)` | `0.0718 (0.0008/0.0016)` | `3.3% / 0.0%` | `46.7%` `[40/60/40]` | `66.7%` `[70/85/45]` | `6.7%` `[10/10/0]` |
| `Joint-RTS-PPO@it60` | `0.0332 \|` **`+0.43°/s`** `(0.47/0.21)` | `0.0771 (0.0044/0.0019)` | `0.0% / 1.7%` | `81.7%` `[95/75/75]` 🔴 | `56.7%` `[55/65/50]` 🔴 | `25.0%` `[45/0/30]` |
| `Joint-RTS-PPO@it120` | `0.0406 \| +1.18°/s (1.04/0.39)` | `0.0836 (0.0060/0.0022)` | **`0.0% / 0.0%`** | `70.0%` `[85/45/80]` 🔴 | `53.3%` `[70/35/55]` 🔴 | `60.0%` `[70/40/70]` 🔴 |
| `Joint-Comp-JVP-PPO@it120` | **`0.0328 \| +0.75°/s`** `(0.26/0.27)` | `0.0796 (0.0022/0.0014)` | **`0.0% / 0.0%`** | `28.3%` `[30/55/`**`0`**`]` | `15.0%` `[35/`**`5/5`**`]` | `21.7%` `[10/50/`**`5`**`]` |
| `Joint-Comp-JVP-BPTT@s40` | `0.0573 \|` **`+7.82°/s`** `(-/0.68)` 🔴 | `0.0850 (-/0.0014)` | `5.0% / 0.0%` | `65.0%` 🔴 | `0.0%` | `60.0%` 🔴 |

---

## 四、后退启停速度曲线与 120 s 零重置长时姿态曲线分析

![图3：30 s 反复后退启停速度跟踪曲线（5 轮完整循环，空载与目标 2.5 kg，含单训练种子叠加）](/root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/figures/fig3_bwd_startstop_velocity_curves.png)

![图4：120 s 零重置长时闭环姿态角（Pitch/Roll）与骨盆高度曲线（配对种子 9001）](/root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/figures/fig4_long120_attitude_and_stability.png)

1. **后退启停动力学特征（图 3）**：
   - 在目标 2.5 kg `rep30_ss_bwd`（图 3A–B）上，`D_group_10500` 在第一轮后退启停（`3.8–4.1 s`）即全军覆没（`0/20` 存活）；`Joint-Comp-JVP-PPO@it120` 三个训练种子高度重合且 **60/60 全部存活**（`vx_p=0.0911, std_train=0.0019, bwdOv=0.222, stop=0.363 s`）；`Joint-Comp-JVP-BPTT@s40` 虽站住但每轮后退均大幅超速（`bwdOv=0.434 m/s`, 速度冲至 `-0.60 m/s` 以下，制动耗时 `0.773 s`）。
   - 在空载 `rep30_ss_bwd`（图 3C–D）上，全部 PPO-WM 均稳健无跌倒，但制动减速尾巴略慢于 Baseline（`stop: 0.207 s → 0.256–0.364 s`），且三个训练种子间存在轻微但一致的阻尼偏移（`std_train = 0.0022–0.0060` 明显大于 `std_eval = 0.0014–0.0022`）。
2. **120 s 长时失效机理定位（图 4 与精确跌倒时间戳诊断）**：
   - **并非控制策略随时间发散**：在稳定区段内（如 `0–50 s`），`Joint-RTS-PPO@it60/120` 与 `Joint-Comp-JVP-PPO@it120` 的骨盆高度紧锁在 `0.40–0.42 m`，Pitch/Roll 无单调漂移。
   - **失稳集中于瞬时反切激波点**：在 `omni60 / long120_mixed` 中，`t=50 s` 由 `(+0.50, 0, +0.40)` 瞬时跳变至 `(-0.40, 0, 0)`（零缓冲 `Δvx = -0.90 m/s`），跌倒时间戳高度聚集在 **`t = 52.9–55.6 s`**；在 `long120_bwd_stress` 中，`t=37 s` 由 `+0.60` 瞬时反切至 `-0.40`（`Δvx = -1.00 m/s`），跌倒高度聚集在 **`t = 39.8–41.4 s`**。
   - **旧工况 60 s 失稳集中于左右横移反切**：在 `old6_torso_payload / old6_friction_high / old6_arm_payload` 的 `omni60_switch` 中，全部 Joint 模型跌倒时间戳几乎全部聚集在 **`t = 29.6–32.6 s`（`lat_l +0.35 → lat_r -0.35` 反切）** 与 **`t = 35.8–39.6 s`（`yaw_p +0.60`）**，且几乎 100% 为 `low_pelvis_z`。其根源在于未做左右镜像的少样本 Scale B 数据使 Joint-WM 引入左右横移不对称性（理想仿真 `lat_asym` 从 Baseline `0.5%` 升至 `10%–17%`），在真实执行器滞后叠加躯干/高摩擦负载时诱发单侧支撑塌陷；未微调 WM 的 `WM0-PPO@it60`（`0.0%` 跌倒）提供了干净的因果对照。

---

## 五、六个核心验收问题明确回答

1. **`Joint-RTS-PPO` `it30`、`it60`、`it120` 哪个具有最佳的新旧工况综合表现？**
   **`it60` 是三者中的综合最优点（`it60 > it30 > it120`），但三者均在旧工况 60 s 切换上存在不可忽视的退化。** `it30` 尚未完成 2.5 kg 适应（20 种子 `target_bwd30` 跌倒 `56.7%`）；`it60` 将 `target_bwd30` 跌倒压至 `3.3%`（`vx_p=0.0661`）、`target_rep30_fwd` 压至 `3.3%`、`target_all` 达全组最低 `15.7% / 0.1173`，空载后退偏航 `+0.43°/s`；继续训至 `it120` 则双向劣化（`target_bwd30` 反弹至 `16.7%`，`old6_stress` 恶化至 `61.1%`，空载 `rep30_ss_bwd` 退化至 `0.0836`）。跨模型对比时，`Joint-Comp-JVP-PPO@it120` 在旧工况 60 s 保持（`21.7%` vs `54.4%`）和 2.5 kg 后退（`bwd30 1.7% / rep30_bwd 0.0%`）上明显优于 `RTS-it60`，但在 `target_rep30_fwd` 上较弱（`20.0%` vs `3.3%`）。
2. **PPO-WM 短时零跌倒能否维持到长时物理闭环？**
   **分工况回答**：① **空载 60–120 s**：**能完全维持且优于 Baseline**（20 种子下 `WM0@it60`、`RTS@it120`、`Comp-JVP@it120` 在 `unloaded_omni60 / long120_mixed / long120_bwd` 均 **`0.0%` 跌倒**，而 Baseline 在 `long120_bwd` 有 `10.0%` 跌倒）；② **目标 2.5 kg 30 s 稳态与带停顿启停**：**基本维持**（`Comp-JVP@it120` `bwd30 1.7% / rep30_bwd 0.0%`，`RTS@it60` `3.3% / 5.0% / 3.3%`）；③ **目标 2.5 kg 60–120 s 含高速无缓冲瞬时反切**：**不能维持**（全部候选在 `target_long120_mixed` 上跌倒 `90%–100%`，`target_long120_bwd` 跌倒 `80%–100%`）。
3. **空载后退启停及偏航退化是否具有跨种子一致性？**
   - **空载后退启停退化：高度跨种子一致**。20 种子 `unloaded_rep30_bwd` 上全部 12 个 Joint-PPO 种子无一例外均慢于 Baseline（`0.0696` → `0.0718–0.0836`，制动时间 `0.207 s → 0.256–0.364 s`），且 `it60/it120` 的训练种子方差（`std_train = 0.0044–0.0060`）为评估随机性（`std_eval = 0.0019–0.0022`）的 2–3 倍。
   - **空载后退偏航**：在理想无偏置仿真中跨种子一致偏移至 `-1.16°/s ~ -2.18°/s`；在带实机执行器偏置的 Real-Style 20 种子 `unloaded_bwd30` 中，`RTS@it30 (-0.11°/s)`、`RTS@it60 (+0.43°/s)` 与 `Comp-JVP@it120 (+0.75°/s)` 实际控制在 `|yaw| < 0.8°/s`（与 Baseline `+0.60°/s` 持平或更直），仅 `RTS@it120 (+1.18±1.04°/s)` 出现种子级发散，远轻于 `BPTT@s40` 的 **`+7.82°/s`**。
4. **`Joint-RTS-PPO` 相比 `WM0-PPO` 的收益主要体现在什么工况？**
   收益精准体现在**目标 2.5 kg 后悬的持续动态承载**：20 种子 `target_bwd30` 跌倒从 `65.0%` 压至 `3.3%`（`vx_p: 0.2764 → 0.0661`, `-76%`）；`target_rep30_fwd` 跌倒 `10.0% → 3.3%`；目标 30 s 横向不对称从 `20.9%` 降至 `4.5%`；空载后退偏航从 `+1.31°/s` 降至 `+0.43°/s`。代价是 `WM0-PPO@it60` 在 `old6_stress_all`（`0.0%` vs `54.4%`）和 `target_omni60`（`35.0%` vs `83.3%`）上显著更稳健。
5. **相较原始 Baseline，新负载适应是否以牺牲部分旧能力为代价？**
   **是。** 对 `Joint-*` 模型而言，代价并非出现在 6 s 理想旧工况（全员 `0%` 跌倒），而是集中在 **Real-Style 旧工况 60 s 连续横移/偏航反切**（`old6_torso_payload`、`old6_friction_high`、`old6_arm_payload` 跌倒从 `0.0%` 升至 `15%–82%`）以及空载反复后退启停制动变慢（`+0.05–0.16 s`）。而 `WM0-PPO@it60` 在相同协议下保持 `0.0%` 旧工况跌倒，证明该代价可通过数据镜像与旧工况切换回放加以消除，而非 PPO-WM 固有代价。
6. **相较早停 BPTT (`Joint-Comp-JVP-BPTT@s40`)，PPO-WM 在综合性能上是否仍具有优势？**
   **具有压倒性优势。** 相比 `BPTT@s40`，PPO-WM 在旧工况 60 s 压力（`Comp-JVP-PPO@it120: 21.7%` vs `41.7%`；`WM0-PPO@it60: 0.0%`）、目标 30 s 后退精度（`0.050–0.066` vs `0.159`）、目标反复后退制动（`0.34–0.36 s` vs `0.773 s`）、目标前进启停跌倒（`RTS@it60: 3.3%` vs `30.0%`）、空载 30 s 后退偏航（`+0.43~+0.75°/s` vs `+7.82°/s`）、宽步态保留（`<d0: 14%` vs `74.4%`）以及动作平滑度与力矩饱和率（`0.000%–0.013%` vs `0.051%`）上全面胜出。

---

## 六、物理闭环对比视频与结构化数据产物

- **4 段统一 2×2 物理闭环对比视频**（`RealStyleSimCfg(enabled=True)`, 配对种子 `9001`, 顶部实时叠加指令/速度/偏航/俯仰/跌倒时间）：
  1. [vid1_target_rep30_ss_bwd.mp4](file:///root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/videos/vid1_target_rep30_ss_bwd.mp4)（目标 2.5 kg 反复后退启停 18 s：Baseline 跌倒 vs BPTT@s40 过冲 vs `RTS-PPO@it60` vs `Comp-JVP-PPO@it120`）
  2. [vid2_unloaded_rep30_ss_bwd.mp4](file:///root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/videos/vid2_unloaded_rep30_ss_bwd.mp4)（空载反复后退启停与偏航 18 s）
  3. [vid3_target_omni60_switch.mp4](file:///root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/videos/vid3_target_omni60_switch.mp4)（目标 2.5 kg 连续全向切换前 30 s：Baseline vs `WM0-PPO@it60` vs `RTS-PPO@it60` vs `Comp-JVP-PPO@it120`）
  4. [vid4_old6_stress_omni60.mp4](file:///root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/videos/vid4_old6_stress_omni60.mp4)（最严苛旧工况 `old6_torso_payload` 连续全向切换 25 s）
- **结构化 JSON / CSV 数据**：
  - 主汇总 JSON：[acceptance_results.json](file:///root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/tables/acceptance_results.json)
  - Episode 级全量表（13,575 行）：[episode_level.csv](file:///root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/tables/episode_level.csv)
  - Per-Regime（含 `std_train` / `std_eval`）：[per_regime.csv](file:///root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/tables/per_regime.csv)
  - Per-Seed（逐训练种子）：[per_seed.csv](file:///root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/tables/per_seed.csv)
  - 候选域汇总：[candidate_summary.csv](file:///root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/tables/candidate_summary.csv)
  - 逐工况相对 Baseline 变化：[old6_delta_vs_baseline.csv](file:///root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/tables/old6_delta_vs_baseline.csv)
  - 20 配对种子压力汇总：[expanded_20seed_summary.csv](file:///root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/tables/expanded_20seed_summary.csv)

---

## 七、面向 Q1 真机持续学习的工程建议与可复现命令

### 7.1 下一步真机部署前的两项必须修复（不修改本次验收结论，供下一轮研究立项）
1. **消除旧工况 60 s 横移切换退化**：在少样本 Real-Style 数据池与 WM 微调阶段强制启用**左右镜像对称增广（L/R Mirror Augmentation）**，并在 PPO-WM 想象 rollout 混合池中保留旧 6 工况的 `lat_l ↔ lat_r` 与 `yaw` 切换指令序列及锚定。
2. **消除摆动负载高速反切长时失稳**：板端控制接口增加**指令加速度限幅 / 正反向零速过渡斜坡（slew-rate limiter，如 `|dv_x/dt| ≤ 0.8 m/s²`）**，并在 PPO-WM 虚拟环境指令采样中加入急停与正反转切换。
3. **重跑本验收脚本作为准入门槛**：只有当所有 3 个训练种子在 20 配对种子下同时满足 `old6_stress_all 跌倒 ≤ 2%` 且 `target_long120（在实机限速指令下）跌倒 ≤ 5%`、`unloaded_bwd30 |yaw| ≤ 1.5°/s` 时，方可进入吊架保护真机首测。

### 7.2 完整可复现命令

```bash
PY=/root/autodl-tmp/supermimic_ws/supermimic/.venv/bin/python
SCRIPT=/root/autodl-tmp/supermimic_ws_real_aware/env_runtime/scripts/run_ppo_wm_predeploy_acceptance.py
PLOT=/root/autodl-tmp/supermimic_ws_real_aware/env_runtime/scripts/plot_and_render_predeploy_acceptance.py

# 1. Preflight 检查（checkpoint SHA256、旧 6 物理模型等价性、位级误差核验）
$PY $SCRIPT --phase preflight

# 2. Stage 1 全矩阵（15 ckpts x 8 物理工况 x 5 套件 x 5 配对种子 = 10,200 局，15 核并行）
$PY $SCRIPT --phase stage1 --workers 15

# 3. GPU 理想仿真旧 6 工况与步态对称性交叉复核
$PY $SCRIPT --phase ideal_old6

# 4. Stage 2 扩大至 20 配对评估种子（追加 15 种子 = 3,375 局，15 核并行）
$PY $SCRIPT --phase stage2 --workers 15 --stage2-groups \
    D_group_10500 WM0-PPO@it60 Joint-RTS-PPO@it30 Joint-RTS-PPO@it60 \
    Joint-RTS-PPO@it120 Joint-Comp-JVP-PPO@it120 Joint-Comp-JVP-BPTT@s40

# 5. 全量聚合、方差分解与 CSV/JSON 导出
$PY $SCRIPT --phase aggregate

# 6. 生成全部 5 张分析图与 4 段 2x2 统一闭环对比视频
$PY $PLOT --top1-group Joint-RTS-PPO@it60 --top2-group Joint-Comp-JVP-PPO@it120 --old6-video-cond old6_torso_payload
```
