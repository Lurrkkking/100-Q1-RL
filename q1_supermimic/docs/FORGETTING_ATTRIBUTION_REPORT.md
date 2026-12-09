# Q1 持续学习旧能力遗忘归因实验报告

> **实验目标**：定量定位从已有仿真基模 `D_group_10500` 续训新动力学（后悬摆动 2.5 kg，Scale B）时导致旧能力（尤其是 `old6_torso_payload`、`old6_friction_high`、`old6_arm_payload` 60 s 全向连续切换）严重退化的根本原因，并检验**仅通过调整新旧数据配比**能否解决问题。  
> **严格约束**：全程不修改 reward、不新增任何 loss、不修改正式训练与板端部署代码、不覆盖历史产物、不触碰 `main`、不自动部署真机；全部实验隔离在 `/root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/` 下完成。  
> **实验规模**：共训练/复用 **141 个检查点**（75 组配置，其中 11 组关键配置完成 3 个独立训练种子 `142/1142/2142`），累计执行 **34,686 条闭环物理评估回合**（Real-Style 200 Hz + Ideal-SIM 同指令双仿真对照）以及 28 个核心检查点的 GPU 原生 `Q1VelocityEnv Old-6` 交叉校验，同时对 14 个独立 Post-WM 检查点完成 Actor 更新前开环预测遗忘审计。

---

## 一、执行摘要：两个核心问题的直接回答

### 1. 遗忘究竟主要发生在 WM 更新阶段、Actor 更新阶段，还是由真实化数据与原有仿真分布不匹配导致？

**结论：这是一个“WM 参数扰动为触发器、Actor 阶段单工况高占比更新为直接主因、真实化与理想仿真物理不匹配为早发加速器与闭环脆弱性放大器”的三层耦合机制；RTS 状态估计噪声不是主因。** 各环节的独立实测证据链如下：

| 归因维度 | 是否主因 | 决定性实测证据 |
|---|---|---|
| **① WM 开环预测遗忘** | **不是主因（但 WM 更新是必要触发条件）** | 在 Actor 更新前独立评估 Post-WM：`WM_RTS_50_50` 与 `WM_CompJVP_50_50` 在 Old-6 H24 上的预测误差分别为 `0.01574 / 0.01526 m/s`，与原基模 `WM0_Base`（`0.01534 m/s`）几乎无退化；在困难横移/偏航反切库上 H24 甚至从 `0.04093` **改善**至 `0.03350 / 0.03320 m/s`。进一步将 WM 旧比例提至 `90/10` 后，Old-6 H24 降至 `0.01259–0.01287 m/s`（**优于 `WM0_Base` 16%–18%**），但若 PPO 仍维持 `50/50`，Real-Style Old-3 60 s 跌倒率仍高达 **`33.3%–53.3%`**。然而，若完全冻结 WM（`WM0_PPO50_50@it60/120`，同样使用 `50/50` PPO 采样），Old-6/Old-3 跌倒率为 **`0.0%`**——说明 WM 权重更新打开了策略偏移通道，但开环预测遗忘本身并非直接原因。 |
| **② Actor 更新阶段（联合数据配比与反切覆盖失衡）** | **直接主因** | 在 `50/50` 配比下，单一新工况（后悬 2.5 kg，**近乎零急反切**：`vx/vy/wz` 反切仅 `2/1/0` 次 vs 旧池 `74/75/77` 次）占据 `50%` 想象 rollout，而 6 个旧工况每个仅分得 **`8.33%`**（**`6:1` 严重稀释**）。**即便在纯理想仿真 GT 续训（`E3_IdealGT_50_50`，3 种子；以及 `PureOldGT 50/50`）中，完全去除真实化传感/执行器失配与 RTS 估计噪声**，PPO-WM 到 `it120` 依然爆发严重遗忘：Real-Style Old-3 60 s 跌倒率达 **`75.6% ± 30.0%`**（`PureOldGT` 为 `66.7%`），空载 30 s 后退启停也崩溃至 `46.7%–80.0%` 跌倒，甚至在 **Ideal-SIM 自身 Old-3 60 s 上都出现 `22.2%–33.3%` 跌倒**。 |
| **③ 真实化数据与原理想仿真分布不匹配（Real-Style vs Ideal-SIM）** | **关键早发加速器 + 评估脆弱性放大器** | 具有两重实证效应：(a) **加速早期遗忘**：在 `it60` 阶段，`Ideal-SIM-GT 50/50`（3 种子）Old-3 跌倒率为 `33.3% ± 14.4%`（`PureOldGT` 仅 `6.7%`），而 `RealStyle-GT 50/50`（`55.6% ± 22.0%`）与 `RealStyle-RTS 50/50`（`62.2% ± 8.3%`）在 `it60` 就已全面失稳；(b) **暴露策略鲁棒裕度悬崖**：几乎所有续训模型——甚至包括**未修改的原版 `Q1SuperMimicRunner` 扩展刚体 DR 在线续训（`E3_OrigDR_Resume@it10650`）**——在 GPU 原生 `Q1VelocityEnv Old-6` 与 CPU `Ideal-SIM Old-6 60 s` 上均表现为 **`0.0%` 跌倒**（`vx_rmse = 0.0341–0.0371 m/s`），但施加**完全相同的 60 s 指令序列**切换到 Real-Style 200 Hz（执行器延迟/齿隙/IMU 扰动）后，跌倒率立刻跳升至 `13%–62%`（`OrigDR@it10650` 为 **`60.0%`**）。 |
| **④ RTS 状态估计噪声** | **不是主因** | 同在 Real-Style 数据上，使用精确真值监督的 `E3_RealStyleGT_50_50@it60`（3 种子）Old-3 60 s 跌倒率为 **`55.6% ± 22.0%`**，与 `RealStyle-RTS 50/50@it60`（`62.2% ± 8.3%`）在统计误差内一致；且因 `PROVENANCE_SIM_GT` 取消了实采降权（速度权重 `4×`、高度权重 `10×`），反而在窄分布新数据上导致更严重的 Post-WM Old-6 漂移（`0.01924` vs `0.01574`）和 PPO 模型利用。 |

---

### 2. 简单调整训练数据配比能否解决问题？

**结论：单侧调配比无效或牺牲新负载适应；WM 与 PPO 同步调至 `80/20–90/10` 可显著缓解遗忘（将 Old-3 60 s 跌倒率削减 64%–79%），但【不能彻底根治】，存在明确帕累托折中与跨训练种子波动，无法同时回到 `0.0%` 旧能力零跌倒与 `0.0%` 目标负载零跌倒。**

- **仅调 WM 配比（PPO 保持 `50/50`）**：**无效**。`E2_RTS_WM90_10_PPO50_50@it60/120` 与 `E2_CompJVP_WM90_10_PPO50_50@it60/120` 仍残留 **`33.3%–53.3%`** Old-3 跌倒。
- **仅调 PPO 配比（冻结 WM `50/50`）**：**部分缓解但明显牺牲目标负载后退能力**。3 种子下 `E1_CompJVP_PPO90_10@it120` 将 Old-3 跌倒降至 `15.6% ± 8.3%`，但目标 30 s 持续后退跌倒率反弹至 **`66.7% ± 47.1%`**（`Key-3 = 28.9%`）；`E1_RTS_PPO80_20/90_10` 目标后退更恶化至 `100%` 跌倒。
- **WM 与 PPO 同步调高旧比例（`E2_BOTH_*`，3 训练种子验证）**：**简单配比手段下的最佳帕累托前沿**，必须延长至 `it120` 以补偿新工况每步更新量下降：
  - **`E2_BOTH_CompJVP_90_10@it120`（3 种子综合最佳折中）**：Old-6 60 s 跌倒 **`11.1%`**、Old-3 60 s 跌倒 **`22.2% ± 19.1%`**（较 `RTS 50/50@it60` 的 `62.2%` 下降 64%）、Ideal Old-6 **`0.0%`**、GPU Old-6 **`0.0% / 0.0341 m/s`**（优于基模 `0.0349`）、空载后退偏航 **`0.14 deg/s`**（全场最优），同时保持目标负载 `Key-3` 跌倒 **`8.9% ± 3.1%`**（`vx_pen = 0.1123 ± 0.0091`，跨种子最稳，`rep30_bwd = 0.0%`，`bwd30 = 13.3% ± 9.4%`）。
  - **`E2_BOTH_RTS_80_20@it120`（3 种子旧能力保持最稳）**：Old-6 60 s 跌倒 **`7.8%`**、Old-3 60 s 跌倒 **`15.6% ± 3.1%`**（较 `50/50` 下降 **75%**，且跨种子标准差仅 `3.1%`！），目标负载 `Key-3 = 15.6% ± 17.5%`（`vx_pen = 0.1388`，`rep30_bwd = 6.7%`、`rep30_fwd = 0.0%`，但 `bwd30 = 40.0% ± 43.2%` 存在种子分化）。
  - **`E2_BOTH_CompJVP_80_20@it120`（3 种子旧能力最低跌倒）**：Old-6 60 s **`6.7%`**、Old-3 60 s **`13.3% ± 10.9%`**（`friction_high` 与 `arm_payload` 均 **`0.0%`**），但目标 `bwd30 = 53.3% ± 41.1%`。
- **为何简单调配比无法彻底清零（仍剩 `13%–22%` Old-3 跌倒）**：(1) 旧回放池全部来自 **Ideal-SIM**（无 Real-Style 执行器延迟下的高摩擦/躯干负载急反切样本）；(2) Scale B 新数据几乎不含急反切（`vx/vy/wz rev = 2/1/0`）；(3) 新比例降至 `10%–20%` 时，PPO 每迭代仅采 `410–819` 条新轨迹，在 `anchor_weight=2.0` 下放大了训练种子间的收敛分化（`±17%–30%`）。

---

## 二、数据分布与状态覆盖审计

对全部旧训练/验证池及 Scale B 新采集数据池（含新增同预算 `ScaleB_Ideal_SIM_GT`）的逐工况频次、运动模式占比与指令跳变/反切次数审计结果如下（原始数据见 [data_distribution_audit.json](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/audit/data_distribution_audit.json)）：

### 2.1 数据池模式与反切覆盖对比

| 数据池 | 回合数 | 有效帧数 | 站立% | 前进% | 后退% | 左横移% | 右横移% | 左转% | 右转% | 启停次数 | **vx 反切** | **vy 反切** | **wz 反切** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DG_SIM_GT_TRAIN`（旧 6 工况均分各 24 回合） | 144 | 72,000 | 16.9 | 32.1 | 16.5 | 21.9 | 18.2 | 18.8 | 20.0 | 175 | **74** | **75** | **77** |
| `DG_SIM_RTS_TRAIN`（旧 6 工况均分各 24 回合） | 144 | 71,856 | 17.0 | 32.1 | 16.5 | 22.0 | 18.2 | 18.8 | 20.0 | 175 | **74** | **75** | **77** |
| `ScaleB_RealStyle_SIM_GT / RTS / Comp`（新） | 22 | 22,359 | 21.6 | 14.8 | 14.9 | 16.0 | 15.6 | 12.5 | 12.6 | 82 | **2** | **1** | **0** |
| `ScaleB_Ideal_SIM_GT`（实验三对照，同策略同指令） | 22 | 22,616 | 21.6 | 14.8 | 15.1 | 16.0 | 15.5 | 12.5 | 12.6 | 82 | **2** | **1** | **0** |

### 2.2 不同 Old/New 配比下的实际逐工况有效采样权重

| Old/New 配比 | Old-SIM_GT 占比 | Old-SIM_RTS 占比 | **单个旧工况占比（旧池 6 均分）** | **单一新工况占比** | **新工况 : 单旧工况 失衡比** |
|---|---:|---:|---:|---:|---:|
| `50/50`（历史默认） | 25.0% | 25.0% | **8.33%** | **50.0%** | **`6.00 : 1`** |
| `70/30` | 35.0% | 35.0% | 11.67% | 30.0% | `2.57 : 1` |
| `80/20` | 40.0% | 40.0% | 13.33% | 20.0% | `1.50 : 1` |
| `90/10` | 45.0% | 45.0% | **15.00%** | **10.0%** | **`0.67 : 1`** |

**审计关键发现**：
1. `DG_SIM_GT_TRAIN` 内部 6 个旧预设严格等分（各 24 回合 / 12,000 帧 / `16.67%`），但在 `50/50` 续训下，每个旧工况被压缩至 `8.33%`，面临 `6:1` 的严重采样稀释；
2. Scale B 新数据虽然各轴稳态时间分布均衡（前后各 ~15%、左右横移各 ~15.8%、左右偏航各 ~12.5%），但指令设计以单轴/启停段为主，**几乎完全缺失方向急反切（`vx/vy/wz` 反切仅 `2/1/0` 次）**——而旧能力崩溃恰恰集中发生在 60 s 连续切换中的高摩擦/躯干负载**横移反切与偏航切换**状态；
3. 实验三新增的 `ScaleB_Ideal_SIM_GT` 与 `ScaleB_RealStyle` 在有效帧数（`22,616` vs `22,359`）、模式占比（误差 `<0.15%`）及跳变次数（`82/2/1/0` 完全一致）上实现严格 1:1 匹配。

---

## 三、实验二前置审计：Actor 更新前 Post-WM 预测遗忘评估

在冻结 Actor/Critic、完成 `WM100` 微调后、**执行任何 PPO 更新之前**，独立评估 14 个 Post-WM 检查点在旧 6 工况验证集（`H1/H8/H24` 及逐预设 `H24`）、新建困难横移/偏航反切验证库（`old6_torso_payload / friction_high / arm_payload`，同时含 Ideal 与 Real-Style）以及目标 2.5 kg Holdout 集上的开环速度预测 RMSE（完整表见 [post_wm_forgetting.csv](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/tables/post_wm_forgetting.csv)，可视化见 [fig1_post_wm_prediction_forgetting.png](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/figures/fig1_post_wm_prediction_forgetting.png)）：

| Post-WM 检查点 | Old-6 H1 | Old-6 H8 | **Old-6 H24** | Old-6 ΔH24 | HardSw Ideal H24 | **HardSw RS H24** | **Target RS H24** | Target Ideal H24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `WM0_Base`（基模原 WM） | `0.00758` | `0.00981` | **`0.01534`** | `0.0%` | `0.02554` | **`0.04093`** | `0.08661` | `0.05499` |
| `WM_RTS_50_50` | `0.00907` | `0.01016` | `0.01574` | `+2.6%` | `0.02255` | `0.03350` | `0.05392` | `0.04422` |
| `WM_RTS_70_30` | `0.00843` | `0.00895` | `0.01379` | `-10.1%` | `0.02274` | `0.03431` | `0.05590` | `0.04483` |
| `WM_RTS_80_20` | `0.00804` | `0.00861` | `0.01364` | `-11.1%` | `0.02301` | `0.03478` | `0.05845` | `0.04525` |
| `WM_RTS_90_10` | `0.00782` | `0.00834` | **`0.01287`** | **`-16.1%`** | `0.02378` | `0.03513` | `0.05955` | `0.04643` |
| `WM_CompJVP_50_50` | `0.00953` | `0.01019` | `0.01526` | `-0.5%` | `0.02205` | `0.03320` | `0.05193` | `0.04321` |
| `WM_CompJVP_70_30` | `0.00881` | `0.00904` | `0.01389` | `-9.5%` | `0.02248` | `0.03427` | `0.05456` | `0.04362` |
| `WM_CompJVP_80_20` | `0.00847` | `0.00864` | `0.01326` | `-13.6%` | `0.02220` | `0.03423` | `0.05690` | `0.04419` |
| `WM_CompJVP_90_10` | `0.00798` | `0.00830` | **`0.01259`** | **`-17.9%`** | `0.02295` | `0.03466` | `0.05950` | `0.04573` |
| `WM_IdealGT_PureOldGT_50_50` | `0.00864` | `0.00980` | `0.01705` | `+11.1%` | `0.01505` | `0.03125` | `0.05627` | **`0.03049`** |
| `WM_IdealGT_50_50` | `0.00867` | `0.01031` | `0.01734` | `+13.0%` | `0.01415` | `0.03203` | `0.05510` | `0.03146` |
| `WM_IdealGT_80_20` | `0.00840` | `0.00941` | `0.01479` | `-3.6%` | `0.01321` | `0.02984` | `0.05565` | `0.03360` |
| `WM_RealStyleGT_50_50` | **`0.01042`** | **`0.01278`** | **`0.01924`** | **`+25.4%`** | `0.01621` | `0.02824` | **`0.03586`** | `0.03630` |
| `WM_RealStyleGT_80_20` | `0.00903` | `0.01000` | `0.01480` | `-3.5%` | `0.01458` | `0.02674` | `0.04054` | `0.03701` |

**Post-WM 审计结论**：
1. `WM_RTS_50_50` 与 `WM_CompJVP_50_50` 在旧 6 工况多步开环预测（H8/H24）及困难横移/偏航反切状态上**均未发生严重预测遗忘**，仅 1 步误差 `H1` 微升（`0.00758 → 0.00907–0.00953`），且所有 6 个旧预设 H24 变化均在 `-10.8%` 至 `+10.4%` 之间；
2. 提高 WM 旧比例至 `70/30 → 90/10` 可线性压低旧 6 误差（全部 6 预设均显著优于 `WM0_Base`，`-10%` 至 `-26%`），目标 Holdout H24 仅轻微上浮 `0.0519–0.0539 → 0.0595 m/s`（仍远优于 `WM0_Base` 的 `0.0866 m/s`）；
3. **`WM_RealStyleGT_50_50` 反而是所有 WM 中旧 6 漂移最大者（`+25.4%`，六个旧预设全线恶化 `+5.1%` 到 `+26.1%`）**——原因是 `PROVENANCE_SIM_GT` 取消了对实采数据 `lin_vel (0.25)` 与 `height (0.10)` 的降权，使窄覆盖新数据的梯度强度被放大 `4×–10×`。

---

## 四、实验一 & 实验二闭环结果：PPO 配比 vs WM 配比 vs 双侧协同

复用统一部署前验收协议（Real-Style 200 Hz 5 配对评估种子 + Ideal-SIM 完全相同指令切换序列，评估 `it30/60/120`；完整 75 组汇总见 [attribution_summary.csv](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/tables/attribution_summary.csv)，单种子筛选结果与 3 种子结果对比见 [fig2_exp1_exp2_replay_ratio_curves.png](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/figures/fig2_exp1_exp2_replay_ratio_curves.png)）。

### 4.1 关键代表阶段闭环对比（含 3 训练种子方差与评估随机性拆分）

> 符号说明：`3s` 表示 3 个独立训练种子（`142/1142/2142`，共 15 回合/单工况、45 回合/Old-3 60 s、90 回合/Old-6 60 s）；`±` 后为**训练种子间标准差 `std_train`**。`Tgt Key-3` 为目标后悬 2.5 kg 的 `steady30_bwd04 + rep30_ss_bwd + rep30_ss_fwd` 三项关键后退/启停综合指标。

| 实验组 | 种子数 | RS Old-6 60s 跌倒 | **RS Old-3 60s 跌倒** (`std_train`) | RS Torso / FricHi / Arm 60s 跌倒 | **RS Tgt Key-3 跌倒** | **RS Tgt Key-3 `vx_pen`** | RS Tgt Bwd30 跌倒 | RS 空载 Bwd30 偏航 | Ideal Old-3 60s 跌倒 | GPU Old-6 跌倒 / `vx` |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `D_group_10500`（原基模） | 1 | `0.0%` | **`0.0%`** | `0 / 0 / 0%` | `53.3%` | `0.3053` | `60.0%` | `0.67°/s` | `0.0%` | `0.0% / 0.0349` |
| `WM0_PPO50_50@it60`（冻 WM0） | 1 | `0.0%` | **`0.0%`** | `0 / 0 / 0%` | `33.3%` | `0.1783` | `80.0%` | `1.42°/s` | `0.0%` | `0.0% / 0.0346` |
| `WM0_PPO50_50@it120`（冻 WM0） | 1 | `0.0%` | **`0.0%`** | `0 / 0 / 0%` | `20.0%` | `0.1729` | `40.0%` | `2.39°/s` | `0.0%` | `0.0% / 0.0344` |
| `RTS_50_50@it60`（复用基准） | **3s** | `31.1%` | **`62.2% ± 8.3%`** | `87 / 60 / 40%` | **`0.0% ± 0.0%`** | **`0.0898 ± 0.0047`** | **`0.0%`** | `0.47°/s` | `11.1%` | `0.0% / 0.0361` |
| `RTS_50_50@it120`（复用基准） | **3s** | `35.6%` | `60.0% ± 23.7%` | `60 / 47 / 73%` | `8.9% ± 8.3%` | `0.1196 ± 0.0305` | `13.3%` | `1.25°/s` | `11.1%` | `0.0% / 0.0371` |
| `CompJVP_50_50@it120`（复用基准） | **3s** | `12.2%` | `24.4% ± 22.0%` | `40 / 7 / 27%` | **`6.7% ± 5.4%`** | **`0.1019 ± 0.0182`** | **`0.0%`** | `0.82°/s` | `11.1%` | `0.0% / 0.0364` |
| **Exp1：`E1_RTS_PPO70_30@it120`** | **3s** | `11.1%` | `22.2% ± 22.7%` | `27 / 13 / 27%` | `15.6% ± 6.3%` | `0.1466 ± 0.0214` | `26.7%` | `0.52°/s` | **`0.0%`** | `0.0% / 0.0360` |
| Exp1：`E1_RTS_PPO80_20@it120` | 1 | `13.3%` | `26.7%` | `40 / 40 / 0%` | `80.0%` | `0.3313` | `100.0%` | `1.69°/s` | `0.0%` | — |
| Exp1：`E1_RTS_PPO90_10@it120` | 1 | `13.3%` | `26.7%` | `40 / 40 / 0%` | `40.0%` | `0.2560` | `100.0%` | `1.30°/s` | `0.0%` | — |
| **Exp1：`E1_CompJVP_PPO90_10@it120`** | **3s** | `7.8%` | **`15.6% ± 8.3%`** | `27 / 20 / 0%` | `28.9% ± 15.7%` | `0.1887 ± 0.0590` | `66.7%` | `0.82°/s` | **`0.0%`** | `0.0% / 0.0351` |
| Exp2 单WM：`E2_RTS_WM90_10_PPO50@it60` | 1 | `30.0%` | **`53.3%`** | `60 / 100 / 0%` | `0.0%` | `0.0852` | `0.0%` | `0.18°/s` | `0.0%` | `0.0% / 0.0356` |
| Exp2 单WM：`E2_CompJVP_WM90_10_PPO50@it120` | 1 | `16.7%` | **`33.3%`** | `80 / 20 / 0%` | `6.7%` | `0.1068` | `0.0%` | `0.14°/s` | `0.0%` | `0.0% / 0.0349` |
| **Exp2 双侧：`E2_BOTH_RTS_80_20@it120`** | **3s** | **`7.8%`** | **`15.6% ± 3.1%`** | `13 / 33 / 0%` | `15.6% ± 17.5%` | `0.1388 ± 0.0559` | `40.0%` | `0.65°/s` | `11.1%` | `0.0% / 0.0348` |
| **Exp2 双侧：`E2_BOTH_RTS_90_10@it120`** | **3s** | `16.7%` | `31.1% ± 30.0%` | `40 / 40 / 13%` | `15.6% ± 17.5%` | `0.1460 ± 0.0648` | `40.0%` | `0.37°/s` | **`0.0%`** | `0.0% / 0.0342` |
| **Exp2 双侧：`E2_BOTH_CompJVP_80_20@it120`** | **3s** | **`6.7%`** | **`13.3% ± 10.9%`** | `40 / 0 / 0%` | `28.9% ± 22.7%` | `0.1741 ± 0.0704` | `53.3%` | `0.46°/s` | **`0.0%`** | `0.0% / 0.0349` |
| **Exp2 双侧：`E2_BOTH_CompJVP_90_10@it120`** | **3s** | **`11.1%`** | **`22.2% ± 19.1%`** | `27 / 40 / 0%` | **`8.9% ± 3.1%`** | **`0.1123 ± 0.0091`** | **`13.3%`** | **`0.14°/s`** | **`0.0%`** | **`0.0% / 0.0341`** |

### 4.2 逐训练种子方差拆解（为什么单种子筛选具有误导性）

| 3 种子配置 | RS Old-3 60s 跌倒 (`s142 / s1142 / s2142`) | `std_train` / `std_eval` | RS Tgt Key-3 跌倒 (`s142 / s1142 / s2142`) | RS Tgt Bwd30 (`s142 / s1142 / s2142`) |
|---|---|---|---|---|
| `RTS_50_50@it60` | `73.3% / 60.0% / 53.3%` | `8.3% / 34.4%` | `0.0% / 0.0% / 0.0%` | `0% / 0% / 0%` |
| `CompJVP_50_50@it120` | `20.0% / 53.3% / 0.0%` | `22.0% / 14.9%` | `13.3% / 0.0% / 6.7%` | `0% / 0% / 0%` |
| `E1_CompJVP_PPO90_10@it120` | `6.7% / 26.7% / 13.3%` | `8.3% / 21.1%` | `6.7% / 40.0% / 40.0%` | `0% / 100% / 100%` |
| `E2_BOTH_RTS_80_20@it120` | **`13.3% / 20.0% / 13.3%`** | **`3.1%` / `22.8%`** | `0.0% / 6.7% / 40.0%` | `0% / 20% / 100%` |
| `E2_BOTH_RTS_90_10@it120` | `6.7% / 73.3% / 13.3%` | **`30.0%`** / `21.1%` | `0.0% / 40.0% / 6.7%` | `0% / 100% / 20%` |
| `E2_BOTH_CompJVP_80_20@it120` | `0.0% / 13.3% / 26.7%` | `10.9% / 13.6%` | `20.0% / 60.0% / 6.7%` | `60% / 100% / 0%` |
| `E2_BOTH_CompJVP_90_10@it120` | `20.0% / 46.7% / 0.0%` | `19.1% / 20.2%` | **`6.7% / 6.7% / 13.3%`** | **`0% / 20% / 20%`** |

**核心机制解读**：
1. **单种子 vs 三种子警示**：若仅看 `s142`，`E2_BOTH_RTS_90_10@it120`（`6.7%` Old-3 / `0.0%` Tgt）与 `E1_CompJVP_PPO90_10@it120`（`6.7%` Old-3 / `6.7%` Tgt）看似“完美解”；但补齐 `s1142 / s2142` 后，前者 `s1142` 暴涨至 `73.3%` Old-3 与 `100%` Tgt Bwd30，后者两个新种子 `Tgt Bwd30` 均为 `100%` 跌倒。这严格证明：**高旧比例下仅靠数据配比存在显著的训练种子敏感性**。
2. **WM-PPO 协同必要性**：仅调 WM 配比（PPO=`50/50`）无论在 RTS 还是 CompJVP 上都无法压低 Old-3 跌倒；仅调 PPO 配比（冻结 `WM_RTS_50_50`）在 `80/20–90/10` 会导致目标负载后退彻底失效；只有 **WM 与 PPO 同步调至 `80/20–90/10` 并将 PPO 延长至 `it120`**，才能将前沿整体推进至 `Old-3 13%–22%` + `Tgt Key-3 9%–16%` 区间。

---

## 五、实验三：正常仿真续训对照与原版扩展 DR 基线

### 5.1 原版 SuperMimic 扩展 DR 续训能力核查

代码审查确认：`Q1SuperMimicRunner`（[q1_runner.py](file:///root/autodl-tmp/supermimic_ws_real_aware/q1_supermimic/src/q1_supermimic/algo/q1_runner.py)）原生支持 `resume_from=D_group_10500` 直接加载全部模型与优化器状态并替换 `Q1DRCfg` 范围续训；但原版环境采用固定 22-DoF 刚体 URDF，**无法直接挂载 2-DoF 被动摆锤关节**，因此以严格匹配 `D_group_10500` 全部超参（`num_envs=4096`、`SIM_RTS mix=0.50`、原版 BPTT+AMP+Mirror+FootWidth）但扩展躯干刚体负载包络覆盖后悬 2.5 kg 区域（`torso_payload_mass=(0.0, 3.0)`、`pos_x=(-0.12, 0.06)`、`pos_z=(-0.04, 0.18)`）在线续训 150 迭代（`10500 → 10650`，耗时 297.0 s，保存 `it10550/10600/10650`）作为对照基线 `E3_OrigDR_Resume`。

### 5.2 因果阶梯对比表（Ideal-SIM-GT vs Real-Style-GT vs Real-Style-RTS vs Orig-DR）

完整可视化见 [fig4_pareto_and_exp3_attribution.png](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/figures/fig4_pareto_and_exp3_attribution.png) 与 [fig3_per_condition_delta_heatmap.png](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/figures/fig3_per_condition_delta_heatmap.png)：

| 对照组 | 种子数 | RS Old-6 60s 跌倒 | **RS Old-3 60s 跌倒** | RS 空载 rep30_bwd 跌倒 | **RS Tgt Key-3 跌倒 / `vx_pen`** | **Ideal Old-3 60s 跌倒** | **Ideal Tgt Key-3 跌倒 / `vx_pen`** | GPU Old-6 跌倒 / `vx` |
|---|---:|---:|---:|---:|---|---:|---|---|
| `D_group_10500`（原基模） | 1 | `0.0%` | `0.0%` | `0.0%` | `53.3% / 0.3053` | `0.0%` | `0.0% / 0.0731` | `0.0% / 0.0349` |
| `E3_OrigDR_Resume@it10550` (+50) | 1 | `0.0%` | `0.0%` | `0.0%` | `40.0% / 0.2201` | `0.0%` | `0.0% / 0.0671` | `0.0% / 0.0353` |
| `E3_OrigDR_Resume@it10600` (+100) | 1 | `0.0%` | `0.0%` | `0.0%` | `60.0% / 0.2856` | `0.0%` | `0.0% / 0.0654` | `0.0% / 0.0347` |
| **`E3_OrigDR_Resume@it10650` (+150)** | 1 | **`56.7%`** | **`60.0%`** | `0.0%` (`0.1479`) | `66.7% / 0.3532` | **`0.0%`** | **`0.0% / 0.0678`** | **`0.0% / 0.0345`** |
| `E3_IdealGT_PureOldGT_50_50@it60` | 1 | `3.3%` | `6.7%` | `0.0%` | `66.7% / 0.3584` | `0.0%` | `33.3% / 0.2003` | `0.0% / 0.0354` |
| **`E3_IdealGT_PureOldGT_50_50@it120`** | 1 | **`53.3%`** | **`66.7%`** | **`80.0%`** | `86.7% / 0.4344` | **`33.3%`** | `33.3% / 0.1962` | `2.4% / 0.0366` |
| `E3_IdealGT_50_50@it60` | **3s** | `16.7%` | `33.3% ± 14.4%` | `0.0%` | `93.3% / 0.4284` | `0.0%` | `22.2% / 0.1489` | `0.0% / 0.0352` |
| **`E3_IdealGT_50_50@it120`** | **3s** | **`60.0%`** | **`75.6% ± 30.0%`** | **`46.7%`** | `95.6% / 0.4476` | **`22.2%`** | `33.3% / 0.1950` | `0.0% / 0.0369` |
| `E3_IdealGT_80_20@it60 / it120` | 1 | `16.7% / 23.3%` | `33.3% / 46.7%` | `0.0% / 0.0%` | `66.7% / 93.3%` | `0.0% / 0.0%` | `0.0% / 33.3%` | — |
| `E3_RealStyleGT_50_50@it60` | **3s** | `30.0%` | **`55.6% ± 22.0%`** | `0.0%` | `77.8% / 0.3721` | `0.0%` | `11.1% / 0.1075` | `0.0% / 0.0345` |
| `E3_RealStyleGT_80_20@it60` | **3s** | `21.1%` | `35.6% ± 22.0%` | `0.0%` | `46.7% / 0.2522` | `0.0%` | `0.0% / 0.0687` | `0.0% / 0.0351` |
| `RTS_50_50@it60`（RealStyle-RTS） | **3s** | `31.1%` | `62.2% ± 8.3%` | `0.0%` | **`0.0% / 0.0898`** | `11.1%` | `0.0% / 0.0709` | `0.0% / 0.0361` |

**实验三揭示的四大深层事实**：
1. **正常理想仿真续训同样发生严重遗忘**：`E3_IdealGT_50_50`（3 种子）与 `PureOldGT 50/50` 在 `it120` 出现 `66.7%–75.6%` 的 Real-Style Old-3 崩塌、`46.7%–80.0%` 空载后退启停崩塌，以及 **`22.2%–33.3%` 的 Ideal-SIM 自身 Old-3 崩塌**；证明遗忘不是 Real-Style 独有病症，而是**离线小池单工况 `50/50` 续训的结构性现象**；
2. **标准 6 s GPU 理想仿真评估完全掩盖了真实退化**：28 个核心检查点在 GPU 原生 `Q1VelocityEnv Old-6` 上有 27 个为 **`0.0%` 跌倒**（`vx_rmse = 0.0341–0.0379 m/s`），甚至连 `E3_OrigDR_Resume@it10650` 在 GPU Old-6（`0.0% / 0.0345, rew=6.070`）和 CPU Ideal Old-6 60 s（`0.0%`）上都毫无异常，但在 Real-Style 200 Hz 下 `friction_high`（`100%`）与 `arm_payload`（`80%`）直接崩溃（`Old-3 = 60.0%`）！这解释了为何历史上依赖 6 s Ideal-SIM 监控未能提前捕获退化；
3. **仅用 Ideal-SIM 新数据续训无法迁移到 Real-Style 目标负载**：`E3_IdealGT_*` 在 Real-Style 目标负载 Key-3 跌倒高达 `66.7%–95.6%`，表明真实化数据对适应 Real-Style 目标动力学不可或缺；
4. **`RealStyle-GT` 为何反而比 `RealStyle-RTS` 更差（`77.8%` vs `0.0%` 目标跌倒）**：因代码中 `PROVENANCE_SIM_GT` 对 `lin_vel/height` 施加 `1.0/1.0` 满权重（是 `PROVENANCE_REAL_EST` `0.25/0.10` 的 `4×/10×`），使 `WM_RealStyleGT_50_50` 过度拟合窄轨迹（Old-6 H24 漂移 `+25.4%`），并在 PPO 阶段引发显著模型利用（`kl=0.0324` 是 `E2_BOTH_RTS90_10` 的 `2.4×`，想象回报虚高至 `10.39` 而闭环目标崩溃）。这意外证实：适度降低高噪/分布偏移新数据在速度与高度通道上的 WM 损失权重，本身起到了隐式正则化作用！

---

## 六、逐工况退化模式与下一步工程建议

从 [fig3_per_condition_delta_heatmap.png](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/figures/fig3_per_condition_delta_heatmap.png) 和 [per_condition_delta.csv](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/tables/per_condition_delta.csv) 可见：
- `old6_nominal`、`old6_friction_low`、`old6_leg_payload` 在绝大多数 `Exp1/Exp2` 组上几乎保持 **`+0.0 pp`** 零跌倒；
- 几乎全部旧能力退化高度集中在 **`old6_friction_high`** 与 **`old6_torso_payload`**（其次是 `old6_arm_payload`）的 60 s 急反切阶段。

### 面向后续 Q1 真机持续学习的极简、可验证工程建议（不引入复杂算法）

1. **基线数据配比**：将持续学习默认配置从 `50/50` 切换为 **WM + PPO 同步 `80/20`（RTS）或 `90/10`（Comp-JVP）+ PPO `it120`**，先把旧能力跌倒基线砍掉 65%–75%；
2. **补齐旧回放池的“真实化+急反切”对齐**：当前旧回放池全部来自 **Ideal-SIM**，建议用 `D_group_10500` 在 **Real-Style 200 Hz 下采集一版匹配旧 6 工况（重点覆盖 `friction_high / torso_payload / arm_payload` 横移与偏航急反切）的回放池** 混入旧池——这是本归因实验指向的最小改动且最直击“Real-Style 脆弱性悬崖”的数据层根治方向；
3. **补齐新工况采集指令的反切覆盖**：未来真机/仿真采集新负载数据时，在安全限速下显式加入适量左右横移与偏航缓慢反切段，消除新数据 `vx/vy/wz rev = 2/1/0` 的指令结构性缺口；
4. **验收门禁**：所有后续候选模型**不得仅凭 6 s Ideal-SIM Old-6 通过**，必须强制通过 **Real-Style 60 s Old-3 压力测试 + 3 训练种子验证**。仿真归因结论不等同于真机安全部署通过。

---

## 七、产物清单与可复现命令

### 7.1 核心图表与结构化数据

- 图 1（Post-WM 开环预测遗忘审计）：[fig1_post_wm_prediction_forgetting.png](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/figures/fig1_post_wm_prediction_forgetting.png)
- 图 2（Exp 1 vs Exp 2 数据配比消融曲线）：[fig2_exp1_exp2_replay_ratio_curves.png](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/figures/fig2_exp1_exp2_replay_ratio_curves.png)
- 图 3（相对 Baseline 逐工况变化矩阵热力图）：[fig3_per_condition_delta_heatmap.png](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/figures/fig3_per_condition_delta_heatmap.png)
- 图 4（新旧能力帕累托前沿与 Exp 3 因果阶梯）：[fig4_pareto_and_exp3_attribution.png](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/figures/fig4_pareto_and_exp3_attribution.png)
- 总结构化结果 JSON：[attribution_results.json](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/tables/attribution_results.json)
- 组级汇总表 CSV（75 组）：[attribution_summary.csv](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/tables/attribution_summary.csv)
- 逐工况相对变化表 CSV：[per_condition_delta.csv](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/tables/per_condition_delta.csv)
- Post-WM 预测误差审计表 CSV：[post_wm_forgetting.csv](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/tables/post_wm_forgetting.csv)
- 回合级明细 CSV（34,686 条）：[episode_level.csv](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/tables/episode_level.csv)
- 数据分布与反切覆盖审计 JSON：[data_distribution_audit.json](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/audit/data_distribution_audit.json)
- GPU 原生 Old-6 交叉校验 JSON：[gpu_ideal_old6_crosscheck.json](file:///root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/eval_results/gpu_ideal_old6_crosscheck.json)

### 7.2 独立实验脚本与完整可复现命令

- 主编排脚本：[run_forgetting_attribution.py](file:///root/autodl-tmp/supermimic_ws_real_aware/env_runtime/scripts/run_forgetting_attribution.py)
- 绘图脚本：[plot_forgetting_attribution.py](file:///root/autodl-tmp/supermimic_ws_real_aware/env_runtime/scripts/plot_forgetting_attribution.py)

```bash
PY=/root/autodl-tmp/supermimic_ws/supermimic/.venv/bin/python
SC=/root/autodl-tmp/supermimic_ws_real_aware/env_runtime/scripts/run_forgetting_attribution.py

# 1. 数据分布审计 + 理想仿真 Scale B 与困难横移/偏航反切验证库采集
$PY $SC --phase phase0_data

# 2. 实验一 / 实验二 / 实验三（含原版扩展 DR 基线）单种子筛选
$PY $SC --phase exp1_ppo_ratio --seeds 142
$PY $SC --phase exp2_wm_ratio --seeds 142
$PY $SC --phase exp3_sim_cont --seeds 142
$PY $SC --phase exp3_orig_dr

# 3. 9 组高价值配置补齐三训练种子（1142 / 2142）
$PY $SC --phase multiseed --ms-targets \
  E1_CompJVP_PPO90_10 E1_RTS_PPO70_30 \
  E2_BOTH_RTS80_20 E2_BOTH_RTS90_10 \
  E2_BOTH_CompJVP80_20 E2_BOTH_CompJVP90_10 \
  E3_IdealGT_50_50 E3_RealStyleGT_50_50 E3_RealStyleGT_80_20

# 4. 全量双仿真评估 + 22 组核心 GPU 原生 Old-6 交叉校验 + 汇总与出图
$PY $SC --phase eval_screen --workers 12 --no-gpu-old6
$PY $SC --phase eval_screen --gpu-old6-only --gpu-old6-key-only
$PY $SC --phase aggregate
$PY /root/autodl-tmp/supermimic_ws_real_aware/env_runtime/scripts/plot_forgetting_attribution.py
```
