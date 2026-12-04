# Q1 SuperMimic AMP 接入与参考数据集审计报告（P4）

---

## 1. 现有 Q1 AMP 参考数据集审计与筛选

对原工程 `/root/autodl-tmp/Humanoid-Goalkeeper-finetune` 中所有 Q1 动作数据进行数值核验、50 Hz 转换与 Q1 MuJoCo CAD 渲染逐条目视检查（视频与抽帧拼图存放在 `/root/autodl-tmp/supermimic_ws/env_runtime/runs/amp_ref_videos/`）：

### 1.1 筛选与剔除记录

| 参考文件 | 来源 / 对数 | `vx` 均值与范围 (`m/s`) | 数值与目视审核结论 | 选用状态 |
|---|---|---|---|---|
| `standv2_final_amp_q1.pt` | GMR 50 Hz 转换 / 166 对 | `-0.001` (`[-0.018, 0.001]`) | 姿态端正、双脚自然微开贴地、手臂自然下垂 | **保留** |
| `walk_ref_motion_final_amp_q1.pt` | GMR 50 Hz 转换 / 146 对 | `+0.369` (`[0.166, 0.556]`) | 标准自然步行、左右腿交替、对侧摆臂、贴地准确 | **保留** |
| `run_stage1_amp_q1_BG_Moderate_speed_running_00001_2s_5s.pt` | 原工程已有 / 150 对 | `+0.944` (`[0.035, 1.463]`) | 干净自然慢跑，与 `vx ∈ [0, 1.0]` 上界衔接良好 | **保留** |
| `stand_ref_motion_final_amp_q1.pt` | GMR 50 Hz 转换 / 163 对 | `-0.001` (`[-0.039, 0.005]`) | 双脚几乎并拢（脚距 `~0.088 m`），与防踢腿约束 `min_feet_lat_dist=0.10 m` 冲突且躯干略前倾 | **剔除** |
| `run_stage1_amp_q1_BG_Moderate_speed_running_00168_1s_5p5s.pt` | 原工程已有 / 225 对 | `+1.551` (`[0.048, 2.371]`) | 高速冲刺+剧烈腾空+急转（`|wz|=2.79`），远超基础步行指令区间 | **剔除** |
| `run_stage1_amp_q1_0.pt` | 原工程已有 | — | **`default_dof_pos` 不一致**（`[-0.087, 0, 0, 0.175, -0.087, 0]` vs Q1 规范 `[-0.2, 0, 0, 0.5, -0.2, 0]`） | **禁用** |
| 足球守门员解围/扑救类片段 | 原工程已有 | — | 非基础 locomotion 目标动作 | **禁用** |

> 最终精选 **3 条干净基础运动片段（原始 462 对）**，并在 `Q1AMPDataset` 中默认开启**精确 XZ 平面左右镜像增强**（`mirror_augment=True`，扩展为 **6 条片段共 924 对 50 Hz 转移样本**），按片段等概率均衡采样（[amp_dataset.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/amp/amp_dataset.py)）。

### 1.2 左右镜像对称增强与数值核验（消除单侧航向偏置）
- **精确 22-DoF 反射映射**（XZ 平面反射 $y \to -y$）：
  - 根状态：`root_pos -> (x, -y, z)`、`root_quat(wxyz) -> (w, -x, +y, -z)`、`lin_vel -> (vx, -vy, vz)`、`ang_vel -> (-wx, +wy, -wz)`。
  - 关节置换与符号：左右腿 `[0..5] ↔ [6..11]` 与左右臂 `[14..17] ↔ [18..21]` 互换；所有 Pitch（Y 轴）关节保持 `+1`，所有 Roll（X 轴）与 Yaw（Z 轴）关节（含 `waist_roll`, `waist_yaw`）取 `-1`。
  - 镜像后的完整状态同样经由 MuJoCo `ForwardKinematics` 重提 78 维特征，保证与仿真/WM 精确一致。
- **对称性核验结果**：
  - `default_dof_pos` 镜像误差：`0.0`；
  - 镜像 FK 特征 vs 78 维直接镜像误差：前 54 维 `≤ 5.96e-8`，足端位置 `≤ 2e-5 m`，肘部位置 `0.0 m`；
  - 6 条均衡采样后数据集加权均值：**`vx = +0.43644 m/s`，`vy = -1.16e-10 m/s`，`wz = +2.33e-9 rad/s`**（严格消除左右与航向系统偏差）。

### 1.3 覆盖不足的明确声明与工程处理
- **覆盖缺口**：现有干净 Q1 参考库**仅覆盖静止站立（`0 m/s`）、前向步行（`0.17–0.56 m/s`）与前向慢跑（`0.5–1.46 m/s`）**；**明确缺乏后退行走（`vx < 0`）、持续侧移（`|vy| > 0.25`）与原地纯转向（`|wz| > 0.5`）参考动作**。
- **处理方案**：严禁强行用不匹配的前向参考动作去约束后退/侧移/转向。在 `AMPModule` 中引入光滑**指令工况门控（`command_gating=True`）**：
  $$g(\text{cmd}) = \sigma\!\left(\frac{v_x + 0.05}{0.05}\right) \cdot \sigma\!\left(\frac{0.20 - |v_y|}{0.05}\right) \cdot \sigma\!\left(\frac{0.50 - |\omega_z|}{0.10}\right)$$
  实测门控值：`stand=0.713`, `forward(0.6)=0.975`, `backward(-0.35)=0.002`, `lateral(0.35)=0.034`, `turn(0.8)=0.034`。同时 Discriminator 仅采样 `g(cmd) > 0.5` 的真实环境转移作为负样本，彻底避免风格先验与全向跟踪目标冲突。

---

## 2. 78 维 AMP 特征一致性与 FK 对齐修正

78 维单帧特征定义于 [amp_features.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/amp/amp_features.py)（与原工程 `convert_q1_gmr_pkl_to_amp.py` 逐维一致）：
`[root_h(1), proj_g_b(3), v_heading(3), w_heading(3), qj-q_def(22), vj(22), foot_pos_h(6), foot_vel_h(6), elbow_pos_h(6), elbow_vel_h(6)]`，相邻两帧拼接为 **156 维转移特征**。

### 关键审计发现（消除判别器捷径）
- 将参考 `.pt` 中的 `(root_pos, root_quat, dof_pos, dof_vel, root_lin_vel_w, root_ang_vel_w)` 送入 `Q1VelocityEnv` 的 MuJoCo `ForwardKinematics` 逐维比对时发现：
  - 前 54 维（`root_h`, `proj_g`, `v_h`, `w_h`, `dof_pos`, `dof_vel`）偏差为 **`0.00000`**；
  - 但 GMR 预存的 `foot_pos_h` / `elbow_pos_h` / 末端速度与 `q1_box_footcoll.urdf` FK 存在 **`0.0458–0.0916`（高速跑达 `0.304`）的系统性 Z 偏置**，若直接喂给判别器，判别器会利用 4.5 cm 刚体骨架偏置 100% 区分真假（经典 AMP 运动学捷径）。
- **根治措施**：在 `Q1AMPDataset.__init__` 加载参考片段时，统一用与真实环境、WM 想象**完全相同的 MuJoCo `ForwardKinematics`** 重新提取专家 78 维特征，保证**专家 / 真实仿真 / WM 想象三端特征偏差均为 `0.0`**。

---

## 3. Discriminator、在线奖励与梯度隔离设计

实现于 [amp_module.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/amp/amp_module.py) 与 [q1_learners.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_learners.py)：

- **从 BCE 升级为低容量 LSGAN + 强风格权重（Pilot 2 & v1 诊断改进）**：Pilot 2 中 BCE 判别器在百余步内即过拟合；v1 中 `(256, 128)` + `reward_scale=1.5` 在前进区仅贡献 `0.227/s`（占任务分 4.8%），压不住蹦哒。参考原 Q1 AMP 配置后，v2 升级为 **LSGAN + 降容 `SiLU(156→128→64→1)` + `batch_size=128` + R1 GP (`coef=10.0`) + AdamW (`lr=1e-4, wd=2e-3`) + 输入高斯噪声 (`σ=0.05`) + `updates_per_iter=1` + `reward_scale=5.0`**，判别器在正式训练收敛期稳定于纳什均衡区 `D_loss ≈ 0.35–0.49`，前进区实测 `real_amp_reward_rate = 2.465/s`（占比 44%），且想象与真实 AMP 奖励高度一致（`0.6478` vs `0.6497`）。
- **在线光滑有界奖励**：$r_{\text{amp}}(s_t, s_{t+1}) = \Delta t \cdot 5.0 \cdot g(\text{cmd}) \cdot \sigma(2 D(\tilde{f}_t, \tilde{f}_{t+1})) \in (0, 5.0\Delta t)$，在 LSGAN 目标区间 $D \in [-1, +1]$ 内梯度饱满、不饱和、无需硬裁剪。
- **8 项约束逐条验证**（证据来源：[p3_p4_verification.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/verify_p3_p4/p3_p4_verification.json)）：

| 需求项 | 实测验证结果 | 状态 |
|---|---|---|
| 1. 真实仿真与想象 AMP 特征语义一致 | `feature_parity_diff = 0.0`（且专家端统一经同一 FK 提取） | PASS |
| 2. 仅用真实环境交互轨迹 + 专家训练 Discriminator | `AMPLearner.update` 仅读取 `replay_buffer.sample(2)` 真实状态；`dW_disc_amp = 0.024–0.027 > 0` | PASS |
| 3. Imagination 中实时计算在线 AMP 奖励 | `TaskWorldModelEnv.step` 与 Task Reward 共用单次 FK 后实时调用 `amp_module.compute_reward` | PASS |
| 4. Actor BPTT 冻结 Discriminator 参数但保留输入梯度 | 纯 AMP→WM→Actor BPTT：`actor_amp_grad_norm = 0.0258 > 0`，`dW_disc_pol = 0.0`，`disc_has_grad_in_bptt = False` | PASS |
| 5. AMP 梯度不更新 WM 参数 | `dW_dyn_pol = 0.0`，`dyn_has_grad_in_bptt = False`；WM 仅在 `Q1WorldModelLearner` 中受监督训练 | PASS |
| 6. ReplayBuffer 不存储过时 AMP reward | `assert "amp_reward" not in replay_buffer._storage.keys()` | PASS |
| 7. 配置开关控制 | `--amp.enabled` / `--amp.no-enabled` 自由切换，`V_max` 与模块构造自动适配 | PASS |
| 8. CUDA Graph 兼容 | `_CudaGraphRunningMeanStd` 全程 `copy_()` 原地更新，iter 4 起 `wm_graph=True, pol_graph=True`，3000 iter 正式训练稳定零报错 | PASS |
