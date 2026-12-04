# History Context Encoder 传感器语义、因果性与梯度审计报告（P1 / P3 / P7 / P9.D）

> 审计证据来源：[smoke_and_grad_audit.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/verify_fleet_v1/smoke_and_grad_audit.json)、[p9_full_report.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/p9_eval/p9_full_report.json)、Q1 真机 ROS2 桥接脚本 [sim2real_q1_paid_ros2.py](file:///root/autodl-tmp/HumanoidSoccer-g1q1/scripts/sim2real_q1_paid_ros2.py)。

---

## 1. 97 维单帧输入契约与新增传感器语义审计（P1.1–P1.2）

| 切片 | 特征 | 维度 | 仿真实现（MuJoCo Warp） | 真机硬件对齐状态 | 独立开关与噪声 |
|---|---|---:|---|---|---|
| `[0:3]` | `projected_gravity_b` | 3 | `robot.data.projected_gravity_b` | **VERIFIED**（`Imu.orientation` 逆旋转 `[0,0,-1]`，见 `sim2real_q1_paid_ros2.py:1017`） | Uniform `±0.05` |
| `[3:6]` | `base_ang_vel_b` | 3 | `robot.data.root_link_ang_vel_b` | **VERIFIED**（`Imu.angular_velocity`，同上） | Uniform `±0.20` |
| `[6:28]` | `joint_pos - q_default` | 22 | `joint_pos - Q1_DEFAULT_JOINT_ANGLES` | **VERIFIED**（`JointStateArray.joints[i].position`） | Uniform `±0.01` |
| `[28:50]` | `joint_vel` | 22 | `robot.data.joint_vel` | **VERIFIED**（`JointStateArray.joints[i].velocity`） | Uniform `±0.50` |
| `[50:72]` | `prev_executed_action` | 22 | 上一控制周期已执行动作 $a_{t-1}$ | **VERIFIED**（本地控制循环缓存） | `0.0` |
| `[72:94]` | **`motor_torque`** | 22 | 实际执行器施加力矩 `robot.data.actuator_force`（含 PD 律与 `±36/±22 Nm` 限幅）在 4×200 Hz 子步上取均值聚合至 50 Hz（非原始策略指令） | **UNVERIFIED**（见下方核查） | `use_motor_torque=True`；Gaussian `σ=0.25 Nm` |
| `[94:97]` | **`imu_lin_acc`** | 3 | MuJoCo 原生 `mjSENS_ACCELEROMETER`（挂载于 `pelvis` 原点 `imu_in_pelvis` site），输出 site 系**比力** $f = a_{\text{site}} - g_{\text{site}}$（静立时约 `[0, 0, +9.73..+9.81] m/s²`，自由落体时为 `0`，非世界系真值加速度） | **UNVERIFIED**（见下方核查） | `use_imu_accel=True`；Gaussian `σ=0.15 m/s²` |

### 1.1 Q1 真机接口核查记录（严禁虚构对齐）
对现有工程中唯一 Q1 真机 ROS2 部署脚本 `sim2real_q1_paid_ros2.py` 逐行审计：
- **Motor Torque（UNVERIFIED）**：真机订阅 `aimdk_msgs/msg/JointStateArray`（500 Hz），当前脚本仅读取 `position / velocity / motor_temp / coil_temp`，未读取 `effort` 字段，且本训练机未安装 `aimdk_msgs` 定义包。因此真机 `JointState` 是否上报电流估计实测力矩（抑或指令前馈力矩）、符号约定与采样滤波特性均标记为 **`UNVERIFIED`**。部署前必须通过实机台架采集核对，如暂不可用可通过 `--encoder.no-use-motor-torque` 独立屏蔽。
- **IMU Linear Acceleration（UNVERIFIED）**：真机订阅标准 `sensor_msgs/msg/Imu`，当前脚本仅使用 `orientation` 与 `angular_velocity`，未读取 `linear_acceleration`。真机 IMU 相对 `pelvis` 的精确安装偏置/外参、轴向符号以及固件是否已扣减重力（比力 vs 线性加速度）均标记为 **`UNVERIFIED`**。部署前需真机静态与摆动标定，如暂不可用可通过 `--encoder.no-use-imu-accel` 独立屏蔽。

### 1.2 时间因果与零未来泄漏保证
- 决策时刻 $t$（执行 $a_t$ 之前）写入历史槽位 $t$ 的传感器帧严格为：
  - `actor_obs(t)`：当前状态 $s_t$ 与上一周期已执行动作 $a_{t-1}$；
  - `motor_torque(t)`：上一控制周期 $[t-1, t)$ 内 4 个 200 Hz 物理子步实际施加力矩均值（reset 首步 $t=0$ 严格为 `0`）；
  - `imu_accel(t)`：状态 $s_t$ 对应的加速度计读数（经 `sim.forward()` / `sim.step()` 预先生成，完全早于 $a_t$ 决策）。
- 严格不含 `base_lin_vel`、`base_height`、`robot_id` 或任何 DR 参数。

---

## 2. TCN 结构、因果性与感受野验证（P1 & P7）

- **结构**：输入 `_CudaGraphNormalization(97)` → 乘静态通道开关 `feature_mask` → 无效帧乘 `valid_mask` 置零并拼接 1 维 `valid_mask`（`98` 通道）→ 因果 Stem `Conv1d(98→64, k=3, d=1)` → 5 层因果膨胀残差块 `d=(1, 2, 4, 8, 16)` → 末端时间步 `h[:, :, -1]` → `LayerNorm → Linear(64→64) → SiLU → Linear(64→16) → 4·tanh(raw/4)`。
- **关键缺陷拦截与修复记录（P7 Smoke Test 实测）**：初版在残差块中使用了 `nn.GroupNorm`，P7 因果梯度测试立刻检出 `future_grad_max = 0.00367 > 0`（`GroupNorm` 跨时间维 `T` 归一化导致未来信息反向渗入）。将其替换为逐时间步通道归一 `_ChannelLayerNorm(C)` 后，重测全部清零。

| 验证项（来源 `smoke_and_grad_audit.json`） | 实测值 | 状态 |
|---|---:|---|
| 理论与实测因果感受野 | `65` 帧（覆盖完整 `64` 帧） | **PASS** |
| 参数量 | `108,176` | **PASS** |
| 未来帧梯度泄漏 `max |∂y[30] / ∂x[31:64]|` | **`0.0`** | **PASS** |
| 最远历史帧（第 0 帧）有效梯度 `max |∂z / ∂x[0]|` | **`8.9e-5 > 0`** | **PASS** |
| 冷启动无效帧扰动输出差异（`+999.0` 注入） | **`0.0`** | **PASS** |
| `use_motor_torque=False` / `use_imu_accel=False` 屏蔽差异 | **`0.0` / `0.0`** | **PASS** |
| 静立 IMU Z 轴比力（标称 / 重载） | `+9.726 / +9.744 m/s²` | **PASS** |
| 静立腿部实测力矩 L2（Nominal → Torso+1.8kg → Heldout） | `2.937 → 3.525 → 4.031 Nm` | **PASS** |

---

## 3. 逐模块梯度隔离与 Sample-and-Hold 审计（P3 & P7）

连续 6 次真实 GPU 迭代（第 2–4 次自动捕获 WM 与 Policy 双 CUDA Graph）：

| 阶段 | `‖ΔW_encoder‖∞` | `‖ΔW_dynamics‖∞` | `‖ΔW_actor‖∞` | `‖ΔW_critic‖∞` | `‖ΔW_disc‖∞` | 结论 |
|---|---:|---:|---:|---:|---:|---|
| **WM + Encoder 更新**（iter 1..6） | `5.96e-4 ~ 6.06e-4` | `6.00e-4 ~ 6.23e-4` | **`0.0`** | **`0.0`** | **`0.0`** | 仅更新 Encoder + Dynamics |
| **Actor-Critic BPTT 更新**（iter 1..6） | **`0.0`** | **`0.0`** | `2.00e-4` | `> 0` | **`0.0`** | **严格零泄漏到 Encoder / Dynamics / AMP** |

- **Sample-and-Hold 审计**：同一存活环境在 steps `1..23` 间 `max |z(t) - z(0)| = 0.0`；第 `24` 步刷新 `|z(24) - z(0)| = 0.1706`；`context_refresh_anchor` 在 `t = 0 / 12 / 24` 精确为 `[True, False, True]`。
- **Checkpoint + Replay + Normalizer 恢复一致性**：重加载后 Encoder 与 Actor 输出最大误差均为 **`0.0`**，Normalizer `_mean` 逐位一致，且兼容历史 `v3` 无 Encoder checkpoint。

---

## 4. 6000 Iter 正式模型 Latent 防退化诊断（P9.D）

基于 8 组动力学 × 7 种指令共 224 条留出轨迹（[p9_full_report.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/p9_eval/p9_full_report.json)，PCA 散点图见 [latent_pca.png](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/p9_eval/latent_pca.png)）：

- **维度活性（无塌缩）**：16 维 latent 中 **15 / 16 维活跃**（`std > 0.05`，均值 `std = 0.1956`，最大单维 `std = 0.3324`，仅 dim 15 接近 0 为 `0.0057`）。PCA 前 4 主成分解释方差占比 `[41.4%, 23.5%, 17.2%, 6.9%]`。
- **动力学辨识预测收益**：
  - 相对公平 6k **无 Encoder DR 基线**：8 步开环预测误差降低 **51%–82%**，24 步降低 **47%–84%**（高度 `-83.5%`、姿态 `-77.5%`、线速度 `-59.1%`、角速度 `-65.4%`、关节角 `-61.3%`）。
  - 相对 **指令+状态匹配的跨动力学 Shuffled Context**：8 步开环误差仍显著降低 **12%–62%**（高度 `-48.2%`、姿态 `-61.9%`、线速度 `-27.9%`、关节角 `-42.9%`），24 步降低 **12%–36%**，其中 `torso_payload`（线速度 `0.0251 vs 0.0399`）与未见 `heldout_heavy_combined`（关节角 `0.0178 vs 0.0271`）收益最大。
- **诚实暴露的 V1 局限（刷新跳变与运动态耦合）**：
  - 固定指令下跨动力学标准差 `inter_dynamics_l2_std = 0.5279`，而固定动力学下跨指令标准差 `intra_dynamics_l2_std = 0.6929`（信噪比 `SNR = 0.762`）；PCA 中 PC2（23.5%）清晰分离负载轻重，但 PC1（41.4%）仍耦合部分运动状态/步态相位信息。
  - 直接后果：稳态行走期间每 24 步刷新时 `‖z_new - z_old‖₂ ≈ 1.73–1.96`，引起 Actor 在刷新步的动作变化率 **`0.775`**，为保持期 **`0.373`** 的 **2.08×**。这也解释了为何标称工况下肉眼觉得无 Encoder 基线步态略更连贯。
  - **V2 明确改进方向**（不引入任何特权标签）：(1) 在同机器人同 episode 内施加轻量自监督时序不变损失 `λ_inv · ‖z(t) - z(t - Δ)‖²` 剥离步态相位耦合；(2) 部署端或训练端对 `z_dyn` 施加高频 EMA 平滑刷新（如每 4–8 步做 `z ← 0.85 z + 0.15 z_new`），消除每 0.48 s 的阶跃动作跳变。
