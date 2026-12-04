# 未来真机与百机持续学习 Replay 数据契约规范（P6）

> 代码实现：[fleet_replay.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/fleet_replay.py)。本规范确保未来接入真实 Q1 机器人与动捕场数据时，无需重写 `Q1WorldModelLearner`、`Q1ActorCriticLearner` 或 `HistoryContextEncoder`。

---

## 1. Fleet-ready Replay 连续存储 Schema（零 64 帧冗余拷贝）

每条控制周期（50 Hz, `dt = 0.02 s`）仅保存单步原子记录，通过连续环缓冲 `[num_robots/envs, T, ...]` 在采样时动态拼接 64 帧因果历史（较每步冗余存 64×97 省 **~30× 显存与网络带宽**）：

| 字段名 | 维度 / 类型 | 语义与来源 | 是否允许入模 |
|---|---|---|---|
| `actor_obs` | `(72,) float32` | `[projected_gravity(3), base_ang_vel(3), q-q_def(22), dq(22), a_{t-1}(22)]` | Actor & Encoder |
| `motor_torque` | `(22,) float32` | 上一控制周期实测/估计关节力矩（200→50 Hz 均值；仿真为 `actuator_force`，真机待标定） | 仅 Encoder |
| `imu_accel` | `(3,) float32` | `pelvis` IMU 加速度计比力 $a_{\text{site}} - g_{\text{site}}$（真机外参与重力符号待标定） | 仅 Encoder |
| `action` | `(22,) float32` | 当前控制步实际下发执行动作 $a_t$（经安全限幅后） | WM 展开动作 |
| `prev_action` | `(22,) float32` | 上一步执行动作 $a_{t-1}$ | WM 想象 `last_action` |
| `command` | `(3,) float32` | 期望基座速度指令 `[vx_b, vy_b, wz_b]` | Actor & Critic & AMP 门控 |
| `state` | `(57,) float32` | GenCoord 完整物理状态 `[root_pos(3), root_quat_wxyz(4), q(22), root_lin_vel_w(3), root_ang_vel_w(3), dq(22)]` | **仅 WM 监督与 Critic**（绝不入 Actor / Encoder） |
| `state_provenance` | `scalar uint8` | 状态来源枚举：`0 = SIM_GT`，`1 = REAL_MOCAP`，`2 = REAL_ONBOARD_EST` | 仅数据管理与过滤 |
| `timestamp` | `scalar float32` | 单调时间戳（秒），用于严格检测丢帧/通信断点（`Δt > 1.5·dt` 即切断窗口） | 仅边界校验 |
| `episode_id` | `scalar int32` | 每台机器人的单调回合编号（reset / 急停 / 重新上使能时自增） | 仅边界校验 |
| `robot_id` | `scalar int32` | 物理机器人 / 仿真环境唯一标识 | **严禁作为模型输入**，仅用于数据管理与防跨机拼接 |
| `model_version` | `scalar int32` | 采集该步时的 Policy/Encoder 版本号 | 仅审计与版本追踪 |
| `terminated` | `scalar bool` | 真实物理终止（摔倒、倾角超限、安全急停触发） | 边界校验 + 终止标记 |
| `truncated` | `scalar bool` | 非物理截断（超时、人工接管、checkpoint 断点、动捕丢跟踪） | 边界校验（不作失败惩罚） |
| `context_refresh_anchor` | `scalar bool` | 该步是否为真实 Sample-and-Hold Context 刷新锚点 | Policy 想象优先采样锚点 |
| `sim_ctx` | `(C,) float32` | 仅无 Encoder 基线占位常量（`0`），绝不存特权 DR 参数或旧版 `z_dyn` | 无 Encoder 基线 |

### 严禁事项
1. **绝不存储旧版 `z_dyn` 作为永久训练标签**：Replay 只存原始传感器，训练时由当前最新 Encoder 重新前向计算。
2. **绝不跨边界拼接**：`FleetReplayBuffer._gather_causal_enc_history` 与 `sample_wm_batch` 联合检查 `terminated | truncated`、`episode_id`、`robot_id` 与 `0 < Δt ≤ 1.5·step_dt`，已在 [smoke_and_grad_audit.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/verify_fleet_v1/smoke_and_grad_audit.json) 实测验证零泄漏。
3. **动捕真值与 `robot_id` 严禁进入 Actor 或 Encoder**。

---

## 2. 未来真机动捕场数据接入契约（仅定义规范，本轮未实现通信）

未来在真实 Q1 动捕场采集数据时，需通过离线/在线对齐管道将动捕流与机载 50 Hz 控制流融合生成 `state(57)` 与 `state_provenance = 1 (REAL_MOCAP)`：

1. **时间同步要求**：
   - 机载控制机与动捕主机通过 PTP / NTP（优先硬件触发或 PTP 亚毫秒同步）统一时钟基准；
   - 以机载 50 Hz 控制决策时刻 $t_k$ 为主时间轴，将高帧率动捕（100–240 Hz）插值对齐至 $t_k$，允许最大时间偏移 `|t_mocap - t_k| ≤ 5 ms`；超过阈值则对该步标记 `truncated = True` 切断 WM 监督窗口。
2. **坐标变换要求**：
   - 动捕刚体标记组（rigid body markers）固定在 `pelvis` 上，需离线标定外参 $T_{\text{pelvis}}^{\text{marker}}$；
   - 世界系须为右手 Z-up（重力沿 `-Z`），四元数严格统一为 **`(w, x, y, z)`** 且保证相邻帧符号连续（$q_k \cdot q_{k-1} \ge 0$），`root_pos` 原点按每回合首帧平移（或保持水平相对位移一致，因 GenCoord `rep_state` 仅使用绝对高度 $z$，不依赖水平绝对坐标 $x, y$，只需保证地板标定零点高度准确：`z_floor = 0.0 ± 2 mm`）。
3. **速度估计与滤波要求**：
   - `root_lin_vel_w (3)` 与 `root_ang_vel_w (3)` 由高帧率动捕位姿经零相位低通/Savitzky-Golay 滤波差分（或与机载 IMU 融合的离线平滑器）估计；**仅用于生成 Replay 监督 `state(57)`，允许离线非因果平滑，但绝不能将任何动捕信息回灌到 `actor_obs`、`motor_torque` 或 `imu_accel`**。
4. **有效性掩码与丢跟踪处理**：
   - 动捕遮挡、重投影残差超限、或跳变（单步位移 `> 0.15 m` 或角变 `> 0.35 rad`）时，在丢跟踪前的最后一个有效帧置 `truncated = True`，丢跟踪期间不入库或标记 `state_provenance = 2 (REAL_ONBOARD_EST)` 供 WM 采样器跳过；
   - 关节端 `q / dq` 来自机载 500 Hz `JointStateArray` 重采样，需确认与 `Q1_CANONICAL_JOINT_NAMES` 22-DoF 序逐位一致。

---

## 3. 已验证 vs 未验证硬件项清单

| 项目 | 状态 | 备注 |
|---|---|---|
| Replay Schema、动态 64 帧窗口、4 类边界隔离 | **VERIFIED（仿真实测）** | `verify_fleet_v1.py` 实测零跨边界与零未来泄漏 |
| 64×97 TCN + 24 步 Sample-and-Hold + 双 ONNX 导出 | **VERIFIED（仿真实测）** | Actor & Encoder ONNX 误差 `0.00e+00` |
| 真机 Q1 `JointStateArray.effort` 物理语义与噪声 | **UNVERIFIED** | 需真机台架验证；已预留 `--encoder.no-use-motor-torque` 开关 |
| 真机 Q1 `Imu.linear_acceleration` 外参与重力符号 | **UNVERIFIED** | 需真机标定验证；已预留 `--encoder.no-use-imu-accel` 开关 |
| 真实动捕场时钟同步与 `REAL_MOCAP` 入库管道 | **UNVERIFIED（本轮范围外）** | 契约已冻结，待实机阶段对接 |
