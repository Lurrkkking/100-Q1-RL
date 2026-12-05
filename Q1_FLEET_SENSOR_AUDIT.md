# Q1 Fleet RL — 真机传感器接口与数据采集只读工程审计报告 (`Q1_FLEET_SENSOR_AUDIT.md`)

> **审计日期**：2026-12-05  
> **审计性质**：严格只读工程审计（未部署新 Policy、未启动电机、未发送关节控制指令、未修改原部署工程或机器人状态）。  
> **审计对象**：
> - 仿真与 Fleet-A 基模工作区：`/root/autodl-tmp/supermimic_ws`（`q1_supermimic` + `q1_fleet_a_reinit_12000` ONNX）
> - Q1 C++ ARM64 部署仓库：`https://github.com/Lurrkkking/Q1-X86crossARM-OnboardDeploy`（只读克隆至临时目录，commit `896dec4`，`main`）
> - 历史参考脚本与配置：`/root/autodl-tmp/HumanoidSoccer-g1q1/scripts/sim2real_q1_paid_ros2.py`、`/root/autodl-tmp/Humanoid-Goalkeeper-finetune/sim2sim/configs/q1_stage2.yaml`、`/root/autodl-tmp/Humanoid-Goalkeeper-finetune/legged_gym/resources/robots/q1/q1_box_footcoll.urdf`
>
> **执行环境边界声明**：本审计在 AutoDL 云端 x86_64 训练容器（`autodl-container-4e0e468bcd-80cbf045`，`172.17.0.5`，无 `/opt/ros`、无实验室局域网 `192.168.1.x` / `10.1.1.x` 物理连通）上完成。因此**本轮无法从当前主机直接连接真机板端进行实时 10–30 s 被动采集**；所有依赖真机实时波形的结论均严格标注为 **`UNVERIFIED`** 或基于部署仓已存档现场日志/报告明确标注证据等级，并在第 6 节给出可直接于板端执行的零电机被动采集命令。

---

## 0. 证据等级定义与执行摘要

| 标签 | 含义 |
|---|---|
| **`VERIFIED`** | 已通过源码及真实 Q1 机器人现场测试数据/报告/回放夹具交叉核实 |
| **`SOURCE_ONLY`** | 仅通过源码、消息 `.msg` 定义、URDF 或配置文件确认，缺乏真机实测波形 |
| **`INFERRED`** | 基于现有源码、现场报告与物理关系推断，尚未经真机直接标定 |
| **`UNVERIFIED`** | 尚未确认（缺少真机实时数据、厂商驱动源码或物理标定） |

### 关键发现速览
1. **Motor Torque (`effort`) — 当前唯一核心硬阻塞 (`UNVERIFIED`)**：`aimdk_msgs/msg/JointState.msg` 确有 `float64 effort` 字段且板端 22 轴全量发布（`VERIFIED` 存在性），但**无 `current`/`motor_current` 字段**；现有 C++ 控制器（`q1_feedback.cpp`）完全忽略 `effort`，部署仓内无任何真机 `effort` 数值波形或厂商驱动文档，**物理语义（实测/电流估算/PD指令）、单位、轴侧（电机侧 vs 减速器输出侧）、符号、延迟与是否恒零均 `UNVERIFIED`**。
2. **IMU Linear Acceleration — 静态与动态语义均已有真机证据，但安装偏置未标定 (`VERIFIED` 语义/单位 + `UNVERIFIED` 位置偏置)**：`/aima/hal/imu/state` (`sensor_msgs/msg/Imu`) 实测 ~350–498 Hz 发布三轴 `linear_acceleration`；厂商 `params_legged_odometry_q1.yaml` 声明 `body_reference_frame=pelvis`、`imu_linear_acc_includes_gravity=true`；静止实测 `R(q)^T[0,0,+1]` 与加速度计夹角误差 **0.059°**，且 C++ `PelvisDelayKF` 在真实冲刺日志上直接以 `m/s²` 比力（`~[0,0,+9.81]`）积分将 280 ms 延迟 LuMo RMSE 从 `31.55 cm` 降至 `3.71 cm`（`VERIFIED`）。但 **IMU 相对 URDF `pelvis` 原点的精确三维偏移、3 轴零偏/噪声 PSD 及滤波带宽 `UNVERIFIED`**。
3. **固件时钟域严重漂移 (`VERIFIED`)**：真机实测 `JointStateArray.header.meas_stamp == 0`、`header.sequence == 0`，且 `JointStateArray.header.stamp` / `Imu.header.stamp` 曾较板端 Unix 时钟快 **+6.6 s / +7.7 s** 并跨总线（SPI 臂 / CAN 腿 / CAN IMU）漂移。长期数据采集必须以板端单调时钟 `int64` 纳秒接收时间为主轴，同时保留原始源端戳。
4. **C++ 运行时不支持 ONNX / TCN (`SOURCE_ONLY`)**：现有 C++ ARM64 仅含极简 `Q1ACT001` 4 层 ELU MLP 推理器（`actor.cpp`），**无法直接运行 Fleet-A 的 `LayerNorm+GELU` Actor 与 `Conv1d+ChannelLayerNorm+SiLU` 64×97 Causal TCN Encoder**。
5. **观测接口陷阱 (`SOURCE_ONLY`)**：原 Goalkeeper Stage2 (`stage2_obs.cpp`) 与 Fleet-A 在特征顺序（`ang_vel` vs `gravity` 相反）、硬编码缩放（`0.25/0.05` vs ONNX 内置归一化）、历史长度与排列顺序（5 帧 newest-first vs 4 帧 oldest-to-newest）及 `LocomotionPolicy` 肘部默认角（`0.3` vs `1.3 rad`）上**多处冲突，严禁沿用**。

---

## 1. 真机 ROS 2 Topic 与消息类型清单

基于 `Q1-X86crossARM-OnboardDeploy` 源码（`operator_dryrun.cpp`、`q1_feedback.cpp`、`ros_command.cpp`、`clear_lumo_bridge.cpp`、`ros2_ws/src/aimdk_msgs/`）及板端现场实测报告（`Q1_ARM_SHADOW_FIELD_REPORT.md:34-40`、`docs/Q1_NO_LUMO_HARDWARE_BRINGUP.md:25-33,75-91`、`wired-2real.md:175-225`）：

### 1.1 板端核心 ROS 2 运行环境 (`VERIFIED`)
- **硬件与系统**：PrimeBot Q1 RK3576 6 核 ARM64，8 GB RAM，Ubuntu 22.04.5 `aarch64`，kernel `6.1.141-rk3576`，固件 `test-qy2502_1_v2d0-soc0-v1.0.0.4-R-202609302245`。
- **ROS 2 / DDS**：ROS 2 Humble，`/opt/ros/humble/setup.bash` + `/robot/software/interface/setup.bash`，默认 `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`，`ROS_DOMAIN_ID=0`，`ROS_LOCALHOST_ONLY=0`。
- **Fast DDS 白名单限制 (`VERIFIED`, `Q1_NO_LUMO_HARDWARE_BRINGUP.md:28-33`)**：板端系统进程使用 `/robot/software/entry/cfg/develop/ros_dds_configuration.xml`，`interfaceWhiteList` 仅包含 `127.0.0.1`、`10.1.1.100` (`eth0`)、`192.168.88.88` (`p2p0`)，**不含 `wlan0` (`192.168.1.x`)**；跨机直订 `/aima/hal/*` 必须走有线直连 `eth0 (10.1.1.100)`，或由板端进程本地消费后转发。板端 `p2p0` 热点存在严重 TX 丢包（`TX dropped: 1459`），不可用于 DDS/SSH。

### 1.2 Topic 清单

| Topic | 消息类型 | 方向 / Publisher | QoS（Pub / Sub 要求） | 实测频率 | 证据等级 | 备注与风险 |
|---|---|---|---|---|---|---|
| `/aima/hal/joint/state` | `aimdk_msgs/msg/JointStateArray` | Pub: `/device_manager_node` (`aimrt_main`) | Pub: `BEST_EFFORT / TRANSIENT_LOCAL`<br>Sub: `BEST_EFFORT / VOLATILE` (KeepLast 10) | **~700 Hz** (11/22)<br>**820–950 Hz** (11/23, 均值 ~843 Hz) | **`VERIFIED`** | 22 轴齐全，按 **SDK wire order** 排列；`meas_stamp=0`、`sequence=0`；`TRANSIENT_LOCAL` 订阅新加入时可能回放积压帧。 |
| `/aima/hal/imu/state` | `sensor_msgs/msg/Imu` | Pub: `/device_manager_node` (`aimrt_main`) | Pub: `BEST_EFFORT / TRANSIENT_LOCAL`<br>Sub: `BEST_EFFORT / VOLATILE` (KeepLast 10) | **~350 Hz** (11/22)<br>**492–498 Hz** (11/23, 均值 ~484 Hz) | **`VERIFIED`** | `frame_id="q1_imu_state"`；含 `orientation`、`angular_velocity`、`linear_acceleration`；`header.stamp` 存在 `+7.7 s` 域漂移。 |
| `/aima/hal/joint/command` | `aimdk_msgs/msg/JointCommandArray` | Sub: 系统 HAL<br>Pub: 单一控机进程（`CommandLoop`） | `BEST_EFFORT / VOLATILE` (KeepLast 10) | C++ 输出 **200 Hz**<br>SDK 文档标称 500–1000 Hz（<100 Hz 触发 Watchdog） | **`VERIFIED`** | **严禁多发布者**；必须按实收 **SDK wire order** 填充 22 槽；`velocity=0, effort=0`。 |
| `/aima/hds/diagnostic_list` | `aimdk_msgs/msg/DiagnosticInfoArray` | Pub: `device_manager_node` + 系统节点 | 混用 `BEST_EFFORT / TRANSIENT_LOCAL` 与 `VOLATILE` (depth 100) | 事件触发（健康期无心跳） | **`VERIFIED`** | 含 351 条 `qy2502_1` MDU `H1-Fatal` 故障码；需区分历史公开 SDK 与板端实装 3 个 HDS 消息定义（`factory_interfaces/hds/`）。 |
| `/upper_body_joint_states` | `sensor_msgs/msg/JointState` | 系统高层栈（非 HAL 运控态可见） | 未确认 | 未确认 | **`VERIFIED`** (11/05 实测) | **不可用于全身运控**：仅含上身 10 轴 `position`，`velocity=[]`、`effort=[]`（`wired-2real.md:219`）。 |
| `/torso_imu_orientation` | `nav_msgs/msg/Odometry` | 系统高层栈 | 未确认 | 未确认 | **`SOURCE_ONLY`** | 非标准 `Imu`，且子坐标系未经标定确认（`wired-2real.md:449`）。 |
| `/aima/mc/custom/joint/command` | 未用于底层控机 | MC 高层自定义接口 | — | — | **`SOURCE_ONLY`** | `command_loop.cpp:14` 明确拒绝向此话题输出。 |
| `/q1/operator/command` & `/q1/operator/status` | `std_msgs/msg/String` (JSON) | Operator ↔ 手柄/上位机 | `RELIABLE` | status 50 Hz / 事件 | **`VERIFIED`** | 控制状态机与遥测。 |
| `/lumo/pelvis_odom` & `/lumo/ball_odom` | `nav_msgs/msg/Odometry` | 可选 `q1_clear_lumo_bridge` | `SensorDataQoS` (`BEST_EFFORT`, KeepLast 1) | 受 ZMQ LuMo 流驱动（~23–120 Hz） | **`VERIFIED`** | 生产 Operator 实际改走**进程内** `LumoLocomotion` ZMQ 直连，不经 ROS topic 跳（`Q1_CLEAR_REAL_SHADOW_REPORT.md:83`）。 |

### 1.3 `aimdk_msgs` 关键消息定义核对 (`VERIFIED` ABI 与板端一致，`Q1_ARM_SHADOW_FIELD_REPORT.md:24-31`)

- **`ros2_ws/src/aimdk_msgs/hal/msg/JointState.msg:1-7`**：
  ```text
  string name
  float64 position
  float64 velocity
  float64 effort
  int16 coil_temp
  int16 motor_temp
  uint8 motor_vol
  ```
- **`ros2_ws/src/aimdk_msgs/hal/msg/JointStateArray.msg:1-3`**：`MessageHeader header` + `JointState[] joints`
- **`ros2_ws/src/aimdk_msgs/common/MessageHeader.msg:1-11`**：`builtin_interfaces/Time stamp`、`string frame_id`、`uint32 sequence`、`builtin_interfaces/Time meas_stamp`
- **`ros2_ws/src/aimdk_msgs/hal/msg/JointCommand.msg:1-6`**：`string name`、`float64 position`、`float64 velocity`、`float64 effort`、`float64 stiffness`、`float64 damping`

---

## 2. Motor Torque 审计（P1 — 最高优先级）

### 2.1 仿真 Motor Torque 基准定义 (`VERIFIED`)
- **源码**：`q1_supermimic/src/q1_supermimic/env/q1_velocity_env.py:384-396`、`mjlab_research/src/mjlab/actuator/pd_actuator.py:64-68`、`mjlab_research/src/mjlab/entity/data.py:457-463`、`q1_asset.py:93-99,213-236`。
- **精确定义**：
  - 使用 `IdealPdActuator`（MuJoCo `<motor>` 驱动器，gear=1），在每个 200 Hz（5 ms）物理子步计算 `tau = clip(Kp*(q_target - q) - Kd*dq, -effort_limit, +effort_limit)`；
  - 读取实际施加到关节的执行器力矩 `robot.data.actuator_force`（单位 **Nm**，减速器输出端/关节空间，规范 22 关节序，`effort_limit = 36 Nm` 髋膝腰 / `22 Nm` 踝臂）；
  - 对上一个 20 ms 控制周期内 **4 个 200 Hz 子步取算术均值**（`tau_sum / 4.0`），作为当前控制步 $t$ 的 `motor_torque[72:94]` 输入（reset 首步 $t=0$ 为 `0`）；
  - 训练期叠加 `Gaussian(σ = 0.25 Nm)` 测量噪声（`history_encoder.py:61`）。

### 2.2 真机 Motor Torque 七项必查核对表

| # | 必查项 | 审计结论 | 证据等级 | 源码路径 / 现场依据 |
|---|---|---|---|---|
| 1 | 能否获取全部 22 个关节的 `effort` 字段 | 消息结构中 22 轴均带 `float64 effort` 字段，板端 11/23 实测单帧含完整 22 关节（`position`/`velocity`/`effort` 字段均存在且有限值校验通过，`record.py:46-49`、`Q1_NO_LUMO_HARDWARE_BRINGUP.md:82`）。但现有 C++ 控制器 `q1_feedback.cpp:32` **完全未读取 `j.effort`**，仅在 1/10 抽样 `trace_ros` CDR 中无损留存。 | **`VERIFIED`**（字段存在且 22 轴可读）<br>**`UNVERIFIED`**（数值有效性） | `JointState.msg:4`、`q1_feedback.cpp:29-35`、`deploy/q1_state_viewer/feedback.py:45-46`、`deploy/q1_recording/record.py:46-49`、`Q1_NO_LUMO_HARDWARE_BRINGUP.md:82` |
| 2 | 物理语义（实测力矩 / 电流估算 / PD 计算 / 目标 / 前馈） | **未知**。部署仓注释明确写明 `"effort 含义以固件接口为准"`（`deploy/q1_state_viewer/README.txt:136`）。板端 `device_manager_node` 为厂商闭源二进制（`aimrt_main`），本工作区与部署仓均无其驱动源码，且无任何已解码的真机 `effort` 数值记录。 | **`UNVERIFIED`** | `deploy/q1_state_viewer/README.txt:136`、`HISTORY_CONTEXT_ENCODER_AUDIT.md:21`、`docs/STAGE2_ORIGINAL_SIM2SIM_PARITY_AUDIT.md:41` |
| 3 | 单位（Nm / A / 归一化 / 其他） | **未知**。`JointState.msg` 无单位注释；无实测静止重力矩对照数据，无法区分 Nm、mNm、A 或标幺值。 | **`UNVERIFIED`** | `JointState.msg:1-7` |
| 4 | 作用侧（电机轴侧 vs 减速器输出端关节力矩） | **未知**。需在机器人静立或悬空已知姿态下，对比重力静力矩（$J^T m g$ / MuJoCo 静立力矩，标称静立腿部 L2 约 `2.94 Nm`，`HISTORY_CONTEXT_ENCODER_AUDIT.md:47`）与实测 `effort` 量级及比值，确认是否已乘减速比。 | **`UNVERIFIED`** | `HISTORY_CONTEXT_ENCODER_AUDIT.md:47` |
| 5 | 关节排列顺序与正负方向 | 排列顺序为 **SDK wire order**（见第 5 节，22 槽与规范序完全不同，必须按 `j.name` 重排，`VERIFIED`）。`position`/`velocity` 正方向与 URDF 一致（实机站立/踢球闭环验证，`VERIFIED`），但 **`effort` 正负号是否与 `position`/`velocity` 正向一致**（驱动力矩 vs 负载反力矩）尚未核实。 | 顺序 **`VERIFIED`**<br>方向 **`UNVERIFIED`** | `sdk-wire-order-fixture.json:1-112`、`WIRE_ORDER_FIX.txt:12-34`、`q1_feedback.cpp:10-20` |
| 6 | 实际频率、时间戳、滤波与延迟 | Topic 发布率实测 **~700 Hz**（11/22）至 **820–950 Hz**（11/23，均值 ~843 Hz）；总线分 **SPI（臂）与 CAN（腿）**（`stamp_adapter.hpp:13`）；`meas_stamp=0`、`header.stamp` 存在跨总线漂移；`effort` 通道内部电流环/滤波截止频率与群延迟未知。 | 频率/时钟 **`VERIFIED`**<br>滤波/延迟 **`UNVERIFIED`** | `Q1_ARM_SHADOW_FIELD_REPORT.md:36`、`Q1_NO_LUMO_HARDWARE_BRINGUP.md:89`、`stamp_adapter.hpp:6-14` |
| 7 | 是否存在恒零、缺失、异常值或未填充 | 本机无 Q1 实时连接且部署仓未提交已解码的真机 Q1 `effort` 日志（`datasets/real/locomotion_no_vicon/` 为 29-DoF G1 数据，不可混用），因此无法排除在禁用/阻尼/运控态下部分或全部关节 `effort` 恒零或噪声异常。 | **`UNVERIFIED`** | `datasets/real/locomotion_no_vicon/20261103_220414_906710/samples.jsonl`（29-DoF G1） |

### 2.3 备选电机电流通道核查 (`SOURCE_ONLY`)
- 完整检索 `ros2_ws/src/aimdk_msgs/` 全部 33 个 `.msg` 文件：除 `JointState.msg`（字段仅 `name, position, velocity, effort, coil_temp, motor_temp, motor_vol`）外，**不存在任何 `current`、`motor_current` 或 `estimated_torque` 消息字段**（仅 `Bms.msg` 含整机电池母线电流，非单关节电流）。
- `locomotion_deploy/hardware.py:29` 中的 `motor_current` / `estimated_joint_torque` 属于 Unitree G1 SDK 封装，与 PrimeBot Q1 `aimdk_msgs` 无关。
- **工程结论**：Q1 ROS 2 接口中获得关节力矩的**唯一候选源就是 `JointState.effort`**。若现场验证其不可用/恒零/非实测力矩，**严禁未经验证地用软件 PD 公式 $K_p(q^*-q)-K_d\dot{q}$ 冒充实测力矩**（会丢失真实外负载/摩擦/电机饱和/热降额动力学信息）；应利用已验证的硬件开关 `--encoder.no-use-motor-torque`（`history_encoder.py:44,146`）重训无力矩版 Encoder，或短期先用 Scheme B（`q1_fleet_b_actor.onnx`，291D 无 Encoder）过渡。

### 2.4 真机台架验证判据（需在板端执行被动/半被动检查）
1. **静置/上使能对比**：分别在断使能（平躺/吊装）与站立（`stand`）下采集 10–30 s `JointStateArray.effort`；确认非恒零、无 NaN/Inf，且支承腿 `hip_pitch / knee / ankle_pitch` 静立力矩与 MuJoCo 静立期望值（Nm 级，腿部 L2 ~2.9–3.5 Nm）同量级、同符号。
2. **外扰动响应验证（区分实测 vs 前馈/纯 PD）**：在 `HOLD_CURRENT` 或低增益下轻推手臂/躯干，观察 `effort` 是否随外力同步变化、符号是否与抵抗位移的驱动力矩一致，并与本地计算的 `Kp*(q_cmd - q) - Kd*dq` 对比延迟与饱和上限（36 / 22 Nm）。
3. **50 Hz 窗口聚合对齐**：若验证通过，在 50 Hz 控制步 $t_k$ 处，对 $(t_{k-1}, t_k]$ 内全部 ~14–18 帧（700–900 Hz）有效 `effort` 做时间/算术平均，严格对齐仿真 4×200 Hz 子步均值语义。

---

## 3. IMU Linear Acceleration 审计（P2 — 最高优先级）

### 3.1 仿真 IMU Acceleration 基准定义 (`VERIFIED`)
- **源码**：`q1_supermimic/src/q1_supermimic/assets/q1_asset.py:164-182`、`q1_velocity_env.py:189-195,352-354`。
- **精确定义**：
  - MuJoCo 原生 `mjSENS_ACCELEROMETER` 传感器 `imu_lin_acc`，挂载于 `pelvis` 原点 `imu_in_pelvis` site（`pos=(0, 0, 0)`，姿态与 `pelvis` 重合：前 `+X`、左 `+Y`、上 `+Z`）；
  - 输出 site 局部系**比力（specific force）**：$f = a_{\text{site}} - g_{\text{site}}$，单位 **m/s²**；
  - 仿真直立静止实测值为 **`[0, 0, +9.726..+9.81] m/s²`**（`HISTORY_CONTEXT_ENCODER_AUDIT.md:17,46`）；训练期叠加 `Gaussian(σ = 0.15 m/s²)` 噪声（`history_encoder.py:62`）。

### 3.2 真机 IMU Linear Acceleration 六项必查核对表

| # | 必查项 | 审计结论 | 证据等级 | 源码路径 / 现场依据 |
|---|---|---|---|---|
| 1 | 是否实际提供三轴加速度 | **是**。`/aima/hal/imu/state` (`sensor_msgs/msg/Imu`) 持续发布 `linear_acceleration.{x,y,z}`，并带 `linear_acceleration_covariance[0]` 有效标志（`!= -1`）。已在真实 Q1 Clear 冲刺闭环中被 `operator_dryrun.cpp:427-431` → `PelvisDelayKF::push_imu()` 实时消费。 | **`VERIFIED`** | `operator_dryrun.cpp:427-431`、`pelvis_delay_kf.cpp:285-356`、`deploy/q1_state_viewer/feedback.py:50-57`、`analysis/delay_comp_20261127/run_causal_real_replay.py:168-171` |
| 2 | 单位是否为 `m/s²` | **是**。`PelvisDelayKF` 以 `gravity_m_s2 = 9.80665`、`max_accel_norm_m_s2 = 80.0` 直接将 `msg->linear_acceleration` 经四元数旋转至世界系做水平二次积分（`p += v*dt + 0.5*a*dt^2`），在真实 Q1 Stage-1 冲刺日志（`q1-20261127T061446`、`q1-20261127T061703`）上将 280 ms 延迟 LuMo 位置 RMSE 从 **`31.55 cm / 30.61 cm`** 降至 **`3.71 cm / 4.05 cm`**（若单位为 `g` 会差 9.8× 必然发散）。 | **`VERIFIED`** | `pelvis_delay_kf.hpp:38,95-96`、`pelvis_delay_kf.cpp:315-318`、`analysis/delay_comp_20261127/causal_real_replay_results.json:4-23,56-75` |
| 3 | 比力（specific force）还是已去重力线加速度 | **比力（包含重力，直立静止约 `[0, 0, +9.81] m/s²`）**。三重独立证据一致：(a) 原厂 `legged_odom` 配置 `params_legged_odometry_q1.yaml` 明确设为 `imu_linear_acc_includes_gravity=true`；(b) 实机静止样本检验 `R(q)^T * [0, 0, +1]` 与加速度计方向误差仅 **0.059°**（反号/转置错误为 14.82°）；(c) `PelvisDelayKF` 注释与代码按 `a_world ≈ [0, 0, +g]` 解释 `accel_body` 并成功通过真实冲刺回放。 | **`VERIFIED`** | `deploy/q1_state_viewer/FRAME_AUDIT_20261110.txt:40-43`、`pelvis_delay_kf.hpp:95-96`、`pelvis_delay_kf.cpp:316-318` |
| 4 | IMU 坐标系与 `pelvis` 坐标系之间的旋转关系 | 原厂 `params_legged_odometry_q1.yaml` 使用 `body_reference_frame=pelvis`，现有标定配置均设 **`pelvis_from_imu_wxyz = [1, 0, 0, 0]`（`R_B_I = I`）**；`orientation` 遵循 `R_U_I`（局部→IMU 世界），故 `g_b = R(q)^T [0, 0, -1]`。**注意**：静态重力检验（0.059°）能验证 Z 轴与滚转/俯仰一致性，**不能单独排除小角度绕 Z 轴安装偏斜**；不过 `PelvisDelayKF` 在水平 XY 冲刺中直接旋转 `accel_body` 取得 3.7 cm 精度，说明 X/Y 主轴方向与符号基本正确，仍建议在现场做前后/左右/滚转/俯仰手动激励复核。 | 主轴方向与 `+Z` **`VERIFIED`**<br>精确小角度标定 **`INFERRED`** | `FRAME_AUDIT_20261110.txt:40-44,70`、`config/lumo-192.168.1.100.yaml:81-85`、`causal_real_replay_results.json:14-23` |
| 5 | IMU 实际安装位置及相对 `pelvis` 原点的偏移 | **未标定且 URDF 中缺失**。检视 `q1_box_footcoll.urdf` 与官方 `deploy/q1_cpp/official/q1_v3.urdf`，**均未定义 `imu_link` 或 IMU `<joint>` 偏置**；`FRAME_AUDIT_20261110.txt` 亦未记录 IMU 相对 `pelvis` 原点的物理安装坐标 $r_{\text{pelvis}\to\text{imu}}$。若 IMU 实际安装于躯干或 pelvis 偏心位置（例如偏移 `5–15 cm`），高角加速度/角速度运动（$\dot{\omega}\times r + \omega\times(\omega\times r)$）将在动态步态中引入 `0.5–2 m/s²` 以上的离心/切向加速度偏差。 | **`UNVERIFIED`** | `official/q1_v3.urdf`、`q1_box_footcoll.urdf`、`q1_asset.py:164`（仿真设 `pos=(0,0,0)`） |
| 6 | 轴向符号、采样频率、滤波、噪声与时间戳 | 频率实测 **~350 Hz**（11/22）至 **492–498 Hz**（11/23，均值 ~484 Hz）；`frame_id="q1_imu_state"`；`header.stamp` 相对板端时钟存在 ~`+7.7 s` 域偏与漂移（`stamp_adapter.hpp:11-14`）；**本轮无法对静止真机做 10–30 s 实测，三轴静态均值、标准差、模长、零偏与内部低通滤波带宽均为 `UNVERIFIED`**（参考：`PelvisDelayKF` 在冲刺日志上调定的过程噪声为 `accel_noise_std = 1.5 m/s²/√Hz`，高于仿真 50 Hz 注入的 `σ = 0.15 m/s²`，提示真机高频冲击/振动幅值可能显著大于仿真白噪声）。 | 频率/时钟 **`VERIFIED`**<br>噪声/零偏/滤波 **`UNVERIFIED`** | `Q1_ARM_SHADOW_FIELD_REPORT.md:37,62`、`Q1_NO_LUMO_HARDWARE_BRINGUP.md:90`、`pelvis_delay_kf.hpp:43` |

### 3.3 严禁“静态翻轴即对齐”的动态验证要求
- 即使后续静止采集证实真机静止均值约 `[0, 0, +9.81] m/s²`，**仍必须做两项动态核验**：
  1. **物理安装点测量（CAD / 实尺 / 厂商确认）**：确认 IMU 所在刚体（是 `pelvis` 还是经 `waist_roll/yaw` 活动的 `torso_link`！）及其相对 `pelvis` 原点的偏移 $r$。若在 `torso_link` 上，或相对 `pelvis` 偏移 `> 2 cm`，应优先**修改仿真 MuJoCo `imu_in_pelvis` 挂载刚体与 `pos`** 并重训/微调 Encoder，而非在真机用带噪角加速度差分做刚体补偿（$\dot{\omega}$ 数值差分噪声极大）。
  2. **低频低通与抗混叠**：真机 IMU ~350–498 Hz 而 Encoder 仅 50 Hz，步态着地冲击会在 50 Hz 降采样时发生混叠；建议对 $(t_{k-1}, t_k]$ 内 7–10 帧原始加速度做箱式均值或 15–20 Hz 零相位/二阶 Butterworth 抗混叠滤波（并与仿真 4 子步均值对齐）。

---

## 4. 仿真与真机 97 维 Encoder 输入及 72 维本体感知接口对照表（P0 & P3）

### 4.1 97 维 Encoder 单帧接口对照表（含 Actor 72 维）

参考基模：`q1_fleet_a_reinit_12000`（`q1_fleet_a_reinit_actor.onnx` + `q1_fleet_a_reinit_encoder.onnx` 元数据与 `q1_velocity_env.py:336-368`、`history_encoder.py:6-14`、`export.py:167-189,255-274`）。

| Slice | 特征名 | Dim | 仿真 Fleet-A 定义 (`VERIFIED` 仿真) | 真机 Q1 来源（`Q1-X86crossARM-OnboardDeploy`） | 真机对齐状态 | 关键差异与适配注意 |
|---|---|---:|---|---|---|---|
| `[0:3]` | `projected_gravity_b` | 3 | `quat_apply_inverse(root_link_quat_w, [0,0,-1])`（无缩放，ONNX 内置归一化） | `/aima/hal/imu/state` → `orientation(w,x,y,z)` → `[-2(xz-yw), -2(yz+xw), -(1-2(x²+y²))]`（`stand.cpp:53`） | **`VERIFIED`** | 数学公式与 `mjlab` `quat_apply_inverse` 逐位一致；**与 `stage2_obs.cpp` 相反，Fleet-A 中重力在 `[0:3]`、角速度在 `[3:6]`**！ |
| `[3:6]` | `base_ang_vel_b` | 3 | `robot.data.root_link_ang_vel_b`（`rad/s`，**无 `0.25` 缩放**） | `/aima/hal/imu/state` → `angular_velocity.{x,y,z}`（`rad/s`，`q1_feedback.cpp:43`） | **`VERIFIED`** | **严禁乘 `0.25`**（Goalkeeper `stage2_obs.cpp:57` 与 `StandPolicy` 乘了 `0.25`，Fleet-A 为原始 `rad/s` 由 ONNX 内置 normalizer 处理）。 |
| `[6:28]` | `joint_pos_rel` | 22 | `joint_pos - Q1_DEFAULT_JOINT_ANGLES`（`rad`，规范 22 轴序，无缩放） | `/aima/hal/joint/state` → 按 `j.name` 重排至规范序后减 `default_pose` | **`VERIFIED`** | 必须按 `j.name` 重排（SDK wire order ≠ 规范序）；**肘部 `q_default = 1.3 rad`**，严禁误用 `locomotion.cpp:10` 的 `0.3 rad` 或 80D 的 `0.0`。 |
| `[28:50]` | `joint_vel` | 22 | `robot.data.joint_vel`（`rad/s`，规范 22 轴序，**无 `0.05` 缩放**） | `/aima/hal/joint/state` → 按 `j.name` 重排后的 `j.velocity`（`rad/s`） | **`VERIFIED`** | **严禁乘 `0.05`**（`stage2_obs.cpp:63` 与 `StandPolicy` 乘了 `0.05`）。 |
| `[50:72]` | `prev_executed_action` | 22 | 上一 50 Hz 控制步实际执行动作 $a_{t-1} \in [-8, 8]$（`q1_velocity_env.py:379,397`，reset 首步为 `0`） | 控制循环本地缓存 | **`SOURCE_ONLY`** | **必须区分三类动作**：① Policy 原始输出 `a_raw`（ONNX 已 `8*tanh(raw/8)`）；② 安全位置限幅后 `a_safe`；③ 200 Hz `CommandSupervisor` 限步后实际下发 `a_cmd`（见 4.2）。 |
| `[72:94]` | `motor_torque` | 22 | 上一 20 ms 周期 4×200 Hz `actuator_force` 均值（`Nm`，含 PD 与 `±36/±22 Nm` 限幅，reset 首步为 `0`） | `/aima/hal/joint/state` → 按 `j.name` 重排后的 `j.effort`（需 50 Hz 窗口聚合） | **`UNVERIFIED`** | **最高优先级阻塞项**：物理语义、单位、轴侧、正负号、延迟及是否非零均未实测验证。 |
| `[94:97]` | `imu_lin_acc` | 3 | MuJoCo `mjSENS_ACCELEROMETER` @ `pelvis` 原点比力 $f = a_{\text{site}} - g_{\text{site}}$（`m/s²`，静立约 `[0,0,+9.81]`） | `/aima/hal/imu/state` → `linear_acceleration.{x,y,z}`（需 50 Hz 抗混叠/均值聚合） | **语义/单位 `VERIFIED`**<br>**偏置/噪声 `UNVERIFIED`** | 实机已验证为 `m/s²` 比力（`[0,0,+9.81]`）；但安装点相对 `pelvis` 偏移、高频冲击噪声谱与内部滤波未标定。 |

### 4.2 现有 72 维与控制器参数逐项复核（Fleet-A vs 现有 C++ 策略）

| 配置项 | Fleet-A 仿真与 ONNX 合同 (`VERIFIED` 仿真) | Goalkeeper Stage2 (`stage2_obs.cpp` / `clear_contract.hpp`) | Stand (`stand.cpp`) | Locomotion (`locomotion.cpp`) | 对齐结论与避坑点 |
|---|---|---|---|---|---|
| **Actor 输入结构** | `obs_history_flat [1, 288]` (`4×72`, **oldest→newest**) + `command [1, 3]` (`[vx_b, vy_b, wz_b]`) + `z_dyn [1, 16]` | `373D`：`5×50` proprio (**newest-first**) + `4×22` action (**newest-first**) + `10×3` ball + `goal(2)` + `target(2)` + `eta(1)` | `365D`：按通道分块 `4` 帧 newest-first + `gravity(3)` + `phase(1)` | `77D/80D`：单帧无历史，无 `vx,vy,wz`（用 `dir(2)+speed(1)+face(2)`） | **结构完全不兼容**；必须新增独立 `FleetPolicy` / `FleetObsBuilder`，**切勿复用 `Stage2Observations` 或 `StandPolicy` 拼装顺序**。 |
| **历史帧顺序** | Actor `4×72` 与 Encoder `64×97` 均严格 **`[oldest, ..., newest]`**（`q1_runner.py:305,311`，`export.py:260`） | **Newest-first**（`push_front`，`stage2_obs.cpp:144,319`） | **Newest-first**（`stand.cpp:64`） | 无历史 | **高危隐性 Bug 源**：若把 newest 放索引 0，TCN 因果卷积末端 tap 会取到最旧帧导致完全失效！ |
| **冷启动填充** | Actor `4` 帧复制首帧；Encoder `64` 帧左侧 clamp 复制首帧且 `enc_valid_mask = [0×63, 1]`（`q1_runner.py:284-291`） | 5 帧 proprio 复制首帧，4 帧 action 置 0 | 4 帧 history 置 0 | 无 | Encoder 必须正确维护 `valid_mask`（从 `[0×63, 1]` 逐拍左移补 `1`，满 64 帧后全 `1`）。 |
| **输入归一化** | ONNX **内置** `_CudaGraphNormalization`（Actor 72D + 3D，Encoder 97D），外部传**原始物理单位** | 外部硬编码 `ang_vel*0.25`, `dq*0.05`, `clip(±100)`；`Q1ACT001` `norm=0` | 外部硬编码 `ang_vel*0.25`, `dq*0.05`, `clip(±100)` | 外部无缩放，`Q1ACT001` 内置 `mean/denom` | Fleet-A 外部**禁止**再乘 `0.25`/`0.05` 或截断到 `±100`（除防 NaN/Inf 安全检验）。 |
| **默认关节角 `q_default`** | 腿 `[-0.2,0,0,0.5,-0.2,0]×2`，腰 `[0,0]`，左臂 `[0,0.14,0,1.3]`，右臂 `[0,-0.14,0,1.3]` | **完全一致**（`clear_contract.hpp:42-48`） | **完全一致**（`stand.cpp:8-9`） | **不一致**（肘部 `0.3` 或 `0.0`，`locomotion.cpp:9-10`） | 一致项可直接复用 `clear_contract.hpp::kDefaultDofPos`。 |
| **Action Scale & Bound** | `q_target = q_default + 0.25 * action`，ONNX 输出已 `8.0 * tanh(raw / 8.0)`（`[-8, +8]`，对应 `±2.0 rad`） | `0.25`，`clip(±100)` | `0.25`，`clip(±100)` | `0.25`，无 clip | `action_scale = 0.25` 一致；Fleet-A 动作已平滑有界，远比 Stage2 温和。 |
| **PD 增益 (`Kp / Kd`)** | 踝 `20.0 / 1.0`，其余 18 轴 `30.0 / 1.5`（`q1_asset.py:214-236`） | 踝 `20.0 / 1.0`，其余 `30.0 / 1.5`（`command.cpp:78`） | 同左 | 同左 | **100% 匹配 (`VERIFIED`)**。 |
| **Torque Limit** | 髋膝腰 `36.0 Nm`，踝与臂 `22.0 Nm`（`q1_asset.py:93-99`） | 仿真同左；真机 `JointCommand.effort = 0`（固件侧限矩） | 同左 | 同左 | `official/q1_v3.urdf` effort 上限与仿真一致（`SOURCE_ONLY`）；真机固件实际限矩/热降额 `UNVERIFIED`。 |
| **关节速度上限** | `q1_box_footcoll.urdf`：髋膝腰 `36 rad/s`，踝/臂 `18 rad/s` | `official/q1_v3.urdf`（`operator_dryrun.cpp:387`）：髋膝腰 `36 rad/s`，**踝/臂 `32 rad/s`** | 同左 | 同左 | 差异已记录（仿真 URDF 踝/臂写 `18`，官方 `q1_v3.urdf` 为 `32`，不影响正常行走）。 |
| **控制与下发频率** | Policy **50 Hz**（`dt=0.02 s`），物理/PD 200 Hz（decimation=4），Encoder 每 24 步（`2.08 Hz`）Sample-and-Hold | Policy **50 Hz**（实测 49.6 Hz，P50=20.0 ms），`CommandLoop` **200 Hz**（`clear`/`dribble` 唤醒零等待） | 同左 | 同左 | 50 Hz / 200 Hz 框架完全对齐；需在 `command_loop.cpp:31,34` 为新模式加入即时唤醒。 |
| **动作三层区分（Raw vs Safe vs Published）** | 仿真仅做 `clamp(raw, ±8)`，无外部 slew limiter，故 `a_raw == a_safe == a_exec` | `clear` 在 `clear_max_step_rad=0` 下无 slew（`command.cpp:75`），`stage2_obs.cpp:317` 缓存 `clipped_action`；**但 `locomotion`/`stand` 默认启用 `limit_command_step`（0.005–0.025 rad/5ms）导致下发目标滞后于策略输出！** | 缓存未限步 `last_`（`stand.cpp:67`） | 缓存未限步 `last_`（`locomotion.cpp:49`） | **关键规范**：Fleet-A 若在真机启用安全限幅/限步，必须区分记录 `a_policy_raw`、`a_safe_clamped` 和由 `CommandLoop::last_position()` 反算的 `a_published = (q_pub - q_default)/0.25`；**Replay `action` 与 `prev_executed_action` 应反映真实安全限幅后的执行动作**，且常规步态建议以无失真步进上限（如 `≥ 0.2 rad/5ms` 与 SDK 合同一致）避免扭曲控制律。 |
| **模型推理运行时** | 双 ONNX：`Actor` (`Linear→LN→GELU` + `cmd Linear→SiLU`, 1.41 MiB) + `Encoder` (`Conv1d→ChannelLN→SiLU`, 456 KiB) | 仅支持 `Q1ACT001` 4 层 ELU MLP（`actor.cpp:29,57`）及纯 C++ Transformer（`clear_scorer.cpp`），**无 ONNX Runtime 依赖** | 同左 | 同左 | **部署适配项**：需在 `deploy/q1_cpp/` 新增纯 C++17 `FleetActor` + `FleetEncoder`（推荐，零新依赖，与 `clear_scorer.cpp` 同构）或交叉编译链接 ARM64 `onnxruntime`。 |

---

## 5. 22 关节顺序对照表（规范序 vs 真机 SDK Wire Order）

> **严重事故教训（`VERIFIED`, `WIRE_ORDER_FIX.txt:7-20`）**：2026-11-07 曾因 C++ 指令编码器直接按规范 Policy 序发包而未按实收 SDK wire order 重排，导致槽位 21 的 `right_ankle_roll_joint` 收到 `right_elbow_joint` 的 `0.862 rad, Kp=30` 指令，13 ms 内触发 `0x340056000E` 使能丢失故障。**所有反馈读取与命令下发必须严格通过 `j.name` 映射！**

证据来源：`q1_asset.py:22-99`、`q1_feedback.cpp:10-13`、`deploy/q1_cpp/sdk-wire-order-fixture.json:1-112`、`docs/Q1_NO_LUMO_HARDWARE_BRINGUP.md:83-87`、`official/q1_v3.urdf`、`q1_box_footcoll.urdf`。

| 规范索引 (Fleet-A / URDF) | 关节名称 (`name`) | 真机 SDK Wire Slot (`0..21`) | 旋转轴 (`axis`) | URDF 限位 `[lo, hi]` (rad) | 默认角 `q_def` (rad) | Kp / Kd | 仿真/URDF 限矩 (Nm) | 备注 |
|---:|---|---:|---|---|---:|---|---:|---|
| 0 | `left_hip_pitch_joint` | **9** | `0 1 0` | `[-3.0543, 1.5708]` | `-0.20` | `30 / 1.5` | `36` | CAN 腿总线 |
| 1 | `left_hip_roll_joint` | **10** | `1 0 0` | `[-0.69813, 1.5708]` | `0.00` | `30 / 1.5` | `36` | CAN 腿总线 |
| 2 | `left_hip_yaw_joint` | **11** | `0 0 1` | `[-1.5708, 1.5708]` | `0.00` | `30 / 1.5` | `36` | CAN 腿总线 |
| 3 | `left_knee_joint` | **12** | `0 1 0` | `[0.0, 2.4435]` | `0.50` | `30 / 1.5` | `36` | CAN 腿总线 |
| 4 | `left_ankle_pitch_joint` | **13** | `0 1 0` | `[-0.7854, 0.43633]` | `-0.20` | **`20 / 1.0`** | **`22`** | CAN 腿总线 |
| 5 | `left_ankle_roll_joint` | **14** | `1 0 0` | `[-0.34907, 0.34907]` | `0.00` | **`20 / 1.0`** | **`22`** | CAN 腿总线 |
| 6 | `right_hip_pitch_joint` | **16** | `0 1 0` | `[-3.0543, 1.5708]` | `-0.20` | `30 / 1.5` | `36` | CAN 腿总线 |
| 7 | `right_hip_roll_joint` | **17** | `1 0 0` | `[-1.5708, 0.69813]` | `0.00` | `30 / 1.5` | `36` | CAN 腿总线 |
| 8 | `right_hip_yaw_joint` | **18** | `0 0 1` | `[-1.5708, 1.5708]` | `0.00` | `30 / 1.5` | `36` | CAN 腿总线 |
| 9 | `right_knee_joint` | **19** | `0 1 0` | `[0.0, 2.4435]` | `0.50` | `30 / 1.5` | `36` | CAN 腿总线 |
| 10 | `right_ankle_pitch_joint` | **20** | `0 1 0` | `[-0.7854, 0.43633]` | `-0.20` | **`20 / 1.0`** | **`22`** | CAN 腿总线 |
| 11 | `right_ankle_roll_joint` | **21** | `1 0 0` | `[-0.34907, 0.34907]` | `0.00` | **`20 / 1.0`** | **`22`** | CAN 腿总线 |
| 12 | `waist_roll_joint` | **15** | `1 0 0` | `[-0.2618, 0.2618]` | `0.00` | `30 / 1.5` | `36` | 注意：Wire 中夹在左右腿之间 |
| 13 | `waist_yaw_joint` | **8** | `0 0 1` | `[-1.5708, 1.5708]` | `0.00` | `30 / 1.5` | `36` | 注意：Wire 中紧接右臂之后 |
| 14 | `left_shoulder_pitch_joint` | **0** | `0 1 0` | `[-3.1416, 1.5708]` | `0.00` | `30 / 1.5` | `22` | SPI 臂总线 |
| 15 | `left_shoulder_roll_joint` | **1** | `1 0 0` | `[-0.087266, 2.7925]` | `0.14` | `30 / 1.5` | `22` | SPI 臂总线 |
| 16 | `left_shoulder_yaw_joint` | **2** | `0 0 1` | `[-1.5708, 1.5708]` | `0.00` | `30 / 1.5` | `22` | SPI 臂总线 |
| 17 | `left_elbow_joint` | **3** | `0 1 0` | `[-0.87266, 1.6581]` | **`1.30`** | `30 / 1.5` | `22` | SPI 臂总线 |
| 18 | `right_shoulder_pitch_joint` | **4** | `0 1 0` | `[-3.1416, 1.5708]` | `0.00` | `30 / 1.5` | `22` | SPI 臂总线 |
| 19 | `right_shoulder_roll_joint` | **5** | `1 0 0` | `[-2.7925, 0.087266]` | `-0.14` | `30 / 1.5` | `22` | SPI 臂总线 |
| 20 | `right_shoulder_yaw_joint` | **6** | `0 0 1` | `[-1.5708, 1.5708]` | `0.00` | `30 / 1.5` | `22` | SPI 臂总线 |
| 21 | `right_elbow_joint` | **7** | `0 1 0` | `[-0.87266, 1.6581]` | **`1.30`** | `30 / 1.5` | `22` | SPI 臂总线 |

*注：官方 `q1_v3.urdf` 中 `left/right_wrist_yaw_joint` 与 `head_joint` 均为 `type="fixed"`，不计入 22 活跃关节。*

---

## 6. 被动采集数据统计及原始日志路径

### 6.1 本次审计宿主机实时采集状态 (`UNVERIFIED`)
- **执行主机检查输出**：
  ```text
  Linux autodl-container-4e0e468bcd-80cbf045 5.15.0-94-generic ... x86_64
  IP: 172.17.0.5
  /opt/ros: not found; ros2: not found
  ```
- 由于当前运行于云端训练容器，无法访问物理 Q1 板端（`192.168.1.102/103` 或 `10.1.1.100`），**本轮未产生新的真机 10–30 s 原始关节 `effort` 与静态 IMU 统计日志**。
- **特别澄清（防数据误用）**：部署仓 `datasets/real/locomotion_no_vicon/*/samples.jsonl` 经实测核对为 **29-DoF Unitree G1**（`len(q)=29`, `estimated_joint_torque=null`, `motor_current=null`），**并非 Q1 数据**，严禁混用。

### 6.2 部署仓已有真实 Q1 数据与统计汇总 (`VERIFIED` 归档数据)

| 数据源 / 原始路径（均位于 `Q1-X86crossARM-OnboardDeploy`） | 采集场景 | 关键实测统计 | 备注 |
|---|---|---|---|
| `tests/fixtures/q1_mocap_wifi_timing_20261110.json`（本次用 Python 重新计算） | 2026-11-10 真机 LuMo Wi-Fi 时序记录（`N=2143`，`29.941 s`） | 有效帧率 **`71.57 Hz`**；源端间隔 `src_dt`: min `7.73`, P50 **`8.41`**, P95 `33.44`, max `133.51 ms`；接收间隔 `rx_dt`: P50 **`10.13`**, P95 `39.30`, max `134.06 ms`；相对排队抖动 `queue_lag`: P50 **`5.03`**, P95 `22.13`, P99 `56.40`, max **`136.12 ms`** | 证实 Wi-Fi 下 LuMo 存在 >130 ms 突发卡顿，WM 采集强烈建议有线连接。 |
| `Q1_ARM_SHADOW_FIELD_REPORT.md:36-37,49,61-62` | 2026-11-22 真机 `q1_health` 12 s 只读探针（`run@192.168.1.102`） | `joints`: 7214 valid / 0 invalid (**~700 Hz**, age ~1 ms)；`imu`: 3757 valid / 0 invalid (**~350 Hz**)；`meas_stamp=0`；`stamp` 较板端时钟快 `+6.6 s` (joint) / `+7.7 s` (IMU) | 暴露固件跨时钟域偏移。 |
| `docs/Q1_NO_LUMO_HARDWARE_BRINGUP.md:89-97` | 2026-11-23 真机无电机 `dryrun` 144.4 s（`run@192.168.1.103`） | HAL 源端 `joint/state` **820–950 Hz**（均值 ~843 Hz），`imu/state` **492–498 Hz**（均值 ~484 Hz）；50 Hz 主循环 `raw_target` 7165 帧（**49.6 Hz**, P50 `20.00`, P95 `24.26`, P99 `34.23 ms`）；373D MLP 推理 `1.75–3.40 ms`（高负载峰 ~10 ms） | 板端 6 核 RK3576 原厂 `aima-agent-app` 占 ~75–100% 单核，需 `SCHED_FIFO 50` 保实时性。 |
| `deploy/q1_state_viewer/FRAME_AUDIT_20261110.txt:42,67-71` | 2026-11-10 真机静止 23 帧 IMU + 20 组动捕 | `R(q)^T*[0,0,+1]` 与 `linear_acceleration` 方向误差 **`0.059°`**；IMU yaw 最大抖动 `0.00325°` | 证实比力语义与旋转方向。 |
| `analysis/delay_comp_20261127/causal_real_replay_results.json` | 2026-11-27 真机 Stage-1 冲刺双回放（`q1-20261127T061446`, `q1-20261127T061703`，各 396 ticks = 7.92 s） | Raw 0 ms Pelvis active RMSE **`31.55 / 30.61 cm`** → IMU 融合 `kf_280ms` **`3.71 / 4.05 cm`**（`fallbacks=0`）；最优有效延迟 `tau_gt = 280–282 ms` | 证实 `linear_acceleration` 在真实高速奔跑中单位与动态方向准确，同时揭示 LuMo 端到端延迟约 **280 ms**！ |

### 6.3 现场板端零电机被动采集命令（供接入真机后直接执行）

在真机处于安全静止状态（且确认 `/aima/hal/joint/command` 发布者为 0）时，于板端 SSH 执行以下纯只读 Python 脚本采集 20 s 全频原始 `JointStateArray`（含 22 轴 `effort`）与 `Imu`（含 3 轴 `linear_acceleration`），零发布者、不触控电机：

```bash
source /opt/ros/humble/setup.bash
source /robot/software/interface/setup.bash
ros2 topic info -v /aima/hal/joint/command   # 必查：确认状态安全
python3 - <<'PY'
import json, time, math, numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from aimdk_msgs.msg import JointStateArray
from sensor_msgs.msg import Imu

rclpy.init()
node = Node("q1_readonly_sensor_audit")
qos = QoSProfile(depth=10, history=HistoryPolicy.KEEP_LAST,
                 reliability=ReliabilityPolicy.BEST_EFFORT,
                 durability=DurabilityPolicy.VOLATILE)
joints_log, imu_log = [], []
def on_j(m):
    joints_log.append({
        "rx_mono_ns": time.monotonic_ns(), "rx_wall_ns": time.time_ns(),
        "stamp_ns": m.header.stamp.sec * 10**9 + m.header.stamp.nanosec,
        "meas_stamp_ns": m.header.meas_stamp.sec * 10**9 + m.header.meas_stamp.nanosec,
        "seq": int(m.header.sequence), "frame_id": m.header.frame_id,
        "names": [j.name for j in m.joints],
        "pos": [float(j.position) for j in m.joints],
        "vel": [float(j.velocity) for j in m.joints],
        "effort": [float(j.effort) for j in m.joints],
        "motor_temp": [int(j.motor_temp) for j in m.joints],
        "coil_temp": [int(j.coil_temp) for j in m.joints],
        "motor_vol": [int(j.motor_vol) for j in m.joints],
    })
def on_i(m):
    imu_log.append({
        "rx_mono_ns": time.monotonic_ns(), "rx_wall_ns": time.time_ns(),
        "stamp_ns": m.header.stamp.sec * 10**9 + m.header.stamp.nanosec,
        "frame_id": m.header.frame_id,
        "quat_wxyz": [m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z],
        "gyro": [m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z],
        "acc": [m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z],
        "cov0": [m.orientation_covariance[0], m.angular_velocity_covariance[0], m.linear_acceleration_covariance[0]],
    })
node.create_subscription(JointStateArray, "/aima/hal/joint/state", on_j, qos)
node.create_subscription(Imu, "/aima/hal/imu/state", on_i, qos)
t_end = time.monotonic() + 20.0
while time.monotonic() < t_end:
    rclpy.spin_once(node, timeout_sec=0.005)
out = f"/tmp/q1_passive_audit_{int(time.time())}.json"
with open(out, "w") as f:
    json.dump({"joints": joints_log, "imu": imu_log}, f)
eff = np.array([r["effort"] for r in joints_log]) if joints_log else np.zeros((0, 22))
acc = np.array([r["acc"] for r in imu_log]) if imu_log else np.zeros((0, 3))
print(f"Saved {out}: joints={len(joints_log)}, imu={len(imu_log)}")
if len(eff):
    print("effort min/mean/std/max:", eff.min(0).round(3), eff.mean(0).round(3), eff.std(0).round(3), eff.max(0).round(3))
if len(acc):
    print("imu_acc mean:", acc.mean(0).round(4), "std:", acc.std(0).round(4), "norm_mean:", np.linalg.norm(acc, axis=1).mean().round(4))
node.destroy_node(); rclpy.shutdown()
PY
```

---

## 7. 时间同步、数据采集能力与动捕接口审计（P4 & P5）

### 7.1 现有部署代码 WM 数据采集能力核查（P4，`SOURCE_ONLY` + `VERIFIED`）

核查 `deploy/q1_cpp/trace.cpp`、`trace_ros.hpp`、`operator_dryrun.cpp`、`command_loop.cpp`、`deploy/q1_recording/record.py` 与 `bag.py`：

| WM 长期数据契约需求 | 现有板端 `Trace` (`trace-*.jsonl`) | 现有 PC `record.py` (`.db3` bag) | 缺口与风险 |
|---|---|---|---|
| Joint `pos / vel / torque(effort)` | **部分支持（有 1/10 抽样陷阱！）**：`operator_dryrun.cpp:382` 仅 `if (++joint_fb_trace_n_ % 10 == 0)` 才录 CDR（~70–88 Hz），**丢弃 90% 高频反馈**，无法离线精确重构 20 ms 全窗力矩均值！ | 从板端 trace 尾随解码写 `/q1/recorded/state/joints`（继承 1/10 抽样）。 | 需在 50 Hz 策略拍直接记录窗口聚合后的 `motor_torque(22)`（同时按需存全频或 200 Hz 原始流）。 |
| IMU `quat / gyro / accel` | **同上 1/10 抽样陷阱**：`operator_dryrun.cpp:410` `% 10 == 0` 仅录 ~35–49 Hz，**甚至低于 50 Hz 策略频率！**（`HANDOFF.md:111` 亦证实重建时 IMU 仅 ~42 Hz）。 | 同上，继承 ~35–49 Hz 抽样。 | **严重缺陷**：WM 采集必须在 50 Hz 拍记录聚合后的 `imu_accel(3)` 及最新 `quat/gyro`，或提高原始 IMU 录制率至 ≥200 Hz。 |
| 实际执行 `action` | 录 `raw_target`（50 Hz）与 `command_published`（200 Hz 全量 CDR，`command_loop.cpp:63`）。 | 写 `/q1/recorded/ros/command_published`。 | 需显式并列记录 `a_policy_raw(22)`、`a_safe_clamped(22)`、`q_published(22)` 与反算的 `a_executed(22)`。 |
| `velocity_command` `[vx,vy,wz]` | 当前无 Fleet `[vx,vy,wz]` 事件（仅有手柄原始 `axes` 与 Clear `target_eta`）。 | 录 `axes` 与 `policy/*`。 | 新增 Fleet 策略时需在 50 Hz 原子帧中显式记录最终入模的 `command[3]`。 |
| 传感器源端时间戳 | CDR 内保留 `header.stamp` / `meas_stamp`；LuMo 保留 `camera_sync_us` / `broadcast_us`。 | 同左。 | 固件 `meas_stamp=0`、`header.stamp` 漂移 +6.6/+7.7 s；LuMo 为 Windows 时钟域（`clock.verified=false`）。 |
| 数据接收时间戳 | **优秀 (`VERIFIED`)**：`Trace::record` 记录 **`int64_t mono_ns`**（`steady_clock`）与 **`int64_t wall_ns`**（`system_clock`）（`trace.cpp:20,103,119`）。 | `RunBag` 用 `int64` 纳秒时间戳（经板端↔PC 偏移换算）。 | **注意仿真侧坑**：`fleet_replay.py:48` 中 `timestamp` 当前为 `float32` 秒；真机长期日志（运行数小时或用单调绝对秒）用 `float32` 会在 `>10^5 s` 后精度劣化至 `>8 ms`（超过 `dt=20 ms` 边界检测阈值！）。**原始日志必须用 `int64` 纳秒，入库训练时再按 episode 相对时间转为 `float64` 或相对 `float32`**。 |
| 控制命令下发时间戳 | **优秀 (`VERIFIED`)**：`command_loop.cpp:65` 记录 `publish_timing`（`begin_mono_ns`, `end_mono_ns`，`int64` 纳秒）。 | 保留在 `trace` 事件中。 | 已满足要求。 |
| `episode_id` | **缺失**（仅有单次进程启动目录 `run-<wall>-<pid>`，同一进程内多次 `stand ↔ active` 切换无单调整数 `episode_id`）。 | 缺失。 | 必须新增板端持久化/单调递增 `episode_id`（每次 reset / 模式切换 / 急停 / 人工接管自增）。 |
| `robot_id` | **缺失**（未写入 trace 头部或元数据）。 | 缺失。 | 必须从板端固定配置文件/SN（如 `Q1-0P0C900377` → 整型 `robot_id`）写入元数据，且严格禁止入模。 |
| `policy / encoder version` | 仅靠外部 `MANIFEST.sha256` / `recorder_snapshot.py` 间接关联，未写入每条 50 Hz 记录或会话头。 | `metadata` 存模型 SHA256。 | 应在会话启动时把 `actor_sha256`、`encoder_sha256`、`model_version (int32)`、`config_hash` 写入首帧与每步元数据。 |

### 7.2 时钟域分析与 50 Hz 控制时间轴对齐建议 (`VERIFIED` + 工程方案)
- **已验证的多时钟域现状**：
  1. **板端 `steady_clock` (`mono_ns`, `int64`)**：唯一单调、无跳变、与控制循环同源的权威主时间轴。
  2. **固件关节/IMU `header.stamp`**：经 MCU 同步信标漂移（实测快 `+6.6/+7.7 s`，且 SPI 臂 / CAN 腿 / CAN IMU 偏移不一致，`stamp_adapter.hpp:11-14`），`meas_stamp=0`、`sequence=0`。**不可直接与板端 `wall_ns` 或 LuMo 时间戳做减法！**
  3. **LuMo 动捕 `uCameraSyncTime` / `uBroadcastTime`**：Windows 动捕主机微秒时钟，**相对时间间隔已验证**（`relative_time_verified=true`），但与板端绝对时钟**未同步**（`clock.verified=false`），且实测端到端延迟约 **`280 ms`**（`causal_real_replay_results.json`）。
- **50 Hz 控制时间轴对齐推荐方案**：
  1. **在线 50 Hz 主拍 $t_k$（`steady_clock` `int64_t` 纳秒）**：
     - 对所有高频回调（~700–950 Hz `JointStateArray`、~350–498 Hz `Imu`）进入回调即刻打板端 `rx_mono_ns = steady_clock::now()`，**按到达时序推入无锁/短锁窗口缓冲**（并用 `StampAdapter(kTrack)` 剔除 `TRANSIENT_LOCAL` 积压回放帧与非单调包）。
     - 在 $t_k$ 推理前：
       - `q, dq, quat, ang_vel`：取 $t_k$ 前最新有效样本（常规年龄 ~1–2 ms；超 50 ms 触发 stale 告警/截断）。
       - `motor_torque[72:94]`：对区间 $(t_{k-1}, t_k]$ 内全部有效 `JointStateArray.effort`（约 14–18 帧）求均值，精确对齐仿真 20 ms 周期平均力矩语义（窗口无新帧则标记 `truncated`）。
       - `imu_lin_acc[94:97]`：对区间 $(t_{k-1}, t_k]$ 内全部有效 `Imu.linear_acceleration`（约 7–10 帧）求均值（或统一截止频率 ~20 Hz 低通），抑制高频冲击混叠。
     - **原子 50 Hz WM 步日志**：每 20 ms 在推理与下发完成后写一条紧凑二进制/FlatBuffers/JSONL 原子记录（约 1.2 KB/步 → 60 KB/s → 3.6 MB/min，对 RK3576 磁盘和 CPU 负载极低），同时包含 `tick_mono_ns`, `joint_rx_mono_ns`, `imu_rx_mono_ns`, `cmd_pub_mono_ns`, 原始源端时间戳, `obs_72`, `motor_torque_22`, `imu_accel_3`, `a_raw`, `a_exec`, `cmd_3`, `z_dyn_debug`（仅调试不入训练）, `episode_id`, `robot_id`, `model_version`, `terminated`, `truncated`。
  2. **离线 LuMo ↔ 板端对齐（用于生成 WM 监督 `state(57)`）**：
     - 短期（无 PTP 硬件触发前）：在每段采集首尾记录真实运动激励，用板端 `Imu` 水平加速度与 LuMo 位置二阶差分/速度做互相关（类似 `PelvisDelayKF` 已标定出 `tau_gt = 280–282 ms` 的方法），精确标定常数延迟 $\tau_{\text{lumo}}$，再将 LuMo 序列按 $t_{\text{phys}} = t_{\text{rx,mono}} - \tau_{\text{lumo}}$ 离线非因果重采样到 $t_k$。
     - 长期（百机规模化采集）：部署 **PTP (`ptp4l`/`phc2sys`) 或有线硬件同步触发**（PC ↔ 动捕 ↔ 机器人 `eth0`），消除 Wi-Fi 排队抖动（实测 max `136 ms`）与时钟漂移，满足 `REAL_ROBOT_DATA_CONTRACT.md:43` 的 `|t_mocap - t_k| ≤ 5 ms` 要求。

---

### 7.3 外部位姿与动捕（LuMo）接口审计（P5）

检查源码：`deploy/q1_cpp/lumo_receiver.cpp`、`lumo_decode.cpp`、`lumo_adapter.cpp`、`lumo_locomotion.cpp`、`clear_lumo_bridge.cpp`、`pelvis_delay_kf.cpp`、`imu_geometry.py`、`config/lumo-192.168.1.100.yaml`、`config/lumo-wired-10.1.1.99.yaml`。

| # | 必查项 | 审计结论 | 证据等级 | 源码路径 / 现场依据 |
|---|---|---|---|---|
| 1 | 已有外部位姿来源与频率 | **LuMo（Luster 光学动捕）**，通过 **ZeroMQ `ZMQ_SUB` TCP**（`tcp://192.168.1.101:6868` 或有线 `tcp://10.1.1.99:6868`）推送 Protobuf `LusterFrameData.Frame`（`LusterFrameStruct.descriptor`）。源端典型间隔 P50 `8.41 ms`（~119–120 Hz 标称相机帧率），Wi-Fi 实测有效接收率 `71.57 Hz`（`q1_mocap_wifi_timing_20261110.json`）；**注意** `lumo_receiver.cpp:15` 设了 `ZMQ_CONFLATE=1`（只保留最新一帧，适合低延迟控制，但用于离线 WM 数据采集会静默丢弃中间帧；`record.py:120-160` 的 `MocapDrainBuffer` 无 CONFLATE 且记录 `frame_id_gaps`）。 | **`VERIFIED`** | `lumo_receiver.cpp:15`、`lumo_decode.cpp:23-38`、`q1_mocap_wifi_timing_20261110.json`、`deploy/q1_recording/record.py:120-160` |
| 2 | 是否提供 pelvis 位置、姿态及源端时间戳 | **位置与源端戳：是；姿态：当前走 IMU 而非 LuMo 刚体姿态**。Protobuf `rigidBodys`（`id=0`, `IsTrack`, `QualityGrade ∈ {1,2,3}`）提供毫米级 `X, Y, Z`（`×0.001` 转米）与 `qw, qx, qy, qz` 及微秒级 `uCameraSyncTime`、`uBroadcastTime`、`FrameId`。但现场**未做刚体轴与 pelvis 轴对齐标定**，因此生产配置固定 `robot_orientation_source: imu`（忽略刚体四元数，由对齐后的 IMU 提供 `pelvis_quat`，`lumo_locomotion.cpp:27-36,150`）。 | **`VERIFIED`** | `lumo_decode.cpp:23-31`、`config/lumo-192.168.1.100.yaml:28-56,97`、`FRAME_AUDIT_20261110.txt:5-8` |
| 3 | 是否直接提供 base velocity | **否**。LuMo 原始帧仅含刚体位置与四元数，不含线速度/角速度。现有 `LumoLocomotion::current()`（`lumo_locomotion.cpp:210-232`）在线用最近 2–5 帧（≤100 ms）按 `uCameraSyncTime` 做最小二乘线性回归估计 `world_vel` 与 `body_vel`；`PelvisDelayKF` 则融合 IMU 加速度给出水平 `vx, vy`。 | **`VERIFIED`** | `lumo_decode.cpp:25-32`、`lumo_locomotion.cpp:217-231`、`pelvis_delay_kf.cpp:525-526` |
| 4 | 离线从位姿序列估计 `root_lin_vel_w` / `root_ang_vel_w` 的可行性 | **完全可行**。在 `MocapDrainBuffer` 完整无 CONFLATE 录制（~120 Hz，`uCameraSyncTime` 相对微秒精度已验证）后，可在离线构造 WM `state(57)` 时对平滑后的位置序列做零相位 Savitzky-Golay / 低通微分得 `root_lin_vel_w(3)`，对连续化四元数序列（或直接结合高频板端 `Imu.angular_velocity` 经 $R_{W,B} \omega_b$ 变换！）得高精度低噪 `root_ang_vel_w(3)`（且满足 `REAL_ROBOT_DATA_CONTRACT.md:48` 离线非因果平滑规范，绝不回灌 Actor/Encoder）。 | **`VERIFIED`**（管线可行性） | `REAL_ROBOT_DATA_CONTRACT.md:48`、`lumo_locomotion.cpp:217-230`、`record.py:120-160` |
| 5 | 坐标系与外参标定现状 | - `world_from_lumo`：`translation=[0,0,0], rotation=identity`（右手 Z-up，单位 m）。<br>- **重要缺口**：`pelvis` 刚体原点相对 URDF `pelvis` 原点仅做了垂直高度偏置 `pelvis_origin_offset_in_pelvis_m = [0, 0, -0.0653]`（在站立位凑齐 `z=0.423 m`），水平 `XY` 平移明确标为 **`translation_calibrated: false, translation_assumed_zero: true`**（`lumo-192.168.1.100.yaml:45-56`）。<br>- 存在场地微倾斜（`floor_plane: dz_dx=-0.0033, dz_dy=0.00983`），WM 监督要求地板高度 `z_floor = 0.0 ± 2 mm`（`REAL_ROBOT_DATA_CONTRACT.md:46`），需在入库时统一扣减或重新标平地面。<br>- 每次机器人重启会重置 IMU 世界参考 yaw，需重跑 `calibrate_heading.py`（`FRAME_AUDIT_20261110.txt:90`）。 | **`VERIFIED`** | `config/lumo-192.168.1.100.yaml:9-108`、`FRAME_AUDIT_20261110.txt:74-96` |
| 6 | 现有 LuMo 延迟是否可测 | **可测且已实测出重大延迟**：(a) 帧内 `cam2bc_s = (uBroadcastTime - uCameraSyncTime)/1e6`（`obs_age_trace.hpp:27`）；(b) 相对排队抖动 `queue_lag_s`（Wi-Fi P50 `5.0 ms` / max `136.1 ms`）；(c) 经 IMU-LuMo 物理运动互相关在真实 Stage-1 日志上测得**端到端总延迟约 `280–282 ms`**（`run_causal_real_replay.py:142-143`，含动捕求解 + 广播 + 网络 + 缓冲）。但**未经时钟同步前，单帧绝对传输延迟 `T_net` 不可由时间戳直接相减得出**（`obs_age_trace.hpp:63,208` 严格标 `ABSOLUTE_AGE_UNVERIFIED`）。 | **`VERIFIED`** | `obs_age_trace.hpp:22-65`、`run_causal_real_replay.py:141-143`、`causal_real_replay_results.json` |
| 7 | 接入实验室动捕系统时可复用的代码 | **高度可复用**：<br>1. `deploy/q1_cpp/lumo_decode.{hpp,cpp}` + `LusterFrameStruct.descriptor`（Protobuf 动态解码）<br>2. `deploy/q1_cpp/lumo_receiver.{hpp,cpp}`（控制侧实时收包）<br>3. `deploy/q1_recording/record.py::MocapDrainBuffer` & `bag.py`（**WM 数据采集优先复用**，无 `ZMQ_CONFLATE` 丢帧且记录 `frame_id_gaps`）<br>4. `deploy/q1_cpp/lumo_locomotion.{hpp,cpp}` & `imu_geometry.py`（质量门控、跳变检测、IMU 朝向融合、`pelvis_origin_offset` 补偿、地板平面补偿）<br>5. `deploy/q1_state_viewer/calibrate_heading.py` & `calibrate_workflow.py`（只读零电机朝向标定）<br>6. `deploy/q1_cpp/pelvis_delay_kf.{hpp,cpp}`（延迟标定与 IMU-动捕一致性校验） | **`VERIFIED`** | 上述全部源码文件均已审阅确认 |

### 7.4 未来 WM 57 维完整物理状态真机构造可行性对照

| 57D Slice | 维度 | 字段 | 真机推荐数据源 | 当前状态 |
|---|---:|---|---|---|
| `[0:3]` | 3 | `root_pos` | 离线延迟对齐后的 LuMo `pelvis_world`（含全 3D `pelvis_origin_offset` + 地板平齐校正） | **基本就绪**（需标定水平 XY 刚体偏置 + 有线防丢帧 + 延迟校准） |
| `[3:7]` | 4 | `root_quat (wxyz)` | 对齐场地世界系后的板端 `Imu.orientation`（或补标刚体旋转后融合），保证相邻帧符号连续 $q_k \cdot q_{k-1} \ge 0$ | **基本就绪**（每次重启需重跑 `calibrate_heading.py`） |
| `[7:29]` | 22 | `joint_pos` | 板端 `/aima/hal/joint/state` 按 `j.name` 重排至规范序 | **`VERIFIED` 就绪** |
| `[29:32]` | 3 | `root_lin_vel_w` | 离线零相位平滑微分 LuMo `root_pos`（可用 IMU 比力辅助 RTS 平滑器降噪） | **可行**（需关闭 `ZMQ_CONFLATE` 以获取全帧率 ~120 Hz LuMo） |
| `[32:35]` | 3 | `root_ang_vel_w` | $R(q_{\text{world}}) \cdot \omega_{\text{imu}}$（直接来自高频板端 IMU 陀螺仪，比动捕姿态微分噪声更低） | **`VERIFIED` 就绪** |
| `[35:57]` | 22 | `joint_vel` | 板端 `/aima/hal/joint/state` 按 `j.name` 重排至规范序 | **`VERIFIED` 就绪** |

---

## 8. 推荐的后续代码修改位置（只读建议，本轮未做任何修改）

### 8.1 `Q1-X86crossARM-OnboardDeploy`（真机部署与采集侧）
1. **传感器反馈扩展**：
   - `deploy/q1_cpp/stand.hpp` & `deploy/q1_cpp/q1_feedback.{hpp,cpp}`：在 `StandState`（或新 `FleetSensorState`）中增加 `effort[22]`、`linear_acceleration[3]`、`accel_valid`、`joint_stamp_ns`、`imu_stamp_ns`，并实现 $(t_{k-1}, t_k]$ **窗口均值累加器**（每次 50 Hz `snapshot_and_reset_window()` 取出 20 ms 平均 `motor_torque` 与 `imu_lin_acc` 及样本计数）。
2. **新增 Fleet-A 推理与观测模块（切勿改动现有 `Stand`/`Stage2` 代码）**：
   - 新增 `deploy/q1_cpp/fleet_obs.{hpp,cpp}`：实现严格 `oldest→newest` 的 `4×72` Actor 历史与 `64×97` Encoder 历史 + `enc_valid_mask`，复用 `clear_contract.hpp::kDefaultDofPos`（肘 `1.3`），无外部 `0.25/0.05` 缩放。
   - 新增 `deploy/q1_cpp/fleet_models.{hpp,cpp}`（或在 ARM64 交叉编译中引入 `onnxruntime`）：推荐参考 `deploy/q1_cpp/clear_scorer.cpp` 实现零依赖纯 C++17 推理器（支持 `_CudaGraphNormalization`、`LayerNorm+GELU` Actor MLP、`8*tanh(x/8)`、以及 `Conv1d+ChannelLayerNorm+SiLU` 膨胀因果 TCN + `4*tanh(x/4)`），并配离线数值一致性单测（`< 1e-5`）。
   - `deploy/q1_cpp/operator_dryrun.cpp` & `deploy/q1_cpp/command.{hpp,cpp}` & `deploy/q1_cpp/command_loop.cpp`：新增独立技能模式 `fleet_a`（及过渡模式 `fleet_b`），支持 24 步 Sample-and-Hold 刷新 `z_dyn`、`CommandLoop` 即时唤醒、安全限幅三层动作记录与显式速度指令输入 `[vx, vy, wz]`。
3. **WM 数据采集增强**：
   - `deploy/q1_cpp/operator_dryrun.cpp:382,410`：消除或可配置化 `% 10` 抽样（针对 WM 采集模式改为记录 50 Hz 完整原子步记录 + ≥200 Hz 原始传感器流）。
   - `deploy/q1_cpp/trace.{hpp,cpp}`：增加会话元数据头（`robot_id`, `episode_id`, `actor_sha256`, `encoder_sha256`, `model_version`）和单调递增 `episode_id`。
   - `deploy/q1_recording/record.py`：复用 `MocapDrainBuffer`（有线 `10.1.1.99` 直连）与板端 50 Hz 原子步对齐，新增离线转换脚本导出标准 `FleetReplayBuffer`（`state_provenance = 1`）。

### 8.2 `100-Q1-RL` (`supermimic_ws/q1_supermimic`，仿真与训练侧)
1. **IMU 安装偏置同步**：`q1_supermimic/src/q1_supermimic/assets/q1_asset.py:164`（`imu_in_pelvis` site `pos` 与所属 body）——待确认真机 IMU 物理安装位置后，若偏移 `> 2 cm` 或位于 `torso_link`，在此同步更新仿真传感器挂载点。
2. **传感器噪声与带宽对齐**：`q1_supermimic/src/q1_supermimic/algo/history_encoder.py:61-62`（当前 `torque_noise_std=0.25 Nm`, `imu_acc_noise_std=0.15 m/s²`）——待真机静止+步态实测后按真实噪声与滤波特性重标定（特别关注真机 IMU 着地冲击噪声远大于 `0.15 m/s²` 的可能性）。
3. **时间戳精度升级**：`q1_supermimic/src/q1_supermimic/algo/fleet_replay.py:48`（当前 `timestamp` 为 `float32`）——建议真机原始存储严格用 `int64` 纳秒，Replay 入库时按每回合首帧归零（相对秒）或升级为 `float64`，避免长时运行下 `float32` 舍入破坏 `dt <= 1.5*step_dt` 窗口边界判定。

---

## 9. 真机部署阻塞项清单（按优先级排序）

| 优先级 | 阻塞项 | 当前状态 | 解除条件 |
|---|---|---|---|
| **P0（硬阻塞）** | **真机 `JointState.effort` 物理语义、单位、轴侧、符号与可用性未核实** | **`UNVERIFIED`** | 在真机上执行第 6.3 节被动采集 + 静立/轻推台架实验，核对 22 轴量级与符号；若不可用则切 `--encoder.no-use-motor-torque` 重训或先部署 Scheme B。 |
| **P0（硬阻塞）** | **C++ ARM64 运行时缺少 Fleet-A 双网络（LN+GELU Actor & Causal TCN Encoder）推理实现** | **`SOURCE_ONLY`** | 在 `deploy/q1_cpp/` 实现纯 C++17 `FleetActor` + `FleetEncoder`（或引入 ARM64 ONNXRuntime）并通过 PyTorch/ONNX 数值对齐测试（`< 1e-5`）。 |
| **P1（高风险）** | **真机 IMU 物理安装点相对 `pelvis` 原点的精确偏移、静态零偏与动态噪声未标定** | **`UNVERIFIED`** | 向硬件/CAD 确认 IMU 所在刚体与偏移量 $r$，并做 20 s 静态 + 摆动采集；若偏置明显则修改仿真 `q1_asset.py` 重训/微调。 |
| **P1（WM 阻塞）** | **现有录制链路 1/10 抽样丢弃 90% 关节/IMU 反馈，且缺 `episode_id / robot_id / model_version`** | **`VERIFIED` 缺陷** | 新增 50 Hz 原子步记录（含 20 ms 窗口均值力矩/加速度与 `int64` 纳秒戳），WM 采集期改用有线直连（`10.1.1.99 ↔ 10.1.1.100`）+ 无 CONFLATE 动捕录制。 |
| **P1（WM 阻塞）** | **LuMo 刚体水平 XY 偏置未标定、场地微倾斜、端到端 ~280 ms 延迟与跨机时钟未同步** | **`VERIFIED` 现状** | 标定全 3D `pelvis_origin_offset` 与地板零点；离线用 IMU-LuMo 互相关校准 $\tau_{\text{lumo}}$，长期部署 PTP 同步实现 `≤ 5 ms` 对齐。 |
| **P2（运行保障）** | **RK3576 板端背景负载高（`aima-agent-app` 占 ~100% 单核）与固件 `header.stamp` +6.6/+7.7 s 漂移** | **`VERIFIED` 现状** | 启动脚本固化 `SCHED_FIFO 50` 优先级并压测 TCN（2.08 Hz）+ Actor（50 Hz）耗时；在线控制严格以板端 `steady_clock` + `StampAdapter(kTrack)` 防积压回放。 |

---

## 10. 五个核心问题的明确回答

### 1. 当前 97 维 Encoder 是否能够在 Q1 真机上完整部署？
**不能立即完整部署（当前为 NO / BLOCKED）。**  
虽然前 72 维基础本体感知接口和 `Imu.linear_acceleration`（比力，`m/s²`）均已有真机实测支撑，但 97 维中占比 22 维的 `motor_torque` (`JointState.effort`) 物理语义完全 **`UNVERIFIED`**，IMU 安装偏置与真实噪声谱 **`UNVERIFIED`**，且现有 C++ ARM64 部署栈仅支持 `Q1ACT001` 4 层 ELU MLP，尚未具备运行 Fleet-A Actor 与 Causal TCN Encoder 的推理器。

*(注：若需尽快上真机跑通 50 Hz 全向行走闭环作为过渡，仓库中已导出且不依赖 Encoder/`effort`/`imu_accel` 的 291D Scheme B 模型 `q1_fleet_b_actor.onnx` 仅需补齐 C++ Actor 推理器与 4×72 观测拼装即可先行验证。)*

### 2. 如果不能，具体缺少什么？
精确缺少以下 **4 项**：
1. **真机 `JointStateArray.joints[i].effort` 的实测验证**：20 s 静态 + 站立 + 外力扰动数据，确认其非恒零、单位为 Nm、减速器输出端语义、符号与位置正向一致、延迟可控。
2. **真机 IMU 物理安装位置与静态/动态噪声标定**：确认 IMU 在 `pelvis` 还是 `torso_link`、相对 `pelvis` 原点的 3D 坐标 $r$、静止三轴均值/标准差/模长及实际滤波带宽。
3. **C++ ARM64 Fleet-A 推理与观测管线**：`FleetObsBuilder`（严格 `oldest→newest`、无外部 0.25/0.05 缩放、20 ms 窗口聚合 `effort` 与 `linear_acceleration`、`valid_mask`）+ 纯 C++17（或 ARM64 ONNXRuntime）双模型推理器 + 24 步 Sample-and-Hold 调度。
4. **板端实时调度与安全验证**：在 RK3576 上实测 `Actor (50 Hz) + Encoder (2.08 Hz)` 耗时并配置 `SCHED_FIFO`，同时在吊装下完成 `dryrun → stand → fleet` 切换验证。

### 3. 哪些差异应通过修改仿真传感器模型解决？
1. **IMU 安装偏置 / 所在刚体差异**：若真机 IMU 安装点偏离 `pelvis` 原点 `> 2 cm`（或装于 `torso_link`），必须在仿真 `q1_asset.py:164` 中把 `imu_in_pelvis` 移至真实物理刚体与坐标，让 Encoder 在训练期原生学习真实杠杆臂耦合加速度，而不要在真机靠噪声放大的 $\dot{\omega}$ 做软件反推补偿。
2. **真机传感器真实噪声、滤波与延迟特性**：若实测真机 IMU 着地振动噪声显著高于当前 `0.15 m/s²`、或 `effort` 噪声/带宽与理想 200 Hz PD 不同，应在仿真 `history_encoder.py` / `q1_velocity_env.py` 中注入匹配的噪声、一阶低通和 1 步通信延迟。
3. **若真机 `effort` 不可用或仅为无意义常量**：通过仿真侧已有开关 `--encoder.no-use-motor-torque`（或 `--encoder.no-use-imu-accel`）重训对齐真机可用传感器的基模，**绝不拿软件计算 PD 值硬塞给期望实测力矩的 Encoder**。
4. **关节速度上限资产核对**：核实 `q1_box_footcoll.urdf`（踝/臂 `18 rad/s`）与官方 `q1_v3.urdf`（`32 rad/s`）差异，保持仿真资产与官方 URDF 一致。

### 4. 哪些差异应通过真机接口适配解决？
1. **SDK 22 轴 Wire Order ↔ 规范 22 轴序映射**：全部按 `j.name` 双向重排（已有 `q1_feedback.cpp` & `ros_command.cpp` 可直接复用）。
2. **高频传感器（700–950 Hz Joint / 350–498 Hz IMU）→ 50 Hz 时间轴聚合**：在 C++ 回调中按板端 `steady_clock` 窗口聚合 $(t_{k-1}, t_k]$ 均值，匹配仿真 4×200 Hz 均值与抗混叠要求。
3. **固件时钟域偏移（`+6.6/+7.7 s`, `meas_stamp=0`）与 `TRANSIENT_LOCAL` 积压**：在真机端统一以板端 `steady_clock` (`int64` 纳秒) 为主时钟，复用 `StampAdapter(kTrack)` 过滤积压/乱序包。
4. **观测格式与运行时差异**：独立实现 Fleet-A `oldest→newest` 72D/97D 拼装（去 0.25/0.05 缩放、正确 `gravity` 在前、`q_default` 肘 1.3）、双模型推理器、24 步 Sample-and-Hold 及 `a_raw / a_safe / a_exec` 三层显式记录。
5. **固定常系数单位/符号换算（仅当验证为纯线性标尺或确定固定安装旋转时）**：例如若实测 `effort` 为线性电流 $I$ 且已知精确 $K_t \cdot N$，或确认固定正交安装旋转 $R_{B,I}$，可在验证动态响应完全一致后于接口层做确定性线性变换（**严禁仅凭静态数据翻轴就宣称动态对齐**）。

### 5. 是否具备开始真实 WM 数据采集的基础条件？
**具备大部分底层工程基础，但尚缺 3 项必要改造后才可正式启动（当前：PARTIAL / NOT YET READY FOR PRODUCTION WM COLLECTION）。**

- **已具备的基础条件 (`VERIFIED`)**：
  1. 板端高频关节（700–950 Hz）、IMU（350–498 Hz）与 50/200 Hz C++ 控机框架成熟稳定；
  2. 异步写盘 `Trace` 已采用 `int64_t` 纳秒 `mono_ns / wall_ns`；
  3. LuMo 动捕 ZMQ 解码、无 CONFLATE 缓冲器（`MocapDrainBuffer`）、标定工具及 IMU-LuMo 280 ms 延迟补偿链路均已实机跑通；
  4. 仿真侧 `FleetReplayBuffer` 契约已冻结并支持 `state_provenance = 1 (REAL_MOCAP)`。
- **启动正式 WM 数据采集前必须补齐的 3 项最小前置工作**：
  1. **补齐 50 Hz 全量原子录制与元数据**：移除录制路径的 `% 10` 抽样（防止丢失 90% 关节/IMU 帧），写入 `episode_id`、`robot_id`、`model_version`、三层动作及窗口聚合传感器，全程保留 `int64` 纳秒时间戳；
  2. **完成传感器与动捕外参核验**：完成真机 `JointState.effort` 语义验证、IMU 偏置核验、LuMo `pelvis` 水平 XY 刚体偏置标定与地板平齐标定；
  3. **有线低抖动采集链路与时钟对齐**：WM 数据采集切至有线 `10.1.1.99 ↔ 10.1.1.100` + 无 `ZMQ_CONFLATE` 动捕录制，并通过离线运动互相关（短期）或 PTP（长期）将 LuMo ~280 ms 延迟对齐至 `≤ 5 ms` 精度。
