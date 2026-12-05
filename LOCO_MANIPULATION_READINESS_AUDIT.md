# Locomotion-to-Loco-Manipulation Architecture Readiness Audit

> **审计基准**：仓库 `/root/autodl-tmp/supermimic_ws`（`main` 分支 commit `436f420` + 3 处未提交工作区变更，下文已显式核对）；主活跃交付基模为 `env_runtime/runs/fleet_v2/q1_fleet_a_reinit_12000/checkpoints/checkpoint_latest.pt`（Scheme A，iter `12,000`），同步对照 `q1_fleet_b_reinit_12000`（Scheme B）、`q1_fleet_v2b_ema_b05_9000`（V2b 平滑）与 `q1_fleet_v2a_walkamp_torso_6000`（工作区未提交改动对应实验）。本次审计严格只读，未修改任何训练代码、配置、模型结构或 checkpoint，仅执行 CPU-only 张量形状与 checkpoint 结构核验。

---

## 1. Executive Summary

当前 `q1_supermimic`（Fleet V2）已经建成一套**全身 22-DoF、无特权动力学标签、严格因果梯度隔离**的 Model-Based Locomotion 系统（`Dynamics` + `HistoryContextEncoder` + `Q1TaskActor` + `FleetReplayBuffer` + `AMPModule`），在**刚性附着负载（躯干/前臂/小腿质量、CoM 与惯量变化）下的多动力学全向行走**上已具备较完整的结构基础与实证基线。

但将其向负载行走、单手拎物、双臂抱箱与主动 loco-manipulation 扩展时，源码审计暴露出**五类决定性结构差距**：

1. **物理本体与仿真接触限制**：Q1 URDF 为 **22 DoF（12 腿 + 2 腰 + 8 臂，0 手腕、0 夹爪/手指）**，双臂末端止于 `left/right_elbow_link`（0.16×0.05×0.05 m 碰撞盒）；且当前 `q1_asset.py:255-258` 对除足底外的所有连杆设 **`condim=1`（完全无切向摩擦）**、`contype=0`（手臂/躯干无自碰撞），场景中亦无任何物体实体。
2. **指令与奖励接口纯速度化**：`command` 硬编码为 3D 基座速度 `[vx, vy, wz]`，无上肢姿态/末端目标指令；`r_posture` 仅拉向静态 `Q1_DEFAULT_JOINT_ANGLES`，且 `AMPModule`（78D 特征含 `dof_pos/vel` 全 22 关节与双肘 `elbow_pos/vel`）**强力约束空手自然摆臂**，直接与固定/抱物上肢姿态冲突。
3. **World Model 无物体动力学与无感知自递归能力**：`Dynamics` 仅预测机器人 28D 广义加速度增量 `[Δv_b(3), Δw_b(3), Δvj(22)]`，**无物体位姿/速度/接触/滑移状态**，亦不预测 `motor_torque(22)` / `imu_accel(3)`；24 步想象展开期间 `z_dyn` 严格固定（无法递归更新），导致 **BPTT 策略梯度无法流经任何物体稳定性或接触滑落奖励**。
4. **Context Encoder 带宽与稳态假设冲突**：24 步（`0.48 s`）Sample-and-Hold 刷新 + V2a 时序不变正则 `L_inv`（惩罚 `Δ ∈ [64, 128]` 帧即 `1.28–2.56 s` 内的 `z_dyn` 变化），专门面向静态物理参数辨识，**抑制对动态负载/抓取切换/箱子滑移（50–200 ms 量级）的快速响应**；且实机 `motor_torque` 与 `imu_lin_acc` 接口仍处于 `UNVERIFIED` 状态。
5. **Continual Learning 与多机异步基础设施尚未闭环**：`FleetReplayBuffer` 仅为 `buffer_size=256`（`5.12 s`）的同步定长 FIFO 环缓冲，**无历史经验池/新旧混采、无异步变长轨迹入库、无防遗忘机制、无 `task_id`、无独立冻结 Encoder/Dynamics 的控制开关**；实测 `q1_fleet_a_reinit_12000/checkpoints/replay_latest.pt` 中仅残留最近 256 步（`model_version ∈ [11745, 12000]`），且已在报告中观测到 WM 对旧步态的分布遗忘。

**一句话核心结论（详见文末第 10 节）**：
- **躯干固定轻负载行走（≤2 kg）**：当前模型可 `DIRECT` 尝试；
- **纯本体感知单手拎物 / 固定姿态双臂抱箱行走**：需 `EXTEND`（补齐上肢目标指令与跟踪奖励、屏蔽 AMP 上肢项、修补上肢/躯干摩擦 `condim=3` 与物体/重负载仿真，但 WM 仍不预测箱子滑落）；
- **主动调臂稳箱与自主抱起/搬运/放置**：均需 `REDESIGN`（涉及 WM 物体与接触状态扩展或脱离纯机器人 BPTT、高频力/触觉/视觉可观测性、以及长时序多阶段控制与硬件末端约束）。

---

## 2. 当前实际架构、Checkpoint 映射与 Tensor Dimensions

### 2.1 活跃 Checkpoint 与当前源码配置对应关系（CPU-only 实测核验）

通过只读脚本核验 `env_runtime/runs/` 中各阶段主 checkpoint 的 `config`、`counters` 与权重形状，以及当前 `git diff` 未提交改动：

| Checkpoint 路径 | Iter / Env Steps | `actor_uses_context` | `encoder` 模式 | `wm.consistency_loss_weight` | `w_torso_vel_align` / AMP Clips | 与当前工作区源码差异 |
|---|---|---|---|---|---|---|
| `fleet_v1/q1_fleet_wm_v1_clean_6000` | `6000` / `24.64M` | 隐式 `True` (`368D`) | 64×97→16, S&H `24` | `0.0` (字段缺失) | `ABSENT` / 3 clips (`stand+walk+run`) | 缺 V2 字段（`evaluate.py` 自动兼容） |
| `fleet_v2/q1_fleet_v2a_lam010_9000` | `9000` / `36.93M` | `True` (`368D`) | 64×97→16, S&H `24` | `0.010` | `ABSENT` / 3 clips | 对应 `HEAD (436f420)` |
| `fleet_v2/q1_fleet_v2b_ema_b05_9000` | `9000` / `36.93M` | `True` (`368D`) | S&H `24` + EMA `K=4, β=0.5` | `0.0` | `ABSENT` / 3 clips | 对应 `HEAD (436f420)` |
| **`fleet_v2/q1_fleet_a_reinit_12000`（主基模）** | **`12000` / `49.22M`** | **`True` (`368D`)** | **64×97→16, S&H `24`** | **`0.010`** | **`ABSENT` / 3 clips** | **对应 `HEAD (436f420)`；比当前工作区少未提交的 `w_torso_vel_align=-3.0` 与 2-clip AMP 改动** |
| `fleet_v2/q1_fleet_b_reinit_12000` | `12000` / `49.22M` | `False` (`352D`) | WM/Critic 用 16D, Actor 无 ctx | `0.010` | `ABSENT` / 3 clips | 对应 `HEAD (436f420)` |
| `fleet_v2/q1_fleet_v2a_walkamp_torso_6000` | `3000` / `12.35M` | `True` (`368D`) | 64×97→16, S&H `24` | `0.010` | **`-3.0` / 2 clips (`stand+walk`)** | **对应当前工作区 3 处未提交改动**（`amp_dataset.py`, `task_reward.py`, `evaluate.py`） |

> **工作区未提交差异核验**：`git diff` 显示仅 3 个文件被修改但未提交：(1) `q1_supermimic/src/q1_supermimic/amp/amp_dataset.py:20-23` 从 `DEFAULT_Q1_AMP_PATHS` 移除了跑步参考轨迹；(2) `q1_supermimic/src/q1_supermimic/env/task_reward.py:78,288-302` 新增 `w_torso_vel_align: float = -3.0`；(3) `q1_supermimic/src/q1_supermimic/scripts/evaluate.py:461-462` 为旧 checkpoint 补充 `w_torso_vel_align=0.0` 向后兼容。模型输入输出维度完全未变。

### 2.2 核心模块 Tensor Dimensions 与参数量（基于 `q1_fleet_a_reinit_12000` CPU 实测）

| 模块 | 类名与源码位置 | 输入 Tensor 形状与含义 | 网络骨干 | 输出 Tensor 形状与含义 | 参数量 |
|---|---|---|---|---|---|
| **History Context Encoder** | `HistoryContextEncoder`<br>`q1_supermimic/algo/history_encoder.py:114-222` | `history: (B, 64, 97)` + `valid_mask: (B, 64)`<br>归一化 + `feature_mask(97)` + 拼 1 维 mask → `(B, 98, 64)` | Causal Stem `Conv1d(98→64, k=3, d=1)` + 5× `_CausalResBlock(64, k=3, d=1,2,4,8,16)`（逐帧 `_ChannelLayerNorm`, RF=`65`）+ `LN→64→SiLU→16` | `z_dyn: (B, 16)`<br>经 `4.0 * tanh(raw / 4.0)` 软限幅 | `108,176` |
| **World Model Dynamics** | `Dynamics`<br>`supermimic/models.py:46-101`<br>+ `GenCoordRepresentation`<br>`supermimic/representations.py:453-594` | `rep_state: (B, 54)`（经 `state_normalizer`）<br>`action: (B, 22)`（经 `proc = 0.25*a + q_def` 后入 `action_normalizer`）<br>`sim_ctx (z_dyn): (B, 16)`（不归一化）<br>拼接输入 `(B, 92)`；另带 `aux_state: (B, 7)` 供解析积分 | `MLP: 92 → 1024 → LN → GELU → 1024 → LN → GELU → 1024 → LN → GELU → 28` | MLP 输出 `pred: (B, 28)` = `[Δv_b(3), Δw_b(3), Δvj(22)]`<br>解析半隐式积分 (`c=0.625, dt=0.02`) 输出:<br>`next_aux: (B, 7)`, `next_rep: (B, 54)` | `2,229,276` |
| **Actor (Scheme A)** | `Q1TaskActor`<br>`q1_supermimic/algo/q1_models.py:17-86` | `history: (B, 4, 72)` → `obs_normalizer(72)` → flatten `(B, 288)`<br>`command: (B, 3)` → `cmd_normalizer(3)` → `Linear(3→64)+SiLU`<br>`context (z_dyn): (B, 16)`<br>拼接输入 MLP `(B, 368)`（Scheme B 无 ctx 为 `352`） | `MLP: 368 → 512 → LN → GELU → 256 → LN → GELU → 128 → LN → GELU → 22` | `actions: (B, 22)`<br>经 `8.0 * tanh(raw / 8.0)` 软限幅<br>执行目标 `q_target = q_def + 0.25 * actions` | `358,038` |
| **Critic** | `build_q1_critic`<br>`q1_supermimic/algo/q1_models.py:89-97` | `critic_obs: (B, 73)` = `[rep_state(54), command(3), z_dyn(16)]` | `MLP: 73 → 512 → LN → GELU → 256 → LN → GELU → 128 → LN → GELU → 1` | `V(s): (B, 1)`（引导截断上界 `v_max`） | `204,033` |
| **AMP Discriminator** | `AMPModule` / `AMPDiscriminator`<br>`q1_supermimic/amp/amp_module.py:82-146` | `[norm(f_t)(78), norm(f_{t+1})(78)] = (B, 156)`<br>`f_t` 由 `extract_q1_amp_features` 从 `(aux, rep, FK)` 提取 | `MLP: 156 → 128 → SiLU → 64 → SiLU → 1` | `logit: (B, 1)` → 在线奖励 `dt * 5.0 * gate(cmd) * sigmoid(2*logit)` | `28,417` |
| **ONNX 双导出产物** | `q1_supermimic/scripts/export.py:65-96, 115-299` | Actor ONNX: `obs_history_flat [1, 288]`, `command [1, 3]`, `z_dyn [1, 16]`<br>Encoder ONNX: `enc_history [1, 64, 97]`, `enc_valid_mask [1, 64]` | 含内嵌 normalizer，opset 18 | Actor: `actions [1, 22]`<br>Encoder: `z_dyn [B, 16]` | 导出校验 `0.00e+00` |

### 2.3 关键物理载体与关节契约（URDF + `q1_asset.py` 实测核验）

- **机器人**：Q1 22-DoF 人形（总质量 `16.344 kg`，身高 ~0.8 m，初始骨盆高度 `0.425 m`，`q1_asset.py:78-79`）。
- **22 维关节规范序（`Q1_CANONICAL_JOINT_NAMES`，`q1_asset.py:22-45`）**：
  - `[0:6]` 左腿：`left_{hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll}`（髋/膝 `kp=30, kd=1.5, ±36 Nm`；踝 `kp=20, kd=1.0, ±22 Nm`）
  - `[6:12]` 右腿：`right_{hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll}`
  - `[12:14]` 腰部：`waist_roll` (`[-0.262, +0.262] rad`), `waist_yaw` (`[-1.571, +1.571] rad`)（`kp=30, kd=1.5, ±36 Nm`）
  - `[14:18]` 左臂：`left_{shoulder_pitch, shoulder_roll, shoulder_yaw, elbow}`（`kp=30, kd=1.5, ±22 Nm`，末端连杆 `left_elbow_link` 质量 `0.3126 kg`）
  - `[18:22]` 右臂：`right_{shoulder_pitch, shoulder_roll, shoulder_yaw, elbow}`（末端连杆 `right_elbow_link` 质量 `0.3109 kg`）
  - **固定关节**：`head_joint`（fixed）；**手腕关节数 = `0`**，**手指/夹爪关节数 = `0`**。

---

## 3. Actor、Encoder、WM、Replay、Reward 数据流与梯度隔离图

```mermaid
flowchart LR
    subgraph RealEnv["Real Sim / Future Fleet (50 Hz, 4x200 Hz PD)"]
        E_SIM["Q1VelocityEnv + Q1DomainRandomizer<br/>(DR params kept offline only)"]
        E_OBS["Deployable Sensors:<br/>actor_obs(72), motor_torque(22), imu_accel(3)<br/>+ command(3)"]
        E_GT["Full Physical State (Sim GT / Future Mocap):<br/>state(57) + terminated + truncated + meta"]
        E_SIM --> E_OBS
        E_SIM --> E_GT
    end

    subgraph Replay["FleetReplayBuffer (4096 x 256 FIFO Ring, 828 MiB)"]
        RB["16 Atomic Per-Step Fields<br/>(NO z_dyn stored, NO reward stored)<br/>Boundary checks: done/ep/robot/dt"]
    end

    E_OBS -->|"insert pre-step transition"| RB
    E_GT -->|"insert pre-step transition"| RB

    subgraph Phase1["Phase 1: Supervised WM + Encoder Update (6 batches x 2048, H=8)"]
        RB -->|"dynamic 64x97 causal window + pair(t-Delta)"| ENC1["HistoryContextEncoder (TCN)<br/>97+1 -> z_dyn(16) [TRAIN]"]
        RB -->|"state(9,57), action(8,22)"| WM1["Dynamics MLP (92->28) + Semi-Implicit Integrator<br/>8-step open-loop rollout, fixed z_dyn [TRAIN]"]
        ENC1 -->|"z_dyn(16) (grad flows)"| WM1
        WM1 -->|"L_WM (Bryson 6 groups)"| OPT_WM["Joint WM+Enc Optimizer<br/>(Adam + Muon)"]
        ENC1 -->|"V2a L_inv (Enc-only grad)"| OPT_WM
    end

    subgraph Phase2["Phase 2: AMP Discriminator Update (Real Transitions Only)"]
        RB -->|"sample_amp_pairs: state_t, state_t+1, cmd"| AMP_F["extract_q1_amp_features (78D)<br/>via Differentiable FK (feet+elbows)"]
        EXP["Q1AMPDataset<br/>(Stand/Walk/Run + L/R Mirror)"] --> AMP_D["AMPDiscriminator (156->1)<br/>LSGAN + R1 GP [TRAIN]"]
        AMP_F --> AMP_D
    end

    subgraph Phase3["Phase 3: BPTT Actor-Critic in TaskWorldModelEnv (1 batch x 2048, H=24)"]
        RB -->|"sample_policy_start (85% anchor)<br/>state(57), hist(4,72), enc_hist(64,97), cmd(3)"| ENC2["HistoryContextEncoder [FROZEN, no_grad]<br/>recomputes fresh detached z_dyn(16)"]
        ENC2 -->|"fixed z_dyn(16) across H=24"| WM_ENV["TaskWorldModelEnv<br/>Dynamics [FROZEN weights, grad w.r.t. inputs]"]
        ACT["Q1TaskActor (368->22) [TRAIN]<br/>hist(4,72) + cmd(3) + z_dyn(16)"] -->|"actions(22)"| WM_ENV
        WM_ENV -->|"next_aux(7), next_rep(54)"| FK["Differentiable FK<br/>(2 feet + 2 elbows)"]
        FK --> REW["Explicit Task Reward (19 terms)<br/>+ Soft Termination<br/>+ Online Frozen AMP Discriminator"]
        WM_ENV -->|"synth noisy proprio(72) -> 4-frame ring"| ACT
        REW -->|"BPTT -sum(gamma^t * survival * r) + V(s_H)"| ACT
        WM_ENV -->|"detached critic_obs(73) + GAE"| CRI["Critic (73->1) [TRAIN]"]
    end

    subgraph Collect["Online Collection / Deploy Loop (50 Hz)"]
        ENC_RUN["HistoryContextEncoder (refresh every 24 steps = 0.48 s)<br/>Sample-and-Hold (+ optional V2b K=4 EMA)"]
        ACT_RUN["Q1TaskActor (50 Hz) + expl_noise (train only)"]
        E_OBS -->|"64x97 ring"| ENC_RUN
        ENC_RUN -->|"cached z_dyn(16)"| ACT_RUN
        E_OBS -->|"4x72 ring + cmd(3)"| ACT_RUN
        ACT_RUN -->|"clamp(-8, 8) -> q_def + 0.25*a"| E_SIM
    end
```

---

## 4. P0 / P1 / P2 逐项源码审计结果

### P0.1 World Model 审计

| 审计项 | 源码核验结论 | 证据位置 |
|---|---|---|
| **完整输入输出、维度、字段顺序与物理含义** | **MLP 输入 `92D`** = `norm(rep_state)(54)` + `norm(proc(action))(22)` + `z_dyn(16)`（无 Encoder 时 `sim_ctx=1D` 共 `77D`）。<br>• `rep_state(54)` = `[z(1), g_b(3), v_b(3), w_b(3), qj(22), vj(22)]`（`z` 骨盆高度，`g_b` 机体系投影重力，`v_b/w_b` 机体系线/角速度，`qj/vj` 22 关节角/角速度）。<br>• `aux_state(7)` = `[root_pos_w(3), root_quat_wxyz(4)]`（不进 MLP，仅用于解析积分）。<br>• `proc(action)(22)` = `0.25 * action + q_default`（关节目标角 [rad]）。<br>**MLP 输出 `28D`** = `[Δv_b(3), Δw_b(3), Δvj(22)]`（当前机体系下的速度增量）。<br>**解析积分输出**：`next_aux(7)` 与 `next_rep(54)`，采用半隐式子步合成 `substep_coeff = (4+1)/(2*4) = 0.625`、`dt = 0.02 s`，保证位置/姿态/重力投影与速度运动学严格一致。<br>**不预测项**：不预测 `motor_torque(22)`、`imu_lin_acc(3)`、接触力或任何物体状态。 | `supermimic/models.py:46-99`<br>`supermimic/representations.py:453-539`<br>`supermimic/utils/gencoord_helpers.py:67-113`<br>`q1_supermimic/env/q1_velocity_env.py:107-111` |
| **全身 vs 仅下肢预测** | **完整预测全身 22 DoF 关节位置与速度**（12 腿 + 2 腰 + 8 臂）。WM 监督损失 `joint_pos`（`σ=0.1 rad`）与 `joint_vel`（`σ=3.14 rad/s`）均覆盖全部 22 关节。 | `q1_velocity_env.py:105-106,318-334`<br>`supermimic/representations.py:462-466,553-562`<br>`q1_learners.py:126-132,342-365` |
| **上肢关节控制方式** | **全部 8 个手臂关节与 2 个腰部关节均由 RL Actor 主动控制**（22D 动作全接入），未锁死也未排除；但当前受 `r_posture`（拉向 `Q1_DEFAULT_JOINT_ANGLES`，肘部 `1.3 rad`）与 AMP（含 `elbow_pos_h/vel_h` 与全身 `dof_pos/vel`）约束为自然行走摆臂。 | `q1_asset.py:22-71`<br>`task_reward.py:22-28,252`<br>`amp_features.py:63-78` |
| **是否依赖 Privileged States 或真机不可获取物理参数** | • **不依赖特权物理参数（摩擦、质量、CoM、惯量）**：`Q1DomainRandomizer` 明确将物理参数隔离在离线 `env.dr` 诊断字段，绝不输入 WM/Encoder/Actor/Critic。<br>• **但依赖真机纯本体不可直接测量的全状态 `state(57)`**：WM 训练监督需要 `root_pos_w(3), root_quat_w(4), root_lin_vel_w(3)`（计算 `root_pos, root_ori, lin_vel` 损失）；WM 推理/想象起点与 `rep_state` 也显式包含 `z(1)` 与 `v_b(3)`。真机上这些量**必须依赖动捕（`REAL_MOCAP`）或机载状态估计器（`REAL_EST`）**。 | `q1_dr.py:15-16,300-307`<br>`q1_learners.py:244-260,349-359`<br>`fleet_replay.py:20-23,45-46` |
| **是否显式使用 Context Encoder 输出** | **是**。`Q1WorldModelLearner._train_batch` 与 `TaskWorldModelEnv.step` 均将 16D `z_dyn` 作为 `sim_ctx` 直接拼接进入 `Dynamics.mlp` 输入层（`mlp.0.weight` 形状实测 `(1024, 92)`）。 | `q1_learners.py:250-257`<br>`task_wm_env.py:81,107-109`<br>`supermimic/models.py:95` |
| **能否通过真实轨迹直接监督更新** | **有条件支持**：`Q1WorldModelLearner._train_batch` 完全脱离仿真器，仅对 Replay 中的 `(state[0..8], action[0..7], enc_history)` 做多步监督展开与反传。**前提条件**：真实轨迹必须提供带准确 `root_pos / root_quat / root_lin_vel_w` 的 57D `state`（即动捕融合或高精度状态估计）；**仅凭纯机载本体感知（无 root pos/lin_vel）无法直接运行当前 WM 损失**。 | `q1_learners.py:243-301,342-365`<br>`docs/REAL_ROBOT_DATA_CONTRACT.md:39-51` |
| **多步 Imagined Rollout 中 Context 固定还是递归更新** | **严格固定（Fixed）**：无论 WM 8 步训练展开（`q1_learners.py:330-337`）还是 Policy 24 步 BPTT 想象展开（`task_wm_env.py:81,107-109`），`sim_ctx = z_dyn` 均在 `t=0` 计算一次并冻结贯穿整个 rollout。**结构上当前无法递归更新**：WM 不预测 `motor_torque(22)` 和 `imu_lin_acc(3)`，无法在想象中合成 97D Encoder 输入帧。 | `q1_learners.py:330-340`<br>`task_wm_env.py:81,107-109,162-170` |

> **特别判断 — 现有 WM 能否表达上肢负载、质心偏移、上肢运动与下肢步态之间的动力学耦合？**
> - **刚性附着负载 + CoM 偏移 + 全身惯性耦合：能（结构支持且已训练验证）**。`Dynamics` 是全连接全身 22-DoF 耦合 MLP（`rep_state(54) + action(22) + z_dyn(16) → 28D`），输入同时包含上下肢关节位置/速度/动作与 `z_dyn`，输出包含骨盆线/角加速度与全部 22 关节加速度；且训练期 `Q1DomainRandomizer` 使用平行轴定理精确合成了躯干（`0–2.0 kg`）、骨盆 CoM 偏置与左右前臂独立负载（`0–0.45 kg`），实证在 `arm_payload / torso_payload / heldout_heavy_combined (+3.65 kg)` 上均能预测全身动力学。
> - **非刚性连接物体 / 多接触抱物动力学（如怀中箱子滑移、倾倒、悬吊摆动、触碰桌箱）：不能**。WM 状态空间内**零物体自由度、零接触/滑移变量**，且 `z_dyn` 在 24 步想象内恒定不变。因此 WM 无法表达“箱子在怀中下坠/偏转”或“双臂夹紧力不足导致脱手”等耦合动力学。

---

### P0.2 Replay Buffer 审计

通过核查 `fleet_replay.py`、`supermimic/replay_buffer.py`、`q1_runner.py:396-421` 并实测 `q1_fleet_a_reinit_12000/checkpoints/replay_latest.pt`（`4096 × 256`，总计 `828.00 MiB`）：

| 审计项 | 实际状态 | 源码与 `replay_latest.pt` 实测证据 |
|---|---|---|
| **全身关节位置、速度、动作** | **实际存在** | `state (4096,256,57)` 含 `qj[7:29]`、`vj[35:57]`；`actor_obs (4096,256,72)` 含 `qj-q_def`、`vj`、`last_action`；`action (4096,256,22)`、`prev_action (4096,256,22)`、`motor_torque (4096,256,22)`。 |
| **动作是 Actor 原始输出还是限幅/缩放/安全处理后的执行动作** | **折中态（需警惕实机差异）** | 存储的 `action` 是 `clamp(actor_tanh_out + expl_noise, -8.0, +8.0)`（**归一化偏置空间，未乘 `0.25` 也未加 `q_default`**，`q1_runner.py:383-401`）；缩放 `0.25*a+q_def` 在 `Q1VelocityEnv.step:383` 与 `Dynamics.proc:84` 内完成；PD 限幅后的实际输出力矩单独存于 `motor_torque`。**注意**：若未来真机存在下游安全滤波器/人工上肢锁姿覆盖 `q_target`，当前写库路径记录的是覆盖前的 `action`，必须改写为反推后的实际执行动作 `(q_target_exec - q_def) / 0.25`。 |
| **上肢控制目标、速度指令、Reward Components、Termination、Truncation** | **部分存在** | • `command (3)`（速度指令 `[vx,vy,wz]`）：**实际存在**。<br>• `terminated (bool)`、`truncated (bool)`：**实际存在**（实测 `replay_latest.pt` `true_frac=0.00001 / 0.00058`）。<br>• **上肢控制目标**：**不存在**。<br>• **Reward & Reward Components**：**均不存储**（`TaskWorldModelEnv` 在线解析计算任务奖励，AMP 在线计算风格奖励；`env.last_reward_terms` 仅临时存在于内存）。 |
| **连续时序与 Episode Boundaries** | **实际存在且严格隔离** | 环形连续存储 `(E=4096, T=256)`；`_is_contiguous_transition`（`fleet_replay.py:91-108`）与 `_gather_causal_enc_history`（`134-156`）同时校验 5 个边界条件：`~terminated`、`~truncated`、同 `episode_id`、同 `robot_id`、`0 < Δt ≤ 1.5*step_dt`；resume 时 `checkpoint.py:156-157` 主动置 `truncated[:, last_slot]=True` 防止跨断点拼接。 |
| **原始 Observation vs 编码后 Latent** | **仅存原始 Observation（绝不存 `z_dyn`）** | 仅存原始 `actor_obs(72)`、`motor_torque(22)`、`imu_accel(3)`；`sim_ctx(1)` 仅作无 Encoder 时的全零占位（实测 `(4096,256,1)`）。 |
| **更新 Encoder 后能否从历史数据重算 Context** | **已完整实现并在线运行** | `Q1WorldModelLearner._encode_effective_context`（`q1_learners.py:204-241`）与 `Q1ActorCriticLearner.update`（`q1_learners.py:442-484`）每次采样均动态拼接 64 帧原始窗口，由**当前最新 Encoder** 实时重算 `z_dyn`。 |
| **`robot_id` / `policy_version` / `task_id` / 物体字段扩展性** | **前两项已有，后两项缺失** | • `robot_id`（实测 `0..4095`）、`model_version`（实测 `11745..12000`，写入 `self.iteration`）：**已存在且有值**。<br>• `state_provenance`（实测全为 `0=SIM_GT`）：**仅接口层预留**，`REAL_MOCAP=1 / REAL_EST=2` 在采样与损失中**未被读取或过滤**。<br>• `task_id`、上肢目标、物体状态：**不存在**；虽可在 `build_fleet_replay_schema` 加 `FieldSpec`，但 `ReplayBuffer.insert` 强制 schema 精确匹配（`replay_buffer.py:48`）且 `load_full_checkpoint` 要求 `num_envs` 与 `buffer_size` 严格一致（`checkpoint.py:147`）。 |
| **新旧经验联合采样能力** | **尚未实现（重大短板）** | 仅单一 `buffer_size=256`（`5.12 s`）FIFO 环形缓冲；实测 `replay_latest.pt` 中 `model_version` 仅覆盖最近 256 次迭代（`11745..12000`），旧策略与旧工况轨迹被完全覆盖，无蓄水池缓冲（reservoir）或离线/在线混合采样器。 |

**明确区分：实际消费 vs 仅接口预留**：
- **实际写入且被训练消费**：`actor_obs`、`motor_torque`、`imu_accel`、`action`、`prev_action`、`command`、`state`、`timestamp`、`episode_id`、`robot_id`（仅作边界隔离）、`terminated`、`truncated`、`context_refresh_anchor`、`sim_ctx`（仅无 Encoder 时）。
- **已写入但训练链路未消费（仅审计/预留）**：`state_provenance`（全 0）、`model_version`（仅记录 iter，无优先级/过滤逻辑）。
- **完全未预留**：`task_id`、`reward`、`upper_body_target`、`object_state`、接触标志。

---

### P0.3 Context Encoder 审计

| 审计项 | 源码与实证核验结论 | 证据位置 |
|---|---|---|
| **输入字段、窗口长度、刷新频率、输出维度** | • **输入**：`64` 帧（`1.28 s @ 50 Hz`）× `97D` = `[g_b(3), w_b(3), qj-q_def(22), vj(22), prev_action(22), motor_torque(22), imu_lin_acc(3)]` + 1 维 `valid_mask`（拼接为 `98` 通道；`use_motor_torque` / `use_imu_accel` 独立静态掩码开关）。<br>• **因果感受野**：`3 + 2*(1+2+4+8+16) = 65` 帧（严格因果左填充 + 逐帧 `_ChannelLayerNorm`，实测未来梯度泄漏 `0.0`）。<br>• **刷新频率**：每 **`24` 步（`0.48 s`，`2.08 Hz`）** Sample-and-Hold 刷新 + reset 立即刷新；V2b 可选 `K=4, β=0.5` 因果锚点 EMA（主基模 `fleet_a_12k` 未开启）。<br>• **输出维度**：`16D` `z_dyn`，经 `4*tanh(raw/4)` 限幅。 | `history_encoder.py:6-14,31-70,114-215`<br>`q1_runner.py:359-378`<br>`docs/HISTORY_CONTEXT_ENCODER_AUDIT.md:38-48` |
| **是否包含全身关节状态与上肢动作历史** | **是**。97D 单帧中 `qj-q_def`、`vj`、`prev_action`、`motor_torque` 全部按 22-DoF 规范序包含 2 腰 + 8 臂的完整 64 帧历史。 | `q1_velocity_env.py:336-350,396`<br>`history_encoder.py:6-14` |
| **训练目标与实际梯度来源** | • **主目标**：WM 8 步多步物理预测损失 `L_WM`（梯度经 `Dynamics` 反传回 `HistoryContextEncoder`，`q1_learners.py:251-260`）。<br>• **辅目标（V2a / `fleet_a_12k` 启用）**：同 episode/同机器人跨 `Δ ∈ [64, 128]` 帧的时序一致性损失 `0.010 * mean((E(H_t) - E(H_{t-Δ}))²)`（仅反传给 Encoder，对 Dynamics 零梯度，`q1_learners.py:268-298`）。<br>• **Policy / Critic / AMP 梯度**：**严格为零**（`Q1ActorCriticLearner.update` 显式冻结 `history_encoder` 并 `detach()` `z_dyn`，`q1_learners.py:429-431,450-474`）。 | `q1_learners.py:120-124,250-300,429-475` |
| **Latent 是否同时输入 WM 和 Actor** | • **Scheme A（主基模 `fleet_a_12k`，`actor_uses_context=True`）**：同时输入 **WM (`Dynamics`)、Actor (`Q1TaskActor`) 与 Critic**。<br>• **Scheme B（备选 `fleet_b_12k`，`actor_uses_context=False`）**：仅输入 **WM 与 Critic**，不输入 Actor。 | `q1_runner.py:133-170`<br>`task_wm_env.py:181-185` |
| **Latent 承担运动状态记忆还是隐藏动力学辨识** | • **V1 (`v1_6k`)**：二者严重混杂（`SNR=0.96`，同动力学跨相位打乱 `Same-Dyn Shuffled` 使 WM 速度误差飙升 `+215%`，说明携带大量步态相位/运动状态记忆）。<br>• **V2a (`v2a_9k` / `fleet_a_12k`)**：加入 `L_inv` 后显著偏向**隐藏动力学辨识**（`SNR` 提升至 `1.96 / 1.27`，同 episode 漂移 `d72` 降 88%，`Same-Dyn` 退化压至 `+70%`，且 `Correct` 仍持续优于 `Cross-Dyn Shuffled`），但**仍残留部分指令/运动态耦合**（V2b 才压到 `+4.2%`）。 | `docs/FLEET_V2_TEMPORAL_CONSISTENCY_REPORT.md:68-77`<br>`docs/FLEET_V2_FINAL_MODEL_SELECTION.md:14-16` |
| **是否依赖特权标签 / 能否用无动力学标签真机轨迹持续更新** | • **零特权物理标签依赖**：训练全程无需摩擦、质量、CoM 等真值标签。<br>• **无动力学标签真机更新的真实前提**：虽然不需要物理参数标签，但 Encoder 的主监督梯度来自 `L_WM`，而 `L_WM` 需要 57D `full_state`（含 `root_pos/quat/lin_vel_w`）。因此**可用无物理标签的动捕/状态估计真机轨迹持续更新，但不能仅靠无根部真值的纯本体日志直接更新**（若仅跑 `L_inv` 无 `L_WM` 会塌缩为常数）。 | `q1_dr.py:15-16`<br>`q1_learners.py:243-300` |

> **关键区分 — 表征接口（Architectural Interface）vs 已学得辨识能力（Learned Capability）**：
>
> | 负载条件 | 架构表征接口评估（基于代码与传感器通道） | 当前模型已学得能力（基于 DR 覆盖与实验证据） |
> |---|---|---|
> | **未知静态手部负载** | **接口完备（前提：真机 `motor_torque` 标定通过）**：64 帧含 8 臂关节 `q_rel, dq, prev_action, motor_torque` 与 `imu_accel`，重力矩与追踪误差可直接暴露手臂负载。 | **仅小范围覆盖**：训练 DR 仅覆盖 `0–0.45 kg` 刚性融合于 `elbow_link` 的轻负载（held-out 测试至 `0.55 kg`），且全部在**自然摆臂步态**下；对 `>0.5–2 kg`、大臂展力矩、或固定拎/抱姿态下从未训练与验证。 |
> | **非对称负载（单手拎物）** | **接口完备**：左右臂 4+4 关节状态与力矩在 97D 特征中完全独立分列，左右不对称力矩与躯干侧倾（`g_b`）可直接区分左右手。 | **弱覆盖**：DR 中左右臂质量虽独立采样（`q1_dr.py:374-383`），但最大仅 `0.45 kg`（占整机 2.75%）；单手 `1–2 kg` 非对称拎物引起的显著侧倾与力矩偏置超出当前分布。 |
> | **动态负载（晃动/滑移/中途抓放）** | **接口存在结构瓶颈**：(1) 24 步（`0.48 s`）Sample-and-Hold 刷新上限频率约 `1 Hz`，无法跟上高频摆动/箱子滑移；(2) **V2a `L_inv` 在 `1.28–2.56 s` 窗口内强制 `z_dyn` 不变**，结构上压制了局内突变负载的快速响应。 | **完全未学得（Zero）**：`Q1DRCfg.randomize_on_reset=False`（`q1_dr.py:33`），每个环境终身物理参数静态不变，训练中从未出现局内负载切换、液体晃动或物体滑移。 |

---

### P1.4 Actor 与 Action Space 审计

- **完整 I/O**（`q1_models.py:17-86`）：
  - 输入：`history (B, 4, 72)`（`0.08 s` 短本体历史，无 `motor_torque` 与 `imu_accel`）+ `command (B, 3)` (`[vx, vy, wz]`) + `context (B, 16)`（Scheme A 有，Scheme B 无）。
  - 内部投影：`obs_normalizer(72)` 展平为 `288D`；`cmd_normalizer(3) → cmd_encoder Linear(3→64)+SiLU`；拼接 `(288 + 64 + 16 = 368D)` 进入 `512→256→128→22` MLP。
  - 输出：`22D` 动作 `8.0 * tanh(raw / 8.0)`，执行 `q_target = q_default + 0.25 * action`。
- **实际控制关节**：全部 **22 个旋转关节**（12 腿 + 2 腰 + 8 臂），上肢完整参与 RL 与 BPTT。
- **是否支持上肢姿态或双手目标指令**：**不支持**。`cmd_dim=3` 硬编码贯穿 `Q1VelocityEnv`、`Q1TaskActor`、`FleetReplayBuffer`、`TaskWorldModelEnv`、`AMPModule.command_gate` 与 `export.py`。
- **扩展为 Task-Conditioned Control 的可行性**：**架构友好**。`Q1TaskActor` 已将指令隔离在独立分支 `cmd_encoder: Linear(cmd_dim → 64) + SiLU`（`q1_models.py:44-47`），扩展 `cmd_dim`（例如 `3D 速度 + 8D 上肢目标角 + 1D 掩码`）不会改变主干 `mlp.0` 的 `368D` 输入维度！此外，上游 `supermimic/models.py:104-250` 已提供 `MultiEncoderAE`（多任务 goal encoder + 共享 decoder），但当前 `q1_supermimic` 未使用。
- **观测/指令/动作维度扩展时的权重复用分析**：详见第 6 节可复用性矩阵。

---

### P1.5 Reward 与物体动力学审计

#### 当前所有 Reward 组成项核查（`task_reward.py:38-78, 309-336` + `amp_module.py:128-146`）

| 类别 | Reward 项（`terms` 键名） | 权重（主基模 `fleet_a_12k`） | 物理公式 / 计算来源 | 想象展开可微性 |
|---|---|---|---|---|
| **显式任务奖励（正项）** | `track_lin_vel` | `w=4.0`, `l2=-3.5`, `vy_l2=-2.0` | 双核指数 + L2 跟踪 `v_b[:2]` vs `cmd[:2]` | 解析可微 |
| | `track_ang_vel` | `w=2.5`, `l2=-2.0` | 双核指数 + L2 跟踪 `w_b[2]` vs `cmd[2]` | 解析可微 |
| | `alive` | `+0.15` | 常数存活项 | 解析可微 |
| | `stand_planted` | `+1.0` | `cmd≈0` 时双脚贴地静止奖励（FK 足底） | 解析可微 |
| | `upright` / `foot_swing` | `w_upright=0.0`, `w_foot_swing_clearance=0.0` | 已关闭；改由 `w_ori_xy=-3.0 * ||g_xy||²` 替代 | 解析可微 |
| **显式任务惩罚（负项）** | `upright` (`w_ori_xy`) | `-3.0` | `-3.0 * (g_x² + g_y²)`（躯干直立） | 解析可微 |
| | `base_height` / `lin_vel_z` / `ang_vel_xy` | `-5.0` / `-4.5` / `-0.25` | 骨盆高度 `0.41 m`、垂直速度、滚转/俯仰角速 | 解析可微 |
| | `double_flight` | `-40.0` | 双脚同时离地 `>1.2 cm` 的平滑惩罚（防蹦哒） | 解析可微 |
| | `action_rate` / `joint_limits` / `joint_vel` | `-0.35` / `-5.0` / `-2e-4` | 动作平滑、22 关节软限位、关节速度 | 解析可微 |
| | `joint_posture` | `-0.15 × Q1_POSTURE_WEIGHTS` | 22 关节相对静态 `Q1_DEFAULT_JOINT_ANGLES` 偏离（手臂权 `1.0/1.5/1.5/1.0`，腰 `2.0/1.5`） | 解析可微 |
| | `feet_min_dist` / `feet_ori` / `feet_heading` / `feet_slip_soft` | `-15.0` / `-1.0` / `-0.3` / `-0.5` | 基于可微 FK 的足间距、平脚、脚尖朝向、软接触打滑 | 解析可微 |
| | `torso_vel_align` *(仅未提交工作区)* | `0.0`（`fleet_a_12k`） / `-3.0`（工作区） | 矢状行走时 `waist_yaw` 对齐速度方向 | 解析可微 |
| **学习型风格奖励** | **AMP Reward** (`amp_module.py:128-145`) | `reward_scale = 5.0` | 冻结 `AMPDiscriminator(156→1)` 输出 `dt * 5.0 * gate(cmd) * sigmoid(2*logit)`；输入 78D 含 **22 关节 + 双足 + 双肘** | **对输入状态可微**（`SiLU` 激活） |

- **上肢姿态 / 末端位置 Tracking 接口现状**：
  - **无动态上肢姿态 tracking 接口**：`r_posture` 写死追踪静态 `default_joint_pos`（`task_reward.py:252`）。
  - **已有部分可微末端 FK 基础设施**：`Q1_FK_BODY_NAMES`（`q1_asset.py:85-90`）已包含 `left_elbow_link`、`right_elbow_link`，且 `compute_q1_fk_bodies`（`task_reward.py:120-136`）在每步 WM 想象中都做单次可微 FK；但目前双肘位姿仅喂给 `extract_q1_amp_features`，**未接入任务奖励**，且末端需从 `elbow_link` 原点沿局部 `+X` 偏置 ~`0.16–0.19 m` 才对应前臂末端/手部位置。
- **新增 Reward 在 Imagined Rollout 中的可微与可计算性**：
  - **仅依赖机器人状态的新增奖励**（如指定上肢目标角跟踪 `||q_arm - q_arm_cmd||²`、前臂末端相对躯干位姿跟踪、躯干加速度惩罚、仅下肢 AMP）：**100% 可微且可直接在 `TaskWorldModelEnv.step` 中计算**。
  - **依赖物体状态的新增奖励**（箱子位姿/倾角、箱子滑移速度、手-箱接触力、掉箱终止）：**完全无法在现有 `TaskWorldModelEnv` 中计算或求导**，因为 WM 不输出任何物体状态。
- **WM 扩展监督物体位姿/滑落/接触的可行性与限制**：
  - 工程上可在 `StateRepresentation` 子类中扩维增加物体状态（如 `p_obj_b(3), rot6d(6), v_obj_b(3), w_obj_b(3)` + 接触/滑移分类头），但存在三大核心挑战：(1) **数据监督壁垒**——实机训练需动捕或视觉/触觉提供物体真值；(2) **接触非光滑性**——单一确定性 MLP + L2 损失对双臂夹持的刚性接触-滑移-脱手分岔拟合极脆弱；(3) **误差累积**——24 步开环展开中微小的物体接触穿透误差会被 BPTT 策略利用（Reward Hacking）。
- **物体状态可观测性边界（不预设视觉，也不夸大纯本体）**：
  - **可尝试通过本体历史（`q, dq, a, motor_torque, imu_accel`）隐式推断**：刚性/稳固持握时的**负载质量、质心偏移、左右臂非对称负载、粗略夹持力（依赖标定后的 `motor_torque`）、以及突发掉载/失重冲击**。
  - **纯本体感知无法可靠推断、需要额外测量（视觉 / 动捕 / 触觉 / 六维力矩）**：(1) **接触前的物体 6D 位姿与尺寸、以及放置目标点**（任务 E 必需）；(2) **抱箱过程中的慢速切向微滑移与箱体姿态渐进漂移**（任务 D 中箱子沿胸/前臂缓慢下滑时，关节角与电机电流变化微弱且与步态冲击高度混叠）；(3) **精确接触面位置与摩擦余量**。

---

### P2.6 Multi-task 与 Continual Learning 兼容性审计

| 能力维度 | 现状分级 | 源码与实测依据 |
|---|---|---|
| **1. 不同物理条件共享同一个 WM** | **已实现** | `Q1DomainRandomizer` 在 4096 环境中混合 5 类物理因子，共享单一 `Dynamics (2.23M)` + `HistoryContextEncoder (16D z_dyn)`，实测覆盖 8 预设 + 未见重载。(`q1_dr.py`, `q1_runner.py:130-150`) |
| **2. 不同任务共享同一个 Actor** | **尚未实现** | `Q1TaskActor` 仅服务单一 3D 速度跟踪任务；上游 `supermimic.models.MultiEncoderAE` 存在但未被 `q1_supermimic` 接入。(`q1_models.py:17-86`) |
| **3. Task Command / Task Embedding** | **部分支持** | 已有独立 `cmd_normalizer(3) + cmd_encoder(3→64)` 分支，便于平滑扩维；但无 `task_id`、无任务编码器、无多模态指令字段。(`q1_models.py:40-47`, `fleet_replay.py:43`) |
| **4. 多机器人异步轨迹输入** | **部分支持** | `FleetReplayBuffer` 已定义并填充 `robot_id, episode_id, timestamp, state_provenance, model_version` 并执行跨机/跨时间戳断点隔离；但 `ReplayBuffer.insert` 强制同步等长 `batch_size == num_envs`（`replay_buffer.py:44`），**无异步变长轨迹入库接口、无离线数据加载器、无真机/动捕接入管道**，`state_provenance` 未被消费。 |
| **5. 新旧任务 Replay** | **尚未实现** | 仅单一 `buffer_size=256`（`5.12 s`）FIFO 环缓冲；实测 `replay_latest.pt` 仅保留 `model_version ∈ [11745..12000]`，无历史蓄水池（reservoir）、无按任务/按工况分层采样或新旧混采比例控制。(`fleet_replay.py:64-89`) |
| **6. Encoder / WM / Actor 独立冻结与联合更新** | **部分支持** | • **已实现**：WM+Encoder 阶段与 Actor-Critic BPTT 阶段严格梯度隔离（`dW=0`）；`wm_pretrain_iters` 可只更 WM+Enc 不更 Policy；`reinit_actor_on_resume` 支持加载 WM+Enc 后重初始化 Actor。<br>• **缺失**：`Q1WorldModelLearner` 将 `[dynamics, history_encoder]` 捆绑在同一组 `optimizers` 中（`q1_learners.py:120-124`），且 `update_step` 总是执行 WM 更新——**无 CLI/配置开关可单独冻结 Encoder 只更 WM、单独冻结 WM 只更 Encoder、或完全冻结 WM+Encoder 只微调 Actor**。 |
| **7. 模型版本管理与 Checkpoint 恢复** | **部分支持** | `save_full_checkpoint` / `load_full_checkpoint`（`checkpoint.py:20-159`）完整保存全量与分模块文件（`world_model/encoder/actor/critic/amp/replay`）、优化器状态、计数器、config 及 ONNX metadata；Replay 记录 `model_version=iteration`。**不足**：无版本注册表/迁移层；`checkpoint.py:147` 在 `num_envs` 或 `buffer_size` 变化时静默跳过 Replay 加载；不支持扩维后的部分权重迁移。 |
| **8. 防止旧动力学与旧控制能力遗忘的机制** | **尚未实现** | 全仓库无任何 EWC、LwF、行为/特征蒸馏、KL 锚定或历史经验回放保护机制；`FLEET_V2_FINAL_MODEL_SELECTION.md:45` 已明确记录重初始化 Actor 覆盖 256 步环缓冲后 WM 对旧 `v1_6k` 步态出现明显遗忘（`lin_vel` 升至 `0.0535`）。 |

---

## 5. 五种 Carrying / Loco-Manipulation 任务可行性矩阵

等级定义：`DIRECT`（现有模型可直接尝试部署）｜`CONFIG`（仅调配置/指令）｜`FINETUNE`（需新数据与微调）｜`EXTEND`（需扩展观测/动作/奖励/网络）｜`REDESIGN`（需实质性架构改造）｜`UNKNOWN`（证据不足）。

| 任务 | 可行性等级 | 核心依据（基于源码与物理实测） | 主要阻塞点 |
|---|---|---|---|
| **A. 身体固定水瓶后行走** | **`DIRECT`** *(≤2 kg 刚性负载)*<br>*(>2.5 kg 或强晃动液体需 `FINETUNE`)* | `Q1DomainRandomizer` 已在训练期覆盖 `0–2.0 kg` 躯干负载 + 骨盆 CoM 偏移，且主基模在未见 `+2.4 kg` 躯干 + 组合重载下实现 0% 摔倒。 | 真机 `motor_torque` / `imu_accel` 仍 `UNVERIFIED`（未标定前可退回 Scheme B `q1_fleet_b_reinit_12000`）；若水瓶半满剧烈晃动，V2a `L_inv` 与未见晃动动力学需补数据微调。 |
| **B. 人工挂载物体，固定上肢姿态，单手拎物行走** | **`EXTEND`** *(统一可控)*<br>*(若做单一写死姿态且关 AMP 的专用策略可降为 `FINETUNE`)* | Actor 主动控制 8 臂关节且无上肢目标指令；当前 `r_posture` 拉向 `elbow=1.3 rad` 默认姿态，AMP 78D 强力要求双肘行走摆臂；现有 DR 仅覆盖 `≤0.45 kg` 刚性前臂质量。 | 1. 缺上肢姿态指令/锁姿接口与上肢跟踪奖励；<br>2. AMP 上肢特征 `[14:22, 36:44, 66:78]` 与固定拎物姿态直接冲突；<br>3. 需扩充单手重负载（如 `0.5–1.5 kg`）及悬吊惯量训练数据，且 Replay 需记录实际执行动作。 |
| **C. 人工将箱子放入怀中，固定或预设双臂姿态，抱物行走** | **`EXTEND`** | 在任务 B 基础上，需将自由刚体箱子引入 `Q1VelocityEnv`，并将手臂/躯干接触改为有摩擦接触；预设双臂抱姿可由机器人状态解析奖励直接驱动。 | 1. `q1_asset.py:255-258` 中手臂与躯干为 **`condim=1` 无摩擦接触**且 `contype=0`，箱子会直接滑落；<br>2. 缺双臂抱姿指令、跟踪奖励与 AMP 上肢屏蔽；<br>3. **关键局限**：WM 不含箱子状态，若不额外约束躯干加速度/倾角，BPTT 想象不会感知“动作过猛导致掉箱”。 |
| **D. 人工将箱子放入怀中，Actor 主动调整双臂以维持箱子稳定** | **`REDESIGN`** | 当前策略完全依赖 **WM 想象展开内的 BPTT 解析梯度**更新；WM 无任何物体位姿/速度/滑移状态，导致无法计算“箱子稳定”奖励也无法反传“双臂如何调姿防滑”的梯度。 | 1. **WM 状态空间缺物体与接触动力学**，BPTT 梯度链路断裂；<br>2. `z_dyn` 刷新周期 `0.48 s` + V2a `L_inv`（`1.28–2.56 s`）对箱子倾倒/滑移带宽严重不足；<br>3. **Q1 硬件/可观测性**：0 手腕、0 夹爪、无触觉/六维力矩，纯本体难以可靠观测慢速微滑移；<br>4. 需考虑引入物体动力学头、高频反馈或混合 Model-Free/Teacher-Student 更新。 |
| **E. 自主抱起箱子、搬运和放置** | **`REDESIGN`** | 在任务 D 的所有结构缺口之外，还涉及接触前定位、长时序多阶段切换（接近→下蹲→接触夹持→抬起→搬运→放下）与全身大范围姿态变化。 | 1. **纯本体感知物理上无法定位未接触的箱子与放置点**（必须引入外部感知/状态估计）；<br>2. 现有终止条件 `min_base_height=0.25 m`（`task_reward.py:81`）与 24 步（`0.48 s`）短视界 BPTT 冲突于下蹲拾取长周期任务；<br>3. Q1 无手腕与夹爪，仅能借助前臂高摩擦衬垫夹取特定轻量箱体；<br>4. 接触模式突变破坏平滑单一 WM 与稳态 `z_dyn` 假设。 |

---

## 6. 预训练权重与基础设施可复用性矩阵

| 扩展场景 | `HistoryContextEncoder` (`108k`) | `Dynamics` WM (`2.23M`) | `Q1TaskActor` (`358k`) | `Critic` (`204k`) | `AMPModule` (`28k`) | `FleetReplayBuffer` & `Q1Runner` |
|---|---|---|---|---|---|---|
| **场景 1：仅扩展指令维度**<br>（如 `cmd: 3D → 3+K`，加入上肢目标姿态 `8D` + 模式掩码 `1D`，保持 22 DoF & 72D 本体） | **100% 直接复用**<br>（输入 `64×97` 与输出 `16D` 零改动） | **100% 直接复用**<br>（输入 `92D` 与输出 `28D` 零改动；需在新工况数据上微调防漂移） | **>98% 复用（可零初始化无缝扩列）**<br>复用 `obs_normalizer(72)` 与整个 `mlp(368→512→256→128→22)`；仅 `cmd_normalizer` 与 `cmd_encoder.0 (64, 3→3+K)` 扩列并零初始化新增列 | **部分复用 / 建议扩列微调**<br>`0.weight (512, 73→73+K)` 扩列，后三层可复用 | **需重训或屏蔽上肢**<br>当前 `156D` 判别器耦合空手双臂摆动，不可直接用于抱/拎物 | **小改复用**<br>改 `command` `FieldSpec` 维度 + 补历史回放池 |
| **场景 2：扩展观测维度**<br>（如新增物体相对位姿、手部接触力/触觉、腕部传感器，保持 22 DoF） | **骨干可复用，输入层重建**<br>`input_normalizer` 与 `stem.conv (64, 98→98+M, 3)` 需扩维；5 层 TCN 残差块 + `head` 可复用 | **若 WM 不预测物体：100% 复用**<br>**若 WM 预测物体**：`state_normalizer`、`mlp.0`、`mlp.9` 均需重建（中间两层 `1024×1024` 可迁移） | **深层可复用，输入层重建**<br>`obs_normalizer` 与 `mlp.0 (512, 368→368+4M)` 需扩维；`256/128/22` 层可复用 | **输入层重建**<br>`0.weight` 扩维，后三层可复用 | **按需调整**<br>仅下肢风格 AMP 时可降维重训 | **中改**<br>扩展 schema、WM 合成观测 `compute_wm_obs` 与 ONNX 输入签名 |
| **场景 3：扩展动作维度**<br>（如换装带手腕/夹爪的 Q1 变体，DoF `22 → 22+A`） | **输入层重建**<br>`97 → 97 + 4A`（含 `q, dq, prev_a, tau`） | **输入输出层重建**<br>`rep_state +2A`, `action +A`, `pred +A` | **输入输出层重建**<br>`obs_normalizer`、`mlp.0`、`mlp.9` 均需重建 | **输入层重建**<br>`rep_state +2A` | **全部重训**<br>特征维与关节映射全变 | **重构资产与契约**<br>URDF、`Q1_CANONICAL_JOINT_NAMES`、`export.py` 全链路更新 |

---

## 7. 实现最简单 Proprioceptive Carrying Demo（任务 B/C）所需最小改动

目标：在**不重构 WM 物体动力学、不引入视觉/触觉、100% 复用预训练 WM 与 Encoder 权重结构**的前提下，最快跑通“人工挂载/放入轻负载 + 固定/预设上肢姿态行走”的纯本体演示（任务 B 单手拎物 / 任务 C 预设双臂抱轻箱）。

| 序号 | 改动文件 | 最小改动内容 | 必要性与影响 |
|---|---|---|---|
| **1** | `q1_supermimic/env/q1_velocity_env.py`<br>`q1_supermimic/algo/q1_models.py`<br>`q1_supermimic/algo/fleet_replay.py`<br>`q1_supermimic/env/task_wm_env.py`<br>`q1_supermimic/scripts/export.py` | **指令扩维 `cmd_dim: 3 → 12`**（`[vx, vy, wz]` + `arm_q_target(8)` + `arm_track_flag(1)`）：`cmd_encoder.0` 扩列零初始化，**完整保留 `Q1TaskActor.mlp (368→22)`、`Dynamics` 与 `HistoryContextEncoder` 权重形状**。 | 让同一策略既可空手自然行走（`flag=0`），也可按预设上肢目标姿态单手拎物或双臂抱物（`flag=1`）。 |
| **2** | `q1_supermimic/env/task_reward.py` | **新增可微上肢目标姿态跟踪奖励** `w_arm_track * arm_track_flag * ||qj[14:22] - arm_q_target||²`；当 `arm_track_flag=1` 时将 `r_posture` 的手臂项切为对 `arm_q_target` 的偏离，并增加躯干线加速度/滚俯仰平滑惩罚以防抱箱甩脱。 | 100% 解析可微，直接兼容 `TaskWorldModelEnv` BPTT；消除默认姿态与抱/拎姿的奖励对抗。 |
| **3** | `q1_supermimic/amp/amp_module.py`<br>`q1_supermimic/amp/amp_features.py` | **上肢 AMP 门控/屏蔽**：最简方案是在 `arm_track_flag=1` 时通过 `command_gate` 关闭 AMP，或新增下肢-only AMP 特征切片（剔除 `dof[14:22]` 与 `elbow_pos/vel[66:78]`）。 | 彻底消除 AMP 强制手臂摆动与抱/拎物锁姿的直接冲突。 |
| **4** | `q1_supermimic/env/q1_dr.py`<br>`q1_supermimic/assets/q1_asset.py` | **扩展负载 DR 与接触摩擦**：(a) 将单侧/双侧前臂负载上限从 `0.45 kg` 适度扩至目标携带质量（如 `0.0–1.2 kg`）并支持前伸力臂偏移；(b) 若在仿真中验证真实抱箱（任务 C），将 `torso_link` 与 `*_elbow_link` 的 `condim` 从 `1` 改为 `3`（并配置合适 `contype/conaffinity` 与物理箱体实体）。 | 没有 `condim=3`，仿真中任何非绑定箱体都会因零摩擦滑落；扩大负载范围可让 WM+Encoder 覆盖目标载重。 |
| **5** | `q1_supermimic/algo/q1_learners.py`<br>`q1_supermimic/algo/q1_runner.py` | **支持微调冻结开关 + 新旧任务采样混合**：增加 `freeze_wm_and_encoder` / `freeze_encoder` 选项，并在训练中以一定比例混合空手行走 (`flag=0`) 与预设姿态负载行走 (`flag=1`) 环境。 | 防止在单一携带任务微调时破坏已有全向行走与动力学辨识能力。 |

> **实机部署前置硬条件**：上线前必须先在真实 Q1 上标定 `JointStateArray.effort`（`motor_torque`）与 `Imu.linear_acceleration`（`imu_accel`）的符号、尺度与重力定义；若未完成标定，演示应基于 `--encoder.no-use-motor-torque --encoder.no-use-imu-accel`（纯 72D 本体历史 Encoder）或 Scheme B 进行。

---

## 8. 未来实现统一 Locomotion + Carrying Policy 的必要改动

面向长期目标（多台真机 Collective RL + Continual Learning，统一支持全向行走、多姿态携物、主动调臂稳物及未来 loco-manipulation）：

1. **双层/多速率 Replay 与 Continual Learning 基础设施（核心基建）**：
   - 将单一 `256` 步 FIFO 环缓冲升级为 **Online Ring + Persistent Reservoir / Offline Shard Mixer**（支持按 `task_id`、`robot_id`、`state_provenance`、`model_version` 分层混采），彻底解决 WM 与策略的灾难性遗忘。
   - 新增**异步变长轨迹入库 API**（解耦 `batch_size == num_envs` 的同步仿真假设），并激活 `state_provenance`（`SIM_GT / REAL_MOCAP / REAL_EST`）在 WM 监督损失中的掩码与权重路由。
   - 解耦 `Q1WorldModelLearner` 中 `Dynamics` 与 `HistoryContextEncoder` 的优化器，提供独立冻结/差异学习率及防遗忘正则（如旧任务回放 + 特征/动作蒸馏）。
2. **解耦“慢变物理辨识”与“快变任务/接触状态”的双通道架构**：
   - **慢通道（`z_dyn`）**：保留 64 帧因果 TCN 辨识机器人本体差异与准静态负载/摩擦，但将 V2a `L_inv` 改为**事件/接触边界感知**（跨越抓取/放下/突变冲击时自动屏蔽一致性惩罚），避免抑制局内负载变化适应。
   - **快通道（50 Hz 级）**：面向主动稳箱（任务 D），不能依赖 24 步（`0.48 s`）Sample-and-Hold；需在 Actor 50 Hz 短历史中纳入标定后的 **`motor_torque(22)` / 腕部力矩 / 触觉 / 物体估计状态**，使手臂能以 20–60 ms 延迟响应滑移与冲击。
3. **模块化任务条件化策略与解耦风格先验**：
   - 引入 `task_id` + 统一指令协议（支持 `[vx, vy, wz]`、上肢关节/末端 SE(3) 目标、阻抗/夹持力目标），利用 `cmd_encoder` 或多头 `MultiEncoderAE` 架构共享底层平衡与步态表征。
   - 将 AMP 拆分为**下肢步态风格 AMP（与上肢任务解耦）**，使任意上肢操作都能自然保留双足类人步态而不互相打架。
4. **面向主动 Loco-Manipulation（任务 D/E）的 WM 与算法范式演进**：
   - **物体状态扩展**：在 `StateRepresentation` / `Dynamics` 中引入可选物体动力学分支（预测物体相对位姿、速度与接触/滑移概率），或对涉及强不连续接触的任务采用 **Model-Based 底层运控 + Model-Free/特权教师-学生（如 PPO/DAgger on GPU sim）协同训练**，规避纯 BPTT 在非光滑接触跳变上的梯度病态与 Reward Hacking。
   - **感知与终止适配**：任务 E 必须接入外部感知（视觉/深度/物体位姿估计）并放开 `min_base_height=0.25 m` 下蹲终止限制；若用于通用抓取，硬件侧需评估为 Q1 增加腕部自由度或专用末端夹持装置。

---

## 9. 当前是否存在值得提前修复的架构限制？

以下 **5 项限制**属于当前基础设施中**成本低、无侵入（或低侵入）、且若不尽早规避会导致后续数据/模型返工**的结构隐患，建议在进入下一轮大规模训练或真机采集前优先处理：

1. **Replay 仅 256 步 FIFO 环且无离线持久化蓄水池（最高优先级）**：
   - **现状证据**：`replay_latest.pt` 仅存最后 `5.12 s` 数据（`model_version ∈ [11745, 12000]`），且 `checkpoint.py:147` 绑定了固定 `num_envs=4096` 与 `buffer_size=256`，更换并发数即无法恢复。实测已引发 `fleet_a_12k` WM 对旧步态的明显遗忘。
   - **为何提前修**：后续多任务与真机持续学习若没有新旧混采，每次加新任务（如拎物/抱箱）都会迅速洗掉纯行走动力学记忆。
2. **Replay 未记录“实际执行动作”与 `task_id`（高优先级，真机入库前必锁契约）**：
   - **现状证据**：`fleet_replay.py:26-61` 缺 `task_id` 字段；`q1_runner.py:401` 写入的是策略+噪声输出而非下游安全/锁姿覆盖后的实际 `q_target`。
   - **为何提前修**：真机数据采集成本极高，若首轮真机日志缺少 `task_id` 或记录了被安全层覆写前的动作，采集到的真实轨迹将无法直接用于统一多任务 WM 训练。
3. **`Dynamics` 与 `HistoryContextEncoder` 共享优化器、无法独立冻结（中高优先级）**：
   - **现状证据**：`q1_learners.py:120-124` 将两者合并传入 `build_optimizers([dynamics, history_encoder])`，无法通过配置只冻 WM 微调 Actor 或只冻 Encoder 微调 WM。
   - **为何提前修**：向新任务迁移时，往往需要先冻结已验证的 WM/Encoder 做策略探索或仅微调某一模块，解耦优化器工程改动极小但收益很大。
4. **V2a `L_inv` 的“整回合静态物理”隐含假设（中优先级）**：
   - **现状证据**：`fleet_replay.py:236-297` 对同 episode 任意相距 `64–128` 步的窗口强制 `z_t ≈ z_{t-Δ}`。
   - **为何提前修**：一旦引入局内负载变化（抓/放物体、水瓶晃动），未加事件边界门控的 `L_inv` 会直接损害瞬态负载辨识；提前支持 `dynamics_regime_id` 或事件断点标记即可避免冲突。
5. **Q1 仿真资产上肢/躯干默认 `condim=1` 无摩擦 + 真机 `motor_torque / imu_accel` 未标定（中优先级）**：
   - **现状证据**：`q1_asset.py:255-258` 上肢/躯干 `condim=1`；`docs/HISTORY_CONTEXT_ENCODER_AUDIT.md:19-22` 标记两个新增传感器 `UNVERIFIED`。
   - **为何提前修**：前者会在任何抱物仿真启动时制造“物理假失败”；后者若不尽早实机标定，所有依赖 `97D` Encoder 的后续模型都面临 Sim-to-Real 通道错配风险。

---

## 10. 最终明确结论：结构性差距总评

> **问题**：我们现在训练的 locomotion WM、Context Encoder 和 Actor，距离**纯本体感知的单手拎物**、**双手抱箱子行走**，以及**主动 loco-manipulation**，分别还有多少结构性差距？

1. **距离“纯本体感知的单手拎物行走”（任务 B）— 差距较小（`EXTEND` 级，工程增量明确，无需推翻核心架构）**：
   - **已具备**：全身 22-DoF WM 与 64×97 因果 Encoder 已具备表征单侧手臂负载与全身耦合的完整通道，现有 `Dynamics (2.23M)` 与 `HistoryContextEncoder (108k)` 权重结构可 100% 保留，`Actor` 主干 MLP 也可复用。
   - **结构性差距**：仅缺 4 块明确增量——(1) 上肢目标姿态/锁姿指令（`cmd_dim` 扩展）；(2) 可微上肢姿态跟踪奖励；(3) AMP 上肢特征屏蔽（解除空手摆臂强约束）；(4) 更大范围非对称/悬吊手臂负载数据 + 新旧经验混采与真机力矩/IMU 标定。
2. **距离“纯本体感知的双手抱箱子行走”（任务 C，预设双臂姿态）— 差距中等（`EXTEND` 级，但存在固有的“开环不感知掉箱”上限）**：
   - **在单手拎物 4 项增量基础上，额外存在 2 项结构差距**：(1) 仿真环境中尚无自由刚体箱子，且 Q1 上肢/躯干碰撞被设为无摩擦 `condim=1` 与无自碰撞 `contype=0`；(2) **最核心的能力边界**——现有 WM 仅预测机器人 54D 状态、不预测箱子位姿或滑移，因此在 BPTT 想象中模型不知道“多大的躯干加速度或倾角会把箱子晃掉”，只能通过保守的预设夹姿与显式躯干加速度/倾角惩罚间接保稳，适用于轻量、高摩擦、形态规整箱体的稳态搬运。
3. **距离“主动调臂稳箱与自主抱起/搬运/放置”（任务 D & E，主动 Loco-Manipulation）— 存在本质性架构与物理差距（`REDESIGN` 级）**：
   - **World Model 缺物体与接触动力学**：没有物体状态与接触/滑移建模，纯机器人 WM 上的 BPTT 无法产生任何“主动调臂防掉箱”的有效策略梯度；
   - **时间带宽与稳态假设不匹配**：Encoder 的 24 步（`0.48 s`）Sample-and-Hold 刷新 + V2a `1.28–2.56 s` 时序不变正则 + 想象期固定 `z_dyn`，无法支撑 50–200 ms 量级的主动抗滑移反馈与瞬态接触模式切换；
   - **观测与硬件物理瓶颈**：纯本体感知既无法观测慢速箱体微滑移（任务 D），也无法在接触前定位箱体与放置目标（任务 E）；同时 Q1 本体仅 4-DoF 手臂（无手腕、无夹爪），且当前 Continual Learning 缺乏持久历史回放池与异步多机数据管道。

**总结判断**：当前 Fleet V2 架构是**非常扎实的多动力学全身 Locomotion 与轻载携行（任务 A/B/C）底座**，通过低侵入扩展即可平滑演进至“统一行走 + 预设姿态携物”；但要跨入真正意义上的**主动稳物与自主 loco-manipulation（任务 D/E）**，必须在 WM 物体/接触建模、高频力/触觉/外部感知接入、多速率反馈架构以及 Continual Learning 回放基建上做实质性架构升级。
