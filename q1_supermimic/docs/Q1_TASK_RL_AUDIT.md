# Q1 SuperMimic Task RL 架构与验证审计报告（P0–P3）

> 适用仓库：`/root/autodl-tmp/supermimic_ws/q1_supermimic`（独立扩展包，未修改上游 `supermimic` @ `5fb92297` 与 `mjlab_research` @ `379c55e8`，原 Q1 URDF SHA256 `3f86d37f81d30c2b74ca3465c683fbdb4fa3b093df771924dbfcdbb3dff2e3ac` 只读完整）

---

## 1. 总体架构与 Motion Tracking 解耦核查（P0–P1）

本项目采用**方案 A（无 Motion Tracking 依赖的 Model-Based Task RL + 可选 AMP 先验）**，完整保留原版 SuperMimic 的 `GenCoordRepresentation`、`Dynamics`、可微积分、`ReplayBuffer`、BPTT Actor-Critic 与 `CapturedUpdate` CUDA Graph 核心，彻底解除以下训练依赖：
- 零 `MotionLoader` / `MotionCommand` / `motion_time` / `motion_anchor` / `ReturnSampler` / `latent BC`（`ReplayBuffer` schema 中无 `motion_time`，亦无过时 `amp_reward`）。
- 零 PPO checkpoint、零 PPO teacher、零行为克隆。

| 模块 | 文件路径 | 职责与维度契约 |
|---|---|---|
| Q1 资产构建 | [q1_asset.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/assets/q1_asset.py) | 只读加载 `q1_box_footcoll.urdf`，内存剔除 6 个退化 `<box size="0 0 0"/>`，22 DoF 规范顺序，`IdealPdActuatorCfg`、armature `0.004`、跨腿碰撞掩码 `(1,1)/(2,5)/(4,3)/(0,1)`、`init_pos_z=0.425 m` |
| 上下文接口 | [context_provider.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/context_provider.py) | 抽象 `ContextProvider` + `NominalConstantContextProvider(dim=1)`，预留后续多机持续学习 `HistoryContextEncoder` 替换口；**Actor 永不接收特权动力学参数** |
| 真实任务环境 | [q1_velocity_env.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/env/q1_velocity_env.py) | 200 Hz 物理 / 50 Hz 策略（`decimation=4`），`Q1VelocityEnv` 构造时强制 `reset()`，支持全向速度指令 `vx∈[-0.6,1.0], vy∈[-0.5,0.5], wz∈[-0.8,0.8]`（含 15% 站立 + 30% 单轴纯指令） |
| 想象环境 | [task_wm_env.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/env/task_wm_env.py) | `TaskWorldModelEnv` + `sample_task_start`，与真实环境共用同一套 FK、任务奖励函数与内部步态相位推进（默认不向 Actor/Critic 观测注入外部 2D clock） |
| Actor / Critic | [q1_models.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_models.py) | `Q1TaskActor`: `(B,H=4,72)` + `cmd(3)`（经 64 维 `cmd_encoder` 嵌入）→ `8·tanh(raw/8)` (22D)；`Critic`: `[rep(54), cmd(3), ctx(1)] = 58 → 1` |
| 学习器与 Runner | [q1_learners.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_learners.py), [q1_runner.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_runner.py) | `Q1WorldModelLearner`（监控 6 通道独立 RMSE）+ `Q1ActorCriticLearner`（BPTT + GAE Critic + 单 batch CUDA Graph 捕获） |
| 持久化 | [checkpoint.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/checkpoint.py) | 全量保存/恢复 WM、ContextProvider、Actor、Critic、AMP、全部优化器状态、Normalizer、训练计数与 `ReplayBuffer`（恢复时自动将断点前槽位标记 `truncated=True` 防止跨断点拼接） |

### GenCoord 维度核对
- `full_state_dim = 57`：`[root_pos(3), root_quat(4), qj(22), root_lin_vel_w(3), root_ang_vel_w(3), vj(22)]`
- `rep_state_dim = 54`：`[z(1), g_b(3), v_b(3), w_b(3), qj(22), vj(22)]`
- `prediction_dim = 28`：`[a_lin(3), a_ang(3), a_joint(22)]`（经可微积分更新 `rep_state` 与 `aux_state`）
- `proprio_obs_dim = 72/frame`：`[projected_gravity(3), base_ang_vel(3), qj - q_default(22), vj(22), last_action(22)]`

---

## 2. Action Scale、裁剪与真机关节目标语义审计（P1）

对照原 Q1 运控工程（`Humanoid-Goalkeeper-finetune`）核对如下：
- **关节目标语义**：`q_target = q_default + action_scale * action`，其中 `action_scale = 0.25 rad`（见 [q1_asset.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/assets/q1_asset.py) 与 [q1_velocity_env.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/env/q1_velocity_env.py#L323-L335)）。
- **动作裁剪与可微边界**：Actor 输出经光滑有界激活 `action = 8.0 * tanh(raw / 8.0)`（对应最大偏移 `±2.0 rad`，覆盖 Q1 所有关节可达范围且 BPTT 边界不出现硬截断零梯度）；环境入口再施加安全 `clamp(-8.0, 8.0)`。
- **PD 增益与力矩限幅**：严格保留原 Q1 标称参数（髋/膝/腰 `Kp=30, Kd=1.5, τ=36 N·m`；踝 `Kp=20, Kd=1.0, τ=22 N·m`；手臂 `Kp=30, Kd=1.5, τ=22 N·m`；统一 `armature=0.004`）。
- **纯本体感知部署接口**：默认 Actor 仅接收 4 帧本体感知历史 `(288,)` 与 3 维速度指令 `(3,)`，无需任何外部时钟或特权传感器输入。

---

## 3. 可微 Task Reward 与 Termination 审计（P2）

实现于单一数据源 [task_reward.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/env/task_reward.py)，真实环境与 `TaskWorldModelEnv` 调用**同一函数、同一坐标系（root body frame + world FK）、同一时间索引（用步后状态对步前指令与动作评分）、单次 `dt=0.02 s` 缩放**。

### 3.1 奖励分类与精确公式（每秒速率，最终统一乘 `dt=0.02`）

| 类别 | 奖励项 | 公式与权重 | 状态来源 |
|---|---|---|---|
| **WM 预测状态精确可微计算** | 线速度跟踪 | `4.0·(0.5·exp(-e²/0.50²) + 0.5·exp(-e²/0.25²)) - 3.5·||v_xy - cmd_xy||² - 2.0·(v_y - cmd_y)²` | `rep_state` (`v_b`) |
| | 角速度跟踪 | `2.5·(0.5·exp(-e²/0.50²) + 0.5·exp(-e²/0.15²)) - 2.0·(ω_z - cmd_ωz)²` | `rep_state` (`w_b`) |
| | 姿态水平罚 | `-3.0·||g_xy||²`（直立时为 0，消除站立白嫖高基线） | `rep_state` (`g_b`) |
| | 存活项 | `+0.15` | 常量 |
| | 基座高度 / 竖直速度 / 横滚俯仰 | `-5.0·(z-0.41)²` / `-3.0·v_z²` / `-0.25·||ω_xy||²`（强反蹦哒） | `rep_state` |
| | 动作平滑 / 关节限位 / 姿态正则 / 关节速度 | `-0.20·||a-a_prev||²` / `-5.0·Σviol` / `-0.15·Σw_i(q_i-q_def,i)²` / `-2.0e-4·||vq||²` | `action`, `rep_state` |
| **WM + 可微 FK 精确计算** | 相位交替摆动抬腿（温和引导） | `0.5·is_moving·[sin⁺·tanh(z_L⁺/0.050)·g_ov(z_L)·st(z_R) + sin⁻·tanh(z_R⁺/0.050)·g_ov(z_R)·st(z_L)]`（1.25 Hz，静止处值为 0，仅打破对称、不诱发蹦哒） | `aux_state` + `rep_state` → `ForwardKinematics` |
| | 静止双脚着地 | `1.0·(1-is_moving)·mean(exp(-(z_sole/0.025)²-(v_xy/0.15)²))` | `ForwardKinematics` |
| | 足间距 / 脚掌水平 / 脚尖朝向 | `-15.0·([0.14-d_xy]⁺² + [0.12-(y_L-y_R)]⁺²)` / `-1.0·Σ||g_foot,xy||²` / `-0.3·Σ([1-x_foot,h]⁺ + y_foot,h²)` | `ForwardKinematics` |
| **软接触替代（原接触力依赖项）** | 足底软接触防滑 | `-0.5·Σ sigmoid((0.018-z_sole)/0.006)·v_xy²`（用可微高度软接触替代不可微地面法向力，避免 WM 额外预测接触力） | `ForwardKinematics` |

> 说明：传统 PPO 依赖的离散 `contact_force` / `feet_air_time` 无法从 GenCoord 54 维状态直接解析求导；本设计用可微 FK 足底高度软接触 + 相位同步交替抬腿替代，保证真实环境与想象完全一致且梯度光滑。

### 3.2 Termination 与 `V_max` 校准
- **真实环境硬终止**：`z < 0.25 m` 或 `projected_gravity_b[2] > -0.50`（倾角 > 60°）。
- **想象软终止**：`p_term = sigmoid(max((0.25 - z)/0.05, (g_z + 0.50)/0.15) / 0.25)`；实测健康站姿 `p_term = 2.76e-6`，两阈值边界处精确为 `0.500`。
- **解析 `V_max` 校准**（非照搬 Motion Tracking）：
  - 无 AMP（v3 标准配置）：`max_positive_rate = 4.0 + 2.5 + 0.15 + max(0.5, 1.0) = 7.65 /s` → `max_step_reward = 0.153` → `V_max = 0.153 / (1 - 0.99) = 15.30`。
  - 开启 AMP（v3，`reward_scale = 5.0`）：`max_step_reward = 0.153 + 0.100 = 0.253` → `V_max = 25.30`。

---

## 4. 无 AMP 全链路验证证据（P3）

验证脚本：[verify_p3_p4.py](file:///root/autodl-tmp/supermimic_ws/env_runtime/scripts/verify_p3_p4.py)，完整输出：[p3_p4_verification.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/verify_p3_p4/p3_p4_verification.json)。

| 验证项目 | 实测结果 | 结论 |
|---|---|---|
| 真实环境 vs WM 任务奖励一致性 | `max_diff = 3.73e-9`（float32 机器精度） | PASS |
| 真实 Proprio vs WM 合成 Proprio 一致性 | `max_diff = 0.0` | PASS |
| 6 迭代 WM 多步预测 loss 下降 | `3.662 → 1.668 → 1.023 → 0.706 → 0.518 → 0.378` | PASS |
| 独立通道 RMSE 监控（it 1 → it 6） | `qj: 0.1108→0.0617 rad`, `v: 0.9899→0.2531 m/s`, `h: 0.0486→0.0099 m` | PASS |
| BPTT 梯度回传 Actor（WM 严格冻结） | `actor_grad_norm = 2.7011`, `dW_dyn_pol = 0.0`（全 6 iter）, `dyn_requires_grad = False` | PASS |
| Critic 训练与 return 界限 | `Cri loss: 18.18 → 0.27`, 全程 `cri_ret_max <= V_max (15.30)` | PASS |
| CUDA Graph 捕获与回放 | iter 4 起 `wm_graph = True, pol_graph = True`，后续 3000 iter 零崩溃 | PASS |
| Checkpoint + Replay 持久化与推理一致性 | `ckpt_inf_diff = 0.0`；正式 3000 iter checkpoint (`23.26 MiB`) + Replay (`714.0 MiB`) 恢复后计数与续跑 loss 连续一致 | PASS |
