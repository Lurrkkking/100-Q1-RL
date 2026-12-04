# Q1 SuperMimic Fleet-ready History-conditioned World Model V1 架构报告

> 工作区：`/root/autodl-tmp/supermimic_ws/q1_supermimic`（上游 `supermimic @ 5fb92297` 与 `mjlab_research @ 379c55e8` 严格只读未修改；原有 nominal v1/v2/v3 checkpoint 与结果完整保留，未覆盖）。

---

## 1. 总体方案（方案 A：共享 Dynamics Context，全链路 100% Phase-free）

Fleet V1 将原版 SuperMimic 依赖仿真特权动力学参数（`SimContext`：`foot_friction / base_com / encoder_bias`）的机制，替换为完全基于可部署本体感知历史自监督学习的 **Causal TCN `HistoryContextEncoder`**，并向 World Model、Actor 与 Critic 共享连续 16 维动力学潜变量 `z_dyn`。

全链路严格 **Phase-free**：Actor、Critic、Task Reward、Replay Schema 与 ONNX 部署接口均**不依赖任何 Gait Clock**（`use_phase_clock_obs=False`, `use_gait_phase_reward=False`, `w_foot_swing_clearance=0.0`）。

```mermaid
flowchart LR
    H["64x97 Causal Sensor History\n+ valid_mask (50 Hz)"] --> ENC["Causal TCN Encoder\n(108K params, RF=65)\n_CudaGraphNormalization(97)"]
    ENC -->|"z_dyn (16D)\nSample-and-Hold @ 24 steps"| DYN["SuperMimic Dynamics MLP\n54 + 22 + 16 = 92D -> 28D\n+ Differentiable Integration"]
    ENC -->|"z_dyn (16D, detached in BPTT)"| ACT["Q1TaskActor\n4x72(288) + cmd(3->64) + z_dyn(16)\nLogical 307D -> 22D"]
    ENC -->|"z_dyn (16D)"| CRI["Q1 Critic\n54 + 3 + 16 = 73D -> 1"]
    DYN -->|"8-step WM Loss\n(incl. explicit v_b, w_b)"| UPD_WM["Joint WM+Encoder Update\n(CapturedUpdate CUDA Graph)"]
    DYN -->|"24-step Frozen Imagination\nTask + Mirrored LSGAN-AMP"| UPD_POL["Actor-Critic BPTT Update\n(Encoder/WM/AMP Frozen)"]
```

---

## 2. 核心模块与维度契约（P0–P2）

| 模块 | 实现文件 | 输入维度契约 | 输出维度 | 关键设计 |
|---|---|---|---|---|
| **HistoryContextEncoder** | [history_encoder.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/history_encoder.py) | `enc_history [B, 64, 97]` + `valid_mask [B, 64]` | `z_dyn [B, 16]` | 因果左填充 Conv1d + 逐时间步 `_ChannelLayerNorm` + 5 残差膨胀块 `d=(1,2,4,8,16)`；感受野 **65 帧**；`4*tanh(raw/4)` 软边界；`108,176` 参数 |
| **Dynamics (WM)** | 复用上游 `supermimic.models.Dynamics` | `rep_state(54) + action(22) + z_dyn(16) = 92D` | `28D` 广义加速度增量 | 完整保留 54D `GenCoordRepresentation`、7D `aux_state` 与半隐式可微积分 |
| **Q1TaskActor** | [q1_models.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_models.py) | `history(4×72=288) + cmd(3→64) + z_dyn(16)`（逻辑 **307D**） | `action(22D)` | `8.0 * tanh(raw / 8.0)`；永不输入 `v_b`、`height`、DR 参数、动捕数据或 Clock |
| **Q1 Critic** | [q1_models.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_models.py) | `rep_state(54) + cmd(3) + z_dyn(16) = 73D` | `V(s)` (`1D`) | 独立 GAE Value Learning；`V_max = 25.30`（开 AMP） |
| **AMP Module** | [amp_module.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/amp/amp_module.py) | 78D×2 = `156D` 转移对 | 在线光滑 `r_amp` | 3→6 段精确 XZ 镜像 924 pairs、LSGAN `(128,64)`、`scale=5.0`、光滑指令门控 |
| **TaskWorldModelEnv** | [task_wm_env.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/env/task_wm_env.py) | Replay 起点 + 固定 24 步 `z_dyn` | 可微 24 步想象轨迹 | 单次 FK 同时驱动 Phase-free Task Reward 与在线 AMP；固定 `z_dyn` 不预测 imagined torque/IMU |
| **FleetReplayBuffer** | [fleet_replay.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/fleet_replay.py) | 连续 per-step 存储（无 64 帧冗余拷贝） | 动态构造 64 帧历史 + 8 步展开 | 跨 `terminated / truncated / episode_id / robot_id / timestamp` 严格隔离；4096×256 仅占 ~0.87 GiB |
| **Q1DomainRandomizer** | [q1_dr.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/env/q1_dr.py) | 5 因素物理一致 Moderate DR | 仅离线诊断元数据 | 平行轴定理精确合成质量/质心/3D 惯量 + `sim.recompute_constants` |

### 基准配置开关（无 Encoder 基线恢复）
- 开启 Fleet V1：`--encoder.enabled --env.dr.enabled --amp.enabled`
- 公平无 Encoder DR 对照：`--encoder.no-enabled --env.dr.enabled --amp.enabled`（自动切换回 `NominalConstantContextProvider(1D)` 与 2 输入 Actor）
- 历史 v1/v2/v3 checkpoint 由 `load_models_for_eval` 自动兼容加载，无需手动传参。

---

## 3. 显式速度监督与梯度隔离机制（P3）

### 3.1 WM 多步预测 Loss 核查与扩展（P3.3）
- 核查上游 `GenCoordRepresentation.loss_blocks`（`supermimic/representations.py:553`）确认：**原版仅显式监督 `root_pos`、`root_ori`、`joint_pos`、`joint_vel`，未显式监督 `base_lin_vel (v_b)` 与 `base_ang_vel (w_b)`**。
- 在 `Q1WorldModelLearnerCfg`（[q1_learners.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_learners.py)）中保留原 4 项 Bryson 权重，新增显式速度监督项：

| 通道组 | 维度 | `nominal_error` | Bryson 权重 $1/\sigma^2$ | 依据说明 |
|---|---:|---:|---:|---|
| `root_pos` | 3 | `0.01 m` | `10,000.0` | 原版 SuperMimic 配置 |
| `root_ori` | 9 | `0.02 rad` | `2,500.0` | 原版 SuperMimic 配置（$\sqrt{0.5}\Delta R$） |
| `joint_pos` | 22 | `0.10 rad` | `100.0` | 原版 SuperMimic 配置 |
| `joint_vel` | 22 | `3.14 rad/s` | `0.1014` | 原版 SuperMimic 配置 |
| **`lin_vel` (`v_b`，新增)** | **3** | **`0.25 m/s`** | **`16.0`** | 直接提供摩擦打滑与负载惯量引起的速度级动力学梯度，与 `root_pos` 量级平衡 |
| **`ang_vel` (`w_b`，新增)** | **3** | **`0.50 rad/s`** | **`4.0`** | 直接监督躯干/四肢偏心负载引起的角加速度差异 |

### 3.2 严格梯度隔离与单 Batch CUDA Graph
- **WM 阶段**：从 Replay 动态采样预测起点 $t_0$ 及之前 64 帧历史（`≤ t_0`）+ 后续 8 步动作与真实状态，TCN 生成 `z_dyn` 后在 8 步开环展开中固定，多步预测 Loss **同时且仅**更新 `HistoryContextEncoder` 与 `Dynamics`（不加任何 KL/对比/特权回归损失）。
- **Policy BPTT 阶段**：严格 `eval()` + `requires_grad_(False)` 冻结 `HistoryContextEncoder`、`Dynamics`、`GenCoordRepresentation` 与 `AMP Discriminator`；在 `torch.no_grad()` 下用**当前最新 Encoder** 重新从原始历史计算 `z_dyn.detach()`（绝不使用过时 Replay latent），在 24 步想象中保持固定。实测梯度审计见 [HISTORY_CONTEXT_ENCODER_AUDIT.md](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/docs/HISTORY_CONTEXT_ENCODER_AUDIT.md)。
- **CUDA Graph**：`Q1WorldModelLearner` 与 `Q1ActorCriticLearner` 均采用单 batch `CapturedUpdate`，将 4096 envs + 64 帧历史峰值显存控制在 **`3,711 MiB`**。

---

## 4. Context Sample-and-Hold 时序与双 ONNX 部署规范（P4 & P10）

### 4.1 50 Hz 控制 + 24 步（0.48 s）Sample-and-Hold 机制
- **控制频率**：Actor 运行于 **50 Hz**（`dt = 0.02 s`），持续维护 4 帧 `72D` 本体感知历史与 64 帧 `97D` Encoder 历史环缓冲。
- **刷新间隔**：默认 `context_update_interval_steps = 24`（`0.48 s`，可配置），在 `step % 24 == 0` 或 episode reset 后立即运行 TCN 刷新 `z_dyn`，其余 23 步保持 `z_dyn` 不变（Sample-and-Hold）。
- **冷启动（Cold Start）**：reset 后第 0 步，64 帧历史用当前首帧 clamp 填充，`enc_valid_mask = [0×63, 1]`；随着控制步推进逐步左移填入真实帧并置位 `valid_mask = 1`，第 63 步后满窗有效。
- **Anchor 优先想象采样**：真实交互记录 `context_refresh_anchor = True`；BPTT 想象默认以 `policy_anchor_sample_prob = 0.85` 优先从真实刷新锚点出发，对齐训练与部署的 24 步固定 latent 窗口。
- **建模假设边界**：固定 24 步 `z_dyn` 面向慢变动力学与固定负载假设；对于剧烈瞬态外部冲击或高速动态抓放负载，未来需缩短刷新间隔或引入递推/EMA 更新。

### 4.2 双 ONNX 部署接口（[export.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/scripts/export.py)）
1. **Encoder ONNX**（`q1_fleet_v1_encoder.onnx`, `455.9 KiB`, PyTorch 一致性误差 `0.00e+00`）：
   - 输入：`enc_history [1, 64, 97]`（`float32`，最旧→最新，已含内置通道归一化与通道开关）、`enc_valid_mask [1, 64]`（`float32`，0/1 有效帧掩码）
   - 输出：`z_dyn [1, 16]`（`float32`）
   - 调用频率：每 24 步（`2.08 Hz`）及 reset 首步调用一次。
2. **Actor ONNX**（`q1_fleet_v1_actor.onnx`, `1,406.1 KiB`, PyTorch 一致性误差 `0.00e+00`）：
   - 输入：`obs_history_flat [1, 288]`（4×72 展开）、`command [1, 3]`（`[vx, vy, wz]`）、`z_dyn [1, 16]`（缓存的 Sample-and-Hold latent）
   - 输出：`actions [1, 22]`（`q_target = q_default + 0.25 * actions`，关节序为规范 22-DoF 序，已写入 ONNX metadata）
   - 调用频率：50 Hz。
