# Fleet V3 Architecture: Slow–Fast Context Differentiable World Model

> 基于 Q1 22-DoF SuperMimic-style Fleet RL 框架（控制基线：`q1_fleet_v2a_walkamp_upright_10000`，commit `e4b561a`），在不改动环境、URDF/MJCF、DR 分布、奖励、终止、AMP 与训练预算的前提下，完成 Slow–Fast Context 与联合递归 Latent Dynamics 的完整架构升级。

---

## 1. 控制变量与架构边界

本轮 Fleet V3 严格锁定以下变量与匹配基线 `q1_fleet_v2a_walkamp_upright_10000` 一致：

| 控制变量 | 配置值（与 V2a 10k Scratch 基线 100% 一致） |
|---|---|
| 仿真与物理步长 | MuJoCo Warp / `Q1VelocityEnv`，`num_envs=4096`，`physics_dt=0.005s (200 Hz)`，`decimation=4 (50 Hz, step_dt=0.02s)` |
| 机器人模型与 PD | Q1 22-DoF Canonical URDF/MJCF，`use_ideal_pd=True`，`action_scale=0.25`，`action_bound=8.0` |
| 领域随机化（DR） | 物理一致 Moderate DR（`nominal 20% / single-factor 40% / multi-factor 40%`），5 因子（摩擦/基座 CoM/躯干负载/左右臂负载/左右腿负载），`randomize_on_reset=False`；**严禁新增弹力带、液体晃动、动态外力或动态负载** |
| 观测与动作契约 | Actor 4 帧本体感知 `[4, 72]` + 指令 `[3]`；Encoder 单帧 97D（72D proprio + 22D motor_torque + 3D imu_accel）；动作 22D |
| 奖励与终止 | `Q1TaskRewardCfg` 全量参数与 HEAD 及 `q1_fleet_v2a_walkamp_upright_10000/config.json` 逐字一致 |
| AMP 设置 | Walk-only + Stand 参考集（`standv2_final_amp_q1.pt`, `walk_ref_motion_final_amp_q1.pt`），`mirror_augment=True`，`reward_scale=5.0`，`command_gating=True` |
| 物理 WM 目标与积分 | `GenCoordRepresentation`：`57D full -> 54D rep -> 28D pred` 解析积分 + 显式 base lin/ang vel 监督，8-step WM rollout，24-step BPTT |
| 初始化与训练预算 | **全部网络从 Scratch 初始化**（`resume_from=None`, `reinit_actor_on_resume=False`），`max_iterations=10000`，`replay_ratio=24.0`，`seed=42`，独立落盘目录 `env_runtime/runs/fleet_v3/` |

---

## 2. 完整网络结构与 Tensor Dimensions

### 2.1 模块维度与参数量总览

| 模块 | 类 / 文件 | 输入 Tensor 形状 | 主干结构 | 输出 Tensor 形状 | 参数量 | 刷新 / 运行位置 |
|---|---|---|---|---|---|---|
| **Slow Encoder** | `HistoryContextEncoder` ([history_encoder.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/history_encoder.py)) | `enc_history [B, 64, 97]`<br>`enc_valid_mask [B, 64]` | `_CudaGraphNormalization(97)` + mask + valid channel (`98D`) → Stem `_CausalConv1d(98→64, k=3)` → 5× `_CausalResBlock(c=64, k=3, d=1,2,4,8,16)` (`RF=65 ≥ 64`) → `LN(64)→Linear(64,64)→SiLU→Linear(64,16)` → `4·tanh(·/4)` | `z_slow [B, 16]` | `108,176` | **24-step Sample-and-Hold**（~2.08 Hz，reset 时强制刷新）；真机部署 |
| **Fast Encoder** | `FastContextEncoder` ([history_encoder.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/history_encoder.py)) | `fast_enc_history [B, 16, 97]`<br>`fast_enc_valid_mask [B, 16]` | `_CudaGraphNormalization(97)` + mask + valid channel (`98D`) → Stem `_CausalConv1d(98→48, k=3)` → 3× `_CausalResBlock(c=48, k=3, d=1,2,4)` (`RF=17 ≥ 16`) → `LN(48)→Linear(48,48)→SiLU→Linear(48,8)` → `LayerNorm(8, affine=False)` | `z_fast [B, 8]` | `45,608` | **每步刷新（50 Hz, interval=1）**；真机部署 |
| **Combined Context** | `concat(z_slow, z_fast)` | `z_slow [B, 16]`, `z_fast [B, 8]` | 通道拼接 | `z_ctx [B, 24]` | — | 50 Hz 组合送入 Actor / Dynamics / Critic |
| **Physical Dynamics** | `Dynamics` ([models.py](file:///root/autodl-tmp/supermimic_ws/supermimic/src/supermimic/models.py)) | `rep_state [B, 54]`<br>`action [B, 22]`<br>`z_slow [B, 16]`, `z_fast [B, 8]`<br>（共 **100D**） | `state_normalizer(54)` + `action_normalizer(proc(a):22)` + `z_ctx(24)` → `MLP(100→1024→1024→1024→28)` + 解析 `apply_prediction` | `pred [B, 28]` →<br>`next_aux [B, 7]`, `next_rep [B, 54]` | `2,237,468` | 仅训练（WM + BPTT 想象） |
| **Fast Latent Dynamics** | `FastLatentDynamics` ([q1_models.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_models.py)) | 同物理步输入：<br>`rep_state [B, 54]`<br>`action [B, 22]`<br>`z_slow [B, 16]`, `z_fast [B, 8]`<br>（共 **100D**） | `state_normalizer(54)` + `action_normalizer(proc(a):22)` + `z_slow(16)` + `z_fast(8)` → `MLP(100→128→128→8)`（`LN+GELU`）→ `LayerNorm(8, affine=False)` | `next_z_fast [B, 8]` | `30,984` | 仅训练（WM 8-step + BPTT 24-step 想象），**不部署到真机** |
| **Actor (Scheme A)** | `Q1TaskActor` ([q1_models.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_models.py)) | `history [B, 4, 72]` (288D)<br>`command [B, 3]` → `cmd_emb [B, 64]`<br>`context [B, 24]` (`z_slow 16 + z_fast 8`)<br>（MLP 输入共 **376D**） | `obs_normalizer(72)` + `cmd_encoder(3→64)` → `MLP(376→512→256→128→22)` → `8·tanh(·/8)` | `action [B, 22]` | `362,134` | 50 Hz 真机部署 + BPTT 训练 |
| **Critic** | `build_q1_critic` ([q1_models.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_models.py)) | `rep_state [B, 54]`<br>`command [B, 3]`<br>`z_slow [B, 16]`, `z_fast [B, 8]`<br>（共 **81D**） | `MLP(81→512→256→128→1)`（`LN+GELU`） | `value [B, 1]` | `208,129` | 仅训练（GAE + 想象末端 bootstrap） |

### 2.2 统一潜空间归一化与有界化设计

- **输入端**：Slow Encoder 与 Fast Encoder 均使用独立的 `_CudaGraphNormalization(97)`（实时从真实 97D 传感帧原地更新 mean/var/std，CUDA Graph 安全），且对 `valid_mask=False` 的冷启动填充帧在归一化后严格置零，同时拼接 1D 显式有效性通道（`97+1=98D`）。
- **输出端**：
  - Slow Encoder 完整沿用 V2a 平滑软界 `4.0 * tanh(raw / 4.0)`（区间 `(-4, 4)`）；
  - Fast Encoder 与 Fast Latent Dynamics 统一采用**无饱和、参数无关的 `LayerNorm(8, elementwise_affine=False)`**：每样本严格零均值、单位 RMS（`||z_fast||_2 = √8 ≈ 2.828`），分量严格有界于 `[-√7, +√7] ≈ [-2.646, +2.646]`，在 24 步递归展开中绝不发散且彻底避免 `tanh` 角点饱和导致梯度归零（`sech² → 0`）。
- **不施加慢不变约束给 Fast Encoder**：`L_slow_inv`（`weight=0.01`）仅作用于 Slow Encoder 的同 episode 后向配对 `(t_anc, t_anc - Δ)`，对 Fast Encoder 施加零不变约束。

---

## 3. 全链路数据流与梯度流图

### 3.1 Real Interaction（真实环境采集 & 真机部署推理）

```mermaid
flowchart LR
    ENV["Real Env / Robot (50 Hz)<br/>o_t: proprio(72), tau(22), imu(3)<br/>(strictly <= o_t, a_{t-1})"] --> RING["Per-Env Causal Sensor Ring<br/>64x97 + valid_mask"]
    RING -->|"Every 24 steps or reset<br/>(Sample-and-Hold)"| SLOW["Slow Encoder (64x97 -> 16)<br/>z_slow held constant"]
    RING -->|"Every step (50 Hz)<br/>slice [-16:]"| FAST["Fast Encoder (16x97 -> 8)<br/>z_fast refreshed @ 50 Hz"]
    SLOW --> CAT["concat(z_slow, z_fast)<br/>24D Context"]
    FAST --> CAT
    ENV -->|"4x72 proprio + cmd(3)"| ACT["Actor (376D -> 22D)"]
    CAT --> ACT
    ACT -->|"a_t (22D)"| ENV
    ENV -->|"Pre-step raw sensors + a_t + s_t<br/>+ episode/robot/ts/anchor"| RB["FleetReplayBuffer<br/>(raw sensors only, NO frozen latents)"]
```

### 3.2 World Model Joint Training（8-Step 联合物理与潜变量训练）

```mermaid
flowchart TD
    RB["FleetReplayBuffer<br/>Contiguous [t0 .. t0+8]"] -->|"S&H Anchor t_anc <= t0<br/>H_slow [B,64,97]"| SE["Slow Encoder<br/>z_slow [B,16] (grad ON)"]
    RB -->|"Backward Pair t_anc - Delta<br/>(Delta in [64,128])"| SE2["Slow Encoder<br/>z_slow_prev [B,16]"]
    SE --> LINV["0.01 * L_slow_inv<br/>(Slow Encoder ONLY)"]
    SE2 --> LINV

    RB -->|"Contiguous Fast Sequence<br/>[t0-15 .. t0+8] (B,24,97)"| UNF["Causal Unfold (len=16)<br/>idx 0: H_fast(t0)<br/>idx 1..8: H_fast(t0+1..t0+8)"]
    UNF -->|"idx 0 (strictly <= t0)"| FE0["Fast Encoder<br/>z_fast_0 [B,8] (grad ON)"]
    UNF -->|"idx 1..8"| FET["Fast Encoder (torch.no_grad + detach)<br/>z_fast_target[1..8] (STOP-GRAD)"]

    SE -->|"z_slow (fixed)"| LOOP["Joint Recursive Rollout k=0..7<br/>(NO teacher forcing!)"]
    FE0 -->|"z_fast_0"| LOOP
    RB -->|"s_0 -> (rep_0, aux_0) & a_0..a_7"| LOOP

    LOOP -->|"Same (rep_k, a_k, z_slow, z_fast_k)"| PDYN["Physical Dynamics (100->28)<br/>-> (aux_{k+1}, rep_{k+1})"]
    LOOP -->|"Same (rep_k, a_k, z_slow, z_fast_k)"| LDYN["Fast Latent Dynamics (100->128->128->8)<br/>-> pred_z_fast_{k+1}"]
    PDYN -->|"rep_{k+1}"| LOOP
    LDYN -->|"pred_z_fast_{k+1} (grad ON)"| LOOP

    PDYN -->|"pred_rep[1..8] vs gt_rep[1..8]"| LPHYS["L_physical (Bryson MSE)<br/>trains SlowEnc + FastEnc + PhysDyn + LatDyn"]
    LDYN -->|"pred_z_fast[1..8]"| LFAST["lambda_fast * L_fast_pred<br/>(MSE vs sg(z_fast_target))"]
    FET --> LFAST

    LPHYS --> LTOT["L_total = L_physical + 0.01*L_slow_inv + lambda_fast*L_fast_pred"]
    LINV --> LTOT
    LFAST --> LTOT
```

### 3.3 Actor-Critic Imagined Rollout（24-Step 完整 BPTT 梯度流）

```mermaid
flowchart TD
    START["Policy Start t0 from Replay<br/>(85% S&H anchor + 15% mid-interval)"] -->|"H_slow(t_anc), no_grad"| ZS["z_slow [B,16] (fixed, detached)"]
    START -->|"H_fast(t0), no_grad"| ZF0["z_fast_0 [B,8] (initial detached)"]
    START -->|"s_0, 4x72 sensor_window, cmd"| WMENV["TaskWorldModelEnv.reset()"]

    subgraph FROZEN ["Parameters Frozen (eval + requires_grad=False), Input Gradients Preserved"]
        PDYN["Physical Dynamics (100->28)"]
        LDYN["Fast Latent Dynamics (100->8)"]
        AMP["AMP Discriminator"]
    end

    WMENV --> STEP["Imagination Step t = 0..23"]
    ZS --> STEP
    ZF0 --> STEP
    STEP -->|"obs_t: hist(4x72), cmd(3), [z_slow, z_fast_t](24)"| ACT["Actor (trainable, 376->22)<br/>outputs a_t"]
    ACT -->|"a_t (grad ON)"| PDYN
    ACT -->|"a_t (grad ON)"| LDYN
    PDYN -->|"rep_{t+1} (grad ON)"| REW["Task Reward + AMP Reward + Soft Term<br/>+ Synth Proprio History"]
    LDYN -->|"z_fast_{t+1} (NO DETACH! grad ON)"| NEXT["Next Step t+1<br/>Actor & Dynamics & Critic see aligned z_fast_{t+1}"]
    REW --> NEXT
    NEXT -->|"t=24"| CRIT["Critic Bootstrap (81->1)<br/>[rep_24, cmd, z_slow, z_fast_24]"]
    CRIT --> BPTT["Actor BPTT Update<br/>grads flow through BOTH PhysDyn & LatDyn"]
```

---

## 4. 时间索引严格对齐契约

对于 Replay 槽位 `t`：
- 存储观测 `actor_obs[t]`, `motor_torque[t]`, `imu_accel[t]` 均在 `env.step(a_t)` **之前** 采样，仅包含截至 `o_t` 的本体观测与截至 `a_{t-1}` 的历史动作（`prev_action` 与上一控制周期的平均执行力矩）。
- 存储动作 `action[t] = a_t` 是作用于 `s_t` 驱动物理转移 `s_t → s_{t+1}` 的实际执行动作。
- 任意因果历史窗口 `H_t`（Slow 64 帧或 Fast 16 帧）末尾帧严格为 `f_t`（`≤ o_t, a_{t-1}`）；下一时刻窗口 `H_{t+1}` 末尾帧严格为执行 `a_t` 后的真实观测 `f_{t+1}`（含 `a_t` 对应的 `last_action` 与 `motor_torque`）。
- Slow Context 锚点通过 `_locate_slow_anchor_age` 在同 episode 连续区间 `[t_0 - 23, t_0]` 内定位最近 `context_refresh_anchor=True` 的时间步 `t_anc ≤ t_0`，使训练时 `z_slow` 的 S&H 周期与 50 Hz 真实部署严格一致。
- Fast Context 序列在 `sample_wm_batch` 中以单次连续窗口 `fast_seq_history [B, 16+H, 97]`（结束于 `t_0 + H`）拉取并在训练前展开为 `H+1` 个精确 16 帧窗口；因 `valid_start` 保证 `[t_0 .. t_0+H]` 无任何 reset/episode/robot/timestamp 断点，展开结果与逐时刻独立调用 `_gather_causal_enc_history` 比特级一致（实测 `max_diff = 0.0`）。

---

## 5. 部署导出契约（ONNX）

Fleet V3 导出 **3 个** 独立 ONNX 模型（`FastLatentDynamics` 仅用于训练想象，不部署真机）：
1. **Slow Encoder ONNX**：`enc_history [1, 64, 97], enc_valid_mask [1, 64] -> z_slow [1, 16]`，元数据标明 `context_update_interval_steps = 24`（`~2.08 Hz` Sample-and-Hold）。
2. **Fast Encoder ONNX**：`fast_enc_history [1, 16, 97], fast_enc_valid_mask [1, 16] -> z_fast [1, 8]`，元数据标明 `context_update_interval_steps = 1`（`50.0 Hz` 每步刷新）。
3. **Actor ONNX**：`obs_history_flat [1, 288], command [1, 3], z_slow [1, 16], z_fast [1, 8] -> actions [1, 22]`，元数据标明 `context_mode = fleet_v3_slow_fast_tcn`、`slow_context_dim = 16`、`fast_context_dim = 8`、`latent_dynamics_deployed = False` 及双编码器刷新周期。

V1/V2 Checkpoint 加载（8 元组 `load_models_for_eval`）、V2 评估与 V2 ONNX 导出路径全部原样保留，零破坏性变更。
