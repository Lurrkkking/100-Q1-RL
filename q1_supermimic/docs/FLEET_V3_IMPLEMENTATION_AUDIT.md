# Fleet V3 Implementation & Pre-Training Audit Report

> 审计脚本：[verify_fleet_v3.py](file:///root/autodl-tmp/supermimic_ws/env_runtime/scripts/verify_fleet_v3.py)  
> 审计产物：[pretrain_audit_report.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/pretrain_audit/pretrain_audit_report.json)  
> 结论：**全部 8 大类强制预训练审计项 100% PASS**，随后启动 10,000 iter 正式 Scratch 训练。

---

## 1. 全链路修改文件清单与关键代码证据

所有改动限定在 `q1_supermimic` 内部，**未修改**上游 `supermimic` 仓库、环境物理/URDF/DR/奖励/终止与 AMP 逻辑。

| 模块文件 | 核心改动与代码定位 |
|---|---|
| [history_encoder.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/history_encoder.py#L314-L470) | 新增 `FastEncoderCfg`（`L=16, D=97→8, c=48, k=3, dilations=(1,2,4), RF=17≥16, latent_norm="layernorm", update_interval_steps=1`）与 `FastContextEncoder`，复用 `_CausalConv1d` / `_ChannelLayerNorm` / `_CausalResBlock` / `_CudaGraphNormalization`，无慢不变约束。 |
| [q1_models.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_models.py#L99-L195) | 新增 `FastLatentDynamicsCfg` 与 `FastLatentDynamics`（`100 → 128 → 128 → 8` + `LayerNorm(8, affine=False)`，内置 `_CudaGraphNormalization` 处理 `rep_state(54)` 与 `proc(action)(22)`）；`Q1TaskActor`（376D）与 `build_q1_critic`（81D）按 `context_dim=24` 动态构造。 |
| [fleet_replay.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/fleet_replay.py#L167-L595) | 抽出 `_locate_slow_anchor_age`（定位 `[t0-23, t0]` 内同 episode 最近 S&H 锚点）；`sample_wm_batch` 支持 `align_slow_anchor` 与连续 `fast_seq_history [B, 16+H, 97]` 拉取；`sample_policy_start` 支持 S&H 对齐的 Slow 窗口与 `t0` 时刻 50 Hz Fast 窗口；保持原始传感器存储，不存固定 latent。 |
| [task_wm_env.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/env/task_wm_env.py#L31-L165) | `TaskWorldModelEnv` 接入可选 `latent_dynamics`：`reset()` 分离持有固定 `z_slow(16)` 与初始 `z_fast(8)`；`step()` 使用同一时刻 `(rep_curr, actions, z_slow, z_fast_curr)` 并行推进 `dynamics` 与 `latent_dynamics`，**严格不 detach 预测的 `next_z_fast`**，并同步更新 `obs["context"]` 与 `obs["critic"]`。 |
| [q1_learners.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_learners.py#L44-L785) | `Q1WorldModelLearner` 实现联合递归 `_rollout_slow_fast`（零 teacher forcing）、stop-grad 未来 Fast 目标编码、`L_total = L_physical + 0.01*L_slow_inv + lambda_fast*L_fast_pred`、无 host sync 的分模块梯度范数统计（CUDA Graph 安全）；`Q1ActorCriticLearner` 严格冻结 Slow/Fast Encoder、Physical Dynamics、Latent Dynamics 与 AMP Discriminator 参数并保留完整 BPTT 输入梯度，纳入 `latent_dynamics` 到 `_graph_state()`。 |
| [checkpoint.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/checkpoint.py#L20-L155) | `save_full_checkpoint` / `load_full_checkpoint` 持久化与恢复 `fast_encoder`、`latent_dynamics` 及对应独立权重文件，完全向后兼容 V1/V2 checkpoint。 |
| [q1_runner.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/q1_runner.py#L60-L725) | `Q1TrainCfg` 增加 `fast_encoder` 与 `latent_dynamics` 配置；`collect_step` 实现 Slow 24-step S&H + Fast 50 Hz 每步刷新与 24D 拼接；`update_step` 启用 V3 Replay 采样；日志记录完整 loss、加权值、分模块梯度范数、更新次数与 Slow/Fast latent 统计。 |
| [evaluate.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/scripts/evaluate.py#L56-L700) | 新增 `EvalModelBundle` 与 `load_checkpoint_bundle`，保留 8 元组 `load_models_for_eval` 向后兼容；`evaluate_policy_and_wm` 支持 Slow 24-step S&H + Fast 50 Hz、`fast_context_mode={correct,zero,frozen,shuffled}`、联合 1/8/16/24 步物理与 Fast latent 预测评估。 |
| [export.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/scripts/export.py#L87-L445) | 支持导出 V3 三件套 ONNX（4 输入 Actor + Slow Encoder + Fast Encoder），写入完整刷新周期与维度元数据，内置 `onnxruntime` / `onnx.reference.ReferenceEvaluator` 原生 ONNX 图数值一致性校验；保留 V1/V2 导出路径。 |
| [play.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/scripts/play.py#L36-L185) / [train.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/scripts/train.py#L26-L42) | 同步适配 V3 Slow+Fast 在线评估回调与视频/Viser 回放。 |

---

## 2. 强制预训练审计逐项验证结果（Section 8）

| 审计项 | 检验内容 | 实测数值 / 证据 | 结论 |
|---|---|---|---|
| **A1. 张量维度与契约（CPU）** | Slow `[B,64,97]→[B,16]`，Fast `[B,16,97]→[B,8]`，Combined `[B,24]`，PhysDyn `100→28`，LatDyn `100→128→128→8`，Actor `376→22`，Critic `81→1` | 全部维度断言通过；潜变量严格有界 `< 4.0`；参数量 `Slow=108.2k, Fast=45.6k, PhysDyn=2.24M, LatDyn=31.0k, Actor=362.1k, Critic=208.1k` | **PASS** |
| **A2. 严格因果性与感受野（CPU）** | 扰动未来帧 `> t` 验证前向差异与反向梯度；检查首帧梯度与冷启动 padding mask 梯度 | Slow (`L=64, RF=65`): `future_grad=0.0`, `fwd_diff=0.0`, `frame0_grad=8.35e-4`, `pad_grad=0.0`<br>Fast (`L=16, RF=17`): `future_grad=0.0`, `fwd_diff=0.0`, `frame0_grad=2.86e-1`, `pad_grad=0.0` | **PASS** |
| **A3. Replay 时间对齐与边界隔离（CPU）** | 合成多 episode/reset/timestamp 断点数据，审计 `H_t ≤ (o_t, a_{t-1})`，`a_t` 对齐 `s_t→s_{t+1}`，S&H 锚点 `0 ≤ t0 - t_anc < 24`，`fast_seq` 展开与逐帧采样一致性 | 全部边界断言通过；`fast_seq` 展开 vs 独立 `_gather_causal_enc_history` 差异 `max_unfold_diff = 0.0`（含冷启动边界） | **PASS** |
| **A4. 联合递归对齐与零 Teacher Forcing（CPU）** | Hook 检查 `k=0..7` 两条动力学输入一致性；大幅扰动未来真实帧 `[16:]`（`+100.0`）检查 rollout 是否变化 | 8 步 `rep_k, a_k, z_slow, z_fast_k` 逐位相等；扰动未来帧后 `pred_rep` 与 `pred_z_fast` 变化量均为 **`0.0`** | **PASS** |
| **A5.1 Fast Target Stop-Gradient（CPU）** | 对 `L_fast_pred` 反向求导检查未来目标帧 `[16:]` 梯度 | `future_target_grad_max = 0.0` | **PASS** |
| **A5.2 `L_physical` 单独训练四模块（CPU）** | 仅反传 8 步 `L_physical`（关闭 `L_slow_inv` 与 `L_fast_pred`） | `dynamics=126.52`, `slow_encoder=17.76`, `fast_encoder=100.43`, `latent_dynamics=72.84`（全部严格 `> 0`） | **PASS** |
| **A5.3 `L_slow_inv` 严格隔离（CPU）** | 仅反传 `L_slow_inv` 检查各模块梯度 | 仅 `slow_encoder` 有梯度；`fast_encoder` / `dynamics` / `latent_dynamics` 全部 `grad is None` | **PASS** |
| **A5.4 Actor BPTT 双路径梯度与参数冻结（CPU+GPU）** | 验证 Actor 梯度穿过 Physical Dynamics 与 Fast Latent Dynamics，同时所有 WM/Encoder/AMP 参数严格冻结 | 4 步 `z_fast` BPTT 梯度 `[0.0970, 0.0777, 0.0526, 0.0720]`；切断 `z_fast` 梯度后 Actor 梯度变化 `0.4467`；GPU 5 次 Policy CUDA Graph 更新后 5 个冻结模块参数**逐 bit 未变** | **PASS** |
| **A6. GPU 端到端 Smoke Test** | 双 CUDA Graph 捕获/重放、Checkpoint 保存/恢复/续训、4 种 `fast_context_mode` 评估、3 模型 ONNX 导出与原生 ONNX 图比对 | `wm_graph_captured=True`, `policy_graph_captured=True`；Actor ONNX `1422.5 KiB (diff=8.94e-8)`，Slow ONNX `456.1 KiB (diff=6.15e-8)`，Fast ONNX `201.3 KiB (diff=4.17e-7)`；元数据 `slow_interval=24, fast_interval=1` 校验通过 | **PASS** |
| **A7. V2a 回归验证** | 使用历史 8 元组 `load_models_for_eval` 加载 `q1_fleet_v2a_walkamp_upright_10000` 并执行评估与 ONNX 导出 | `fall_rate=0.0`, `vx_rmse=0.0477`, `WM_h8_v=0.00437`；V2a Actor/Encoder ONNX `diff = 8.34e-7 / 4.77e-7` | **PASS** |

---

## 3. `lambda_fast` 标定与防塌缩实证（A8）

### 3.1 初版 `4·tanh(·/4) + λ_fast=0.05` 塌缩诊断（诚实记录）
初版试训在 `it=300–2000` 触发了典型的 **tanh 角点饱和塌缩**：`FastContextEncoder` 的 8 个通道全部饱和至 `±4.0`（`||z_fast||_2 = 11.31 = √8×4.0`），`sech²(raw/4) → 0` 导致 `WM/grad_norm_fast_encoder → 0.0000`、`zFStd → 0.0002`；同时 `0.05 * L_fast_pred` 在 `it=200` 占总 loss 高达 23%，将试图逃离角点的维度迅速压回常量角点。我们立即中止该试训并执行了两项机制级修复：
1. 将 Fast 分支（`FastContextEncoder` 与 `FastLatentDynamics`）输出改为无饱和 `LayerNorm(8, elementwise_affine=False)`；
2. 基于 `LayerNorm` 下的梯度量级重新标定 `wm.fast_pred_loss_weight = 0.005`。

### 3.2 `LayerNorm` 版梯度量级标定与 400-iter 防塌缩验证

| 指标 | `L_physical` 单独反传 | `L_fast_pred (λ=1.0)` 单独反传 | `λ_fast = 0.005` 梯度占比 |
|---|---|---|---|
| 原始 Loss 值（初始） | `0.91039` | `2.46152` | — |
| `dynamics` 梯度范数 | `16.3231` | `23.1846` | `0.71%`（几乎零干扰） |
| `slow_encoder` 梯度范数 | `0.1699` | `0.4595` | `1.35%`（几乎零干扰） |
| `fast_encoder` 梯度范数 | `0.4299` | `0.4230` | **`0.49%`（`99.5%` 由 `L_physical` 主导，杜绝塌缩）** |
| `latent_dynamics` 梯度范数 | `0.7195` | `8.8647` | **`6.16%`（早期）→ 稳态 `~30%–60%`** |

400-iter 真实环境（`4096 envs`）防塌缩初步验证（`q1_fleet_v3_pilot_400`）实测轨迹（注：`LayerNorm(8)` 输出的 `||z_fast||_2 ≡ √8 ≈ 2.828` 为数学恒等式，**不作为防塌缩证据**；防塌缩仅看跨样本 `zFStd`、步间时变 `zF_d1`、梯度范数与后续多步预测增益）：
- `it=100`：`L_state=0.01077`, `L_fast=0.11618 (w=0.00058)`, `zFStd=0.1845`, `zF_d1=0.3186`, `gn_f=0.0047`, `gn_ld=0.0174`
- `it=400`：`L_state=0.00630`, `L_fast=0.03926 (w=0.00020, 占比 3.2%)`, `zFStd=0.1185`, `zF_d1=0.2380`, `gn_f=0.0056`, `gn_ld=0.0211`

四模块梯度全部健康非零、`zFStd` 保持活跃且 `zF_d1 > 0.23`，但需在正式 10,000 iter 长训的 `it=1000 / 2000 / 4000` 持续复核 `zFStd`、`gn_f` 及相对 persistence baseline 的多步预测收益，以防 `LayerNorm` 流形上的常量解塌缩。
