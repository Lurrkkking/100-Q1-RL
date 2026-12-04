# Fleet V2b — Consistent Context Smoothing 审计报告（P2）

> 证据来源：[verify_fleet_v2_report.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/verify_fleet_v2/verify_fleet_v2_report.json)、[v2b_adaptation_report.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/v2b_adaptation_audit/v2b_adaptation_report.json)、[v2b_adaptation_latency.png](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/v2b_adaptation_audit/v2b_adaptation_latency.png)、[p4_full_report.json](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval/p4_full_report.json)。

---

## 1. 训练-部署严格一致的有限锚点因果平滑设计（P2.1–P2.3）

为杜绝 **Training-Deployment Mismatch** 且避免在 Replay 中存储过时 EMA latent，V2b 实现为**显式可配置的 $K$-Anchor 因果指数加权平滑**（[history_encoder.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/history_encoder.py) `compute_anchor_smoothing_weights` / `CausalContextSmoother`，[fleet_replay.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/algo/fleet_replay.py) `_gather_smoothed_anchor_histories`）：

- 保持原 24 步（`0.48 s`）刷新周期与 24 步想象内固定 `z_used` 语义不变；
- 对当前回合内最近 $m = \min(K, m_{\text{avail}})$ 个真实刷新锚点（按最新到最旧排布 $k=0,\dots,m-1$），施加精确重置初始化的指数权重：
  $$w_k = \beta(1-\beta)^k \;\;(0 \le k < m-1), \qquad w_{m-1} = (1-\beta)^{m-1}, \qquad \sum_{k=0}^{m-1} w_k \equiv 1$$
- **Reset 语义**：Episode reset 时立即清空锚点 FIFO（$m=1 \Rightarrow w_0 = 1$），绝不混入上一回合 latent；
- **Replay 重建**：WM 训练与 Policy BPTT 想象均从原始 Replay 传感器动态定位当前步对应的最近 `context_refresh_anchor` 及之前 $K-1$ 个同回合锚点窗口（经 `bad_csum` 严格禁止跨 `terminated / truncated / episode_id / robot_id / timestamp`），使用**当前最新 Encoder** 实时重算全部 $K$ 个锚点并加权得到 `z_used`；
- **机器人推理开销**：部署端仅缓存最近 $K$ 个原始 16D 锚点向量，每 24 步仍只调用 **1 次** Encoder ONNX。

---

## 2. 数值一致性与无限 EMA 截断误差审计（P2.3）

### 2.1 在线递推 vs Replay 重建逐位一致性（含强制跨 Reset 测试）
- `train_deploy_max_abs_diff`（跨锚点步与非锚点步）：**`7.15e-7`**（fp32 舍入级零误差）；
- `post_reset_max_abs_diff`（人为在 step 150 注入截断重置后）：**`7.15e-7`**（零跨回合泄漏）；
- WM 与 Policy CUDA Graph：`[True, True]`。

### 2.2 有限 $K$-Anchor 平滑 vs 无限历史因果 EMA 截断误差（`V1 6k` 真实 11 锚点序列）

| $\beta$ | $K=3$ 相对 L2 偏差 | **$K=4$ 相对 L2 偏差（选定默认）** | $K=5$ 相对 L2 偏差 | `K=4` 刷新 `Δz`（对比无限 EMA） |
|---:|---:|---:|---:|---:|
| `0.3` | `4.848%` (`mean 0.251`) | `2.596%` (`mean 0.135`) | `1.283%` (`mean 0.067`) | `0.452` vs `0.365` |
| **`0.5`** | `1.775%` (`mean 0.092`) | **`0.679%` (`mean 0.035`)** | `0.239%` (`mean 0.012`) | **`0.626` vs `0.624`** |
| `0.7` | `0.404%` (`mean 0.021`) | `0.092%` (`mean 0.005`) | `0.019%` (`mean 0.001`) | `0.943` vs `0.944` |
| `1.0` | `0.000%` | `0.000%` | `0.000%` | `1.603` vs `1.603` |

结论：取 **`K=4, β=0.5`** 时，有限窗口仅需向回覆盖 `3×24 + 64 = 136 ≤ 256` 步，既完全落在现有 `buffer_size=256` 内，相对无限 EMA 的平均偏差又仅 **`0.679%`**，且实现了训练与部署 **`0.0` 语义失配**（公开声明：部署端与训练端均采用相同的有限 $K=4$ 锚点因果平滑，而非用近似实现冒充无限历史 EMA）。

---

## 3. 严禁部署端临时加 EMA 的反面实证与适应延迟诊断（P2.2 & P2.4）

在 `torso_payload` 固定指令与动态切指任务上对比 **失配部署端 EMA（`V1 6k + deploy β`）** vs **训练-部署一致 `V2b (β=0.5, K=4)`** vs **`V2a (β=1.0)`**：

| 配置 | 动态切指 `vx / vy / wz RMSE` | 刷新/保持比（固定） | 隔离替换 `Δa` | 冷启动 `‖z(t)-z_steady‖₂` (`t=0 → 0.48s → 0.96s → 1.44s`) | 动力学阶跃 85% 适应耗时 |
|---|---:|---:|---:|---|---:|
| `V1` + 失配 `deploy β=0.3` | `0.123 / 0.075 / 0.142` | `0.84×` | `0.139` | `0.92 → 0.85 → 0.46 → 0.62`（持续震荡） | `1.92 s` (`K=4`) / `2.88 s` (Inf) |
| `V1` + 失配 `deploy β=0.5` | `0.124 /` **`0.078 (+33%)`** `/` **`0.140 (+41%)`** | `0.86×` | `0.194` | `0.95 → 1.03 → 0.46 → 0.87`（持续震荡） | `1.44 s` |
| `V1` + 失配 `deploy β=0.7` | `0.123 / 0.073 / 0.128` | `1.08×` | `0.355` | `0.95 → 1.24 → 0.64 → 1.12` | `0.96 s` |
| `V1` 原始 `β=1.0` | `0.124 / 0.059 / 0.099` | `1.65×` | `0.669` | `0.90 → 1.69 → 1.13 → 1.70`（不收敛） | `0.48 s` |
| **`V2b` 一致 `β=0.5, K=4`** | **`0.121 / 0.059 / 0.072`** | **`0.97×`** | **`0.018`** | **`0.79 → 0.39 → 0.19 → 0.12`**（单调收敛） | **`1.44 s`**（`1.92 s` 100% 收敛） |
| **`V2a` 一致 `β=1.0`** | **`0.112 / 0.052 / 0.080`** | `1.16×` | `0.176` | **`0.48 → 0.17 → 0.12 → 0.09`**（最快收敛） | **`0.48 s`** |

---

## 4. `V2b (β=0.5, K=4, λ=0)` 全量 P4 表现与定位总结

在不加任何 consistency loss（`λ_inv = 0`）的情况下，纯训练-部署一致平滑 `q1_fleet_v2b_ema_b05_9000`（`6000→9000`）产生了令人意外的强隐式解耦效果：
- **潜变量相位解耦最干净**：`Same-Dyn Shuffled` 仅使 24 步速度误差增加 **`+4.2%`**（`0.0333 → 0.0347`，而 `v1_6k` 为 `+215%`），而 `Cross-Dyn Shuffled` 仍显著退化 **`+14.4%`**（速度）与 **`+23.2%`**（关节角 `0.0138 → 0.0171`），同时保持 **`15/16`** 活跃维、`inter=0.5505`、`SNR=1.794`；
- **动作平滑度与稳态跟踪全场最佳**：8 预设均值 `vx=0.0338, vy=0.0209, wz=0.0496`，`act=0.324 / P95=0.714 / P99=0.935`，`jerk=857`，刷新/保持比 **`1.01×`**，隔离替换跳变仅 **`0.017`**；
- **代价与局限**：(1) 相比 `V2a` 增加 `~1 s` 的冷启动/动力学突变收敛滞后（`1.44 s` vs `0.48 s`），且 WM 训练吞吐因 $K=4$ 锚点前向降至约 `2,670 trans/s`（并发态）；(2) 与 `V2a` 相同，直接续训 `v1_6k` Actor 仍残留右膝僵直（`0.11..0.20 rad`），后续若以 V2b 为主线亦需配合重初始化 Actor。
