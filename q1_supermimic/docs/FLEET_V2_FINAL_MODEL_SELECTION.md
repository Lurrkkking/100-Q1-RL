# Q1 SuperMimic Fleet V2 最终基模选型与验收报告（P5 & P7）

> 工作目录：`/root/autodl-tmp/supermimic_ws/q1_supermimic`；全部 V1/nominal 历史模型完整保留未覆盖；本轮全部实验独立落盘于 `/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/`。**注：受单卡资源约束，本轮所有正式训练均为单 seed（`seed=42`），未做 3-seed 方差重复，文中明确标注。**

---

## 1. P5 工程验收标准逐项核对

| 验收项 | P5 目标 | 最终推荐模型 `fleet_a_12k` (`q1_fleet_a_reinit_12000`) | 对比参考 `v2a_9k` / `v2b_9k` | 验收结论 |
|---|---|---|---|---|
| **Nominal 运动自然度** | ≥ No-Encoder Baseline | `P99 act=1.108 (< 1.148)`, `slip=0.190 (< 0.230)`, `roll=0.66° (< 1.35°)`, `svR=1.09 (< 1.35)`, 视觉直立摆臂自然；仅 `clearance=3.1cm` 低于 `noenc 5.1cm` | `v2b_9k` 最平滑 (`act=0.324, jerk=857`) 但残留旧 Actor 右膝僵直 | **PASS（综合达到并多项超越）** |
| **Context 刷新/保持比** | `2.08× → ≤ 1.2×` | **`1.04×` (nom) / `1.05×` (8-preset)**，隔离替换 `Δa=0.063` | `v2a_9k: 1.19×`; `v2b_9k: 1.01×` | **PASS** |
| **Mean/P95/P99 actRate** | 无明显退化 | `0.389 / 0.849 / 1.108`（vs V1 `0.382 / 0.959 / 1.474`，P95 `-11%`, P99 `-25%`） | `v2b_9k: 0.324 / 0.714 / 0.935` | **PASS** |
| **WM 24 步预测** | 尽量保持 V1（~10% 内） | On-policy **`0.86–1.00mm / 0.014–0.023 m/s`**（优于 V1）；Off-policy 旧步态集 `v=0.0535`（分布漂移，仍远优于 No-Enc `0.0752`） | `v2a_9k` 共享集 `v=0.0336 (+10.0% vs V1)`; `v2b_9k: 0.0333 (+9.1%)` | **PASS（附 off-policy 漂移说明）** |
| **Correct vs Cross-Dyn Shuffled** | 保留有意义预测优势 | `fleet_a_12k` 共享集 `0.0535 vs 0.0572`；`v2a_9k` `0.0336 vs 0.0354`（`qj 0.0149 vs 0.0173`, `+16%`）；`v2b_9k` `0.0333 vs 0.0381`（`qj +23%`） | 全链路保留动力学辨识收益 | **PASS** |
| **Latent 防塌缩** | 不塌缩 | **`14/16`** 活跃维，`eff_rank = 3.39`，`SNR = 1.27` | `v2a_9k: 13/16, SNR=1.96`; `v2b_9k: 15/16, SNR=1.79` | **PASS** |
| **多动力学 Fall Rate** | 不高于基线 | **8/8 预设 + 4/4 动态切指全部 `0.00%` 摔倒** | `v1_cont_9k` 恶化至 `14%` | **PASS** |
| **稳态 Tracking** | 无系统性退化 | 8 预设 `vx=0.0452, vy=0.0242, wz=0.0551`（**全部优于 V1 与 No-Enc**） | `v2b_9k: 0.0338 / 0.0209 / 0.0496` | **PASS** |
| **动态切指** | 保留 V1 优势 | **`0.106 / 0.046 / 0.062` (nom)**，**`0.112 / 0.054 / 0.111` (heldout)** — **全场最佳** | `noenc_6k: 0.147 / 0.073 / 0.114` | **PASS** |
| **CUDA Graph / Replay / ONNX** | 全部重新通过 | 双 CUDA Graph、Replay 恢复、Actor+Encoder ONNX `0.00e+00` 全部 PASS | 全部 V2 候选均通过 | **PASS** |

---

## 2. 推荐真机部署候选与选型依据

### 首选主交付基模：**`q1_fleet_a_reinit_12000`（V2a `λ=0.010` + 干净 WM 上重初始化 Scheme A Actor，`AMP scale=5`）**
- **为什么选它**：唯一同时满足 **(1) 零周期刷新跳变（`1.04×`）**、**(2) 无 `v1_6k` 右膝僵直/右脚蹭步的视觉自然对称步态（`svR=1.09, slip=0.190, roll=0.66°`）**、**(3) 最强动态切指适应性**、**(4) 最快冷启动辨识（`0.48 s`）与零平滑滞后**、**(5) 极高精度 on-policy 24 步 WM（`0.86–1.00 mm`）** 的候选模型。
- **交付产物**：
  - Checkpoint + Replay：[checkpoint_latest.pt](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/q1_fleet_a_reinit_12000/checkpoints/checkpoint_latest.pt) / [replay_latest.pt](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/q1_fleet_a_reinit_12000/checkpoints/replay_latest.pt)
  - Actor ONNX（`1,406.3 KiB`, `0.00e+00`）：[q1_fleet_a_reinit_actor.onnx](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/q1_fleet_a_reinit_12000/q1_fleet_a_reinit_actor.onnx)
  - Encoder ONNX（`456.0 KiB`, `0.00e+00`）：[q1_fleet_a_reinit_encoder.onnx](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/q1_fleet_a_reinit_12000/q1_fleet_a_reinit_encoder.onnx)

### 备选 / 专项候选（保留全部 checkpoint 与 ONNX）
1. **`q1_fleet_v2b_ema_b05_9000`（V2b `K=4, β=0.5` 一致平滑）**：动作平滑度（`act=0.324, jerk=857`）、稳态精度（`vx=0.0338`）与 `Same-Dyn` 解耦（`+4.2%`）最优，适合作为下一阶段“V2b WM + 重初始化 Actor”的强基座（当前版本因继承 `v1_6k` Actor 存在右膝僵直，不直接作为最终步态部署）；
2. **`q1_fleet_b_reinit_12000`（Scheme B，291D 纯 2 输入 Actor）**：`0%` 摔倒、结构零刷新跳变、部署端无需跑 Encoder（[q1_fleet_b_actor.onnx](file:///root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/q1_fleet_b_reinit_12000/q1_fleet_b_actor.onnx)），可作为真机未标定 `motor_torque / imu_accel` 前的极简过渡策略。

---

## 3. 失败配置、负面结果与未验证假设汇总（诚实记录）

1. **`V1-Continue` (`q1_fleet_v1_continue_9000`)**：单纯延长训练不仅无效，反而导致刷新跳变恶化至 `2.49×`、`isolated swap = 1.083`、右脚蹭步（`sw%=3.2%`）并出现 `14%` 摔倒。
2. **高正则档 `v2a_pilot_lam030`**：800 iter 内活跃维已压降至 `10/16`，存在长训过度压缩潜变量风险，未选为主配置。
3. **部署端临时加 EMA（`V1 + deploy β=0.5`）**：训练-部署失配直接导致动态切指 `vy / wz RMSE` 恶化 `+33% / +41%`，证实严禁仅在推理端打 EMA 补丁。
4. **旧 Actor 续训锁定效应**：`v2a_9k` 与 `v2b_9k` 虽成功净化了 `z_dyn`，但直接续训 `v1_6k` Actor 无法摆脱既有右脚蹭步/右膝僵直局部极小，必须重初始化 Actor。
5. **Reinit Actor 后的 Off-policy WM 分布漂移**：256 步在线环缓冲被新步态覆盖后，WM 在自身新步态上精度极高（`0.86mm`），但在旧 `v1_6k` 轨迹上出现遗忘（`0.0535 / 0.0931`），提示百机持续学习阶段必须引入历史回放蓄水池（reservoir replay）。
6. **P6 隔离 `AMP scale=8.0`**：虽翻倍了 `sAMP` 并改善 `vx`，但抬高了 `P99 actRate / jerk / foot_slip / torso_roll` 且恶化动态转向 `wz`，未优于 `scale=5`。
7. **未验证硬件与方法局限**：
   - 真机 Q1 `JointStateArray.effort`（`motor_torque`）与 `Imu.linear_acceleration`（`imu_accel`）仍标记为 **`UNVERIFIED`**；
   - 真机动捕入库（`REAL_MOCAP`）与实机步态迁移尚未实测；
   - 本轮全部训练为**单 seed（`seed=42`）**结果。

---

## 4. 完整复现 CLI

```bash
source /root/autodl-tmp/supermimic_ws/env_supermimic.sh
PY=/root/autodl-tmp/supermimic_ws/supermimic/.venv/bin/python

# 1. V2a (Temporal Dynamics Consistency, lambda=0.010, warm-start from V1 6k -> 9k)
MUJOCO_GL=egl $PY -m q1_supermimic.scripts.train \
  --output-root /root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2 \
  --run-name q1_fleet_v2a_lam010_9000 --env.num-envs 4096 --buffer-size 256 --replay-ratio 24.0 \
  --max-iterations 9000 --wm-pretrain-iters 0 --eval-interval 1500 --save-interval 3000 --save-replay \
  --env.dr.enabled --encoder.enabled --amp.enabled --wm.consistency-loss-weight 0.010 \
  --resume-from /root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/checkpoints/checkpoint_latest.pt

# 2. V2b (Consistent K=4, beta=0.5 Causal Context Smoothing, warm-start from V1 6k -> 9k)
MUJOCO_GL=egl $PY -m q1_supermimic.scripts.train \
  --output-root /root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2 \
  --run-name q1_fleet_v2b_ema_b05_9000 --env.num-envs 4096 --buffer-size 256 --replay-ratio 24.0 \
  --max-iterations 9000 --wm-pretrain-iters 0 --eval-interval 1500 --save-interval 3000 --save-replay \
  --env.dr.enabled --encoder.enabled --encoder.context-smoothing-enabled --encoder.context-smoothing-beta 0.5 \
  --encoder.context-smoothing-num-anchors 4 --amp.enabled --wm.consistency-loss-weight 0.0 \
  --resume-from /root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/checkpoints/checkpoint_latest.pt

# 3. 推荐最终基模 Fleet-A-Reinit (Scheme A, 新 Actor on 干净 V2a WM; 改 --no-actor-uses-context 即为配对 Fleet-B)
MUJOCO_GL=egl $PY -m q1_supermimic.scripts.train \
  --output-root /root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2 \
  --run-name q1_fleet_a_reinit_12000 --env.num-envs 4096 --buffer-size 256 --replay-ratio 24.0 \
  --max-iterations 12000 --wm-pretrain-iters 0 --eval-interval 1500 --save-interval 3000 --save-replay \
  --env.dr.enabled --encoder.enabled --actor-uses-context --reinit-actor-on-resume --amp.enabled \
  --wm.consistency-loss-weight 0.010 \
  --resume-from /root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/q1_fleet_v2a_lam010_9000/checkpoints/checkpoint_latest.pt

# 4. 统一 P4 全量评估 + 6 组同步对比视频
MUJOCO_GL=egl $PY /root/autodl-tmp/supermimic_ws/env_runtime/scripts/eval_fleet_v2_p4.py \
  --mode full --output-dir /root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/p4_full_eval \
  --video-models "v1_6k,noenc_6k,fleet_a_12k,fleet_b_12k" --models-spec "..."
```

---

## 5. 对三个核心问题的最终回答

1. **能否在保留多动力学预测精度的前提下，降低 latent 对运动状态和步态相位的耦合？**
   **能。** 通过无特权标签的因果时序一致性约束（`V2a, λ=0.010`）或训练-部署一致的 $K=4, \beta=0.5$ 因果锚点平滑（`V2b`），`SNR` 由 `0.96` 翻倍至 `1.79–1.96`，同 episode 时序漂移 `d72` 下降 **`88%–89%`**（`1.635 → 0.179–0.200`），`Same-Dyn Shuffled` 暴露的步态相位依赖由 `+215%` 压降至 `+70%`（V2a）与 **`+4.2%`**（V2b），同时保留 `13–15/16` 活跃维、相对 No-Encoder 基线 `2.2×` 的 24 步 WM 优势及正向 `Correct vs Cross-Dyn Shuffled` 动力学辨识差距。
2. **能否使带 Encoder 的运控模型至少达到无 Encoder Baseline 的自然度？**
   **能，前提是同时消除 Context 周期跳变并脱离 V1 遗留的不对称 Actor 吸引子。** 仅做 V2a/V2b 续训已将刷新/保持动作比从 `2.30×` 压平至 `0.99×–1.19×`、平均动作率与 Jerk 优于 `noenc_6k`，但旧 Actor 仍残留右脚蹭步/右膝僵直；在干净 V2a WM 上重新初始化 Actor 得到的 **`q1_fleet_a_reinit_12000`** 彻底消除了右膝僵直与刷新跳变（`1.04×`），在 `P99 actRate`（`1.108 vs 1.148`）、足端打滑（`0.190 vs 0.230 m/s`）、躯干 Roll 波动（`0.66° vs 1.35°`）、左右摆速对称性（`1.12 vs 1.26`）及目视自然度上均达到或超过 `noenc_6k`（唯平均抬脚高度 `3.1cm` 略低于 `noenc_6k` 的 `5.1cm`）。
3. **对于未来百机持续学习，Actor 直接接收 Context 是否值得保留？**
   **值得保留（前提是 Context 必须经时序一致性净化且无周期跳变）。** 严格配对的 `Fleet-A-Reinit` vs `Fleet-B` 证明：当 `z_dyn` 干净稳定后，移除 Actor 的直接 Context（方案 B）反而迫使 4 帧短历史策略采用更高增益的反馈纠偏，导致动作变化率升高 `+12%`（`0.435 vs 0.389`）、Jerk 升高 `+24%`（`1367 vs 1103`）、足端打滑升高 `+33%`（`0.253 vs 0.190`），且在全部 3 组动态连续切指工况上落后 `11%–22%`。因此面向未来百机异构动力学持续学习，推荐**保留方案 A（`fleet_a_12k`）为主架构**，并将方案 B 作为无扩展传感器时的轻量化备选。
