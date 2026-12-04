# 100-Q1-RL (`supermimic_ws`)

Q1 22-DoF 人形机器人 **Fleet-ready History-conditioned Differentiable World Model (SuperMimic + LSGAN-AMP)** 基础运控与多机持续学习工作区。

## 核心特性（Fleet V1）

- **100% Phase-free Locomotion**：Actor、Critic、Task Reward、Replay 与部署接口完全去除 Gait Clock；结合可微防双脚腾空约束与左右镜像增强 LSGAN-AMP（924 pairs）实现自然无蹦哒全向行走。
- **Causal TCN History Context Encoder**：以 50 Hz × 64 帧 × 97 维可部署本体感知历史（含 200→50 Hz 实测力矩均值与 MuJoCo `imu_lin_acc` 加速度计比力，独立硬件开关可配）自监督编码 16 维动力学潜变量 `z_dyn`（感受野 65 帧，严格因果零未来泄漏），以 24 步（0.48 s）Sample-and-Hold 共享给 World Model、Actor 与 Critic。
- **严格梯度隔离与单 Batch CUDA Graph**：WM 多步预测损失（含显式 `base_lin_vel / base_ang_vel` 监督）联合更新 Encoder + Dynamics；Actor-Critic BPTT 期间严格冻结 Encoder、Dynamics 与 AMP Discriminator（`dW = 0.0`），4096 环境峰值显存仅 `3.7 GiB`。
- **物理一致 Moderate DR**：基于平行轴定理精确合成躯干、左右臂、左右腿附加负载的质量/质心/3D 惯量，叠加基座 CoM 偏置与足底摩擦随机化，并独立保留未见（Held-out）动力学评测集。
- **Fleet-ready Replay 数据契约**：连续存储单步原子记录，动态构造 64 帧因果窗口（跨 `terminated / truncated / episode_id / robot_id / timestamp` 严格隔离，较冗余存储省 ~30× 显存），兼容未来真机与动捕场数据接入。

### 关键实验结论（6000 iter，8 组动力学 × 7 指令留出评估）
- **World Model 24 步开环预测精度**：相对公平 6k 无 Encoder DR 基线误差下降 **59%–84%**（`height 1.07mm vs 6.47mm`, `lin_vel 0.027 vs 0.067 m/s`, `joint_pos 0.014 vs 0.037 rad`）；相对指令+状态匹配的跨动力学 Shuffled Context 仍提升 **14%–36%**。
- **多动力学控制**：覆盖 Nominal、高低摩擦、躯干/臂/腿负载及未见 `+3.65 kg (+22%)` 组合重载全部 8 组工况 **`8.00 s` 满存活、零摔倒、零力矩饱和**；动态连续切指全面优于无 Encoder 基线。

## 仓库结构

- `q1_supermimic/` — 独立扩展包（未改动上游 `supermimic` 与 `mjlab_research`）
  - **Fleet V1 正式报告**：
    - [FLEET_WM_ARCHITECTURE.md](q1_supermimic/docs/FLEET_WM_ARCHITECTURE.md)
    - [HISTORY_CONTEXT_ENCODER_AUDIT.md](q1_supermimic/docs/HISTORY_CONTEXT_ENCODER_AUDIT.md)
    - [DR_CONFIGURATION_REPORT.md](q1_supermimic/docs/DR_CONFIGURATION_REPORT.md)
    - [FLEET_WM_TRAINING_REPORT.md](q1_supermimic/docs/FLEET_WM_TRAINING_REPORT.md)
    - [REAL_ROBOT_DATA_CONTRACT.md](q1_supermimic/docs/REAL_ROBOT_DATA_CONTRACT.md)
  - **前期 Nominal 基线报告**：
    - [Q1_TASK_RL_AUDIT.md](q1_supermimic/docs/Q1_TASK_RL_AUDIT.md)
    - [Q1_AMP_INTEGRATION_REPORT.md](q1_supermimic/docs/Q1_AMP_INTEGRATION_REPORT.md)
    - [Q1_SUPERMIMIC_TRAINING_REPORT.md](q1_supermimic/docs/Q1_SUPERMIMIC_TRAINING_REPORT.md)
- `supermimic/` — 上游 `HybridRobotics/supermimic` submodule（固定于已验证 commit `5fb92297`）。
- `mjlab_research/` — 上游 `HybridRobotics/mjlab_research` submodule（固定于已验证 commit `379c55e8`）。
- `env_supermimic.sh` — 环境路径与缓存重定向脚本。
- `env_runtime/` — 锁定依赖清单、P7 验证与 P9 综合评估脚本（`scripts/`）及精选 Q1 AMP 参考数据集（`datasets/q1_amp/`）；大型训练产物与缓存（`runs/`, `cache/`, `python/`）已通过 `.gitignore` 忽略。

## 快速开始

```bash
git clone --recursive https://github.com/Lurrkkking/100-Q1-RL.git
cd 100-Q1-RL
source env_supermimic.sh

# 1. 运行 P7 全套 Smoke Test、因果性与梯度隔离审计
python env_runtime/scripts/verify_fleet_v1.py

# 2. 训练 Fleet V1（关闭 Encoder 基线改为 --encoder.no-enabled）
MUJOCO_GL=egl python -m q1_supermimic.scripts.train \
  --output-root env_runtime/runs/fleet_v1 \
  --run-name q1_fleet_wm_v1_clean_3000 \
  --env.num-envs 4096 --buffer-size 256 --replay-ratio 24.0 \
  --max-iterations 3000 --wm-pretrain-iters 30 \
  --expl-noise-start 0.12 --expl-noise-end 0.02 --expl-noise-decay-iters 2000 \
  --log-interval 100 --eval-interval 300 --save-interval 1000 --save-replay \
  --env.dr.enabled --encoder.enabled --amp.enabled

# 3. 导出 Actor + Encoder 双 ONNX
python -m q1_supermimic.scripts.export \
  --checkpoint env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/checkpoints/checkpoint_latest.pt \
  --output-onnx env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/q1_fleet_v1_actor.onnx \
  --output-encoder-onnx env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/q1_fleet_v1_encoder.onnx
```
