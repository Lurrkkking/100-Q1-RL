# 100-Q1-RL (`supermimic_ws`)

Q1 22-DoF 人形机器人 **SuperMimic Model-Based Velocity Tracking + LSGAN-AMP** 基础运控与多机持续学习工作区。

## 仓库结构

- `q1_supermimic/` — 独立扩展包（未改动上游仓库），包含 Q1 资产构建、全向速度跟踪环境、可微 Task Reward、`TaskWorldModelEnv`、左右镜像增强 LSGAN-AMP、BPTT Actor-Critic、全量 Checkpoint/Replay 持久化、评估/回放/ONNX 导出脚本及完整技术报告：
  - [Q1_TASK_RL_AUDIT.md](q1_supermimic/docs/Q1_TASK_RL_AUDIT.md)
  - [Q1_AMP_INTEGRATION_REPORT.md](q1_supermimic/docs/Q1_AMP_INTEGRATION_REPORT.md)
  - [Q1_SUPERMIMIC_TRAINING_REPORT.md](q1_supermimic/docs/Q1_SUPERMIMIC_TRAINING_REPORT.md)
- `supermimic/` — 上游 `HybridRobotics/supermimic` submodule（固定于已验证 commit）。
- `mjlab_research/` — 上游 `HybridRobotics/mjlab_research` submodule（固定于已验证 commit）。
- `env_supermimic.sh` — 环境路径与缓存重定向脚本。
- `env_runtime/` — 锁定依赖清单（`requirements_locked.txt`）、验证与吞吐压测脚本（`scripts/`）及精选 Q1 AMP 参考数据集（`datasets/q1_amp/`）；大型训练运行产物与缓存（`runs/`, `cache/`, `python/`）已通过 `.gitignore` 忽略。

## 快速开始

```bash
git clone --recursive https://github.com/Lurrkkking/100-Q1-RL.git
cd 100-Q1-RL
source env_supermimic.sh

# 训练（默认纯本体感知 2 输入接口 + 左右镜像 924-pair LSGAN-AMP）
python -m q1_supermimic.scripts.train \
  --output-root env_runtime/runs/p5_formal \
  --run-name q1_supermimic_amp_v3_3000 \
  --env.num-envs 4096 --buffer-size 256 --replay-ratio 24.0 \
  --max-iterations 3000 --wm-pretrain-iters 30 \
  --expl-noise-start 0.12 --expl-noise-end 0.02 --expl-noise-decay-iters 2000 \
  --log-interval 100 --eval-interval 300 --save-interval 1000 --save-replay --amp.enabled
```
