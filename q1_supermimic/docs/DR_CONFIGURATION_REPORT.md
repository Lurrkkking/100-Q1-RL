# Q1 SuperMimic Moderate Domain Randomization 配置与物理审计报告（P5）

> 实现文件：[q1_dr.py](file:///root/autodl-tmp/supermimic_ws/q1_supermimic/src/q1_supermimic/env/q1_dr.py)，物理参数标定严格依据原只读 Q1 URDF（`q1_box_footcoll.urdf`，总质量 **`16.344 kg`**，身高 `~0.8 m`）。

---

## 1. Q1 标称动力学基线审计（源自 MuJoCo 编译模型）

| 关键刚体 / 几何 | 标称质量 (`kg`) | 标称质心 `body_ipos` (`m`) | 标称主惯量 `body_inertia` (`kg·m²`) | 标称切向摩擦 |
|---|---:|---|---|---:|
| `pelvis` | `1.7031` | `[+0.0016, 0.0000, +0.0480]` | `[0.004133, 0.002893, 0.002452]` | — |
| `torso_link` | `4.4151`（注：fusestatic 合并前；MuJoCo 场景编译态 `4.079 kg`） | `[-0.0099, -0.0002, +0.1253]` | `[0.030383, 0.026984, 0.011877]` | — |
| `left / right_elbow_link` | `0.3126 / 0.3109` | `[+0.0984, ∓0.0022, -0.0057]` | `[0.001587, 0.001551, 0.000161]` | — |
| `left / right_knee_link` | `1.1974 / 1.1960` | `[+0.0063, ±0.0014, -0.0434]` | `[0.003395, 0.003365, 0.000799]` | — |
| `left / right_ankle_roll_link`（各 5 碰撞体） | `0.3425` | `[+0.0261, 0.0000, -0.0230]` | `[0.000814, 0.000778, 0.000141]` | **`0.80`** |

---

## 2. 物理一致的负载合成实现（非粗暴缩放质量标量）

对于躯干、左/右手臂与左/右腿部附加负载，`compose_rigid_body_payload()` 严格按照刚体力学**平行轴定理**与特征值分解联合更新 `(body_mass, body_ipos, body_inertia, body_iquat)`：
1. 将原连杆主惯量 $(I_0, q_0)$ 旋转回连杆坐标系得到完整 $3\times 3$ 惯量张量 $\mathbf{I}_0 = \mathbf{R}_0 \operatorname{diag}(I_0)\mathbf{R}_0^\top$；
2. 将附加负载建模为已知尺寸 $(l_x, l_y, l_z)$ 的均质长方体刚体（自身惯量 $\mathbf{I}_p = \frac{1}{12} m_p \operatorname{diag}(l_y^2+l_z^2, l_x^2+l_z^2, l_x^2+l_y^2)$），挂接于连杆系位置 $\mathbf{r}_p$；
3. 精确计算合成总质量 $m' = m_0 + m_p$、合成质心 $\mathbf{c}' = (m_0\mathbf{c}_0 + m_p\mathbf{r}_p)/m'$ 与关于 $\mathbf{c}'$ 的完整惯量张量：
   $$\mathbf{I}' = \mathbf{I}_0 + m_0(\|\mathbf{d}_0\|^2 \mathbf{I}_3 - \mathbf{d}_0\mathbf{d}_0^\top) + \mathbf{I}_p + m_p(\|\mathbf{d}_p\|^2 \mathbf{I}_3 - \mathbf{d}_p\mathbf{d}_p^\top)$$
4. 对 $\mathbf{I}'$ 做对称特征分解并校正右手系（$\det \mathbf{R}' = +1$），写回 MuJoCo Warp 扩展字段 `body_mass / body_ipos / body_inertia / body_iquat`，随后调用 `sim.recompute_constants(FIXED | KIN0 | INERT0)` 同步刷新 `body_subtreemass` 与 `invweight0`。

---

## 3. 训练期 Moderate DR 参数表与环境分组配比

- **采样时机**：`randomize_on_reset = False`（默认**每环境固定动力学属性**，4096 个环境构成多台不同物理属性的机器人车队，避免跨回合频繁跳变并匹配慢变负载场景）。
- **环境分组配比**（实测 4096 envs 分布写入 `config.json`）：
  - **`20%` Nominal**：完全标称 Q1；
  - **`40%` 单因素变化**（5 项均分各 ~8%）：单变摩擦 / 单变基座 CoM / 单变躯干负载 / 单变手臂负载 / 单变腿部负载（最大化 Encoder 可辨识性）；
  - **`40%` 多因素组合**：5 因素同时在训练范围内随机组合。

| DR 因素 | 作用对象 | 标称值 | 训练分布与范围 | 负载几何尺寸 (`m`) |
|---|---|---|---|---|
| 1. 足底摩擦 | 双脚全部 10 个碰撞体（同环境共享） | `0.80` | `Uniform(0.45, 1.25)` | — |
| 2. 基座 CoM 偏置 | `pelvis.body_ipos`（加性） | `[0, 0, 0]` | `dx∈[-0.025,+0.025]`, `dy∈[-0.015,+0.015]`, `dz∈[-0.020,+0.020]` m | — |
| 3. 躯干附加负载 | `torso_link`（质+心+惯量） | `0.0 kg` | `m∈[0.0, 2.0] kg`（最高 +12% 整机重），位置 `x∈[-0.06,0.06], y∈[-0.03,0.03], z∈[0.06,0.18]` m | `0.16×0.14×0.18` |
| 4. 左/右臂附加负载 | `left/right_elbow_link`（左右独立，支持非对称） | `0.0 kg` | 每侧 `m∈[0.0, 0.45] kg`，位置 `x∈[0.12, 0.22]` m | `0.08×0.06×0.06` |
| 5. 左/右腿附加负载 | `left/right_knee_link`（左右独立，支持非对称） | `0.0 kg` | 每侧 `m∈[0.0, 0.60] kg`，位置 `z∈[-0.14, -0.02]` m | `0.08×0.08×0.16` |

### 明确排除项（首版严禁加入）
- 不含 Action Delay、Motor Strength DR、PD Gain DR、Encoder Bias DR、随机瞬时 Root Velocity Push 与复杂地形。
- 所有 DR 参数仅保存在 `env.dr` 离线元数据中，**绝不进入 Encoder、Dynamics、Actor 或 Critic**。

---

## 4. 独立评测预设与未见（Held-out）动力学工况

| 评测预设 | 摩擦 | 基座 CoM 偏置 (`m`) | 躯干负载 | 左/右臂负载 | 左/右腿负载 | 分布内外 |
|---|---:|---|---:|---:|---:|---|
| `nominal` | `0.80` | `(0, 0, 0)` | `0.0 kg` | `0 / 0 kg` | `0 / 0 kg` | 标称 |
| `friction_low` | `0.50` | `(0, 0, 0)` | `0.0 kg` | `0 / 0 kg` | `0 / 0 kg` | 域内 |
| `friction_high` | `1.20` | `(0, 0, 0)` | `0.0 kg` | `0 / 0 kg` | `0 / 0 kg` | 域内 |
| `torso_payload` | `0.80` | `(+0.015, 0, 0)` | `1.80 kg` | `0 / 0 kg` | `0 / 0 kg` | 域内 |
| `arm_payload` | `0.80` | `(0, 0, 0)` | `0.0 kg` | `0.42 / 0.15 kg` | `0 / 0 kg` | 域内（非对称） |
| `leg_payload` | `0.80` | `(0, 0, 0)` | `0.0 kg` | `0 / 0 kg` | `0.55 / 0.20 kg` | 域内（非对称） |
| **`heldout_low_friction`** | **`0.35`** | `(0, 0, 0)` | `0.0 kg` | `0 / 0 kg` | `0 / 0 kg` | **严格未见（低于下界）** |
| **`heldout_heavy_combined`** | **`0.40`** | `(+0.025,-0.012,+0.015)` | **`2.40 kg`** | **`0.55 / 0 kg`** | **`0 / 0.70 kg`** | **严格未见（+3.65 kg = +22% 整机重 + 非对称四肢 + 低摩擦组合）** |
