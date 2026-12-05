# Mocap-Free State Estimation Benchmark Report (`STATE_ESTIMATION_BENCHMARK_REPORT.md`)

> Dataset: `env_runtime/runs/state_estimation/dataset_v1` (collected with frozen Fleet V3 `checkpoint_it10000.pt`; 12 physical regimes × 2 policy-observation variants = 24 runs, 1,488 episodes × 10 s @ 200 Hz physics / 50 Hz control).
> Splits: strictly episode- & regime-level (no frame-level leakage). E0/E1 hyper-parameters were selected on `train` of ID presets only; E2 was trained strictly on `train` of the 6 ID presets (`nominal`, `friction_low`, `friction_high`, `torso_payload`, `arm_payload`, `leg_payload`). All 2 standard held-out presets, 4 extreme OOD presets, and DynSwitch episodes are **100% unseen** by every estimator.
> Evaluation ground truth: Simulator GT (`gt/*`), identical held-out trajectories across all estimators. Raw output: `env_runtime/runs/state_estimation/benchmark_results.json`.

---

## 1. Unit Verification & Kinematics Mathematical Checks

| Suite | Key Verified Quantities | Result |
|---|---|---|
| `test_kinematics.py` (200 random poses vs MuJoCo) | Joint order == canonical; FK max err `7.09e-16 m`; Analytic `J` vs `mj_jac` `5.62e-16`; Analytic `J` vs central FD `8.57e-11`; No-slip body-vel formula err `3.61e-15 m/s`; L/R mirror sym max `1.54e-5 m` (matches URDF asymmetry); Static `v = 0.0`; Default pose height `0.42300 m` (sim `0.42324 m`) | **`ALL_PASS`** |
| `test_estimators.py` | E1 static tilted gravity residual `9.2e-18 m/s`; Lever-arm centripetal compensation `0.0 m/s` (vs `0.072 m/s` uncompensated); 250 ms gap & reset reinit + duplicate/backward `dt<=0` stability; 57D Adapter `compute_gencoord_state` round-trip `< 3.6e-8`; Offline smoother zero bleed across episode boundary (`1.1e-16`) | **`ALL_PASS`** |

---

## 2. Overview: Horizontal Velocity RMSE (`vxy_rmse` [m/s]) Across All 11 Held-Out Groups

| Evaluation Group (`n` trajs) | `E0_raw` | `E0_lpf` | `E0_oracle`* | `E1_ckf` | `E1_oracle`* | `E2_w32_97d` | `E2_w16_97d` | `E2_w32_75d`† | `E3_lc_ekf` | `E3_fus_97d` | `E3_fus_75d`† |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `id_test_clean` (168) | 0.0992 | 0.0617 | 0.0482 | 0.0445 | 0.0427 | 0.0319 | 0.0315 | 0.0321 | 0.0637 | **0.0263** | 0.0268 |
| `id_test_nominal_noise` (168) | 0.0994 | 0.0615 | 0.0483 | 0.0447 | 0.0429 | 0.0321 | 0.0318 | 0.0322 | 0.0633 | **0.0264** | 0.0268 |
| `id_test_heavy_noise` (168, +10ms IMU lag) | 0.1419 | 0.0663 | 0.0559 | 0.0823 | 0.0699 | 0.0351 | 0.0355 | 0.0344 | 0.0948 | 0.0322 | **0.0319** |
| `dynswitch_nominal_noise` (96) | 0.1229 | 0.0765 | 0.0584 | 0.0442 | 0.0418 | 0.0341 | 0.0327 | 0.0334 | 0.1686 | 0.0309 | **0.0293** |
| `heldout_low_friction` (56) | 0.1256 | 0.0739 | 0.0637 | 0.0582 | 0.0467 | 0.0236 | **0.0232** | 0.0239 | 0.0804 | **0.0232** | 0.0233 |
| `heldout_heavy_combined` (56) | 0.1135 | 0.0691 | 0.0632 | 0.0481 | 0.0476 | 0.0350 | 0.0363 | 0.0375 | 0.0816 | **0.0306** | 0.0330 |
| `ood_ice_friction` μ=0.25 (56) | 0.1784 | 0.0840 | 0.0770 | 0.0764 | 0.0640 | 0.0335 | 0.0351 | 0.0394 | 0.0866 | **0.0309** | 0.0351 |
| `ood_ice_heavy_noise` (56) | 0.2169 | 0.0896 | 0.0824 | 0.0953 | 0.0976 | 0.0355 | 0.0371 | 0.0393 | 0.0918 | **0.0351** | 0.0363 |
| `ood_heavy_torso_3p5kg` (56) | 0.1009 | 0.0603 | 0.0566 | 0.0423 | 0.0421 | 0.0307 | 0.0285 | 0.0263 | 0.0856 | 0.0265 | **0.0232** |
| `ood_asym_limb_heavy` (56) | 0.1088 | 0.0673 | 0.0495 | 0.1005 | 0.0549 | 0.0384 | 0.0355 | 0.0339 | 0.0799 | 0.0356 | **0.0321** |
| `ood_extreme_combined` μ=0.30+heavy (56) | 0.1424 | 0.0785 | 0.0749 | 0.2371 | 0.0682 | **0.0474** | 0.0484 | 0.0570 | 0.0787 | 0.0520 | 0.0584 |

*\*`E0_oracle` and `E1_oracle` use simulator GT contacts (simulation diagnostic upper bounds only; `deployable=False`).*
*†`E2_w32_75d` and `E3_fus_75d` drop the 22D motor torque channel (`requires_effort=False`), relying strictly on real-Q1 verified signals.*

---

## 3. Detailed Kinematic, Pose, Contact-Switch, Slip, Drift & Displacement Metrics

### 3.1 In-Distribution Held-Out (`id_test_nominal_noise`, 168 trajs)

| Estimator | `vx/vy/vz` RMSE [m/s] | `vx/vy/vz` MAE [m/s] | `vx/vy/vz` Bias [m/s] | `vxy` P95 [m/s] | Dir MAE [deg] | Switch `vxy` [m/s] | Slip `vxy` [m/s] | Stand Drift [m/s] | Disp 0.16s / 0.48s [m] | Height [mm] | Ori RP [deg] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E0_kin_lpf` | 0.045 / 0.042 / 0.036 | 0.028 / 0.027 / 0.024 | −0.007 / −0.000 / −0.003 | 0.123 | 4.7 | 0.075 | 0.084 | 0.017 | 0.009 / 0.024 | 1.9 | 0.81 |
| `E1_ckf` | 0.031 / 0.032 / 0.022 | 0.018 / 0.019 / 0.013 | −0.002 / −0.001 / −0.004 | 0.102 | 3.5 | 0.050 | 0.068 | 0.020 | 0.010 / 0.017 | 2.4 | **0.69** |
| `E2_w32_97d` | 0.024 / 0.021 / 0.020 | 0.015 / 0.014 / 0.012 | −0.000 / +0.000 / +0.001 | 0.065 | 2.8 | 0.039 | 0.031 | 0.015 | 0.004 / 0.010 | **0.8** | 0.81 |
| `E2_w32_75d` | 0.023 / 0.022 / 0.021 | 0.015 / 0.015 / 0.013 | −0.000 / +0.001 / +0.000 | 0.065 | 2.8 | 0.038 | 0.030 | **0.013** | 0.004 / 0.010 | **0.8** | 0.81 |
| `E3_fusion_97d` | **0.019 / 0.019 / 0.017** | **0.013 / 0.013 / 0.010** | −0.001 / +0.000 / +0.000 | **0.053** | **2.4** | **0.032** | **0.029** | **0.013** | **0.003 / 0.008** | 1.3 | 0.81 |

### 3.2 Hard Regimes: Ice (`ood_ice_friction`), Heavy (+3.5 kg), Extreme Combined & DynSwitch

| Regime | Estimator | `vx/vy/vz` RMSE [m/s] | `vxy` P95 [m/s] | Dir [deg] | Switch `vxy` | Severe Slip `vxy` | Disp 0.16s / 0.48s [m] | Height [mm] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`ood_ice_friction`** (μ=0.25) | `E0_kin_lpf` | 0.058 / 0.060 / 0.032 | 0.157 | 7.3 | 0.096 | 0.103 | 0.013 / 0.036 | 1.6 |
| | `E1_ckf` | 0.056 / 0.051 / 0.028 | 0.123 | 6.4 | 0.099 | 0.095 | 0.014 / 0.026 | 2.6 |
| | `E2_w32_97d` | 0.024 / 0.023 / 0.022 | 0.063 | 3.6 | 0.041 | 0.036 | 0.004 / 0.010 | **0.9** |
| | `E2_w32_75d` | 0.026 / 0.029 / 0.024 | 0.075 | 3.7 | 0.045 | 0.045 | 0.005 / 0.014 | **0.9** |
| | `E3_fusion_97d` | **0.021 / 0.022 / 0.020** | **0.059** | **3.2** | **0.036** | **0.035** | **0.004 / 0.009** | 1.4 |
| **`ood_heavy_torso_3p5kg`** | `E1_ckf` | 0.032 / 0.027 / 0.018 | 0.098 | 3.1 | 0.042 | 0.058 | 0.010 / 0.017 | 2.1 |
| | `E2_w32_97d` | 0.024 / 0.019 / 0.017 | 0.059 | 3.2 | 0.037 | 0.028 | 0.004 / 0.011 | **0.6** |
| | `E3_fusion_75d` | **0.018 / 0.015 / 0.015** | **0.044** | **2.6** | **0.029** | **0.025** | **0.003 / 0.007** | 1.2 |
| **`ood_extreme_combined`** | `E0_kin_lpf` | 0.057 / 0.054 / 0.032 | 0.147 | 10.1 | 0.082 | 0.098 | 0.012 / 0.033 | 1.5 |
| | `E1_ckf` / `E1_oracle`* | 0.228 / 0.066 / 0.027 (oracle: 0.053/0.043) | 0.151 | 12.2 | 0.378 | 0.191 | 0.037 / 0.104 | 2.3 |
| | `E2_w32_97d` | **0.035 / 0.031 / 0.026** | 0.088 | 5.5 | **0.056** | 0.049 | **0.006 / 0.014** | **0.8** |
| | `E3_fusion_97d` | 0.044 / **0.028 / 0.022** | **0.076** | **4.8** | 0.069 | **0.047** | **0.006 / 0.014** | 1.2 |
| **`dynswitch_nominal_noise`** | `E1_ckf` | 0.034 / 0.028 / 0.019 | 0.100 | 4.1 | 0.045 | 0.064 | 0.005 / 0.011 | 2.7 |
| | `E2_w32_97d` | 0.025 / 0.023 / 0.022 | 0.070 | 3.5 | 0.036 | 0.037 | 0.004 / 0.011 | **0.8** |
| | `E3_fusion_75d` | **0.022 / 0.020 / 0.017** | **0.057** | **2.9** | **0.031** | **0.035** | **0.003 / 0.008** | 1.4 |

> [!WARNING]
> **Why `E1_ckf` spikes on `ood_extreme_combined` (`0.237 m/s` vs `E1_oracle` `0.068 m/s`)**: Under simultaneous low friction (`μ=0.30`) and heavy asymmetric loading, severe stumbling causes kinematic foot-height contact detection (`geom_margin=15 mm`) to misclassify stance and triggers sustained Mahalanobis `chi^2` rejections, leaving the EKF in pure open-loop inertial integration. Under `E3_fusion`, E1's inflated covariance + slip confidence drop automatically shifts weight to E2, keeping `vxy_rmse = 0.052 m/s` and `P95 = 0.076 m/s`.

---

## 4. Command-Shortcut Audit & Uncertainty Calibration (Critical Safety Checks)

### 4.1 Command-Shortcut Audit (When Robot Underperforms Command: `||v_gt|| < 0.7 ||cmd||`, `||cmd|| > 0.25`)
We measure:
- **`pull`**: mean projection `(v_est - v_gt) · (cmd - v_gt) / ||cmd - v_gt||^2` (`0` = unbiased, `+1` = predicts unachieved command).
- **`closer_cmd`**: fraction of underperforming frames where `||v_est - cmd|| < ||v_est - v_gt||`.

| Regime | Metric | `E0_kin_lpf` | `E1_ckf` | `E2_w32_97d` | `E2_w32_75d` | `E3_fusion_97d` | `E3_fusion_75d` |
|---|---|---:|---:|---:|---:|---:|---:|
| `id_test_nominal_noise` | `pull` / `closer_cmd` | −0.300 / 0.0% | −0.015 / 0.9% | −0.022 / 1.0% | −0.012 / 1.5% | **−0.015 / 0.3%** | **−0.008 / 0.4%** |
| **`ood_ice_friction`** | `pull` / `closer_cmd` | −0.688 / 0.1% | −0.274 / 2.0% | +0.205 / 12.5% | **+0.469 / 46.6%** | **+0.051 / 1.6%** | +0.242 / 14.3% |
| **`ood_extreme_combined`** | `pull` / `closer_cmd` | −0.584 / 0.1% | −0.257 / 6.0% | +0.299 / 31.1% | **+0.438 / 41.8%** | **+0.087 / 11.9%** | +0.148 / 18.6% |

**Direct diagnostic on `ood_ice_friction` underperforming frames** (`n=644`, mean `||cmd|| = 0.325 m/s`, actual GT speed along command = `0.188 m/s`):
- `E0_kin_lpf`: `0.103 m/s` (`−0.085` lag/slip bias)
- `E1_ckf`: `0.143 m/s` (`−0.045` lag/slip bias)
- `E2_w32_75d` (no torque): `0.244 m/s` (`+0.056` — pulled toward command even without command input!)
- `E2_w32_97d` (with torque): `0.212 m/s` (`+0.025` — torque halves the implicit gait-to-velocity shortcut!)
- **`E3_fusion_97d`**: **`0.193 m/s`** (`+0.006 m/s` from GT `0.188`, RMSE `0.043 m/s`!) — complementary physical + learned biases nearly cancel.

### 4.2 Uncertainty Calibration & Low-Covariance Overconfidence Under Slip

| Estimator | `ρ_spearman(std, err)` (ID / DynSw / Ice / Extr) | Overall `2σ` Coverage (ID / Ice / Extr) | Severe-Slip `2σ` Coverage (ID / Ice / Extr) | Slip `mean_std` vs `mean_err` (Ice) |
|---|---:|---:|---:|---:|
| `E1_ckf` | 0.19 / **−0.44** / 0.18 / 0.18 | 91.2% / 84.7% / 83.4% | **74.0% / 73.5% / 73.1%** | `0.045` vs `0.062` (under-estimates!) |
| `E2_w32_97d` | **0.71 / 0.62 / 0.61 / 0.49** | **97.1% / 93.1% / 90.0%** | **97.4% / 91.9% / 89.2%** | `0.028` vs `0.030` (well-calibrated) |
| `E3_fusion_97d` | 0.64 / 0.52 / 0.54 / 0.41 | 96.7% / 90.7% / 88.4% | 93.8% / 87.2% / 84.8% | `0.026` vs `0.029` (well-calibrated) |

**Key takeaway**: `E1_ckf` covariance stays nearly constant (`0.043–0.046 m/s`) even during severe ice slip (`0.062–0.078 m/s`), proving empirically that **low EKF covariance cannot be trusted as proof of correctness under systematic slip**. E2's heteroscedastic uncertainty head correlates strongly (`ρ = 0.49–0.71`) with true error across all regimes.

---

## 5. V3 Task Reward Fidelity (`compute_q1_task_reward`: GT 57D vs Estimated 57D)

| Regime | Estimator | `track_lin_vel` MAE | `track_lin_vel` Pearson `r` | `track_lin_vel` Traj Kendall `τ` | `total_reward` MAE | `total_reward` Traj Kendall `τ` | `feet_slip_soft` (GT → Est) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`id_test_nominal_noise`** | `E0_kin_lpf` | 0.00476 | 0.909 | 0.529 | 0.00515 | 0.819 | −0.00178 → −0.00183 |
| | `E1_ckf` | 0.00247 | 0.936 | 0.792 | 0.00315 | 0.935 | −0.00178 → −0.00209 |
| | `E2_w32_97d` | 0.00144 | 0.974 | 0.900 | 0.00191 | 0.950 | −0.00178 → −0.00178 |
| | `E2_w32_75d` | 0.00144 | 0.974 | 0.907 | 0.00191 | 0.952 | −0.00178 → −0.00179 |
| | **`E3_fusion_97d`** | **0.00121** | **0.984** | **0.917** | **0.00170** | **0.961** | −0.00178 → −0.00193 |
| **`ood_ice_friction`** | `E0_kin_lpf` | 0.00738 | 0.686 | 0.448 | 0.00759 | 0.842 | −0.00191 → −0.00170 |
| | `E1_ckf` | 0.00383 | 0.646 | 0.453 | 0.00499 | 0.927 | −0.00191 → −0.00214 |
| | `E2_w32_97d` | **0.00128** | 0.879 | 0.764 | **0.00166** | 0.945 | −0.00191 → −0.00190 |
| | `E2_w32_75d` | 0.00167 | 0.787 | 0.597 | 0.00197 | 0.931 | −0.00191 → −0.00191 |
| | **`E3_fusion_97d`** | 0.00130 | **0.894** | **0.835** | 0.00170 | **0.948** | −0.00191 → −0.00200 |
| **`ood_extreme_combined`** | `E0_kin_lpf` | 0.00753 | 0.574 | 0.527 | 0.00786 | 0.778 | −0.00195 → −0.00181 |
| | `E1_ckf` | 0.00961 | 0.210 | 0.677 | 0.01402 | 0.896 | −0.00195 → −0.00262 |
| | `E2_w32_97d` | **0.00198** | **0.770** | 0.723 | **0.00234** | 0.943 | −0.00195 → −0.00198 |
| | **`E3_fusion_97d`** | 0.00230 | 0.559 | **0.806** | 0.00272 | 0.931 | −0.00195 → −0.00205 |

Note: `base_height` reward bias is `< 1e-5` across all estimators thanks to `0.6–2.7 mm` height RMSE. On `E0_kin_lpf`, `feet_slip_soft` is systematically optimistic on ice (`−0.00170` vs GT `−0.00191`), confirming the no-slip circularity warning from our audit.

---

## 6. Single-Thread CPU Inference Latency

Measured on 1 CPU thread (`torch.set_num_threads(1)`, single robot `B=1`, Python float64 for E0/E1 and float32 for E2; control budget = `20.0 ms` at 50 Hz):

| Estimator | Params | Latency / 200 Hz substep | Latency / 50 Hz ctrl step | % of 20 ms Budget |
|---|---:|---:|---:|---:|
| `E0` (PyTorch float64) | 0 | 0.123 ms | 0.493 ms | 2.5% |
| `E1` (PyTorch float64 21×21 EKF) | 0 | 1.234 ms | 4.935 ms | 24.7% (<0.1 ms in C++ Eigen) |
| `E2_w32_97d` | 60,424 | — | 0.379 ms | 1.9% |
| `E2_w16_97d` | 60,424 | — | 0.346 ms | 1.7% |
| `E2_w32_75d` (no torque) | 56,200 | — | 0.366 ms | 1.8% |
| `E3_fusion` (E1 + E2) | 60,424 | — | ~5.31 ms (~0.5 ms C++) | 26.6% |

---

## 7. Acceptance Gate Decision Before P2 (WM Compatibility)

- **PASS**: `E1_ckf` (`0.045 m/s` ID, `0.010 m` 0.16s displacement), `E2_w32_97d` (`0.032 m/s` ID, `0.034 m/s` ice, `0.004 m` 0.16s displacement), and `E3_fusion_97d` (`0.026 m/s` ID, `0.031 m/s` ice, `0.003 m` 0.16s displacement, `+0.051` ice command-pull, `τ = 0.917/0.835/0.806` reward ranking) all meet the precision and latency requirements to proceed to P2 WM Compatibility testing.
- **Hardware caveat**: `E2_w32_75d` / `E3_fusion_75d` prove we are **not** hard-blocked by real Q1's `REAL_UNVERIFIED` `effort` field on nominal/heavy/DynSwitch regimes, **but** verifying `effort` (or adding real-robot torque calibration) significantly reduces command-shortcut pull on unseen extreme ice (`+0.469 → +0.205` for E2; `+0.242 → +0.051` for E3).
