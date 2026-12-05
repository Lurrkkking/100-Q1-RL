# Mocap-Free State Estimation System Design (`MOCAP_FREE_STATE_ESTIMATION_DESIGN.md`)

> Branch: `fleet/state-estimation` (isolated worktree `/root/autodl-tmp/worktrees/supermimic_state_est`)
> Package: `q1_supermimic/src/q1_supermimic/state_estimation/` (`ESTIMATOR_PACKAGE_VERSION = "q1-stateest-0.1.0"`)
> Architectural boundary: **Zero edits** to V3 Actor, Slow/Fast Context Encoders, World Model (`Dynamics` / `FastLatentDynamics`), reward (`task_reward.py`), DR (`q1_dr.py`), or AMP (`amp_module.py`).

## 1. Design Principles & Non-Negotiable Constraints

1. **Strict decoupling from control policy**: The state estimator operates as an independent module (`state_estimation/`) consuming only deployable onboard sensors. It never shares weights with V3 Slow/Fast Context Encoders and never alters the Actor's 4×72D proprioceptive input.
2. **No GT or command shortcuts at runtime**:
   - No simulator GT root velocity, GT root pose, GT contact force, GT friction, or GT mass ever enters any deployable estimator (`E0`, `E1`, `E2`, `E3`).
   - Velocity commands `(cmd_x, cmd_y, cmd_wz)` are strictly excluded from estimator inputs to avoid command-tracking shortcuts.
   - Oracle-contact modes (`E0_oracle`, `E1_oracle`) are tagged `deployable=False` and used solely as simulation diagnostic upper bounds.
3. **Explicit provenance & uncertainty tracking**: Every reconstructed 57D trajectory carries field-level `Provenance` tags (`MEASURED_DIRECT`, `ESTIMATED_CAUSAL`, `ESTIMATED_OFFLINE_SMOOTHED`, `EPISODE_LOCAL_ODOM`, `GT_SIM`), `estimator_version`, per-axis velocity uncertainty (`v_b_std`), scalar `confidence`, contact probabilities, and per-field boolean `validity_mask`.
4. **Causal vs. Offline Smoothing boundary**:
   - **Online / Control / Context Encoder inputs**: strictly causal raw sensors only. Non-causal smoothed signals are forbidden from ever entering Actor or Slow/Fast Context Encoder histories.
   - **Offline WM supervision**: zero-phase episode-respecting smoothing (`adapter.offline_smooth_velocity`) is permitted *only* when building offline WM training targets, and is explicitly marked `is_causal=False` and `Provenance.ESTIMATED_OFFLINE_SMOOTHED`.
5. **Episode-local odometry sufficiency**: As proven in `Q1_SENSOR_AND_STATE_CONTRACT_AUDIT.md §4.6`, V3 WM dynamics and rewards are equivariant to world horizontal translation and yaw. Therefore `root_pos_xy` and `yaw` are reconstructed in an episode-local frame initialized to `(0, 0, yaw=0)` at every episode reset or data gap, while `root_pos_z` (height above flat ground) and roll/pitch (`g_b`) are kept absolute.

---

## 2. Estimator Architecture Progression (E0 → E1 → E2 → E3)

### 2.1 Kinematics & Contact Substrate (`q1_kinematics.py`, `contact.py`)
- **URDF-exact leg kinematics (`Q1LegKinematics`)**: Parses the canonical Q1 URDF (`q1_box_footcoll.urdf`, identical to `q1_asset.py`) in batched float64 torch on CPU with no MuJoCo runtime dependency. Computes pelvis-frame FK and analytic point Jacobians for all 4 foot collision spheres (`radius = 0.008 m`) per foot (`left_ankle_roll_link`, `right_ankle_roll_link`) plus the non-migrating `sole_center` point.
  - Verified against MuJoCo (`test_kinematics.py`, `ALL_PASS: true`): FK max error `7.09e-16 m`, Jacobian vs `mj_jac` `5.62e-16`, Jacobian vs central FD `8.57e-11`, no-slip body-velocity identity `3.61e-15 m/s`, default pose standing height `0.42300 m` (vs `0.42324 m` verified in `q1_asset.py:78`).
- **Contact point & sole migration handling (`foot_contact_geometry`)**: Computes per-sphere gravity-aligned bottom points `p_k + r * g_foot` and soft-min depth (`tau = 3 mm`) along IMU gravity `g_b`. This tracks heel-to-toe contact transitions smoothly without discrete jumps, while `p_sole` provides a non-migrating material point when position updates are used.
- **Deployable contact cues**:
  - *Kinematic geometry cue (`kinematic_contact_prob`)*: `sigmoid((margin - clearance) / scale)` with `margin = 15 mm`, `scale = 4 mm`, using only `q` and IMU roll/pitch (`requires_effort=False`). Achieves ~84% frame accuracy in sim.
  - *Quasi-static torque cue (`quasi_static_grf`)*: `F_ext = -(J J^T + 1e-9 I)^{-1} J tau_leg`. Verified in sim (stance mean 78.6 N vs swing −8.3 N, 75.4% accuracy), but tagged `requires_effort=True` because real Q1 `JointState.effort` semantics are `REAL_UNVERIFIED`.

### 2.2 E0 — Kinematic Floating-Base Velocity Estimator (`e0_kinematic.py`)
- Per-foot no-slip velocity in pelvis frame:
  $$v_{\text{base},b}^{(i)} = -\left(J_{c,i}(q)\,\dot{q}_{\text{leg},i} + \omega_b \times p_{c,i}(q)\right)$$
- **Multi-contact fusion & transitions**: Combines left/right feet by `w_i = p_contact_i * exp(-||v_i - v_prev||^2 / (2 sigma^2))` (`sigma = 0.35 m/s`), falling back to contact-only weights if consistency rejects both feet, and holding `v_prev` with exponential confidence decay (`hold_decay = 0.98`) during brief double-flight (`sum(w) < 0.05`).
- **Causal filtering**: First-order causal low-pass (`lpf_alpha = 0.10` at 200 Hz, selected on train split only) cuts high-frequency joint-velocity & impact noise from `0.099` to `0.062 m/s` on ID test.
- **Height**: Contact-weighted vertical depth `g_b · p_c` along IMU gravity.

### 2.3 E1 — Contact-Aided Error-State EKF (`e1_ekf.py`)
- **21-state error-state EKF** (Bloesch-style formulation, batched float64):
  - Nominal state: `p_w (3)`, `v_w (3)`, `R_wb ∈ SO(3)`, foot anchors `f_L, f_R (6)`, accel bias `b_a (3)`, gyro bias `b_g (3)`.
  - Error state (21D): `[δp, δv, δθ_body, δf_L, δf_R, δb_a, δb_g]`.
- **IMU propagation & specific force**: Explicitly separates specific force from world acceleration (`a_w = R_wb (f_pelvis - b_a) + [0, 0, -9.81]^T`) and supports static IMU extrinsic rotation `R_pelvis_imu` plus full lever-arm centripetal/Euler compensation (`f_pelvis = f_imu - ω̇ × r - ω × (ω × r)`). Verified to `0.0 m/s` residual in `test_estimators.py`.
- **Measurement model ablation finding (critical design insight)**:
  - Pure Bloesch foot-*position* updates (`meas_mode="pos"`) suffer from **heel-to-toe contact-point migration** across the 13 cm Q1 sole (`0.189–0.262 m/s` velocity RMSE even with fixed `sole_center`).
  - Switching to per-foot **material-point kinematic velocity updates** (`meas_mode="vel"`, `sigma_vel = 0.05 m/s`, `sigma_acc = 0.35`) plus flat-ground height updates (`sigma_hkin = 0.01 m`) and AHRS gravity-direction roll/pitch pseudo-measurement (`sigma_ahrs = 0.03`) cuts nominal RMSE by **4×** (`0.262 → 0.045 m/s`) while preserving full IMU inertial bridging during double-flight and bias estimation.
- **Slip & inconsistency rejection**: Per-foot Mahalanobis `chi^2` gating (`gate_chi2 = 16.27`, 99.9% for 3 DoF) rejects inconsistent / slipping feet (`n -> 1e4`) and halves E1's scalar confidence on slip steps. Train-split ablation showed removing gating degrades E1 from `0.042` to `0.233 m/s`.
- **Robustness to gaps/resets**: Automatic re-initialization on `reset=True` or timestamp jumps `dt > max_gap_s (50 ms)`; safe no-op propagation on duplicate or non-monotonic timestamps (`dt <= 0`). Verified in `test_estimators.py`.

### 2.4 E2 — Independent Learned Causal Velocity Estimator (`e2_learned.py`)
- **Architecture**: Compact 4-layer dilated causal TCN (`channels=64`, `kernel=3`, `dilations=(1, 2, 4, 8)`, receptive field = 31 frames = 0.62 s at 50 Hz; 2-layer MLP head). Completely independent from V3 Slow/Fast encoders (~60.4k params for 97D, ~56.2k params for 75D; `0.35–0.38 ms` single-thread CPU latency).
- **Inputs (strictly deployable, NO command, NO GT)**:
  - `E2_w32_97d` / `E2_w16_97d`: 32 or 16 frames of V3's 97D raw sensor contract (`[g_b(AHRS) 3, gyro 3, q-q_def 22, dq 22, action 22, mean_torque 22, imu_acc 3]`).
  - `E2_w32_75d` (**effort-free variant**): 32 frames of strictly verified real-Q1 signals (75D, drops the `REAL_UNVERIFIED` 22D torque channel).
- **Outputs & loss**:
  - 3D body velocity `v_b` (MSE loss).
  - Heteroscedastic per-axis log-variance `log σ^2` (detached-mean Gaussian NLL loss, weight `0.1`, preventing variance gaming of the mean).
  - Per-foot contact logits `c_L, c_R` (BCE loss, weight `0.05`) — also used to weight kinematic foot depth for sub-millimeter (`0.8 mm`) root height reconstruction!
- **Training split**: Strictly trained ONLY on `train` episodes of the 6 ID presets under clean + nominal + heavy sensor noise. All 2 standard held-out presets, all 4 extreme OOD presets (ice, 3.5 kg torso, asym limbs, combined), and all DynSwitch trajectories are 100% unseen during E2 training.

### 2.5 E3 — Uncertainty-Weighted Physics + Learned Fusion (`runners.py`)
Benchmarking E0/E1/E2 revealed two complementary failure modes on extreme OOD ice/combined regimes:
1. Physical `E1_ckf` lags / underestimates along-command velocity under sustained slip (`-0.045 m/s` bias on ice) and can drift if kinematic contact fails under severe stumbling (`0.237 m/s` on extreme combined).
2. Learned `E2` handles slip and sensor delay dramatically better (`0.034–0.047 m/s`), **but** exhibits an implicit gait-to-velocity command shortcut on unseen ice (`+0.205` pull with torque, `+0.469` pull without torque).

We therefore evaluated two E3 hybrids:
- `E3_lcontact_ekf` (E2 50 Hz learned contact fed into 200 Hz E1 EKF): underperforms on rapid transients (`0.169 m/s` on DynSwitch) because 50 Hz zero-order-held contact lags fast 5 ms touchdown events.
- **`E3_fusion` (inverse-variance fusion of E1 + E2)**: weights `v_E1` and `v_E2` per axis using E1's slip-inflated variance (`cov_v_b / max(conf_E1, 0.1)`) and E2's calibrated heteroscedastic variance (`exp(logvar)`). Result: achieves the **best overall accuracy** across ID (`0.026 m/s`), DynSwitch (`0.031 m/s`), ice (`0.031 m/s`), and heavy 3.5 kg (`0.027 m/s`), while **eliminating 75–89% of E2's implicit command-shortcut pull** on ice (`+0.051` vs `+0.205/+0.469`)!

---

## 3. REAL_EST → 57D State Adapter (`adapter.py`)

To satisfy V3's 57D full-state contract (`[root_pos(3), root_quat(4), qj(22), root_lin_vel_w(3), root_ang_vel_w(3), vj(22)]`) without contradicting WM's `0.01 m` `root_pos` nominal-error loss:

1. **Kinematics-consistent episode-local integration (`integrate_episode_local_pose`)**:
   - Removes arbitrary vendor AHRS yaw to obtain zero-yaw roll/pitch `R_rp`.
   - Initializes episode-local `(p_x, p_y, yaw) = (0, 0, 0)` on every episode reset or data gap (`dt > 50 ms`).
   - Integrates `yaw` from body gyro and `(p_x, p_y)` from `R_wb @ v_b_est` using V3's exact semi-implicit substep weighting `c = 0.625`, ensuring `p_{t+1} - p_t` is 100% consistent with `v_t, v_{t+1}`.
   - Sets `p_z = z_est` (ground-referenced stance depth) so height, `double_flight`, and `base_height` rewards stay anchored to the floor.
2. **Metadata & validity schema (`EstimatedStateBundle`)**:
   - `full_state_57`: `(B, T, 57)` tensor matching `Q1VelocityEnv.get_full_state()`.
   - `v_b_std`: `(B, T, 3)` per-axis 1-sigma uncertainty [m/s].
   - `confidence`: `(B, T)` scalar confidence in `[0, 1]` (used for confidence-weighted WM loss in Arm D).
   - `validity_mask`: per-field boolean masks (`joints`, `imu`, `root_lin_vel`, `root_height`) gating finite checks, kinematic bounds (`0.10 < z < 0.85 m`, `||v|| < 5 m/s`), and reinit transients.
   - `provenance`: explicit per-block dictionary distinguishing `MEASURED_DIRECT`, `ESTIMATED_CAUSAL`, `ESTIMATED_OFFLINE_SMOOTHED`, and `EPISODE_LOCAL_ODOM`.

---

## 4. Real-World Integration Readiness & Optional LuMo Sync Pipeline

```mermaid
flowchart LR
    A["Raw Onboard Logs<br/>(HAL Joint 850Hz, IMU 500Hz,<br/>Cmd 200Hz; local steady_clock)"] --> B["Timestamp Alignment<br/>& Wire->Canonical Remap<br/>(Ignore drifting header.stamp)"]
    B --> C["Deployable Sensor Frame<br/>(50Hz 97D/75D + 200Hz sub-rate)"]
    C --> D1["Online Causal Estimator<br/>(E1 / E2 / E3_fusion)"]
    C --> D2["Offline Zero-Phase Smoother<br/>(WM labels ONLY; NEVER Actor/Enc)"]
    D1 --> E["57D State Adapter<br/>(+ provenance, version, cov, mask)"]
    D2 --> E
    E --> F["Fleet Replay Adapter<br/>(state + raw 97D enc + action + mask)"]
    G["Optional LuMo Mocap<br/>(Offline tau~0.28s delay alignment)"] -.->|"Independent Validation & Calibration ONLY"| E
```

### Real-World Deployment Checklist & Boundaries
1. **Clock alignment**: Because real Q1 firmware `header.stamp` drifts `+6.6 s` (joints) / `+7.7 s` (IMU) with `meas_stamp=0` and `sequence=0`, the real ingestion pipeline MUST key all streams by onboard monotonic receive time (`steady_clock` `int64` ns), interpolate joint/IMU streams onto a uniform 200 Hz grid, and log raw source stamps strictly as diagnostic metadata.
2. **Full-rate logging upgrade**: Current onboard trace decimates joint/IMU CDR by 10× (~70–88 Hz). Before fleet data collection, onboard logging must record full-rate (≥200 Hz) `JointStateArray`, `Imu`, and `JointCommandArray` without modifying control loops.
3. **Optional LuMo synchronization mode**: For lab calibration/validation sessions, LuMo rigid-body streams (recorded via `MocapDrainBuffer` without `ZMQ_CONFLATE`) are aligned offline against onboard gyro/accel via cross-correlation (`τ ≈ 0.28 s`), converted to pelvis pose with calibrated extrinsics, and saved under a separate `lumo_ref/*` namespace (`Provenance.MEASURED_DIRECT` / external reference) — **never** merged into `ESTIMATED_*` channels or fed to the estimator.
4. **Effort-free fallback path**: Until real Q1 `JointState.effort` is physically verified, real-robot deployment can run **`E3_fusion_75d`** (E1 + `E2_w32_75d`), which achieves `0.027 m/s` on ID and `0.035 m/s` on ice with **zero dependency on `effort`**, upgrading to `E3_fusion_97d` once torque calibration completes.
