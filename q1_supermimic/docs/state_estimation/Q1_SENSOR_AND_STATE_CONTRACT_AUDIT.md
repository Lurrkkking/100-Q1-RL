# Q1 Sensor & State Contract Audit (Mocap-free State Estimation Track)

> Branch `fleet/state-estimation` (worktree `/root/autodl-tmp/worktrees/supermimic_state_est`). Audit date 2026-12-05.
> Deploy repo: read-only clone of `Lurrkkking/Q1-X86crossARM-OnboardDeploy` @ `896dec4` at `/root/autodl-tmp/readonly_refs/q1_deploy_ro` (deploy paths below are relative to that root).
> Training code: V3 source snapshot (identical to `main@f4c2981`). Submodules `supermimic@5fb9229` and `mjlab_research` are read from the main workspace and are read-only.
> No robot connection, no motors, no commands sent. Evidence levels: **SRC** = source/msg/config only · **FIELD** = field report or log inside the repo · **SIM** = verified in simulation by this track · **REAL_UNVERIFIED** = cannot be confirmed from anything available.

## 0. Answers up front

| Question | Answer |
|---|---|
| Does Q1 have a usable pelvis velocity estimate today? | **No.** Every base-velocity path in the deploy code depends on LuMo mocap: `lumo_locomotion.cpp:210-232` and `PelvisDelayKF` (`pelvis_delay_kf.cpp:285-535`, LuMo-corrected; its vx/vy are only logged, `operator_dryrun.cpp:993`). The deploy C++ has no leg odometry or contact estimator (`deploy/q1_cpp/CMakeLists.txt` sources). A vendor `/legged_odom_node` publishing `/odom` and `/odom_torso` was seen in a vendor-stack topic list (`wired-2real.md:13`). Its algorithm, frame, rate and accuracy are unknown and deploy code never uses it → **REAL_UNVERIFIED**. It is worth probing only as an extra reference. |
| Which 57D fields are measured directly? | Joint positions qj (22) and joint velocities vj (22). Roll/pitch come from the IMU quaternion (`q1_feedback.cpp:43`), and ω (gyro) is measured in the IMU frame. Together these give 46 of 57 fields as direct measurements. |
| Which must be estimated? | Root linear velocity (3) and root height (1); both are estimable (see §5). Horizontal position (2) and yaw (1) are not observable in absolute terms; episode-local odometry is enough (§4.6). The ω frame is direct **only if** the IMU is rigidly on the pelvis and aligned with it, which is REAL_UNVERIFIED (§2). |

## 1. Real Q1 sensor capability table

Availability column: **D** = SDK defines the field, **P** = robot publishes it, **C** = physical meaning confirmed, **U** = old deploy code uses it.

| Signal | Topic / API | Shape | Unit | Frame | Rate | D / P / C / U | Verified (evidence) |
|---|---|---|---|---|---|---|---|
| Joint position | `/aima/hal/joint/state` `aimdk_msgs/JointStateArray.joints[].position` | 22 (variable array, matched by name) | rad | URDF joint | ~700 Hz; 820–950 Hz | Y / Y / Y / Y | FIELD. Field defined at `hal/msg/JointState.msg:2`; reordered by name at `q1_feedback.cpp:14-21,32`; rates in `docs/Q1_NO_LUMO_HARDWARE_BRINGUP.md:89` and `Q1_ARM_SHADOW_FIELD_REPORT.md:36` |
| Joint velocity | same, `.velocity` | 22 | rad/s (assumed) | joint | same | Y / Y / likely / Y | FIELD use (`q1_feedback.cpp:32`). How the firmware filters it is REAL_UNVERIFIED. |
| Joint effort | same, `.effort` | 22 | **?** | **?** | same | Y / present / **?** / **N** | **REAL_UNVERIFIED.** Field at `JointState.msg:4`; `deploy/q1_state_viewer/README.txt:136` says "effort meaning follows firmware". Unit, motor vs output side, sign and latency are unknown. Not used by deploy (`q1_feedback.cpp:32`). |
| Motor current | — | — | — | — | — | N / N / – / N | `JointState.msg:1-7` has no current field (fields are name, position, velocity, effort, coil_temp, motor_temp, motor_vol). |
| IMU quaternion | `/aima/hal/imu/state` `sensor_msgs/Imu.orientation` | 4, read as w,x,y,z | – | R_U←I; yaw of U is arbitrary and resets per boot | 350 Hz; 492–498 Hz | Y / Y / Y (roll/pitch) / Y | FIELD. Static check error 0.059° (vs 14.82° for the transposed convention) at `deploy/q1_state_viewer/FRAME_AUDIT_20261110.txt:42-43`. Read at `q1_feedback.cpp:22-25,42-43`. Yaw resets at `FRAME_AUDIT:90-92`. |
| IMU gyro | `.angular_velocity` | 3 | rad/s | IMU body frame | same | Y / Y / assumed / Y | SRC (`q1_feedback.cpp:43`). `clear_imu_to_pelvis_` is initialised to identity (`operator_dryrun.cpp:1183`). The real IMU frame vs pelvis frame is REAL_UNVERIFIED. |
| IMU accel | `.linear_acceleration` | 3 | m/s², specific force including gravity | IMU body frame | same | Y / Y / static only / KF only | FIELD, static only (`FRAME_AUDIT:42`). Dynamic use only inside the LuMo-corrected KF (`pelvis_delay_kf.hpp:95-96`). Noise PSD, bias and bandwidth are REAL_UNVERIFIED. ⚠ The sim-only build overwrites accel with **truth base velocity** (`operator_dryrun.cpp:432-435,649`); never use such logs as IMU data. |
| IMU→pelvis extrinsic | `config/lumo-192.168.1.100.yaml` `pelvis_from_imu_wxyz` | rotation only | – | – | – | config / – / **N** / Y | Rotation assumed identity (`yaml:81-85`). Translation is **not measured** (`README.txt:138-139`). The mounting link (pelvis vs torso) is REAL_UNVERIFIED. |
| Foot contact / force | none | – | – | – | – | N / N / – / N | `hal/msg/` holds only `Bms`, `JointCommand(Array)`, `JointState(Array)`, `TouchState`. `TouchState.msg:9-21` is a **touch-panel click/slide event**, not foot contact. No contact, foot-force or wrench messages or code were found (grep of `*.msg/*.cpp/*.hpp/*.py`). |
| Base linear velocity | LuMo regression (`lumo_locomotion.cpp:210-231`) | 3 | m/s | body | ≤ LuMo rate | mocap only | No mocap-free source. LuMo latency τ≈0.28 s (`analysis/delay_comp_20261127/run_causal_real_replay.py:141-143`). |
| Base position | LuMo pos + `[0,0,-0.0653]` offset (`yaml:53-56`) | 3 | m | mocap world | ~70–120 Hz, ~280 ms late | mocap only | FIELD. The rigid-body→pelvis translation is assumed zero and was not measured (`yaml:45-48`). |
| Joint command | `/aima/hal/joint/command` `JointCommandArray` | 22 (wire order, learned from feedback names) | rad, plus kp/kd | joint | 200 Hz command loop; 50 Hz policy | Y / Y / Y / Y | SRC `ros_command.cpp:15-30,42-43` (velocity=0, effort=0). Gains kp30/kd1.5, ankles kp20/kd1.0 (`command.cpp:78`); these match sim (`q1_asset.py:214-235`). Slew limit 0.005 rad / 5 ms (`command.cpp:68,75`). |
| Timestamps | `header.stamp`, `meas_stamp`, `sequence` (`common/MessageHeader.msg:2,8,11`) | – | ns | firmware epoch (drifting) | – | Y / partial / N / N | FIELD. `meas_stamp=0`, `sequence=0`, stamp drift +6.6 s (joints) / +7.7 s (IMU) with per-bus offsets (`deploy/q1_cpp/stamp_adapter.hpp:6-14`). Control uses the local `steady_clock` receive time (`operator_dryrun.cpp:60,397,424-425`). |

**Logging today.** The board trace keeps joint and IMU CDR at only **1/10 rate** (`operator_dryrun.cpp:382-383,410-411`, ~70–88 Hz). Commands are logged at the full 200 Hz (`command_loop.cpp:63-65`). The PC recorder `deploy/q1_recording/record.py:39-61` decodes position, velocity, effort, IMU quaternion, gyro and accel into ROS bags. **No raw Q1 recordings are committed** (`.gitignore:5,68`). `datasets/real/locomotion_no_vicon` has 29-DoF q, which is not Q1.

**URDF consistency.** The deploy URDF `deploy/q1_cpp/official/q1_v3.urdf` and the training URDF `q1_box_footcoll.urdf` differ by ≤0.6 mm in four leg joint origins. Examples: right hip y 0.067658 vs 0.067094; left ankle pitch z −0.16999 vs −0.17. Their masses also differ (pelvis 1.828 vs 1.703 kg). The official URDF has **no sole frame**, and its foot collision is a mesh. The 4-sphere sole model (`q1_box_footcoll.urdf`, left/right_ankle_roll_link) is therefore a **training-side modelling assumption**. The real contact geometry needs calibration (§6).

## 2. IMU placement and frames

- **Sim:** the IMU site `imu_in_pelvis` sits at the pelvis origin with identity rotation (`q1_asset.py:164-182`). The accelerometer gives the MuJoCo specific force in the site frame (`q1_velocity_env.py:189-195,352-354`). SIM check on the collected data: the clean gyro matches GT `R^T ω_w` to within 3e-7 rad/s.
- **Real:** factory output is claimed to be pelvis-referenced (second-hand quote, `FRAME_AUDIT:40-41`). The vendor yaml `params_legged_odometry_q1.yaml` is **not in the repo**. The lever arm has never been measured.
- **Kinematic consequence:** in the URDF, the legs attach to the pelvis and the waist joints sit **above** the pelvis (`waist_roll_joint` pelvis→waist_roll_link; `waist_yaw_joint`→torso_link). If the IMU is on the pelvis, leg odometry needs no waist kinematics. If it turns out to be on the torso (cf. `/torso_imu_orientation`), every IMU quantity must be transformed through `waist_roll`/`waist_yaw`: R_pelvis = R_torso·R(q_waist)^T, ω_pelvis = R(q_waist)(ω_torso − ω_waist_joints). E1 has `R_pelvis_imu` and lever-arm hooks (`e1_ekf.py` `E1Cfg.R_pelvis_imu`, `r_imu_in_pelvis`, lever-arm compensation in `_propagate`). A **time-varying** waist transform is **not implemented** and is listed as a calibration prerequisite.

## 3. Q1 joint and command contract (relevant to the estimator)

- **Canonical order:** L-leg 0–5, R-leg 6–11, waist 12–13, L-arm 14–17, R-arm 18–21. It is identical in sim (`q1_asset.py:22-45`), deploy feedback (`q1_feedback.cpp:10-13`) and command (`ros_command.cpp:10-13`). The wire order differs (arms, waist_yaw, L-leg, waist_roll, R-leg; `sdk-wire-order-fixture.json`) and is remapped by name.
- **Sim torque order:** the actuator order equals the canonical order (verified at runtime: `robot.actuator_names` = joint names). So V3's 22D torque channel and E0's torque contact cue use canonical order.
- **Executed action:** `q_target = q_default + 0.25·a` (`q1_velocity_env.py:383`). Ideal PD in sim is kp/kd as on the real robot. The real robot adds the 0.005 rad/5 ms slew limit, which the sim does not have.

## 4. V3 WM state contract (verified in source)

### 4.1 Layouts
- **Full state (57):** `[root_pos(3), root_quat_wxyz(4), qj(22), root_lin_vel_w(3), root_ang_vel_w(3), vj(22)]` (`supermimic/.../representations.py:456`, `gencoord_helpers.py:33-38`). Producer: `Q1VelocityEnv.get_full_state` (`q1_velocity_env.py:318-334`): root position relative to the env origin, **world-frame** velocities. Stored as replay `"state"` (`fleet_replay.py:45`, `q1_runner.py:457`).
- **rep_state (54):** `[z, g_b(3), v_b(3), w_b(3), qj, vj]`, built by `compute_gencoord_state` (`gencoord_helpers.py:91-113`): `z=root_pos_z`, `g_b=R^T[0,0,-1]`, `v_b=R^T v_w`, `w_b=R^T ω_w` (body frame, no heading alignment).
- **aux_state (7):** `full_state[..., :7]` = world root position and quaternion (`representations.py:486-487`).
- **Quaternion convention:** wxyz (`mjlab/utils/lab_api/math.py:161,174`). `quat_integrate` left-multiplies by Δq with **world-frame** ω (`helpers.py:194-214`).

### 4.2 28D physical prediction and integration (`representations.py:489-538`)
- **Prediction:** `[Δv_b, Δw_b, Δvj]`, expressed in the **current** body frame.
- **Integration:** `v_next = v_b+Δv_b`; `p_next = p + R(v_b + c·Δv_b)·dt` with `c = (decim+1)/(2·decim) = 0.625`; `q_next = quat_integrate(q, R(w_b + c·Δw_b), dt)`. `z` and `g_b` are re-derived from the integrated pose, and `v_b`/`w_b` are re-expressed in the new frame.
- ⇒ The WM is **equivariant to world yaw and horizontal translation**: rep_state contains no absolute x, y or yaw.

### 4.3 WM supervision (`q1_learners.py:302-369,507-530`; weights from run `config.json`)
- **Rollout:** open-loop for `wm.horizon = 8` steps (0.16 s) from `(rep_0, aux_0)` taken from the replay `"state"`.
- **Loss groups** (Bryson-normalised MSE, weighted by width):

  | Group | Nominal error | Notes |
  |---|---|---|
  | `root_pos` (world xyz) | **0.01 m** | |
  | `root_ori` (flattened R·√½) | 0.02 rad | |
  | `joint_pos` | 0.1 | |
  | `joint_vel` | 3.14 | |
  | `lin_vel` | 0.25 m/s | `supervise_base_vel=True` |
  | `ang_vel` | 0.5 rad/s | |

- **Fast latent loss:** targets are fast-encoder outputs on future **sensor** windows (`fast_seq_history`), not root state.
- **Implications for estimated labels:**
  - (a) `root_pos` is compared as world positions over 8 steps starting from the GT `aux_0`. Only **relative displacement within 0.16 s** matters, so a constant offset in x, y, yaw cancels. However, a 1 cm nominal error means a velocity bias of 0.0625 m/s already costs one nominal unit over 0.16 s.
  - (b) `z` enters the dynamics **input** through the state normaliser and the `root_pos` loss, so it **must be absolute height above ground**.
  - (c) Labels must be **internally consistent**. Position labels have to be the integral of the velocity labels (same estimator), otherwise the WM gets contradictory targets.

### 4.4 Actor imagination dependence (`task_wm_env.py:92-123,202-210`)
- **Imagination start:** taken from replay `"state"` (aux, rep), `prev_action`, `z_slow`/`z_fast` and the real sensor window (`_warmstart_past_sensors`, `:231-236`).
- **Synthesised actor sensor:** `compute_wm_obs` (`representations.py:583-593`) = `[g_b, w_b, qj−q_def, vj] + last_action`. **v_b and z do not enter the actor's observation**. They act only through WM dynamics, reward and termination.
- **Critic:** sees `rep_state` (including v_b and z) (`task_wm_env.py:218-221`).

### 4.5 Reward / termination dependence on root state (`task_reward.py`)

| Term | Root-state inputs | Sensitivity to estimation error |
|---|---|---|
| `track_lin_vel` (+L2, vy L2) | `v_b[:2]` vs cmd (`:184-194`) | **Direct**; σ_fine = 0.25 m/s, L2 weight −3.5 |
| `track_ang_vel` | `w_b[2]` (`:196-200`) | Gyro (measured) |
| `lin_vel_z` | `v_b[2]` (`:246`) | Estimated |
| `base_height` | `z` vs 0.41 (`:245`) | Estimated, −5·(Δz)² |
| `double_flight`, `stand_planted`, `feet_slip_soft`, `foot_impact`, `foot_swing` | **foot world z = root z + FK**; foot world velocity = root velocity + FK (`:211-212,241,288-289,319-326`) | Need absolute z within mm (contact sigmoids use 6–25 mm scales) and the world foot velocity |
| `torso_vel_align` | direction of `v_b` (`:293-305`) | Direction only, gated by speed > 0.12 m/s |
| `ori_xy`, `torso_ori`, `feet_ori`, `feet_heading` | `g_b`, heading quat (`:203-204,261-286,311-313`) | IMU attitude (measured) |
| Soft/hard termination | `z < 0.25`, `g_b,z > −0.5` (`:100-120`) | `z` estimated |

> [!WARNING]
> **Circularity.** If the base velocity comes from no-slip leg kinematics, then the estimated world velocity of the stance foot is ≈ 0 **by construction**. `feet_slip_soft` then becomes blind to real slip and is systematically optimistic. Estimated-state rewards must never be used to judge slip; final evaluation must use simulator GT (§8 of the brief).

### 4.6 Episode-local odometry is sufficient
- **Sufficient:** horizontal position and yaw appear only in `aux_state`. The WM loss uses them relative to `aux_0` within 8 steps; rewards use them only through the heading quaternion (relative foot positions) and FK. So an **episode-local frame with an arbitrary x, y, yaw origin is sufficient**.
- **Required:** a constant **height** offset and a roll/pitch error are *not* harmless. z must be referenced to the ground plane (flat-ground assumption; a terrain map would be needed otherwise).

## 5. REAL_EST → 57D adapter (implemented: `state_estimation/adapter.py`)

| 57D field | Source (deployable) | Validity rule |
|---|---|---|
| `root_pos.xy` | Episode-local integral of the estimated world velocity (same estimator as the `v` label) | Valid within a segment; reset at episode or data-gap boundaries |
| `root_pos.z` | E1 state or E0 kinematic height = depth of the stance-foot soft contact point (flat ground) | Invalid if no confident stance for > N steps |
| `root_quat` | Roll/pitch from the vendor AHRS (or E1), yaw = gyro-integrated, episode-local | Yaw validity is episode-local |
| `qj`, `vj` | Measured (by-name remap to canonical) | Always valid (sensor health) |
| `root_lin_vel_w` | `R·v_b_est` (E1 / E2 / E3) | Confidence- or covariance-gated mask |
| `root_ang_vel_w` | `R·(ω_imu − b_g)` (after the IMU→pelvis transform) | Valid if the IMU is fresh |

Every record carries `state_provenance` per field (MEASURED / ESTIMATED / EPISODE_LOCAL / GT_SIM), the estimator version, covariance or confidence, and a validity mask. See `MOCAP_FREE_STATE_ESTIMATION_DESIGN.md`.

## 6. Missing for real-robot calibration
1. **IMU mounting:** link (pelvis vs torso) and lever arm. Static tilt plus spin tests, CAD, or one LuMo session.
2. **Effort semantics:** compare `effort` against PD-reconstructed torque `kp(q*−q)−kd·dq` and against a static load test. Until then every torque-based cue stays REAL_UNVERIFIED.
3. **Real sole contact geometry** (official URDF: mesh, no sole frame) and the sphere-model offset.
4. **Joint-velocity filtering and latency**, and IMU noise PSD and bias. Collect a 60 s static log at full rate; the current trace keeps only 1/10 of the samples.
5. **Full-rate recorder** with receive-time stamps for joint state, IMU and commands (the trace decimates joint/IMU by 10×).
6. **Synchronised LuMo session** for independent validation, with latency (~0.28 s) removed offline.
7. Optional: probe vendor `/odom` (`/legged_odom_node`) as an additional reference.
