"""Mocap-free floating-base state estimation for Q1 (independent of V3 Actor / Encoders / WM).

Modules:
  q1_kinematics : URDF-derived leg FK / Jacobians (batched torch, CPU-friendly).
  contact       : deployable contact-probability estimators (kinematic / torque) + GT oracle hooks.
  e0_kinematic  : E0 leg-kinematics base-velocity estimator.
  e1_ekf        : E1 contact-aided error-state EKF (IMU + leg kinematics).
  e2_learned    : E2 small causal TCN velocity estimator.
  adapter       : REAL_EST -> 57D GenCoord full-state adapter with provenance & validity masks.
  rts_smoother     : Offline 200 Hz 15-state Error-State EKF + exact RTS backward smoother (`RTS_adapt_s15`).
  complementary_imu: Offline 200 Hz complementary low-freq RTS debias + high-freq IMU integral (`Comp_RTS_IMU_fc1p5_lp15`).
  q1bin_io         : Strictly onboard-only `.q1bin` binary decoder (zero LuMo/mocap dependency).
  sim_e1_adapter   : MuJoCo 200 Hz sensor capture & paired SIM_GT / SIM_E1 / SIM_RTS / SIM_COMP adapter.
  metrics          : benchmark metrics.

Nothing in this package may consume simulator GT root state / GT contact as a *runtime* input,
except functions explicitly named ``oracle_*`` (simulation diagnostics only, never deployable).
"""

ESTIMATOR_PACKAGE_VERSION = "q1-stateest-0.2.0"
