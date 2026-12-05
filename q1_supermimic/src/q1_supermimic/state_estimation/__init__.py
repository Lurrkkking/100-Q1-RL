"""Mocap-free floating-base state estimation for Q1 (independent of V3 Actor / Encoders / WM).

Modules:
  q1_kinematics : URDF-derived leg FK / Jacobians (batched torch, CPU-friendly).
  contact       : deployable contact-probability estimators (kinematic / torque) + GT oracle hooks.
  e0_kinematic  : E0 leg-kinematics base-velocity estimator.
  e1_ekf        : E1 contact-aided error-state EKF (IMU + leg kinematics).
  e2_learned    : E2 small causal TCN velocity estimator.
  adapter       : REAL_EST -> 57D GenCoord full-state adapter with provenance & validity masks.
  metrics       : benchmark metrics.

Nothing in this package may consume simulator GT root state / GT contact as a *runtime* input,
except functions explicitly named ``oracle_*`` (simulation diagnostics only, never deployable).
"""

ESTIMATOR_PACKAGE_VERSION = "q1-stateest-0.1.0"
