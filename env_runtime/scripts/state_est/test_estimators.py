"""Unit tests for E1 (gravity, lever-arm, reset/time-jump/duplicate-dt) and 57D Adapter + GT isolation."""
from __future__ import annotations

import json
import math
import sys

import torch

from q1_supermimic.state_estimation.adapter import Provenance, build_estimated_57d
from q1_supermimic.state_estimation.e1_ekf import E1Cfg, E1ContactEKF, quat_wxyz_to_R, so3_exp
from q1_supermimic.state_estimation.q1_kinematics import Q1LegKinematics
from supermimic.utils.gencoord_helpers import compute_gencoord_state, decompose_rep_state

torch.set_default_dtype(torch.float64)


def test_e1_static_tilted_gravity():
    """Static tilted robot: IMU measures f_imu = R^T [0, 0, +9.81]; pelvis v must remain ~0."""
    B, T = 2, 100
    R0 = so3_exp(torch.tensor([[0.15, -0.20, 0.5], [-0.1, 0.25, -1.2]]))
    R = R0[:, None].expand(B, T, 3, 3).clone()
    up = torch.tensor([0.0, 0.0, 9.81])
    f_imu = (R.transpose(-1, -2) @ up).squeeze(-1)
    gyro = torch.zeros(B, T, 3)
    t = torch.arange(T)[None].expand(B, T).double() * 0.005
    y_feet = torch.zeros(B, T, 2, 3)
    y_feet[..., 2] = -0.41
    p_c = torch.ones(B, T, 2)
    h_kin = torch.full((B, T), 0.41)
    v_feet = torch.zeros(B, T, 2, 3)
    ekf = E1ContactEKF(E1Cfg(meas_mode="vel", sigma_vel=0.05))
    o = ekf.run_sequence(t, gyro, f_imu, y_feet, p_c, R, h_kin, v_feet=v_feet)
    return float(o["v_b"].abs().max()), float((o["p_w"][..., 2] - 0.41).abs().max())


def test_e1_lever_arm_compensation():
    """Spinning pelvis at constant w with IMU offset r != 0: centripetal f_imu = g_b + w x (w x r)."""
    B, T = 1, 80
    dt = 0.005
    r = torch.tensor([0.05, -0.03, 0.08])
    w_const = torch.tensor([0.0, 0.0, 2.0])  # spinning yaw at 2 rad/s
    t = torch.arange(T)[None].double() * dt
    R = torch.stack([so3_exp(w_const * (k * dt)) for k in range(T)])[None]
    up = torch.tensor([0.0, 0.0, 9.81])
    cent = torch.cross(w_const, torch.cross(w_const, r, dim=-1), dim=-1)
    f_imu = (R.transpose(-1, -2) @ up).squeeze(-1) + cent
    gyro = w_const.view(1, 1, 3).expand(B, T, 3).clone()
    y_feet = torch.zeros(B, T, 2, 3); y_feet[..., 2] = -0.41
    p_c = torch.zeros(B, T, 2)  # pure inertial propagation (no foot updates!) to isolate lever arm
    h_kin = torch.full((B, T), 0.41)
    v_feet = torch.zeros(B, T, 2, 3)

    ekf_comp = E1ContactEKF(E1Cfg(meas_mode="vel", r_imu_in_pelvis=tuple(r.tolist()), use_ahrs_gravity=False))
    ekf_nocomp = E1ContactEKF(E1Cfg(meas_mode="vel", r_imu_in_pelvis=(0.0, 0.0, 0.0), use_ahrs_gravity=False))
    oc = ekf_comp.run_sequence(t, gyro, f_imu, y_feet, p_c, R, h_kin, v_feet=v_feet)
    on = ekf_nocomp.run_sequence(t, gyro, f_imu, y_feet, p_c, R, h_kin, v_feet=v_feet)
    return float(oc["v_b"].abs().max()), float(on["v_b"].abs().max())


def test_e1_gap_reset_and_nonmono_dt():
    """Verify timestamp jump triggers reinit, duplicate dt<=0 doesn't NaN, reset clears state."""
    B, T = 1, 60
    t = torch.arange(T)[None].double() * 0.005
    t[0, 20:] += 0.25          # 250 ms data gap (> 50 ms max_gap_s)
    t[0, 35] = t[0, 34]        # duplicate timestamp dt == 0
    t[0, 40] = t[0, 39] - 0.01 # backward timestamp dt < 0
    reset = torch.zeros(B, T, dtype=torch.bool)
    reset[0, 50] = True
    R = torch.eye(3).view(1, 1, 3, 3).expand(B, T, 3, 3).clone()
    f_imu = torch.tensor([0.0, 0.0, 9.81]).view(1, 1, 3).expand(B, T, 3).clone()
    gyro = torch.zeros(B, T, 3)
    y_feet = torch.zeros(B, T, 2, 3); y_feet[..., 2] = -0.41
    p_c = torch.ones(B, T, 2)
    h_kin = torch.full((B, T), 0.41)
    v_feet = torch.tensor([0.5, 0.0, 0.0]).view(1, 1, 1, 3).expand(B, T, 2, 3).clone()
    ekf = E1ContactEKF(E1Cfg(meas_mode="vel", max_gap_s=0.05))
    o = ekf.run_sequence(t, gyro, f_imu, y_feet, p_c, R, h_kin, reset=reset, v_feet=v_feet)
    return {
        "all_finite": bool(torch.isfinite(o["v_b"]).all() and torch.isfinite(o["p_w"]).all()),
        "reinit_at_gap20": bool(o["reinit"][0, 20]),
        "reinit_at_reset50": bool(o["reinit"][0, 50]),
        "no_reinit_at_dup35": bool(not o["reinit"][0, 35]),
        "px_reset_to_zero_at_50": float(o["p_w"][0, 50, 0].abs()),
    }


def test_adapter_57d_and_offline_smoother():
    """Verify 57D adapter round-trips through compute_gencoord_state and respects episode resets."""
    B, T = 2, 40
    q = torch.randn(B, T, 22) * 0.1
    dq = torch.randn(B, T, 22) * 0.5
    w_b = torch.tensor([0.05, -0.03, 0.4]).view(1, 1, 3).expand(B, T, 3).clone()
    v_b = torch.tensor([0.6, -0.1, 0.0]).view(1, 1, 3).expand(B, T, 3).clone()
    v_b[:, 20:] = -0.4  # step change at episode boundary t=20
    reset = torch.zeros(B, T, dtype=torch.bool)
    reset[:, 20] = True
    z_est = torch.full((B, T), 0.415)
    R_ahrs = so3_exp(torch.tensor([0.05, -0.04, 1.2])).view(1, 1, 3, 3).expand(B, T, 3, 3).clone()

    b_c = build_estimated_57d(q=q, dq=dq, w_b=w_b, v_b=v_b, z_est=z_est, R_ahrs=R_ahrs,
                              dt=0.02, estimator_version="test-causal", reset=reset)
    rep = compute_gencoord_state(b_c.full_state_57.float())
    z_r, g_r, v_r, w_r, q_r, dq_r = decompose_rep_state(rep)
    b_s = build_estimated_57d(q=q, dq=dq, w_b=w_b, v_b=v_b, z_est=z_est, R_ahrs=R_ahrs,
                              dt=0.02, estimator_version="test-smooth", reset=reset,
                              offline_smooth_half_win=3)
    return {
        "rep_v_err": float((v_r.double() - v_b).abs().max()),
        "rep_w_err": float((w_r.double() - w_b).abs().max()),
        "rep_z_err": float((z_r.squeeze(-1).double() - z_est).abs().max()),
        "reset_xy_zero": float(b_c.full_state_57[:, 20, :2].abs().max()),
        "causal_flag": b_c.is_causal,
        "smooth_flag_is_noncausal": not b_s.is_causal,
        "smooth_prov": b_s.provenance["root_lin_vel_w"] == Provenance.ESTIMATED_OFFLINE_SMOOTHED.value,
        # Smoother must NOT bleed -0.4 from t>=20 into t=19 (or +0.6 into t=20)!
        "smooth_no_bleed_pre": float((b_s.v_b[:, 19, 0] - 0.6).abs().max()),
        "smooth_no_bleed_post": float((b_s.v_b[:, 20, 0] - (-0.4)).abs().max()),
    }


def main() -> int:
    v_stat, h_stat = test_e1_static_tilted_gravity()
    v_comp, v_nocomp = test_e1_lever_arm_compensation()
    gap = test_e1_gap_reset_and_nonmono_dt()
    adp = test_adapter_57d_and_offline_smoother()
    res = {
        "static_tilted_v_max": v_stat,
        "static_tilted_h_err": h_stat,
        "lever_arm_compensated_v_max": v_comp,
        "lever_arm_uncompensated_v_max": v_nocomp,
        "gap_reset": gap,
        "adapter": adp,
    }
    passed = (
        v_stat < 1e-10 and h_stat < 1e-10
        and v_comp < 1e-10 and v_nocomp > 0.05
        and gap["all_finite"] and gap["reinit_at_gap20"] and gap["reinit_at_reset50"]
        and gap["no_reinit_at_dup35"] and gap["px_reset_to_zero_at_50"] < 1e-10
        and adp["rep_v_err"] < 1e-5 and adp["rep_w_err"] < 1e-5 and adp["rep_z_err"] < 1e-5
        and adp["reset_xy_zero"] < 1e-10 and adp["causal_flag"] and adp["smooth_flag_is_noncausal"]
        and adp["smooth_prov"] and adp["smooth_no_bleed_pre"] < 1e-10 and adp["smooth_no_bleed_post"] < 1e-10
    )
    res["ALL_PASS"] = passed
    print(json.dumps(res, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
