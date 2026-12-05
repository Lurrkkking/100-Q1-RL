"""Sanity checks on a collected run: GT alignment, sensor semantics, GT-contact threshold, E0/E1 quick look."""
from __future__ import annotations

import sys

import torch

from q1_supermimic.state_estimation.contact import ContactCfg
from q1_supermimic.state_estimation.data import ctrl_index, load_run
from q1_supermimic.state_estimation.e0_kinematic import E0Cfg, E0KinematicEstimator
from q1_supermimic.state_estimation.e1_ekf import E1Cfg, E1ContactEKF
from q1_supermimic.state_estimation.q1_kinematics import Q1LegKinematics

path = sys.argv[1]
noise = sys.argv[2] if len(sys.argv) > 2 else "clean"
inp, gt, ma, meta = load_run(path, noise)
B, TS = inp["q"].shape[:2]
T = TS // 4
ci = ctrl_index(T)
pfs = gt["post_full_state"]
print("post_full_state vs substep GT root_pos max err:", float((pfs[..., :3] - gt["root_pos"][:, ci]).abs().max()))
print("gyro(clean) vs GT w_b max err:", float((inp["gyro"] - gt["w_b"]).abs().max()) if noise == "clean" else "n/a")
g_b_gt = (gt["R"].transpose(-1, -2) @ torch.tensor([0, 0, -1.0], dtype=torch.float64)).squeeze(-1)
stat = (gt["v_b"].norm(dim=-1) < 0.02)
print("static acc mean (should be ~ -9.81*g_b):", inp["acc"][stat].mean(0).tolist(), (-9.81 * g_b_gt[stat]).mean(0).tolist())
bz = gt["sphere_bottom_z"]
print("sphere bottom z quantiles:", torch.quantile(bz.flatten().float()[::7], torch.tensor([0.01, 0.1, 0.3, 0.5])).tolist())
print("GT foot contact frac:", gt["foot_contact"].float().mean((0, 1)).tolist(), "double:", gt["foot_contact"].all(-1).float().mean().item(), "none:", (~gt["foot_contact"].any(-1)).float().mean().item())

kin = Q1LegKinematics()
for mode in ("kin", "torque", "oracle"):
    e0 = E0KinematicEstimator(kin, E0Cfg(contact_mode=mode, contact=ContactCfg(robot_mass=meta["robot_mass_kg"])))
    g_b = (inp["R_ahrs"].transpose(-1, -2) @ torch.tensor([0, 0, -1.0], dtype=torch.float64)).squeeze(-1)
    o = e0.run_sequence(inp["q"], inp["dq"], inp["gyro"], g_b, inp["tau"], inp["reset_sub"], oracle_contact=gt["foot_contact"].double())
    err = (o["v_b"] - gt["v_b"])[:, ci]
    print(f"E0[{mode}] RMSE xyz:", err.pow(2).mean((0, 1)).sqrt().tolist(), "height RMSE:", float((o["height"][:, ci] - gt["root_pos"][:, ci, 2]).pow(2).mean().sqrt()))
    if mode == "kin":
        pk = o["contact_p"]
        acc = ((pk > 0.5) == gt["foot_contact"]).float().mean().item()
        print("  kin contact accuracy:", acc)
    if mode == "torque":
        print("  torque contact accuracy:", ((o["contact_p"] > 0.5) == gt["foot_contact"]).float().mean().item(),
              "grf_z stance mean:", float(o["grf_z"][gt["foot_contact"]].mean()), "swing mean:", float(o["grf_z"][~gt["foot_contact"]].mean()))
    if mode == "kin":
        e0_kin = e0
        pf = e0.per_foot(inp["q"], inp["dq"], inp["gyro"], g_b)
        o_kin = o

ekf = E1ContactEKF(E1Cfg())
import time
t0 = time.time()
o1 = ekf.run_sequence(inp["t"], inp["gyro"], inp["acc"], pf["p_c"], o_kin["contact_p"], inp["R_ahrs"], o_kin["height"], inp["reset_sub"])
print(f"E1 time {time.time()-t0:.1f}s for B={B} TS={TS}")
err = (o1["v_b"] - gt["v_b"])[:, ci]
print("E1 RMSE xyz:", err.pow(2).mean((0, 1)).sqrt().tolist(), "height RMSE:", float((o1["p_w"][:, ci, 2] - gt["root_pos"][:, ci, 2]).pow(2).mean().sqrt()))
