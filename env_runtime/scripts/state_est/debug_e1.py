"""Debug E1 on a full run: error over time, ablations of pseudo-measurements."""
import sys, torch
from q1_supermimic.state_estimation.contact import ContactCfg
from q1_supermimic.state_estimation.data import ctrl_index, load_run
from q1_supermimic.state_estimation.e0_kinematic import E0Cfg, E0KinematicEstimator
from q1_supermimic.state_estimation.e1_ekf import E1Cfg, E1ContactEKF
from q1_supermimic.state_estimation.q1_kinematics import Q1LegKinematics

inp, gt, ma, meta = load_run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "clean")
sel = slice(0, 24)
inp = {k: (v[sel] if torch.is_tensor(v) else v) for k, v in inp.items()}
gt = {k: v[sel] for k, v in gt.items()}
kin = Q1LegKinematics()
e0 = E0KinematicEstimator(kin, E0Cfg(contact_mode="kin", contact=ContactCfg(robot_mass=meta["robot_mass_kg"])))
g_b = (inp["R_ahrs"].transpose(-1, -2) @ torch.tensor([0, 0, -1.0], dtype=torch.float64)).squeeze(-1)
o0 = e0.run_sequence(inp["q"], inp["dq"], inp["gyro"], g_b, inp["tau"], inp["reset_sub"])
pf = e0.per_foot(inp["q"], inp["dq"], inp["gyro"], g_b, inp["tau"])
TS = inp["q"].shape[1]; ci = ctrl_index(TS // 4)
e = (o0["v_b"] - gt["v_b"])[:, ci]
print("E0 kin RMSE", e.pow(2).mean((0, 1)).sqrt().tolist())
for a in (0.3, 0.15):
    oa = E0KinematicEstimator(kin, E0Cfg(contact_mode="kin", lpf_alpha=a)).run_sequence(inp["q"], inp["dq"], inp["gyro"], g_b, None, inp["reset_sub"])
    print(f"E0 kin lpf{a} RMSE", (oa["v_b"] - gt["v_b"])[:, ci].pow(2).mean((0, 1)).sqrt().tolist())
print("torque contact acc", ((pf["p_tau"] > 0.5) == gt["foot_contact"]).float().mean().item(),
      "grf stance", float(pf["grf_z"][gt["foot_contact"]].mean()), "swing", float(pf["grf_z"][~gt["foot_contact"]].mean()))
for name, cfg, cp, yk in [("pos_softpt", E1Cfg(meas_mode="pos"), o0["contact_p"], "p_c"),
                      ("pos_sole", E1Cfg(meas_mode="pos"), o0["contact_p"], "p_sole"),
                      ("vel", E1Cfg(meas_mode="vel"), o0["contact_p"], "p_sole"),
                      ("both", E1Cfg(meas_mode="both"), o0["contact_p"], "p_sole"),
                      ("vel_sv0.05", E1Cfg(meas_mode="vel", sigma_vel=0.05), o0["contact_p"], "p_sole"),
                      ("vel_sv0.15", E1Cfg(meas_mode="vel", sigma_vel=0.15), o0["contact_p"], "p_sole"),
                      ("vel_oracle", E1Cfg(meas_mode="vel"), gt["foot_contact"].double(), "p_sole")]:
    o1 = E1ContactEKF(cfg).run_sequence(inp["t"], inp["gyro"], inp["acc"], pf[yk], cp, inp["R_ahrs"], o0["height"], inp["reset_sub"], v_feet=pf["v_feet"])
    err = (o1["v_b"] - gt["v_b"])[:, ci]
    per_t = err.pow(2).mean((0, 2)).sqrt()
    print(name, "RMSE", [round(x, 4) for x in err.pow(2).mean((0, 1)).sqrt().tolist()],
          "t-profile(0,1,2,5,9s)", [round(float(per_t[min(int(s * 50), len(per_t) - 1)]), 3) for s in (0, 1, 2, 5, 9.9)],
          "ba_end", o1["ba"][:, -1].abs().mean(0).tolist(), "slip_frac", o1["slip"].float().mean().item())
