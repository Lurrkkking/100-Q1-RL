"""Small hyper-parameter sweep for E0 (LPF) and E1 (noise / gating) on the TRAIN split only."""
import itertools, json, sys, torch
from pathlib import Path
from q1_supermimic.state_estimation.contact import ContactCfg
from q1_supermimic.state_estimation.data import ctrl_index, load_run
from q1_supermimic.state_estimation.e0_kinematic import E0Cfg, E0KinematicEstimator
from q1_supermimic.state_estimation.e1_ekf import E1Cfg, E1ContactEKF
from q1_supermimic.state_estimation.q1_kinematics import Q1LegKinematics

D = Path("env_runtime/runs/state_estimation/dataset_v1")
kin = Q1LegKinematics()
runs = []
for f, nz in [("nominal__clean.pt", "nominal"), ("friction_low__noisy.pt", "nominal"), ("torso_payload__clean.pt", "heavy")]:
    inp, gt, ma, meta = load_run(D / f, nz)
    idx = torch.tensor([i for i, s in enumerate(ma["split"]) if s == "train"])
    inp = {k: v[idx] for k, v in inp.items()}
    gt = {k: v[idx] for k, v in gt.items()}
    g_b = (inp["R_ahrs"].transpose(-1, -2) @ torch.tensor([0, 0, -1.0], dtype=torch.float64)).squeeze(-1)
    e0 = E0KinematicEstimator(kin, E0Cfg(contact_mode="kin"))
    pf = e0.per_foot(inp["q"], inp["dq"], inp["gyro"], g_b)
    o0 = e0.run_sequence(inp["q"], inp["dq"], inp["gyro"], g_b, None, inp["reset_sub"])
    runs.append((f, nz, inp, gt, g_b, pf, o0))

def rmse(v, gt):
    ci = ctrl_index(v.shape[1] // 4)
    return float((v - gt["v_b"])[:, ci, :2].pow(2).mean().sqrt())

res = {}
for a in (1.0, 0.3, 0.15, 0.1, 0.06):
    r = []
    for f, nz, inp, gt, g_b, pf, o0 in runs:
        o = E0KinematicEstimator(kin, E0Cfg(contact_mode="kin", lpf_alpha=a)).run_sequence(inp["q"], inp["dq"], inp["gyro"], g_b, None, inp["reset_sub"])
        r.append(rmse(o["v_b"], gt))
    res[f"E0_lpf{a}"] = r
    print(f"E0 lpf {a}: {r}", flush=True)
for sv, gate, sa in itertools.product((0.03, 0.05, 0.08), (16.27, 50.0, 1e9), (0.35, 1.0)):
    r = []
    for f, nz, inp, gt, g_b, pf, o0 in runs:
        cfg = E1Cfg(meas_mode="vel", sigma_vel=sv, gate_chi2=gate, sigma_acc=sa)
        o = E1ContactEKF(cfg).run_sequence(inp["t"], inp["gyro"], inp["acc"], pf["p_sole"], o0["contact_p"], inp["R_ahrs"], o0["height"], inp["reset_sub"], v_feet=pf["v_feet"])
        r.append(rmse(o["v_b"], gt))
    res[f"E1_sv{sv}_gate{gate}_sa{sa}"] = r
    print(f"E1 sv={sv} gate={gate} sa={sa}: {[round(x,4) for x in r]} mean={sum(r)/len(r):.4f}", flush=True)
json.dump(res, open("env_runtime/runs/state_estimation/tune_train_split.json", "w"), indent=1)
