#!/usr/bin/env python3
"""SIM vs REAL Raw Dynamics Data Deep Audit — Part 2 (Sections 5 & 6).

Audits:
  Sec 5: Action Identifiability (CORE FOCUS):
    - Per-dim action variance, step-change |Δa|, PSD bands, clipping.
    - State-action collinearity R²(s, h -> a) & residual independent action std.
    - State-matched kNN action diversity, local Jacobian design condition number / effective rank,
      and matched-state action-vs-next-state response correlation.
    - Full-session holdout diagnostic regressions (Ridge + MLP, saved independently):
        A0: state history only (no actions)
        A1: state history + prev_action (no new action_t)
        B:  state history + prev_action + action_t (plus lag sweep lag = -2, -1, 0, +1, +2)
        C:  state history + prev_action + conditionally orthogonalized action residual
      + State-matched action shuffle counterfactual test (in-distribution, NOT OOD random shuffle).
  Sec 6: Data Coverage & Effective Information:
    - Raw valid frames, legal H8/H24 windows, overlap ratio, autocorrelation time τ_int, N_eff,
      independent trajectories/sessions.
    - Velocity, q, dq, effort, action, command & D_group_10500 Slow/Fast latent coverage,
      effective rank, SIM<->REAL kNN distance & overlap, outliers/clipping/saturation.

Strictly read-only on all datasets & checkpoints. No RL/Actor training.
Saves results to:
  /root/autodl-tmp/fleet_v4_real_aware/data_dynamics_audit/audit_part2_identifiability_coverage.json
  /root/autodl-tmp/fleet_v4_real_aware/data_dynamics_audit/diagnostic_regressors/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy import signal
from scipy.spatial import cKDTree

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))

from q1_supermimic.algo.history_encoder import (
    FastContextEncoder,
    FastEncoderCfg,
    HistoryContextEncoder,
    HistoryEncoderCfg,
)
from q1_supermimic.assets.q1_asset import (
    Q1_CANONICAL_JOINT_NAMES,
    Q1_EFFORT_LIMITS_CANON,
)

OUT_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/data_dynamics_audit")
REG_DIR = OUT_DIR / "diagnostic_regressors"
REG_DIR.mkdir(parents=True, exist_ok=True)

EFF_LIM = np.array(Q1_EFFORT_LIMITS_CANON, dtype=np.float64)

PATHS = {
    "h6_gt": Path(
        "/root/autodl-tmp/fleet_v3_continual_r2/analysis/sim_real_data_root_cause/p0_7_offline_smoothing/data_200hz/sim_gt_train3k_exact.pt"
    ),
    "h6_rts": Path(
        "/root/autodl-tmp/fleet_v3_continual_r2/analysis/sim_real_data_root_cause/p0_7_offline_smoothing/data_200hz/heavy6kg_3k_sim_e1_RTS_adapt_s15.pt"
    ),
    "base_gt": Path("/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/sim_gt_10500_train_72k_prestep.pt"),
    "dg_gt": Path("/root/autodl-tmp/fleet_v4_real_aware/sim_pools_d_group/d_group_10500_sim_gt_train_72k_prestep.pt"),
    "dg_rts": Path("/root/autodl-tmp/fleet_v4_real_aware/sim_pools_d_group/d_group_10500_sim_rts_train_72k_prestep.pt"),
    "real_index": Path("/root/autodl-tmp/fleet_v4_real_aware/real_data_audit/verified_policy_version_index.json"),
    "d_group_ckpt": Path(
        "/root/autodl-tmp/fleet_v4_real_aware/runs/d_group_sim_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt"
    ),
}


def quat_wxyz_to_rotmat_batch(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def load_pt_trajs(path: Path, max_b: int | None = None) -> list[dict[str, np.ndarray]]:
    d = torch.load(path, map_location="cpu", weights_only=False)
    s57 = d["state_57"].numpy().astype(np.float64)
    act = d["action"].numpy().astype(np.float64)
    enc97 = d["enc97"].numpy().astype(np.float64)
    cmd = d["command"].numpy().astype(np.float64)
    B, T, _ = s57.shape
    if max_b is not None:
        B = min(B, max_b)
    term = d["terminated"].numpy().astype(bool) if "terminated" in d else np.zeros((B, T), dtype=bool)
    trunc = d["truncated"].numpy().astype(bool) if "truncated" in d else np.zeros((B, T), dtype=bool)
    if "sample_valid" in d:
        valid = d["sample_valid"].numpy().astype(bool)
    elif "valid" in d:
        valid = d["valid"].numpy().astype(bool)
    else:
        valid = np.ones((B, T), dtype=bool)
    trajs = []
    for b in range(B):
        trajs.append(
            {
                "id": f"traj_{b}",
                "state_57": s57[b],
                "action": act[b],
                "prev_action": enc97[b, :, 50:72],
                "enc97": enc97[b],
                "command": cmd[b],
                "terminated": term[b],
                "truncated": trunc[b],
                "valid": valid[b],
            }
        )
    return trajs


def load_real_splits() -> dict[str, list[dict[str, Any]]]:
    idx = json.loads(PATHS["real_index"].read_text(encoding="utf-8"))
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "holdout_4": [], "challenge_10": []}
    for entry in idx:
        raw_sp = entry["split"]
        if raw_sp == "train":
            sp = "train"
        elif raw_sp in ("holdout", "holdout_r3"):
            sp = "holdout_4"
        elif raw_sp == "latest_10_eval_challenge":
            sp = "challenge_10"
        else:
            continue
        p = Path(entry["npz_path"])
        with np.load(p, allow_pickle=True) as z:
            def _sq(k):
                a = z[k]
                return a[0] if (a.ndim >= 2 and a.shape[0] == 1) else a
            s57 = _sq("state_57").astype(np.float64)
            enc97 = _sq("enc97").astype(np.float64)
            act = _sq("action").astype(np.float64)
            pact = _sq("prev_action").astype(np.float64)
            cmd = _sq("command").astype(np.float64)
            valid = _sq("valid").astype(bool)
            term = _sq("terminated").astype(bool) if "terminated" in z else np.zeros(len(valid), dtype=bool)
            trunc = _sq("truncated").astype(bool) if "truncated" in z else np.zeros(len(valid), dtype=bool)
            by_split[sp].append(
                {
                    "id": entry["session_id"],
                    "load_group": entry.get("load_group", ""),
                    "regime": entry.get("regime", ""),
                    "state_57": s57,
                    "action": act,
                    "prev_action": pact,
                    "enc97": enc97,
                    "command": cmd,
                    "terminated": term,
                    "truncated": trunc,
                    "valid": valid,
                    "substep_count": _sq("substep_count").astype(np.int32) if "substep_count" in z else None,
                    "transition_dt_s": _sq("transition_dt_s").astype(np.float64) if "transition_dt_s" in z else None,
                    "est_slip": _sq("est_slip").astype(bool) if "est_slip" in z else None,
                    "est_reinit": _sq("est_reinit").astype(bool) if "est_reinit" in z else None,
                }
            )
    return by_split


def get_valid_segments(tr: dict[str, np.ndarray], min_len: int = 32) -> list[tuple[int, int]]:
    v = tr["valid"].astype(bool)
    term = tr["terminated"].astype(bool)
    trunc = tr["truncated"].astype(bool)
    T = len(v)
    segs = []
    s = None
    for t in range(T):
        if not v[t]:
            if s is not None and t - s >= min_len:
                segs.append((s, t))
            s = None
            continue
        if s is None:
            s = t
        if term[t] or trunc[t]:
            if t + 1 - s >= min_len:
                segs.append((s, t + 1))
            s = None
    if s is not None and T - s >= min_len:
        segs.append((s, T))
    return segs


def extract_body_state(tr: dict[str, np.ndarray]) -> np.ndarray:
    """Extract 53D body-frame dynamic state: [g_b(3), w_b(3), v_b(3), q(22), dq(22)]."""
    s57 = tr["state_57"]
    R = quat_wxyz_to_rotmat_batch(s57[:, 3:7])
    g_b = np.einsum("tji,j->ti", R, np.array([0.0, 0.0, -1.0]))
    v_b = np.einsum("tji,tj->ti", R, s57[:, 29:32])
    w_b = np.einsum("tji,tj->ti", R, s57[:, 32:35])
    q = s57[:, 7:29]
    dq = s57[:, 35:57]
    return np.concatenate([g_b, w_b, v_b, q, dq], axis=-1)


def build_regression_samples(
    trajs: list[dict[str, np.ndarray]],
    *,
    hist_len: int = 4,
    horizon: int = 1,
    action_lag: int = 0,
) -> dict[str, np.ndarray]:
    """Build supervised transition matrices for Model A0, A1, B, C strictly inside valid segments.

    Features at time t:
      - s_hist: [s_t, s_{t-1}, ..., s_{t-hist_len+1}]  (hist_len * 53D)
      - prev_act: prev_action[t] (22D, i.e., action[t-1])
      - act: action[t + action_lag] (22D)
      - cmd: command[t] (3D)
    Target:
      - dy: s[t + horizon] - s[t] (53D -> indices: g_b 0:3, w_b 3:6, v_b 6:9, q 9:31, dq 31:53)
    """
    X_sh, X_pa, X_a, X_cmd, Y_dy, meta_sid, meta_t = [], [], [], [], [], [], []
    margin_left = max(hist_len - 1, max(0, -action_lag))
    margin_right = max(horizon, max(0, action_lag))
    for ti, tr in enumerate(trajs):
        S = extract_body_state(tr)
        A = tr["action"]
        PA = tr["prev_action"]
        C = tr["command"]
        for seg_s, seg_e in get_valid_segments(tr, min_len=margin_left + margin_right + 8):
            ts = np.arange(seg_s + margin_left, seg_e - margin_right)
            if len(ts) == 0:
                continue
            sh = np.concatenate([S[ts - k] for k in range(hist_len)], axis=-1)
            X_sh.append(sh)
            X_pa.append(PA[ts])
            X_a.append(A[ts + action_lag])
            X_cmd.append(C[ts])
            Y_dy.append(S[ts + horizon] - S[ts])
            meta_sid.append(np.full(len(ts), ti, dtype=np.int32))
            meta_t.append(ts.astype(np.int32))
    return {
        "X_sh": np.concatenate(X_sh, axis=0),
        "X_pa": np.concatenate(X_pa, axis=0),
        "X_a": np.concatenate(X_a, axis=0),
        "X_cmd": np.concatenate(X_cmd, axis=0),
        "Y": np.concatenate(Y_dy, axis=0),
        "sid": np.concatenate(meta_sid, axis=0),
        "t": np.concatenate(meta_t, axis=0),
    }


def fit_ridge(X_tr: np.ndarray, Y_tr: np.ndarray, alpha: float = 10.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardized multi-output ridge regression -> (W, mu_x, sd_x, mu_y)."""
    mu_x = X_tr.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Xn = (X_tr - mu_x) / sd_x
    mu_y = Y_tr.mean(axis=0, keepdims=True)
    Yc = Y_tr - mu_y
    D = Xn.shape[1]
    A_mat = Xn.T @ Xn + alpha * np.eye(D, dtype=np.float64)
    W = np.linalg.solve(A_mat, Xn.T @ Yc)
    return W, mu_x, sd_x, mu_y


def pred_ridge(X: np.ndarray, W: np.ndarray, mu_x: np.ndarray, sd_x: np.ndarray, mu_y: np.ndarray) -> np.ndarray:
    return ((X - mu_x) / sd_x) @ W + mu_y


def select_best_ridge(X_tr, Y_tr, X_te, Y_te, alphas=(1.0, 10.0, 50.0, 200.0, 1000.0)):
    """Select alpha minimizing validation RMSE (fair comparison across A0/A1/B/C)."""
    best = None
    for a in alphas:
        W, mx, sx, my = fit_ridge(X_tr, Y_tr, alpha=a)
        Yp = pred_ridge(X_te, W, mx, sx, my)
        mse = float(np.mean((Yp - Y_te) ** 2))
        if best is None or mse < best[0]:
            best = (mse, a, W, mx, sx, my, Yp)
    return best


def eval_target_groups(Y_true: np.ndarray, Y_pred: np.ndarray) -> dict[str, dict[str, float]]:
    """Compute RMSE and R² per physical target group of Δs (53D)."""
    groups = {
        "dvx": slice(6, 7),
        "dvy": slice(7, 8),
        "dvz": slice(8, 9),
        "dv_xyz": slice(6, 9),
        "dw_xyz": slice(3, 6),
        "dq_pos_legs12": slice(9, 21),
        "ddq_vel_legs12": slice(31, 43),
        "ddq_vel_arms8": slice(45, 53),
        "ddq_vel_all22": slice(31, 53),
    }
    out = {}
    for gname, sl in groups.items():
        yt = Y_true[:, sl]
        yp = Y_pred[:, sl]
        rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
        ss_res = float(np.sum((yp - yt) ** 2))
        ss_tot = float(np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        out[gname] = {"rmse": round(rmse, 5), "r2": round(r2, 5)}
    return out


class DiagMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def fit_and_eval_mlp(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    Y_te: np.ndarray,
    *,
    epochs: int = 45,
    batch_size: int = 512,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> tuple[DiagMLP, dict[str, np.ndarray], np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu_x = X_tr.mean(axis=0, keepdims=True).astype(np.float32)
    sd_x = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    mu_y = Y_tr.mean(axis=0, keepdims=True).astype(np.float32)
    sd_y = np.maximum(Y_tr.std(axis=0, keepdims=True), 1e-5).astype(np.float32)

    Xtr_t = torch.from_numpy(((X_tr - mu_x) / sd_x).astype(np.float32)).to(device)
    Ytr_t = torch.from_numpy(((Y_tr - mu_y) / sd_y).astype(np.float32)).to(device)
    Xte_t = torch.from_numpy(((X_te - mu_x) / sd_x).astype(np.float32)).to(device)

    model = DiagMLP(X_tr.shape[1], Y_tr.shape[1], hidden=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    N = Xtr_t.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            pred = model(Xtr_t[idx])
            loss = torch.mean((pred - Ytr_t[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        Y_pred_n = model(Xte_t).cpu().numpy()
    Y_pred = Y_pred_n * sd_y + mu_y
    stats = {"mu_x": mu_x, "sd_x": sd_x, "mu_y": mu_y, "sd_y": sd_y}
    return model, stats, Y_pred.astype(np.float64)


def run_identifiability_suite(
    name: str,
    train_trajs: list[dict[str, np.ndarray]],
    test_trajs: list[dict[str, np.ndarray]],
    *,
    save_prefix: str,
    run_mlp: bool = True,
) -> dict[str, Any]:
    """Full Section 5 audit on one (train_trajs, test_trajs) full-session holdout split."""
    tr1 = build_regression_samples(train_trajs, hist_len=4, horizon=1, action_lag=0)
    te1 = build_regression_samples(test_trajs, hist_len=4, horizon=1, action_lag=0)
    tr8 = build_regression_samples(train_trajs, hist_len=4, horizon=8, action_lag=0)
    te8 = build_regression_samples(test_trajs, hist_len=4, horizon=8, action_lag=0)

    # 1. State -> Action predictability R² & residual action std (how independent is action_t?)
    collinearity = {}
    for feat_name, Xtr_c, Xte_c in [
        ("s_t_only", tr1["X_sh"][:, :53], te1["X_sh"][:, :53]),
        ("s_hist4", tr1["X_sh"], te1["X_sh"]),
        ("s_hist4_plus_prev_act", np.concatenate([tr1["X_sh"], tr1["X_pa"]], axis=-1), np.concatenate([te1["X_sh"], te1["X_pa"]], axis=-1)),
        (
            "s_hist4_prev_act_cmd",
            np.concatenate([tr1["X_sh"], tr1["X_pa"], tr1["X_cmd"]], axis=-1),
            np.concatenate([te1["X_sh"], te1["X_pa"], te1["X_cmd"]], axis=-1),
        ),
    ]:
        _, best_a, W, mx, sx, my, Ap = select_best_ridge(Xtr_c, tr1["X_a"], Xte_c, te1["X_a"])
        res_te = te1["X_a"] - Ap
        ss_res = np.sum(res_te ** 2, axis=0)
        ss_tot = np.sum((te1["X_a"] - te1["X_a"].mean(axis=0, keepdims=True)) ** 2, axis=0)
        r2_per_j = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)
        res_std_j = np.std(res_te, axis=0)
        raw_std_j = np.std(te1["X_a"], axis=0)
        collinearity[feat_name] = {
            "alpha": best_a,
            "r2_all22_mean": round(float(np.mean(r2_per_j)), 4),
            "r2_legs12_mean": round(float(np.mean(r2_per_j[:12])), 4),
            "raw_act_std_legs12_mean": round(float(np.mean(raw_std_j[:12])), 4),
            "res_act_std_legs12_mean": round(float(np.mean(res_std_j[:12])), 4),
            "res_over_raw_std_legs12": round(float(np.mean(res_std_j[:12] / np.maximum(raw_std_j[:12], 1e-6))), 4),
            "per_joint_r2": {Q1_CANONICAL_JOINT_NAMES[j]: round(float(r2_per_j[j]), 4) for j in range(22)},
            "per_joint_res_std": {Q1_CANONICAL_JOINT_NAMES[j]: round(float(res_std_j[j]), 4) for j in range(22)},
        }

    # Compute orthogonalized action residual for Model C: a_res = a - E[a | s_hist4, prev_act]
    X_A1_tr = np.concatenate([tr1["X_sh"], tr1["X_pa"]], axis=-1)
    X_A1_te = np.concatenate([te1["X_sh"], te1["X_pa"]], axis=-1)
    _, _, Wa, mxa, sxa, mya, Ap_te = select_best_ridge(X_A1_tr, tr1["X_a"], X_A1_te, te1["X_a"])
    Ap_tr = pred_ridge(X_A1_tr, Wa, mxa, sxa, mya)
    a_res_tr = tr1["X_a"] - Ap_tr
    a_res_te = te1["X_a"] - Ap_te

    # 2. Local State-Matched kNN Action Diversity, Local Regression Conditioning & Next-State Response
    # Use current body state + prev_action (75D) normalized on train
    S_knn_tr = np.concatenate([tr1["X_sh"][:, :53], tr1["X_pa"]], axis=-1)
    mu_k = S_knn_tr.mean(axis=0, keepdims=True)
    sd_k = np.maximum(S_knn_tr.std(axis=0, keepdims=True), 1e-5)
    Z_all = (S_knn_tr - mu_k) / sd_k
    # Subsample up to 6000 points for fast exact kNN
    rng = np.random.default_rng(42)
    N_knn = min(len(Z_all), 6000)
    k_idx = np.sort(rng.choice(len(Z_all), size=N_knn, replace=False)) if len(Z_all) > N_knn else np.arange(len(Z_all))
    Zk = Z_all[k_idx]
    Ak = tr1["X_a"][k_idx]
    Yk = tr1["Y"][k_idx]
    sid_k = tr1["sid"][k_idx]
    t_k = tr1["t"][k_idx]
    tree = cKDTree(Zk)
    # Query 48 neighbors to filter out temporal neighbors (same session & |dt| < 15 frames)
    dists, nbrs = tree.query(Zk[: min(800, N_knn)], k=min(48, N_knn))
    local_a_stds = []
    local_cond_nums = []
    local_eff_ranks = []
    pair_da_norms = []
    pair_ddq_norms = []
    pair_dv_norms = []
    local_s_dists = []
    for qi in range(len(dists)):
        cand = nbrs[qi]
        keep = [
            c
            for c in cand
            if c != qi and not (sid_k[c] == sid_k[qi] and abs(int(t_k[c]) - int(t_k[qi])) < 15)
        ]
        if len(keep) < 16:
            continue
        nb = np.array(keep[:16])
        local_s_dists.append(float(np.mean(np.linalg.norm(Zk[nb] - Zk[qi], axis=-1))))
        A_loc = Ak[nb] - Ak[nb].mean(axis=0, keepdims=True)
        local_a_stds.append(float(np.mean(np.std(A_loc[:, :12], axis=0))))
        # Local SVD of centered action matrix (16 x 22) -> effective rank & condition number of top 12 leg dims
        sv = np.linalg.svd(A_loc[:, :12], compute_uv=False)
        sv2 = sv ** 2
        p_sv = sv2 / max(sv2.sum(), 1e-12)
        eff_rank = float(np.exp(-np.sum(p_sv * np.log(np.maximum(p_sv, 1e-12)))))
        cond_12 = float(sv[0] / max(sv[-1], 1e-8))
        local_eff_ranks.append(eff_rank)
        local_cond_nums.append(min(cond_12, 1e6))
        # Matched-state pair differences: ||a_nb - a_qi|| vs ||Δdq_nb - Δdq_qi|| and ||Δv_nb - Δv_qi||
        for c in nb[:6]:
            pair_da_norms.append(float(np.linalg.norm(Ak[c, :12] - Ak[qi, :12])))
            pair_ddq_norms.append(float(np.linalg.norm(Yk[c, 31:43] - Yk[qi, 31:43])))
            pair_dv_norms.append(float(np.linalg.norm(Yk[c, 6:9] - Yk[qi, 6:9])))

    # Global design matrix [X_sh[:,:53], X_a] condition number & action-block effective rank
    X_sa = np.concatenate([tr1["X_sh"][:, :53], tr1["X_a"]], axis=-1)
    X_sa_n = (X_sa - X_sa.mean(axis=0)) / np.maximum(X_sa.std(axis=0), 1e-6)
    sv_sa = np.linalg.svd(X_sa_n[: min(8000, len(X_sa_n))], compute_uv=False)
    sv_a = np.linalg.svd(
        (tr1["X_a"] - tr1["X_a"].mean(axis=0)) / np.maximum(tr1["X_a"].std(axis=0), 1e-6), compute_uv=False
    )
    p_a = (sv_a ** 2) / max((sv_a ** 2).sum(), 1e-12)
    global_a_eff_rank = float(np.exp(-np.sum(p_a * np.log(np.maximum(p_a, 1e-12)))))

    local_ident = {
        "global_sa_cond_num": round(float(sv_sa[0] / max(sv_sa[-1], 1e-8)), 2),
        "global_action22_eff_rank": round(global_a_eff_rank, 3),
        "knn16_state_dist_mean": round(float(np.mean(local_s_dists)), 4) if local_s_dists else None,
        "knn16_local_act_std_legs12_mean": round(float(np.mean(local_a_stds)), 4) if local_a_stds else None,
        "knn16_local_act12_eff_rank_mean": round(float(np.mean(local_eff_ranks)), 3) if local_eff_ranks else None,
        "knn16_local_act12_cond_median": round(float(np.median(local_cond_nums)), 2) if local_cond_nums else None,
        "matched_state_corr_da_vs_ddq": round(float(np.corrcoef(pair_da_norms, pair_ddq_norms)[0, 1]), 4)
        if len(pair_da_norms) > 50
        else None,
        "matched_state_corr_da_vs_dv": round(float(np.corrcoef(pair_da_norms, pair_dv_norms)[0, 1]), 4)
        if len(pair_da_norms) > 50
        else None,
    }

    # 3. Diagnostic Regressions A0 / A1 / B / C (H=1 and H=8) — Ridge + MLP
    X_B_tr = np.concatenate([X_A1_tr, tr1["X_a"]], axis=-1)
    X_B_te = np.concatenate([X_A1_te, te1["X_a"]], axis=-1)
    X_C_tr = np.concatenate([X_A1_tr, a_res_tr], axis=-1)
    X_C_te = np.concatenate([X_A1_te, a_res_te], axis=-1)

    # State-matched action shuffle on TEST set (find kNN in standardized X_A1_te, excluding temporal neighbors ±15)
    Z_te = (X_A1_te - X_A1_tr.mean(axis=0)) / np.maximum(X_A1_tr.std(axis=0), 1e-6)
    tree_te = cKDTree(Z_te)
    k_q = min(36, len(Z_te))
    _, nbrs_te = tree_te.query(Z_te, k=k_q)
    shuf_idx = np.arange(len(Z_te))
    matched_dists_te = []
    for qi in range(len(Z_te)):
        chosen = None
        for c in nbrs_te[qi]:
            if c != qi and not (te1["sid"][c] == te1["sid"][qi] and abs(int(te1["t"][c]) - int(te1["t"][qi])) < 15):
                chosen = int(c)
                break
        if chosen is None:
            chosen = int(nbrs_te[qi, -1])
        shuf_idx[qi] = chosen
        matched_dists_te.append(float(np.linalg.norm(Z_te[chosen] - Z_te[qi])))
    X_B_te_matched_shuf = np.concatenate([X_A1_te, te1["X_a"][shuf_idx]], axis=-1)
    matched_act_diff_rms = float(np.sqrt(np.mean((te1["X_a"][shuf_idx] - te1["X_a"]) ** 2)))

    ridge_h1 = {}
    ridge_models = {}
    for mname, Xtr, Xte in [
        ("A0_state_hist_only", tr1["X_sh"], te1["X_sh"]),
        ("A1_state_hist_prev_act", X_A1_tr, X_A1_te),
        ("B_plus_action_t", X_B_tr, X_B_te),
        ("C_plus_action_resid", X_C_tr, X_C_te),
    ]:
        _, alpha, W, mx, sx, my, Yp = select_best_ridge(Xtr, tr1["Y"], Xte, te1["Y"])
        ridge_h1[mname] = {"alpha": alpha, "metrics": eval_target_groups(te1["Y"], Yp)}
        ridge_models[mname] = (W, mx, sx, my)

    # Evaluate Model B on state-matched shuffled actions
    Wb, mxb, sxb, myb = ridge_models["B_plus_action_t"]
    Yp_shuf = pred_ridge(X_B_te_matched_shuf, Wb, mxb, sxb, myb)
    ridge_h1["B_state_matched_action_shuffle"] = {
        "matched_state_l2_mean": round(float(np.mean(matched_dists_te)), 4),
        "matched_action_rms_diff": round(matched_act_diff_rms, 4),
        "metrics": eval_target_groups(te1["Y"], Yp_shuf),
    }

    # Action lag sweep (-2, -1, 0, +1, +2) for H=1 Ridge B (EXPOSES EXACT TIMING SHIFT!)
    lag_sweep_h1 = {}
    for lag in (-2, -1, 0, 1, 2):
        trl = build_regression_samples(train_trajs, hist_len=4, horizon=1, action_lag=lag)
        tel = build_regression_samples(test_trajs, hist_len=4, horizon=1, action_lag=lag)
        # Note: use A0 (state hist ONLY, without prev_action) + action[t+lag] so prev_action doesn't mask lag=-1!
        Xtr_base = trl["X_sh"]
        Xte_base = tel["X_sh"]
        _, _, _, _, _, _, Yp_base = select_best_ridge(Xtr_base, trl["Y"], Xte_base, tel["Y"])
        _, _, _, _, _, _, Yp_lag = select_best_ridge(
            np.concatenate([Xtr_base, trl["X_a"]], axis=-1),
            trl["Y"],
            np.concatenate([Xte_base, tel["X_a"]], axis=-1),
            tel["Y"],
        )
        m_base = eval_target_groups(tel["Y"], Yp_base)
        m_lag = eval_target_groups(tel["Y"], Yp_lag)
        lag_sweep_h1[f"lag_{lag:+d}"] = {
            "dv_xyz_r2_base": m_base["dv_xyz"]["r2"],
            "dv_xyz_r2_with_act": m_lag["dv_xyz"]["r2"],
            "dv_xyz_delta_r2": round(m_lag["dv_xyz"]["r2"] - m_base["dv_xyz"]["r2"], 5),
            "ddq_legs12_r2_base": m_base["ddq_vel_legs12"]["r2"],
            "ddq_legs12_r2_with_act": m_lag["ddq_vel_legs12"]["r2"],
            "ddq_legs12_delta_r2": round(m_lag["ddq_vel_legs12"]["r2"] - m_base["ddq_vel_legs12"]["r2"], 5),
            "ddq_all22_delta_r2": round(m_lag["ddq_vel_all22"]["r2"] - m_base["ddq_vel_all22"]["r2"], 5),
            "dw_xyz_delta_r2": round(m_lag["dw_xyz"]["r2"] - m_base["dw_xyz"]["r2"], 5),
        }

    # H=8 Ridge (state hist + prev_act vs + action[t..t+7] mean/flat? Use action_t..action_{t+7} for H8!)
    X8_A0_tr, X8_A0_te = tr8["X_sh"], te8["X_sh"]
    X8_A1_tr = np.concatenate([tr8["X_sh"], tr8["X_pa"]], axis=-1)
    X8_A1_te = np.concatenate([te8["X_sh"], te8["X_pa"]], axis=-1)
    # Build 8-step action block [a_t, ..., a_{t+7}] for H=8
    def _build_h8_act_block(trajs):
        blks = []
        for tr in trajs:
            A = tr["action"]
            for seg_s, seg_e in get_valid_segments(tr, min_len=4 + 8 + 8):
                ts = np.arange(seg_s + 3, seg_e - 8)
                if len(ts) == 0:
                    continue
                blks.append(np.concatenate([A[ts + k] for k in range(8)], axis=-1))
        return np.concatenate(blks, axis=0)
    A8_tr = _build_h8_act_block(train_trajs)
    A8_te = _build_h8_act_block(test_trajs)
    ridge_h8 = {}
    for mname, Xtr, Xte in [
        ("A0_state_hist_only", X8_A0_tr, X8_A0_te),
        ("A1_state_hist_prev_act", X8_A1_tr, X8_A1_te),
        ("B_plus_action_t_to_t7", np.concatenate([X8_A1_tr, A8_tr], axis=-1), np.concatenate([X8_A1_te, A8_te], axis=-1)),
    ]:
        _, alpha, _, _, _, _, Yp = select_best_ridge(Xtr, tr8["Y"], Xte, te8["Y"])
        ridge_h8[mname] = {"alpha": alpha, "metrics": eval_target_groups(te8["Y"], Yp)}

    # Lightweight nonlinear MLP A1 / B / C (+ state-matched shuffle) for H=1
    mlp_h1 = {}
    if run_mlp:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for mname, Xtr, Xte in [
            ("A0_state_hist_only", tr1["X_sh"], te1["X_sh"]),
            ("A1_state_hist_prev_act", X_A1_tr, X_A1_te),
            ("B_plus_action_t", X_B_tr, X_B_te),
            ("C_plus_action_resid", X_C_tr, X_C_te),
        ]:
            mdl, st, Yp = fit_and_eval_mlp(Xtr, tr1["Y"], Xte, te1["Y"], device=device)
            mlp_h1[mname] = {"metrics": eval_target_groups(te1["Y"], Yp)}
            if mname == "B_plus_action_t":
                # Save diagnostic MLP B independently
                torch.save(
                    {"state_dict": mdl.state_dict(), "stats": st, "dataset": name},
                    REG_DIR / f"diag_mlp_B_{save_prefix}.pt",
                )
                with torch.no_grad():
                    Xsh_t = torch.from_numpy(
                        ((X_B_te_matched_shuf - st["mu_x"]) / st["sd_x"]).astype(np.float32)
                    ).to(device)
                    Yp_sh = mdl(Xsh_t).cpu().numpy() * st["sd_y"] + st["mu_y"]
                mlp_h1["B_state_matched_action_shuffle"] = {
                    "metrics": eval_target_groups(te1["Y"], Yp_sh.astype(np.float64))
                }

    return {
        "name": name,
        "n_train_samples_h1": int(len(tr1["Y"])),
        "n_test_samples_h1": int(len(te1["Y"])),
        "n_train_trajs": len(train_trajs),
        "n_test_trajs": len(test_trajs),
        "state_action_collinearity": collinearity,
        "local_identifiability": local_ident,
        "ridge_h1": ridge_h1,
        "ridge_h1_action_lag_sweep": lag_sweep_h1,
        "ridge_h8": ridge_h8,
        "mlp_h1": mlp_h1,
    }


# ---------------------------------------------------------------------------
# Section 5A & Section 6: Action Stats, Effective Sample Size, Latent & Field Coverage
# ---------------------------------------------------------------------------
def integrated_autocorr_time(series_list: list[np.ndarray], max_lag: int = 100) -> float:
    """Compute integrated autocorrelation time tau_int = 0.5 + sum_{k=1..M} rho(k) (Geyer initial positive seq)."""
    # Pool centered segments
    cat = np.concatenate(series_list, axis=0)
    mu = cat.mean(axis=0, keepdims=True)
    var = np.maximum(np.var(cat, axis=0), 1e-12)
    D = cat.shape[1]
    taus = []
    for d in range(D):
        num = np.zeros(max_lag + 1)
        cnt = np.zeros(max_lag + 1)
        for seg in series_list:
            x = seg[:, d] - mu[0, d]
            L = len(x)
            for k in range(1, min(max_lag + 1, L - 5)):
                num[k] += float(np.dot(x[:-k], x[k:]))
                cnt[k] += (L - k)
        rho = np.where(cnt > 0, (num / np.maximum(cnt, 1.0)) / var[d], 0.0)
        # Truncate at first negative autocorrelation (initial positive cutoff)
        tau = 0.5
        for k in range(1, max_lag + 1):
            if rho[k] <= 0.0:
                break
            tau += float(rho[k])
        taus.append(tau)
    return float(np.mean(taus))


def compute_effective_rank(X: np.ndarray) -> dict[str, float]:
    Xc = X - X.mean(axis=0, keepdims=True)
    sd = np.maximum(Xc.std(axis=0, keepdims=True), 1e-8)
    Xn = Xc / sd
    cov = (Xn.T @ Xn) / max(len(Xn) - 1, 1)
    eig = np.maximum(np.linalg.eigvalsh(cov), 0.0)[::-1]
    s = eig.sum()
    if s < 1e-12:
        return {"eff_rank_entropy": 0.0, "participation_ratio": 0.0, "top5_var_frac": 0.0}
    p = eig / s
    er = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-12)))))
    pr = float((s ** 2) / max(np.sum(eig ** 2), 1e-12))
    top5 = float(eig[:5].sum() / s)
    return {
        "eff_rank_entropy": round(er, 3),
        "participation_ratio": round(pr, 3),
        "top5_var_frac": round(top5, 4),
    }


def extract_slow_fast_latents(trajs: list[dict[str, np.ndarray]], ckpt_path: Path, max_samples: int = 3500) -> tuple[np.ndarray, np.ndarray]:
    """Extract D_group_10500 Slow & Fast Encoder latents read-only for coverage/kNN distance audit."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    enc_d = dict(cfg.get("encoder", {}))
    fenc_d = dict(cfg.get("fast_encoder", {}))
    if "dilations" in enc_d:
        enc_d["dilations"] = tuple(enc_d["dilations"])
    if "dilations" in fenc_d:
        fenc_d["dilations"] = tuple(fenc_d["dilations"])
    slow_cfg = HistoryEncoderCfg(**{k: v for k, v in enc_d.items() if k in HistoryEncoderCfg.__dataclass_fields__})
    fast_cfg = FastEncoderCfg(**{k: v for k, v in fenc_d.items() if k in FastEncoderCfg.__dataclass_fields__})

    slow_enc = HistoryContextEncoder(slow_cfg).to(device)
    fast_enc = FastContextEncoder(fast_cfg).to(device)
    slow_enc.load_state_dict(ckpt["history_encoder"])
    fast_enc.load_state_dict(ckpt["fast_encoder"])
    slow_enc.eval()
    fast_enc.eval()

    L_fast = fast_cfg.history_length
    L_slow = slow_cfg.history_length
    fast_wins, fast_masks, slow_wins, slow_masks = [], [], [], []
    per_traj_cap = max(1, max_samples // max(len(trajs), 1))
    for tr in trajs:
        e97 = tr["enc97"].astype(np.float32)
        taken = 0
        for s, e in get_valid_segments(tr, min_len=L_fast + 8):
            avail = e - (s + L_fast - 1)
            if avail <= 0:
                continue
            stride = max(1, avail // max(1, per_traj_cap))
            for t in range(s + L_fast - 1, e, stride):
                fw = e97[t - L_fast + 1 : t + 1]
                fm = np.ones((L_fast,), dtype=np.float32)
                sw_start = max(s, t - L_slow + 1)
                sw_raw = e97[sw_start : t + 1]
                if len(sw_raw) < L_slow:
                    n_pad = L_slow - len(sw_raw)
                    sw = np.concatenate([np.zeros((n_pad, 97), dtype=np.float32), sw_raw], axis=0)
                    sm = np.concatenate([np.zeros((n_pad,), dtype=np.float32), np.ones((len(sw_raw),), dtype=np.float32)])
                else:
                    sw = sw_raw
                    sm = np.ones((L_slow,), dtype=np.float32)
                fast_wins.append(fw)
                fast_masks.append(fm)
                slow_wins.append(sw)
                slow_masks.append(sm)
                taken += 1
                if taken >= per_traj_cap or len(fast_wins) >= max_samples:
                    break
            if taken >= per_traj_cap or len(fast_wins) >= max_samples:
                break
        if len(fast_wins) >= max_samples:
            break

    F_arr = np.stack(fast_wins, axis=0)
    FM_arr = np.stack(fast_masks, axis=0)
    S_arr = np.stack(slow_wins, axis=0)
    SM_arr = np.stack(slow_masks, axis=0)
    zf_l, zs_l = [], []
    with torch.no_grad():
        for i in range(0, len(F_arr), 256):
            ft = torch.from_numpy(F_arr[i : i + 256]).to(device)
            fm = torch.from_numpy(FM_arr[i : i + 256]).to(device)
            st = torch.from_numpy(S_arr[i : i + 256]).to(device)
            sm = torch.from_numpy(SM_arr[i : i + 256]).to(device)
            zf_l.append(fast_enc(ft, fm).cpu().numpy())
            zs_l.append(slow_enc(st, sm).cpu().numpy())
    return np.concatenate(zs_l, axis=0).astype(np.float64), np.concatenate(zf_l, axis=0).astype(np.float64)


def compute_coverage_and_stats(name: str, trajs: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    """Compute Section 5A (action spectrum/stats) & Section 6 (windows, N_eff, coverage, outliers)."""
    total_frames = sum(len(tr["valid"]) for tr in trajs)
    valid_frames = sum(int(tr["valid"].sum()) for tr in trajs)
    # Count legal WM H8 and BPTT H24 windows (min_age=16)
    n_h8, n_h24 = 0, 0
    segs_vb, segs_act, segs_qleg = [], [], []
    vb_l, wb_l, q_l, dq_l, eff_l, act_l, da_l, cmd_l = [], [], [], [], [], [], [], []
    psd_a_sum, psd_w = None, 0.0
    nperseg = 128

    sub_lt4, dt_anom, slip_cnt, reinit_cnt, n_meta = 0, 0, 0, 0, 0

    for tr in trajs:
        v = tr["valid"].astype(bool)
        if tr.get("substep_count") is not None:
            sub_lt4 += int(np.sum((tr["substep_count"] < 4) & v))
            n_meta += int(v.sum())
        if tr.get("transition_dt_s") is not None:
            dt_arr = tr["transition_dt_s"]
            dt_anom += int(np.sum(((dt_arr < 0.018) | (dt_arr > 0.022)) & v))
        if tr.get("est_slip") is not None:
            slip_cnt += int(np.sum(np.any(tr["est_slip"], axis=-1) & v))
        if tr.get("est_reinit") is not None:
            reinit_cnt += int(np.sum(tr["est_reinit"] & v))

        for s, e in get_valid_segments(tr, min_len=2):
            L = e - s
            if L > 16 + 8:
                n_h8 += L - 16 - 8
            if L > 16 + 24:
                n_h24 += L - 16 - 24
            if L >= 32:
                S = extract_body_state(tr)[s:e]
                vb = S[:, 6:9]
                wb = S[:, 3:6]
                q = S[:, 9:31]
                dq = S[:, 31:53]
                act = tr["action"][s:e]
                eff = tr["enc97"][s:e, 72:94]
                cmd = tr["command"][s:e]
                segs_vb.append(vb)
                segs_act.append(act)
                segs_qleg.append(q[:, :12])
                vb_l.append(vb)
                wb_l.append(wb)
                q_l.append(q)
                dq_l.append(dq)
                eff_l.append(eff)
                act_l.append(act)
                da_l.append(np.diff(act, axis=0))
                cmd_l.append(cmd)
                if L >= nperseg:
                    f, pa = signal.welch(act, fs=50.0, nperseg=nperseg, axis=0)
                    psd_a_sum = pa * L if psd_a_sum is None else psd_a_sum + pa * L
                    psd_w += L

    vb = np.concatenate(vb_l)
    wb = np.concatenate(wb_l)
    q = np.concatenate(q_l)
    dq = np.concatenate(dq_l)
    eff = np.concatenate(eff_l)
    act = np.concatenate(act_l)
    da = np.concatenate(da_l)
    cmd = np.concatenate(cmd_l)

    tau_vb = integrated_autocorr_time(segs_vb, max_lag=120)
    tau_act = integrated_autocorr_time(segs_act, max_lag=120)
    tau_q = integrated_autocorr_time(segs_qleg, max_lag=120)

    # Action PSD band energy fractions
    bands = [(0.2, 2.0, "0-2Hz"), (2.0, 5.0, "2-5Hz"), (5.0, 12.0, "5-12Hz"), (12.0, 24.5, "12-25Hz")]
    act_psd = {}
    if psd_a_sum is not None:
        pa = psd_a_sum / psd_w
        tot_e = np.maximum(np.sum(pa, axis=0), 1e-12)
        for flo, fhi, bname in bands:
            bm = (f >= flo) & (f < fhi)
            frac = np.sum(pa[bm], axis=0) / tot_e
            act_psd[bname] = {
                "all22_mean_frac": round(float(np.mean(frac)), 4),
                "legs12_mean_frac": round(float(np.mean(frac[:12])), 4),
                "arms8_mean_frac": round(float(np.mean(frac[14:22])), 4),
            }

    def _quantiles_3d(arr, names):
        out = {}
        for i, ax in enumerate(names):
            x = arr[:, i]
            out[ax] = {
                "mean": round(float(x.mean()), 4),
                "std": round(float(x.std()), 4),
                "p05": round(float(np.percentile(x, 5)), 4),
                "p50": round(float(np.percentile(x, 50)), 4),
                "p95": round(float(np.percentile(x, 95)), 4),
                "min": round(float(x.min()), 4),
                "max": round(float(x.max()), 4),
            }
        return out

    # Outlier (>5 sigma) & saturation rates
    def _outlier_frac(arr):
        z = np.abs((arr - arr.mean(axis=0)) / np.maximum(arr.std(axis=0), 1e-6))
        return round(float(np.mean(np.any(z > 5.0, axis=-1))), 5)

    return {
        "dataset": name,
        "n_trajs_or_sessions": len(trajs),
        "total_frames": int(total_frames),
        "valid_frames": int(valid_frames),
        "duration_s": round(valid_frames * 0.02, 1),
        "legal_wm_h8_windows": int(n_h8),
        "legal_bptt_h24_windows": int(n_h24),
        "window_overlap_factor_h8": round(8.0 * n_h8 / max(valid_frames, 1), 2),
        "window_overlap_factor_h24": round(24.0 * n_h24 / max(valid_frames, 1), 2),
        "autocorr_time_frames": {
            "v_b": round(tau_vb, 2),
            "action": round(tau_act, 2),
            "q_leg": round(tau_q, 2),
            "v_b_s": round(tau_vb * 0.02, 3),
            "action_s": round(tau_act * 0.02, 3),
        },
        "effective_independent_samples_neff": {
            "by_vb_acf": int(round(valid_frames / max(2.0 * tau_vb, 1.0))),
            "by_action_acf": int(round(valid_frames / max(2.0 * tau_act, 1.0))),
            "by_qleg_acf": int(round(valid_frames / max(2.0 * tau_q, 1.0))),
            "non_overlapping_h8_blocks": int(valid_frames // 8),
            "non_overlapping_h24_blocks": int(valid_frames // 24),
        },
        "action_stats": {
            "all22_std_mean": round(float(np.mean(np.std(act, axis=0))), 4),
            "legs12_std_mean": round(float(np.mean(np.std(act[:, :12], axis=0))), 4),
            "arms8_std_mean": round(float(np.mean(np.std(act[:, 14:22], axis=0))), 4),
            "da_rms_legs12_mean": round(float(np.mean(np.sqrt(np.mean(da[:, :12] ** 2, axis=0)))), 4),
            "da_rms_all22_mean": round(float(np.mean(np.sqrt(np.mean(da ** 2, axis=0)))), 4),
            "clip_gt7p9_frac": round(float(np.mean(np.any(np.abs(act) >= 7.9, axis=-1))), 5),
            "psd_band_fracs": act_psd,
            "per_joint_std": {Q1_CANONICAL_JOINT_NAMES[j]: round(float(np.std(act[:, j])), 4) for j in range(22)},
            "per_joint_da_rms": {
                Q1_CANONICAL_JOINT_NAMES[j]: round(float(np.sqrt(np.mean(da[:, j] ** 2))), 4) for j in range(22)
            },
        },
        "field_distributions": {
            "v_b": _quantiles_3d(vb, ["vx", "vy", "vz"]),
            "w_b": _quantiles_3d(wb, ["wx", "wy", "wz"]),
            "command": _quantiles_3d(cmd, ["cmd_vx", "cmd_vy", "cmd_wz"]),
            "q_legs12_std_mean": round(float(np.mean(np.std(q[:, :12], axis=0))), 4),
            "dq_legs12_std_mean": round(float(np.mean(np.std(dq[:, :12], axis=0))), 4),
            "eff_legs12_std_mean": round(float(np.mean(np.std(eff[:, :12], axis=0))), 4),
            "eff_arms8_std_mean": round(float(np.mean(np.std(eff[:, 14:22], axis=0))), 4),
        },
        "effective_ranks": {
            "q_22": compute_effective_rank(q),
            "dq_22": compute_effective_rank(dq),
            "effort_22": compute_effective_rank(eff),
            "action_22": compute_effective_rank(act),
        },
        "anomalies_and_saturation": {
            "eff_sat_95pct_any_joint_frac": round(float(np.mean(np.any(np.abs(eff) >= 0.95 * EFF_LIM, axis=-1))), 5),
            "eff_outlier_5sigma_frac": _outlier_frac(eff),
            "dq_outlier_5sigma_frac": _outlier_frac(dq),
            "vb_outlier_5sigma_frac": _outlier_frac(vb),
            "substep_lt4_frac": round(sub_lt4 / max(n_meta, 1), 5) if n_meta > 0 else None,
            "dt_outside_18_22ms_frac": round(dt_anom / max(n_meta, 1), 5) if n_meta > 0 else None,
            "est_slip_any_frac": round(slip_cnt / max(n_meta, 1), 5) if n_meta > 0 else None,
            "est_reinit_frac": round(reinit_cnt / max(n_meta, 1), 5) if n_meta > 0 else None,
        },
        "_arrays_for_knn": {
            "vb": vb,
            "cmd": cmd,
            "q_leg": q[:, :12],
            "dq_leg": dq[:, :12],
            "eff_leg": eff[:, :12],
            "act": act,
        },
    }


def knn_overlap_distance(ref_arr: np.ndarray, qry_arr: np.ndarray, max_n: int = 5000) -> dict[str, float]:
    """Standardize by ref_arr, compute nearest-neighbor distance from qry -> ref and ref -> ref baseline."""
    rng = np.random.default_rng(123)
    if len(ref_arr) > max_n:
        ref_arr = ref_arr[rng.choice(len(ref_arr), max_n, replace=False)]
    if len(qry_arr) > max_n:
        qry_arr = qry_arr[rng.choice(len(qry_arr), max_n, replace=False)]
    mu = ref_arr.mean(axis=0, keepdims=True)
    sd = np.maximum(ref_arr.std(axis=0, keepdims=True), 1e-6)
    Rn = (ref_arr - mu) / sd
    Qn = (qry_arr - mu) / sd
    tree = cKDTree(Rn)
    # Ref-to-ref leave-one-out distance (k=2, take 2nd)
    d_rr, _ = tree.query(Rn, k=2)
    d_rr = d_rr[:, 1]
    d_qr, _ = tree.query(Qn, k=1)
    p95_ref = float(np.percentile(d_rr, 95))
    return {
        "ref_self_nn_p50": round(float(np.median(d_rr)), 4),
        "ref_self_nn_p95": round(p95_ref, 4),
        "qry_to_ref_nn_p50": round(float(np.median(d_qr)), 4),
        "qry_to_ref_nn_p95": round(float(np.percentile(d_qr, 95)), 4),
        "nn_ratio_p50": round(float(np.median(d_qr) / max(np.median(d_rr), 1e-6)), 3),
        "qry_inside_ref_p95_frac": round(float(np.mean(d_qr <= p95_ref)), 4),
    }


def main() -> None:
    print("[Part 2] Loading datasets...")
    h6_gt = load_pt_trajs(PATHS["h6_gt"])
    h6_rts = load_pt_trajs(PATHS["h6_rts"])
    base_gt = load_pt_trajs(PATHS["base_gt"], max_b=36)
    dg_gt = load_pt_trajs(PATHS["dg_gt"], max_b=36)
    dg_rts = load_pt_trajs(PATHS["dg_rts"], max_b=36)
    real_splits = load_real_splits()

    print("[Part 2] Running Sec 5 Action Identifiability regressions (STRICT full-session holdout)...")
    sec5_ident = {}
    splits_to_run = [
        ("h6_gt_4tr_2te", h6_gt[:4], h6_gt[4:], "h6_gt", True),
        ("h6_rts_4tr_2te", h6_rts[:4], h6_rts[4:], "h6_rts", True),
        ("base_gt_24tr_12te", base_gt[:24], base_gt[24:36], "base_gt", True),
        ("dg_gt_24tr_12te", dg_gt[:24], dg_gt[24:36], "dg_gt", True),
        ("dg_rts_24tr_12te", dg_rts[:24], dg_rts[24:36], "dg_rts", True),
        # Matched small-sample 4tr/2te from dg_rts to decouple volume vs physics!
        ("dg_rts_matched6_4tr_2te", dg_rts[:4], dg_rts[4:6], "dg_rts_6", False),
        ("real_22tr_to_holdout4", real_splits["train"], real_splits["holdout_4"], "real_h4", True),
        ("real_22tr_to_challenge10", real_splits["train"], real_splits["challenge_10"], "real_c10", True),
    ]
    for sname, tr_l, te_l, pref, do_mlp in splits_to_run:
        print(f"  -> {sname} (train={len(tr_l)} trajs, test={len(te_l)} trajs)...")
        sec5_ident[sname] = run_identifiability_suite(sname, tr_l, te_l, save_prefix=pref, run_mlp=do_mlp)

    print("[Part 2] Running Sec 6 Coverage, N_eff, and Latent/Field Overlap audit...")
    cov_raw = {}
    arrays_store = {}
    for dname, dtrajs in [
        ("h6_gt", h6_gt),
        ("h6_rts", h6_rts),
        ("base_gt_36", base_gt),
        ("dg_gt_36", dg_gt),
        ("dg_rts_36", dg_rts),
        ("real_train22", real_splits["train"]),
        ("real_holdout4", real_splits["holdout_4"]),
        ("real_challenge10", real_splits["challenge_10"]),
    ]:
        res = compute_coverage_and_stats(dname, dtrajs)
        arrays_store[dname] = res.pop("_arrays_for_knn")
        cov_raw[dname] = res

    # Extract D_group_10500 Slow & Fast latents
    print("[Part 2] Extracting D_group_10500 Slow/Fast latents (read-only)...")
    latents_store = {}
    latent_ranks = {}
    for dname, dtrajs in [
        ("h6_gt", h6_gt),
        ("dg_gt_36", dg_gt),
        ("dg_rts_36", dg_rts),
        ("real_train22", real_splits["train"]),
        ("real_holdout4", real_splits["holdout_4"]),
        ("real_challenge10", real_splits["challenge_10"]),
    ]:
        zs, zf = extract_slow_fast_latents(dtrajs, PATHS["d_group_ckpt"], max_samples=3500)
        latents_store[dname] = {"z_slow": zs, "z_fast": zf}
        latent_ranks[dname] = {
            "n_samples": int(len(zs)),
            "z_slow_rank": compute_effective_rank(zs),
            "z_fast_rank": compute_effective_rank(zf),
            "z_slow_norm_mean": round(float(np.mean(np.linalg.norm(zs, axis=-1))), 4),
            "z_fast_norm_mean": round(float(np.mean(np.linalg.norm(zf, axis=-1))), 4),
        }

    # SIM <-> REAL kNN overlap distances across physical spaces & latents
    knn_comparisons = {}
    for pair_name, ref_k, qry_k in [
        ("real_train22_vs_dg_rts", "dg_rts_36", "real_train22"),
        ("real_challenge10_vs_dg_rts", "dg_rts_36", "real_challenge10"),
        ("h6_rts_vs_dg_rts", "dg_rts_36", "h6_rts"),
        ("real_holdout4_vs_real_train22", "real_train22", "real_holdout4"),
        ("real_challenge10_vs_real_train22", "real_train22", "real_challenge10"),
    ]:
        comp = {}
        for fld in ("vb", "cmd", "q_leg", "dq_leg", "eff_leg", "act"):
            comp[fld] = knn_overlap_distance(arrays_store[ref_k][fld], arrays_store[qry_k][fld])
        if ref_k in latents_store and qry_k in latents_store:
            comp["z_slow"] = knn_overlap_distance(latents_store[ref_k]["z_slow"], latents_store[qry_k]["z_slow"])
            comp["z_fast"] = knn_overlap_distance(latents_store[ref_k]["z_fast"], latents_store[qry_k]["z_fast"])
        knn_comparisons[pair_name] = comp

    report = {
        "sec5_action_identifiability": sec5_ident,
        "sec6_coverage_and_neff": cov_raw,
        "sec6_latent_coverage": latent_ranks,
        "sec6_sim_real_knn_overlap": knn_comparisons,
    }
    out_path = OUT_DIR / "audit_part2_identifiability_coverage.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Part 2] Saved -> {out_path}")

    # Console highlights
    print("\n=== PART 2 KEY HIGHLIGHTS (Action Identifiability H=1) ===")
    for k, v in sec5_ident.items():
        r = v["ridge_h1"]
        a0_dq = r["A0_state_hist_only"]["metrics"]["ddq_vel_legs12"]["r2"]
        a1_dq = r["A1_state_hist_prev_act"]["metrics"]["ddq_vel_legs12"]["r2"]
        b_dq = r["B_plus_action_t"]["metrics"]["ddq_vel_legs12"]["r2"]
        sh_dq = r["B_state_matched_action_shuffle"]["metrics"]["ddq_vel_legs12"]["r2"]
        a1_dv = r["A1_state_hist_prev_act"]["metrics"]["dv_xyz"]["r2"]
        b_dv = r["B_plus_action_t"]["metrics"]["dv_xyz"]["r2"]
        sh_dv = r["B_state_matched_action_shuffle"]["metrics"]["dv_xyz"]["r2"]
        c_act = v["state_action_collinearity"]["s_hist4_plus_prev_act"]["r2_legs12_mean"]
        print(
            f"  {k:26s} | R2(s,h->a)={c_act:.3f} | ddq_leg R2: A0={a0_dq:.3f} A1={a1_dq:.3f} B={b_dq:.3f} (Δ={b_dq-a1_dq:+.4f}, shuf={sh_dq:.3f}) "
            f"| dv R2: A1={a1_dv:.3f} B={b_dv:.3f} (Δ={b_dv-a1_dv:+.4f}, shuf={sh_dv:.3f})"
        )
    print("\n=== ACTION LAG SWEEP (ΔR² over A0 for ddq_legs12) ===")
    for k in ("h6_gt_4tr_2te", "h6_rts_4tr_2te", "dg_gt_24tr_12te", "dg_rts_24tr_12te", "real_22tr_to_holdout4", "real_22tr_to_challenge10"):
        sw = sec5_ident[k]["ridge_h1_action_lag_sweep"]
        row = " ".join(f"{lg}:{sw[lg]['ddq_legs12_delta_r2']:+.4f}" for lg in ("lag_-2", "lag_-1", "lag_+0", "lag_+1", "lag_+2"))
        print(f"  {k:26s} | {row}")


if __name__ == "__main__":
    main()
