"""Standard Q1 Real-Robot / Real-Style Pool Ingestion, Cleaning, Mirroring & Identifiability Gate.

Single source of truth used across Step 3 continual learning and the production CLI
`q1_real_continual_pipeline.py`:
  1. Parses raw onboard `.q1bin` directories strictly mocap-free (`q1bin_io`).
  2. Runs locked velocity supervision (`RTS_adapt_s15` or `Comp_fc1p5_disjoint`), keeping
     E1 / RTS / Comp velocity tracks side-by-side when requested.
  3. Enforces hard frame-quality gates:
       - Filters stale observations with `obs_age_ms > max_obs_age_ms` (default `8.0 ms`).
       - Filters fallen / prone frames (`g_b_z > -cos(max_tilt_deg)`, default `g_b_z > -0.70`,
         plus optional pre-fall margin frames).
       - Enforces strictly contiguous episode / `rts_chunk_id` isolation (zero seam crossings).
  4. Applies exact 2x full-trajectory L/R mirror augmentation (`mirror_aug.py`) when enabled.
  5. Audits full-trajectory holdout Ridge action-identifiability (`A1 R^2`, `B R^2`, `dvx ΔR^2`,
     `dvy ΔR^2`, state-matched Shuffle drop, `R^2(s,h->a)` legs12, and state-matched `loc_a_std`).
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

from q1_supermimic.continual.mirror_aug import augment_pool_dict_with_mirror, ensure_pool_chunk_ids
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    STEP_CONVENTION_PRE,
    ExperiencePool,
    build_pool_from_dict,
)
from q1_supermimic.state_estimation.complementary_imu import (
    COMP_CONFIGS,
    COMP_RTS_IMU_FC1P5_DISJOINT_CFG,
    CompIMUCfg,
    build_state57_from_comp_torch,
    run_e1_rts_comp_200hz,
)
from q1_supermimic.state_estimation.q1bin_io import (
    DEFAULT_JOINT_POS_NP,
    POLICY_DT_S,
    check_onboard_action_consistency,
    extract_onboard_200hz_stream,
    load_q1bin_session_onboard,
)
from q1_supermimic.state_estimation.rts_smoother import (
    RTS_ADAPT_S15_CFG,
    build_state57_from_rts_torch,
    run_e1_rts_200hz_torch,
)


def sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def _quat_wxyz_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[..., 0, 1] = 2.0 * (x * y - z * w)
    R[..., 0, 2] = 2.0 * (x * z + y * w)
    R[..., 1, 0] = 2.0 * (x * y + z * w)
    R[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[..., 1, 2] = 2.0 * (y * z - x * w)
    R[..., 2, 0] = 2.0 * (x * z - y * w)
    R[..., 2, 1] = 2.0 * (y * z + x * w)
    R[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def detect_fallen_or_prone_frames(
    g_b: np.ndarray,
    *,
    root_z: np.ndarray | None = None,
    terminated: np.ndarray | None = None,
    max_tilt_deg: float = 42.0,
    min_height_m: float = 0.28,
    pre_fall_margin: int = 5,
) -> np.ndarray:
    """Return boolean mask `True` for fallen/prone frames (and optional pre-fall margin)."""
    g = np.asarray(g_b, dtype=np.float64)
    T = int(g.shape[0])
    # Upright robot has g_b ≈ [0, 0, -1]; fallen/tilted has g_b_z > -cos(max_tilt_deg)
    g_z_thresh = -math.cos(math.radians(float(max_tilt_deg)))
    fallen = (~np.all(np.isfinite(g), axis=-1)) | (g[:, 2] > g_z_thresh)
    if root_z is not None:
        rz = np.asarray(root_z, dtype=np.float64)
        fallen = fallen | (~np.isfinite(rz)) | (rz < float(min_height_m))
    if terminated is not None:
        fallen = fallen | np.asarray(terminated, dtype=bool)
    if pre_fall_margin > 0 and np.any(fallen):
        ext = fallen.copy()
        idx = np.flatnonzero(fallen)
        for i in idx:
            lo = max(0, int(i) - int(pre_fall_margin))
            ext[lo : int(i) + 1] = True
        fallen = ext
    return fallen


def compute_episode_boundaries(
    tick_mono_ns: np.ndarray,
    episode_id: np.ndarray,
    mode_code: np.ndarray,
    *,
    step_dt: float = POLICY_DT_S,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = int(tick_mono_ns.shape[0])
    starts = np.zeros(N, dtype=np.int64)
    terminated = np.zeros(N, dtype=bool)
    truncated = np.zeros(N, dtype=bool)
    max_gap_ns = int(round(1.5 * step_dt * 1e9))
    cur = 0
    for i in range(N):
        if i > 0:
            dt_ns = int(tick_mono_ns[i] - tick_mono_ns[i - 1])
            if (
                episode_id[i] != episode_id[i - 1]
                or mode_code[i] != mode_code[i - 1]
                or dt_ns <= 0
                or dt_ns > max_gap_ns
            ):
                truncated[i - 1] = True
                cur = i
        starts[i] = cur
    if N > 0:
        truncated[-1] = True
    return starts, terminated, truncated


def audit_pool_seams_and_contracts(pool_dict: dict[str, Any], *, max_obs_age_ms: float = 8.0) -> dict[str, Any]:
    """Strict seam/leakage/PRE-step contract audit on a pool dictionary."""
    pool = build_pool_from_dict(
        pool_dict,
        label_mode=PROVENANCE_REAL_EST,
        step_convention=STEP_CONVENTION_PRE,
        device="cpu",
    )
    bb_wm, tt_wm = pool.valid_wm_starts(horizon=8, min_age=16, respect_valid=True)
    bb_bp, tt_bp = pool.valid_bptt_starts(min_age=16, respect_valid=True)

    # Check chunk, episode, causal history, and stale leaks on ALL legal WM-8 windows
    rts_cid = pool.rts_chunk_id
    ep_id = pool.episode_id
    starts = pool.starts
    valid = pool.valid
    stale = pool_dict.get("stale_obs")
    obs_delay = pool_dict.get("obs_delay_ms")

    chunk_seams = 0
    ep_seams = 0
    hist_seams = 0
    stale_leaks = 0
    n_wm = int(bb_wm.numel())
    if n_wm > 0:
        # Check every window [t0..t0+8] and causal history [t0-15..t0]
        offsets_f = torch.arange(9, dtype=torch.long)
        t_f = tt_wm[:, None] + offsets_f[None, :]
        b_f = bb_wm[:, None].expand_as(t_f)
        cids_f = rts_cid[b_f, t_f]
        eps_f = ep_id[b_f, t_f]
        chunk_seams = int(((cids_f != cids_f[:, :1]).any(dim=1) | (cids_f[:, 0] <= 0)).sum().item())
        ep_seams = int(((eps_f != eps_f[:, :1]).any(dim=1) | (eps_f[:, 0] <= 0)).sum().item())

        offsets_h = torch.arange(-15, 1, dtype=torch.long)
        t_h = (tt_wm[:, None] + offsets_h[None, :]).clamp(min=0)
        b_h = bb_wm[:, None].expand_as(t_h)
        st_h = starts[b_h, t_h]
        st_0 = starts[bb_wm, tt_wm][:, None]
        hist_seams = int((st_h != st_0).any(dim=1).sum().item())

        if stale is not None and torch.is_tensor(stale):
            stale_leaks = int(stale.bool()[b_f, t_f].any(dim=1).sum().item())
        elif obs_delay is not None and torch.is_tensor(obs_delay):
            stale_leaks = int((obs_delay.float()[b_f, t_f] > float(max_obs_age_ms)).any(dim=1).sum().item())

    # PRE-step contract check: actor72[:, :, 50:72] == prev_action
    v_mask = valid.bool()
    a72_pa_max = (
        float((pool.actor72[:, :, 50:72][v_mask] - pool.prev_action[v_mask]).abs().max().item())
        if bool(v_mask.any())
        else 0.0
    )

    return {
        "shape": list(pool.state_57.shape[:2]),
        "total_frames": int(pool.state_57.shape[0] * pool.state_57.shape[1]),
        "valid_frames": int(v_mask.sum().item()),
        "valid_pct": round(100.0 * float(v_mask.float().mean().item()), 3),
        "unique_rts_chunk_ids": int(torch.unique(rts_cid[rts_cid > 0]).numel()),
        "legal_wm8_starts": n_wm,
        "legal_bptt_starts": int(bb_bp.numel()),
        "rts_chunk_seam_crossings": chunk_seams,
        "episode_seam_crossings": ep_seams,
        "causal_history_seam_crossings": hist_seams,
        "stale_gt8ms_window_leaks": stale_leaks,
        "pre_step_actor72_vs_prev_action_max": round(a72_pa_max, 7),
        "zero_leak_pass": bool(
            chunk_seams == 0
            and ep_seams == 0
            and hist_seams == 0
            and stale_leaks == 0
            and a72_pa_max < 1e-5
        ),
    }


def _fit_ridge_best(
    Xtr: np.ndarray,
    Ytr: np.ndarray,
    Xte: np.ndarray,
    Yte: np.ndarray,
    alphas: tuple[float, ...] = (5.0, 20.0, 100.0, 400.0, 1500.0),
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mx = Xtr.mean(0, keepdims=True)
    sx = np.maximum(Xtr.std(0, keepdims=True), 1e-6)
    my = Ytr.mean(0, keepdims=True)
    Xtrn = (Xtr - mx) / sx
    Xten = (Xte - mx) / sx
    Ytrc = Ytr - my
    D = Xtrn.shape[1]
    XtX = Xtrn.T @ Xtrn
    XtY = Xtrn.T @ Ytrc
    eye = np.eye(D, dtype=np.float64)
    best = None
    for al in alphas:
        W = np.linalg.solve(XtX + float(al) * eye, XtY)
        Yp = Xten @ W + my
        mse = float(np.mean((Yp - Yte) ** 2))
        if best is None or mse < best[0]:
            best = (mse, float(al), W, mx, sx, my, Yp)
    assert best is not None
    return best


def _r2_np(yt: np.ndarray, yp: np.ndarray) -> float:
    return float(1.0 - np.sum((yp - yt) ** 2) / max(np.sum((yt - yt.mean(0, keepdims=True)) ** 2), 1e-12))


def audit_pool_identifiability_loso(
    pool_dict: dict[str, Any],
    *,
    n_folds: int | None = None,
    only_original_if_mirrored: bool = True,
    max_knn_samples: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Full-trajectory holdout Ridge identifiability & exploration audit (ZERO frame-level leakage).

    Returns:
      - `dv_A1_r2`, `dv_B_r2`, `dv_delta_r2`, `dvx_delta_r2`, `dvy_delta_r2`
      - `dv_shuf_r2`, `dv_shuf_drop` (state-matched kNN action counterfactual shuffle drop)
      - `collinearity_r2_legs12` (`R^2(s, h -> a)` on leg 12 joints)
      - `res_act_std_legs12` (conditional residual action std)
      - `loc_a_std_legs12` (state-matched kNN local action std on leg 12 joints)
    """
    s57 = pool_dict["state_57"].detach().cpu().numpy().astype(np.float64)
    a72 = pool_dict["actor72"].detach().cpu().numpy().astype(np.float64)
    act = pool_dict["action"].detach().cpu().numpy().astype(np.float64)
    pact = pool_dict["prev_action"].detach().cpu().numpy().astype(np.float64)
    valid = (
        pool_dict["sample_valid"].detach().cpu().numpy().astype(bool)
        if "sample_valid" in pool_dict
        else pool_dict["valid"].detach().cpu().numpy().astype(bool)
    )
    term = pool_dict["terminated"].detach().cpu().numpy().astype(bool)
    trunc = (
        pool_dict["truncated"].detach().cpu().numpy().astype(bool)
        if "truncated" in pool_dict
        else np.zeros_like(term)
    )
    starts = pool_dict["starts"].detach().cpu().numpy().astype(np.int64)

    B = int(s57.shape[0])
    if only_original_if_mirrored and pool_dict.get("mirror_augmented") and pool_dict.get("n_original_trajs"):
        B = min(B, int(pool_dict["n_original_trajs"]))

    # Build per-trajectory samples strictly within contiguous valid non-reset segments
    per_traj: list[dict[str, np.ndarray]] = []
    for b in range(B):
        T = int(s57.shape[1])
        R = _quat_wxyz_to_rotmat_np(s57[b, :, 3:7])
        v_b = np.einsum("tji,tj->ti", R, s57[b, :, 29:32])
        g_b = a72[b, :, 0:3]
        w_b = a72[b, :, 3:6]
        q_j = s57[b, :, 7:29]
        dq_j = s57[b, :, 35:57]
        S = np.concatenate([g_b, w_b, v_b, q_j, dq_j], axis=-1)  # 53D

        Xa1_l, Xb_l, Y_l, A_l, ts_l = [], [], [], [], []
        for t in range(3, T - 1):
            if not np.all(valid[b, t - 3 : t + 2]):
                continue
            if starts[b, t + 1] != starts[b, t - 3]:
                continue
            if np.any(term[b, t - 3 : t + 1]) or np.any(trunc[b, t - 3 : t + 1]):
                continue
            sh = np.concatenate([S[t - k] for k in range(4)], axis=-1)
            a1 = np.concatenate([sh, pact[b, t]], axis=-1)
            Xa1_l.append(a1)
            Xb_l.append(np.concatenate([a1, act[b, t]], axis=-1))
            Y_l.append(v_b[t + 1] - v_b[t])
            A_l.append(act[b, t])
            ts_l.append(t)
        if len(Xa1_l) >= 32:
            per_traj.append(
                {
                    "Xa1": np.asarray(Xa1_l, dtype=np.float64),
                    "Xb": np.asarray(Xb_l, dtype=np.float64),
                    "Y": np.asarray(Y_l, dtype=np.float64),
                    "A": np.asarray(A_l, dtype=np.float64),
                    "t": np.asarray(ts_l, dtype=np.int32),
                    "sid": np.full(len(Xa1_l), b, dtype=np.int32),
                }
            )

    n_valid_trajs = len(per_traj)
    if n_valid_trajs < 2:
        return {"error": f"Need >=2 valid trajectories for full-trajectory CV, got {n_valid_trajs}"}

    K = min(n_valid_trajs, n_folds if n_folds is not None else (n_valid_trajs if n_valid_trajs <= 8 else 5))
    fold_groups: list[list[int]] = [[] for _ in range(K)]
    for i in range(n_valid_trajs):
        fold_groups[i % K].append(i)

    a1_l, b_l, sh_l, dvx_dr2_l, dvy_dr2_l, r2_a_l, res_std_l = [], [], [], [], [], [], []
    for k in range(K):
        te_idx = fold_groups[k]
        tr_idx = [i for j in range(K) if j != k for i in fold_groups[j]]
        Xtr_a1 = np.concatenate([per_traj[i]["Xa1"] for i in tr_idx], axis=0)
        Xte_a1 = np.concatenate([per_traj[i]["Xa1"] for i in te_idx], axis=0)
        Xtr_b = np.concatenate([per_traj[i]["Xb"] for i in tr_idx], axis=0)
        Xte_b = np.concatenate([per_traj[i]["Xb"] for i in te_idx], axis=0)
        Ytr = np.concatenate([per_traj[i]["Y"] for i in tr_idx], axis=0)
        Yte = np.concatenate([per_traj[i]["Y"] for i in te_idx], axis=0)
        Atr = np.concatenate([per_traj[i]["A"] for i in tr_idx], axis=0)
        Ate = np.concatenate([per_traj[i]["A"] for i in te_idx], axis=0)
        sid_te = np.concatenate([per_traj[i]["sid"] for i in te_idx], axis=0)
        t_te = np.concatenate([per_traj[i]["t"] for i in te_idx], axis=0)

        _, _, _, _, _, _, yp_a1 = _fit_ridge_best(Xtr_a1, Ytr, Xte_a1, Yte)
        _, _, Wb, mxb, sxb, myb, yp_b = _fit_ridge_best(Xtr_b, Ytr, Xte_b, Yte)

        # State-matched action shuffle counterfactual on test set
        Z_te = (Xte_a1 - Xtr_a1.mean(0, keepdims=True)) / np.maximum(Xtr_a1.std(0, keepdims=True), 1e-6)
        tree = cKDTree(Z_te)
        _, nbrs = tree.query(Z_te, k=min(36, len(Z_te)))
        shuf_i = np.arange(len(Z_te))
        for qi in range(len(Z_te)):
            chosen = int(nbrs[qi, -1])
            for c in nbrs[qi]:
                if c != qi and not (sid_te[c] == sid_te[qi] and abs(int(t_te[c]) - int(t_te[qi])) < 15):
                    chosen = int(c)
                    break
            shuf_i[qi] = chosen
        Xb_shuf = np.concatenate([Xte_a1, Xte_b[shuf_i, -22:]], axis=-1)
        yp_shuf = ((Xb_shuf - mxb) / sxb) @ Wb + myb

        a1_l.append(_r2_np(Yte, yp_a1))
        b_l.append(_r2_np(Yte, yp_b))
        sh_l.append(_r2_np(Yte, yp_shuf))
        dvx_dr2_l.append(_r2_np(Yte[:, :1], yp_b[:, :1]) - _r2_np(Yte[:, :1], yp_a1[:, :1]))
        dvy_dr2_l.append(_r2_np(Yte[:, 1:2], yp_b[:, 1:2]) - _r2_np(Yte[:, 1:2], yp_a1[:, 1:2]))

        # Action collinearity R^2(s, h -> a) on leg 12 joints
        _, _, _, _, _, _, Ap = _fit_ridge_best(Xtr_a1, Atr, Xte_a1, Ate)
        res_a = Ate - Ap
        ss_res = np.sum(res_a[:, :12] ** 2, axis=0)
        ss_tot = np.sum((Ate[:, :12] - Ate[:, :12].mean(0, keepdims=True)) ** 2, axis=0)
        r2_a_l.append(float(np.mean(1.0 - ss_res / np.maximum(ss_tot, 1e-12))))
        res_std_l.append(float(np.mean(np.std(res_a[:, :12], axis=0))))

    # State-matched local kNN action std (`loc_a_std` on leg 12 joints)
    S_all = np.concatenate([np.concatenate([p["Xa1"][:, :53], p["Xa1"][:, -22:]], axis=-1) for p in per_traj], axis=0)
    A_all = np.concatenate([p["A"] for p in per_traj], axis=0)
    sid_all = np.concatenate([p["sid"] for p in per_traj], axis=0)
    t_all = np.concatenate([p["t"] for p in per_traj], axis=0)
    Z_all = (S_all - S_all.mean(0, keepdims=True)) / np.maximum(S_all.std(0, keepdims=True), 1e-5)
    rng = np.random.default_rng(seed)
    N_knn = min(len(Z_all), int(max_knn_samples))
    k_idx = np.sort(rng.choice(len(Z_all), size=N_knn, replace=False)) if len(Z_all) > N_knn else np.arange(len(Z_all))
    Zk, Ak, sid_k, t_k = Z_all[k_idx], A_all[k_idx], sid_all[k_idx], t_all[k_idx]
    tree_k = cKDTree(Zk)
    _, nbrs_k = tree_k.query(Zk[: min(800, N_knn)], k=min(48, N_knn))
    loc_stds = []
    for qi in range(nbrs_k.shape[0]):
        keep = [
            int(c)
            for c in nbrs_k[qi]
            if c != qi and not (sid_k[c] == sid_k[qi] and abs(int(t_k[c]) - int(t_k[qi])) < 15)
        ]
        if len(keep) >= 16:
            nb = np.asarray(keep[:16], dtype=np.int64)
            A_loc = Ak[nb, :12] - Ak[nb, :12].mean(0, keepdims=True)
            loc_stds.append(float(np.mean(np.std(A_loc, axis=0))))

    return {
        "n_trajs_audited": n_valid_trajs,
        "n_folds": K,
        "n_samples_total": int(len(S_all)),
        "dv_A1_r2": round(float(np.mean(a1_l)), 4),
        "dv_B_r2": round(float(np.mean(b_l)), 4),
        "dv_delta_r2": round(float(np.mean(b_l) - np.mean(a1_l)), 4),
        "dvx_delta_r2": round(float(np.mean(dvx_dr2_l)), 4),
        "dvy_delta_r2": round(float(np.mean(dvy_dr2_l)), 4),
        "dv_shuf_r2": round(float(np.mean(sh_l)), 4),
        "dv_shuf_drop": round(float(np.mean(b_l) - np.mean(sh_l)), 4),
        "collinearity_r2_legs12": round(float(np.mean(r2_a_l)), 4),
        "res_act_std_legs12": round(float(np.mean(res_std_l)), 4),
        "loc_a_std_legs12": round(float(np.mean(loc_stds)) if loc_stds else 0.0, 4),
    }


def _discover_q1bin_session_dirs(raw_root: Path) -> list[Path]:
    raw_root = Path(raw_root).resolve()
    if (raw_root / "session_meta.json").exists():
        return [raw_root]
    out: list[Path] = []
    for p in sorted(raw_root.rglob("session_meta.json")):
        if any(p.parent.rglob("*.q1bin")):
            out.append(p.parent)
    return out


def build_clean_pool_from_q1bin_dir(
    raw_dir: Path,
    out_pt_path: Path,
    *,
    vel_method: str = "RTS_adapt_s15",
    max_obs_age_ms: float = 8.0,
    max_tilt_deg: float = 42.0,
    pre_fall_margin: int = 5,
    mirror_augment: bool = True,
    device: str = "cpu",
) -> dict[str, Any]:
    """Parse raw `.q1bin` sessions -> filter stale/fallen -> estimate vel -> 2x mirror -> save `.pt` + audit."""
    session_dirs = _discover_q1bin_session_dirs(raw_dir)
    if not session_dirs:
        raise FileNotFoundError(f"No .q1bin sessions with session_meta.json found under {raw_dir}")

    use_comp = vel_method in COMP_CONFIGS
    comp_cfg: CompIMUCfg | None = COMP_CONFIGS[vel_method] if use_comp else None

    per_session_records: list[dict[str, Any]] = []
    per_session_audit: list[dict[str, Any]] = []
    max_T = 0

    for sdir in session_dirs:
        sess = load_q1bin_session_onboard(sdir)
        stream = extract_onboard_200hz_stream(sess)
        N = int(sess.tick_id.shape[0])
        if N < 32:
            continue

        ci_50 = stream["ci_50"]
        s_age_50 = stream["obs_age_ms_50"] if "obs_age_ms_50" in stream else None
        if s_age_50 is None:
            # Compute exact age from policy tick vs matched 200 Hz sensor rx timestamp + sensor data_age_ms
            s_ts = sess.s_rx_mono_ns
            valid_s = sess.s_valid.astype(bool) & (s_ts > 0) & np.all(np.isfinite(sess.s_q), axis=-1)
            idx_v = np.flatnonzero(valid_s)
            _, u_rel = np.unique(s_ts[idx_v], return_index=True)
            uidx = idx_v[np.sort(u_rel)]
            uidx = uidx[np.argsort(s_ts[uidx])]
            t_200_s = (s_ts[uidx] - s_ts[uidx[0]]).astype(np.float64) * 1e-9
            keep = np.concatenate([[True], np.diff(t_200_s) > 1e-6])
            uidx = uidx[keep]
            matched_u = uidx[ci_50]
            pol_delay_ms = (sess.tick_mono_ns - sess.s_rx_mono_ns[matched_u]).astype(np.float64) * 1e-6
            s_age_50 = np.maximum(pol_delay_ms, sess.s_age_ms[matched_u].astype(np.float64))

        obs72 = sess.obs_72.astype(np.float32)
        torque22 = sess.motor_torque_22.astype(np.float32)
        imu_acc3 = sess.imu_acc_3.astype(np.float32)
        enc97 = np.concatenate([obs72, torque22, imu_acc3], axis=-1).astype(np.float32)
        action = sess.proc_action_22.astype(np.float32)
        prev_action = obs72[:, 50:72].astype(np.float32)
        command = sess.command_3.astype(np.float32)
        q_50 = obs72[:, 6:28].astype(np.float64) + DEFAULT_JOINT_POS_NP[None, :]
        dq_50 = obs72[:, 28:50].astype(np.float64)
        w_b_50 = obs72[:, 3:6].astype(np.float64)
        quat_50 = stream["quat_200"][0, ci_50].astype(np.float64)

        starts, terminated, truncated = compute_episode_boundaries(
            sess.tick_mono_ns, sess.episode_id, sess.mode_code
        )
        reset_50 = np.zeros(N, dtype=bool)
        reset_50[0] = True
        reset_50[1:] = starts[1:] != starts[:-1]

        if use_comp and comp_cfg is not None:
            comp_out = run_e1_rts_comp_200hz(
                t_200=stream["t_200"],
                q_200=stream["q_200"],
                dq_200=stream["dq_200"],
                w_b_200=stream["w_b_200"],
                a_b_200=stream["a_b_200"],
                quat_200=stream["quat_200"],
                reset_200=stream["reset_200"],
                cfg=comp_cfg,
                include_e1=True,
                device=device,
                dtype=torch.float64,
            )
            s_out = build_state57_from_comp_torch(
                comp_out,
                q_50=q_50[None, :, :],
                dq_50=dq_50[None, :, :],
                w_b_50=w_b_50[None, :, :],
                quat_50=quat_50[None, :, :],
                reset_50=reset_50[None, :],
                sample_idx_50=ci_50,
                device="cpu",
            )
            est_reinit = s_out["reinit_50"][0].numpy().astype(bool)
            v_b_rts = s_out["v_b_rts_50"][0].numpy().astype(np.float32)
            v_b_comp = s_out["v_b_comp_50"][0].numpy().astype(np.float32)
        else:
            rts_out = run_e1_rts_200hz_torch(
                t_200=stream["t_200"],
                q_200=stream["q_200"],
                dq_200=stream["dq_200"],
                w_b_200=stream["w_b_200"],
                a_b_200=stream["a_b_200"],
                quat_200=stream["quat_200"],
                reset_200=stream["reset_200"],
                cfg=RTS_ADAPT_S15_CFG,
                device=device,
                dtype=torch.float64,
            )
            s_out = build_state57_from_rts_torch(
                rts_out,
                q_50=q_50[None, :, :],
                dq_50=dq_50[None, :, :],
                w_b_50=w_b_50[None, :, :],
                quat_50=quat_50[None, :, :],
                reset_50=reset_50[None, :],
                sample_idx_50=ci_50,
                device="cpu",
            )
            est_reinit = s_out["reinit_50"][0].numpy().astype(bool)
            v_b_rts = s_out["v_b_50"][0].numpy().astype(np.float32)
            v_b_comp = v_b_rts.copy()

        state_57 = s_out["state_57"][0].numpy().astype(np.float32)
        conf = s_out["conf_50"][0].numpy().astype(np.float32)

        act_ok = check_onboard_action_consistency(sess)
        if isinstance(act_ok, tuple):
            act_ok_mask = np.asarray(act_ok[0], dtype=bool)
        else:
            act_ok_mask = np.asarray(act_ok, dtype=bool)

        stale_mask = (~np.isfinite(s_age_50)) | (s_age_50 > float(max_obs_age_ms))
        fallen_mask = detect_fallen_or_prone_frames(
            obs72[:, 0:3],
            root_z=state_57[:, 2],
            terminated=terminated,
            max_tilt_deg=max_tilt_deg,
            pre_fall_margin=pre_fall_margin,
        )
        finite_mask = (
            np.all(np.isfinite(state_57), axis=-1)
            & np.all(np.isfinite(enc97), axis=-1)
            & np.all(np.isfinite(action), axis=-1)
            & np.all(np.isfinite(command), axis=-1)
        )
        valid_mask = sess.valid_policy.astype(bool) & act_ok_mask & finite_mask & (~stale_mask) & (~fallen_mask)

        # Break episode cleanly at fallen frames so no window bridges across a fall
        terminated_eff = terminated | fallen_mask
        ts = (sess.tick_mono_ns - sess.tick_mono_ns[0]).astype(np.float64) * 1e-9

        per_session_records.append(
            {
                "session_id": sess.session_id,
                "length": N,
                "state_57": state_57,
                "enc97": enc97,
                "actor72": obs72,
                "action": action,
                "prev_action": prev_action,
                "command": command,
                "starts": starts,
                "terminated": terminated_eff,
                "truncated": truncated,
                "valid": valid_mask,
                "conf": conf,
                "timestamp": ts,
                "est_reinit": est_reinit,
                "stale_obs": stale_mask,
                "obs_delay_ms": s_age_50.astype(np.float32),
                "est_v_b_rts": v_b_rts,
                "est_v_b_comp": v_b_comp,
            }
        )
        per_session_audit.append(
            {
                "session_id": sess.session_id,
                "n_frames": N,
                "valid_frames": int(valid_mask.sum()),
                "stale_gt8ms_filtered": int(stale_mask.sum()),
                "fallen_filtered": int(fallen_mask.sum()),
                "act_mismatch_filtered": int((~act_ok_mask).sum()),
            }
        )
        max_T = max(max_T, N)

    B = len(per_session_records)
    if B == 0:
        raise ValueError(f"No usable >=32-frame sessions found in {raw_dir}")

    # Pad into canonical (B, max_T, ...) PRE-step dict with strictly disjoint rts_chunk_id / episode_id
    def _pad(key: str, shape_tail: tuple[int, ...], dtype: torch.dtype, fill: Any = 0) -> torch.Tensor:
        t = torch.full((B, max_T, *shape_tail), fill, dtype=dtype)
        for bi, rec in enumerate(per_session_records):
            L = rec["length"]
            t[bi, :L] = torch.from_numpy(rec[key]).to(dtype)
        return t

    pool_dict: dict[str, Any] = {
        "step_convention": STEP_CONVENTION_PRE,
        "provenance": PROVENANCE_REAL_EST,
        "vel_method": vel_method,
        "session_ids": [r["session_id"] for r in per_session_records],
        "session_lengths": [int(r["length"]) for r in per_session_records],
        "state_57": _pad("state_57", (57,), torch.float32, 0.0),
        "enc97": _pad("enc97", (97,), torch.float32, 0.0),
        "actor72": _pad("actor72", (72,), torch.float32, 0.0),
        "action": _pad("action", (22,), torch.float32, 0.0),
        "prev_action": _pad("prev_action", (22,), torch.float32, 0.0),
        "command": _pad("command", (3,), torch.float32, 0.0),
        "starts": _pad("starts", (), torch.long, 0),
        "terminated": _pad("terminated", (), torch.bool, True),
        "truncated": _pad("truncated", (), torch.bool, True),
        "valid": _pad("valid", (), torch.bool, False),
        "sample_valid": _pad("valid", (), torch.bool, False),
        "conf": _pad("conf", (), torch.float32, 0.0),
        "timestamp": _pad("timestamp", (), torch.float64, 0.0),
        "est_reinit": _pad("est_reinit", (), torch.bool, False),
        "stale_obs": _pad("stale_obs", (), torch.bool, False),
        "obs_delay_ms": _pad("obs_delay_ms", (), torch.float32, 0.0),
        "est_v_b_rts": _pad("est_v_b_rts", (3,), torch.float32, 0.0),
        "est_v_b_comp": _pad("est_v_b_comp", (3,), torch.float32, 0.0),
    }
    rts_cid, ep_id = ensure_pool_chunk_ids(pool_dict)
    pool_dict["rts_chunk_id"] = rts_cid
    pool_dict["episode_id"] = ep_id

    # Run full-trajectory holdout identifiability on ORIGINAL trajectories BEFORE 2x mirror
    ident_audit = audit_pool_identifiability_loso(pool_dict, only_original_if_mirrored=True)

    final_dict = augment_pool_dict_with_mirror(pool_dict) if mirror_augment else pool_dict
    seam_audit = audit_pool_seams_and_contracts(final_dict, max_obs_age_ms=max_obs_age_ms)

    # Symmetry check on final command distribution
    v_m = final_dict["valid"].bool()
    cmd_v = final_dict["command"][v_m]
    sym_stats = {
        "cmd_vy_mean": round(float(cmd_v[:, 1].mean().item()), 6) if bool(v_m.any()) else 0.0,
        "cmd_wz_mean": round(float(cmd_v[:, 2].mean().item()), 6) if bool(v_m.any()) else 0.0,
        "zero_cmd_frac_pct": round(100.0 * float((cmd_v.norm(dim=-1) < 0.05).float().mean().item()), 2)
        if bool(v_m.any())
        else 0.0,
    }

    out_pt_path = Path(out_pt_path)
    out_pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(final_dict, out_pt_path)

    return {
        "raw_dir": str(raw_dir),
        "out_pt_path": str(out_pt_path),
        "out_pt_sha256": sha256_short(out_pt_path),
        "vel_method": vel_method,
        "mirror_augmented": bool(mirror_augment),
        "n_sessions_raw": B,
        "n_trajs_final": int(final_dict["state_57"].shape[0]),
        "per_session_audit": per_session_audit,
        "seam_and_contract_audit": seam_audit,
        "identifiability_loso_audit": ident_audit,
        "command_symmetry_stats": sym_stats,
    }


__all__ = [
    "sha256_short",
    "detect_fallen_or_prone_frames",
    "compute_episode_boundaries",
    "audit_pool_seams_and_contracts",
    "audit_pool_identifiability_loso",
    "build_clean_pool_from_q1bin_dir",
]
