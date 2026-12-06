#!/usr/bin/env python3
"""Controlled 4-Way Real Supervision Comparison on Frozen 10500 WM (E1 vs E3_97 vs E3_75 vs REAL_MOCAP V2).

Evaluates all available real supervision sources on the EXACT SAME valid window intersection
per session (ep1 unloaded & ep2 payload):
  1. Frozen 10500 WM H=1 / H=8 / H=24 open-loop prediction RMSE (vxy, vx, vy, vz, lin_vel,
     ang_vel, joint_pos, joint_vel, root_pos, root_ori, ori_g).
  2. Vertical velocity bias (h1/h8 vz bias = pred - gt) and pelvis_z / FK sole height audit.
  3. Fast Latent Dynamics 1-step & H=8/24 recursive error vs persistence baseline.
  4. Contact state & slip gating comparison (left/right stance, double support, double flight,
     slip-gated fraction, FK foot sole height consistency).
  5. Frozen 10500 WM Action Jacobian comparison across identical real probe states
     (J_dvx, J_dw, J_dwz, J_dqj_prop, J_dvj_prop vs REAL_MOCAP V2 raw & z-leveled reference).
  6. True motion deficit preservation audit: checks whether E1/E3_97/E3_75 preserve REAL_MOCAP V2's
     true forward velocity deficit (vx - cmd_vx) and lateral drift (vy - cmd_vy), rather than
     judging supervision accuracy by WM self-consistency alone.
  7. Confidence, slip gating, and REAL_EST provenance weighting compatibility test against
     `compute_provenance_weights` with 50/50 SIM_GT + REAL_EST mixed batches.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from supermimic.utils.gencoord_helpers import decompose_rep_state

import q1_supermimic
from q1_supermimic.continual.diagnostics import (
    PROPULSION_JOINT_INDICES,
    _compare_jacobians,
    compute_wm_action_jacobians,
    eval_action_lag_causality,
)
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_REAL_MOCAP,
    PROVENANCE_SIM_GT,
    ExperiencePool,
    build_pool_from_dict,
    build_pool_from_npz_sessions,
    extract_wm_windows,
    sample_wm_slice,
)
from q1_supermimic.continual.trainer import (
    ContinualWMCfg,
    compute_provenance_weights,
    rollout_wm_slow_fast,
)
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

DEFAULT_BASE_CKPT = (
    "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/"
    "q1_fleet_v3_slowfast_mdwalk2_nostand_armcoll_10500/checkpoints/checkpoint_it10500.pt"
)
DEFAULT_SIM_TRAIN = "/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/sim_gt_10500_train_72k_prestep.pt"
DEFAULT_ROOT = Path("/root/autodl-tmp/fleet_v3_continual_r2")

SESSIONS = ("q1_ep1_1796549052422", "q1_ep2_1796549178320")


def _find_session_npz(root: Path, session_id: str) -> Path | None:
    if not root.exists():
        return None
    matches = sorted(root.rglob(f"*{session_id}*.npz"))
    return matches[0] if matches else None


def _body_vel_from_state57(state_57: torch.Tensor) -> torch.Tensor:
    """Compute body-frame linear velocity v_b (N, 3) from state_57 [pos(3), quat_wxyz(4), ..., v_w(3)]."""
    q = state_57[..., 3:7].double()
    v_w = state_57[..., 29:32].double()
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    # Rotation matrix R_wb (world from body); v_b = R_wb^T @ v_w
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - z * w)
    r02 = 2 * (x * z + y * w)
    r10 = 2 * (x * y + z * w)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - x * w)
    r20 = 2 * (x * z - y * w)
    r21 = 2 * (y * z + x * w)
    r22 = 1 - 2 * (x * x + y * y)
    vx = r00 * v_w[..., 0] + r10 * v_w[..., 1] + r20 * v_w[..., 2]
    vy = r01 * v_w[..., 0] + r11 * v_w[..., 1] + r21 * v_w[..., 2]
    vz = r02 * v_w[..., 0] + r12 * v_w[..., 1] + r22 * v_w[..., 2]
    return torch.stack([vx, vy, vz], dim=-1).float()


@torch.no_grad()
def eval_wm_on_exact_starts(
    bundle,
    rep,
    pool: ExperiencePool,
    bb: torch.Tensor,
    tt: torch.Tensor,
    horizons: tuple[int, ...] = (1, 8, 24),
) -> dict[str, Any]:
    """Evaluate frozen 10500 WM on an exact shared list of (bb, tt) start indices."""
    max_h = max(horizons)
    dyn = bundle.dynamics.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    ldyn = bundle.latent_dynamics.eval()
    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)

    w = extract_wm_windows(pool, bb, tt, max_h, L_s, L_f, include_pair=False)
    all_rep = rep.represent(w["seq_s"])
    all_aux = rep.extract_aux_state(w["seq_s"])
    z_slow = slow_enc(w["swin"], w["smask"]).float()

    fwins = w["fseq_raw"].unfold(1, L_f, 1).transpose(-1, -2).contiguous()
    fmsks = w["fseq_mask"].unfold(1, L_f, 1).contiguous()
    B_c = fwins.shape[0]
    zf_all = (
        fast_enc(fwins.reshape(B_c * (max_h + 1), L_f, 97), fmsks.reshape(B_c * (max_h + 1), L_f))
        .float()
        .view(B_c, max_h + 1, -1)
    )
    zf_0 = zf_all[:, 0]
    zf_tgt = zf_all[:, 1 : 1 + max_h]
    zf_persist = zf_0.unsqueeze(1).expand_as(zf_tgt)

    pred_rep, pred_aux, pred_zf = rollout_wm_slow_fast(
        dyn, ldyn, all_rep[:, 0], all_aux[:, 0], w["seq_a"], z_slow, zf_0
    )
    gt_rep, gt_aux = all_rep[:, 1 : 1 + max_h], all_aux[:, 1 : 1 + max_h]
    pb = dict(rep.loss_blocks(pred_rep, pred_aux))
    gb = dict(rep.loss_blocks(gt_rep, gt_aux))
    _, pg, pv, pw, pq, pvj = decompose_rep_state(pred_rep)
    _, gg, gv, gw, gq, gvj = decompose_rep_state(gt_rep)
    pb["lin_vel"], gb["lin_vel"] = pv, gv
    pb["vxy"], gb["vxy"] = pv[..., :2], gv[..., :2]
    pb["ang_vel"], gb["ang_vel"] = pw, gw
    pb["ori_g"], gb["ori_g"] = pg, gg

    out: dict[str, Any] = {"n_shared_windows": int(bb.numel())}
    for h in horizons:
        dv = pv[:, :h] - gv[:, :h]  # (B, h, 3)
        h_d: dict[str, Any] = {
            "vxy": round(float((dv[..., :2]).pow(2).mean().sqrt().item()), 5),
            "vx": round(float(dv[..., 0].pow(2).mean().sqrt().item()), 5),
            "vy": round(float(dv[..., 1].pow(2).mean().sqrt().item()), 5),
            "vz": round(float(dv[..., 2].pow(2).mean().sqrt().item()), 5),
            "vx_bias": round(float(dv[..., 0].mean().item()), 5),
            "vy_bias": round(float(dv[..., 1].mean().item()), 5),
            "vz_bias": round(float(dv[..., 2].mean().item()), 5),
            "lin_vel": round(float(dv.pow(2).mean().sqrt().item()), 5),
            "ang_vel": round(float((pw[:, :h] - gw[:, :h]).pow(2).mean().sqrt().item()), 5),
            "joint_pos": round(float((pq[:, :h] - gq[:, :h]).pow(2).mean().sqrt().item()), 5),
            "joint_vel": round(float((pvj[:, :h] - gvj[:, :h]).pow(2).mean().sqrt().item()), 5),
            "root_pos": round(float((pb["root_pos"][:, :h] - gb["root_pos"][:, :h]).pow(2).mean().sqrt().item()), 5),
            "root_ori": round(float((pb["root_ori"][:, :h] - gb["root_ori"][:, :h]).pow(2).mean().sqrt().item()), 5),
            "ori_g": round(float((pg[:, :h] - gg[:, :h]).pow(2).mean().sqrt().item()), 5),
        }
        zf_rmse = float((pred_zf[:, :h] - zf_tgt[:, :h]).pow(2).mean().sqrt().item())
        zp_rmse = float((zf_persist[:, :h] - zf_tgt[:, :h]).pow(2).mean().sqrt().item())
        h_d["z_fast"] = round(zf_rmse, 5)
        h_d["z_fast_persist"] = round(zp_rmse, 5)
        h_d["z_fast_rel_to_persist"] = round(zf_rmse / max(zp_rmse, 1e-8), 4)
        out[f"h{h}"] = h_d
    return out


def _contact_and_slip_audit(npz_path: Path, valid_mask: np.ndarray) -> dict[str, Any]:
    a = np.load(npz_path)
    meta_p = npz_path.with_suffix(".meta.json")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    res: dict[str, Any] = {
        "npz_extra_keys": [k for k in a.files if any(t in k for t in ("contact", "slip", "gate", "std", "fk_", "conf", "e1", "e3"))],
        "valid_frames": int(valid_mask.sum()),
    }
    # Pelvis z & FK sole height
    pz = a["state_57"][0, valid_mask, 2]
    res["pelvis_z_mean_m"] = round(float(pz.mean()), 4)
    res["pelvis_z_min_m"] = round(float(pz.min()), 4)
    res["pelvis_z_max_m"] = round(float(pz.max()), 4)
    if "fk_foot_sole_min_z_m" in a.files:
        sz = a["fk_foot_sole_min_z_m"][0, valid_mask]
        res["fk_sole_min_z_mean_m"] = round(float(sz.mean()), 4)
        res["fk_sole_min_z_min_m"] = round(float(sz.min()), 4)
        res["fk_sole_min_z_max_m"] = round(float(sz.max()), 4)
        res["fk_sole_min_z_std_mm"] = round(float(sz.std() * 1000.0), 2)
    elif "pelvis_height_fk_audit" in meta:
        pa = meta["pelvis_height_fk_audit"]
        res["fk_sole_min_z_mean_m"] = pa.get("sole_min_z_mean_m")
        res["fk_sole_min_z_min_m"] = pa.get("sole_min_z_min_m")
        res["fk_sole_min_z_std_mm"] = pa.get("sole_min_z_std_mm")

    # Contact probability key detection
    c_key = None
    for cand in ("est_contact_prob", "e1_contact_prob", "e3_contact_prob", "contact_prob", "foot_contact_prob", "foot_contact"):
        if cand in a.files:
            c_key = cand
            break
    if c_key is not None:
        cp = a[c_key][0, valid_mask].astype(np.float32)  # (N, 2)
        c_bin = cp >= 0.5
        res["contact_key"] = c_key
        res["left_stance_frac"] = round(float(c_bin[:, 0].mean()), 4)
        res["right_stance_frac"] = round(float(c_bin[:, 1].mean()), 4)
        res["double_support_frac"] = round(float((c_bin[:, 0] & c_bin[:, 1]).mean()), 4)
        res["single_support_frac"] = round(float((c_bin[:, 0] ^ c_bin[:, 1]).mean()), 4)
        res["double_flight_frac"] = round(float((~c_bin[:, 0] & ~c_bin[:, 1]).mean()), 4)
        res["contact_prob_mean_lr"] = [round(float(cp[:, 0].mean()), 4), round(float(cp[:, 1].mean()), 4)]

    # Slip / Mahalanobis gate & reinit detection
    for sk in ("est_slip", "e1_slip_gated", "slip_gated", "slip_mask", "est_reinit"):
        if sk in a.files:
            sv = a[sk][0, valid_mask].astype(bool)
            if sv.ndim == 2:
                any_foot = sv.any(axis=-1)
                both_foot = sv.all(axis=-1)
                res[f"{sk}_any_foot_frac"] = round(float(any_foot.mean()), 4)
                res[f"{sk}_both_foot_frac"] = round(float(both_foot.mean()), 4)
                res[f"{sk}_lr_frac"] = [round(float(sv[:, 0].mean()), 4), round(float(sv[:, 1].mean()), 4)]
                if "conf" in a.files:
                    cf_v = a["conf"][0, valid_mask].astype(np.float32)
                    if any_foot.any() and (~any_foot).any():
                        res[f"{sk}_conf_mean_when_slip"] = round(float(cf_v[any_foot].mean()), 4)
                        res[f"{sk}_conf_mean_when_noslip"] = round(float(cf_v[~any_foot].mean()), 4)
            else:
                res[f"{sk}_frac"] = round(float(sv.mean()), 4)
                res[f"{sk}_count"] = int(sv.sum())
                # Also check how many reinit ticks remain valid vs excluded
                sv_all = a[sk][0].astype(bool)
                res[f"{sk}_total_count"] = int(sv_all.sum())
    for sk in ("est_v_b_std", "e1_v_b_std", "e3_v_b_std", "v_b_std"):
        if sk in a.files:
            sv = a[sk][0, valid_mask]
            res[f"{sk}_mean_xyz"] = [round(float(x), 4) for x in sv.mean(axis=0).tolist()]
            res[f"{sk}_p95_xyz"] = [round(float(x), 4) for x in np.quantile(sv, 0.95, axis=0).tolist()]

    # Confidence stats
    if "conf" in a.files:
        cf = a["conf"][0, valid_mask].astype(np.float32)
        cf_all = a["conf"][0].astype(np.float32)
        res["conf_stats_valid"] = {
            "min": round(float(cf.min()), 4),
            "p05": round(float(np.quantile(cf, 0.05)), 4),
            "p50": round(float(np.quantile(cf, 0.50)), 4),
            "p95": round(float(np.quantile(cf, 0.95)), 4),
            "max": round(float(cf.max()), 4),
            "mean": round(float(cf.mean()), 4),
            "std": round(float(cf.std()), 4),
        }
        inv = ~valid_mask
        if inv.any():
            res["conf_mean_invalid_ticks"] = round(float(cf_all[inv].mean()), 4)

    # Also surface any slip/gating summary from meta if present
    for mk in ("estimator_audit", "e1_audit", "slip_audit", "physical_consistency_audit", "external_ref_lumo_v2_eval_summary"):
        if mk in meta and meta[mk] is not None:
            res[f"meta_{mk}"] = meta[mk]
    return res


def _velocity_deficit_preservation(
    est_pool: ExperiencePool,
    mocap_pool: ExperiencePool,
    common_valid: torch.Tensor,
) -> dict[str, Any]:
    """Compare estimator body velocities vs REAL_MOCAP V2 true horizontal velocities.

    Specifically checks preservation of:
      - Forward velocity deficit: (vx - cmd_vx) during forward command segments (cmd_vx > 0.15)
      - Lateral drift: vy and (vy - cmd_vy) during forward command segments & overall
    """
    v_est = _body_vel_from_state57(est_pool.state_57[0])       # (T, 3)
    v_ref = _body_vel_from_state57(mocap_pool.state_57[0])     # (T, 3)
    cmd = mocap_pool.command[0]                                # (T, 3)

    def _stats(mask: torch.Tensor) -> dict[str, Any]:
        if int(mask.sum().item()) < 5:
            return {"n_frames": int(mask.sum().item())}
        ve = v_est[mask].cpu().numpy()
        vr = v_ref[mask].cpu().numpy()
        cm = cmd[mask].cpu().numpy()
        err = ve - vr

        def _corr(x: np.ndarray, y: np.ndarray) -> float:
            if x.std() < 1e-6 or y.std() < 1e-6:
                return 0.0
            return float(np.corrcoef(x, y)[0, 1])

        def _slope(x_ref: np.ndarray, y_est: np.ndarray) -> float:
            v = float(np.var(x_ref))
            if v < 1e-8:
                return 0.0
            return float(np.cov(x_ref, y_est, ddof=0)[0, 1] / v)

        def_ref_x = vr[:, 0] - cm[:, 0]
        def_est_x = ve[:, 0] - cm[:, 0]
        drift_ref_y = vr[:, 1] - cm[:, 1]
        drift_est_y = ve[:, 1] - cm[:, 1]

        return {
            "n_frames": int(mask.sum().item()),
            "cmd_vx_mean": round(float(cm[:, 0].mean()), 4),
            "ref_vx_mean": round(float(vr[:, 0].mean()), 4),
            "est_vx_mean": round(float(ve[:, 0].mean()), 4),
            "ref_fwd_deficit_mean": round(float(def_ref_x.mean()), 4),
            "est_fwd_deficit_mean": round(float(def_est_x.mean()), 4),
            "fwd_deficit_preservation_ratio": round(
                float(def_est_x.mean() / def_ref_x.mean()), 4
            ) if abs(float(def_ref_x.mean())) > 1e-3 else None,
            "fwd_deficit_corr_r": round(_corr(def_ref_x, def_est_x), 4),
            "vx_rmse": round(float(np.sqrt(np.mean(err[:, 0] ** 2))), 4),
            "vx_bias_est_minus_ref": round(float(err[:, 0].mean()), 4),
            "vx_corr_r": round(_corr(vr[:, 0], ve[:, 0]), 4),
            "vx_slope_est_on_ref": round(_slope(vr[:, 0], ve[:, 0]), 4),
            "ref_vy_mean": round(float(vr[:, 1].mean()), 4),
            "est_vy_mean": round(float(ve[:, 1].mean()), 4),
            "ref_lat_drift_mean": round(float(drift_ref_y.mean()), 4),
            "est_lat_drift_mean": round(float(drift_est_y.mean()), 4),
            "lat_drift_preservation_ratio": round(
                float(drift_est_y.mean() / drift_ref_y.mean()), 4
            ) if abs(float(drift_ref_y.mean())) > 1e-3 else None,
            "lat_drift_sign_match": bool(np.sign(drift_ref_y.mean()) == np.sign(drift_est_y.mean())),
            "vy_rmse": round(float(np.sqrt(np.mean(err[:, 1] ** 2))), 4),
            "vy_bias_est_minus_ref": round(float(err[:, 1].mean()), 4),
            "vy_corr_r": round(_corr(vr[:, 1], ve[:, 1]), 4),
            "vy_slope_est_on_ref": round(_slope(vr[:, 1], ve[:, 1]), 4),
            "vxy_rmse": round(float(np.sqrt(np.mean(err[:, 0] ** 2 + err[:, 1] ** 2))), 4),
            "vxy_rms_per_axis": round(float(np.sqrt(np.mean(err[:, :2] ** 2))), 4),
            "vz_rmse": round(float(np.sqrt(np.mean(err[:, 2] ** 2))), 4),
            "vz_bias_est_minus_ref": round(float(err[:, 2].mean()), 4),
        }

    fwd_mask = common_valid & (cmd[:, 0] > 0.15)
    stand_mask = common_valid & (cmd.norm(dim=-1) < 0.05)
    return {
        "all_valid": _stats(common_valid),
        "forward_cmd_gt_0p15": _stats(fwd_mask),
        "standing_cmd_lt_0p05": _stats(stand_mask),
    }


def _provenance_weighting_compatibility_test(
    sim_pool: ExperiencePool,
    real_est_pool: ExperiencePool,
    *,
    device: str,
) -> dict[str, Any]:
    """Verify REAL_EST confidence, validity, and Bryson root_pos weighting in actual 50/50 mixed batches."""
    cfg = ContinualWMCfg(
        sim_gt_root_pos_nominal_error=0.01,
        real_mocap_root_pos_nominal_error=0.05,
        real_est_root_pos_nominal_error=0.05,
        use_confidence_weight=True,
        use_validity_mask=True,
    )
    gen = torch.Generator(device=device).manual_seed(42)
    s_part = sample_wm_slice(sim_pool, 128, 8, 64, 16, 16, True, gen)
    # Test both respect_valid=True (training default) and respect_valid=False (invalid masking check)
    r_part_valid = sample_wm_slice(real_est_pool, 128, 8, 64, 16, 16, True, gen)
    batch = {k: torch.cat([s_part[k], r_part_valid[k]], dim=0) for k in s_part}
    w_s, w_rpos = compute_provenance_weights(batch["prov_id"], batch["conf"], batch["valid"], cfg, 1.0 / (0.01 ** 2))

    # Also test mixed valid + synthetic invalid real samples
    r_part_all = sample_wm_slice(real_est_pool, 128, 8, 64, 16, 16, False, gen)
    batch_all = {k: torch.cat([s_part[k], r_part_all[k]], dim=0) for k in s_part}
    w_s_all, _ = compute_provenance_weights(batch_all["prov_id"], batch_all["conf"], batch_all["valid"], cfg, 1.0 / (0.01 ** 2))

    sim_w = w_s[:128]
    real_w = w_s[128:]
    sim_rp = w_rpos[:128]
    real_rp = w_rpos[128:]
    inv_mask = ~batch_all["valid"][128:]
    inv_max_w = float(w_s_all[128:][inv_mask].max().item()) if inv_mask.any() else 0.0

    # Check monotonicity: higher conf => higher weight
    c_real = batch["conf"][128:]
    corr_cw = float(np.corrcoef(c_real.cpu().numpy(), real_w.cpu().numpy())[0, 1]) if float(c_real.std()) > 1e-6 else 1.0

    compatible = (
        abs(float(sim_rp.mean().item()) - 10000.0) < 1e-2
        and abs(float(real_rp.mean().item()) - 400.0) < 1e-2
        and abs(float(sim_w.mean().item()) - 1.0) < 1e-4
        and abs(float(real_w.mean().item()) - 1.0) < 1e-4
        and inv_max_w == 0.0
        and corr_cw > 0.99
    )
    return {
        "compatible": bool(compatible),
        "real_provenance": real_est_pool.provenance,
        "sim_root_pos_bryson_w": round(float(sim_rp.mean().item()), 2),
        "real_est_root_pos_bryson_w": round(float(real_rp.mean().item()), 2),
        "sim_sample_w_mean": round(float(sim_w.mean().item()), 4),
        "real_est_sample_w_mean": round(float(real_w.mean().item()), 4),
        "real_est_sample_w_min_max": [round(float(real_w.min().item()), 4), round(float(real_w.max().item()), 4)],
        "real_est_conf_min_max_in_batch": [round(float(c_real.min().item()), 4), round(float(c_real.max().item()), 4)],
        "corr_conf_vs_weight": round(corr_cw, 6),
        "invalid_sample_count_in_unfiltered_test": int(inv_mask.sum().item()),
        "invalid_sample_max_weight": inv_max_w,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="4-Way Real Supervision Comparison on Frozen 10500 WM")
    p.add_argument("--base-ckpt", default=DEFAULT_BASE_CKPT)
    p.add_argument("--sim-train", default=DEFAULT_SIM_TRAIN)
    p.add_argument("--mocap-root", default=str(DEFAULT_ROOT / "real_mocap_v2"))
    p.add_argument("--e3-97-root", default=str(DEFAULT_ROOT / "real_est_e3" / "e3_97"))
    p.add_argument("--e3-75-root", default=str(DEFAULT_ROOT / "real_est_e3" / "e3_75"))
    p.add_argument("--e1-root", default=str(DEFAULT_ROOT / "real_est_e1"))
    p.add_argument("--out-json", default=str(DEFAULT_ROOT / "comparison_e1_e3_mocap_10500.json"))
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    pkg_path = str(Path(q1_supermimic.__file__).resolve())
    assert "supermimic_state_est" not in pkg_path, f"Refusing legacy 922565c import: {pkg_path}"

    device = args.device
    bundle = load_checkpoint_bundle(Path(args.base_ckpt), device=device)
    env_cfg = bundle.env_cfg
    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(
            num_envs=1,
            physics_dt=env_cfg.physics_dt,
            decimation=env_cfg.decimation,
            use_ideal_pd=env_cfg.use_ideal_pd,
            include_visuals=False,
            action_scale=env_cfg.action_scale,
            action_bound=env_cfg.action_bound,
            init_pos_z=env_cfg.init_pos_z,
            reward=env_cfg.reward,
        ),
        device=device,
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, tmp_env.step_dt, env_cfg.decimation, device
    )

    source_specs = [
        ("REAL_MOCAP_V2", Path(args.mocap_root), PROVENANCE_REAL_MOCAP),
        ("E3_97", Path(args.e3_97_root), PROVENANCE_REAL_EST),
        ("E3_75", Path(args.e3_75_root), PROVENANCE_REAL_EST),
        ("E1_CKF", Path(args.e1_root), PROVENANCE_REAL_EST),
    ]

    report: dict[str, Any] = {
        "q1_supermimic_source": pkg_path,
        "base_ckpt": args.base_ckpt,
        "sources_available": [],
        "sessions": {},
        "provenance_weighting_compatibility": {},
    }

    sim_pool = build_pool_from_dict(
        torch.load(Path(args.sim_train), map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT,
        device=device,
        verify_contract=True,
    )

    # Track concatenated pools for provenance weighting test
    source_npzs: dict[str, list[Path]] = {name: [] for name, _, _ in source_specs}

    for sess_id in SESSIONS:
        sess_pools: dict[str, ExperiencePool] = {}
        sess_paths: dict[str, Path] = {}
        for name, root, prov in source_specs:
            npzp = _find_session_npz(root, sess_id)
            if npzp is None:
                continue
            pool = build_pool_from_npz_sessions([npzp], provenance=prov, device=device, verify_contract=True)
            sess_pools[name] = pool
            sess_paths[name] = npzp
            source_npzs[name].append(npzp)
            if name not in report["sources_available"]:
                report["sources_available"].append(name)

        if not sess_pools:
            continue

        # Compute EXACT common valid mask & common WM-24 / WM-8 start intersection across ALL available sources
        T = next(iter(sess_pools.values())).shape[1]
        common_valid = torch.ones((T,), dtype=torch.bool, device=device)
        common_wm24_set: set[int] | None = None
        common_wm8_set: set[int] | None = None
        for name, pool in sess_pools.items():
            assert pool.shape[1] == T, f"Length mismatch on {sess_id}: {name} has {pool.shape[1]} != {T}"
            common_valid = common_valid & pool.valid[0]
            _, t24 = pool.valid_wm_starts(24, 16, respect_valid=True)
            _, t8 = pool.valid_wm_starts(8, 16, respect_valid=True)
            s24 = set(t24.tolist())
            s8 = set(t8.tolist())
            common_wm24_set = s24 if common_wm24_set is None else (common_wm24_set & s24)
            common_wm8_set = s8 if common_wm8_set is None else (common_wm8_set & s8)

        assert common_wm24_set is not None and common_wm8_set is not None
        t24_shared = torch.tensor(sorted(common_wm24_set), dtype=torch.long, device=device)
        b24_shared = torch.zeros_like(t24_shared)
        t8_shared = torch.tensor(sorted(common_wm8_set), dtype=torch.long, device=device)
        b8_shared = torch.zeros_like(t8_shared)

        # Shared probe states (16 evenly spaced starts from common_wm24_set with age >= 64)
        cand_probes = [t for t in sorted(common_wm24_set) if t >= 64]
        stride = max(1, len(cand_probes) // 16)
        probe_ts = cand_probes[::stride][:16]
        probe_b = torch.zeros((len(probe_ts),), dtype=torch.long, device=device)
        probe_t = torch.tensor(probe_ts, dtype=torch.long, device=device)

        sess_out: dict[str, Any] = {
            "T": T,
            "common_valid_frames": int(common_valid.sum().item()),
            "common_wm8_starts": int(t8_shared.numel()),
            "common_wm24_starts": int(t24_shared.numel()),
            "n_jacobian_probes": int(probe_t.numel()),
            "per_source": {},
            "action_jacobians_vs_mocap": {},
            "velocity_deficit_vs_mocap": {},
        }

        # Compute Jacobians per source on identical (probe_b, probe_t)
        jacs_by_src: dict[str, dict[str, torch.Tensor]] = {}
        for name, pool in sess_pools.items():
            probes = {
                "b": probe_b,
                "t0": probe_t,
                "state_57": pool.state_57[probe_b, probe_t].clone(),
                "action": pool.action[probe_b, probe_t].clone(),
                "command": pool.command[probe_b, probe_t].clone(),
            }
            jacs_by_src[name] = compute_wm_action_jacobians(bundle, rep, pool, probes)

        # Also build z-leveled REAL_MOCAP_V2 reference Jacobian (shifting pelvis_z by -fk_sole_min_z_mean)
        mocap_z_leveled_jacs = None
        if "REAL_MOCAP_V2" in sess_pools:
            mp = sess_pools["REAL_MOCAP_V2"]
            meta_m = json.loads(sess_paths["REAL_MOCAP_V2"].with_suffix(".meta.json").read_text(encoding="utf-8"))
            dz = -float(meta_m.get("pelvis_height_fk_audit", {}).get("sole_min_z_mean_m", 0.0))
            s_lvl = mp.state_57[probe_b, probe_t].clone()
            s_lvl[:, 2] += dz
            probes_lvl = {
                "b": probe_b,
                "t0": probe_t,
                "state_57": s_lvl,
                "action": mp.action[probe_b, probe_t].clone(),
                "command": mp.command[probe_b, probe_t].clone(),
            }
            mocap_z_leveled_jacs = compute_wm_action_jacobians(bundle, rep, mp, probes_lvl)
            sess_out["mocap_z_level_shift_m"] = round(dz, 4)

        for name, pool in sess_pools.items():
            wm_res = eval_wm_on_exact_starts(bundle, rep, pool, b24_shared, t24_shared, horizons=(1, 8, 24))
            lag_res = eval_action_lag_causality(bundle, rep, pool, max_windows=512, seed=801)
            cs_res = _contact_and_slip_audit(sess_paths[name], common_valid.cpu().numpy())
            sess_out["per_source"][name] = {
                "npz": str(sess_paths[name]),
                "contract_audit": pool.verify_pre_step_contract(strict=False),
                "wm_10500_shared_windows": wm_res,
                "action_lag_causality": lag_res,
                "contact_slip_height": cs_res,
            }
            if "REAL_MOCAP_V2" in jacs_by_src and name != "REAL_MOCAP_V2":
                sess_out["action_jacobians_vs_mocap"][name] = {
                    "vs_mocap_raw": {
                        k: _compare_jacobians(jacs_by_src[name][k], jacs_by_src["REAL_MOCAP_V2"][k])
                        for k in ("J_dvx", "J_dw", "J_dwz", "J_dqj_prop", "J_dvj_prop")
                    },
                    "vs_mocap_z_leveled": {
                        k: _compare_jacobians(jacs_by_src[name][k], mocap_z_leveled_jacs[k])
                        for k in ("J_dvx", "J_dw", "J_dwz", "J_dqj_prop", "J_dvj_prop")
                    } if mocap_z_leveled_jacs is not None else None,
                }
                sess_out["velocity_deficit_vs_mocap"][name] = _velocity_deficit_preservation(
                    pool, sess_pools["REAL_MOCAP_V2"], common_valid
                )
        if "REAL_MOCAP_V2" in jacs_by_src and mocap_z_leveled_jacs is not None:
            sess_out["action_jacobians_vs_mocap"]["MOCAP_RAW_vs_Z_LEVELED"] = {
                k: _compare_jacobians(jacs_by_src["REAL_MOCAP_V2"][k], mocap_z_leveled_jacs[k])
                for k in ("J_dvx", "J_dw", "J_dwz", "J_dqj_prop", "J_dvj_prop")
            }

        report["sessions"][sess_id] = sess_out

    # Provenance weighting compatibility checks for each REAL_EST source
    for name, _, prov in source_specs:
        if prov == PROVENANCE_REAL_EST and source_npzs[name]:
            cat_pool = build_pool_from_npz_sessions(
                source_npzs[name], provenance=PROVENANCE_REAL_EST, device=device, verify_contract=True
            )
            report["provenance_weighting_compatibility"][name] = _provenance_weighting_compatibility_test(
                sim_pool, cat_pool, device=device
            )

    tmp_env.close()
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[saved] {out_p} | sources={report['sources_available']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
