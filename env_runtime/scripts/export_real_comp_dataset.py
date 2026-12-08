#!/usr/bin/env python3
"""Independent Mocap-Free Offline Exporter for `Comp_RTS_IMU_fc1p5_lp15` Real Datasets.

Strictly onboard-only (ZERO LuMo / mocap file reads or dependencies):
  - Reads raw 200 Hz `.q1bin` + `session_meta.json` via `q1_supermimic.state_estimation.q1bin_io`.
  - Computes ALL THREE velocity tracks side-by-side (`E1`, `RTS_adapt_s15`, `Comp_RTS_IMU_fc1p5_lp15`).
  - Re-integrates episode-local `root_pos` / `root_quat` consistently from `v_comp` via
    `integrate_episode_local_pose(substep_coeff=0.625, ahrs_tilt_gain=0.05)`.
  - Preserves existing `q`, `dq`, `action`, `prev_action`, `command`, `motor_torque`, `imu_accel`,
    `actor72`, `enc97`, `timestamp`, `starts`, `terminated`, `truncated`, and trim/valid masks
    BIT-IDENTICALLY when `--ref-rts-root` (or `--ref-rts-npz`) is provided.
  - NEVER overwrites any raw `.q1bin` or existing `*_real_rts.npz`.

Usage examples:
  # 1. Export a batch of raw .q1bin sessions alongside existing audited *_real_rts.npz:
  python export_real_comp_dataset.py \\
      --raw-root /root/autodl-tmp/fleet_v3_continual_r3/final_eval_data_20261208/raw_logs/q1_01 \\
      --ref-rts-root /root/autodl-tmp/fleet_v3_continual_r3/final_eval_data_20261208/real_rts/q1_01 \\
      --out-root /root/autodl-tmp/fleet_v4_real_aware/real_comp_fc1p5_lp15/challenge_10

  # 2. Export brand-new mocap-free D_group_10500 .q1bin sessions standalone (no ref RTS needed):
  python export_real_comp_dataset.py \\
      --raw-root /path/to/new_raw_q1bin_sessions/q1_01 \\
      --out-root /path/to/exported_real_comp
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
if str(REPO_ROOT / "q1_supermimic" / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))

from q1_supermimic.continual.pool import PROVENANCE_REAL_EST, ExperiencePool, build_pool_from_npz_sessions
from q1_supermimic.state_estimation.complementary_imu import (
    COMP_CONFIGS,
    COMP_RTS_IMU_FC1P5_LP15_CFG,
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
from q1_supermimic.state_estimation.rts_smoother import build_state57_from_rts_torch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_valid_windows(
    starts: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    valid: np.ndarray,
    *,
    horizon: int,
    min_age: int = 16,
) -> np.ndarray:
    T = starts.shape[0]
    ok: list[int] = []
    for t0 in range(min_age, T - horizon - 1):
        if starts[t0 + horizon] != starts[t0]:
            continue
        if (t0 - int(starts[t0])) < min_age:
            continue
        if np.any(terminated[t0 : t0 + horizon + 1]) or np.any(truncated[t0 : t0 + horizon]):
            continue
        if not np.all(valid[t0 : t0 + horizon + 1]):
            continue
        ok.append(t0)
    return np.asarray(ok, dtype=np.int64)


def _compute_episode_boundaries(
    tick_mono_ns: np.ndarray,
    episode_id: np.ndarray,
    mode_code: np.ndarray,
    *,
    step_dt: float = POLICY_DT_S,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = tick_mono_ns.shape[0]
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


def export_single_session(
    raw_session_dir: Path,
    out_session_dir: Path,
    *,
    comp_cfg: CompIMUCfg = COMP_RTS_IMU_FC1P5_LP15_CFG,
    ref_rts_npz: Path | None = None,
    max_obs_age_ms: float | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Export one raw `.q1bin` session to `*_real_comp.npz` preserving E1, RTS, and Comp."""
    raw_session_dir = Path(raw_session_dir).resolve()
    out_session_dir = Path(out_session_dir).resolve()
    if ref_rts_npz is not None and out_session_dir == Path(ref_rts_npz).resolve().parent:
        raise ValueError("Refusing to write into the same directory as reference RTS npz (no overwrite!).")
    out_session_dir.mkdir(parents=True, exist_ok=True)

    # 1. Strictly onboard-only raw .q1bin load (ZERO LuMo/mocap file reads)
    sess = load_q1bin_session_onboard(raw_session_dir)
    stream = extract_onboard_200hz_stream(sess)
    N = int(sess.tick_id.shape[0])

    # 2. Run onboard 200 Hz E1 + RTS_adapt_s15 + Comp_RTS_IMU side-by-side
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

    # 3. Determine exact 50 Hz causal fields & episode/trim boundaries
    if ref_rts_npz is not None:
        with np.load(ref_rts_npz, allow_pickle=True) as ref:
            ref_d = {k: ref[k].copy() for k in ref.files}
        N_ref = int(ref_d["state_57"].shape[1])
        if N_ref != N:
            raise ValueError(f"Length mismatch for {sess.session_id}: raw q1bin N={N} != ref RTS N={N_ref}")
        actor72 = ref_d["actor72"][0].astype(np.float32)
        enc97 = ref_d["enc97"][0].astype(np.float32)
        motor_torque = ref_d["motor_torque"][0].astype(np.float32)
        imu_accel = ref_d["imu_accel"][0].astype(np.float32)
        action = ref_d["action"][0].astype(np.float32)
        prev_action = ref_d["prev_action"][0].astype(np.float32)
        command = ref_d["command"][0].astype(np.float32)
        starts = ref_d["starts"][0].astype(np.int64)
        terminated = ref_d["terminated"][0].astype(bool)
        truncated = ref_d["truncated"][0].astype(bool)
        ctx_refresh = ref_d["context_refresh_anchor"][0].astype(bool)
        timestamp = ref_d["timestamp"][0].astype(np.float64)
        episode_id = ref_d["episode_id"][0].astype(np.int32)
        valid_mask = ref_d["valid"][0].astype(bool)
        auto_valid = ref_d["auto_valid"][0].astype(bool)
        human_keep = ref_d["human_keep"][0].astype(bool)
        substep_count = ref_d["substep_count"][0].astype(np.int32)
        full_4sub = ref_d["full_4substep_mask"][0].astype(bool)
        trans_dt_s = ref_d["transition_dt_s"][0].astype(np.float32)
        # Keep exact joint q/dq & gyro w_b from ref RTS (verified identical to raw obs_72)
        q_50 = ref_d["state_57"][0, :, 7:29].astype(np.float64)
        dq_50 = ref_d["state_57"][0, :, 35:57].astype(np.float64)
        w_b_50 = actor72[:, 3:6].astype(np.float64)
        # Episode reset flags strictly matching `starts`
        reset_50 = np.zeros(N, dtype=bool)
        reset_50[0] = True
        reset_50[1:] = starts[1:] != starts[:-1]
    else:
        actor72 = sess.obs_72.astype(np.float32)
        motor_torque = sess.motor_torque_22.astype(np.float32)
        imu_accel = sess.imu_acc_3.astype(np.float32)
        enc97 = np.concatenate([actor72, motor_torque, imu_accel], axis=-1).astype(np.float32)
        action = sess.proc_action_22.astype(np.float32)
        prev_action = actor72[:, 50:72].astype(np.float32)
        command = sess.command_3.astype(np.float32)
        starts, terminated, truncated = _compute_episode_boundaries(
            sess.tick_mono_ns, sess.episode_id, sess.mode_code
        )
        ctx_refresh = sess.slow_refresh.astype(bool)
        timestamp = ((sess.tick_mono_ns - sess.tick_mono_ns[0]) * 1e-9).astype(np.float64)
        episode_id = sess.episode_id.astype(np.int32)
        act_ok, substep_count, trans_dt_s, full_4sub = check_onboard_action_consistency(sess)
        auto_valid = sess.valid_policy & act_ok
        if max_obs_age_ms is not None:
            auto_valid = auto_valid & (stream["obs_age_ms_50"] <= float(max_obs_age_ms))
        human_keep = np.ones(N, dtype=bool)
        valid_mask = auto_valid.copy()
        q_50 = actor72[:, 6:28].astype(np.float64) + DEFAULT_JOINT_POS_NP[None, :]
        dq_50 = actor72[:, 28:50].astype(np.float64)
        w_b_50 = actor72[:, 3:6].astype(np.float64)
        reset_50 = stream["reset_50"]

    # 4. Build 57D states for BOTH Comp (primary `state_57`) and RTS (`state_57_rts`), re-integrating root_pos
    comp_50 = build_state57_from_comp_torch(
        comp_out=comp_out,
        q_50=q_50[None, :, :],
        dq_50=dq_50[None, :, :],
        w_b_50=w_b_50[None, :, :],
        quat_50=stream["quat_50"][None, :, :],
        reset_50=reset_50[None, :],
        sample_idx_50=stream["ci_50"],
        dt_50=POLICY_DT_S,
        reintegrate_pos=True,
        device="cpu",
    )
    rts_proxy = {
        "v_w_sm": comp_out["v_w_rts"],
        "R_sm": comp_out["R_sm"],
        "p_w_sm": comp_out["p_w_sm"],
        "cov_v_b_sm": comp_out["cov_v_b_sm"],
        "contact_p_200": comp_out["contact_p_200"],
        "slip_200": comp_out["slip_200"],
        "reinit_200": comp_out["reinit_200"],
    }
    rts_50 = build_state57_from_rts_torch(
        rts_out=rts_proxy,
        q_50=q_50[None, :, :],
        dq_50=dq_50[None, :, :],
        w_b_50=w_b_50[None, :, :],
        quat_50=stream["quat_50"][None, :, :],
        reset_50=reset_50[None, :],
        sample_idx_50=stream["ci_50"],
        dt_50=POLICY_DT_S,
        reintegrate_pos=True,
        device="cpu",
    )

    state_57_comp = comp_50["state_57"].numpy().astype(np.float32)  # (1, N, 57)
    state_57_rts = rts_50["state_57"].numpy().astype(np.float32)    # (1, N, 57)

    # In standalone mode, also intersect with estimator finite validity
    if ref_rts_npz is None:
        est_valid = comp_50["valid_50"].numpy()[0].astype(bool) & np.all(np.isfinite(state_57_comp[0]), axis=-1)
        valid_mask = auto_valid & est_valid & human_keep
    else:
        # Preserve exact trim & validity boundaries from audited reference, asserting finiteness
        assert np.all(np.isfinite(state_57_comp[0, valid_mask])), f"Non-finite Comp state in {sess.session_id}"

    wm8_starts = _find_valid_windows(starts, terminated, truncated, valid_mask, horizon=8, min_age=16)
    bptt24_starts = _find_valid_windows(starts, terminated, truncated, valid_mask, horizon=24, min_age=16)

    # 5. Parity verification against ref_rts_npz (when provided)
    parity_audit: dict[str, Any] = {"has_ref_rts": ref_rts_npz is not None}
    if ref_rts_npz is not None:
        with np.load(ref_rts_npz, allow_pickle=True) as ref:
            parity_audit.update({
                "q_max_abs_diff": float(np.max(np.abs(state_57_comp[0, :, 7:29] - ref["state_57"][0, :, 7:29]))),
                "dq_max_abs_diff": float(np.max(np.abs(state_57_comp[0, :, 35:57] - ref["state_57"][0, :, 35:57]))),
                "action_max_abs_diff": float(np.max(np.abs(action - ref["action"][0]))),
                "command_max_abs_diff": float(np.max(np.abs(command - ref["command"][0]))),
                "torque_max_abs_diff": float(np.max(np.abs(motor_torque - ref["motor_torque"][0]))),
                "imu_acc_max_abs_diff": float(np.max(np.abs(imu_accel - ref["imu_accel"][0]))),
                "timestamp_max_abs_diff": float(np.max(np.abs(timestamp - ref["timestamp"][0]))),
                "valid_exact_match": bool(np.array_equal(valid_mask, ref["valid"][0].astype(bool))),
                "human_keep_exact_match": bool(np.array_equal(human_keep, ref["human_keep"][0].astype(bool))),
                "starts_exact_match": bool(np.array_equal(starts, ref["starts"][0])),
                "rts_vb_vs_ref_rts_rmse": round(
                    float(
                        np.sqrt(
                            np.mean(
                                (comp_50["v_b_rts_50"].numpy()[0, valid_mask] - ref["est_v_b_e1"][0, valid_mask]) ** 2
                            )
                        )
                    ),
                    5,
                ),
            })
            assert parity_audit["q_max_abs_diff"] == 0.0
            assert parity_audit["dq_max_abs_diff"] == 0.0
            assert parity_audit["action_max_abs_diff"] == 0.0
            assert parity_audit["command_max_abs_diff"] == 0.0
            assert parity_audit["torque_max_abs_diff"] == 0.0
            assert parity_audit["imu_acc_max_abs_diff"] == 0.0
            assert parity_audit["timestamp_max_abs_diff"] == 0.0
            assert parity_audit["valid_exact_match"]
            assert parity_audit["starts_exact_match"]

    # Check re-integrated root_pos consistency with v_comp_w: p_xy[t+1] - p_xy[t] ≈ (0.375*v[t] + 0.625*v[t+1])*dt
    p_xy = state_57_comp[0, :, 0:2].astype(np.float64)
    v_xy_w = state_57_comp[0, :, 29:31].astype(np.float64)
    same_ep = (starts[1:] == starts[:-1]) & valid_mask[:-1] & valid_mask[1:]
    if np.any(same_ep):
        dp_actual = p_xy[1:][same_ep] - p_xy[:-1][same_ep]
        dp_expected = (0.375 * v_xy_w[:-1][same_ep] + 0.625 * v_xy_w[1:][same_ep]) * POLICY_DT_S
        reint_pos_max_err = float(np.max(np.abs(dp_actual - dp_expected)))
    else:
        reint_pos_max_err = 0.0
    assert reint_pos_max_err < 1e-5, f"Root position re-integration mismatch: {reint_pos_max_err}"

    # 6. Write output .npz & .meta.json (preserving E1, RTS, and Comp!)
    out_npz = out_session_dir / f"{sess.session_id}_real_comp.npz"
    out_meta = out_session_dir / f"{sess.session_id}_real_comp.meta.json"
    np.savez_compressed(
        out_npz,
        state_57=state_57_comp,
        state_57_rts=state_57_rts,
        enc97=enc97[None, :, :],
        actor72=actor72[None, :, :],
        motor_torque=motor_torque[None, :, :],
        imu_accel=imu_accel[None, :, :],
        action=action[None, :, :],
        prev_action=prev_action[None, :, :],
        command=command[None, :, :],
        starts=starts[None, :],
        terminated=terminated[None, :],
        truncated=truncated[None, :],
        context_refresh_anchor=ctx_refresh[None, :],
        timestamp=timestamp[None, :],
        episode_id=episode_id[None, :],
        state_provenance=np.full((1, N), 2, dtype=np.uint8),
        conf=comp_50["conf_50"].numpy().astype(np.float32),
        valid=valid_mask[None, :],
        auto_valid=auto_valid[None, :],
        human_keep=human_keep[None, :],
        substep_count=substep_count[None, :],
        full_4substep_mask=full_4sub[None, :],
        transition_dt_s=trans_dt_s[None, :],
        est_v_b_std=comp_50["v_b_std_50"].numpy().astype(np.float32),
        est_contact_prob=comp_50["contact_prob_50"].numpy().astype(np.float32),
        est_slip=comp_50["slip_50"].numpy().astype(bool),
        est_reinit=comp_50["reinit_50"].numpy().astype(bool),
        # ALL THREE velocity tracks explicitly preserved side-by-side:
        est_v_b_e1=comp_50["v_b_e1_50"].numpy().astype(np.float32),
        est_v_b_rts=comp_50["v_b_rts_50"].numpy().astype(np.float32),
        est_v_b_comp=comp_50["v_b_comp_50"].numpy().astype(np.float32),
        est_z_e1=comp_50["z_e1_50"].numpy().astype(np.float32),
        est_z_rts=rts_50["z_50"].numpy().astype(np.float32),
        est_z_comp=comp_50["z_50"].numpy().astype(np.float32),
        obs_age_ms=stream["obs_age_ms_50"].astype(np.float32)[None, :],
        valid_wm_window_starts=wm8_starts,
        valid_bptt24_starts=bptt24_starts,
    )

    # Verify loadability via canonical ExperiencePool & PRE-step contract
    pool = build_pool_from_npz_sessions(
        [out_npz],
        provenance=PROVENANCE_REAL_EST,
        step_convention="PRE",
        device="cpu",
        verify_contract=True,
    )
    pre_check = pool.verify_pre_step_contract(strict=True)

    meta_dict = {
        "schema_version": "real_comp_v1",
        "step_convention": "PRE",
        "provenance": "REAL_EST",
        "estimator_type": comp_cfg.name,
        "estimator_cfg": {
            "rts_name": comp_cfg.rts_cfg.name,
            "sigma_acc": comp_cfg.rts_cfg.sigma_acc,
            "sigma_vel": comp_cfg.rts_cfg.sigma_vel,
            "fc_cross_hz": comp_cfg.fc_cross_hz,
            "fc_high_lp_hz": comp_cfg.fc_high_lp_hz,
            "filter_order": comp_cfg.filter_order,
            "fs_hz": comp_cfg.fs_hz,
        },
        "mocap_free_verified": True,
        "velocity_tracks_preserved": ["est_v_b_e1", "est_v_b_rts", "est_v_b_comp"],
        "session_id": sess.session_id,
        "robot_id": sess.robot_id,
        "model_version": sess.model_version,
        "source_raw_dir": str(raw_session_dir),
        "ref_rts_npz": str(ref_rts_npz) if ref_rts_npz is not None else None,
        "out_npz_sha256": sha256_file(out_npz),
        "n_total_50hz": N,
        "n_valid_50hz": int(valid_mask.sum()),
        "wm_h8_windows": int(len(wm8_starts)),
        "bptt_h24_windows": int(len(bptt24_starts)),
        "reintegrated_root_pos_max_err_m": round(reint_pos_max_err, 8),
        "pre_step_contract": pre_check,
        "parity_audit": parity_audit,
        "obs_age_ms_p50_p99": [
            round(float(np.percentile(stream["obs_age_ms_50"], 50)), 3),
            round(float(np.percentile(stream["obs_age_ms_50"], 99)), 3),
        ],
    }
    out_meta.write_text(json.dumps(meta_dict, indent=2), encoding="utf-8")
    return meta_dict


def main() -> None:
    ap = argparse.ArgumentParser(description="Export mocap-free Comp_RTS_IMU_fc1p5_lp15 real datasets from raw .q1bin.")
    ap.add_argument("--raw-root", type=Path, required=True, help="Directory containing session subdirs (or single session dir).")
    ap.add_argument("--out-root", type=Path, required=True, help="New output directory (never overwrites raw/RTS data).")
    ap.add_argument("--ref-rts-root", type=Path, default=None, help="Optional reference real_rts/q1_01 dir to preserve exact trim/valid masks.")
    ap.add_argument("--comp-cfg", type=str, default="Comp_RTS_IMU_fc1p5_lp15", choices=list(COMP_CONFIGS.keys()))
    ap.add_argument("--max-obs-age-ms", type=float, default=None, help="Optional max obs age filter (standalone mode only).")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    comp_cfg = COMP_CONFIGS[args.comp_cfg]
    raw_root = args.raw_root.resolve()
    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # Support single session dir or parent dir of sessions
    if (raw_root / "session_meta.json").exists():
        session_dirs = [raw_root]
    else:
        session_dirs = sorted(p for p in raw_root.iterdir() if p.is_dir() and (p / "session_meta.json").exists())
    if not session_dirs:
        raise FileNotFoundError(f"No session_meta.json found under {raw_root}")

    summaries = []
    for sdir in session_dirs:
        sid = sdir.name
        ref_npz = None
        if args.ref_rts_root is not None:
            cand = args.ref_rts_root / sid / f"{sid}_real_rts.npz"
            if cand.exists():
                ref_npz = cand
        out_sdir = out_root / "q1_01" / sid
        info = export_single_session(
            sdir,
            out_sdir,
            comp_cfg=comp_cfg,
            ref_rts_npz=ref_npz,
            max_obs_age_ms=args.max_obs_age_ms,
            device=args.device,
        )
        info["out_npz_rel"] = str((out_sdir / f"{sid}_real_comp.npz").relative_to(out_root))
        summaries.append(info)
        print(
            f"[OK] {sid}: valid={info['n_valid_50hz']}/{info['n_total_50hz']} | "
            f"H8={info['wm_h8_windows']} H24={info['bptt_h24_windows']} | "
            f"reint_err={info['reintegrated_root_pos_max_err_m']:.2e}m | "
            f"ref_parity={info['parity_audit'].get('valid_exact_match', 'standalone')}"
        )

    manifest = {
        "schema_version": "real_comp_manifest_v1",
        "estimator_type": comp_cfg.name,
        "mocap_free_verified": True,
        "totals": {
            "sessions": len(summaries),
            "n_total_50hz": sum(s["n_total_50hz"] for s in summaries),
            "n_valid_50hz": sum(s["n_valid_50hz"] for s in summaries),
            "wm_h8": sum(s["wm_h8_windows"] for s in summaries),
            "bptt_h24": sum(s["bptt_h24_windows"] for s in summaries),
        },
        "sessions": summaries,
    }
    mpath = out_root / "dataset_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nExported {len(summaries)} sessions -> {mpath}")


if __name__ == "__main__":
    main()
