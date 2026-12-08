"""Numerical parity and contract verification for integrated E1, RTS, and ExperiencePool modules."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

import q1_supermimic
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    ExperiencePool,
    build_pool_from_npz_sessions,
)
from q1_supermimic.state_estimation.rts_smoother import (
    RTS_ADAPT_S15_CFG,
    RTS_CONFIGS,
    build_state57_from_rts,
    build_state57_from_rts_torch,
    run_e1_rts_200hz,
    run_e1_rts_200hz_torch,
)
from q1_supermimic.state_estimation.sim_e1_adapter import run_authoritative_e1_on_200hz_sim

P07_DATA = Path(
    "/root/autodl-tmp/fleet_v3_continual_r2/analysis/sim_real_data_root_cause/p0_7_offline_smoothing/data_200hz"
)
REAL_RTS_R3_EVAL = Path("/root/autodl-tmp/fleet_v3_continual_r3/final_eval_data_20261208/real_rts")


def test_active_worktree_import() -> None:
    pkg_path = Path(q1_supermimic.__file__).resolve()
    expected = (Path(__file__).resolve().parents[1] / "src" / "q1_supermimic").resolve()
    assert str(pkg_path).startswith(str(expected)), f"Wrong import path: {pkg_path} (expected {expected})"
    print(f"[PASS] active_worktree_import: {pkg_path}")


def test_e1_and_rts_historical_parity() -> None:
    assert P07_DATA.is_dir(), f"Missing parity fixtures: {P07_DATA}"
    stream = dict(np.load(P07_DATA / "stream200_train3k_exact.npz"))
    e1_inst = dict(np.load(P07_DATA / "e1_inst_train3k_exact.npz"))
    e1_ref = torch.load(P07_DATA / "sim_e1_train3k_exact.pt", map_location="cpu", weights_only=False)
    rts_ref = torch.load(P07_DATA / "heavy6kg_3k_sim_e1_RTS_adapt_s15.pt", map_location="cpu", weights_only=False)

    # 1. Canonical 200 Hz E1ContactEKF parity vs sim_e1_train3k_exact.pt
    T50 = stream["q_50"].shape[1]
    ci = np.arange(T50, dtype=np.int64) * 4
    e1_out = run_authoritative_e1_on_200hz_sim(
        q_200=stream["q_200"],
        dq_200=stream["dq_200"],
        w_b_200=stream["w_b_200"],
        a_b_200=stream["a_b_200"],
        quat_200=stream["quat_200"],
        t_200=stream["t_200"],
        reset_200=stream["reset_200"],
        sample_idx_50=ci,
        q_50=stream["q_50"],
        dq_50=stream["dq_50"],
        w_b_50=stream["w_b_50"],
        quat_50=stream["quat_50"],
        reset_50=stream["reset_50"],
    )
    e1_s57_diff = float(np.max(np.abs(e1_out["state_57"] - e1_ref["state_57"].numpy())))
    e1_vb_diff = float(np.max(np.abs(e1_out["v_b"] - e1_ref["est_v_b_e1"].numpy())))
    assert e1_s57_diff < 1e-5, f"E1 state_57 parity failed: {e1_s57_diff}"
    assert e1_vb_diff < 1e-6, f"E1 v_b parity failed: {e1_vb_diff}"
    print(f"[PASS] E1_PROD parity: state_57 max_diff={e1_s57_diff:.3e}, v_b max_diff={e1_vb_diff:.3e}")

    # 2. EKF_orig_verify parity vs canonical E1ContactEKF 200 Hz v_w_post
    ekf_verify = run_e1_rts_200hz(
        stream["t_200"],
        stream["q_200"],
        stream["dq_200"],
        stream["w_b_200"],
        stream["a_b_200"],
        stream["quat_200"],
        stream["reset_200"],
        RTS_CONFIGS["EKF_orig_verify"],
    )
    ekf_vw_diff = float(np.max(np.abs(ekf_verify["v_w_sm"] - e1_inst["v_w_post"])))
    assert ekf_vw_diff < 1e-8, f"EKF_orig_verify vs canonical E1 failed: {ekf_vw_diff}"
    print(f"[PASS] EKF_orig_verify vs canonical E1: max_diff={ekf_vw_diff:.3e}")

    # 3. RTS_adapt_s15 parity vs heavy6kg_3k_sim_e1_RTS_adapt_s15.pt (CPU float64)
    t0 = time.perf_counter()
    rts_cpu = run_e1_rts_200hz(
        stream["t_200"],
        stream["q_200"],
        stream["dq_200"],
        stream["w_b_200"],
        stream["a_b_200"],
        stream["quat_200"],
        stream["reset_200"],
        RTS_ADAPT_S15_CFG,
    )
    dt_cpu = time.perf_counter() - t0
    s57_rts_legacy, vb_rts_legacy = build_state57_from_rts(rts_cpu, stream, e1_inst)
    rts_s57_diff = float(np.max(np.abs(s57_rts_legacy - rts_ref["state_57"].numpy())))
    rts_vb_diff = float(np.max(np.abs(vb_rts_legacy - rts_ref["est_v_b_e1"].numpy())))
    assert rts_s57_diff < 1e-5, f"RTS_adapt_s15 state_57 parity failed: {rts_s57_diff}"
    assert rts_vb_diff < 1e-6, f"RTS_adapt_s15 v_b parity failed: {rts_vb_diff}"
    print(
        f"[PASS] RTS_adapt_s15 CPU f64 parity (B={stream['q_200'].shape[0]}, T200={stream['q_200'].shape[1]}, "
        f"{dt_cpu:.2f}s): state_57 max_diff={rts_s57_diff:.3e}, v_b max_diff={rts_vb_diff:.3e}"
    )

    # Also compare direct RTS R_sm/z_sm vs legacy e1_inst R_ekf/z_ekf state_57 reconstruction
    s57_rts_direct, vb_rts_direct = build_state57_from_rts(rts_cpu, stream, e1_inst=None)
    direct_vb_diff = float(np.max(np.abs(vb_rts_direct - vb_rts_legacy)))
    direct_s57_v_diff = float(np.max(np.abs(s57_rts_direct[..., 29:32] - s57_rts_legacy[..., 29:32])))
    print(
        f"[INFO] RTS direct(R_sm/z_sm) vs legacy(R_ekf/z_ekf): v_b max_diff={direct_vb_diff:.4e}, "
        f"v_w max_diff={direct_s57_v_diff:.4e}"
    )

    # 4. CUDA float64 parity check (when GPU available)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rts_gpu = run_e1_rts_200hz_torch(
            stream["t_200"],
            stream["q_200"],
            stream["dq_200"],
            stream["w_b_200"],
            stream["a_b_200"],
            stream["quat_200"],
            stream["reset_200"],
            RTS_ADAPT_S15_CFG,
            device="cuda:0",
            dtype=torch.float64,
        )
        torch.cuda.synchronize()
        dt_gpu = time.perf_counter() - t0
        gpu_vw_diff = float(np.max(np.abs(rts_gpu["v_w_sm"].cpu().numpy() - rts_cpu["v_w_sm"])))
        assert gpu_vw_diff < 1e-11, f"CUDA f64 RTS parity failed: {gpu_vw_diff}"
        print(f"[PASS] RTS_adapt_s15 CUDA f64 parity ({dt_gpu:.2f}s): v_w_sm max_diff={gpu_vw_diff:.3e}")


def test_real_rts_pool_and_windows() -> None:
    assert REAL_RTS_R3_EVAL.is_dir(), f"Missing real RTS dir: {REAL_RTS_R3_EVAL}"
    manifest = json.loads((REAL_RTS_R3_EVAL / "dataset_manifest.json").read_text(encoding="utf-8"))
    npz_paths = [REAL_RTS_R3_EVAL / s["out_npz_rel"] for s in manifest["sessions"]]
    pool = build_pool_from_npz_sessions(
        npz_paths,
        provenance=PROVENANCE_REAL_EST,
        step_convention="PRE",
        device="cpu",
        verify_contract=True,
    )
    assert len(npz_paths) == manifest["totals"]["sessions"] == 10
    pre = pool.verify_pre_step_contract(strict=True)
    assert pre["actor72_vs_prev_action_max"] < 1e-6
    assert pre["prev_action_next_vs_action_max"] < 1e-6

    wb8, wt8 = pool.valid_wm_starts(horizon=8, min_age=16, respect_valid=True)
    wb24, wt24 = pool.valid_wm_starts(horizon=24, min_age=16, respect_valid=True)
    bb, bt = pool.valid_bptt_starts(min_age=16, respect_valid=True)
    n_valid = int(pool.sample_valid.sum().item())
    assert n_valid == manifest["totals"]["n_valid_50hz"], (n_valid, manifest["totals"]["n_valid_50hz"])
    assert wb8.numel() > 0 and wb24.numel() > 0 and bb.numel() > 0
    print(
        f"[PASS] real_rts_r3_eval ExperiencePool: sessions={len(npz_paths)}, n_valid={n_valid}, "
        f"pool_wm_h8={wb8.numel()} (manifest={manifest['totals']['wm_h8']}), "
        f"pool_wm_h24={wb24.numel()} (manifest_bptt_h24={manifest['totals']['bptt_h24']}), "
        f"pool_bptt_starts(min_age=16)={bb.numel()}, "
        f"pre_step_max_diff={pre['prev_action_next_vs_action_max']:.2e}"
    )


if __name__ == "__main__":
    test_active_worktree_import()
    test_e1_and_rts_historical_parity()
    test_real_rts_pool_and_windows()
    print("ALL BASE INTEGRATION PARITY TESTS PASSED.")
