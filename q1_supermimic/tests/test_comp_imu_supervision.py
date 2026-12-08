"""Independent Accuracy, Mocap-Free Isolation, and SIM_COMP Parity Gate for Comp_RTS_IMU_fc1p5_lp15."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from export_real_comp_dataset import export_single_session
from q1_supermimic.continual.collector import ShiftSpec
from q1_supermimic.continual.pool import PROVENANCE_REAL_EST, build_pool_from_npz_sessions
from q1_supermimic.state_estimation.complementary_imu import (
    COMP_RTS_IMU_FC1P5_LP15_CFG,
    run_e1_rts_comp_200hz,
)
from q1_supermimic.state_estimation.e1_ekf import quat_wxyz_to_R
from q1_supermimic.state_estimation.q1bin_io import (
    extract_onboard_200hz_stream,
    load_q1bin_session_onboard,
)
from q1_supermimic.state_estimation.sim_e1_adapter import (
    collect_paired_sim_gt_and_e1,
    run_comp_on_200hz_sim,
    run_rts_on_200hz_sim,
)

CHALLENGE10_COMP_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/real_comp_fc1p5_lp15/challenge_10")
CHALLENGE10_RTS_ROOT = Path("/root/autodl-tmp/fleet_v3_continual_r3/final_eval_data_20261208/real_rts/q1_01")
P07_DATA = Path(
    "/root/autodl-tmp/fleet_v3_continual_r2/analysis/sim_real_data_root_cause/p0_7_offline_smoothing/data_200hz"
)
GOLD2_SPECS = [
    (
        "q1_ep1_1796549052422",
        Path("/root/autodl-tmp/fleet_v3_continual_r2/raw_sessions/q1_01/q1_ep1_1796549052422"),
        Path("/root/autodl-tmp/fleet_v3_continual_r2/real_mocap_v2/q1_01/q1_ep1_1796549052422/q1_ep1_1796549052422_real_mocap_v2.npz"),
    ),
    (
        "q1_ep2_1796549178320",
        Path("/root/autodl-tmp/fleet_v3_continual_r2/raw_sessions/q1_01/q1_ep2_1796549178320"),
        Path("/root/autodl-tmp/fleet_v3_continual_r2/real_mocap_v2/q1_01/q1_ep2_1796549178320/q1_ep2_1796549178320_real_mocap_v2.npz"),
    ),
]
D_GROUP_CKPT = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/runs/d_group_sim_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt"
)


def _vb_from_state57(s57: np.ndarray) -> np.ndarray:
    q = torch.from_numpy(s57[..., 3:7].astype(np.float64))
    R = quat_wxyz_to_R(q).numpy()
    vw = s57[..., 29:32].astype(np.float64)
    return np.einsum("...ji,...j->...i", R, vw)


def test_mocap_free_onboard_only_isolation() -> None:
    """Verify exporter uses ONLY session_meta.json + chunks/*.q1bin (zero LuMo reads)."""
    _, orig_dir, _ = GOLD2_SPECS[1]
    assert (orig_dir / "lumo_stream.npz").exists(), "Expected LuMo sidecar in historical fixture"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        clean_raw = tmp_p / "clean_raw_no_lumo"
        clean_raw.mkdir()
        (clean_raw / "session_meta.json").symlink_to(orig_dir / "session_meta.json")
        (clean_raw / "chunks").symlink_to(orig_dir / "chunks")
        assert not (clean_raw / "lumo_stream.npz").exists()
        assert not (clean_raw / "clock_map.json").exists()

        out_a = tmp_p / "out_from_orig"
        out_b = tmp_p / "out_from_clean"
        export_single_session(orig_dir, out_a, comp_cfg=COMP_RTS_IMU_FC1P5_LP15_CFG)
        export_single_session(clean_raw, out_b, comp_cfg=COMP_RTS_IMU_FC1P5_LP15_CFG)

        sid = orig_dir.name
        with np.load(out_a / f"{sid}_real_comp.npz") as za, np.load(out_b / f"{sid}_real_comp.npz") as zb:
            for k in ("state_57", "est_v_b_e1", "est_v_b_rts", "est_v_b_comp", "action", "enc97"):
                diff = float(np.max(np.abs(za[k] - zb[k])))
                assert diff == 0.0, f"Mocap-free isolation failed on {k}: diff={diff}"
    print("[PASS] test_mocap_free_onboard_only_isolation: exact 0.0 diff with all LuMo/clock_map files absent")


def test_exported_challenge10_parity_and_three_tracks() -> None:
    """Verify all 10 exported challenge Comp .npz preserve E1/RTS/Comp, fields, trim masks & ExperiencePool."""
    manifest = json.loads((CHALLENGE10_COMP_ROOT / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["totals"]["sessions"] == 10
    npz_paths = [CHALLENGE10_COMP_ROOT / s["out_npz_rel"] for s in manifest["sessions"]]

    for s, npz_p in zip(manifest["sessions"], npz_paths):
        sid = s["session_id"]
        ref_p = CHALLENGE10_RTS_ROOT / sid / f"{sid}_real_rts.npz"
        assert npz_p.exists() and ref_p.exists()
        with np.load(npz_p, allow_pickle=True) as zc, np.load(ref_p, allow_pickle=True) as zr:
            for k in ("enc97", "actor72", "motor_torque", "imu_accel", "action", "prev_action", "command", "timestamp"):
                assert float(np.max(np.abs(zc[k] - zr[k]))) == 0.0, f"{sid} {k} mismatch"
            for k in ("starts", "terminated", "truncated", "valid", "auto_valid", "human_keep"):
                assert np.array_equal(zc[k], zr[k]), f"{sid} {k} mismatch"
            assert float(np.max(np.abs(zc["state_57"][0, :, 7:29] - zr["state_57"][0, :, 7:29]))) == 0.0
            assert float(np.max(np.abs(zc["state_57"][0, :, 35:57] - zr["state_57"][0, :, 35:57]))) == 0.0
            # Verify ALL THREE velocity tracks exist and are distinct (E1 != RTS != Comp)
            v_e1 = zc["est_v_b_e1"][0]
            v_rts = zc["est_v_b_rts"][0]
            v_comp = zc["est_v_b_comp"][0]
            m = zc["valid"][0].astype(bool)
            assert np.all(np.isfinite(v_e1[m])) and np.all(np.isfinite(v_rts[m])) and np.all(np.isfinite(v_comp[m]))
            assert float(np.sqrt(np.mean((v_e1[m] - v_rts[m]) ** 2))) > 1e-3, f"{sid}: E1 accidentally equals RTS"
            assert float(np.sqrt(np.mean((v_comp[m] - v_rts[m]) ** 2))) > 1e-4, f"{sid}: Comp accidentally equals RTS"
            # Verify state_57 velocity matches est_v_b_comp
            vb_s57 = _vb_from_state57(zc["state_57"][0])
            assert float(np.max(np.abs(vb_s57[m] - v_comp[m]))) < 1e-4

    pool = build_pool_from_npz_sessions(
        npz_paths, provenance=PROVENANCE_REAL_EST, step_convention="PRE", device="cpu", verify_contract=True
    )
    pre = pool.verify_pre_step_contract(strict=True)
    assert pre["prev_action_next_vs_action_max"] < 1e-6
    print(
        f"[PASS] test_exported_challenge10_parity_and_three_tracks: 10 sessions, valid={int(pool.sample_valid.sum())}, "
        f"all fields bit-exact vs ref RTS, E1/RTS/Comp distinct & PRE-step verified"
    )


def test_independent_lumo_gold2_accuracy_gate() -> None:
    """Independent accuracy gate on historical Gold-2 LuMo optical GT (purely onboard inputs)."""
    err_rts, err_comp = [], []
    derr_rts, derr_comp = [], []
    h8_rts, h8_comp = [], []
    for sid, raw_dir, mocap_npz in GOLD2_SPECS:
        sess = load_q1bin_session_onboard(raw_dir)
        st = extract_onboard_200hz_stream(sess)
        comp_out = run_e1_rts_comp_200hz(
            t_200=st["t_200"], q_200=st["q_200"], dq_200=st["dq_200"],
            w_b_200=st["w_b_200"], a_b_200=st["a_b_200"], quat_200=st["quat_200"],
            reset_200=st["reset_200"], cfg=COMP_RTS_IMU_FC1P5_LP15_CFG, include_e1=False, device="cpu",
        )
        ci = st["ci_50"]
        vr = comp_out["v_b_rts"][0, ci]
        vc = comp_out["v_b_comp"][0, ci]
        with np.load(mocap_npz, allow_pickle=True) as zm:
            v_gt = _vb_from_state57(zm["state_57"][0])
            valid = zm["valid"][0].astype(bool)
        T = min(len(v_gt), len(vr))
        v_gt, vr, vc, valid = v_gt[:T], vr[:T], vc[:T], valid[:T]
        err_rts.append(vr[valid] - v_gt[valid])
        err_comp.append(vc[valid] - v_gt[valid])
        m1 = valid[:-1] & valid[1:]
        derr_rts.append(np.diff(vr, axis=0)[m1] - np.diff(v_gt, axis=0)[m1])
        derr_comp.append(np.diff(vc, axis=0)[m1] - np.diff(v_gt, axis=0)[m1])
        m8 = valid[:-8] & valid[8:]
        h8_rts.append((vr[8:] - vr[:-8])[m8] - (v_gt[8:] - v_gt[:-8])[m8])
        h8_comp.append((vc[8:] - vc[:-8])[m8] - (v_gt[8:] - v_gt[:-8])[m8])

    er, ec = np.concatenate(err_rts), np.concatenate(err_comp)
    dr, dc = np.concatenate(derr_rts), np.concatenate(derr_comp)
    hr, hc = np.concatenate(h8_rts), np.concatenate(h8_comp)
    vx_r, vx_c = float(np.sqrt(np.mean(er[:, 0] ** 2))), float(np.sqrt(np.mean(ec[:, 0] ** 2)))
    dvx_r, dvx_c = float(np.sqrt(np.mean(dr[:, 0] ** 2))), float(np.sqrt(np.mean(dc[:, 0] ** 2)))
    h8_r, h8_c = float(np.sqrt(np.mean(hr[:, :2] ** 2))), float(np.sqrt(np.mean(hc[:, :2] ** 2)))

    assert vx_c < vx_r, f"Gold-2 vx RMSE gate failed: comp={vx_c:.4f} >= rts={vx_r:.4f}"
    assert dvx_c < dvx_r, f"Gold-2 dvx RMSE gate failed: comp={dvx_c:.4f} >= rts={dvx_r:.4f}"
    assert h8_c < h8_r, f"Gold-2 H8 xy RMSE gate failed: comp={h8_c:.4f} >= rts={h8_r:.4f}"
    print(
        f"[PASS] test_independent_lumo_gold2_accuracy_gate: "
        f"vx {vx_r:.4f}->{vx_c:.4f} | dvx {dvx_r:.4f}->{dvx_c:.4f} | H8_xy {h8_r:.4f}->{h8_c:.4f}"
    )


def test_paired_sim_gt_anchor_and_sim_comp_generation() -> None:
    """Verify Comp beats RTS on historical +6 kg SIM_GT anchor & verify end-to-end SIM_COMP collector."""
    st = dict(np.load(P07_DATA / "stream200_val6k_exact.npz"))
    gt = torch.load(P07_DATA / "sim_gt_val6k_exact.pt", map_location="cpu", weights_only=False)
    B, T50, _ = gt["state_57"].shape
    ci = np.arange(T50, dtype=np.int64) * 4

    # Inject calibrated real sensor noise profile
    rng = np.random.default_rng(2026)
    q200 = st["q_200"].astype(np.float64) + rng.normal(0, 0.0008, st["q_200"].shape)
    dq200 = st["dq_200"].astype(np.float64) + rng.normal(0, 0.04, st["dq_200"].shape)
    wb200 = st["w_b_200"].astype(np.float64) + rng.normal(0, 0.015, st["w_b_200"].shape)
    ab200 = st["a_b_200"].astype(np.float64) + rng.normal(0, 0.35, st["a_b_200"].shape)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"

    rts_res = run_rts_on_200hz_sim(
        q_200=q200, dq_200=dq200, w_b_200=wb200, a_b_200=ab200, quat_200=st["quat_200"],
        t_200=st["t_200"], reset_200=st["reset_200"], sample_idx_50=ci,
        q_50=st["q_50"], dq_50=st["dq_50"], w_b_50=st["w_b_50"], quat_50=st["quat_50"], reset_50=st["reset_50"],
        device=dev,
    )
    comp_res = run_comp_on_200hz_sim(
        q_200=q200, dq_200=dq200, w_b_200=wb200, a_b_200=ab200, quat_200=st["quat_200"],
        t_200=st["t_200"], reset_200=st["reset_200"], sample_idx_50=ci,
        q_50=st["q_50"], dq_50=st["dq_50"], w_b_50=st["w_b_50"], quat_50=st["quat_50"], reset_50=st["reset_50"],
        comp_cfg=COMP_RTS_IMU_FC1P5_LP15_CFG, rts_precomputed=rts_res["rts_raw"], include_e1=True, device=dev,
    )
    v_gt = _vb_from_state57(gt["state_57"].numpy())
    vr = rts_res["v_b_50"].cpu().numpy()
    vc = comp_res["v_b_comp_50"].cpu().numpy()
    vx_r, vx_c = float(np.sqrt(np.mean((vr[..., 0] - v_gt[..., 0]) ** 2))), float(np.sqrt(np.mean((vc[..., 0] - v_gt[..., 0]) ** 2)))
    dvx_r = float(np.sqrt(np.mean((np.diff(vr[..., 0], axis=1) - np.diff(v_gt[..., 0], axis=1)) ** 2)))
    dvx_c = float(np.sqrt(np.mean((np.diff(vc[..., 0], axis=1) - np.diff(v_gt[..., 0], axis=1)) ** 2)))
    h8_r = float(np.sqrt(np.mean(((vr[:, 8:, :2] - vr[:, :-8, :2]) - (v_gt[:, 8:, :2] - v_gt[:, :-8, :2])) ** 2)))
    h8_c = float(np.sqrt(np.mean(((vc[:, 8:, :2] - vc[:, :-8, :2]) - (v_gt[:, 8:, :2] - v_gt[:, :-8, :2])) ** 2)))
    assert vx_c < vx_r and dvx_c < dvx_r and h8_c < h8_r
    assert "v_b_e1_50" in comp_res and "v_b_rts_50" in comp_res and "v_b_comp_50" in comp_res
    print(
        f"[PASS] test_paired_sim_gt_anchor (+6kg noisy val6k): "
        f"vx {vx_r:.4f}->{vx_c:.4f} | dvx {dvx_r:.4f}->{dvx_c:.4f} | H8_xy {h8_r:.4f}->{h8_c:.4f}"
    )

    # End-to-end paired SIM_GT / SIM_E1 / SIM_RTS / SIM_COMP collector smoke check with D_group_10500
    if D_GROUP_CKPT.exists() and torch.cuda.is_available():
        from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

        bundle = load_checkpoint_bundle(D_GROUP_CKPT, device="cuda:0")
        res = collect_paired_sim_gt_and_e1(
            bundle,
            ShiftSpec("nominal", "nominal"),
            num_envs=2,
            steps=60,
            device="cuda:0",
            seed=99,
            sensor_noise_cfg={"q_std": 0.0008, "dq_std": 0.04, "gyro_std": 0.015, "acc_std": 0.35},
            include_rts=True,
            include_comp=True,
            rts_device="cuda:0",
        )
        assert "sim_gt" in res and "sim_e1" in res and "sim_rts" in res and "sim_comp" in res
        sc = res["sim_comp"]
        sr = res["sim_rts"]
        sg = res["sim_gt"]
        assert float(torch.max(torch.abs(sc["action"] - sg["action"]))) == 0.0
        assert float(torch.max(torch.abs(sc["enc97"] - sg["enc97"]))) == 0.0
        assert float(torch.max(torch.abs(sc["est_v_b_rts"] - sr["est_v_b_rts"]))) < 1e-6
        assert "est_v_b_e1" in sc and "est_v_b_rts" in sc and "est_v_b_comp" in sc
        # Verify re-integrated root_pos consistency on sim_comp
        s57 = sc["state_57"].numpy().astype(np.float64)
        dp_act = s57[:, 1:, 0:2] - s57[:, :-1, 0:2]
        dp_exp = (0.375 * s57[:, :-1, 29:31] + 0.625 * s57[:, 1:, 29:31]) * 0.02
        reint_err = float(np.max(np.abs(dp_act - dp_exp)))
        assert reint_err < 1e-5, f"SIM_COMP root_pos re-integration err={reint_err}"
        print(
            f"[PASS] test_d_group_paired_sim_comp_collector (2x60): SIM_GT/E1/RTS/COMP paired, "
            f"reint_pos_err={reint_err:.2e}m, estimator={sc['estimator_type']}"
        )


if __name__ == "__main__":
    test_mocap_free_onboard_only_isolation()
    test_exported_challenge10_parity_and_three_tracks()
    test_independent_lumo_gold2_accuracy_gate()
    test_paired_sim_gt_anchor_and_sim_comp_generation()
    print("\nALL COMP_RTS_IMU_FC1P5_LP15 SUPERVISION GATES PASSED.")
