"""Audit remediation regression tests (FATAL #1, #2, #3 and HIGH #4)."""
from __future__ import annotations

import shutil
import tempfile
import time
import unittest
from pathlib import Path

import torch

from q1_supermimic.continual.registry_pipeline import (
    DEFAULT_M0_CKPT,
    _build_tmp_env_and_rep,
    build_reusable_wm_imagination_env,
    eval_holdout_lr_knee_symmetry,
    eval_lr_knee_symmetry_from_cache,
    eval_real_pool_wm_imagination,
    eval_real_pool_wm_imagination_from_cache,
    eval_static_anchor_buckets,
    eval_static_anchor_from_cache,
    evaluate_tier1_gate,
    ingest_and_train_task,
    ingest_npz_task,
    init_registry,
    load_checkpoint_bundle,
    load_pool_with_optional_static_aref,
    precompute_lr_knee_symmetry_cache,
    precompute_static_anchor_eval_cache,
    precompute_wm_imagination_cache,
    verify_single_session_onnx_parity,
)

PM_UNLOADED_5_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/.shared_base_cache/test_pm_unloaded_5")
REAL_M2_CKPT = Path("/root/autodl-tmp/fleet_v4_real_aware/real_q1_continual_20261210/checkpoints/real_m2_extb.pt")
REAL_M2_ONNX_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/real_q1_continual_20261210/onnx_exports/real_m2_extb")
OLD6_GT_VAL_PT = Path("/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix/pools/old6_gt_val.pt")
OLD6_RTS_VAL_PT = Path("/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix/pools/old6_rts_val.pt")


class TestAuditRemediation(unittest.TestCase):
    def test_1_task_free_5_pm_unloaded_sessions_ingest_no_crash(self) -> None:
        """FATAL #2: 5 PM unloaded sessions (4 train + 1 val, triggering n_train>=3!) must ingest cleanly in task_free mode."""
        if not PM_UNLOADED_5_DIR.is_dir() or not REAL_M2_CKPT.is_file():
            self.skipTest("PM unloaded 5-session fixture or real_m2_extb.pt not present")

        with tempfile.TemporaryDirectory(prefix="q1_test_pm5_") as td:
            wd = Path(td)
            init_registry(
                work_dir=wd,
                extra_policy_lineage={"q1_fleet_v3_real_m2_extb": str(REAL_M2_CKPT)},
                mode="task_free",
                compute_sim_aref=False,
                device="cpu",
            )
            rep = ingest_npz_task(
                registry_path=wd / "continual_registry.json",
                task_name="batch_pm_unloaded_5",
                npz_dir=PM_UNLOADED_5_DIR,
                role="active",
                device="cuda:0" if torch.cuda.is_available() else "cpu",
                shuf_drop_min=0.04,
            )
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["bucket"]["n_train_sessions"], 4)
            self.assertEqual(rep["bucket"]["n_val_sessions"], 1)
            self.assertTrue(rep["seam_audit_mir2x"]["zero_leak_pass"])
            self.assertLess(rep["pytorch_parity_max_abs"], 1e-4)
            self.assertTrue(rep["identifiability_loso"].get("loso_advisory", False))

    def test_2_12_round_evolution_no_deadlock_and_tier1_under_4s(self) -> None:
        """FATAL #3 + HIGH #4: Round 12 multi-round gate has zero deadlock AND pre-extracted Tier-1 GPU audit < 4.0s."""
        # Part A: Deterministic 12-round Tier-1 gate check (verifies no 1.5e-3 Round-5 cliff & +0.002 WM floor)
        grad_tasks = [f"batch_{r:03d}" for r in range(1, 12)]
        grad_ages = {f"batch_{r:03d}": 12 - r for r in range(1, 12)}
        grad_wm_base = {
            gt: {"lin_vel": 0.006 if i % 3 == 0 else 0.050, "pitch_deg_cum_rmse": 1.20}
            for i, gt in enumerate(grad_tasks)
        }
        # Candidate at Round 12 with healthy single-step drift (3.2e-4 < 5e-4), steady-state peak drift
        # 1.85e-3 (previously DEADLOCKED at 1.5e-3!), and tiny-base WM jitter 0.006 -> 0.0079 (<= 0.006*1.10+0.002=0.0086)
        cand_ok = {
            "tag": "r12_batch_012_s142_it060",
            "static_anchor_mse": {"old_anchor_mse": 0.0032},
            "head_step_anchor_mse": {"old_anchor_mse": 0.00028, "unloaded": 0.00031},
            "protected_hist_anchor_mse": {
                "n_protected_starts": 24000,
                "weighted_step_mse_vs_head": 0.00032,
                "weighted_cum_mse_vs_peak_aref": 0.00185,
            },
            "graduated_wm_h24": {
                gt: {"lin_vel": 0.0079 if i % 3 == 0 else 0.053, "pitch_deg_cum_rmse": 1.26}
                for i, gt in enumerate(grad_tasks)
            },
            "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.009},
        }
        g_ok = evaluate_tier1_gate(
            cand_ok,
            graduated_tasks=grad_tasks,
            graduated_wm_baselines=grad_wm_base,
            graduated_round_ages=grad_ages,
            task_free_mode=True,
            base_anchor_names=("old6_gt", "old6_rts", "unloaded"),
            round_idx_target=12,
        )
        self.assertTrue(g_ok["pass"], f"Round 12 valid candidate deadlocked: {g_ok['failures']}")

        # Verify true step violation (>=1.6e-3) and peak violation (>=2.5e-3) STILL fail cleanly
        cand_bad_step = dict(cand_ok)
        cand_bad_step["protected_hist_anchor_mse"] = {
            "n_protected_starts": 24000,
            "weighted_step_mse_vs_head": 0.00175,
            "weighted_cum_mse_vs_peak_aref": 0.00185,
        }
        g_bs = evaluate_tier1_gate(
            cand_bad_step,
            graduated_tasks=grad_tasks,
            graduated_wm_baselines=grad_wm_base,
            graduated_round_ages=grad_ages,
            task_free_mode=True,
            base_anchor_names=("old6_gt", "old6_rts", "unloaded"),
            round_idx_target=12,
        )
        self.assertFalse(g_bs["pass"])
        self.assertTrue(any("protected_hist_step_anchor_mse" in f for f in g_bs["failures"]))

        cand_bad_peak = dict(cand_ok)
        cand_bad_peak["protected_hist_anchor_mse"] = {
            "n_protected_starts": 24000,
            "weighted_step_mse_vs_head": 0.00025,
            "weighted_cum_mse_vs_peak_aref": 0.00270,
        }
        g_bp = evaluate_tier1_gate(
            cand_bad_peak,
            graduated_tasks=grad_tasks,
            graduated_wm_baselines=grad_wm_base,
            graduated_round_ages=grad_ages,
            task_free_mode=True,
            base_anchor_names=("old6_gt", "old6_rts", "unloaded"),
            round_idx_target=12,
        )
        self.assertFalse(g_bp["pass"])
        self.assertTrue(any("protected_hist_peak_anchor_mse" in f for f in g_bp["failures"]))

        # Part B: GPU benchmark of Round-12 Tier-1 (12 historical val pools + 1 active val pool x 9 candidates) < 4.0s!
        if not torch.cuda.is_available() or not DEFAULT_M0_CKPT.is_file() or not OLD6_RTS_VAL_PT.is_file():
            return

        device = "cuda:0"
        bundle = load_checkpoint_bundle(DEFAULT_M0_CKPT, device=device)
        tmp_env, rep = _build_tmp_env_and_rep(bundle, device=device)
        val_pool = load_pool_with_optional_static_aref(OLD6_RTS_VAL_PT, device=device)
        # Attach dummy static_aref on val_pool to test static_anchor cache parity too
        val_pool._static_aref = torch.zeros_like(val_pool.action)  # type: ignore[attr-defined]

        # Parity check: cached vs uncached (must match < 1e-4)
        anc_ref = eval_static_anchor_buckets(bundle, [("old6_rts_val", val_pool, 1.0)], max_samples=512)
        anc_cache = precompute_static_anchor_eval_cache(bundle, [("old6_rts_val", val_pool, 1.0)], max_samples=512)
        anc_fast = eval_static_anchor_from_cache(bundle, anc_cache)
        self.assertAlmostEqual(anc_ref["old6_rts_val"], anc_fast["old6_rts_val"], places=5)

        knee_ref = eval_holdout_lr_knee_symmetry(bundle, bundle, val_pool)
        knee_cache = precompute_lr_knee_symmetry_cache(bundle, bundle, val_pool)
        knee_fast = eval_lr_knee_symmetry_from_cache(bundle, knee_cache)
        self.assertAlmostEqual(knee_ref["cur_mirror_rmse"], knee_fast["cur_mirror_rmse"], places=5)

        img_ref = eval_real_pool_wm_imagination(bundle, rep, tmp_env, val_pool, max_starts=512)
        wm_env = build_reusable_wm_imagination_env(bundle, rep, tmp_env)
        img_cache = precompute_wm_imagination_cache(bundle, val_pool, max_starts=512)
        img_fast = eval_real_pool_wm_imagination_from_cache(bundle, wm_env, img_cache)
        self.assertAlmostEqual(img_ref["img_return_total"], img_fast["img_return_total"], places=3)

        # Simulate Round 12: 11 historical pools + 1 active pool = 12 val pools, 9 candidates (3 fail hard gate, 6 survive)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        hist_caches = {f"batch_{r:03d}": precompute_wm_imagination_cache(bundle, val_pool, max_starts=512) for r in range(1, 12)}
        act_cache = precompute_wm_imagination_cache(bundle, val_pool, max_starts=512)
        for ci in range(9):
            _ = eval_static_anchor_from_cache(bundle, anc_cache)
            _ = eval_lr_knee_symmetry_from_cache(bundle, knee_cache)
            if ci < 3:
                # Failed hard gate -> immediate early discard (zero H=24 rollouts!)
                continue
            _ = eval_real_pool_wm_imagination_from_cache(bundle, wm_env, act_cache)
            for vc in hist_caches.values():
                _ = eval_real_pool_wm_imagination_from_cache(bundle, wm_env, vc)
        torch.cuda.synchronize()
        elapsed_r12_s = time.perf_counter() - t0
        print(f"[AuditTest] Round-12 Tier-1 GPU audit (12 pools x 6 survivors + 3 fast-rejects) = {elapsed_r12_s:.3f}s")
        self.assertLess(elapsed_r12_s, 4.0, f"Round-12 Tier-1 took {elapsed_r12_s:.3f}s >= 4.0s")

    def test_3_explicit_base_model_missing_fails_fast_and_onnx_fallback(self) -> None:
        """FATAL #1 AutoDL side: missing base_model_ckpt MUST fail fast (no silent esym fallback), and ONNX fallback works."""
        if not PM_UNLOADED_5_DIR.is_dir():
            self.skipTest("PM unloaded fixture missing")

        with tempfile.TemporaryDirectory(prefix="q1_test_base_fail_") as td:
            with self.assertRaises(FileNotFoundError):
                ingest_and_train_task(
                    work_dir=Path(td),
                    task_name="batch_001",
                    npz_dir=PM_UNLOADED_5_DIR,
                    mode="task_free",
                    base_model_ckpt=Path("/nonexistent/path/missing_base.pt"),
                    base_model_policy_id="q1_fleet_v3_missing",
                )

        # Verify ONNX fallback parity path on a real session when .pt is NOT in policy_lineage
        if REAL_M2_ONNX_DIR.is_dir():
            with tempfile.TemporaryDirectory(prefix="q1_test_onnx_fb_") as td:
                wd = Path(td)
                init_registry(work_dir=wd, mode="task_free", compute_sim_aref=False, device="cpu")
                # Notice: q1_fleet_v3_real_m2_extb is intentionally NOT in policy_lineage; only onnx_policy_dirs!
                rep = ingest_npz_task(
                    registry_path=wd / "continual_registry.json",
                    task_name="batch_onnx_fb",
                    npz_dir=PM_UNLOADED_5_DIR,
                    role="active",
                    onnx_policy_dirs={"q1_fleet_v3_real_m2_extb": str(REAL_M2_ONNX_DIR)},
                    device="cpu",
                )
                self.assertTrue(rep["ok"])
                self.assertLess(rep["pytorch_parity_max_abs"], 1e-4)
                self.assertTrue(all(p.get("parity_backend") == "onnx_fallback" for p in rep["pytorch_parity"]))

    def test_4_equivariant_aref_preserves_coronal_sideload_and_warmstart_tier1_cap(self) -> None:
        """Surgical Fix #2 & #3:
        (A) Equivariant projection `0.5 * (pi(obs) + mirror_act(pi(mirror_obs)))` preserves
            100% of coronal eccentric side-load compensation while zeroing non-equivariant bias.
        (B) Warm-starting a fresh workspace (`round_idx_target=1`) from a non-M_0 head model
            enforces step drift `< 5e-4` and scales cumulative cap to `max(2.5e-3, head_old + 5e-4)`.
        """
        from q1_supermimic.continual.mirror_aug import mirror_q1_dof

        # Part A: Coronal asymmetric left-side payload compensation + non-equivariant unilateral bias
        # True equivariant side-load response: left knee +0.18, right knee -0.04, left hip roll +0.12, right hip roll +0.03
        a_coronal_L = torch.zeros((4, 22), dtype=torch.float32)
        a_coronal_L[:, 3] = 0.18   # left_knee
        a_coronal_L[:, 9] = -0.04  # right_knee
        a_coronal_L[:, 1] = 0.12   # left_hip_roll
        a_coronal_L[:, 7] = 0.03   # right_hip_roll
        a_coronal_R = mirror_q1_dof(a_coronal_L)

        # Anti-equivariant random seed bias `b_non_equiv` (e.g. +0.05 on left_knee, -0.05 on right_knee for BOTH L and R!)
        b_non_equiv = torch.zeros((4, 22), dtype=torch.float32)
        b_non_equiv[:, 3] = 0.05
        b_non_equiv[:, 9] = -0.05
        # Verify mirror_q1_dof(b_non_equiv) == -b_non_equiv (pure non-equivariant unilateral L-R bias)
        self.assertLess((mirror_q1_dof(b_non_equiv) + b_non_equiv).abs().max().item(), 1e-6)

        pi_L = a_coronal_L + b_non_equiv
        pi_R = a_coronal_R + b_non_equiv

        # Apply exact equivariant projection used in compute_static_aref_tensors
        a_eq_L = 0.5 * (pi_L + mirror_q1_dof(pi_R))
        a_eq_R = mirror_q1_dof(a_eq_L)

        # 1. Coronal eccentric side-load compensation is 100.0% preserved!
        self.assertLess((a_eq_L - a_coronal_L).abs().max().item(), 1e-6)
        self.assertLess((a_eq_R - a_coronal_R).abs().max().item(), 1e-6)
        # 2. Non-equivariant unilateral seed bias is EXACTLY zeroed!
        residual_bias = a_eq_L - a_coronal_L
        self.assertLess(residual_bias.abs().max().item(), 1e-6)
        # 3. Exact bilateral equivariance holds on projected pair: a_eq_R == mirror(a_eq_L)
        self.assertLess((a_eq_R - mirror_q1_dof(a_eq_L)).abs().max().item(), 1e-6)

        # Part B: Fresh workspace (`round_idx_target=1`) warm-starting from mature head (`head_old_anchor_mse=3.1e-3`)
        cand_ws = {
            "tag": "r1_warm_s142_it030",
            "static_anchor_mse": {"old_anchor_mse": 3.35e-3},  # > 2.5e-3 cold cap, but < 3.1e-3 + 5e-4 = 3.6e-3!
            "head_step_anchor_mse": {"old_anchor_mse": 2.4e-4, "unloaded": 2.8e-4},
            "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.008},
        }
        g_ws_ok = evaluate_tier1_gate(
            cand_ws,
            graduated_tasks=(),
            graduated_wm_baselines={},
            task_free_mode=True,
            base_anchor_names=("old6_gt", "old6_rts", "unloaded"),
            round_idx_target=1,
            is_warmstart_round=True,
            head_old_anchor_mse=3.1e-3,
        )
        self.assertTrue(g_ws_ok["pass"], f"Warm-start non-M0 head failed unexpectedly: {g_ws_ok['failures']}")

        # P_base anchors to M_0 in PPO loss, so pulling back toward M_0 with head_step >= 5e-4 must NOT be falsely rejected,
        # while exceeding cumulative M_0 cap max(2.5e-3, head_old_anchor_mse + 5e-4) = 3.6e-3 MUST still fail!
        cand_ws_pullback = dict(cand_ws)
        cand_ws_pullback["static_anchor_mse"] = {"old_anchor_mse": 2.40e-3}
        cand_ws_pullback["head_step_anchor_mse"] = {"old_anchor_mse": 6.2e-4, "unloaded": 2.8e-4}
        g_ws_pb = evaluate_tier1_gate(
            cand_ws_pullback,
            graduated_tasks=(),
            graduated_wm_baselines={},
            task_free_mode=True,
            base_anchor_names=("old6_gt", "old6_rts", "unloaded"),
            round_idx_target=1,
            is_warmstart_round=True,
            head_old_anchor_mse=3.1e-3,
        )
        self.assertTrue(g_ws_pb["pass"], f"Pullback toward M_0 should pass P_base cum gate: {g_ws_pb['failures']}")

        cand_ws_bad = dict(cand_ws)
        cand_ws_bad["static_anchor_mse"] = {"old_anchor_mse": 3.70e-3}
        g_ws_bad = evaluate_tier1_gate(
            cand_ws_bad,
            graduated_tasks=(),
            graduated_wm_baselines={},
            task_free_mode=True,
            base_anchor_names=("old6_gt", "old6_rts", "unloaded"),
            round_idx_target=1,
            is_warmstart_round=True,
            head_old_anchor_mse=3.1e-3,
        )
        self.assertFalse(g_ws_bad["pass"])
        self.assertTrue(any("base_old_anchor_cum_mse" in f for f in g_ws_bad["failures"]))


if __name__ == "__main__":
    unittest.main()
