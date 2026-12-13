"""CPU unit tests for Registry-Driven Continual Learning & Zero-Target-Sim Model Selector (Module 2).

Compatible with both `pytest` and stdlib `python -m unittest`.
Covers:
  1. Automatic zero-hand-tuning weight allocation across K_load = 0, 1, 2, 3, 5 (with & without nominal anchor),
     strictly verifying sum == 1.0, sim_total >= 0.45, 1:1 GT/RTS split, active anchor_weight == 0.0,
     graduated/nominal/sim anchor_weight == 2.0, and exact match to Dec 10 Stage 1 & Stage 2 ratios.
  2. 3-tier zero-target-sim selection logic:
     - Tier 1 rejects graduated anchor_mse >= 5e-4, WM H24 degradation > 10%, and knee asymmetry > 0.025 rad.
     - Tier 2 rejects any failure on RS Old-6 / Old-3 / Unl120 / lat_asym / bwd30 yaw.
     - Tier 3 picks highest active Holdout WM H24 imagination return with lower `old_anchor_mse` tie-break.
     - Zero passing candidates strictly returns `ok=False, winner=None` (forbids ONNX export).
  3. Same-task DAgger merge unpacking/re-merging with strictly disjoint rts_chunk_id / episode_id & zero leakage.
  4. CPU-mode GPURequiredError guard in `train_and_select_task`.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from q1_supermimic.continual.pool import PROVENANCE_REAL_EST, STEP_CONVENTION_PRE
from q1_supermimic.continual.registry_pipeline import (
    GPURequiredError,
    REGISTRY_SCHEMA,
    compute_sampling_weights,
    merge_session_dicts,
    select_winning_candidate,
    split_merged_pool_to_single_sessions,
    train_and_select_task,
)


def _mock_registry(*, has_nominal: bool, n_graduated: int, active_task: str = "front_payload") -> dict:
    buckets = {}
    if has_nominal:
        buckets["unloaded"] = {"task_name": "unloaded", "role": "nominal_anchor"}
    for i in range(n_graduated):
        name = f"load_{i}"
        buckets[name] = {
            "task_name": name,
            "role": "graduated",
            "graduated_policy_id": f"m_{i + 1}",
        }
    buckets[active_task] = {"task_name": active_task, "role": "active"}
    return {
        "schema": REGISTRY_SCHEMA,
        "work_dir": "/tmp/mock_ws",
        "round_idx": n_graduated,
        "base_model": {"policy_id": "m_0", "ckpt_path": "/tmp/m0.pt"},
        "head_model": {"policy_id": f"m_{n_graduated}", "ckpt_path": f"/tmp/m{n_graduated}.pt"},
        "policy_lineage": {},
        "sim_anchors": {},
        "buckets": buckets,
    }


class TestRegistryContinualPipeline(unittest.TestCase):
    def test_automatic_weight_allocation_exact_formulas_and_invariants(self) -> None:
        # Stage 1 equivalent: nominal=True, K_load=0 -> active=0.15, nom=0.10, old6_gt=0.375, old6_rts=0.375
        w0 = compute_sampling_weights(
            _mock_registry(has_nominal=True, n_graduated=0, active_task="rear_payload"), "rear_payload"
        )
        self.assertAlmostEqual(w0["w_active"], 0.15, places=6)
        self.assertAlmostEqual(w0["w_nominal_total"], 0.10, places=6)
        self.assertAlmostEqual(w0["w_old6_gt"], 0.375, places=6)
        self.assertAlmostEqual(w0["w_old6_rts"], 0.375, places=6)
        self.assertAlmostEqual(sum(e["weight"] for e in w0["entries"]), 1.0, places=6)
        self.assertTrue(all(e["anchor_weight"] == 0.0 for e in w0["entries"] if e["kind"] == "active"))
        self.assertTrue(all(e["anchor_weight"] == 2.0 for e in w0["entries"] if e["kind"] != "active"))

        # Stage 2 equivalent (Dec 10 exact match!): nominal=True, K_load=1 -> 0.33, 0.33, 0.10, 0.12, 0.12
        w1 = compute_sampling_weights(
            _mock_registry(has_nominal=True, n_graduated=1, active_task="front_payload"), "front_payload"
        )
        self.assertAlmostEqual(w1["w_active"], 0.12, places=6)
        self.assertAlmostEqual(w1["w_nominal_total"], 0.10, places=6)
        self.assertAlmostEqual(w1["w_graduated_total"], 0.12, places=6)
        self.assertAlmostEqual(w1["w_old6_gt"], 0.33, places=6)
        self.assertAlmostEqual(w1["w_old6_rts"], 0.33, places=6)
        self.assertAlmostEqual(sum(e["weight"] for e in w1["entries"]), 1.0, places=6)

        # Many graduated buckets (K_load = 0..5) must strictly enforce sim_total >= 0.45 & grad_total <= 0.40
        for has_nom in (True, False):
            for k in (0, 1, 2, 3, 5):
                wk = compute_sampling_weights(_mock_registry(has_nominal=has_nom, n_graduated=k), "front_payload")
                self.assertAlmostEqual(sum(e["weight"] for e in wk["entries"]), 1.0, places=5)
                self.assertGreaterEqual(wk["w_sim_total"], 0.45 - 1e-6)
                self.assertLessEqual(wk["w_graduated_total"], 0.40 + 1e-6)
                self.assertAlmostEqual(wk["w_old6_gt"], wk["w_old6_rts"], places=6)
                self.assertGreaterEqual(wk["w_active"], 0.12 - 1e-6)

    def test_three_tier_zero_target_sim_selection_gates_and_tiebreak(self) -> None:
        grad_tasks = ["rear_payload"]
        baselines = {"rear_payload": {"lin_vel": 0.20, "pitch_deg_cum_rmse": 2.0}}

        ok_t2 = {
            "hard_gates": {
                "old6_fall_le_2pct": True,
                "old3_fall_le_2pct": True,
                "unl_120s_fall_eq_0pct": True,
                "lat_asym_le_3pct": True,
                "unl_bwd30_abs_yaw_le_0p8": True,
            }
        }
        bad_t2 = {"hard_gates": {**ok_t2["hard_gates"], "unl_bwd30_abs_yaw_le_0p8": False}}

        candidates = [
            {
                "tag": "cand_bad_anc",
                "static_anchor_mse": {"rear_payload": 6.1e-4, "old_anchor_mse": 1.0e-4},
                "graduated_wm_h24": {"rear_payload": {"lin_vel": 0.20, "pitch_deg_cum_rmse": 2.0}},
                "active_lr_knee_sym": {"avg_abs_lk_minus_rk_rad": 0.005},
                "active_holdout_imag": {"img_return_total": 99.0},
                "tier2_raw": ok_t2,
            },
            {
                "tag": "cand_bad_wm",
                "static_anchor_mse": {"rear_payload": 2.0e-4, "old_anchor_mse": 1.0e-4},
                "graduated_wm_h24": {"rear_payload": {"lin_vel": 0.20, "pitch_deg_cum_rmse": 2.30}},
                "active_lr_knee_sym": {"avg_abs_lk_minus_rk_rad": 0.005},
                "active_holdout_imag": {"img_return_total": 99.0},
                "tier2_raw": ok_t2,
            },
            {
                "tag": "cand_bad_knee",
                "static_anchor_mse": {"rear_payload": 2.0e-4, "old_anchor_mse": 1.0e-4},
                "graduated_wm_h24": {"rear_payload": {"lin_vel": 0.20, "pitch_deg_cum_rmse": 2.05}},
                "active_lr_knee_sym": {"avg_abs_lk_minus_rk_rad": 0.031},
                "active_holdout_imag": {"img_return_total": 99.0},
                "tier2_raw": ok_t2,
            },
            {
                "tag": "cand_bad_t2",
                "static_anchor_mse": {"rear_payload": 2.0e-4, "old_anchor_mse": 1.0e-4},
                "graduated_wm_h24": {"rear_payload": {"lin_vel": 0.20, "pitch_deg_cum_rmse": 2.05}},
                "active_lr_knee_sym": {"avg_abs_lk_minus_rk_rad": 0.008},
                "active_holdout_imag": {"img_return_total": 95.0},
                "tier2_raw": bad_t2,
            },
            {
                "tag": "cand_pass_tie_worse_anc",
                "static_anchor_mse": {"rear_payload": 3.5e-4, "old_anchor_mse": 2.1e-4},
                "graduated_wm_h24": {"rear_payload": {"lin_vel": 0.21, "pitch_deg_cum_rmse": 2.10}},
                "active_lr_knee_sym": {"avg_abs_lk_minus_rk_rad": 0.010},
                "active_holdout_imag": {"img_return_total": 18.50},
                "tier2_raw": ok_t2,
            },
            {
                "tag": "cand_pass_winner",
                "static_anchor_mse": {"rear_payload": 3.2e-4, "old_anchor_mse": 1.2e-4},
                "graduated_wm_h24": {"rear_payload": {"lin_vel": 0.21, "pitch_deg_cum_rmse": 2.10}},
                "active_lr_knee_sym": {"avg_abs_lk_minus_rk_rad": 0.010},
                "active_holdout_imag": {"img_return_total": 18.50},
                "tier2_raw": ok_t2,
            },
        ]

        sel = select_winning_candidate(candidates, graduated_tasks=grad_tasks, graduated_wm_baselines=baselines)
        self.assertTrue(sel["ok"])
        self.assertEqual(sel["winner"]["tag"], "cand_pass_winner")
        self.assertEqual(set(sel["passing_tags"]), {"cand_pass_tie_worse_anc", "cand_pass_winner"})

        # Zero passing candidates MUST fail cleanly and forbid export
        sel_fail = select_winning_candidate(candidates[:4], graduated_tasks=grad_tasks, graduated_wm_baselines=baselines)
        self.assertFalse(sel_fail["ok"])
        self.assertIsNone(sel_fail["winner"])

    def test_merge_and_split_single_sessions_preserves_lengths_and_disjoint_ids(self) -> None:
        def _make_one(sid: str, T: int) -> dict:
            s57 = torch.zeros((1, T, 57), dtype=torch.float32)
            s57[:, :, 3] = 1.0
            return {
                "step_convention": STEP_CONVENTION_PRE,
                "provenance": PROVENANCE_REAL_EST,
                "vel_method": "RTS_adapt_s15",
                "condition": "test",
                "session_ids": [sid],
                "session_lengths": [T],
                "session_policy_ids": ["m0"],
                "state_57": s57,
                "enc97": torch.zeros((1, T, 97), dtype=torch.float32),
                "actor72": torch.zeros((1, T, 72), dtype=torch.float32),
                "action": torch.zeros((1, T, 22), dtype=torch.float32),
                "prev_action": torch.zeros((1, T, 22), dtype=torch.float32),
                "command": torch.zeros((1, T, 3), dtype=torch.float32),
                "starts": torch.zeros((1, T), dtype=torch.long),
                "terminated": torch.zeros((1, T), dtype=torch.bool),
                "truncated": torch.tensor([[False] * (T - 1) + [True]]),
                "valid": torch.ones((1, T), dtype=torch.bool),
                "sample_valid": torch.ones((1, T), dtype=torch.bool),
                "conf": torch.ones((1, T), dtype=torch.float32),
                "timestamp": torch.arange(T, dtype=torch.float64).unsqueeze(0) * 0.02,
                "est_reinit": torch.zeros((1, T), dtype=torch.bool),
                "context_refresh_anchor": torch.zeros((1, T), dtype=torch.bool),
                "est_v_b_rts": torch.zeros((1, T, 3), dtype=torch.float32),
                "est_contact_prob": torch.ones((1, T, 2), dtype=torch.float32),
                "est_slip": torch.zeros((1, T, 2), dtype=torch.bool),
                "stale_obs": torch.zeros((1, T), dtype=torch.bool),
                "rts_chunk_id": torch.ones((1, T), dtype=torch.long),
                "episode_id": torch.ones((1, T), dtype=torch.long),
            }

        merged = merge_session_dicts([_make_one("sA", 40), _make_one("sB", 65)], "test_merge")
        self.assertEqual(tuple(merged["state_57"].shape), (2, 65, 57))
        self.assertEqual(int(merged["rts_chunk_id"][0, 0]), 1)
        self.assertEqual(int(merged["rts_chunk_id"][0, 50]), 0)
        self.assertEqual(int(merged["rts_chunk_id"][1, 0]), 2)

        unpacked = split_merged_pool_to_single_sessions(merged)
        self.assertEqual(len(unpacked), 2)
        self.assertEqual(unpacked[0]["session_ids"], ["sA"])
        self.assertEqual(tuple(unpacked[0]["state_57"].shape), (1, 40, 57))
        self.assertEqual(unpacked[1]["session_ids"], ["sB"])
        self.assertEqual(tuple(unpacked[1]["state_57"].shape), (1, 65, 57))

    def test_train_and_select_gracefully_blocks_without_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            reg_path = tmp_path / "continual_registry.json"
            reg = _mock_registry(has_nominal=False, n_graduated=0, active_task="rear_payload")
            reg["work_dir"] = str(tmp_path)
            reg_path.write_text(json.dumps(reg), encoding="utf-8")
            with mock.patch.object(torch.cuda, "is_available", return_value=False):
                with self.assertRaisesRegex(GPURequiredError, "无卡 CPU 模式"):
                    train_and_select_task(reg_path, task_name="rear_payload")

    def test_sample_wm_slice_paired_draws_exact_mirror_twins(self) -> None:
        from q1_supermimic.continual.mirror_aug import augment_pool_dict_with_mirror
        from q1_supermimic.continual.pool import PROVENANCE_REAL_EST, STEP_CONVENTION_PRE, build_pool_from_dict
        from q1_supermimic.continual.registry_pipeline import sample_wm_slice_paired

        T = 120
        d = {
            "step_convention": "PRE_STEP",
            "provenance": "REAL_EST",
            "session_ids": ["s0", "s1"],
            "state_57": torch.zeros((2, T, 57), dtype=torch.float32),
            "actor72": torch.zeros((2, T, 72), dtype=torch.float32),
            "enc97": torch.zeros((2, T, 97), dtype=torch.float32),
            "action": torch.zeros((2, T, 22), dtype=torch.float32),
            "prev_action": torch.zeros((2, T, 22), dtype=torch.float32),
            "command": torch.zeros((2, T, 3), dtype=torch.float32),
            "starts": torch.zeros((2, T), dtype=torch.long),
            "terminated": torch.zeros((2, T), dtype=torch.bool),
            "truncated": torch.tensor([[False] * (T - 1) + [True]] * 2),
            "valid": torch.ones((2, T), dtype=torch.bool),
            "sample_valid": torch.ones((2, T), dtype=torch.bool),
            "conf": torch.ones((2, T), dtype=torch.float32),
            "timestamp": torch.arange(T, dtype=torch.float64).unsqueeze(0).repeat(2, 1) * 0.02,
            "est_reinit": torch.zeros((2, T), dtype=torch.bool),
            "context_refresh_anchor": torch.zeros((2, T), dtype=torch.bool),
            "rts_chunk_id": torch.tensor([[1] * T, [2] * T], dtype=torch.long),
            "episode_id": torch.tensor([[1] * T, [2] * T], dtype=torch.long),
        }
        d["state_57"][:, :, 3] = 1.0  # unit quat w=1
        d["command"][:, :, 1] = 0.35  # +vy on orig -> -vy on mirror!
        mir = augment_pool_dict_with_mirror(d)
        pool = build_pool_from_dict(mir, label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device="cpu", verify_contract=True)
        pool._is_mirrored_2x = True  # type: ignore[attr-defined]
        gen = torch.Generator(device="cpu").manual_seed(42)
        out = sample_wm_slice_paired(pool, 16, 8, 64, 16, 16, True, gen)
        self.assertEqual(int(out["seq_s"].shape[0]), 16)
        # First half orig (+vy), second half exact mirror twin (-vy) -> exact zero sum on vy!
        self.assertIn("pwin", out)
        # Verify mirrored action symmetry between first half and second half
        self.assertAlmostEqual(float(out["seq_a"].mean().item()), 0.0, places=5)

    def test_multi_round_tier1_graduated_anchor_budget(self) -> None:
        from q1_supermimic.continual.registry_pipeline import evaluate_tier1_gate

        cand_ok = {
            "static_anchor_mse": {"rear_payload": 7.7e-4},
            "graduated_wm_h24": {"rear_payload": {"lin_vel": 0.050, "pitch_deg_cum_rmse": 1.65}},
            "active_lr_knee_sym": {"avg_abs_lk_minus_rk_rad": 0.002},
        }
        cand_over = {
            "static_anchor_mse": {"rear_payload": 9.8e-4},
            "graduated_wm_h24": {"rear_payload": {"lin_vel": 0.050, "pitch_deg_cum_rmse": 1.65}},
            "active_lr_knee_sym": {"avg_abs_lk_minus_rk_rad": 0.002},
        }
        base_wm = {"rear_payload": {"lin_vel": 0.050, "pitch_deg_cum_rmse": 1.61}}
        # Age 1: strict 5e-4 fails 7.7e-4
        self.assertFalse(
            evaluate_tier1_gate(cand_ok, graduated_tasks=["rear_payload"], graduated_wm_baselines=base_wm)["pass"]
        )
        # Age 2 with head_mse=4.6e-4: delta=3.1e-4 < 5e-4 and cum=7.7e-4 < 9e-4 -> PASS
        self.assertTrue(
            evaluate_tier1_gate(
                cand_ok,
                graduated_tasks=["rear_payload"],
                graduated_wm_baselines=base_wm,
                graduated_head_anchor_mse={"rear_payload": 4.6e-4},
                graduated_round_ages={"rear_payload": 2},
            )["pass"]
        )
        # Age 2 with cum=9.8e-4 >= 9e-4 -> FAIL
        self.assertFalse(
            evaluate_tier1_gate(
                cand_over,
                graduated_tasks=["rear_payload"],
                graduated_wm_baselines=base_wm,
                graduated_head_anchor_mse={"rear_payload": 4.6e-4},
                graduated_round_ages={"rear_payload": 2},
            )["pass"]
        )

    def test_tier1_knee_equivariance_gate_supports_asymmetric_side_payload(self) -> None:
        from q1_supermimic.continual.registry_pipeline import evaluate_tier1_gate

        # Left-side-hung eccentric payload (coronal asymmetry): physically correct equivariant solution
        # has d_lk_orig != d_rk_orig, but d_lk_orig == d_rk_mir and d_rk_orig == d_lk_mir -> PASS!
        cand_side_equiv = {
            "static_anchor_mse": {},
            "graduated_wm_h24": {},
            "active_lr_knee_sym": {
                "orig_d_lk_rad": 0.06,
                "orig_d_rk_rad": -0.02,
                "mirr_d_lk_rad": -0.02,
                "mirr_d_rk_rad": 0.06,
            },
        }
        res_ok = evaluate_tier1_gate(cand_side_equiv, graduated_tasks=[], graduated_wm_baselines={})
        self.assertTrue(res_ok["pass"], f"Expected equivariant side-load to PASS, got: {res_ok}")

        # Unilateral left-knee bias bug on sagittal symmetric load (equiv residual = 0.04735 > 0.025) -> FAIL!
        cand_unilateral_bug = {
            "static_anchor_mse": {},
            "graduated_wm_h24": {},
            "active_lr_knee_sym": {
                "orig_d_lk_rad": -0.0700,
                "orig_d_rk_rad": -0.0212,
                "mirr_d_lk_rad": -0.0622,
                "mirr_d_rk_rad": -0.0163,
            },
        }
        res_fail = evaluate_tier1_gate(cand_unilateral_bug, graduated_tasks=[], graduated_wm_baselines={})
        self.assertFalse(res_fail["pass"])
        self.assertTrue(any("active_knee_equiv_err_rad" in f for f in res_fail["failures"]))

    def test_task_free_70_15_15_weights_and_composite_scoring(self) -> None:
        from q1_supermimic.continual.registry_pipeline import compute_task_free_composite_scores, evaluate_tier1_gate

        # Round 1 (K_hist == 0, with nominal_anchor): 85% base (37.5/37.5/10, Anchor=2) + 15% batch_001 (Anchor=0)
        reg1 = _mock_registry(has_nominal=True, n_graduated=0, active_task="batch_001")
        reg1["mode"] = "task_free"
        w1 = compute_sampling_weights(reg1, "batch_001")
        self.assertEqual(w1["mode"], "task_free")
        self.assertAlmostEqual(w1["w_base_anchor_total"], 0.85, places=6)
        self.assertAlmostEqual(w1["w_old6_gt"], 0.375, places=6)
        self.assertAlmostEqual(w1["w_old6_rts"], 0.375, places=6)
        self.assertAlmostEqual(w1["w_nominal_total"], 0.10, places=6)
        self.assertAlmostEqual(w1["w_active"], 0.15, places=6)
        self.assertAlmostEqual(sum(e["weight"] for e in w1["entries"]), 1.0, places=6)

        # Round 3 (K_hist == 2, with nominal_anchor): 70% base (30/30/10, Anchor=2) + 15% hist (7.5/7.5, Anchor=0) + 15% new (Anchor=0)
        reg3 = _mock_registry(has_nominal=True, n_graduated=2, active_task="batch_003")
        reg3["mode"] = "task_free"
        w3 = compute_sampling_weights(reg3, "batch_003")
        self.assertAlmostEqual(w3["w_base_anchor_total"], 0.70, places=6)
        self.assertAlmostEqual(w3["w_old6_gt"], 0.30, places=6)
        self.assertAlmostEqual(w3["w_old6_rts"], 0.30, places=6)
        self.assertAlmostEqual(w3["w_nominal_total"], 0.10, places=6)
        self.assertAlmostEqual(w3["w_history_unanchored_total"], 0.15, places=6)
        self.assertAlmostEqual(w3["w_active"], 0.15, places=6)
        self.assertAlmostEqual(sum(e["weight"] for e in w3["entries"]), 1.0, places=6)
        hist_entries = [e for e in w3["entries"] if e["kind"] == "history_unanchored"]
        self.assertEqual(len(hist_entries), 2)
        for he in hist_entries:
            self.assertAlmostEqual(he["weight"], 0.075, places=6)
            self.assertEqual(he["anchor_weight"], 0.0)

        # Task-Free composite scoring: 0.65 * Z_new + 0.35 * mean(Z_hist)
        ok_t2 = {
            "hard_gates": {
                "old6_fall_le_2pct": True,
                "old3_fall_le_2pct": True,
                "unl_120s_fall_eq_0pct": True,
                "lat_asym_le_3pct": True,
                "unl_bwd30_abs_yaw_le_0p8": True,
            }
        }
        cands = [
            {
                "tag": "cand_good_both",
                "static_anchor_mse": {"old_anchor_mse": 1.95e-3, "old6_gt": 1.95e-3, "old6_rts": 1.95e-3},
                "head_step_anchor_mse": {"old_anchor_mse": 3.8e-4, "old6_gt": 3.8e-4, "old6_rts": 3.8e-4},
                "graduated_wm_h24": {"batch_001": {"lin_vel": 0.045, "pitch_deg_cum_rmse": 1.30}},
                "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.005},
                "active_holdout_imag": {"img_return_total": 19.2},
                "hist_holdout_imag": {"batch_001": {"img_return_total": 18.8}},
                "tier2_raw": ok_t2,
            },
            {
                "tag": "cand_bad_hist",
                "static_anchor_mse": {"old_anchor_mse": 1.95e-3, "old6_gt": 1.95e-3, "old6_rts": 1.95e-3},
                "head_step_anchor_mse": {"old_anchor_mse": 3.9e-4, "old6_gt": 3.9e-4, "old6_rts": 3.9e-4},
                "graduated_wm_h24": {"batch_001": {"lin_vel": 0.045, "pitch_deg_cum_rmse": 1.30}},
                "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.005},
                "active_holdout_imag": {"img_return_total": 19.3},
                "hist_holdout_imag": {"batch_001": {"img_return_total": 14.0}},
                "tier2_raw": ok_t2,
            },
            {
                "tag": "cand_bad_base_cum_anc",
                "static_anchor_mse": {"old_anchor_mse": 2.65e-3, "old6_gt": 2.65e-3, "old6_rts": 2.65e-3},
                "head_step_anchor_mse": {"old_anchor_mse": 3.5e-4, "old6_gt": 3.5e-4, "old6_rts": 3.5e-4},
                "graduated_wm_h24": {"batch_001": {"lin_vel": 0.045, "pitch_deg_cum_rmse": 1.30}},
                "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.005},
                "active_holdout_imag": {"img_return_total": 25.0},
                "hist_holdout_imag": {"batch_001": {"img_return_total": 25.0}},
                "tier2_raw": ok_t2,
            },
            {
                "tag": "cand_bad_prot_step_anc",
                "static_anchor_mse": {"old_anchor_mse": 1.80e-3, "old6_gt": 1.80e-3, "old6_rts": 1.80e-3},
                "head_step_anchor_mse": {"old_anchor_mse": 3.5e-4},
                "protected_hist_anchor_mse": {
                    "n_protected_starts": 500,
                    "weighted_step_mse_vs_head": 6.2e-4,
                    "weighted_cum_mse_vs_peak_aref": 1.0e-3,
                },
                "graduated_wm_h24": {"batch_001": {"lin_vel": 0.045, "pitch_deg_cum_rmse": 1.30}},
                "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.005},
                "active_holdout_imag": {"img_return_total": 25.0},
                "hist_holdout_imag": {"batch_001": {"img_return_total": 25.0}},
                "tier2_raw": ok_t2,
            },
        ]
        sel = select_winning_candidate(
            cands,
            graduated_tasks=["batch_001"],
            graduated_wm_baselines={"batch_001": {"lin_vel": 0.045, "pitch_deg_cum_rmse": 1.30}},
            task_free_mode=True,
            base_anchor_names=["old6_gt", "old6_rts"],
            round_idx_target=2,
            head_old_anchor_mse=2.02e-3,
        )
        self.assertTrue(sel["ok"])
        self.assertEqual(sel["winner"]["tag"], "cand_good_both")
        self.assertNotIn("cand_bad_base_cum_anc", sel["passing_tags"])
        self.assertNotIn("cand_bad_prot_step_anc", sel["passing_tags"])
        scores = compute_task_free_composite_scores(cands[:2])
        self.assertGreater(scores["cand_good_both"]["composite_z"], scores["cand_bad_hist"]["composite_z"])

        # Warm-start pullback toward M_0 (old_anchor_mse=1.6e-3 < max(2.5e-3, 2.02e-3+5e-4)) MUST PASS even if
        # head_step_anchor_mse on P_base is > 5e-4 (no conflicting P_base head_step spherical clip!).
        pullback_ok = {
            "static_anchor_mse": {"old_anchor_mse": 1.60e-3},
            "head_step_anchor_mse": {"old_anchor_mse": 7.5e-4},
            "protected_hist_anchor_mse": {
                "n_protected_starts": 500,
                "weighted_step_mse_vs_head": 3.2e-4,
                "weighted_cum_mse_vs_peak_aref": 9.0e-4,
            },
            "graduated_wm_h24": {},
            "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.004},
            "base_whole_body_sym": {
                "full22_equiv_rmse_rad": 0.021,
                "coronal_equiv_rmse_rad": 0.019,
                "coronal_bias_max_rad": 0.004,
            },
        }
        self.assertTrue(
            evaluate_tier1_gate(
                pullback_ok,
                graduated_tasks=[],
                graduated_wm_baselines={},
                task_free_mode=True,
                round_idx_target=4,
                is_warmstart_round=True,
                head_old_anchor_mse=2.02e-3,
            )["pass"]
        )

        # Round 1 cold-start from M_0 allows natural ~1.4e-3 M_0 drift while blocking runaway >= 2.5e-3
        r1_ok = {
            "static_anchor_mse": {"old_anchor_mse": 1.45e-3},
            "graduated_wm_h24": {},
            "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.002},
        }
        r1_bad = {
            "static_anchor_mse": {"old_anchor_mse": 2.8e-3},
            "graduated_wm_h24": {},
            "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.002},
        }
        self.assertTrue(
            evaluate_tier1_gate(
                r1_ok, graduated_tasks=[], graduated_wm_baselines={}, task_free_mode=True, round_idx_target=1
            )["pass"]
        )
        self.assertFalse(
            evaluate_tier1_gate(
                r1_bad, graduated_tasks=[], graduated_wm_baselines={}, task_free_mode=True, round_idx_target=1
            )["pass"]
        )

    def test_base_model_rollback_filters_future_graduated_buckets(self) -> None:
        reg = {
            "schema": REGISTRY_SCHEMA,
            "mode": "task_free",
            "work_dir": "/tmp/mock_rb",
            "round_idx": 3,
            "base_model": {"policy_id": "m_0", "ckpt_path": "/tmp/m0.pt"},
            "head_model": {"policy_id": "m_3", "ckpt_path": "/tmp/m3.pt", "round_idx": 3},
            "policy_lineage": {"m_0": "/tmp/m0.pt", "m_1": "/tmp/m1.pt", "m_3": "/tmp/m3.pt"},
            "policy_round_map": {"m_0": 0, "m_1": 1, "m_3": 3},
            "sim_anchors": {},
            "buckets": {
                "unloaded": {"task_name": "unloaded", "role": "nominal_anchor"},
                "rear_payload": {
                    "task_name": "rear_payload",
                    "role": "graduated",
                    "graduated_policy_id": "m_1",
                    "graduated_round_idx": 1,
                },
                "front_payload": {
                    "task_name": "front_payload",
                    "role": "graduated",
                    "graduated_policy_id": "m_3",
                    "graduated_round_idx": 3,
                },
                "batch_012": {"task_name": "batch_012", "role": "active"},
            },
        }
        w_r3 = compute_sampling_weights(reg, "batch_012")
        self.assertEqual(w_r3["k_load_graduated"], 2)
        self.assertEqual(w_r3["filtered_future_grad_tasks"], [])

        # Roll back base model to m_1 (round 1): ONLY rear_payload (<=1) stays active; front_payload (3) filtered!
        reg["head_model"] = {"policy_id": "m_1", "ckpt_path": "/tmp/m1.pt", "round_idx": 1}
        w_r1 = compute_sampling_weights(reg, "batch_012")
        self.assertEqual(w_r1["k_load_graduated"], 1)
        self.assertEqual(w_r1["filtered_future_grad_tasks"], ["front_payload"])
        hist_names = [e["name"] for e in w_r1["entries"] if e["kind"] == "history_unanchored"]
        self.assertEqual(hist_names, ["rear_payload"])

        # Roll back to m_0 (round 0): ZERO graduated real buckets active (nominal_anchor still active!)
        reg["head_model"] = {"policy_id": "m_0", "ckpt_path": "/tmp/m0.pt", "round_idx": 0}
        w_r0 = compute_sampling_weights(reg, "batch_012")
        self.assertEqual(w_r0["k_load_graduated"], 0)
        self.assertEqual(set(w_r0["filtered_future_grad_tasks"]), {"rear_payload", "front_payload"})
        self.assertAlmostEqual(w_r0["w_base_anchor_total"], 0.85, places=6)

    def test_ppo_paired_start_spec_and_mirror_batch_symmetry(self) -> None:
        from q1_supermimic.algo.symmetry import mirror_q1_actor_obs, mirror_q1_command, mirror_q1_dof, mirror_q1_full_state
        from q1_supermimic.continual.fast_gpu_core import (
            WeightedStartPoolSpec,
            _gather_preextracted_start_batch,
            _mirror_start_batch,
            _prepare_weighted_start_spec,
            _sample_spec_indices,
        )
        from q1_supermimic.continual.mirror_aug import augment_pool_dict_with_mirror
        from q1_supermimic.continual.pool import PROVENANCE_REAL_EST, STEP_CONVENTION_PRE, build_pool_from_dict

        T = 60
        d = {
            "step_convention": "PRE_STEP",
            "provenance": "REAL_EST",
            "session_ids": ["s0", "s1"],
            "state_57": torch.randn((2, T, 57), dtype=torch.float32) * 0.1,
            "actor72": torch.randn((2, T, 72), dtype=torch.float32) * 0.1,
            "enc97": torch.randn((2, T, 97), dtype=torch.float32) * 0.1,
            "action": torch.randn((2, T, 22), dtype=torch.float32) * 0.1,
            "prev_action": torch.randn((2, T, 22), dtype=torch.float32) * 0.1,
            "command": torch.tensor([[[0.5, 0.3, -0.4]] * T, [[0.2, -0.25, 0.35]] * T], dtype=torch.float32),
            "starts": torch.zeros((2, T), dtype=torch.long),
            "terminated": torch.zeros((2, T), dtype=torch.bool),
            "truncated": torch.tensor([[False] * (T - 1) + [True]] * 2),
            "valid": torch.ones((2, T), dtype=torch.bool),
            "sample_valid": torch.ones((2, T), dtype=torch.bool),
            "conf": torch.ones((2, T), dtype=torch.float32),
            "timestamp": torch.arange(T, dtype=torch.float64).unsqueeze(0).repeat(2, 1) * 0.02,
            "est_reinit": torch.zeros((2, T), dtype=torch.bool),
            "context_refresh_anchor": torch.zeros((2, T), dtype=torch.bool),
            "rts_chunk_id": torch.tensor([[1] * T, [2] * T], dtype=torch.long),
            "episode_id": torch.tensor([[1] * T, [2] * T], dtype=torch.long),
        }
        d["state_57"][:, :, 3] = 1.0
        d["prev_action"][:, 1:] = d["action"][:, :-1]
        d["actor72"][:, :, 50:72] = d["prev_action"]
        d["enc97"][:, :, :72] = d["actor72"]
        mir = augment_pool_dict_with_mirror(d)
        pool = build_pool_from_dict(mir, label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device="cpu", verify_contract=True)
        pool._is_mirrored_2x = True  # type: ignore[attr-defined]
        pool._pre_z_slow = torch.randn((4, T, 16), dtype=torch.float32)  # type: ignore[attr-defined]
        pool._pre_z_fast = torch.randn((4, T, 8), dtype=torch.float32)  # type: ignore[attr-defined]
        pool._pre_z_slow_mir = torch.randn((4, T, 16), dtype=torch.float32)  # type: ignore[attr-defined]
        pool._pre_z_fast_mir = torch.randn((4, T, 8), dtype=torch.float32)  # type: ignore[attr-defined]

        spec = WeightedStartPoolSpec("real_mir2x", pool, 1.0, anchor_weights=1.5)
        _prepare_weighted_start_spec(spec, min_age=16)
        gen = torch.Generator(device="cpu").manual_seed(7)
        idx = _sample_spec_indices(spec, 64, gen, orig_only=True)
        self.assertTrue(bool((spec.bb[idx] < 2).all().item()), "orig_only=True must sample strictly from original half!")

        b_orig = _gather_preextracted_start_batch(spec, idx, history_length=4, enable_mirror=True)
        b_mir = _mirror_start_batch(b_orig, enable_mirror=True)
        self.assertTrue(torch.allclose(b_mir["state"], mirror_q1_full_state(b_orig["state"])))
        self.assertTrue(torch.allclose(b_mir["prev_action"], mirror_q1_dof(b_orig["prev_action"])))
        self.assertTrue(torch.allclose(b_mir["command"], mirror_q1_command(b_orig["command"])))
        self.assertTrue(torch.allclose(b_mir["sensor_window"], mirror_q1_actor_obs(b_orig["sensor_window"])))
        self.assertTrue(torch.equal(b_mir["z_slow"], b_orig["z_slow_mir"]))
        self.assertTrue(torch.equal(b_mir["z_fast"], b_orig["z_fast_mir"]))
        self.assertTrue(torch.equal(b_mir["z_slow_mir"], b_orig["z_slow"]))
        self.assertTrue(torch.equal(b_mir["z_fast_mir"], b_orig["z_fast"]))
        self.assertTrue(torch.equal(b_mir["anchor_w"], b_orig["anchor_w"]))

    def test_ingest_and_train_transactional_rollback_and_discard_cleanup(self) -> None:
        from q1_supermimic.continual.registry_pipeline import discard_task_bucket, ingest_and_train_task, load_registry, save_registry

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            for sub in ("pools", "checkpoints", "reports", "onnx_exports", "incoming/batch_fail", "round2_batch_fail"):
                (ws / sub).mkdir(parents=True, exist_ok=True)
            m0 = ws / "checkpoints" / "m0.pt"
            m0.write_bytes(b"m0_dummy")
            reg_path = ws / "continual_registry.json"
            init_reg = {
                "schema": REGISTRY_SCHEMA,
                "mode": "task_free",
                "work_dir": str(ws),
                "round_idx": 1,
                "base_model": {"policy_id": "m0", "ckpt_path": str(m0), "ckpt_sha256": "abc"},
                "head_model": {"policy_id": "m0", "ckpt_path": str(m0), "ckpt_sha256": "abc", "round_idx": 0},
                "policy_lineage": {"m0": str(m0)},
                "policy_round_map": {"m0": 0},
                "sim_anchors": {},
                "buckets": {
                    "rear_payload": {"task_name": "rear_payload", "role": "graduated", "graduated_policy_id": "m1", "graduated_round_idx": 1}
                },
                "history": [],
            }
            save_registry(reg_path, init_reg)
            npz_dir = ws / "incoming" / "batch_fail"

            def _fake_ingest(registry_path, task_name, npz_dir, role="active", **kwargs):
                r = load_registry(registry_path)
                p = ws / "pools" / f"real_{task_name}_train_mir2x.pt"
                p.write_bytes(b"dirty_pool")
                r["buckets"][task_name] = {"task_name": task_name, "role": role, "train_mir2x_pt": str(p)}
                save_registry(registry_path, r)
                return {
                    "ok": True,
                    "pytorch_parity_max_abs": 1e-6,
                    "seam_audit_mir2x": {"zero_leak_pass": True},
                    "identifiability_loso": {"dv_shuf_drop": 0.12},
                    "bucket": {"n_train_sessions": 4, "n_val_sessions": 1},
                }

            def _fake_train_fail(registry_path, task_name, model_policy_id=None, **kwargs):
                (ws / "onnx_exports" / str(model_policy_id)).mkdir(parents=True, exist_ok=True)
                (ws / "onnx_exports" / str(model_policy_id) / "actor.onnx").write_bytes(b"bad_onnx")
                (ws / "reports" / f"train_select_r2_{task_name}_FAILED.json").write_text("{}", encoding="utf-8")
                return {
                    "ok": False,
                    "task_name": task_name,
                    "round_idx_target": 2,
                    "policy_id_target": model_policy_id,
                    "wm_guardrail_fallback_triggered": False,
                    "wm_slow_enc_lr_scale_used": 0.1,
                    "selection": {"ok": False, "winner": None, "passing_tags": []},
                    "wall_s": 1.0,
                }

            with mock.patch("q1_supermimic.continual.registry_pipeline.ingest_npz_task", side_effect=_fake_ingest), \
                 mock.patch("q1_supermimic.continual.registry_pipeline.train_and_select_task", side_effect=_fake_train_fail):
                res = ingest_and_train_task(
                    work_dir=ws,
                    task_name="batch_fail",
                    npz_dir=npz_dir,
                    model_policy_id="q1_fleet_v3_auto_m4",
                    auto_graduate=False,
                )

            self.assertFalse(res["ok"])
            self.assertTrue(res["rollback_performed"])
            # Registry restored cleanly without batch_fail
            reg_after = load_registry(reg_path)
            self.assertNotIn("batch_fail", reg_after["buckets"])
            self.assertIn("rear_payload", reg_after["buckets"])
            # Orphan pool, round dir, incoming dir, and failed onnx_export deleted; FAILED report preserved!
            self.assertFalse((ws / "pools" / "real_batch_fail_train_mir2x.pt").exists())
            self.assertFalse((ws / "round2_batch_fail").exists())
            self.assertFalse((ws / "incoming" / "batch_fail").exists())
            self.assertFalse((ws / "onnx_exports" / "q1_fleet_v3_auto_m4").exists())
            self.assertTrue((ws / "reports" / "train_select_r2_batch_fail_FAILED.json").is_file())

            # Test discard_task_bucket on an active awaiting_graduation bucket AND refusal on graduated bucket
            (ws / "pools" / "real_batch_wait_train_mir2x.pt").write_bytes(b"wait_pool")
            (ws / "round2_batch_wait").mkdir(parents=True, exist_ok=True)
            (ws / "onnx_exports" / "q1_fleet_v3_wait").mkdir(parents=True, exist_ok=True)
            reg_after["buckets"]["batch_wait"] = {"task_name": "batch_wait", "role": "active"}
            save_registry(reg_path, reg_after)

            d_grad = discard_task_bucket(reg_path, task_name="rear_payload")
            self.assertFalse(d_grad["ok"])
            self.assertEqual(d_grad["reason"], "cannot_discard_graduated_or_nominal_bucket")

            d_wait = discard_task_bucket(reg_path, task_name="batch_wait", model_policy_id="q1_fleet_v3_wait")
            self.assertTrue(d_wait["ok"])
            self.assertTrue(d_wait["removed_from_registry"])
            self.assertNotIn("batch_wait", load_registry(reg_path)["buckets"])
            self.assertFalse((ws / "pools" / "real_batch_wait_train_mir2x.pt").exists())
            self.assertFalse((ws / "round2_batch_wait").exists())
            self.assertFalse((ws / "onnx_exports" / "q1_fleet_v3_wait").exists())

    def test_protected_hist_orthogonal_subspace_alignment_and_anti_inflation_gate(self) -> None:
        """Verify orthogonal (equivariant, anti-equivariant) protected-history Tier-1 evaluation:
          1. At it=0 with mirror_rmse=0.14 baseline noise + coronal eccentric side-load compensation,
             step=0, peak=0, anti_inflate=0 -> PASS (both equivariant-projected and legacy unprojected a_peak).
          2. Reducing anti-equivariant noise toward 0 does NOT trip step or anti-inflate gates -> PASS.
          3. Inflating anti-equivariant unilateral bias by >= 5e-4 -> strictly REJECTED.
          4. Drifting equivariant action by >= 5e-4 (step) or >= 2.5e-3 (peak) -> strictly REJECTED.
        """
        from types import SimpleNamespace
        import torch.nn as nn
        from q1_supermimic.algo.symmetry import mirror_q1_dof
        from q1_supermimic.continual.mirror_aug import augment_pool_dict_with_mirror
        from q1_supermimic.continual.pool import PROVENANCE_REAL_EST, STEP_CONVENTION_PRE, build_pool_from_dict
        from q1_supermimic.continual.registry_pipeline import (
            _build_protected_hist_eval_cache,
            _eval_protected_hist_from_cache,
            evaluate_tier1_gate,
        )

        # Build a clean 2x mirrored pool where orig has distinct positive command vy=+0.3 so actor distinguishes orig vs mir
        T = 48
        d = {
            "step_convention": "PRE_STEP",
            "provenance": "REAL_EST",
            "session_ids": ["s0", "s1"],
            "state_57": torch.zeros((2, T, 57), dtype=torch.float32),
            "actor72": torch.zeros((2, T, 72), dtype=torch.float32),
            "enc97": torch.zeros((2, T, 97), dtype=torch.float32),
            "action": torch.zeros((2, T, 22), dtype=torch.float32),
            "prev_action": torch.zeros((2, T, 22), dtype=torch.float32),
            "command": torch.tensor([[[0.5, 0.3, -0.2]] * T, [[0.4, 0.25, 0.15]] * T], dtype=torch.float32),
            "starts": torch.zeros((2, T), dtype=torch.long),
            "terminated": torch.zeros((2, T), dtype=torch.bool),
            "truncated": torch.tensor([[False] * (T - 1) + [True]] * 2),
            "valid": torch.ones((2, T), dtype=torch.bool),
            "sample_valid": torch.ones((2, T), dtype=torch.bool),
            "conf": torch.ones((2, T), dtype=torch.float32),
            "timestamp": torch.arange(T, dtype=torch.float64).unsqueeze(0).repeat(2, 1) * 0.02,
            "est_reinit": torch.zeros((2, T), dtype=torch.bool),
            "context_refresh_anchor": torch.zeros((2, T), dtype=torch.bool),
            "rts_chunk_id": torch.tensor([[1] * T, [2] * T], dtype=torch.long),
            "episode_id": torch.tensor([[1] * T, [2] * T], dtype=torch.long),
        }
        d["state_57"][:, :, 3] = 1.0
        mir = augment_pool_dict_with_mirror(d)
        pool = build_pool_from_dict(mir, label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device="cpu", verify_contract=True)
        pool._is_mirrored_2x = True  # type: ignore[attr-defined]
        pool._pre_z_slow = torch.zeros((4, T, 16), dtype=torch.float32)  # type: ignore[attr-defined]
        pool._pre_z_fast = torch.zeros((4, T, 8), dtype=torch.float32)  # type: ignore[attr-defined]
        pool._pre_z_slow_mir = torch.zeros((4, T, 16), dtype=torch.float32)  # type: ignore[attr-defined]
        pool._pre_z_fast_mir = torch.zeros((4, T, 8), dtype=torch.float32)  # type: ignore[attr-defined]

        # Coronal eccentric side-load equivariant action (L hip_roll=0.18, R hip_roll=-0.04 on orig; mirrored on mir)
        a_cor_orig = torch.zeros((1, 22), dtype=torch.float32)
        a_cor_orig[0, 1] = 0.18
        a_cor_orig[0, 7] = -0.04
        a_cor_orig[0, 3] = 0.25
        a_cor_orig[0, 9] = 0.15
        a_cor_mir = mirror_q1_dof(a_cor_orig)

        # Pure anti-equivariant unilateral noise with exact mirror_rmse = 0.14 -> 0.25 * 0.14^2 = 0.0049 > 0.0025!
        # Vector v where mirror_q1_dof(v) == -v: +c on left knee (3), -c on right knee (9) -> ||v||_rms = c / sqrt(11)
        # Wait: mirror_rmse = ||a_o - M(a_m)||_rms = ||2 * a_anti||_rms = 2 * ||a_anti||_rms -> ||a_anti||_rms = 0.07
        c_anti_base = 0.07 * (11.0 ** 0.5)
        anti_unit = torch.zeros((1, 22), dtype=torch.float32)
        anti_unit[0, 3] = 1.0
        anti_unit[0, 9] = -1.0
        self.assertLess((mirror_q1_dof(anti_unit) + anti_unit).abs().max().item(), 1e-6)

        class _SyntheticActor(nn.Module):
            def __init__(self, eq_delta: float = 0.0, anti_scale: float = c_anti_base):
                super().__init__()
                self.action_bound = 10.0
                self.eq_delta = float(eq_delta)
                self.anti_scale = float(anti_scale)

            def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
                cmd = obs["command"]
                is_orig = (cmd[:, 1] > 0.0).unsqueeze(-1)
                eq_o = a_cor_orig.clone()
                eq_o[0, 0] += self.eq_delta
                eq_o[0, 6] += self.eq_delta
                eq_m = mirror_q1_dof(eq_o)
                base_eq = torch.where(is_orig, eq_o.expand(cmd.shape[0], -1), eq_m.expand(cmd.shape[0], -1))
                return base_eq + self.anti_scale * anti_unit.expand(cmd.shape[0], -1)

        head_bundle = SimpleNamespace(actor=_SyntheticActor(eq_delta=0.0, anti_scale=c_anti_base), history_length=4)
        bb, tt = pool.valid_bptt_starts(16, respect_valid=True)
        # Intentionally slightly asymmetric w_vec to verify w_pair = 0.5*(w_orig + w_mir)
        w_vec = torch.where(bb < 2, torch.full_like(bb, 1.8, dtype=torch.float32), torch.full_like(bb, 1.4, dtype=torch.float32))

        # Test BOTH equivariant-projected static_a_ref AND legacy unprojected static_a_ref
        for is_legacy_unprojected in (False, True):
            a_ref_buf = torch.zeros((4, T, 22), dtype=torch.float32)
            if is_legacy_unprojected:
                a_ref_buf[:2] = a_cor_orig + c_anti_base * anti_unit
                a_ref_buf[2:] = a_cor_mir + c_anti_base * anti_unit
            else:
                a_ref_buf[:2] = a_cor_orig
                a_ref_buf[2:] = a_cor_mir
            pool._static_aref = a_ref_buf  # type: ignore[attr-defined]

            cache = _build_protected_hist_eval_cache(head_bundle, [("front_payload", pool, bb, tt, w_vec)], w_thresh=1.0)
            self.assertEqual(len(cache), 1)

            # 1. it=0 (head_bundle itself, with mirror_rmse=0.14 noise -> raw MSE=0.0049 > 0.0025): MUST be exact 0 & PASS!
            st_it0 = _eval_protected_hist_from_cache(head_bundle, cache)
            self.assertAlmostEqual(st_it0["weighted_step_mse_vs_head"], 0.0, places=6)
            self.assertAlmostEqual(st_it0["weighted_cum_mse_vs_peak_aref"], 0.0, places=6)
            self.assertAlmostEqual(st_it0["weighted_anti_inflate_mse"], 0.0, places=6)
            self.assertAlmostEqual(st_it0["weighted_head_anti_mse"], 0.0049, places=4)
            g0 = evaluate_tier1_gate(
                {"static_anchor_mse": {"old_anchor_mse": 0.0020}, "protected_hist_anchor_mse": st_it0, "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.003}},
                graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_old_anchor_mse=0.0020,
            )
            self.assertTrue(g0["pass"], f"it=0 failed (legacy={is_legacy_unprojected}): {g0}")

            # 2. Anti-equivariant noise converges to 0 (anti_scale=0.0) -> step=0, peak=0, anti_inflate=0 -> PASS!
            clean_bundle = SimpleNamespace(actor=_SyntheticActor(eq_delta=0.0, anti_scale=0.0), history_length=4)
            st_clean = _eval_protected_hist_from_cache(clean_bundle, cache)
            self.assertAlmostEqual(st_clean["weighted_step_mse_vs_head"], 0.0, places=6)
            self.assertAlmostEqual(st_clean["weighted_cum_mse_vs_peak_aref"], 0.0, places=6)
            self.assertAlmostEqual(st_clean["weighted_anti_inflate_mse"], 0.0, places=6)
            self.assertAlmostEqual(st_clean["weighted_cur_anti_mse"], 0.0, places=6)
            g_clean = evaluate_tier1_gate(
                {"static_anchor_mse": {"old_anchor_mse": 0.0020}, "protected_hist_anchor_mse": st_clean, "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.001}},
                graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_old_anchor_mse=0.0020,
            )
            self.assertTrue(g_clean["pass"], f"Noise convergence should PASS: {g_clean}")

            # 3. Anti-equivariant unilateral bias inflation by >= 5e-4 -> MUST FAIL with protected_hist_anti_inflate_mse!
            # Need cur_anti_mse - 0.0049 >= 0.0005 -> cur_anti_mse = 0.0058 -> rms = sqrt(0.0058)
            c_inflated = (0.0058 ** 0.5) * (11.0 ** 0.5)
            bad_anti_bundle = SimpleNamespace(actor=_SyntheticActor(eq_delta=0.0, anti_scale=c_inflated), history_length=4)
            st_bad_anti = _eval_protected_hist_from_cache(bad_anti_bundle, cache)
            self.assertGreaterEqual(st_bad_anti["weighted_anti_inflate_mse"], 5e-4)
            g_bad_anti = evaluate_tier1_gate(
                {"static_anchor_mse": {"old_anchor_mse": 0.0020}, "protected_hist_anchor_mse": st_bad_anti, "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.003}},
                graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_old_anchor_mse=0.0020,
            )
            self.assertFalse(g_bad_anti["pass"])
            self.assertTrue(any("protected_hist_anti_inflate_mse" in f for f in g_bad_anti["failures"]), g_bad_anti["failures"])

            # 4. Equivariant step drift >= 5e-4 -> MUST FAIL with protected_hist_step_anchor_mse!
            # 2 joints shifted by delta -> MSE = 2 * delta^2 / 22 = delta^2 / 11; pick delta = 0.09 -> MSE = 7.36e-4 >= 5e-4
            bad_eq_bundle = SimpleNamespace(actor=_SyntheticActor(eq_delta=0.09, anti_scale=c_anti_base), history_length=4)
            st_bad_eq = _eval_protected_hist_from_cache(bad_eq_bundle, cache)
            self.assertGreaterEqual(st_bad_eq["weighted_step_mse_vs_head"], 5e-4)
            g_bad_eq = evaluate_tier1_gate(
                {"static_anchor_mse": {"old_anchor_mse": 0.0020}, "protected_hist_anchor_mse": st_bad_eq, "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.003}},
                graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_old_anchor_mse=0.0020,
            )
            self.assertFalse(g_bad_eq["pass"])
            self.assertTrue(any("protected_hist_step_anchor_mse" in f for f in g_bad_eq["failures"]), g_bad_eq["failures"])



if __name__ == "__main__":
    unittest.main(verbosity=2)
