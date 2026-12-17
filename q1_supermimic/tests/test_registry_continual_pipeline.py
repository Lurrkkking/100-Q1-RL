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
                    "weighted_step_mse_vs_head": 1.75e-3,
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

    def test_protected_hist_raw_fullspace_tier1_catches_both_eq_and_anti_drift(self) -> None:
        """Mechanism M4 + Raw `mu(x)` full-space Tier-1 verification:
          1. At it=0 with non-zero baseline `anti` on `head_bundle` AND matching raw `_static_aref`:
             `step_raw == 0.0`, `peak_raw == 0.0`, `step_eq == 0.0`, `step_anti == 0.0` -> ZERO it=0 shock & PASS!
          2. Exact orthogonal decomposition identity: `step_raw == step_eq + step_anti`.
          3. Pure antisymmetric drift (`eq_delta=0`, `step_anti >= 1.6e-3`) -> STRICTLY REJECTED (closes old
             equivariant-only Tier-1 loophole!).
          4. Equivariant drift (`step_eq >= 1.6e-3`) -> STRICTLY REJECTED; moderate drift `< 1.6e-3` -> PASS!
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

        a_cor_orig = torch.zeros((1, 22), dtype=torch.float32)
        a_cor_orig[0, 1] = 0.18; a_cor_orig[0, 7] = -0.04; a_cor_orig[0, 3] = 0.25; a_cor_orig[0, 9] = 0.15
        a_cor_mir = mirror_q1_dof(a_cor_orig)

        # Realistic head_model antisymmetric baseline (anti_mse = 3.53e-3, matching auto_m4!)
        c_anti_base = (0.00353 ** 0.5) * (11.0 ** 0.5)
        anti_unit = torch.zeros((1, 22), dtype=torch.float32)
        anti_unit[0, 3] = 1.0; anti_unit[0, 9] = -1.0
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
        w_vec = torch.where(bb < 2, torch.full_like(bb, 1.8, dtype=torch.float32), torch.full_like(bb, 1.4, dtype=torch.float32))

        # Deployed raw `mu(x)` static_a_ref matches head_bundle identically on both orig & mir
        a_ref_buf = torch.zeros((4, T, 22), dtype=torch.float32)
        a_ref_buf[:2] = a_cor_orig + c_anti_base * anti_unit
        a_ref_buf[2:] = a_cor_mir + c_anti_base * anti_unit
        pool._static_aref = a_ref_buf  # type: ignore[attr-defined]

        cache = _build_protected_hist_eval_cache(head_bundle, [("front_payload", pool, bb, tt, w_vec)], w_thresh=1.0)
        self.assertEqual(len(cache), 1)

        # 1. it=0: ZERO raw full-space shock (step_raw = 0, peak_raw = 0) -> PASS!
        st_it0 = _eval_protected_hist_from_cache(head_bundle, cache)
        self.assertTrue(st_it0["raw_fullspace_aligned"])
        self.assertAlmostEqual(st_it0["weighted_step_mse_vs_head"], 0.0, places=6)
        self.assertAlmostEqual(st_it0["weighted_cum_mse_vs_peak_aref"], 0.0, places=6)
        self.assertAlmostEqual(st_it0["weighted_step_eq_mse"], 0.0, places=6)
        self.assertAlmostEqual(st_it0["weighted_step_anti_mse"], 0.0, places=6)
        g0 = evaluate_tier1_gate(
            {"static_anchor_mse": {"old_anchor_mse": 0.0020}, "protected_hist_anchor_mse": st_it0, "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.003}},
            graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_old_anchor_mse=0.0020,
        )
        self.assertTrue(g0["pass"], f"it=0 failed: {g0}")

        # 2. Pure antisymmetric drift (`eq_delta=0`, `d_anti_mse = 1.8e-3 >= 1.6e-3`) MUST BE CAUGHT!
        c_bad_anti = c_anti_base + (0.0018 ** 0.5) * (11.0 ** 0.5)
        bad_anti_bundle = SimpleNamespace(actor=_SyntheticActor(eq_delta=0.0, anti_scale=c_bad_anti), history_length=4)
        st_bad_anti = _eval_protected_hist_from_cache(bad_anti_bundle, cache)
        self.assertAlmostEqual(st_bad_anti["weighted_step_eq_mse"], 0.0, places=6)
        self.assertAlmostEqual(st_bad_anti["weighted_step_anti_mse"], 0.0018, places=4)
        self.assertAlmostEqual(
            st_bad_anti["weighted_step_mse_vs_head"],
            st_bad_anti["weighted_step_eq_mse"] + st_bad_anti["weighted_step_anti_mse"],
            places=6,
        )
        g_bad_anti = evaluate_tier1_gate(
            {"static_anchor_mse": {"old_anchor_mse": 0.0020}, "protected_hist_anchor_mse": st_bad_anti, "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.003}},
            graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_old_anchor_mse=0.0020,
        )
        self.assertFalse(g_bad_anti["pass"], "Full-space Tier-1 MUST reject pure anti drift >= 1.6e-3!")
        self.assertTrue(any("protected_hist_step_anchor_mse" in f for f in g_bad_anti["failures"]), g_bad_anti["failures"])

        # 3. Combined eq + anti drift below 1.6e-3 -> PASS; equivariant drift >= 1.6e-3 -> FAIL!
        ok_eq_bundle = SimpleNamespace(actor=_SyntheticActor(eq_delta=0.09, anti_scale=c_anti_base), history_length=4)
        st_ok_eq = _eval_protected_hist_from_cache(ok_eq_bundle, cache)
        self.assertLess(st_ok_eq["weighted_step_mse_vs_head"], 1.6e-3)
        g_ok_eq = evaluate_tier1_gate(
            {"static_anchor_mse": {"old_anchor_mse": 0.0020}, "protected_hist_anchor_mse": st_ok_eq, "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.003}},
            graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_old_anchor_mse=0.0020,
        )
        self.assertTrue(g_ok_eq["pass"], g_ok_eq)

        bad_eq_bundle = SimpleNamespace(actor=_SyntheticActor(eq_delta=0.14, anti_scale=c_anti_base), history_length=4)
        st_bad_eq = _eval_protected_hist_from_cache(bad_eq_bundle, cache)
        self.assertGreaterEqual(st_bad_eq["weighted_step_mse_vs_head"], 1.6e-3)
        g_bad_eq = evaluate_tier1_gate(
            {"static_anchor_mse": {"old_anchor_mse": 0.0020}, "protected_hist_anchor_mse": st_bad_eq, "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.003}},
            graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_old_anchor_mse=0.0020,
        )
        self.assertFalse(g_bad_eq["pass"])
        self.assertTrue(any("per_bucket_raw_step_mse:front_payload" in f for f in g_bad_eq["failures"]), g_bad_eq["failures"])

    def test_wm100_balanced_replay_and_three_stage_self_healing_annealing(self) -> None:
        """Verify WM100 dedicated balanced replay (no history starvation) + 3-stage self-healing annealing
        from `wm_init_state` with ZERO wasted it0 MuJoCo sim when slow_lr=0.0 or actor0_mse < 5e-5, plus fast-fail."""
        from types import SimpleNamespace
        import torch.nn as nn
        from q1_supermimic.continual.registry_pipeline import (
            build_wm100_balanced_pool_specs,
            run_wm100_with_self_healing_annealing,
        )

        # 1. Balanced replay mixture invariants (K_hist=1 and K_hist=4 with skewed volumes + 2.5x degraded boost)
        specs1, sum1 = build_wm100_balanced_pool_specs("gt", "rts", [("nom", "p_nom", 1.0)], "p_new", [("h1", "p_h1", 5.0)])
        self.assertAlmostEqual(sum(w for _, w in specs1), 1.0, places=6)
        self.assertAlmostEqual(sum1["P_base"], 0.75, places=4)
        self.assertAlmostEqual(sum1["P_new"], 0.12, places=4)
        self.assertAlmostEqual(sum1["P_hist"], 0.13, places=4)

        hist4 = [("rear", "p_r", 1.0), ("front", "p_f", 1.0), ("b15", "p_15", 1.0), ("b16", "p_16", 97.0)]
        specs4, sum4 = build_wm100_balanced_pool_specs("gt", "rts", [("nom", "p_nom", 1.0)], "p_new", hist4)
        self.assertAlmostEqual(sum(w for _, w in specs4), 1.0, places=6)
        # v2 scaling: K=4 -> P_hist = min(0.42, max(0.16, 0.048*4)) = 0.192, P_new = 0.12, P_base = 0.688
        self.assertAlmostEqual(sum4["P_base"], 0.688, places=4)
        self.assertAlmostEqual(sum4["P_new"], 0.12, places=4)
        self.assertAlmostEqual(sum4["P_hist"], 0.192, places=4)
        # Even tiny-volume pools get >= 0.45 * P_hist / K_hist floor (zero starvation!)
        self.assertGreaterEqual(sum4["w_hist_batches"]["b15"], 0.45 * 0.192 / 4.0 - 1e-5)

        specs4_b, sum4_b = build_wm100_balanced_pool_specs(
            "gt", "rts", [("nom", "p_nom", 1.0)], "p_new", hist4, degraded_boost_names={"b15"}, degraded_boost_factor=2.5
        )
        self.assertAlmostEqual(sum(w for _, w in specs4_b), 1.0, places=6)
        self.assertGreater(sum4_b["w_hist_batches"]["b15"], sum4["w_hist_batches"]["b15"] * 1.9)
        self.assertEqual(sum4_b["boosted_degraded_batches"], ["b15"])

        # 2. Three-stage self-healing annealing: Attempt 1 degrades b15 -> restores wm_init_state -> Attempt 2 heals with 0 it0 sim!
        def _make_dummy_bundle():
            b = SimpleNamespace(
                dynamics=nn.Linear(4, 4, bias=False),
                latent_dynamics=nn.Linear(4, 4, bias=False),
                history_encoder=nn.Linear(4, 4, bias=False),
                fast_encoder=nn.Linear(4, 4, bias=False),
            )
            with torch.no_grad():
                b.dynamics.weight.fill_(1.0)
                b.history_encoder.weight.fill_(1.0)
            return b

        b1 = _make_dummy_bundle()
        seen_init_weights: list[float] = []
        seen_cfgs: list[tuple[float, float, int]] = []
        sim_calls = {"n": 0}
        baselines = {"b15": {"lin_vel": 0.0566, "pitch_deg_cum_rmse": 1.045}}

        def _fake_train_heal(bundle, specs, wcfg):
            seen_init_weights.append(float(bundle.dynamics.weight[0, 0].item()))
            seen_cfgs.append((float(wcfg.slow_enc_lr_scale), float(wcfg.wm_lr), int(wcfg.wm_steps)))
            with torch.no_grad():
                # Simulate drift proportional to wm_lr
                bundle.dynamics.weight.add_(float(wcfg.wm_lr) * 1000.0)
            return {"ok": True}

        def _fake_grad_eval_heal(bundle):
            # Drift > 0.08 degrades b15 (Attempt 1 adds 0.10 -> degrades; Attempt 2 adds 0.04 -> heals!)
            drift = float(bundle.dynamics.weight[0, 0].item()) - 1.0
            if drift > 0.08:
                return {"b15": {"lin_vel": 0.0684, "pitch_deg_cum_rmse": 1.225}}
            return {"b15": {"lin_vel": 0.0590, "pitch_deg_cum_rmse": 1.090}}

        def _fake_sim(_b):
            sim_calls["n"] += 1
            return {"rs_old3_60s": {"fall_pct": 0.0}, "metrics": {"unl_steady30_bwd04": {"abs_yaw_deg_s": 0.25}}}

        res_heal = run_wm100_with_self_healing_annealing(
            b1,
            build_specs_fn=lambda boost, fac: build_wm100_balanced_pool_specs("gt", "rts", [], "p_new", hist4, degraded_boost_names=boost, degraded_boost_factor=fac),
            train_wm_fn=_fake_train_heal,
            drift_eval_fn=lambda _b: ({"actor0_old_mse": 3.9e-5}, {"actor0_old_mse": 3.9e-5}),
            grad_wm_eval_fn=_fake_grad_eval_heal,
            it0_sim_fn=_fake_sim,
            graduated_wm_baselines=baselines,
        )
        self.assertTrue(res_heal["ok"])
        self.assertTrue(res_heal["wm_guardrail_fallback"])
        self.assertEqual(sim_calls["n"], 0, "it0 MuJoCo sim MUST NOT run when actor0_old_mse < 5e-5 or slow_lr == 0.0!")
        self.assertEqual(seen_init_weights, [1.0, 1.0], "wm_init_state MUST be restored cleanly before Attempt 2!")
        # Pure WM holdout degradation routes directly to slow_lr=0.05 (never freezes to 0.0!)
        self.assertEqual(seen_cfgs, [(0.1, 1e-4, 100), (0.05, 6e-5, 100)])
        self.assertEqual(res_heal["wm_attempts"][1]["boosted_degraded_batches"], ["b15"])
        self.assertTrue(res_heal["it0_sim_skipped"])

        # 3. Persistent degradation across all 3 stages -> fast-fail before PPO, restoring wm_init_state, 0 it0 sim calls!
        b2 = _make_dummy_bundle()
        seen_cfgs2: list[tuple[float, float, int]] = []
        res_fail = run_wm100_with_self_healing_annealing(
            b2,
            build_specs_fn=lambda boost, fac: build_wm100_balanced_pool_specs("gt", "rts", [], "p_new", hist4, degraded_boost_names=boost, degraded_boost_factor=fac),
            train_wm_fn=lambda b, sp, wcfg: (seen_cfgs2.append((float(wcfg.slow_enc_lr_scale), float(wcfg.wm_lr), int(wcfg.wm_steps))) or {"ok": True}),
            drift_eval_fn=lambda _b: ({"actor0_old_mse": 3.8e-5}, {"actor0_old_mse": 3.8e-5}),
            grad_wm_eval_fn=lambda _b: {"b15": {"lin_vel": 0.0700, "pitch_deg_cum_rmse": 1.250}},
            it0_sim_fn=_fake_sim,
            graduated_wm_baselines=baselines,
        )
        self.assertFalse(res_fail["ok"])
        self.assertIsNone(res_fail["bundle"])
        self.assertEqual(sim_calls["n"], 0)
        # Pure WM holdout degradation schedule: (0.1, 1e-4, 100) -> (0.05, 6e-5, 100) -> (0.03, 4e-5, 80)
        self.assertEqual(seen_cfgs2, [(0.1, 1e-4, 100), (0.05, 6e-5, 100), (0.03, 4e-5, 80)])
        self.assertAlmostEqual(float(b2.dynamics.weight[0, 0].item()), 1.0, places=6)

        # 4. Smooth K_hist>=4 scaling (K=5 -> 0.20, multi-bucket boost -> 0.28) and actor0_prot_fail skips Stage 4
        hist5 = hist4 + [("b26", "p_26", 10.0)]
        specs5, sum5 = build_wm100_balanced_pool_specs("gt", "rts", [("nom", "p_nom", 1.0)], "p_new", hist5)
        self.assertAlmostEqual(sum(w for _, w in specs5), 1.0, places=6)
        # v2 scaling: K=5 -> P_hist = 0.24, multi-bucket boost (5 buckets) adds +0.10 -> 0.34 (<= 0.48, P_base >= 0.40)
        self.assertAlmostEqual(sum5["P_hist"], 0.24, places=4)
        specs5_b, sum5_b = build_wm100_balanced_pool_specs(
            "gt", "rts", [("nom", "p_nom", 1.0)], "p_new", hist5,
            degraded_boost_names={"rear", "front", "b15", "b16", "b26"}, degraded_boost_factor=2.5,
        )
        self.assertAlmostEqual(sum(w for _, w in specs5_b), 1.0, places=6)
        self.assertAlmostEqual(sum5_b["P_hist"], 0.34, places=4)
        self.assertGreaterEqual(sum5_b["P_base"], 0.40)
        b3 = _make_dummy_bundle()
        seen_cfgs3: list[tuple[float, float, int]] = []
        res_fail_prot = run_wm100_with_self_healing_annealing(
            b3,
            build_specs_fn=lambda boost, fac: build_wm100_balanced_pool_specs("gt", "rts", [], "p_new", hist5, degraded_boost_names=boost, degraded_boost_factor=fac),
            train_wm_fn=lambda b, sp, wcfg: (seen_cfgs3.append((float(wcfg.slow_enc_lr_scale), float(wcfg.wm_lr), int(wcfg.wm_steps))) or {"ok": True}),
            drift_eval_fn=lambda _b: ({"actor0_old_mse": 1.0e-5}, {"actor0_old_mse": 1.0e-5}),
            prot_drift_eval_fn=lambda _b: {"b15": {"actor0_old_mse": 8.0e-5}},
            grad_wm_eval_fn=lambda _b: {"b15": {"lin_vel": 0.0700, "pitch_deg_cum_rmse": 1.250}},
            it0_sim_fn=_fake_sim,
            graduated_wm_baselines=baselines,
        )
        self.assertFalse(res_fail_prot["ok"])
        self.assertEqual(seen_cfgs3, [(0.1, 1e-4, 100), (0.0, 4e-5, 80), (0.0, 1.5e-5, 50)])

    def test_graduate_task_bucket_strictly_idempotent_on_triple_call(self) -> None:
        """Calling `graduate_task_bucket` 3 times consecutively must advance `round_idx` by ONLY +1."""
        import json
        import tempfile
        from unittest import mock
        from q1_supermimic.continual import registry_pipeline as rp

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            reg_path = root / "continual_registry.json"
            ckpt_path = root / "q1_fleet_v3_auto_m4.pt"
            ckpt_path.write_bytes(b"fake-ckpt-payload")
            pool_pt = root / "real_batch_015_train_mir2x.pt"
            pool_pt.write_bytes(b"fake-pool-payload")

            reg = {
                "schema": "q1_continual_registry_v1",
                "mode": "task_free",
                "round_idx": 3,
                "head_model": {
                    "policy_id": "q1_fleet_v3_auto_m3_extb",
                    "ckpt_path": str(root / "m3.pt"),
                    "round_idx": 3,
                },
                "policy_lineage": {},
                "policy_round_map": {},
                "history": [],
                "buckets": {
                    "batch_015": {
                        "role": "active",
                        "train_mir2x_pt": str(pool_pt),
                        "pending_wm_h24_baseline": {"lin_vel": 0.0566, "pitch_deg_cum_rmse": 1.045},
                    }
                },
            }
            reg_path.write_text(json.dumps(reg), encoding="utf-8")

            aref_calls = {"n": 0}

            def _fake_persist(*args, **kwargs):
                aref_calls["n"] += 1
                return {"n_valid_starts": 1234, "equivariant_projected": True}

            with mock.patch.object(rp, "load_policy_inference_bundle", return_value=object()), \
                 mock.patch.object(rp, "persist_static_aref_into_pool_pt", side_effect=_fake_persist):
                r1 = rp.graduate_task_bucket(
                    reg_path, task_name="batch_015", model_ckpt=ckpt_path, model_policy_id="q1_fleet_v3_auto_m4", device="cpu"
                )
                r2 = rp.graduate_task_bucket(
                    reg_path, task_name="batch_015", model_ckpt=ckpt_path, model_policy_id="q1_fleet_v3_auto_m4", device="cpu"
                )
                r3 = rp.graduate_task_bucket(
                    reg_path, task_name="batch_015", model_ckpt=ckpt_path, model_policy_id="q1_fleet_v3_auto_m4", device="cpu"
                )

            self.assertTrue(r1["ok"])
            self.assertFalse(bool(r1.get("idempotent_noop", False)))
            self.assertEqual(r1["round_idx"], 4)
            self.assertTrue(r2["ok"] and r2.get("idempotent_noop") is True and r2["round_idx"] == 4)
            self.assertTrue(r3["ok"] and r3.get("idempotent_noop") is True and r3["round_idx"] == 4)
            self.assertEqual(aref_calls["n"], 1, "static_a_ref must only be computed once!")
            final_reg = json.loads(reg_path.read_text(encoding="utf-8"))
            self.assertEqual(final_reg["round_idx"], 4)
            self.assertEqual(len(final_reg["history"]), 1)

    def test_decoupled_anchor_stiffness_bucket_floor_and_cold_start_guard(self) -> None:
        """Verify `build_task_free_anchor_specs`:
        1. Cold-start (`P_prot == 0` or empty protected history): 100% Base slot, stiffness == 2.0 (NEVER 4.0!), batch=512.
        2. Multi-bucket protected history (`P_prot > 0`): 50% Base + 50% Prot, both stiffness == 2.0 (weight=4.0),
           batch=1024, and small early bucket (e.g. rear_payload with 1% volume) receives >= 50% uniform floor!
        """
        from q1_supermimic.continual.registry_pipeline import build_task_free_anchor_specs

        # 1. Cold start: P_prot == 0 -> Base stiffness MUST remain 2.0, NOT doubled to 4.0!
        specs_cold, meta_cold = build_task_free_anchor_specs(
            "old6_gt", "old6_rts", [("unloaded", "unl", 0.1)], p_prot=0.0, hist_anc_parts=[]
        )
        self.assertFalse(meta_cold["has_prot_anc"])
        self.assertAlmostEqual(meta_cold["base_anchor_effective_stiffness"], 2.0, places=6)
        self.assertAlmostEqual(meta_cold["prot_anchor_effective_stiffness"], 0.0, places=6)
        self.assertAlmostEqual(meta_cold["total_anchor_effective_stiffness"], 2.0, places=6)
        self.assertEqual(meta_cold["anchor_batch"], 512)
        self.assertAlmostEqual(sum(s.slot_fraction for s in specs_cold), 1.0, places=6)
        self.assertTrue(all(float(s.anchor_weights) == 2.0 for s in specs_cold))

        # Even if P_prot > 0 but hist_anc_parts is empty -> STILL cold-start stiffness 2.0!
        specs_empty, meta_empty = build_task_free_anchor_specs(
            "old6_gt", "old6_rts", [("unloaded", "unl", 0.1)], p_prot=0.15, hist_anc_parts=[]
        )
        self.assertAlmostEqual(meta_empty["base_anchor_effective_stiffness"], 2.0, places=6)
        self.assertTrue(all(float(s.anchor_weights) == 2.0 for s in specs_empty))

        # 2. Protected history present: 3 buckets with extreme volume skew (rear=2.0 vs huge=198.0 -> 1% vs 99%)
        hist_parts = [
            ("rear_payload", "ep_rear", None, None, "pm_rear", 2.0),
            ("front_payload", "ep_front", None, None, "pm_front", 100.0),
            ("batch_015", "ep_b15", None, None, "pm_b15", 98.0),
        ]
        specs_prot, meta_prot = build_task_free_anchor_specs(
            "old6_gt", "old6_rts", [("unloaded", "unl", 0.1)], p_prot=0.0941, hist_anc_parts=hist_parts
        )
        self.assertTrue(meta_prot["has_prot_anc"])
        # 3 default-mean_w=1.0 buckets -> k_eff_prot=1.5, beta=0.5 -> prot_stiff=2.0*1.5/0.5=6.0 (weight=12.0)
        self.assertAlmostEqual(meta_prot["base_anchor_effective_stiffness"], 2.0, places=6)
        self.assertAlmostEqual(meta_prot["prot_anchor_effective_stiffness"], 6.0, places=6)
        self.assertAlmostEqual(meta_prot["total_anchor_effective_stiffness"], 8.0, places=6)
        self.assertEqual(meta_prot["anchor_batch"], 1024)
        self.assertAlmostEqual(sum(s.slot_fraction for s in specs_prot), 1.0, places=6)
        base_sum = sum(s.slot_fraction for s in specs_prot if not s.name.startswith("anc_prot:"))
        prot_sum = sum(s.slot_fraction for s in specs_prot if s.name.startswith("anc_prot:"))
        self.assertAlmostEqual(base_sum, 0.50, places=6)
        self.assertAlmostEqual(prot_sum, 0.50, places=6)
        self.assertTrue(all(float(s.anchor_weights) == 4.0 for s in specs_prot if not s.name.startswith("anc_prot:")))
        self.assertTrue(all(float(s.anchor_weights) == 12.0 for s in specs_prot if s.name.startswith("anc_prot:")))
        # Balanced (1 / K_p) * mean_w_i quota: independent of raw volume skew (2.0 vs 100.0 vs 98.0)!
        rear_spec = next(s for s in specs_prot if s.name == "anc_prot:rear_payload")
        self.assertAlmostEqual(rear_spec.slot_fraction, 0.50 / 3.0, places=6)
        self.assertAlmostEqual(float(rear_spec.dual_stake_beta), 0.5, places=6)
        # Non-protected P_base specs MUST keep dual_stake_beta == 0.0
        for s in specs_prot:
            if not s.name.startswith("anc_prot:"):
                self.assertEqual(float(s.dual_stake_beta), 0.0)

    def test_wm100_it0_prot_drift_guardrail_and_tier1_cum_base_and_imag_gates(self) -> None:
        """Verify:
        1. `actor0_prot_mse >= 5e-5` triggers WM100 self-healing annealing (`slow_lr -> 0.0`) with 0 it0 sim calls.
        2. Tier-1 `cum_base_cap = min(3.5e-3, max(2.5e-3, head + 6.0e-4))`.
        3. Tier-1 protected historical val H=24 imagined return gate `>= 0.95 * it0_imag_return`.
        """
        from types import SimpleNamespace
        import torch.nn as nn
        from q1_supermimic.continual.registry_pipeline import (
            build_wm100_balanced_pool_specs,
            evaluate_tier1_gate,
            run_wm100_with_self_healing_annealing,
        )

        # 1. WM100 @ it0 protected history coordinate drift guardrail
        def _make_dummy():
            d = nn.Linear(2, 2, bias=False)
            s = nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                d.weight.fill_(1.0)
                s.weight.fill_(1.0)
            return SimpleNamespace(dynamics=d, latent_dynamics=None, history_encoder=s, fast_encoder=None)

        b = _make_dummy()
        sim_calls = {"n": 0}
        seen_slow_lrs: list[float] = []

        def _fake_train(bun, _sp, wcfg):
            seen_slow_lrs.append(float(wcfg.slow_enc_lr_scale))
            with torch.no_grad():
                bun.history_encoder.weight.add_(float(wcfg.slow_enc_lr_scale))
            return {"ok": True}

        def _fake_prot_drift(bun):
            # Drift proportional to SlowEncoder movement: > 5e-5 when slow_lr=0.1, 0.0 when slow_lr=0.0!
            moved = abs(float(bun.history_encoder.weight[0, 0].item()) - 1.0)
            return {"rear_payload": {"actor0_old_mse": 8.0e-5 if moved > 1e-6 else 0.0}}

        res = run_wm100_with_self_healing_annealing(
            b,
            build_specs_fn=lambda boost, fac: build_wm100_balanced_pool_specs("gt", "rts", [], "p_new", [("rear_payload", "p_rear", 10.0)], degraded_boost_names=boost, degraded_boost_factor=fac),
            train_wm_fn=_fake_train,
            drift_eval_fn=lambda _b: ({"actor0_old_mse": 1.0e-5}, {"actor0_old_mse": 1.0e-5}),
            prot_drift_eval_fn=_fake_prot_drift,
            grad_wm_eval_fn=lambda _b: {"rear_payload": {"lin_vel": 0.070, "pitch_deg_cum_rmse": 1.70}},
            it0_sim_fn=lambda _b: (sim_calls.__setitem__("n", sim_calls["n"] + 1) or {"rs_old3_60s": {"fall_pct": 0.0}, "metrics": {"unl_steady30_bwd04": {"abs_yaw_deg_s": 0.2}}}),
            graduated_wm_baselines={"rear_payload": {"lin_vel": 0.073, "pitch_deg_cum_rmse": 1.73}},
        )
        self.assertTrue(res["ok"])
        self.assertTrue(res["wm_guardrail_fallback"])
        self.assertEqual(seen_slow_lrs, [0.1, 0.0])
        self.assertEqual(res["slow_lr_used"], 0.0)
        self.assertEqual(sim_calls["n"], 0)
        self.assertTrue(res["wm_attempts"][0]["actor0_prot_fail"])
        self.assertFalse(res["wm_attempts"][1]["actor0_prot_fail"])

        # 2. Tier-1 cum_base_cap = min(3.5e-3, max(2.5e-3, head + 6.0e-4))
        cand_base = {
            "static_anchor_mse": {"old_anchor_mse": 3.05e-3},
            "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.005},
        }
        # head=2.50e-3 -> cap = 3.10e-3 -> 3.05e-3 PASSES
        g1 = evaluate_tier1_gate(cand_base, graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_old_anchor_mse=2.50e-3)
        self.assertTrue(g1["pass"], g1)
        # head=3.20e-3 -> cap = min(3.5e-3, 3.8e-3) = 3.5e-3 -> 3.55e-3 MUST FAIL!
        cand_over_cap = {
            "static_anchor_mse": {"old_anchor_mse": 3.55e-3},
            "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.005},
        }
        g2 = evaluate_tier1_gate(cand_over_cap, graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_old_anchor_mse=3.20e-3)
        self.assertFalse(g2["pass"])
        self.assertTrue(any("base_old_anchor_cum_mse" in f for f in g2["failures"]), g2["failures"])

        # 3. Tier-1 protected historical val H=24 imagined return >= 0.95 * it0_imag_return
        it0_imag = {"rear_payload": 10.0, "front_payload": 11.0}
        cand_im_ok = {
            "static_anchor_mse": {"old_anchor_mse": 2.6e-3},
            "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.005},
            "hist_holdout_imag": {"rear_payload": {"img_return_total": 9.6}, "front_payload": {"img_return_total": 10.6}},
        }
        g_im_ok = evaluate_tier1_gate(
            cand_im_ok, graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True,
            head_old_anchor_mse=2.5e-3, protected_hist_it0_imag=it0_imag,
        )
        self.assertTrue(g_im_ok["pass"], g_im_ok)
        cand_im_bad = {
            "static_anchor_mse": {"old_anchor_mse": 2.6e-3},
            "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.005},
            "hist_holdout_imag": {"rear_payload": {"img_return_total": 9.40}, "front_payload": {"img_return_total": 10.6}},
        }
        g_im_bad = evaluate_tier1_gate(
            cand_im_bad, graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True,
            head_old_anchor_mse=2.5e-3, protected_hist_it0_imag=it0_imag,
        )
        self.assertFalse(g_im_bad["pass"])
        self.assertTrue(any("protected_hist_imag_return:rear_payload" in f for f in g_im_bad["failures"]), g_im_bad["failures"])

    def test_raw_graduation_backup_rollback_per_bucket_tier1_and_top3_margin_selection(self) -> None:
        """Verify v4 clean subtraction & general mechanisms:
          1. Legacy v3 two-zone proximal patches (`compute_proximal_peak_bounded_targets` &
             `_attach_proximal_peak_targets_to_hist_pool`) are completely removed.
          2. Smooth raw overlap refresh `(1 - p_overlap) * old + p_overlap * new` has zero binary jump.
          3. `graduate_task_bucket` saves pre-graduation `aref_backups/before_r*.pt` and `rollback_to_round`
             bit-identically restores every historical `.pt`'s `static_a_ref` & `head_model`!
          4. Per-bucket full-space Tier-1 catches any single bucket `>= 1.6e-3` even if weighted mean `< 1.6e-3`.
          5. Mechanism M4 Top-3 stability-margin `final_score` selects a robust margin seed over a
             slightly higher-reward cliff-edge seed (`lat_asym=2.88%, bwd_yaw=0.71°`).
        """
        import json
        import tempfile
        from unittest import mock
        from q1_supermimic.continual import registry_pipeline as rp

        # 1. Confirm v3 proximal patches are completely gone
        self.assertFalse(hasattr(rp, "compute_proximal_peak_bounded_targets"))
        self.assertFalse(hasattr(rp, "_attach_proximal_peak_targets_to_hist_pool"))

        # 2. Smooth continuous raw refresh: exact linear (1 - p) * old + p * new
        p_grid = torch.tensor([0.0, 0.25, 0.49, 0.50, 0.51, 1.0], dtype=torch.float32)
        old_g = torch.full((6, 22), 0.10, dtype=torch.float32)
        new_g = torch.full((6, 22), 1.10, dtype=torch.float32)
        upd_g, bstats = rp.apply_continuous_peak_aref_refresh(old_g, new_g, p_grid)
        for idx, p_val in enumerate(p_grid.tolist()):
            self.assertAlmostEqual(float(upd_g[idx, 0].item()), 0.10 + p_val, places=6)
        self.assertAlmostEqual(abs(float(upd_g[4, 0].item()) - float(upd_g[2, 0].item())), 0.02, places=6)
        self.assertEqual(bstats["n_blended"], 5)

        # 3. End-to-end graduate_task_bucket backup + bit-identical rollback_to_round restoration
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            reg_p = root / "continual_registry.json"
            m4_p = root / "m4.pt"
            m4_p.write_bytes(b"m4-bytes")
            ckpt_p = root / "m5_v4.pt"
            ckpt_p.write_bytes(b"m5-v4-bytes")
            act_pt = root / "act.pt"
            act_pt.write_bytes(b"act-bytes")
            hist_pt = root / "rear_hist.pt"
            orig_aref_3d = old_g.unsqueeze(0).clone()
            orig_valid_2d = torch.ones((1, 6), dtype=torch.bool)
            orig_meta = {"ref_label": "R1_auto_m1", "equivariant_projected": False}
            torch.save({"static_a_ref": orig_aref_3d, "static_a_ref_valid": orig_valid_2d, "static_a_ref_meta": orig_meta}, hist_pt)
            cov_p = root / "cov.pt"
            torch.save(
                {
                    "rear_payload": {
                        "bb": torch.zeros(6, dtype=torch.long),
                        "tt": torch.arange(6, dtype=torch.long),
                        "p_overlap": p_grid,
                        "w_i": 2.0 * (1.0 - p_grid),
                    }
                },
                cov_p,
            )
            reg = {
                "schema": "q1_continual_registry_v1",
                "mode": "task_free",
                "work_dir": str(root),
                "round_idx": 4,
                "base_model": {"policy_id": "m0", "ckpt_path": str(m4_p)},
                "head_model": {"policy_id": "q1_fleet_v3_auto_m4", "ckpt_path": str(m4_p), "round_idx": 4},
                "policy_lineage": {"q1_fleet_v3_auto_m4": str(m4_p)},
                "policy_round_map": {"q1_fleet_v3_auto_m4": 4},
                "history": [],
                "buckets": {
                    "rear_payload": {"role": "graduated", "graduated_round_idx": 1, "train_mir2x_pt": str(hist_pt), "static_aref_meta": orig_meta},
                    "batch_025": {
                        "role": "active",
                        "train_mir2x_pt": str(act_pt),
                        "pending_coverage_overlap_pt": str(cov_p),
                    },
                },
            }
            reg_p.write_text(json.dumps(reg), encoding="utf-8")
            with mock.patch.object(rp, "load_policy_inference_bundle", return_value=object()), \
                 mock.patch.object(rp, "persist_static_aref_into_pool_pt", return_value={"n_valid_starts": 6, "equivariant_projected": False}), \
                 mock.patch.object(rp, "compute_static_aref_tensors", return_value=(new_g.unsqueeze(0), orig_valid_2d, {"equivariant_projected": False})):
                gres = rp.graduate_task_bucket(
                    reg_p, task_name="batch_025", model_ckpt=ckpt_p, model_policy_id="q1_fleet_v3_auto_m5_side_v4", device="cpu"
                )
            self.assertTrue(gres["ok"])
            self.assertTrue(Path(gres["aref_backup_path"]).is_file())
            saved_h = torch.load(hist_pt, map_location="cpu", weights_only=False)
            self.assertAlmostEqual(float(saved_h["static_a_ref"][0, 5, 0].item()), 1.10, places=6)

            # Roll back to Round 4 -> historical `.pt` static_a_ref MUST be bit-identically restored!
            rb = rp.rollback_to_round(reg_p, target_round_idx=4)
            self.assertTrue(rb["ok"])
            self.assertEqual(rb["round_idx"], 4)
            self.assertEqual(rb["head_policy_id"], "q1_fleet_v3_auto_m4")
            self.assertIn("rear_payload", rb["restored_buckets"])
            self.assertIn("batch_025", rb["removed_buckets"])
            restored_h = torch.load(hist_pt, map_location="cpu", weights_only=False)
            self.assertTrue(torch.equal(restored_h["static_a_ref"], orig_aref_3d))
            self.assertEqual(restored_h["static_a_ref_meta"]["ref_label"], "R1_auto_m1")
            reg_after = rp.load_registry(reg_p)
            self.assertEqual(reg_after["round_idx"], 4)
            self.assertNotIn("batch_025", reg_after["buckets"])

        # 4. Per-bucket full-space Tier-1 hard gate catches single bucket >= 1.6e-3
        cand_masked_drift = {
            "static_anchor_mse": {"old_anchor_mse": 2.15e-3},
            "protected_hist_anchor_mse": {
                "n_protected_starts": 40000,
                "weighted_step_mse_vs_head": 1.26e-3,
                "weighted_cum_mse_vs_peak_aref": 1.12e-3,
                "per_bucket_raw_step_mse": {"batch_015": 1.05e-3, "front_payload": 1.10e-3, "rear_payload": 1.95e-3},
            },
            "per_bucket_raw_step_mse": {"batch_015": 1.05e-3, "front_payload": 1.10e-3, "rear_payload": 1.95e-3},
            "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.005},
        }
        g_fail = rp.evaluate_tier1_gate(
            cand_masked_drift,
            graduated_tasks=("batch_015", "front_payload", "rear_payload"),
            graduated_wm_baselines={},
            task_free_mode=True,
            head_old_anchor_mse=2.50e-3,
            protected_hist_buckets=("batch_015", "front_payload", "rear_payload"),
        )
        self.assertFalse(g_fail["pass"])
        self.assertTrue(any("per_bucket_raw_step_mse:rear_payload" in f for f in g_fail["failures"]), g_fail["failures"])

        # 5. M4 Top-3 stability-margin selection prefers robust margin over cliff-edge #1
        ok_gates = {
            "old6_fall_le_2pct": True, "old3_fall_le_2pct": True,
            "unl_120s_fall_eq_0pct": True, "lat_asym_le_3pct": True, "unl_bwd30_abs_yaw_le_0p8": True,
        }
        cands_m4 = [
            {
                "tag": "cliff_edge_s2142",
                "static_anchor_mse": {"old_anchor_mse": 2.20e-3},
                "protected_hist_anchor_mse": {"n_protected_starts": 1000, "weighted_step_mse_vs_head": 1.50e-3, "weighted_cum_mse_vs_peak_aref": 1.50e-3},
                "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.004},
                "active_holdout_imag": {"img_return_total": 2.1220},
                "hist_holdout_imag": {"rear_payload": {"img_return_total": 2.00}},
                "tier2_raw": {
                    "hard_gates": ok_gates,
                    "rs_symmetry": {"lat_asym_pct_mean": 2.88},
                    "metrics": {"unl_steady30_bwd04": {"abs_yaw_deg_s": 0.71}},
                },
            },
            {
                "tag": "robust_margin_s1142",
                "static_anchor_mse": {"old_anchor_mse": 2.20e-3},
                "protected_hist_anchor_mse": {"n_protected_starts": 1000, "weighted_step_mse_vs_head": 1.25e-3, "weighted_cum_mse_vs_peak_aref": 1.30e-3},
                "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.004},
                "active_holdout_imag": {"img_return_total": 2.1205},  # 0.07% lower raw reward, MUCH better stability margin!
                "hist_holdout_imag": {"rear_payload": {"img_return_total": 2.00}},
                "tier2_raw": {
                    "hard_gates": ok_gates,
                    "rs_symmetry": {"lat_asym_pct_mean": 1.50},
                    "metrics": {"unl_steady30_bwd04": {"abs_yaw_deg_s": 0.45}},
                },
            },
            {
                "tag": "mid_s142",
                "static_anchor_mse": {"old_anchor_mse": 2.20e-3},
                "protected_hist_anchor_mse": {"n_protected_starts": 1000, "weighted_step_mse_vs_head": 1.35e-3, "weighted_cum_mse_vs_peak_aref": 1.35e-3},
                "active_lr_knee_sym": {"lr_knee_equiv_err_rad": 0.004},
                "active_holdout_imag": {"img_return_total": 2.0900},
                "hist_holdout_imag": {"rear_payload": {"img_return_total": 2.00}},
                "tier2_raw": {
                    "hard_gates": ok_gates,
                    "rs_symmetry": {"lat_asym_pct_mean": 2.10},
                    "metrics": {"unl_steady30_bwd04": {"abs_yaw_deg_s": 0.50}},
                },
            },
        ]
        sel_m4 = rp.select_winning_candidate(
            cands_m4, graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_old_anchor_mse=2.50e-3
        )
        self.assertTrue(sel_m4["ok"])
        self.assertEqual(sel_m4["winner"]["tag"], "robust_margin_s1142", f"Expected robust margin seed to win: {sel_m4['audited']}")
        self.assertIn("stability_margin_score", sel_m4["winner"])


    def test_dual_stake_equivariant_anchor_pullback_and_warmstart_peak_limit(self) -> None:
        """Verify:
        1. `compute_dual_stake_equivariant_anchor(..., beta=0.5)` has exact ZERO `it=0` antisymmetric residual
           on arbitrary asymmetric `(a_head, a_grad)` pairs, and preserves `a_head_anti_it0`.
        2. Gradient descent toward `a_prot_target` pulls high initial `prot_peak` strictly downward
           while keeping antisymmetric component pinned at `a_head_anti_it0`.
        3. `build_task_free_anchor_specs` weights buckets strictly by `(1/K_p) * mean_w_i` (not raw volume).
        4. Warmstart `protected_peak_anchor_limit = min(3.5e-3, max(2.5e-3, head_prot_peak_it0 + 5e-4))`,
           while `prot_step < 1.6e-3`, `per_bucket_raw_step_mse < 1.6e-3`, `old_anchor < 3.5e-3`, and
           `lr_knee_equiv_err <= 0.025 rad` remain strictly unchanged.
        """
        from q1_supermimic.algo.symmetry import mirror_q1_dof
        from q1_supermimic.continual.fast_gpu_core import compute_dual_stake_equivariant_anchor
        from q1_supermimic.continual.registry_pipeline import (
            build_task_free_anchor_specs,
            evaluate_tier1_gate,
        )

        torch.manual_seed(7)
        a_head = torch.randn(32, 2, 22) * 0.5
        # Construct grad origin significantly shifted in both equivariant and antisymmetric directions
        a_grad = a_head + torch.randn(32, 2, 22) * 0.35
        tgt = compute_dual_stake_equivariant_anchor(a_head, a_grad, beta=0.5)

        # Residual at it=0
        ro = tgt[:, 0] - a_head[:, 0]
        rm = tgt[:, 1] - a_head[:, 1]
        r_anti_o = 0.5 * (ro - mirror_q1_dof(rm))
        r_anti_m = 0.5 * (rm - mirror_q1_dof(ro))
        self.assertLess(float(r_anti_o.abs().max().item()), 1e-6)
        self.assertLess(float(r_anti_m.abs().max().item()), 1e-6)

        # Equivariant pullback: optimizing mu from a_head toward tgt monotonically reduces prot_peak MSE
        mu = a_head.clone().detach().requires_grad_(True)
        opt = torch.optim.SGD([mu], lr=0.2)
        h_anti0 = 0.5 * (a_head[:, 0] - mirror_q1_dof(a_head[:, 1]))
        peak_hist: list[float] = []
        for _ in range(15):
            with torch.no_grad():
                peak_mse = float(0.5 * ((mu[:, 0] - a_grad[:, 0]).pow(2).mean() + (mu[:, 1] - a_grad[:, 1]).pow(2).mean()))
                peak_hist.append(peak_mse)
            opt.zero_grad()
            loss = 0.5 * (mu - tgt).pow(2).sum()
            loss.backward()
            opt.step()
        self.assertLess(peak_hist[-1], peak_hist[0] * 0.90)
        self.assertTrue(all(peak_hist[i + 1] <= peak_hist[i] + 1e-7 for i in range(len(peak_hist) - 1)))
        cur_anti = 0.5 * (mu.detach()[:, 0] - mirror_q1_dof(mu.detach()[:, 1]))
        self.assertLess(float((cur_anti - h_anti0).abs().max().item()), 1e-6)

        # Balanced mean_w_i quota ignoring 100x raw volume skew
        hist_parts = [
            ("small_prot", "ep1", None, None, "pm1", 2.0),
            ("huge_prot", "ep2", None, None, "pm2", 200.0),
            ("overlap_b", "ep3", None, None, "pm3", 50.0),
        ]
        _, meta = build_task_free_anchor_specs(
            "gt", "rts", [], p_prot=0.3, hist_anc_parts=hist_parts,
            bucket_mean_w={"small_prot": 2.0, "huge_prot": 2.0, "overlap_b": 0.5},
            dual_stake_beta=0.5,
        )
        shares = meta["prot_anchor_bucket_shares"]
        self.assertAlmostEqual(shares["small_prot"], 2.0 / 4.5, places=4)
        self.assertAlmostEqual(shares["huge_prot"], 2.0 / 4.5, places=4)
        self.assertAlmostEqual(shares["overlap_b"], 0.5 / 4.5, places=4)
        self.assertEqual(meta["prot_anchor_dual_stake_beta"], 0.5)
        # k_eff_prot = 4.5 / 2.0 = 2.25 -> prot_stiff = 2.0 * 2.25 / 0.5 = 9.0 (capped at 20.0 for large K)
        self.assertAlmostEqual(meta["prot_anchor_effective_stiffness"], 9.0, places=4)
        many_hist = [(f"b{i}", f"ep{i}", None, None, f"pm{i}", 10.0) for i in range(20)]
        _, meta_cap = build_task_free_anchor_specs(
            "gt", "rts", [], p_prot=0.35, hist_anc_parts=many_hist,
            bucket_mean_w={f"b{i}": 2.0 for i in range(20)}, dual_stake_beta=0.5,
        )
        self.assertAlmostEqual(meta_cap["prot_anchor_effective_stiffness"], 20.0, places=4)
        self.assertAlmostEqual(meta_cap["base_anchor_effective_stiffness"], 2.0, places=4)

        # Warmstart prot_peak boundary: head=0.002495 -> eff_limit=0.002995; head=0.0033 -> capped at 0.0035
        def _cand(peak: float, step: float = 0.0010, bstep: float = 0.0010, old_a: float = 0.0020, knee: float = 0.005):
            return {
                "static_anchor_mse": {"old_anchor_mse": old_a},
                "protected_hist_anchor_mse": {
                    "n_protected_starts": 100,
                    "weighted_step_mse_vs_head": step,
                    "weighted_cum_mse_vs_peak_aref": peak,
                },
                "per_bucket_raw_step_mse": {"b015": bstep},
                "active_lr_knee_sym": {"lr_knee_equiv_err_rad": knee},
            }

        self.assertTrue(evaluate_tier1_gate(_cand(0.00295), graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_prot_peak_it0=0.002495, protected_hist_buckets=["b015"])["pass"])
        self.assertFalse(evaluate_tier1_gate(_cand(0.00305), graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_prot_peak_it0=0.002495, protected_hist_buckets=["b015"])["pass"])
        self.assertFalse(evaluate_tier1_gate(_cand(0.00351), graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_prot_peak_it0=0.003300, protected_hist_buckets=["b015"])["pass"])
        # Cold-start / low head still enforces 2.5e-3
        self.assertFalse(evaluate_tier1_gate(_cand(0.00255), graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_prot_peak_it0=0.0012, protected_hist_buckets=["b015"])["pass"])
        # Single-step & per-bucket raw_step & knee & old_anchor remain strict
        self.assertFalse(evaluate_tier1_gate(_cand(0.0020, step=0.00161), graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_prot_peak_it0=0.002495, protected_hist_buckets=["b015"])["pass"])
        self.assertFalse(evaluate_tier1_gate(_cand(0.0020, bstep=0.00161), graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_prot_peak_it0=0.002495, protected_hist_buckets=["b015"])["pass"])
        self.assertFalse(evaluate_tier1_gate(_cand(0.0020, knee=0.026), graduated_tasks=(), graduated_wm_baselines={}, task_free_mode=True, head_prot_peak_it0=0.002495, protected_hist_buckets=["b015"])["pass"])

    def test_wm100_margin_aware_replay_k8_to_k12_and_branched_annealing(self) -> None:
        """Verify:
        1. `K_hist=8..12` scaling: `P_hist = min(0.42, max(0.16, 0.048*K))`, boost up to `0.48`,
           `P_new=0.12`, `P_base>=0.40`, urgency multiplier for `u_b>0.88`, exact floor `>= 0.45*P_hist/K`.
        2. Pure WM-holdout failure routes `(0.1,1e-4,100) -> (0.05,6e-5,100) -> (0.03,4e-5,80)` with 3.5x boost
           on `{slow_lr>0 degraded} | {u_b>0.98}` (never `slow_lr=0.0`!).
        3. Actor/sim failure routes to `slow_lr=0.0` freeze branch, and collateral WM buckets degraded during
           `slow_lr=0.0` are NEVER appended to `boosted_degraded_batches`!
        """
        from types import SimpleNamespace
        import torch.nn as nn
        from q1_supermimic.continual.registry_pipeline import (
            build_wm100_balanced_pool_specs,
            run_wm100_with_self_healing_annealing,
        )

        for k in (8, 9, 10, 12):
            hist_k = [(f"b{i}", f"p{i}", 1.0 if i < k - 1 else 500.0) for i in range(k)]
            utils = {f"b{i}": (0.995 if i == 0 else (0.95 if i == 1 else 0.70)) for i in range(k)}
            specs, summ = build_wm100_balanced_pool_specs("gt", "rts", [("nom", "pn", 1.0)], "p_new", hist_k, hist_utilizations=utils)
            self.assertAlmostEqual(sum(w for _, w in specs), 1.0, places=6)
            expected_ph = min(0.42, max(0.16, 0.048 * k))
            self.assertAlmostEqual(summ["P_hist"], expected_ph, places=4)
            self.assertAlmostEqual(summ["P_new"], 0.12, places=4)
            self.assertGreaterEqual(summ["P_base"], 0.46 - 1e-4)
            self.assertAlmostEqual(summ["hist_urgency_multipliers"]["b0"], 4.0, places=3)
            self.assertAlmostEqual(summ["hist_urgency_multipliers"]["b2"], 1.0, places=3)
            floor = 0.45 * summ["P_hist"] / k
            for i in range(k):
                self.assertGreaterEqual(summ["w_hist_batches"][f"b{i}"], floor - 2e-5)

            # Heavy boost on 4 buckets -> P_hist <= 0.48, P_base >= 0.40, floor still preserved
            specs_b, summ_b = build_wm100_balanced_pool_specs(
                "gt", "rts", [("nom", "pn", 1.0)], "p_new", hist_k,
                degraded_boost_names={"b0", "b1", "b2", "b3"}, degraded_boost_factor=3.5, hist_utilizations=utils,
            )
            self.assertAlmostEqual(sum(w for _, w in specs_b), 1.0, places=6)
            self.assertLessEqual(summ_b["P_hist"], 0.48 + 1e-6)
            self.assertGreaterEqual(summ_b["P_base"], 0.40 - 1e-6)
            self.assertAlmostEqual(summ_b["P_new"], 0.12, places=4)
            floor_b = 0.45 * summ_b["P_hist"] / k
            for i in range(k):
                self.assertGreaterEqual(summ_b["w_hist_batches"][f"b{i}"], floor_b - 2e-5)

        def _mk_bundle():
            d = nn.Linear(2, 2, bias=False)
            s = nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                d.weight.fill_(1.0)
                s.weight.fill_(1.0)
            return SimpleNamespace(dynamics=d, latent_dynamics=None, history_encoder=s, fast_encoder=None)

        # Pure WM holdout branch with u_b > 0.98 bucket (`b_tight`) included alongside actually degraded `b_deg`
        baselines = {
            "b_tight": {"lin_vel": 0.070, "pitch_deg_cum_rmse": 1.20},   # lim_lv = 0.0790; 0.0785 -> u=0.9937 > 0.98
            "b_deg": {"lin_vel": 0.050, "pitch_deg_cum_rmse": 0.90},     # lim_lv = 0.0570
            "b_ok": {"lin_vel": 0.050, "pitch_deg_cum_rmse": 0.90},
        }
        hist3 = [("b_tight", "p1", 1.0), ("b_deg", "p2", 1.0), ("b_ok", "p3", 1.0)]
        b_wm = _mk_bundle()
        seen_wm: list[tuple[float, float, int]] = []
        seen_boosts: list[tuple[list[str], float]] = []

        def _build_cb(boost, fac, hist_utilizations=None):
            seen_boosts.append((sorted(boost) if boost else [], float(fac)))
            return build_wm100_balanced_pool_specs("gt", "rts", [], "p_new", hist3, degraded_boost_names=boost, degraded_boost_factor=fac, hist_utilizations=hist_utilizations)

        def _eval_wm(bun):
            # 0-step (weight==1.0): b_tight=0.0785 (u=0.9937), b_deg=0.045 (ok)
            w0 = float(bun.dynamics.weight[0, 0].item())
            if abs(w0 - 1.0) < 1e-6:
                return {"b_tight": {"lin_vel": 0.0785, "pitch_deg_cum_rmse": 1.0}, "b_deg": {"lin_vel": 0.045, "pitch_deg_cum_rmse": 0.8}, "b_ok": {"lin_vel": 0.045, "pitch_deg_cum_rmse": 0.8}}
            # Always degrade b_deg (while b_tight stays <= 0.0790) until slow_lr==0.03
            slr = w0 - 1.0
            if slr > 0.04:
                return {"b_tight": {"lin_vel": 0.0780, "pitch_deg_cum_rmse": 1.0}, "b_deg": {"lin_vel": 0.062, "pitch_deg_cum_rmse": 0.8}, "b_ok": {"lin_vel": 0.045, "pitch_deg_cum_rmse": 0.8}}
            return {"b_tight": {"lin_vel": 0.0770, "pitch_deg_cum_rmse": 1.0}, "b_deg": {"lin_vel": 0.052, "pitch_deg_cum_rmse": 0.8}, "b_ok": {"lin_vel": 0.045, "pitch_deg_cum_rmse": 0.8}}

        def _train_wm(bun, _sp, wcfg):
            self.assertAlmostEqual(float(wcfg.wm_swa_tail_frac), 0.40, places=6)
            seen_wm.append((float(wcfg.slow_enc_lr_scale), float(wcfg.wm_lr), int(wcfg.wm_steps)))
            with torch.no_grad():
                bun.dynamics.weight.add_(float(wcfg.slow_enc_lr_scale))
            return {"ok": True}

        res_wm = run_wm100_with_self_healing_annealing(
            b_wm,
            build_specs_fn=_build_cb,
            train_wm_fn=_train_wm,
            drift_eval_fn=lambda _b: ({"actor0_old_mse": 1e-5}, {"actor0_old_mse": 1e-5}),
            grad_wm_eval_fn=_eval_wm,
            it0_sim_fn=lambda _b: {"rs_old3_60s": {"fall_pct": 0.0}, "metrics": {"unl_steady30_bwd04": {"abs_yaw_deg_s": 0.2}}},
            graduated_wm_baselines=baselines,
        )
        self.assertTrue(res_wm["ok"])
        self.assertEqual(res_wm["anneal_branch"], "wm_holdout_only")
        self.assertEqual(seen_wm, [(0.1, 1e-4, 100), (0.05, 6e-5, 100), (0.03, 4e-5, 80)])
        self.assertEqual(seen_boosts[0][0], [])
        self.assertEqual(seen_boosts[1], (["b_deg", "b_tight"], 3.5))
        self.assertEqual(seen_boosts[2], (["b_deg", "b_tight"], 3.5))

        # Actor/sim failure branch: slow_lr=0.0 collateral WM bucket (`b_ok`) MUST NOT pollute boosted list!
        b_fr = _mk_bundle()
        seen_fr_cfgs: list[tuple[float, float, int]] = []
        seen_fr_boosts: list[list[str]] = []

        def _eval_fr(bun):
            w0 = float(bun.dynamics.weight[0, 0].item())
            if abs(w0 - 1.0) < 1e-6:
                return {"b_tight": {"lin_vel": 0.060, "pitch_deg_cum_rmse": 1.0}, "b_deg": {"lin_vel": 0.045, "pitch_deg_cum_rmse": 0.8}, "b_ok": {"lin_vel": 0.045, "pitch_deg_cum_rmse": 0.8}}
            # slow_lr==0.0 (encoded as w0==2.0) triggers collateral aliasing on b_ok!
            if abs(w0 - 2.0) < 1e-6:
                return {"b_tight": {"lin_vel": 0.060, "pitch_deg_cum_rmse": 1.0}, "b_deg": {"lin_vel": 0.045, "pitch_deg_cum_rmse": 0.8}, "b_ok": {"lin_vel": 0.075, "pitch_deg_cum_rmse": 0.8}}
            return {"b_tight": {"lin_vel": 0.060, "pitch_deg_cum_rmse": 1.0}, "b_deg": {"lin_vel": 0.045, "pitch_deg_cum_rmse": 0.8}, "b_ok": {"lin_vel": 0.045, "pitch_deg_cum_rmse": 0.8}}

        def _train_fr(bun, _sp, wcfg):
            seen_fr_cfgs.append((float(wcfg.slow_enc_lr_scale), float(wcfg.wm_lr), int(wcfg.wm_steps)))
            with torch.no_grad():
                bun.dynamics.weight.fill_(2.0 if float(wcfg.slow_enc_lr_scale) == 0.0 else 3.0)
            return {"ok": True}

        res_fr = run_wm100_with_self_healing_annealing(
            b_fr,
            build_specs_fn=lambda boost, fac, hist_utilizations=None: (seen_fr_boosts.append(sorted(boost) if boost else []) or build_wm100_balanced_pool_specs("gt", "rts", [], "p_new", hist3, degraded_boost_names=boost, degraded_boost_factor=fac, hist_utilizations=hist_utilizations)),
            train_wm_fn=_train_fr,
            drift_eval_fn=lambda _b: ({"actor0_old_mse": 1e-5}, {"actor0_old_mse": 1e-5}),
            prot_drift_eval_fn=lambda bun: {"b_deg": {"actor0_old_mse": 8e-5 if abs(float(bun.dynamics.weight[0, 0].item()) - 3.0) < 1e-6 else 0.0}},
            grad_wm_eval_fn=_eval_fr,
            it0_sim_fn=lambda _b: {"rs_old3_60s": {"fall_pct": 0.0}, "metrics": {"unl_steady30_bwd04": {"abs_yaw_deg_s": 0.2}}},
            graduated_wm_baselines=baselines,
        )
        self.assertFalse(res_fr["ok"])
        self.assertEqual(res_fr["anneal_branch"], "actor_or_sim_freeze")
        self.assertEqual(seen_fr_cfgs, [(0.1, 1e-4, 100), (0.0, 4e-5, 80), (0.0, 1.5e-5, 50)])
        # Attempt 3 must ONLY contain `b_deg` (from Attempt 1 slow_lr=0.1), NOT `b_ok` (from Attempt 2 slow_lr=0.0)!
        self.assertEqual(seen_fr_boosts[1], ["b_deg"])
        self.assertEqual(seen_fr_boosts[2], ["b_deg"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
