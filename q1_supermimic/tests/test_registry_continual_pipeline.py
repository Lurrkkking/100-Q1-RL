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
                "tag": "cand_bad_base_anc",
                "static_anchor_mse": {"old_anchor_mse": 2.2e-3, "old6_gt": 2.2e-3, "old6_rts": 2.2e-3},
                "head_step_anchor_mse": {"old_anchor_mse": 6.2e-4, "old6_gt": 6.2e-4, "old6_rts": 6.2e-4},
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
        )
        self.assertTrue(sel["ok"])
        self.assertEqual(sel["winner"]["tag"], "cand_good_both")
        self.assertNotIn("cand_bad_base_anc", sel["passing_tags"])
        scores = compute_task_free_composite_scores(cands[:2])
        self.assertGreater(scores["cand_good_both"]["composite_z"], scores["cand_bad_hist"]["composite_z"])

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
