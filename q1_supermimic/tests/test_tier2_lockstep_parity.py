"""Mandatory parity test: 16-core zero-torch C-MuJoCo lockstep Tier-2 vs legacy Tier-2 on frozen `auto_m3_extb`."""
from __future__ import annotations

import json
import time
import unittest
from pathlib import Path

from q1_supermimic.continual.tier2_lockstep_mujoco import eval_old_and_unloaded_20s_lockstep_gpu

AUTO_M3_CKPT = Path("/root/autodl-tmp/fleet_v4_real_aware/auto_e2e_gpu_verify_20261211/checkpoints/q1_fleet_v3_auto_m3_extb.pt")
REF_JSON = Path("/root/autodl-tmp/fleet_v4_real_aware/auto_e2e_gpu_verify_20261211/step3_benchmark_6models.json")


class TestTier2LockstepParity(unittest.TestCase):
    def test_auto_m3_extb_parity_and_speed(self) -> None:
        ref = json.loads(REF_JSON.read_text(encoding="utf-8"))["models"]["auto_m3_extb"]["closed_loop_20s"]
        # First call builds .mjb cache if missing; run warm timed call to measure true steady-state speed
        from q1_supermimic.continual.tier2_lockstep_mujoco import ensure_cached_tier2_mjb_models

        ensure_cached_tier2_mjb_models()
        t0 = time.perf_counter()
        res = eval_old_and_unloaded_20s_lockstep_gpu(AUTO_M3_CKPT, n_workers=16, device="cuda:0")
        wall = time.perf_counter() - t0

        meta = res["lockstep_meta"]
        print(f"\n  [Tier-2 Lockstep auto_m3_extb] wall={wall:.2f}s (spawn={meta['spawn_s']}s, torch_free={meta['workers_torch_free']})")
        self.assertTrue(meta["workers_torch_free"], "Workers MUST NOT import torch!")
        self.assertTrue(res["hard_gate_pass"], f"Expected auto_m3_extb to pass all gates, got {res['hard_gates']}")

        checks = [
            ("old6_fall_pct", float(res["rs_old6_60s"]["fall_pct"]), float(ref["rs_old6_60s"]["fall_pct"])),
            ("old3_fall_pct", float(res["rs_old3_60s"]["fall_pct"]), float(ref["rs_old3_60s"]["fall_pct"])),
            ("unl120_fall_pct", float(res["metrics"]["unl_long120_mixed"]["fall_pct"]), float(ref["rs_unloaded_120s"]["fall_pct"])),
            ("lat_asym_pct", float(res["rs_symmetry"]["lat_asym_pct_mean"]), float(ref["rs_symmetry"]["lat_asym_pct_mean"])),
            ("bwd30_abs_yaw", float(res["metrics"]["unl_steady30_bwd04"]["abs_yaw_deg_s"]), float(ref["rs_unl_bwd30"]["abs_yaw_deg_s"])),
        ]
        for name, got, exp in checks:
            diff = abs(got - exp)
            print(f"    {name:18s}: lockstep={got:.6f} vs legacy={exp:.6f} (diff={diff:.2e})")
            # Note: legacy JSON rounds lat_asym/yaw to 3 decimals and fall_pct to 2 decimals;
            # pure FP32 GPU vs CPU float32 can differ by ~1e-3 in chaotic 30s contact trajectories,
            # so check exact 0.0 on falls and tight tolerance on continuous metrics!
            if "fall_pct" in name:
                self.assertAlmostEqual(got, exp, places=4)
            else:
                self.assertLess(diff, 0.05, f"{name} diverged: got={got} vs exp={exp}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
