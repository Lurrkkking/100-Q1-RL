"""Synthetic distribution unit tests for general Task-Free self-calibrated coverage & K_eff ratio.

Strictly verifies mathematical generality BEFORE any real/simulation training:
  1. Anti-flooding invariance: duplicating an existing cluster 5x keeps K_eff invariant.
  2. Partial c_cmd subspace coverage: covering only half of c_cmd inside the same z_slow cluster
     leaves the uncovered c_cmd half strongly protected (w_i > 1.5) while unanchoring covered samples.
  3. Monotonic scaling across 1..6 orthogonal clusters: (P_base, P_prot, P_act) evolve smoothly
     with P_base >= 0.55, P_prot <= 0.35, P_act >= 0.10, and exact unit sum.
  4. Peak a_ref drift protection: graduation refreshes a_ref ONLY for p_overlap > 0.5, preserving
     uncovered historical a_ref bit-identically.
"""
from __future__ import annotations

import unittest
import torch

from q1_supermimic.continual.self_calibrated_anchor import (
    apply_peak_aref_protection,
    compute_self_calibrated_coverage_and_ratios,
    fit_base_whitening_stats,
)


def _make_cluster(
    gen: torch.Generator,
    n_traj: int,
    n_per_traj: int,
    z_center: torch.Tensor,
    c_center: torch.Tensor,
    z_scale: float = 0.20,
    c_scale: float = 0.20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = n_traj * n_per_traj
    z = z_center.unsqueeze(0) + z_scale * torch.randn((n, 16), generator=gen)
    c = c_center.unsqueeze(0) + c_scale * torch.randn((n, 3), generator=gen)
    traj = torch.arange(n_traj).repeat_interleave(n_per_traj)
    t_ids = torch.arange(n_per_traj).repeat(n_traj)
    return z, c, traj, t_ids


class TestSelfCalibratedAnchor(unittest.TestCase):
    def _base_stats(self):
        gen = torch.Generator().manual_seed(101)
        z0, c0, tr0, tm0 = _make_cluster(
            gen, n_traj=4, n_per_traj=120,
            z_center=torch.zeros(16), c_center=torch.zeros(3),
            z_scale=1.0, c_scale=1.0,
        )
        # Base unloaded quantile floor from tighter nominal cluster
        zu, cu, tru, tmu = _make_cluster(
            gen, n_traj=4, n_per_traj=80,
            z_center=torch.zeros(16), c_center=torch.zeros(3),
            z_scale=0.15, c_scale=0.15,
        )
        return fit_base_whitening_stats(
            z0, c0, z_slow_unloaded=zu, c_cmd_unloaded=cu, traj_ids_unloaded=tru, time_ids_unloaded=tmu
        )

    def test_duplicate_5x_flooding_invariance(self) -> None:
        stats = self._base_stats()
        gen = torch.Generator().manual_seed(202)
        # Two orthogonal historical clusters A and B, plus new cluster C
        cA = torch.zeros(16); cA[0] = 5.0
        cB = torch.zeros(16); cB[1] = 5.0
        cC = torch.zeros(16); cC[2] = 5.0

        zA, cmdA, _, _ = _make_cluster(gen, 4, 80, cA, torch.zeros(3), z_scale=0.18, c_scale=0.18)
        zB, cmdB, _, _ = _make_cluster(gen, 4, 80, cB, torch.zeros(3), z_scale=0.18, c_scale=0.18)
        zC, cmdC, trC, tmC = _make_cluster(gen, 4, 80, cC, torch.zeros(3), z_scale=0.18, c_scale=0.18)

        # Case 1: 1x A + 1x B in hist, 1x C in new -> K_eff ~= 2.0
        res_1x = compute_self_calibrated_coverage_and_ratios(
            z_new=zC, c_new=cmdC, traj_new=trC, time_new=tmC, stats=stats,
            z_hist=torch.cat([zA, zB], dim=0), c_hist=torch.cat([cmdA, cmdB], dim=0),
        )
        # Case 2: duplicate A 5 times in hist (5x A + 1x B) -> K_eff must stay invariant!
        zA_5x = torch.cat([zA + 0.01 * torch.randn_like(zA) for _ in range(5)], dim=0)
        cmdA_5x = torch.cat([cmdA + 0.01 * torch.randn_like(cmdA) for _ in range(5)], dim=0)
        res_5x = compute_self_calibrated_coverage_and_ratios(
            z_new=zC, c_new=cmdC, traj_new=trC, time_new=tmC, stats=stats,
            z_hist=torch.cat([zA_5x, zB], dim=0), c_hist=torch.cat([cmdA_5x, cmdB], dim=0),
        )
        rel_diff = abs(res_5x["K_eff"] - res_1x["K_eff"]) / max(res_1x["K_eff"], 1e-6)
        self.assertLess(
            rel_diff, 0.12,
            f"5x duplicate flooding shifted K_eff too much: 1x={res_1x['K_eff']} vs 5x={res_5x['K_eff']} (rel={rel_diff:.3f})"
        )
        # Also verify duplicating C 5x in hist (already covered by new C) does NOT inflate V_act or crush K_eff!
        zC_5x = torch.cat([zC + 0.01 * torch.randn_like(zC) for _ in range(5)], dim=0)
        cmdC_5x = torch.cat([cmdC + 0.01 * torch.randn_like(cmdC) for _ in range(5)], dim=0)
        res_c_dup = compute_self_calibrated_coverage_and_ratios(
            z_new=zC, c_new=cmdC, traj_new=trC, time_new=tmC, stats=stats,
            z_hist=torch.cat([zA, zB, zC_5x], dim=0), c_hist=torch.cat([cmdA, cmdB, cmdC_5x], dim=0),
        )
        rel_diff_c = abs(res_c_dup["K_eff"] - res_1x["K_eff"]) / max(res_1x["K_eff"], 1e-6)
        self.assertLess(
            rel_diff_c, 0.12,
            f"5x active-cluster repeat shifted K_eff too much: 1x={res_1x['K_eff']} vs rep={res_c_dup['K_eff']}"
        )

    def test_partial_cmd_subspace_protects_uncovered_actions(self) -> None:
        stats = self._base_stats()
        gen = torch.Generator().manual_seed(303)
        z_same = torch.zeros(16); z_same[3] = 4.0

        # Historical data at same z_slow covers BOTH forward (+3.0) and lateral/backward (-3.0) commands
        z_h_cov, c_h_cov, _, _ = _make_cluster(gen, 4, 60, z_same, torch.tensor([+3.0, 0.0, 0.0]), z_scale=0.12, c_scale=0.15)
        z_h_unc, c_h_unc, _, _ = _make_cluster(gen, 4, 60, z_same, torch.tensor([-3.0, +3.0, 0.0]), z_scale=0.12, c_scale=0.15)

        # New narrow patch batch ONLY covers the forward (+3.0) command slice of the same z_slow
        z_new, c_new, tr_new, tm_new = _make_cluster(gen, 4, 60, z_same, torch.tensor([+3.0, 0.0, 0.0]), z_scale=0.12, c_scale=0.15)

        n_cov = z_h_cov.shape[0]
        res = compute_self_calibrated_coverage_and_ratios(
            z_new=z_new, c_new=c_new, traj_new=tr_new, time_new=tm_new, stats=stats,
            z_hist=torch.cat([z_h_cov, z_h_unc], dim=0),
            c_hist=torch.cat([c_h_cov, c_h_unc], dim=0),
        )
        w_cov = float(res["w_hist"][:n_cov].mean().item())
        w_unc = float(res["w_hist"][n_cov:].mean().item())
        self.assertLess(w_cov, 0.5, f"Covered c_cmd half should be unanchored (<0.5), got {w_cov:.3f}")
        self.assertGreater(w_unc, 1.5, f"Uncovered c_cmd half MUST stay protected (>1.5), got {w_unc:.3f}")

    def test_monotonic_ratios_across_1_to_6_orthogonal_clusters(self) -> None:
        stats = self._base_stats()
        gen = torch.Generator().manual_seed(404)
        clusters = []
        for idx in range(7):
            zc = torch.zeros(16)
            zc[idx] = 6.0
            clusters.append(_make_cluster(gen, 4, 60, zc, torch.zeros(3), z_scale=0.15, c_scale=0.15))

        prev_keff = -1.0
        prev_p_prot = -1.0
        prev_p_act = 2.0
        prev_p_base = 2.0
        for n_hist_clusters in range(0, 7):
            z_new, c_new, tr_new, tm_new = clusters[n_hist_clusters]
            if n_hist_clusters == 0:
                z_hist, c_hist = None, None
            else:
                z_hist = torch.cat([clusters[i][0] for i in range(n_hist_clusters)], dim=0)
                c_hist = torch.cat([clusters[i][1] for i in range(n_hist_clusters)], dim=0)
            res = compute_self_calibrated_coverage_and_ratios(
                z_new=z_new, c_new=c_new, traj_new=tr_new, time_new=tm_new, stats=stats,
                z_hist=z_hist, c_hist=c_hist,
            )
            pa, pp, pb = res["P_act"], res["P_prot"], res["P_base"]
            self.assertAlmostEqual(pa + pp + pb, 1.0, places=5)
            self.assertGreaterEqual(pb, 0.55 - 1e-5)
            self.assertLessEqual(pp, 0.35 + 1e-5)
            self.assertGreaterEqual(pa, 0.10 - 1e-5)
            self.assertGreaterEqual(res["K_eff"], prev_keff - 1e-4)
            self.assertGreaterEqual(pp, prev_p_prot - 1e-5)
            self.assertLessEqual(pa, prev_p_act + 1e-5)
            self.assertLessEqual(pb, prev_p_base + 1e-5)
            prev_keff, prev_p_prot, prev_p_act, prev_p_base = res["K_eff"], pp, pa, pb

    def test_peak_aref_protection_preserves_uncovered_bit_identically(self) -> None:
        old_a = torch.randn(100, 22)
        new_a = torch.randn(100, 22)
        p_ov = torch.linspace(0.0, 1.0, 100)
        upd, n_ref, n_pres = apply_peak_aref_protection(old_a, new_a, p_ov)
        self.assertEqual(n_ref + n_pres, 100)
        self.assertTrue(torch.equal(upd[p_ov <= 0.5], old_a[p_ov <= 0.5]))
        self.assertTrue(torch.equal(upd[p_ov > 0.5], new_a[p_ov > 0.5]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
