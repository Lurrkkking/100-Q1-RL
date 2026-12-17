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
    BaseWhiteningStats,
    apply_peak_aref_protection,
    build_mir2x_pair_partner,
    compute_cross_chunk_knn_inv_density,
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

    def test_orthogonal_single_axis_vy_wz_protected_when_new_is_stand_and_vx(self) -> None:
        """When new batch has ONLY stand + vx at the same z_slow, historical vy (lateral) and wz (turning)
        must receive strong protection (w_i >= 1.5) and retain their graduation a_ref bit-identically!"""
        gen = torch.Generator().manual_seed(505)
        # Base stats matching realistic Q1 command spread: vx/vy/wz std ~ [0.45, 0.25, 0.45]
        z_base = torch.randn((480, 16), generator=gen)
        c_base = torch.randn((480, 3), generator=gen) * torch.tensor([0.45, 0.25, 0.45])
        zu, cu, tru, tmu = _make_cluster(
            gen, n_traj=4, n_per_traj=80,
            z_center=torch.zeros(16), c_center=torch.zeros(3),
            z_scale=0.18, c_scale=0.08,
        )
        stats = fit_base_whitening_stats(
            z_base, c_base, z_slow_unloaded=zu, c_cmd_unloaded=cu, traj_ids_unloaded=tru, time_ids_unloaded=tmu
        )

        z_dyn = torch.zeros(16)
        z_dyn[4] = 2.5
        # Historical pool at the EXACT same z_slow has: stand, vx, vy_left, vy_right, wz_left, wz_right
        zh_st, ch_st, _, _ = _make_cluster(gen, 2, 50, z_dyn, torch.tensor([0.0, 0.0, 0.0]), z_scale=0.15, c_scale=0.04)
        zh_vx, ch_vx, _, _ = _make_cluster(gen, 2, 50, z_dyn, torch.tensor([0.65, 0.0, 0.0]), z_scale=0.15, c_scale=0.05)
        zh_vyl, ch_vyl, _, _ = _make_cluster(gen, 2, 50, z_dyn, torch.tensor([0.0, +0.42, 0.0]), z_scale=0.15, c_scale=0.04)
        zh_vyr, ch_vyr, _, _ = _make_cluster(gen, 2, 50, z_dyn, torch.tensor([0.0, -0.42, 0.0]), z_scale=0.15, c_scale=0.04)
        zh_wzl, ch_wzl, _, _ = _make_cluster(gen, 2, 50, z_dyn, torch.tensor([0.0, 0.0, +0.75]), z_scale=0.15, c_scale=0.05)
        zh_wzr, ch_wzr, _, _ = _make_cluster(gen, 2, 50, z_dyn, torch.tensor([0.0, 0.0, -0.75]), z_scale=0.15, c_scale=0.05)

        # New batch at the SAME z_slow ONLY covers stand + vx (NO vy, NO wz — realistic deadband |vy|,|wz| < 0.04!)
        zn_st, cn_st, tr_st, tm_st = _make_cluster(gen, 3, 60, z_dyn, torch.tensor([0.0, 0.0, 0.0]), z_scale=0.15, c_scale=0.015)
        zn_vx, cn_vx, tr_vx, tm_vx = _make_cluster(gen, 3, 60, z_dyn, torch.tensor([0.65, 0.0, 0.0]), z_scale=0.15, c_scale=0.05)
        cn_vx[:, 1:] *= 0.25  # pure vx trajectory has zero lateral/yaw command beyond deadband
        z_new = torch.cat([zn_st, zn_vx], dim=0)
        c_new = torch.cat([cn_st, cn_vx], dim=0)
        tr_new = torch.cat([tr_st, tr_vx + 3], dim=0)
        tm_new = torch.cat([tm_st, tm_vx], dim=0)

        z_hist = torch.cat([zh_st, zh_vx, zh_vyl, zh_vyr, zh_wzl, zh_wzr], dim=0)
        c_hist = torch.cat([ch_st, ch_vx, ch_vyl, ch_vyr, ch_wzl, ch_wzr], dim=0)
        res = compute_self_calibrated_coverage_and_ratios(
            z_new=z_new, c_new=c_new, traj_new=tr_new, time_new=tm_new, stats=stats,
            z_hist=z_hist, c_hist=c_hist,
        )
        w_h = res["w_hist"]
        p_ov = res["p_overlap_hist"]
        w_cov = float(w_h[:200].mean().item())
        w_vy = float(w_h[200:400].mean().item())
        w_wz = float(w_h[400:600].mean().item())
        self.assertLess(w_cov, 0.5, f"Covered stand+vx should be unanchored (<0.5), got {w_cov:.3f}")
        self.assertGreaterEqual(w_vy, 1.5, f"Uncovered vy lateral MUST stay protected (>=1.5), got {w_vy:.3f}")
        self.assertGreaterEqual(w_wz, 1.5, f"Uncovered wz turning MUST stay protected (>=1.5), got {w_wz:.3f}")

        # Graduation peak a_ref protection must preserve vy & wz bit-identically!
        old_aref = torch.randn((z_hist.shape[0], 22), generator=gen)
        new_aref = torch.randn((z_hist.shape[0], 22), generator=gen)
        upd_aref, _, _ = apply_peak_aref_protection(old_aref, new_aref, p_ov, overlap_threshold=0.5)
        self.assertTrue(
            torch.equal(upd_aref[200:], old_aref[200:]),
            "Uncovered historical vy & wz a_ref must be preserved bit-identically on graduation!",
        )

    def test_twin_pair_symmetric_weights_bit_identical(self) -> None:
        """Even with intentionally skewed base_whitening stats, (orig, mir) twins must receive bit-identical
        d_hist, p_overlap_hist, w_hist, v_hist, and v_new."""
        gen = torch.Generator().manual_seed(606)
        stats = BaseWhiteningStats(
            z_mean=torch.linspace(-0.3, 0.4, 16),
            z_std=torch.linspace(0.5, 1.5, 16),
            c_mean=torch.tensor([0.12, 0.18, -0.15]),  # Intentionally asymmetric vy/wz mean!
            c_std=torch.tensor([0.40, 0.25, 0.45]),
            sigma_base_50=0.35,
            sigma_base_95=0.75,
        )

        # Build 2x mirrored new pool (2 orig trajs + 2 mir trajs) and hist pool (2 orig + 2 mir)
        n_orig = 2
        t_len = 50
        z_no = torch.randn((n_orig * t_len, 16), generator=gen) * 0.4
        c_no = torch.randn((n_orig * t_len, 3), generator=gen) * torch.tensor([0.4, 0.2, 0.3]) + torch.tensor([0.3, 0.15, 0.1])
        z_nm = z_no.clone(); z_nm[:, 1::2] = -z_nm[:, 1::2]
        c_nm = c_no * torch.tensor([1.0, -1.0, -1.0])
        z_new = torch.cat([z_no, z_nm], dim=0)
        c_new = torch.cat([c_no, c_nm], dim=0)
        bb_new = torch.arange(2 * n_orig).repeat_interleave(t_len)
        tt_new = torch.arange(t_len).repeat(2 * n_orig)
        partner_new = build_mir2x_pair_partner(bb_new, tt_new, n_orig)

        z_ho = torch.randn((n_orig * t_len, 16), generator=gen) * 0.4 + 1.2
        c_ho = torch.randn((n_orig * t_len, 3), generator=gen) * torch.tensor([0.4, 0.3, 0.4]) + torch.tensor([-0.2, 0.35, -0.25])
        z_hm = z_ho.clone(); z_hm[:, 1::2] = -z_hm[:, 1::2]
        c_hm = c_ho * torch.tensor([1.0, -1.0, -1.0])
        z_hist = torch.cat([z_ho, z_hm], dim=0)
        c_hist = torch.cat([c_ho, c_hm], dim=0)
        bb_hist = torch.arange(2 * n_orig).repeat_interleave(t_len)
        tt_hist = torch.arange(t_len).repeat(2 * n_orig)
        partner_hist = build_mir2x_pair_partner(bb_hist, tt_hist, n_orig)

        res = compute_self_calibrated_coverage_and_ratios(
            z_new=z_new,
            c_new=c_new,
            traj_new=bb_new % n_orig,
            time_new=tt_new,
            stats=stats,
            z_hist=z_hist,
            c_hist=c_hist,
            new_pair_partner=partner_new,
            hist_pair_partner=partner_hist,
        )
        half = n_orig * t_len
        for key in ("d_hist", "p_overlap_hist", "w_hist", "v_hist", "v_new"):
            t = res[key]
            self.assertTrue(torch.equal(t[:half], t[half:]), f"{key} must be bit-identical across (orig, mir) twins!")

    def test_factorized_zc_separates_different_payload_same_cmd_and_protects_orthogonal_axis(self) -> None:
        """Factorized `(z_slow, cmd)` calibration:
          1. Command diversity across `nominal_unloaded` sessions MUST NOT pollute physical `sigma_base_95`.
          2. Different `z_slow` payload + IDENTICAL velocity command -> low p_overlap, protected (`w_i >= 1.5`).
          3. Same `z_slow` payload + IDENTICAL velocity command -> high p_overlap, unlocked (`w_i < 0.5`).
          4. Same `z_slow` payload + UNCOLLECTED orthogonal command (`vy` / `wz`) -> protected (`w_i >= 1.5`).
        """
        gen = torch.Generator().manual_seed(707)
        # Base pool with wide cmd spread
        z_base = torch.randn((480, 16), generator=gen)
        c_base = torch.randn((480, 3), generator=gen) * torch.tensor([0.45, 0.25, 0.45])
        # Nominal unloaded sessions: tight z_slow, BUT each trajectory walks in a totally different direction!
        zu_parts, cu_parts, tru_parts, tmu_parts = [], [], [], []
        dirs = [
            torch.tensor([+0.9, 0.0, 0.0]),
            torch.tensor([-0.7, 0.0, 0.0]),
            torch.tensor([0.0, +0.5, 0.0]),
            torch.tensor([0.0, 0.0, +0.9]),
        ]
        for ti, dvec in enumerate(dirs):
            z_i, c_i, _, tm_i = _make_cluster(gen, 1, 80, torch.zeros(16), dvec, z_scale=0.18, c_scale=0.05)
            zu_parts.append(z_i)
            cu_parts.append(c_i)
            tru_parts.append(torch.full((80,), ti, dtype=torch.long))
            tmu_parts.append(tm_i)
        stats = fit_base_whitening_stats(
            z_base,
            c_base,
            z_slow_unloaded=torch.cat(zu_parts, dim=0),
            c_cmd_unloaded=torch.cat(cu_parts, dim=0),
            traj_ids_unloaded=torch.cat(tru_parts, dim=0),
            time_ids_unloaded=torch.cat(tmu_parts, dim=0),
        )
        # Pure d_z floor MUST stay tight (< 0.5) despite huge cross-session command differences!
        self.assertLess(stats.sigma_base_95, 0.50, f"Command diversity polluted sigma_base_95={stats.sigma_base_95}")

        z_left = torch.zeros(16); z_left[0] = +2.2; z_left[1] = -1.5
        z_front = torch.zeros(16); z_front[2] = +2.2; z_front[3] = +1.5  # Different physical payload!

        # New batch: left payload walking forward vx=+0.6 & stand
        zn_f, cn_f, tr_f, tm_f = _make_cluster(gen, 3, 60, z_left, torch.tensor([+0.6, 0.0, 0.0]), z_scale=0.16, c_scale=0.04)
        zn_s, cn_s, tr_s, tm_s = _make_cluster(gen, 3, 60, z_left, torch.tensor([0.0, 0.0, 0.0]), z_scale=0.16, c_scale=0.04)
        z_new = torch.cat([zn_f, zn_s], dim=0)
        c_new = torch.cat([cn_f, cn_s], dim=0)
        tr_new = torch.cat([tr_f, tr_s + 3], dim=0)
        tm_new = torch.cat([tm_f, tm_s], dim=0)

        # Historical groups:
        #   (A) Different payload (front) + IDENTICAL vx=+0.6 command -> MUST stay protected!
        zh_diff_z, ch_diff_z, _, _ = _make_cluster(gen, 2, 50, z_front, torch.tensor([+0.6, 0.0, 0.0]), z_scale=0.16, c_scale=0.04)
        #   (B) Same payload (left) + IDENTICAL vx=+0.6 command -> MUST unlock!
        zh_same_zc, ch_same_zc, _, _ = _make_cluster(gen, 2, 50, z_left, torch.tensor([+0.6, 0.0, 0.0]), z_scale=0.16, c_scale=0.04)
        #   (C) Same payload (left) + UNCOLLECTED orthogonal vy=+0.45 / wz=+0.75 -> MUST stay protected!
        zh_orth_vy, ch_orth_vy, _, _ = _make_cluster(gen, 2, 50, z_left, torch.tensor([0.0, +0.45, 0.0]), z_scale=0.16, c_scale=0.04)
        zh_orth_wz, ch_orth_wz, _, _ = _make_cluster(gen, 2, 50, z_left, torch.tensor([0.0, 0.0, +0.75]), z_scale=0.16, c_scale=0.04)

        res = compute_self_calibrated_coverage_and_ratios(
            z_new=z_new,
            c_new=c_new,
            traj_new=tr_new,
            time_new=tm_new,
            stats=stats,
            z_hist=torch.cat([zh_diff_z, zh_same_zc, zh_orth_vy, zh_orth_wz], dim=0),
            c_hist=torch.cat([ch_diff_z, ch_same_zc, ch_orth_vy, ch_orth_wz], dim=0),
        )
        self.assertEqual(res["metric_version"], "factorized_zc_v3")
        self.assertAlmostEqual(res["q50_c"], 0.40, places=4)
        self.assertAlmostEqual(res["q95_c"], 1.00, places=4)
        w = res["w_hist"]
        w_diff_z = float(w[0:100].mean().item())
        w_same_zc = float(w[100:200].mean().item())
        w_orth_vy = float(w[200:300].mean().item())
        w_orth_wz = float(w[300:400].mean().item())
        self.assertGreaterEqual(w_diff_z, 1.5, f"Different payload + same cmd MUST stay protected (>=1.5), got {w_diff_z:.3f}")
        self.assertLess(w_same_zc, 0.5, f"Same payload + same cmd MUST unlock (<0.5), got {w_same_zc:.3f}")
        self.assertGreaterEqual(w_orth_vy, 1.5, f"Same payload + orthogonal vy MUST stay protected (>=1.5), got {w_orth_vy:.3f}")
        self.assertGreaterEqual(w_orth_wz, 1.5, f"Same payload + orthogonal wz MUST stay protected (>=1.5), got {w_orth_wz:.3f}")

    def test_cross_chunk_knn_inv_density_upweights_scarce_subtrajectory_and_clamps_outliers(self) -> None:
        """Mechanism M2 verification:
          1. Excludes same `(orig_traj, rts_chunk_id)` & `+-50` frames so a scarce sub-action (e.g. 60 frames
             at a distinct command) is automatically upweighted >= 2.5x over an 800-frame dense majority
             without any task/direction prior.
          2. Exact bit-identical weights across `(orig, mir)` twins via `pair_partner`.
          3. Isolated extreme outlier is upper-clamped to `<= 5.0 * median(v)`.
        """
        gen = torch.Generator().manual_seed(909)
        z_base = torch.randn((400, 16), generator=gen)
        c_base = torch.randn((400, 3), generator=gen) * torch.tensor([0.5, 0.25, 0.5])
        stats = fit_base_whitening_stats(z_base, c_base)

        z_mu = torch.zeros(16)
        z_mu[0] = 1.5
        # 10 dense trajectories x 80 frames (800 orig frames) at cmd=[+0.6, 0, 0]
        zd, cd, trd, tmd = _make_cluster(gen, 10, 80, z_mu, torch.tensor([+0.6, 0.0, 0.0]), z_scale=0.12, c_scale=0.05)
        ckd = trd + 1
        # 1 scarce trajectory x 60 frames at distinct cmd=[-0.4, 0, 0] (only ~7% of orig frames!)
        zs, cs, trs, tms = _make_cluster(gen, 1, 60, z_mu, torch.tensor([-0.4, 0.0, 0.0]), z_scale=0.12, c_scale=0.05)
        trs = trs + 10
        cks = torch.full((60,), 101, dtype=torch.long)
        # 1 extreme outlier trajectory x 20 frames far away in z_slow
        z_out_mu = torch.zeros(16); z_out_mu[5] = 15.0
        zo, co, tro, tmo = _make_cluster(gen, 1, 20, z_out_mu, torch.tensor([0.0, 0.5, 0.0]), z_scale=0.05, c_scale=0.02)
        tro = tro + 11
        cko = torch.full((20,), 202, dtype=torch.long)

        z_o = torch.cat([zd, zs, zo], dim=0)
        c_o = torch.cat([cd, cs, co], dim=0)
        tr_o = torch.cat([trd, trs, tro], dim=0)
        tm_o = torch.cat([tmd, tms, tmo], dim=0)
        ck_o = torch.cat([ckd, cks, cko], dim=0)
        half = int(z_o.shape[0])

        # Build mir2x twins sharing orig_traj_ids & chunk_ids
        z_m = z_o.clone()
        c_m = c_o.clone(); c_m[:, 1:] = -c_m[:, 1:]
        z_all = torch.cat([z_o, z_m], dim=0)
        c_all = torch.cat([c_o, c_m], dim=0)
        tr_all = torch.cat([tr_o, tr_o], dim=0)
        tm_all = torch.cat([tm_o, tm_o], dim=0)
        ck_all = torch.cat([ck_o, ck_o], dim=0)
        partner = torch.cat([torch.arange(half, 2 * half), torch.arange(0, half)], dim=0)

        v = compute_cross_chunk_knn_inv_density(
            z_all,
            c_all,
            stats,
            orig_traj_ids=tr_all,
            time_ids=tm_all,
            chunk_ids=ck_all,
            pair_partner=partner,
            k=16,
            min_time_sep=50,
            power=2.0,
            clip_low_ratio=0.2,
            clip_high_ratio=5.0,
        )
        # 1. Exact twin-pair symmetry
        self.assertTrue(torch.equal(v[:half], v[half:]), "M2 weights must be bit-identical across (orig, mir) twins!")
        # 2. Scarce sub-trajectory upweighted >= 2.5x vs dense majority
        v_dense = float(v[:800].mean().item())
        v_scarce = float(v[800:860].mean().item())
        ratio = v_scarce / max(v_dense, 1e-8)
        self.assertGreaterEqual(ratio, 2.5, f"Expected scarce/dense M2 ratio >= 2.5, got {ratio:.2f}")
        # 3. Outlier upper clamp <= 5.0 * median
        v_med = float(torch.quantile(v, 0.50).item())
        self.assertLessEqual(float(v.max().item()), 5.0 * v_med + 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
