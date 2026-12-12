"""General Task-Free Continual Learning: Self-Calibrated Joint Coverage Soft-Anchoring & K_eff Ratio.

Strictly task-free and load-agnostic:
  - Uses ONLY fixed base-pool whitening statistics (`Old-6 + nominal_anchor`) to normalize
    `(z_slow [16D], c_cmd [3D])` into a balanced 19D joint coverage space:
        D^2(i, j) = mean((z_tilde_i - z_tilde_j)^2) + 0.5 * mean((c_tilde_i - c_tilde_j)^2)
  - Self-calibrates distance scale `(q50, q95, sigma_self)` directly from the current new batch's
    cross-trajectory (or >= 100-tick separated) k-NN (k=16) distance distribution, floored by the
    base unloaded pool's cross-trajectory quantiles `(sigma_base_50, sigma_base_95)`.
  - Computes continuous sample-level overlap probability & soft anchor weight:
        p_overlap_i = exp(-0.5 * (max(0, d_i - q50) / sigma_self)^2)
        w_i = 2.0 * (1.0 - p_overlap_i)
  - Computes inverse-density effective volume weights `v_i` on `D_hist U D_new` (immune to
    repeated-collection flooding) and derives continuous 3-slot ratios `(P_base, P_prot, P_act)`
    from `K_eff = V_prot / max(V_act, 1e-6)`.
  - Protects historical peak `a_ref` on graduation: only refreshes `a_ref` for `D_new` and
    covered historical samples (`p_overlap_i > 0.5`, i.e., `w_i < 1.0`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class BaseWhiteningStats:
    """Fixed whitening statistics fitted ONCE on base pools (`Old-6 + nominal_anchor`)."""

    z_mean: torch.Tensor  # [16]
    z_std: torch.Tensor   # [16]
    c_mean: torch.Tensor  # [3]
    c_std: torch.Tensor   # [3]
    sigma_base_50: float
    sigma_base_95: float

    def to(self, device: str | torch.device) -> "BaseWhiteningStats":
        return BaseWhiteningStats(
            z_mean=self.z_mean.to(device=device, dtype=torch.float32),
            z_std=self.z_std.to(device=device, dtype=torch.float32),
            c_mean=self.c_mean.to(device=device, dtype=torch.float32),
            c_std=self.c_std.to(device=device, dtype=torch.float32),
            sigma_base_50=float(self.sigma_base_50),
            sigma_base_95=float(self.sigma_base_95),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "z_mean": [float(x) for x in self.z_mean.detach().cpu().tolist()],
            "z_std": [float(x) for x in self.z_std.detach().cpu().tolist()],
            "c_mean": [float(x) for x in self.c_mean.detach().cpu().tolist()],
            "c_std": [float(x) for x in self.c_std.detach().cpu().tolist()],
            "sigma_base_50": float(self.sigma_base_50),
            "sigma_base_95": float(self.sigma_base_95),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], device: str | torch.device = "cpu") -> "BaseWhiteningStats":
        return cls(
            z_mean=torch.tensor(d["z_mean"], dtype=torch.float32, device=device),
            z_std=torch.tensor(d["z_std"], dtype=torch.float32, device=device).clamp_min(1e-4),
            c_mean=torch.tensor(d["c_mean"], dtype=torch.float32, device=device),
            c_std=torch.tensor(d["c_std"], dtype=torch.float32, device=device).clamp_min(1e-4),
            sigma_base_50=float(d["sigma_base_50"]),
            sigma_base_95=float(d["sigma_base_95"]),
        )


def encode_joint_features(
    z_slow: torch.Tensor,
    c_cmd: torch.Tensor,
    stats: BaseWhiteningStats,
    *,
    cmd_weight: float = 0.5,
) -> torch.Tensor:
    """Map `(z_slow [N, D_z], c_cmd [N, D_c])` -> scaled joint vector `f` such that
    `||f_i - f_j||_2^2 == mean((z_tilde_i - z_tilde_j)^2) + cmd_weight * mean((c_tilde_i - c_tilde_j)^2)`.
    """
    dev = z_slow.device
    z_m = stats.z_mean.to(dev, dtype=torch.float32)
    z_s = stats.z_std.to(dev, dtype=torch.float32).clamp_min(1e-4)
    c_m = stats.c_mean.to(dev, dtype=torch.float32)
    c_s = stats.c_std.to(dev, dtype=torch.float32).clamp_min(1e-4)

    dz = int(z_slow.shape[-1])
    dc = int(c_cmd.shape[-1])
    zt = (z_slow.float() - z_m) / z_s
    ct = (c_cmd.float() - c_m) / c_s
    return torch.cat(
        [
            zt * (1.0 / math.sqrt(max(dz, 1))),
            ct * math.sqrt(float(cmd_weight) / max(dc, 1)),
        ],
        dim=-1,
    )


@torch.no_grad()
def _chunked_knn_mean_dist(
    query: torch.Tensor,
    ref: torch.Tensor,
    *,
    k: int = 16,
    q_traj_ids: torch.Tensor | None = None,
    r_traj_ids: torch.Tensor | None = None,
    q_time_ids: torch.Tensor | None = None,
    r_time_ids: torch.Tensor | None = None,
    min_time_sep: int = 100,
    chunk_size: int = 2048,
) -> torch.Tensor:
    """Exact chunked GPU k-NN mean Euclidean distance with optional cross-trajectory / temporal exclusion."""
    nq = int(query.shape[0])
    nr = int(ref.shape[0])
    if nq == 0 or nr == 0:
        return torch.zeros((nq,), dtype=torch.float32, device=query.device)

    use_cross_traj = (
        q_traj_ids is not None
        and r_traj_ids is not None
        and int(torch.unique(r_traj_ids).numel()) >= 2
    )
    use_time_sep = (not use_cross_traj) and (q_time_ids is not None) and (r_time_ids is not None)
    eff_k = max(1, min(int(k), nr - (1 if (q_traj_ids is r_traj_ids and nr > 1) else 0)))

    out = torch.empty((nq,), dtype=torch.float32, device=query.device)
    inf_val = torch.tensor(float("inf"), dtype=torch.float32, device=query.device)
    for i0 in range(0, nq, chunk_size):
        i1 = min(nq, i0 + chunk_size)
        dmat = torch.cdist(query[i0:i1], ref, p=2)  # [C, nr]
        if use_cross_traj:
            assert q_traj_ids is not None and r_traj_ids is not None
            same_traj = q_traj_ids[i0:i1].unsqueeze(1) == r_traj_ids.unsqueeze(0)
            valid_cnt = (~same_traj).sum(dim=1)
            # If every query has >= eff_k cross-traj neighbors, apply strict cross-traj mask;
            # otherwise fall back row-wise to temporal separation >= min_time_sep.
            d_masked = torch.where(same_traj, inf_val, dmat)
            if (valid_cnt < eff_k).any() and q_time_ids is not None and r_time_ids is not None:
                near_t = (q_time_ids[i0:i1].unsqueeze(1) - r_time_ids.unsqueeze(0)).abs() < int(min_time_sep)
                same_row = same_traj & near_t
                d_fb = torch.where(same_row, inf_val, dmat)
                d_masked = torch.where((valid_cnt < eff_k).unsqueeze(1), d_fb, d_masked)
            dmat = d_masked
        elif use_time_sep:
            assert q_time_ids is not None and r_time_ids is not None
            near_t = (q_time_ids[i0:i1].unsqueeze(1) - r_time_ids.unsqueeze(0)).abs() < int(min_time_sep)
            valid_cnt = (~near_t).sum(dim=1)
            d_masked = torch.where(near_t, inf_val, dmat)
            if (valid_cnt < eff_k).any():
                # Edge fallback for very short synthetic series: only exclude self (exact 0 distance)
                if q_time_ids is r_time_ids and nr > 1:
                    row_idx = torch.arange(i0, i1, device=query.device).unsqueeze(1)
                    col_idx = torch.arange(nr, device=query.device).unsqueeze(0)
                    d_self = torch.where(row_idx == col_idx, inf_val, dmat)
                    d_masked = torch.where((valid_cnt < eff_k).unsqueeze(1), d_self, d_masked)
                else:
                    d_masked = torch.where((valid_cnt < eff_k).unsqueeze(1), dmat, d_masked)
            dmat = d_masked

        vals, _ = torch.topk(dmat, k=eff_k, dim=1, largest=False)
        # Guard against any rare inf entries if nr < eff_k after masking
        fin = torch.isfinite(vals)
        safe_vals = torch.where(fin, vals, torch.zeros_like(vals))
        out[i0:i1] = safe_vals.sum(dim=1) / fin.float().sum(dim=1).clamp_min(1.0)
    return out


@torch.no_grad()
def fit_base_whitening_stats(
    z_slow_base: torch.Tensor,
    c_cmd_base: torch.Tensor,
    *,
    z_slow_unloaded: torch.Tensor | None = None,
    c_cmd_unloaded: torch.Tensor | None = None,
    traj_ids_unloaded: torch.Tensor | None = None,
    time_ids_unloaded: torch.Tensor | None = None,
    k: int = 16,
    max_ref_samples: int = 4096,
) -> BaseWhiteningStats:
    """Fit fixed whitening stats on `Old-6 + nominal_anchor` base pool and base unloaded quantile floor."""
    zf = z_slow_base.float()
    cf = c_cmd_base.float()
    z_mean = zf.mean(dim=0)
    z_std = zf.std(dim=0, unbiased=False).clamp_min(1e-4)
    c_mean = cf.mean(dim=0)
    c_std = cf.std(dim=0, unbiased=False).clamp_min(1e-4)

    tmp = BaseWhiteningStats(z_mean, z_std, c_mean, c_std, sigma_base_50=0.0, sigma_base_95=0.0)
    zu = z_slow_unloaded.float() if z_slow_unloaded is not None else zf
    cu = c_cmd_unloaded.float() if c_cmd_unloaded is not None else cf
    tu = traj_ids_unloaded
    ti = time_ids_unloaded

    n_u = int(zu.shape[0])
    if n_u > max_ref_samples:
        step = max(1, n_u // max_ref_samples)
        idx = torch.arange(0, n_u, step, device=zu.device)[:max_ref_samples]
        zu, cu = zu[idx], cu[idx]
        tu = tu[idx] if tu is not None else None
        ti = ti[idx] if ti is not None else None

    fu = encode_joint_features(zu, cu, tmp)
    d_base = _chunked_knn_mean_dist(
        fu, fu, k=k, q_traj_ids=tu, r_traj_ids=tu, q_time_ids=ti, r_time_ids=ti
    )
    sigma_base_50 = float(torch.quantile(d_base, 0.50).item()) if d_base.numel() > 0 else 0.1
    sigma_base_95 = float(torch.quantile(d_base, 0.95).item()) if d_base.numel() > 0 else 0.2
    return BaseWhiteningStats(
        z_mean=z_mean.detach().cpu(),
        z_std=z_std.detach().cpu(),
        c_mean=c_mean.detach().cpu(),
        c_std=c_std.detach().cpu(),
        sigma_base_50=max(sigma_base_50, 1e-4),
        sigma_base_95=max(sigma_base_95, sigma_base_50 + 1e-4),
    )


@torch.no_grad()
def compute_inverse_density_volume_weights(
    features_all: torch.Tensor,
    bandwidth: float,
    *,
    max_ref_samples: int = 8192,
    clip_low_ratio: float = 0.02,
    clip_high_ratio: float = 20.0,
    chunk_size: int = 2048,
) -> torch.Tensor:
    """Compute inverse local Parzen density weights `v_i` on `D_hist U D_new` (immune to M-fold duplicate flooding).

    For any cluster duplicated M times, `rho_i = sum_u exp(-0.5 * (d(i,u) / bw)^2)` scales by M,
    so `v_i = 1 / rho_i` scales by 1/M and total effective cluster volume `sum_{i in C} v_i` is
    strictly invariant to M (up to robust outlier clipping `[0.02 * med, 20.0 * med]`).
    """
    n = int(features_all.shape[0])
    if n == 0:
        return torch.zeros((0,), dtype=torch.float32, device=features_all.device)
    bw = max(float(bandwidth), 1e-4)
    inv_2bw2 = -0.5 / (bw * bw)

    if n > max_ref_samples:
        step = max(1, n // max_ref_samples)
        ref_idx = torch.arange(0, n, step, device=features_all.device)[:max_ref_samples]
        ref = features_all[ref_idx]
        scale_factor = float(n) / float(ref.shape[0])
    else:
        ref = features_all
        scale_factor = 1.0

    rho = torch.empty((n,), dtype=torch.float32, device=features_all.device)
    for i0 in range(0, n, chunk_size):
        i1 = min(n, i0 + chunk_size)
        d2 = torch.cdist(features_all[i0:i1], ref, p=2).pow(2)
        rho[i0:i1] = torch.exp(d2 * inv_2bw2).sum(dim=1) * scale_factor

    v_raw = 1.0 / rho.clamp_min(1e-6)
    v_med = float(torch.quantile(v_raw, 0.50).item())
    lo = max(1e-9, v_med * float(clip_low_ratio))
    hi = max(lo * 2.0, v_med * float(clip_high_ratio))
    return v_raw.clamp(min=lo, max=hi)


@torch.no_grad()
def compute_self_calibrated_coverage_and_ratios(
    *,
    z_new: torch.Tensor,
    c_new: torch.Tensor,
    traj_new: torch.Tensor,
    time_new: torch.Tensor,
    stats: BaseWhiteningStats,
    z_hist: torch.Tensor | None = None,
    c_hist: torch.Tensor | None = None,
    k: int = 16,
    max_new_ref: int = 4096,
) -> dict[str, Any]:
    """Compute self-calibrated coverage kernel `(q50, q95, sigma_self)`, sample-level `(p_overlap_i, w_i, v_i)`,
    effective volume ratio `K_eff`, and continuous 3-slot mixture `(P_base, P_prot, P_act)`.
    """
    dev = z_new.device
    f_new = encode_joint_features(z_new, c_new, stats)
    n_new = int(f_new.shape[0])

    # Subsample ref for O(N_ref^2) self-calibration if huge, preserving uniform trajectory coverage
    if n_new > max_new_ref:
        step = max(1, n_new // max_new_ref)
        ridx = torch.arange(0, n_new, step, device=dev)[:max_new_ref]
        f_new_ref = f_new[ridx]
        tr_ref = traj_new[ridx]
        tm_ref = time_new[ridx]
    else:
        f_new_ref = f_new
        tr_ref = traj_new
        tm_ref = time_new

    # 1. Self-calibrated cross-trajectory k-NN scale on D_new floored by base unloaded quantiles
    d_in = _chunked_knn_mean_dist(
        f_new_ref,
        f_new_ref,
        k=k,
        q_traj_ids=tr_ref,
        r_traj_ids=tr_ref,
        q_time_ids=tm_ref,
        r_time_ids=tm_ref,
    )
    q50_raw = float(torch.quantile(d_in, 0.50).item()) if d_in.numel() > 0 else stats.sigma_base_50
    q95_raw = float(torch.quantile(d_in, 0.95).item()) if d_in.numel() > 0 else stats.sigma_base_95
    q50 = max(q50_raw, float(stats.sigma_base_50))
    q95 = max(q95_raw, float(stats.sigma_base_95))
    sigma_self = max((q95 - q50) / 1.645, 0.15 * q50, 1e-4)

    has_hist = z_hist is not None and c_hist is not None and int(z_hist.shape[0]) > 0
    if not has_hist:
        v_new = compute_inverse_density_volume_weights(f_new, bandwidth=q50)
        v_act = float(v_new.sum().item())
        return {
            "q50_raw": round(q50_raw, 5),
            "q95_raw": round(q95_raw, 5),
            "q50": round(q50, 5),
            "q95": round(q95, 5),
            "sigma_self": round(sigma_self, 5),
            "V_prot": 0.0,
            "V_act": round(v_act, 5),
            "K_eff": 0.0,
            "P_act": 0.15,
            "P_prot": 0.0,
            "P_base": 0.85,
            "d_hist": torch.zeros((0,), dtype=torch.float32, device=dev),
            "p_overlap_hist": torch.zeros((0,), dtype=torch.float32, device=dev),
            "w_hist": torch.zeros((0,), dtype=torch.float32, device=dev),
            "v_hist": torch.zeros((0,), dtype=torch.float32, device=dev),
            "v_new": v_new,
        }

    assert z_hist is not None and c_hist is not None
    f_hist = encode_joint_features(z_hist, c_hist, stats)
    n_hist = int(f_hist.shape[0])

    # 2. Sample-level distance, overlap probability, and continuous soft anchor weight w_i in [0, 2]
    d_hist = _chunked_knn_mean_dist(f_hist, f_new_ref, k=k)
    excess = (d_hist - q50).clamp_min(0.0)
    p_overlap = torch.exp(-0.5 * (excess / sigma_self).pow(2))
    w_hist = 2.0 * (1.0 - p_overlap)

    # 3. Inverse-density effective volume weights on D_hist U D_new
    f_all = torch.cat([f_hist, f_new], dim=0)
    v_all = compute_inverse_density_volume_weights(f_all, bandwidth=q50)
    v_hist = v_all[:n_hist]
    v_new = v_all[n_hist:]

    # 4. Effective volume ratio K_eff and continuous 3-slot adaptive mixture
    v_prot_t = ((1.0 - p_overlap) * v_hist).sum()
    v_act_t = v_new.sum() + (p_overlap * v_hist).sum()
    v_prot = float(v_prot_t.item())
    v_act = float(v_act_t.item())
    k_eff = v_prot / max(v_act, 1e-6)

    p_act = max(0.10, 0.15 / (1.0 + 0.12 * k_eff))
    p_prot = min(0.35, p_act * k_eff, max(0.0, 0.45 - p_act))
    p_base = 1.0 - p_act - p_prot

    return {
        "q50_raw": round(q50_raw, 5),
        "q95_raw": round(q95_raw, 5),
        "q50": round(q50, 5),
        "q95": round(q95, 5),
        "sigma_self": round(sigma_self, 5),
        "V_prot": round(v_prot, 5),
        "V_act": round(v_act, 5),
        "K_eff": round(k_eff, 5),
        "P_act": round(p_act, 6),
        "P_prot": round(p_prot, 6),
        "P_base": round(p_base, 6),
        "d_hist": d_hist,
        "p_overlap_hist": p_overlap,
        "w_hist": w_hist,
        "v_hist": v_hist,
        "v_new": v_new,
    }


def apply_peak_aref_protection(
    old_aref: torch.Tensor,
    new_aref: torch.Tensor,
    p_overlap: torch.Tensor,
    *,
    overlap_threshold: float = 0.5,
) -> tuple[torch.Tensor, int, int]:
    """Refresh `a_ref` ONLY for historical samples covered by this round (`p_overlap > 0.5`, i.e., `w_i < 1.0`).

    Uncovered samples (`p_overlap <= 0.5`) strictly retain their original graduation `a_ref` bit-identically.
    """
    refresh_mask = p_overlap > float(overlap_threshold)
    # Broadcast [N] or [B, T] against trailing action dim [..., 22]
    m_exp = refresh_mask.unsqueeze(-1)
    updated = torch.where(m_exp, new_aref, old_aref)
    n_refreshed = int(refresh_mask.sum().item())
    n_preserved = int((~refresh_mask).sum().item())
    return updated, n_refreshed, n_preserved


__all__ = [
    "BaseWhiteningStats",
    "apply_peak_aref_protection",
    "compute_inverse_density_volume_weights",
    "compute_self_calibrated_coverage_and_ratios",
    "encode_joint_features",
    "fit_base_whitening_stats",
]
