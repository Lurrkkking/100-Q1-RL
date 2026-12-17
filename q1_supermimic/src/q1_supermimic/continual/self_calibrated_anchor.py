"""General Task-Free Continual Learning: Self-Calibrated Joint Coverage Soft-Anchoring & K_eff Ratio.

Strictly task-free and load-agnostic:
  - Uses ONLY fixed base-pool whitening statistics (`Old-6 + nominal_anchor`) to normalize
    `(z_slow [16D], c_cmd [3D])` into a balanced 19D joint coverage space with orthogonal
    command-axis anti-dilution protection:
        D^2(i, j) = mean((z_tilde_i - z_tilde_j)^2)
                    + 0.25 * mean((c_tilde_i - c_tilde_j)^2)
                    + 0.75 * max_axis((c_tilde_i - c_tilde_j)^2)
  - Self-calibrates distance scale `(q50, q95, sigma_self)` directly from the current new batch's
    cross-trajectory (or >= 100-tick separated) k-NN (k=16) distance distribution, floored by the
    base unloaded pool's cross-trajectory quantiles `(sigma_base_50, sigma_base_95)`.
  - Enforces exact bilateral twin-pair symmetry on `(orig, mir)` pairs (`d_pair = 0.5*(d_orig + d_mir)`,
    `v_pair = 0.5*(v_orig + v_mir)`) so left/right twins receive bit-identical `v_i`, `p_overlap_i`, and `w_i`.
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

FACTORIZED_ZC_METRIC_VERSION = "factorized_zc_v3"
ORTH_CMD_METRIC_VERSION = FACTORIZED_ZC_METRIC_VERSION
DEFAULT_CMD_MEAN_WEIGHT = 0.25
DEFAULT_CMD_MAX_WEIGHT = 0.75
DEFAULT_CMD_Q50 = 0.40
DEFAULT_CMD_Q95 = 1.00
DEFAULT_CMD_SIGMA = (DEFAULT_CMD_Q95 - DEFAULT_CMD_Q50) / 1.645


@dataclass
class BaseWhiteningStats:
    """Fixed whitening statistics fitted ONCE on base pools (`Old-6 + nominal_anchor`)."""

    z_mean: torch.Tensor  # [16]
    z_std: torch.Tensor   # [16]
    c_mean: torch.Tensor  # [3]
    c_std: torch.Tensor   # [3]
    sigma_base_50: float
    sigma_base_95: float
    metric_version: str = ORTH_CMD_METRIC_VERSION

    def to(self, device: str | torch.device) -> "BaseWhiteningStats":
        return BaseWhiteningStats(
            z_mean=self.z_mean.to(device=device, dtype=torch.float32),
            z_std=self.z_std.to(device=device, dtype=torch.float32),
            c_mean=self.c_mean.to(device=device, dtype=torch.float32),
            c_std=self.c_std.to(device=device, dtype=torch.float32),
            sigma_base_50=float(self.sigma_base_50),
            sigma_base_95=float(self.sigma_base_95),
            metric_version=str(self.metric_version),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_version": str(self.metric_version),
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
            metric_version=str(d.get("metric_version", "legacy_l2_v1")),
        )


def normalize_joint_features(
    z_slow: torch.Tensor,
    c_cmd: torch.Tensor,
    stats: BaseWhiteningStats,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map `(z_slow [N, D_z], c_cmd [N, D_c])` -> `(z_scaled [N, D_z], c_tilde [N, D_c])` such that:
      - `||z_scaled_i - z_scaled_j||_2^2 == mean((z_tilde_i - z_tilde_j)^2)`
      - `c_tilde = (c_cmd - c_mean) / c_std`
    """
    dev = z_slow.device
    z_m = stats.z_mean.to(dev, dtype=torch.float32)
    z_s = stats.z_std.to(dev, dtype=torch.float32).clamp_min(1e-4)
    c_m = stats.c_mean.to(dev, dtype=torch.float32)
    c_s = stats.c_std.to(dev, dtype=torch.float32).clamp_min(1e-4)

    dz = int(z_slow.shape[-1])
    z_scaled = ((z_slow.float() - z_m) / z_s) * (1.0 / math.sqrt(max(dz, 1)))
    c_tilde = (c_cmd.float() - c_m) / c_s
    return z_scaled, c_tilde


def encode_joint_features(
    z_slow: torch.Tensor,
    c_cmd: torch.Tensor,
    stats: BaseWhiteningStats,
    *,
    cmd_weight: float = 0.5,
) -> torch.Tensor:
    """Legacy concatenated Euclidean joint vector (retained for backward-compatible callers)."""
    z_scaled, c_tilde = normalize_joint_features(z_slow, c_cmd, stats)
    dc = int(c_tilde.shape[-1])
    return torch.cat(
        [
            z_scaled,
            c_tilde * math.sqrt(float(cmd_weight) / max(dc, 1)),
        ],
        dim=-1,
    )


def build_mir2x_pair_partner(
    bb: torch.Tensor,
    tt: torch.Tensor,
    n_orig_trajs: int,
) -> torch.Tensor:
    """Return twin-partner index `partner[i]` for every valid start `(bb[i], tt[i])` in a 2x mirrored pool.

    For `b < n_orig_trajs`, partner is `(b + n_orig_trajs, t)`; for `b >= n_orig_trajs`, partner is
    `(b - n_orig_trajs, t)`. If a start has no partner present in `(bb, tt)`, `partner[i] = i`.
    """
    n = int(bb.numel())
    dev = bb.device
    if n == 0 or int(n_orig_trajs) <= 0:
        return torch.arange(n, dtype=torch.long, device=dev)
    n_orig = int(n_orig_trajs)
    t_stride = int(tt.max().item()) + 2
    bb_l = bb.long()
    tt_l = tt.long()
    keys = bb_l * t_stride + tt_l
    partner_b = torch.where(bb_l < n_orig, bb_l + n_orig, bb_l - n_orig)
    partner_keys = partner_b * t_stride + tt_l
    order = torch.argsort(keys)
    sorted_keys = keys[order]
    pos = torch.searchsorted(sorted_keys, partner_keys).clamp(0, n - 1)
    matched = sorted_keys[pos] == partner_keys
    self_idx = torch.arange(n, dtype=torch.long, device=dev)
    return torch.where(matched, order[pos], self_idx)


def _select_ref_indices(
    n: int,
    max_ref: int,
    device: torch.device,
    pair_partner: torch.Tensor | None = None,
) -> torch.Tensor:
    """Uniformly subsample up to `max_ref` indices, preserving exact `(orig, mir)` twin pairs when provided."""
    if n <= max_ref:
        return torch.arange(n, dtype=torch.long, device=device)
    if pair_partner is not None and int(pair_partner.numel()) == n:
        p = pair_partner.to(device=device, dtype=torch.long)
        idx_all = torch.arange(n, dtype=torch.long, device=device)
        # Canonical half: `i < p[i]` for true twin pairs, plus unpaired self-entries `i == p[i]`
        pair_orig = idx_all[idx_all < p]
        if int(pair_orig.numel()) > 0:
            half_lim = max(1, int(max_ref) // 2)
            if int(pair_orig.numel()) > half_lim:
                step = max(1, int(pair_orig.numel()) // half_lim)
                pair_orig = pair_orig[::step][:half_lim]
            return torch.cat([pair_orig, p[pair_orig]], dim=0)
    step = max(1, n // max_ref)
    return torch.arange(0, n, step, device=device, dtype=torch.long)[:max_ref]


def _chunked_cmd_dist2(
    cq: torch.Tensor,
    cr: torch.Tensor,
    *,
    cmd_mean_weight: float = DEFAULT_CMD_MEAN_WEIGHT,
    cmd_max_weight: float = DEFAULT_CMD_MAX_WEIGHT,
) -> torch.Tensor:
    """Compute orthogonal-command-protected squared command distance matrix `[C, M]`:
        d_c^2(i, j) = cmd_mean_weight * mean((c_tilde_i - c_tilde_j)^2)
                      + cmd_max_weight * max_axis((c_tilde_i - c_tilde_j)^2)
    """
    dc = int(cq.shape[-1])
    if dc <= 0:
        return torch.zeros((cq.shape[0], cr.shape[0]), dtype=cq.dtype, device=cq.device)
    dc2_sum = torch.zeros((cq.shape[0], cr.shape[0]), dtype=cq.dtype, device=cq.device)
    dc2_max = torch.zeros((cq.shape[0], cr.shape[0]), dtype=cq.dtype, device=cq.device)
    for ax in range(dc):
        diff2 = (cq[:, ax : ax + 1] - cr[:, ax : ax + 1].T).pow(2)
        dc2_sum = dc2_sum + diff2
        dc2_max = torch.maximum(dc2_max, diff2)
    dc2_mean = dc2_sum / float(dc)
    return (float(cmd_mean_weight) * dc2_mean + float(cmd_max_weight) * dc2_max).clamp_min(0.0)


def _chunked_joint_dist2(
    zq: torch.Tensor,
    cq: torch.Tensor | None,
    zr: torch.Tensor,
    cr: torch.Tensor | None,
    *,
    cmd_mean_weight: float = DEFAULT_CMD_MEAN_WEIGHT,
    cmd_max_weight: float = DEFAULT_CMD_MAX_WEIGHT,
) -> torch.Tensor:
    """Compute squared distance matrix `[C, M]` (pure `d_z^2` when `cq/cr` are None, else `d_z^2 + d_c^2`)."""
    dz2 = torch.cdist(zq, zr, p=2).pow(2)
    if cq is None or cr is None or int(cq.shape[-1]) <= 0:
        return dz2.clamp_min(0.0)
    return (dz2 + _chunked_cmd_dist2(cq, cr, cmd_mean_weight=cmd_mean_weight, cmd_max_weight=cmd_max_weight)).clamp_min(0.0)


@torch.no_grad()
def _chunked_factorized_max_overlap(
    z_query: torch.Tensor,
    c_query: torch.Tensor,
    z_ref: torch.Tensor,
    c_ref: torch.Tensor,
    *,
    q50_z: float,
    sigma_z: float,
    q50_c: float = DEFAULT_CMD_Q50,
    sigma_c: float = DEFAULT_CMD_SIGMA,
    chunk_size: int = 1024,
    cmd_mean_weight: float = DEFAULT_CMD_MEAN_WEIGHT,
    cmd_max_weight: float = DEFAULT_CMD_MAX_WEIGHT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact same-neighbor factorized overlap probability:
        p_overlap(i) = max_{j in ref} [ p_z(d_z(i, j)) * p_c(d_c(i, j)) ]
    together with pure physical nearest-neighbor distance `min_j d_z(i, j)`.
    """
    nq = int(z_query.shape[0])
    nr = int(z_ref.shape[0])
    if nq == 0 or nr == 0:
        z0 = torch.zeros((nq,), dtype=torch.float32, device=z_query.device)
        return z0, z0.clone()

    inv_sz = 1.0 / max(float(sigma_z), 1e-4)
    inv_sc = 1.0 / max(float(sigma_c), 1e-4)
    q50_zf = float(q50_z)
    q50_cf = float(q50_c)

    p_out = torch.empty((nq,), dtype=torch.float32, device=z_query.device)
    dz_min_out = torch.empty((nq,), dtype=torch.float32, device=z_query.device)
    for i0 in range(0, nq, chunk_size):
        i1 = min(nq, i0 + chunk_size)
        dz = torch.cdist(z_query[i0:i1], z_ref, p=2).clamp_min(0.0)
        dc = torch.sqrt(
            _chunked_cmd_dist2(
                c_query[i0:i1],
                c_ref,
                cmd_mean_weight=cmd_mean_weight,
                cmd_max_weight=cmd_max_weight,
            ).clamp_min(0.0)
        )
        ex_z = (dz - q50_zf).clamp_min(0.0) * inv_sz
        ex_c = (dc - q50_cf).clamp_min(0.0) * inv_sc
        # p_z(d_z) * p_c(d_c) == exp(-0.5 * (ex_z^2 + ex_c^2))
        p_joint = torch.exp(-0.5 * (ex_z.pow(2) + ex_c.pow(2)))
        p_out[i0:i1] = p_joint.max(dim=1).values
        dz_min_out[i0:i1] = dz.min(dim=1).values
    return p_out, dz_min_out


@torch.no_grad()
def _chunked_knn_mean_dist(
    z_query: torch.Tensor,
    c_query: torch.Tensor | None,
    z_ref: torch.Tensor,
    c_ref: torch.Tensor | None,
    *,
    k: int = 16,
    q_traj_ids: torch.Tensor | None = None,
    r_traj_ids: torch.Tensor | None = None,
    q_time_ids: torch.Tensor | None = None,
    r_time_ids: torch.Tensor | None = None,
    min_time_sep: int = 100,
    chunk_size: int = 1024,
    cmd_mean_weight: float = DEFAULT_CMD_MEAN_WEIGHT,
    cmd_max_weight: float = DEFAULT_CMD_MAX_WEIGHT,
) -> torch.Tensor:
    """Exact chunked GPU k-NN mean joint distance with optional cross-trajectory / temporal exclusion."""
    nq = int(z_query.shape[0])
    nr = int(z_ref.shape[0])
    if nq == 0 or nr == 0:
        return torch.zeros((nq,), dtype=torch.float32, device=z_query.device)

    use_cross_traj = (
        q_traj_ids is not None
        and r_traj_ids is not None
        and int(torch.unique(r_traj_ids).numel()) >= 2
    )
    use_time_sep = (not use_cross_traj) and (q_time_ids is not None) and (r_time_ids is not None)
    eff_k = max(1, min(int(k), nr - (1 if (q_traj_ids is r_traj_ids and nr > 1) else 0)))

    out = torch.empty((nq,), dtype=torch.float32, device=z_query.device)
    inf_val = torch.tensor(float("inf"), dtype=torch.float32, device=z_query.device)
    for i0 in range(0, nq, chunk_size):
        i1 = min(nq, i0 + chunk_size)
        d2 = _chunked_joint_dist2(
            z_query[i0:i1],
            c_query[i0:i1] if c_query is not None else None,
            z_ref,
            c_ref,
            cmd_mean_weight=cmd_mean_weight,
            cmd_max_weight=cmd_max_weight,
        )
        dmat = torch.sqrt(d2.clamp_min(0.0))  # [C, nr]
        if use_cross_traj:
            assert q_traj_ids is not None and r_traj_ids is not None
            same_traj = q_traj_ids[i0:i1].unsqueeze(1) == r_traj_ids.unsqueeze(0)
            valid_cnt = (~same_traj).sum(dim=1)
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
                if q_time_ids is r_time_ids and nr > 1:
                    row_idx = torch.arange(i0, i1, device=z_query.device).unsqueeze(1)
                    col_idx = torch.arange(nr, device=z_query.device).unsqueeze(0)
                    d_self = torch.where(row_idx == col_idx, inf_val, dmat)
                    d_masked = torch.where((valid_cnt < eff_k).unsqueeze(1), d_self, d_masked)
                else:
                    d_masked = torch.where((valid_cnt < eff_k).unsqueeze(1), dmat, d_masked)
            dmat = d_masked

        vals, _ = torch.topk(dmat, k=eff_k, dim=1, largest=False)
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
    cmd_mean_weight: float = DEFAULT_CMD_MEAN_WEIGHT,
    cmd_max_weight: float = DEFAULT_CMD_MAX_WEIGHT,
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

    zu_s, _ = normalize_joint_features(zu, cu, tmp)
    # Calibrate base physical scale `(sigma_base_50, sigma_base_95)` STRICTLY on pure `d_z` via cross-session LOSO 1-NN,
    # eliminating command-distribution contamination of the physical quantile floor!
    d_base = _chunked_knn_mean_dist(
        zu_s,
        None,
        zu_s,
        None,
        k=1,
        q_traj_ids=tu,
        r_traj_ids=tu,
        q_time_ids=ti,
        r_time_ids=ti,
        cmd_mean_weight=cmd_mean_weight,
        cmd_max_weight=cmd_max_weight,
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
        metric_version=FACTORIZED_ZC_METRIC_VERSION,
    )


@torch.no_grad()
def compute_inverse_density_volume_weights(
    z_all: torch.Tensor,
    bandwidth: float,
    *,
    c_all: torch.Tensor | None = None,
    cmd_bandwidth: float = DEFAULT_CMD_Q50,
    pair_partner: torch.Tensor | None = None,
    max_ref_samples: int = 8192,
    clip_low_ratio: float = 0.02,
    clip_high_ratio: float = 20.0,
    chunk_size: int = 1024,
    cmd_mean_weight: float = DEFAULT_CMD_MEAN_WEIGHT,
    cmd_max_weight: float = DEFAULT_CMD_MAX_WEIGHT,
) -> torch.Tensor:
    """Compute inverse local factorized Parzen density weights `v_i` on `D_hist U D_new` (immune to M-fold flooding).

    Uses matched physical & command bandwidths:
        rho_i = sum_u exp(-0.5 * (d_z(i, u)^2 / bw_z^2 + d_c(i, u)^2 / bw_c^2))
    so duplicating any cluster M times scales `rho_i` by M and keeps total cluster volume invariant.
    """
    n = int(z_all.shape[0])
    if n == 0:
        return torch.zeros((0,), dtype=torch.float32, device=z_all.device)
    bw_z = max(float(bandwidth), 1e-4)
    bw_c = max(float(cmd_bandwidth), 1e-4)
    inv_2bwz2 = -0.5 / (bw_z * bw_z)
    inv_2bwc2 = -0.5 / (bw_c * bw_c)

    if n > max_ref_samples:
        ref_idx = _select_ref_indices(n, max_ref_samples, z_all.device, pair_partner=pair_partner)
        z_ref = z_all[ref_idx]
        c_ref = c_all[ref_idx] if c_all is not None else None
        scale_factor = float(n) / float(z_ref.shape[0])
    else:
        z_ref = z_all
        c_ref = c_all
        scale_factor = 1.0

    rho = torch.empty((n,), dtype=torch.float32, device=z_all.device)
    for i0 in range(0, n, chunk_size):
        i1 = min(n, i0 + chunk_size)
        dz2 = torch.cdist(z_all[i0:i1], z_ref, p=2).pow(2).clamp_min(0.0)
        exponent = dz2 * inv_2bwz2
        if c_all is not None and c_ref is not None and int(c_all.shape[-1]) > 0:
            dc2 = _chunked_cmd_dist2(
                c_all[i0:i1],
                c_ref,
                cmd_mean_weight=cmd_mean_weight,
                cmd_max_weight=cmd_max_weight,
            )
            exponent = exponent + dc2 * inv_2bwc2
        rho[i0:i1] = torch.exp(exponent).sum(dim=1) * scale_factor

    v_raw = 1.0 / rho.clamp_min(1e-6)
    v_med = float(torch.quantile(v_raw, 0.50).item())
    lo = max(1e-9, v_med * float(clip_low_ratio))
    hi = max(lo * 2.0, v_med * float(clip_high_ratio))
    return v_raw.clamp(min=lo, max=hi)


@torch.no_grad()
def compute_cross_chunk_knn_inv_density(
    z_slow: torch.Tensor,
    c_cmd: torch.Tensor,
    stats: BaseWhiteningStats,
    *,
    orig_traj_ids: torch.Tensor,
    time_ids: torch.Tensor,
    chunk_ids: torch.Tensor | None = None,
    pair_partner: torch.Tensor | None = None,
    k: int = 16,
    min_time_sep: int = 50,
    power: float = 2.0,
    clip_low_ratio: float = 0.2,
    clip_high_ratio: float = 5.0,
    max_ref_samples: int = 8192,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Cross-chunk 19D whitened `(z_slow, cmd)` k-NN inverse-density sampling weights (Mechanism M2).

    Computes mean distance `d_knn` to the `k` nearest neighbors in 19D whitened `(z_slow, cmd)` space
    while strictly excluding neighbors from:
      - the same `(orig_traj_id, rts_chunk_id)` (eliminating 50 Hz consecutive-frame domination), AND
      - the same `orig_traj_id` within `+-min_time_sep` frames (also excluding self-mirror when
        `orig_traj_id = bb % n_orig`).
    Symmetrizes `d_knn` across `(orig, mir)` twins via `pair_partner`, maps `v_raw = d_knn^power`,
    and clamps to `[clip_low_ratio * median, clip_high_ratio * median]` against isolated outliers.
    """
    n = int(z_slow.shape[0])
    dev = z_slow.device
    if n == 0:
        return torch.zeros((0,), dtype=torch.float32, device=dev)

    zs, ct = normalize_joint_features(z_slow, c_cmd, stats)
    tr = orig_traj_ids.to(device=dev, dtype=torch.long)
    tm = time_ids.to(device=dev, dtype=torch.long)
    ck = (tr * 100000 + chunk_ids.to(device=dev, dtype=torch.long)) if chunk_ids is not None else None

    if n > max_ref_samples:
        p_long = (
            pair_partner.to(device=dev, dtype=torch.long)
            if (pair_partner is not None and int(pair_partner.numel()) == n)
            else None
        )
        ridx = _select_ref_indices(n, max_ref_samples, dev, pair_partner=p_long)
    else:
        ridx = torch.arange(n, dtype=torch.long, device=dev)

    zr, cr, tr_r, tm_r = zs[ridx], ct[ridx], tr[ridx], tm[ridx]
    ck_r = ck[ridx] if ck is not None else None
    nr = int(zr.shape[0])
    eff_k = max(1, min(int(k), nr - 1)) if nr > 1 else 1

    d_knn = torch.empty((n,), dtype=torch.float32, device=dev)
    inf_val = torch.tensor(float("inf"), dtype=torch.float32, device=dev)

    for i0 in range(0, n, chunk_size):
        i1 = min(n, i0 + chunk_size)
        dmat = torch.sqrt(_chunked_joint_dist2(zs[i0:i1], ct[i0:i1], zr, cr).clamp_min(0.0))
        same_tr = tr[i0:i1].unsqueeze(1) == tr_r.unsqueeze(0)
        near_t = (tm[i0:i1].unsqueeze(1) - tm_r.unsqueeze(0)).abs() <= int(min_time_sep)
        excl = same_tr & near_t
        if ck is not None and ck_r is not None:
            excl = excl | (ck[i0:i1].unsqueeze(1) == ck_r.unsqueeze(0))

        valid_cnt = (~excl).sum(dim=1)
        d_masked = torch.where(excl, inf_val, dmat)
        # Safe fallback for tiny synthetic pools with < eff_k points outside the same chunk
        if (valid_cnt < eff_k).any():
            excl_t = same_tr & near_t
            vc_t = (~excl_t).sum(dim=1)
            d_fb = torch.where(excl_t, inf_val, dmat)
            if (vc_t < eff_k).any():
                d_fb = torch.where((vc_t < eff_k).unsqueeze(1), dmat, d_fb)
            d_masked = torch.where((valid_cnt < eff_k).unsqueeze(1), d_fb, d_masked)

        vals, _ = torch.topk(d_masked, k=eff_k, dim=1, largest=False)
        fin = torch.isfinite(vals)
        safe = torch.where(fin, vals, torch.zeros_like(vals))
        d_knn[i0:i1] = safe.sum(dim=1) / fin.float().sum(dim=1).clamp_min(1.0)

    if pair_partner is not None and int(pair_partner.numel()) == n:
        p = pair_partner.to(device=dev, dtype=torch.long)
        d_knn = 0.5 * (d_knn + d_knn[p])

    v_raw = d_knn.clamp_min(1e-4).pow(float(power))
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
    new_pair_partner: torch.Tensor | None = None,
    hist_pair_partner: torch.Tensor | None = None,
    k: int = 1,
    max_new_ref: int = 4096,
    cmd_mean_weight: float = DEFAULT_CMD_MEAN_WEIGHT,
    cmd_max_weight: float = DEFAULT_CMD_MAX_WEIGHT,
    q50_c: float = DEFAULT_CMD_Q50,
    q95_c: float = DEFAULT_CMD_Q95,
) -> dict[str, Any]:
    """Compute factorized `(z_slow, cmd)` self-calibrated coverage, sample-level `(p_overlap_i, w_i, v_i)`,
    effective volume ratio `K_eff`, and continuous 3-slot mixture `(P_base, P_prot, P_act)`.

    1. Physical scale `(q50_z, q95_z, sigma_z)` is self-calibrated STRICTLY on pure `d_z` via cross-session
       LOSO nearest neighbor (k=1), floored by `(sigma_base_50, sigma_base_95)` from `nominal_unloaded`.
    2. Command resolution uses fixed whitened command thresholds `(q50_c=0.40, q95_c=1.00)` with orthogonal
       max-axis protection `d_c = sqrt(0.25*mean(dc^2) + 0.75*max_axis(dc^2))`.
    3. Overlap is computed at the SAME neighbor `j`:
           p_overlap(i) = max_{j in active_new} [ p_z(d_z(i, j)) * p_c(d_c(i, j)) ]
       and strictly symmetrized across `(orig, mir)` twin pairs (`p_pair = 0.5 * (p_orig + p_mir)`).
    """
    dev = z_new.device
    zn_s, cn_t = normalize_joint_features(z_new, c_new, stats)
    n_new = int(zn_s.shape[0])
    new_p = (
        new_pair_partner.to(device=dev, dtype=torch.long)
        if (new_pair_partner is not None and int(new_pair_partner.numel()) == n_new)
        else None
    )

    # Subsample ref for O(N_ref^2) self-calibration if huge, preserving uniform paired trajectory coverage
    if n_new > max_new_ref:
        ridx = _select_ref_indices(n_new, max_new_ref, dev, pair_partner=new_p)
        zn_ref = zn_s[ridx]
        cn_ref = cn_t[ridx]
        tr_ref = traj_new[ridx]
        tm_ref = time_new[ridx]
    else:
        zn_ref = zn_s
        cn_ref = cn_t
        tr_ref = traj_new
        tm_ref = time_new

    # 1. Pure-physical `d_z` cross-session LOSO nearest-neighbor self-calibration floored by base unloaded `d_z`
    d_in_z = _chunked_knn_mean_dist(
        zn_ref,
        None,
        zn_ref,
        None,
        k=1,
        q_traj_ids=tr_ref,
        r_traj_ids=tr_ref,
        q_time_ids=tm_ref,
        r_time_ids=tm_ref,
        cmd_mean_weight=cmd_mean_weight,
        cmd_max_weight=cmd_max_weight,
    )
    q50_z_raw = float(torch.quantile(d_in_z, 0.50).item()) if d_in_z.numel() > 0 else stats.sigma_base_50
    q95_z_raw = float(torch.quantile(d_in_z, 0.95).item()) if d_in_z.numel() > 0 else stats.sigma_base_95
    q50_z = max(q50_z_raw, float(stats.sigma_base_50))
    q95_z = max(q95_z_raw, float(stats.sigma_base_95))
    sigma_z = max((q95_z - q50_z) / 1.645, 0.15 * q50_z, 1e-4)
    q50_cf = float(q50_c)
    q95_cf = float(q95_c)
    sigma_c = max((q95_cf - q50_cf) / 1.645, 1e-4)

    has_hist = z_hist is not None and c_hist is not None and int(z_hist.shape[0]) > 0
    if not has_hist:
        v_new = compute_inverse_density_volume_weights(
            zn_s,
            bandwidth=q50_z,
            c_all=cn_t,
            cmd_bandwidth=q50_cf,
            pair_partner=new_p,
            cmd_mean_weight=cmd_mean_weight,
            cmd_max_weight=cmd_max_weight,
        )
        if new_p is not None:
            v_new = 0.5 * (v_new + v_new[new_p])
        v_act = float(v_new.sum().item())
        return {
            "metric_version": FACTORIZED_ZC_METRIC_VERSION,
            "q50_raw": round(q50_z_raw, 5),
            "q95_raw": round(q95_z_raw, 5),
            "q50": round(q50_z, 5),
            "q95": round(q95_z, 5),
            "sigma_self": round(sigma_z, 5),
            "q50_z": round(q50_z, 5),
            "q95_z": round(q95_z, 5),
            "sigma_z": round(sigma_z, 5),
            "q50_c": round(q50_cf, 5),
            "q95_c": round(q95_cf, 5),
            "sigma_c": round(sigma_c, 5),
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
    zh_s, ch_t = normalize_joint_features(z_hist, c_hist, stats)
    n_hist = int(zh_s.shape[0])
    hist_p = (
        hist_pair_partner.to(device=dev, dtype=torch.long)
        if (hist_pair_partner is not None and int(hist_pair_partner.numel()) == n_hist)
        else None
    )

    # 2. Same-neighbor factorized overlap `max_j [p_z(d_z(i,j)) * p_c(d_c(i,j))]` + twin-pair symmetry
    p_overlap, d_hist = _chunked_factorized_max_overlap(
        zh_s,
        ch_t,
        zn_ref,
        cn_ref,
        q50_z=q50_z,
        sigma_z=sigma_z,
        q50_c=q50_cf,
        sigma_c=sigma_c,
        cmd_mean_weight=cmd_mean_weight,
        cmd_max_weight=cmd_max_weight,
    )
    if hist_p is not None:
        p_overlap = 0.5 * (p_overlap + p_overlap[hist_p])
        d_hist = 0.5 * (d_hist + d_hist[hist_p])
    w_hist = 2.0 * (1.0 - p_overlap)

    # 3. Inverse-density effective volume weights on D_hist U D_new with twin-pair symmetrization
    z_all = torch.cat([zh_s, zn_s], dim=0)
    c_all = torch.cat([ch_t, cn_t], dim=0)
    all_p: torch.Tensor | None = None
    if hist_p is not None or new_p is not None:
        hp = hist_p if hist_p is not None else torch.arange(n_hist, dtype=torch.long, device=dev)
        np_ = (new_p + n_hist) if new_p is not None else (torch.arange(n_new, dtype=torch.long, device=dev) + n_hist)
        all_p = torch.cat([hp, np_], dim=0)
    v_all = compute_inverse_density_volume_weights(
        z_all,
        bandwidth=q50_z,
        c_all=c_all,
        cmd_bandwidth=q50_cf,
        pair_partner=all_p,
        cmd_mean_weight=cmd_mean_weight,
        cmd_max_weight=cmd_max_weight,
    )
    v_hist = v_all[:n_hist]
    v_new = v_all[n_hist:]
    if hist_p is not None:
        v_hist = 0.5 * (v_hist + v_hist[hist_p])
    if new_p is not None:
        v_new = 0.5 * (v_new + v_new[new_p])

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
        "metric_version": FACTORIZED_ZC_METRIC_VERSION,
        "q50_raw": round(q50_z_raw, 5),
        "q95_raw": round(q95_z_raw, 5),
        "q50": round(q50_z, 5),
        "q95": round(q95_z, 5),
        "sigma_self": round(sigma_z, 5),
        "q50_z": round(q50_z, 5),
        "q95_z": round(q95_z, 5),
        "sigma_z": round(sigma_z, 5),
        "q50_c": round(q50_cf, 5),
        "q95_c": round(q95_cf, 5),
        "sigma_c": round(sigma_c, 5),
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
    m_exp = refresh_mask.unsqueeze(-1)
    updated = torch.where(m_exp, new_aref, old_aref)
    n_refreshed = int(refresh_mask.sum().item())
    n_preserved = int((~refresh_mask).sum().item())
    return updated, n_refreshed, n_preserved


__all__ = [
    "BaseWhiteningStats",
    "DEFAULT_CMD_MAX_WEIGHT",
    "DEFAULT_CMD_MEAN_WEIGHT",
    "DEFAULT_CMD_Q50",
    "DEFAULT_CMD_Q95",
    "DEFAULT_CMD_SIGMA",
    "FACTORIZED_ZC_METRIC_VERSION",
    "ORTH_CMD_METRIC_VERSION",
    "apply_peak_aref_protection",
    "build_mir2x_pair_partner",
    "compute_cross_chunk_knn_inv_density",
    "compute_inverse_density_volume_weights",
    "compute_self_calibrated_coverage_and_ratios",
    "encode_joint_features",
    "fit_base_whitening_stats",
    "normalize_joint_features",
]
