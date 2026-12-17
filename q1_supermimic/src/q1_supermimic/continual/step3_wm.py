"""Step 3 Multi-Pool Continual World Model Updater with Encoder LR Scaling & Provenance Channel Weights.

Strictly isolated continual-learning WM update helper supporting:
  1. Arbitrary weighted replay pool mixtures (`pool_specs: list[tuple[ExperiencePool, float]]`),
     e.g. 42.5% Old-6 GT + 42.5% Old-6 RTS + 15% Target, or 37.5% GT + 37.5% RTS + 10% RealNom + 15% Target,
     or 37.5% GT + 37.5% RTS + 12.5% Rear + 12.5% FrontColl.
  2. Independent encoder step-size protection (`fast_enc_lr_scale`, `slow_enc_lr_scale`); scale `0.0`
     strictly freezes that encoder (`eval()`, `requires_grad_(False)`, zero Adam/Muon updates).
  3. Conservative `PROVENANCE_REAL_EST` per-channel weights (`real_est_lin_vel_scale=0.25`,
     `real_est_height_scale=0.10`) relative to `SIM_GT` Bryson scales, while keeping `SIM_GT` at 1.0x.
  4. Optional old `SIM_GT` Action-JVP regularization (`lam_jvp=0.05`) using a dedicated RNG.
  5. Pre/Post `it0` drift telemetry: `||dz_fast||_2`, `||dz_slow||_2`, and frozen `Actor0_old_MSE`
     measured strictly on held-out old-6 transitions.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
from supermimic.utils.gencoord_helpers import decompose_rep_state
from tensordict import TensorDict

from q1_supermimic.algo.q1_learners import _build_q1_optimizers, add_encoder_sensor_noise
from q1_supermimic.continual.pool import (
    PROVENANCE_IDS,
    PROVENANCE_REAL_EST,
    STEP_CONVENTION_PRE,
    ExperiencePool,
    sample_bptt_starts,
    sample_wm_slice,
)
from q1_supermimic.continual.trainer import ContinualWMCfg, compute_provenance_weights, rollout_wm_slow_fast


@dataclass
class Step3WMCfg:
    wm_steps: int = 100
    wm_batch: int = 256
    wm_lr: float = 1e-4
    wm_horizon: int = 8
    fast_enc_lr_scale: float = 1.0
    slow_enc_lr_scale: float = 1.0
    # Conservative channel scales for PROVENANCE_REAL_EST samples relative to SIM_GT Bryson weights
    real_est_lin_vel_scale: float = 0.25
    real_est_height_scale: float = 0.10
    sim_gt_root_pos_nominal_error: float = 0.01
    use_confidence_weight: bool = True
    use_validity_mask: bool = True
    lam_jvp: float = 0.05
    jvp_batch: int = 32
    jvp_eps: float = 0.01
    min_age: int = 16
    seed: int = 142
    # Optional Polyak/SWA tail averaging fraction of trainable WM params (0.0 disables).
    # Eliminates last-step constant-LR Muon/Adam oscillation without altering CUDAGraph or gates.
    wm_swa_tail_frac: float = 0.0


@torch.no_grad()
def measure_encoder_and_actor0_drift(
    bundle,
    ref_bundle,
    rep,
    eval_old_pool: ExperiencePool,
    *,
    n_samples: int = 1024,
    min_age: int = 16,
    seed: int = 7777,
) -> dict[str, float]:
    """Measure `||dz_fast||_2`, `||dz_slow||_2`, and frozen `Actor0_old_MSE` on old-6 states."""
    device = eval_old_pool.device
    gen = torch.Generator(device=device).manual_seed(int(seed))
    L_s = int(bundle.history_encoder.history_length)
    L_f = int(bundle.fast_encoder.history_length)
    H_a = int(bundle.history_length)

    st = sample_bptt_starts(eval_old_pool, n_samples, L_s, L_f, H_a, min_age, True, gen)
    sw = st["sensor_window"]
    eh = st["enc_history"]
    fh = st["fast_enc_history"]
    em = st["enc_valid_mask"]
    fm = st["fast_enc_valid_mask"]
    cmd = st["command"]

    slow_cur = bundle.history_encoder.eval()
    fast_cur = bundle.fast_encoder.eval()
    slow_ref = ref_bundle.history_encoder.eval()
    fast_ref = ref_bundle.fast_encoder.eval()
    actor_ref = ref_bundle.actor.eval()

    zs_ref = slow_ref(eh, em).float()
    zf_ref = fast_ref(fh, fm).float()
    zs_cur = slow_cur(eh, em).float()
    zf_cur = fast_cur(fh, fm).float()

    dz_slow = float((zs_cur - zs_ref).norm(dim=-1).mean().item())
    dz_fast = float((zf_cur - zf_ref).norm(dim=-1).mean().item())

    td_ref = TensorDict(
        {"history": sw, "command": cmd, "context": torch.cat([zs_ref, zf_ref], dim=-1)},
        batch_size=[n_samples],
        device=device,
    )
    td_cur = TensorDict(
        {"history": sw, "command": cmd, "context": torch.cat([zs_cur, zf_cur], dim=-1)},
        batch_size=[n_samples],
        device=device,
    )
    a_ref = actor_ref(td_ref).float()
    a_cur = actor_ref(td_cur).float()
    actor0_mse = float((a_cur - a_ref).pow(2).mean().item())
    actor0_max = float((a_cur - a_ref).abs().max().item())

    return {
        "dz_slow_l2": round(dz_slow, 6),
        "dz_fast_l2": round(dz_fast, 6),
        "actor0_old_mse": round(actor0_mse, 7),
        "actor0_old_max_abs": round(actor0_max, 5),
    }


def train_continual_wm_step3(
    bundle,
    rep,
    wm_cfg_dict: dict[str, Any],
    pool_specs: list[tuple[ExperiencePool, float]],
    cfg: Step3WMCfg,
    *,
    jvp_bank: dict[str, torch.Tensor] | None = None,
    ref_bundle_for_drift: Any | None = None,
    drift_eval_pool: ExperiencePool | None = None,
) -> dict[str, Any]:
    """Multi-pool WM update with per-encoder LR scaling, conservative REAL_EST weights, and SIM_GT JVP."""
    if not pool_specs:
        raise ValueError("pool_specs must be non-empty")
    for p, _ in pool_specs:
        assert p.step_convention == STEP_CONVENTION_PRE

    t_start = time.time()
    device = pool_specs[0][0].device
    dyn = bundle.dynamics.train()
    ldyn = bundle.latent_dynamics.train()
    slow_enc = bundle.history_encoder
    fast_enc = bundle.fast_encoder

    # Always freeze input/output running normalizers
    for mod in (dyn, ldyn):
        for n in mod.normalizers():
            n.eval()
    slow_enc.input_normalizer.eval()
    fast_enc.input_normalizer.eval()

    # Configure per-module train/freeze & optimizer groups with exact Adam+Muon LR scaling
    for p in dyn.parameters():
        p.requires_grad_(True)
    for p in ldyn.parameters():
        p.requires_grad_(True)

    opts = list(_build_q1_optimizers([dyn, ldyn], float(cfg.wm_lr), device=device))
    train_params: list[torch.nn.Parameter] = [p for m in (dyn, ldyn) for p in m.parameters()]

    slow_scale = float(cfg.slow_enc_lr_scale)
    if slow_scale > 0.0:
        slow_enc.train()
        slow_enc.input_normalizer.eval()
        for p in slow_enc.parameters():
            p.requires_grad_(True)
        opts.extend(_build_q1_optimizers([slow_enc], float(cfg.wm_lr) * slow_scale, device=device))
        train_params.extend(list(slow_enc.parameters()))
    else:
        slow_enc.eval()
        for p in slow_enc.parameters():
            p.requires_grad_(False)

    fast_scale = float(cfg.fast_enc_lr_scale)
    if fast_scale > 0.0:
        fast_enc.train()
        fast_enc.input_normalizer.eval()
        for p in fast_enc.parameters():
            p.requires_grad_(True)
        opts.extend(_build_q1_optimizers([fast_enc], float(cfg.wm_lr) * fast_scale, device=device))
        train_params.extend(list(fast_enc.parameters()))
    else:
        fast_enc.eval()
        for p in fast_enc.parameters():
            p.requires_grad_(False)

    w_gt = {
        "root_pos": 1.0 / (float(cfg.sim_gt_root_pos_nominal_error) ** 2),
        "root_ori": 1.0 / (float(wm_cfg_dict["nominal_error_root_pose_ori"]) ** 2),
        "joint_pos": 1.0 / (float(wm_cfg_dict["nominal_error_joint_pos"]) ** 2),
        "joint_vel": 1.0 / (float(wm_cfg_dict["nominal_error_joint_vel"]) ** 2),
        "lin_vel": 1.0 / (float(wm_cfg_dict["nominal_error_lin_vel"]) ** 2),
        "ang_vel": 1.0 / (float(wm_cfg_dict["nominal_error_ang_vel"]) ** 2),
    }
    lam_fast = float(wm_cfg_dict["fast_pred_loss_weight"])
    lam_inv = float(wm_cfg_dict["consistency_loss_weight"])
    inv_scales = torch.cat(
        [
            torch.full((1,), 1.0 / 0.05, device=device),
            torch.full((3,), 1.0 / float(wm_cfg_dict["nominal_error_root_pose_ori"]), device=device),
            torch.full((3,), 1.0 / float(wm_cfg_dict["nominal_error_lin_vel"]), device=device),
            torch.full((3,), 1.0 / float(wm_cfg_dict["nominal_error_ang_vel"]), device=device),
            torch.full((22,), 1.0 / float(wm_cfg_dict["nominal_error_joint_pos"]), device=device),
            torch.full((22,), 1.0 / float(wm_cfg_dict["nominal_error_joint_vel"]), device=device),
        ]
    )

    # Normalize pool fractions into exact integer batch allocations summing to wm_batch
    fracs = [float(f) for _, f in pool_specs]
    f_sum = sum(fracs)
    if f_sum <= 0.0:
        raise ValueError(f"Pool fractions must sum > 0, got {fracs}")
    norm_fracs = [f / f_sum for f in fracs]
    counts = [int(round(cfg.wm_batch * f)) for f in norm_fracs]
    diff = int(cfg.wm_batch) - sum(counts)
    if diff != 0:
        # Adjust the largest bucket by rounding diff
        max_i = max(range(len(counts)), key=lambda i: counts[i])
        counts[max_i] += diff
    assert sum(counts) == int(cfg.wm_batch) and all(c >= 0 for c in counts)

    prov_cfg = ContinualWMCfg(
        sim_gt_root_pos_nominal_error=cfg.sim_gt_root_pos_nominal_error,
        use_confidence_weight=cfg.use_confidence_weight,
        use_validity_mask=cfg.use_validity_mask,
    )
    real_est_id = PROVENANCE_IDS[PROVENANCE_REAL_EST]
    w_rpos_est = w_gt["root_pos"] * float(cfg.real_est_height_scale)
    w_lv_est = w_gt["lin_vel"] * float(cfg.real_est_lin_vel_scale)

    H = int(cfg.wm_horizon)
    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)
    gen = torch.Generator(device=device).manual_seed(int(cfg.seed))
    jvp_gen = torch.Generator(device=device).manual_seed(int(cfg.seed) + 9999)
    use_amp = str(device).startswith("cuda")
    use_jvp = bool(cfg.lam_jvp > 0.0 and jvp_bank is not None)
    n_bank = int(jvp_bank["a0"].shape[0]) if use_jvp else 0

    loss_hist: list[dict[str, Any]] = []
    for step in range(int(cfg.wm_steps)):
        parts = []
        for (pool, _), b_n in zip(pool_specs, counts, strict=True):
            if b_n > 0:
                parts.append(sample_wm_slice(pool, b_n, H, L_s, L_f, cfg.min_age, cfg.use_validity_mask, gen))
        batch = {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}

        all_rep = rep.represent(batch["seq_s"])
        all_aux = rep.extract_aux_state(batch["seq_s"])
        seq_a = batch["seq_a"]

        w_sample, _ = compute_provenance_weights(
            batch["prov_id"], batch["conf"], batch["valid"], prov_cfg, w_gt["root_pos"]
        )
        w_sum = w_sample.sum().clamp(min=1e-6)
        is_est = batch["prov_id"] == real_est_id
        w_rpos_vec = torch.where(is_est, torch.full_like(w_sample, w_rpos_est), torch.full_like(w_sample, w_gt["root_pos"]))
        w_lv_vec = torch.where(is_est, torch.full_like(w_sample, w_lv_est), torch.full_like(w_sample, w_gt["lin_vel"]))

        swin_n = add_encoder_sensor_noise(
            batch["swin"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std
        )
        if slow_scale > 0.0:
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                z_slow = slow_enc(swin_n, batch["smask"]).float()
        else:
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                z_slow = slow_enc(swin_n, batch["smask"]).float()

        fseq_n = add_encoder_sensor_noise(
            batch["fseq_raw"], rep, fast_enc.cfg.torque_noise_std, fast_enc.cfg.imu_acc_noise_std
        )
        fwins = fseq_n.unfold(1, L_f, 1).transpose(-1, -2).contiguous()
        fmsks = batch["fseq_mask"].unfold(1, L_f, 1).contiguous()
        if fast_scale > 0.0:
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                z_fast_0 = fast_enc(fwins[:, 0], fmsks[:, 0]).float()
        else:
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                z_fast_0 = fast_enc(fwins[:, 0], fmsks[:, 0]).float()

        with torch.no_grad():
            B_f = fwins.shape[0]
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                zf_tgt = (
                    fast_enc(
                        fwins[:, 1 : 1 + H].reshape(B_f * H, L_f, 97),
                        fmsks[:, 1 : 1 + H].reshape(B_f * H, L_f),
                    )
                    .float()
                    .view(B_f, H, -1)
                    .detach()
                )

        pred_rep, pred_aux, pred_zf = rollout_wm_slow_fast(
            dyn, ldyn, all_rep[:, 0], all_aux[:, 0], seq_a, z_slow, z_fast_0
        )

        gt_rep, gt_aux = all_rep[:, 1 : 1 + H], all_aux[:, 1 : 1 + H]
        pb = dict(rep.loss_blocks(pred_rep, pred_aux))
        gb = dict(rep.loss_blocks(gt_rep, gt_aux))
        _, _, pv, pw, _, _ = decompose_rep_state(pred_rep)
        _, _, gv, gw, _, _ = decompose_rep_state(gt_rep)
        pb["lin_vel"], gb["lin_vel"] = pv, gv
        pb["ang_vel"], gb["ang_vel"] = pw, gw

        w_num = torch.zeros((), device=device)
        w_den = 0.0
        for k, wt_gt in w_gt.items():
            sq_per_sample = (pb[k] - gb[k]).pow(2).mean(dim=(1, 2))
            dim_k = float(pb[k].shape[-1])
            if k == "root_pos":
                term = (sq_per_sample * w_rpos_vec * w_sample).sum() / w_sum
            elif k == "lin_vel":
                term = (sq_per_sample * w_lv_vec * w_sample).sum() / w_sum
            else:
                term = ((sq_per_sample * w_sample).sum() / w_sum) * wt_gt
            w_num = w_num + term * dim_k
            w_den = w_den + dim_k
        loss_state = w_num / w_den
        loss_fast = ((pred_zf - zf_tgt).pow(2).mean(dim=(1, 2)) * w_sample).sum() / w_sum

        if slow_scale > 0.0:
            pwin_n = add_encoder_sensor_noise(
                batch["pwin"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std
            )
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                z_prev = slow_enc(pwin_n, batch["pmask"]).float()
            inv_w = batch["p_valid"] * w_sample
            loss_inv = ((z_slow - z_prev).pow(2).mean(dim=-1) * inv_w).sum() / inv_w.sum().clamp(min=1.0)
        else:
            loss_inv = torch.zeros((), device=device)

        loss_pred = loss_state + lam_fast * loss_fast + lam_inv * loss_inv
        loss_jvp = torch.zeros((), device=device)

        if use_jvp:
            assert jvp_bank is not None
            ji = torch.randint(0, n_bank, (int(cfg.jvp_batch),), generator=jvp_gen, device=device)
            r_j = jvp_bank["rep0"][ji]
            au_j = jvp_bank["aux0"][ji]
            a_j = jvp_bank["a0"][ji]
            J_phys_j = jvp_bank["J_rep"][ji]
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                if slow_scale > 0.0:
                    zs_j = slow_enc(jvp_bank["swin"][ji], jvp_bank["smask"][ji]).float()
                else:
                    with torch.no_grad():
                        zs_j = slow_enc(jvp_bank["swin"][ji], jvp_bank["smask"][ji]).float()
                if fast_scale > 0.0:
                    zf_j = fast_enc(jvp_bank["fwin"][ji], jvp_bank["fmask"][ji]).float()
                else:
                    with torch.no_grad():
                        zf_j = fast_enc(jvp_bank["fwin"][ji], jvp_bank["fmask"][ji]).float()
            ctx_j = torch.cat([zs_j, zf_j], dim=-1)
            u = torch.randn((int(cfg.jvp_batch), 22), generator=jvp_gen, device=device)
            u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            _, rp_plus = dyn(r_j, a_j + float(cfg.jvp_eps) * u, au_j, ctx_j)
            _, rp_minus = dyn(r_j, a_j - float(cfg.jvp_eps) * u, au_j, ctx_j)
            jvp_wm = (rp_plus - rp_minus) / (2.0 * float(cfg.jvp_eps))
            jvp_phys = torch.einsum("bij,bj->bi", J_phys_j, u)
            loss_jvp = ((jvp_wm - jvp_phys) * inv_scales.unsqueeze(0)).pow(2).mean()

        total = loss_pred + (float(cfg.lam_jvp) * loss_jvp if use_jvp else 0.0)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        for opt in opts:
            opt.step()

        if step in (0, int(cfg.wm_steps) // 2, int(cfg.wm_steps) - 1):
            loss_hist.append(
                {
                    "step": int(step),
                    "loss_state": round(float(loss_state.detach()), 5),
                    "loss_fast": round(float(loss_fast.detach()), 5),
                    "loss_inv": round(float(loss_inv.detach()), 5),
                    "loss_jvp_raw": round(float(loss_jvp.detach()), 5) if use_jvp else 0.0,
                    "loss_total": round(float(total.detach()), 5),
                }
            )

    out: dict[str, Any] = {
        "wm_time_s": round(time.time() - t_start, 2),
        "batch_counts": counts,
        "fast_enc_lr_scale": fast_scale,
        "slow_enc_lr_scale": slow_scale,
        "real_est_lin_vel_scale": float(cfg.real_est_lin_vel_scale),
        "real_est_height_scale": float(cfg.real_est_height_scale),
        "lam_jvp": float(cfg.lam_jvp) if use_jvp else 0.0,
        "loss_hist": loss_hist,
    }
    if ref_bundle_for_drift is not None and drift_eval_pool is not None:
        out["drift_it0"] = measure_encoder_and_actor0_drift(
            bundle, ref_bundle_for_drift, rep, drift_eval_pool
        )
    return out


__all__ = [
    "Step3WMCfg",
    "measure_encoder_and_actor0_drift",
    "train_continual_wm_step3",
]
