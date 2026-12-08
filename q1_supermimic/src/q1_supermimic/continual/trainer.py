"""Provenance-aware Continual WM + Anchored Actor BPTT learners (unified main/10500 codebase).

Key repairs over legacy 922565c continual.py:
  1. Uses canonical PRE-step transitions (`state[t], action[t] -> state[t+1]`) via single-source
     `sample_wm_slice` / `sample_bptt_starts`.
  2. Explicit 3-way provenance (`SIM_GT`, `REAL_MOCAP`, `REAL_EST`):
       - `SIM_GT` root_pos Bryson nominal scale stays 0.01 m.
       - `REAL_MOCAP` defaults to conservative 0.05 m (configurable).
       - `REAL_EST` defaults to 0.05 m (configurable).
       - Confidence & validity weighting applies to ALL real provenances and ALL loss terms
         (`loss_state`, `loss_fast`, `loss_inv`).
  3. Returns updated Critic (and provides `save_continual_checkpoint`) so Critic weights are
     ALWAYS written back to checkpoints.
  4. Supports both original SIM-only action anchor (`anchor_new_fraction=0.0`) and dual-pool
     SIM + REAL paired action anchor (`anchor_new_fraction=0.5`), plus intermediate Actor
     checkpoint callbacks.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from supermimic.learners.policy_learner import gae_returns
from supermimic.utils.gencoord_helpers import decompose_rep_state
from tensordict import TensorDict

from q1_supermimic.algo.q1_learners import _build_q1_optimizers, _optimize_step, add_encoder_sensor_noise
from q1_supermimic.algo.q1_models import build_q1_critic
from q1_supermimic.algo.symmetry import (
    mirror_q1_actor_td,
    mirror_q1_dof,
    mirror_q1_enc_frame,
)
from q1_supermimic.continual.pool import (
    PROVENANCE_IDS,
    PROVENANCE_REAL_EST,
    PROVENANCE_REAL_MOCAP,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    ExperiencePool,
    sample_bptt_starts,
    sample_wm_slice,
)
from q1_supermimic.env.task_wm_env import TaskWorldModelEnv


@dataclass
class ContinualWMCfg:
    wm_steps: int = 300
    wm_batch: int = 256
    wm_lr: float = 1e-4
    wm_horizon: int = 8
    new_fraction: float = 0.5
    sim_rts_fraction: float = 0.0                     # Optional 3rd pool fraction (e.g. 0.25 SIM_GT + 0.25 SIM_RTS + 0.50 REAL)
    sim_gt_root_pos_nominal_error: float = 0.01       # SIM_GT stays strictly 0.01 m
    real_mocap_root_pos_nominal_error: float = 0.05   # Conservative initial scale for REAL_MOCAP
    real_est_root_pos_nominal_error: float = 0.05     # Bryson scale for REAL_EST
    real_mocap_state_loss_weight: float = 1.0
    real_est_state_loss_weight: float = 1.0
    use_confidence_weight: bool = True
    use_validity_mask: bool = True
    # Selective module update flags for continual-learning mechanism ablations
    update_dynamics: bool = True
    update_slow_encoder: bool = True
    update_fast_encoder: bool = True
    update_latent_dynamics: bool = True
    min_age: int = 16
    align_slow_anchor: bool = False
    slow_interval: int = 24
    pair_delta_min: int = 32
    pair_delta_max: int = 96
    seed: int = 42


@dataclass
class ContinualBPTTCfg:
    bptt_steps: int = 60
    bptt_batch: int = 512
    bptt_horizon: int = 24
    actor_lr: float = 1e-4
    critic_lr: float = 2e-4
    gamma: float = 0.99
    lam: float = 0.95
    beta2: float = 0.95
    grad_clip_norm: float = 1.0
    grad_clip_value: float = 0.1
    critic_epochs: int = 4
    critic_minibatches: int = 4
    new_start_fraction: float = 0.5
    sim_rts_start_fraction: float = 0.0
    anchor_weight: float = 2.0
    anchor_batch: int = 512
    anchor_new_fraction: float = 0.0                  # 0.0 = SIM only; 0.5 = SIM+REAL dual-pool anchor
    anchor_sim_rts_fraction: float = 0.0
    # Actor-only mirror symmetry auxiliary loss on symmetric SIM replay pools ONLY (never REAL, never updates WM/Enc)
    enable_mirror_loss: bool = False
    mirror_loss_weight: float = 0.5
    mirror_batch: int = 256
    mirror_sim_rts_fraction: float = 0.5
    min_age: int = 16
    align_slow_anchor: bool = False
    slow_interval: int = 24
    use_torch_compile: bool = False
    seed: int = 142


def rollout_wm_slow_fast(
    dyn,
    ldyn,
    init_rep: torch.Tensor,
    init_aux: torch.Tensor,
    seq_a: torch.Tensor,
    z_slow: torch.Tensor,
    init_zf: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-source recursive Slow-Fast WM rollout used by training, evaluation, and diagnostics.

    At every step ``k = 0..H-1``, BOTH ``dyn`` and ``ldyn`` consume the exact same timestep
    ``(cur_r, seq_a[:, k], z_slow, cur_zf)``.
    """
    cur_r, cur_a, cur_zf = init_rep, init_aux, init_zf
    pr_list: list[torch.Tensor] = []
    pa_list: list[torch.Tensor] = []
    pzf_list: list[torch.Tensor] = []
    H = int(seq_a.shape[1])
    for k in range(H):
        a_k = seq_a[:, k]
        ctx_k = torch.cat([z_slow, cur_zf], dim=-1)
        nxt_a, nxt_r = dyn(cur_r, a_k, cur_a, ctx_k)
        nxt_zf = ldyn(cur_r, a_k, z_slow, cur_zf)
        cur_r, cur_a, cur_zf = nxt_r, nxt_a, nxt_zf
        pr_list.append(cur_r)
        pa_list.append(cur_a)
        pzf_list.append(cur_zf)
    return torch.stack(pr_list, dim=1), torch.stack(pa_list, dim=1), torch.stack(pzf_list, dim=1)


def compute_provenance_weights(
    prov_id: torch.Tensor,
    conf: torch.Tensor,
    valid: torch.Tensor,
    cfg: ContinualWMCfg,
    w_gt_root_pos: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sample supervision weights ``w_sample`` and per-sample ``root_pos`` Bryson weights.

    Guarantees:
      - ``SIM_GT`` uses ``w_gt_root_pos`` (``1 / 0.01^2 = 10000``).
      - ``REAL_MOCAP`` uses ``1 / cfg.real_mocap_root_pos_nominal_error^2`` (default ``1 / 0.05^2 = 400``).
      - ``REAL_EST`` uses ``1 / cfg.real_est_root_pos_nominal_error^2`` (default ``1 / 0.05^2 = 400``).
      - Confidence & validity weighting applies to EVERY real provenance (`REAL_MOCAP` and `REAL_EST`),
        and validity mask zeroes out any invalid sample regardless of provenance.
    """
    device = prov_id.device
    B = int(prov_id.shape[0])
    w_sample = torch.ones(B, dtype=torch.float32, device=device)
    v_w = valid.float() if cfg.use_validity_mask else torch.ones(B, dtype=torch.float32, device=device)
    c_w = conf.clamp(min=0.1, max=1.0) if cfg.use_confidence_weight else torch.ones(B, dtype=torch.float32, device=device)

    # SIM_GT samples: respect validity mask
    is_sim = prov_id == PROVENANCE_IDS[PROVENANCE_SIM_GT]
    if is_sim.any():
        w_sample = torch.where(is_sim, v_w, w_sample)

    # Real provenances: confidence * validity, normalized within each provenance group
    # over active samples so average active sample weight matches configured provenance weight
    # while keeping invalid (v_w == 0) samples strictly zero.
    for prov_name, prov_scale in (
        (PROVENANCE_REAL_MOCAP, float(cfg.real_mocap_state_loss_weight)),
        (PROVENANCE_REAL_EST, float(cfg.real_est_state_loss_weight)),
    ):
        mask = prov_id == PROVENANCE_IDS[prov_name]
        if mask.any():
            raw_w = prov_scale * c_w * v_w
            active = mask & (v_w > 0.0)
            if active.any():
                mean_active = raw_w[active].mean().clamp(min=1e-6)
                norm_w = raw_w * (prov_scale / mean_active)
            else:
                norm_w = torch.zeros_like(raw_w)
            w_sample = torch.where(mask, norm_w, w_sample)

    w_mocap_rpos = 1.0 / (float(cfg.real_mocap_root_pos_nominal_error) ** 2)
    w_est_rpos = 1.0 / (float(cfg.real_est_root_pos_nominal_error) ** 2)
    w_rpos = torch.full((B,), float(w_gt_root_pos), dtype=torch.float32, device=device)
    w_rpos = torch.where(prov_id == PROVENANCE_IDS[PROVENANCE_REAL_MOCAP], torch.full_like(w_rpos, w_mocap_rpos), w_rpos)
    w_rpos = torch.where(prov_id == PROVENANCE_IDS[PROVENANCE_REAL_EST], torch.full_like(w_rpos, w_est_rpos), w_rpos)
    return w_sample, w_rpos


def train_continual_wm(
    bundle,
    rep,
    wm_cfg_dict: dict[str, Any],
    hist_pool: ExperiencePool,
    new_pool: ExperiencePool,
    cfg: ContinualWMCfg,
    *,
    sim_rts_pool: ExperiencePool | None = None,
) -> dict[str, Any]:
    """Mixed-replay, provenance- & confidence-aware WM + Slow/Fast Encoder + LatentDyn update."""
    assert hist_pool.step_convention == STEP_CONVENTION_PRE
    assert new_pool.step_convention == STEP_CONVENTION_PRE
    if sim_rts_pool is not None:
        assert sim_rts_pool.step_convention == STEP_CONVENTION_PRE

    t_start = time.time()
    device = hist_pool.device
    dyn = bundle.dynamics
    slow_enc = bundle.history_encoder
    fast_enc = bundle.fast_encoder
    ldyn = bundle.latent_dynamics

    # Selective train/freeze per module (always keeping normalizer running stats frozen)
    mod_specs = [
        ("dynamics", dyn, bool(cfg.update_dynamics)),
        ("slow_encoder", slow_enc, bool(cfg.update_slow_encoder)),
        ("fast_encoder", fast_enc, bool(cfg.update_fast_encoder)),
        ("latent_dynamics", ldyn, bool(cfg.update_latent_dynamics)),
    ]
    mods = []
    updated_modules: list[str] = []
    for name, mod, is_upd in mod_specs:
        if is_upd:
            mod.train()
            for p in mod.parameters():
                p.requires_grad_(True)
            mods.append(mod)
            updated_modules.append(name)
        else:
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)

    for mod in (dyn, ldyn):
        for n in mod.normalizers():
            n.eval()
    slow_enc.input_normalizer.eval()
    fast_enc.input_normalizer.eval()

    H = int(cfg.wm_horizon)
    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)
    b_new = int(round(cfg.wm_batch * cfg.new_fraction))
    b_rts = int(round(cfg.wm_batch * cfg.sim_rts_fraction)) if (sim_rts_pool is not None and cfg.sim_rts_fraction > 0.0) else 0
    b_old = cfg.wm_batch - b_new - b_rts
    if b_old < 0:
        raise ValueError(
            f"Invalid WM batch fractions: new_fraction={cfg.new_fraction}, sim_rts_fraction={cfg.sim_rts_fraction}"
        )

    n_new_valid = int(new_pool.valid_wm_starts(H, cfg.min_age, respect_valid=cfg.use_validity_mask)[0].numel())
    n_old_valid = int(hist_pool.valid_wm_starts(H, cfg.min_age, respect_valid=True)[0].numel())
    n_rts_valid = (
        int(sim_rts_pool.valid_wm_starts(H, cfg.min_age, respect_valid=True)[0].numel())
        if sim_rts_pool is not None
        else 0
    )

    if cfg.wm_steps <= 0 or len(mods) == 0:
        return {
            "wm_time_s": round(time.time() - t_start, 2),
            "updated_modules": updated_modules,
            "hist_provenance": hist_pool.provenance,
            "sim_rts_provenance": sim_rts_pool.provenance if sim_rts_pool is not None else None,
            "new_provenance": new_pool.provenance,
            "batch_split": {"sim_gt": b_old, "sim_rts": b_rts, "new": b_new},
            "wm_exposures": {
                "sim_gt_windows": 0,
                "sim_rts_windows": 0,
                "new_windows": 0,
                "n_new_valid_starts": n_new_valid,
                "new_exposures_per_valid_start": 0.0,
                "n_sim_gt_valid_starts": n_old_valid,
                "n_sim_rts_valid_starts": n_rts_valid,
            },
            "sim_gt_root_pos_nominal_error_m": float(cfg.sim_gt_root_pos_nominal_error),
            "real_mocap_root_pos_nominal_error_m": float(cfg.real_mocap_root_pos_nominal_error),
            "real_est_root_pos_nominal_error_m": float(cfg.real_est_root_pos_nominal_error),
            "loss_hist": [],
        }

    params = [p for m in mods for p in m.parameters() if p.requires_grad]
    opts = _build_q1_optimizers(mods, cfg.wm_lr, device=device)

    # SIM_GT nominal errors (unchanged V3 contract; root_pos defaults to 0.01 m)
    sim_rpos_nom = float(cfg.sim_gt_root_pos_nominal_error)
    w_gt = {
        "root_pos": 1.0 / (sim_rpos_nom ** 2),
        "root_ori": 1.0 / (float(wm_cfg_dict["nominal_error_root_pose_ori"]) ** 2),
        "joint_pos": 1.0 / (float(wm_cfg_dict["nominal_error_joint_pos"]) ** 2),
        "joint_vel": 1.0 / (float(wm_cfg_dict["nominal_error_joint_vel"]) ** 2),
        "lin_vel": 1.0 / (float(wm_cfg_dict["nominal_error_lin_vel"]) ** 2),
        "ang_vel": 1.0 / (float(wm_cfg_dict["nominal_error_ang_vel"]) ** 2),
    }
    lam_fast = float(wm_cfg_dict["fast_pred_loss_weight"])
    lam_inv = float(wm_cfg_dict["consistency_loss_weight"])

    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    use_amp = str(device).startswith("cuda")
    loss_hist: list[dict[str, Any]] = []

    for step in range(cfg.wm_steps):
        parts = []
        if b_old > 0:
            parts.append(
                sample_wm_slice(
                    hist_pool, b_old, H, L_s, L_f, cfg.min_age, True, gen,
                    align_slow_anchor=cfg.align_slow_anchor, slow_interval=cfg.slow_interval,
                    pair_delta_min=cfg.pair_delta_min, pair_delta_max=cfg.pair_delta_max,
                )
            )
        if b_rts > 0 and sim_rts_pool is not None:
            parts.append(
                sample_wm_slice(
                    sim_rts_pool, b_rts, H, L_s, L_f, cfg.min_age, True, gen,
                    align_slow_anchor=cfg.align_slow_anchor, slow_interval=cfg.slow_interval,
                    pair_delta_min=cfg.pair_delta_min, pair_delta_max=cfg.pair_delta_max,
                )
            )
        if b_new > 0:
            parts.append(
                sample_wm_slice(
                    new_pool, b_new, H, L_s, L_f, cfg.min_age, cfg.use_validity_mask, gen,
                    align_slow_anchor=cfg.align_slow_anchor, slow_interval=cfg.slow_interval,
                    pair_delta_min=cfg.pair_delta_min, pair_delta_max=cfg.pair_delta_max,
                )
            )
        batch = {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}

        all_rep = rep.represent(batch["seq_s"])
        all_aux = rep.extract_aux_state(batch["seq_s"])
        seq_a = batch["seq_a"]

        w_sample, w_rpos = compute_provenance_weights(
            batch["prov_id"], batch["conf"], batch["valid"], cfg, w_gt["root_pos"]
        )
        w_sum = w_sample.sum().clamp(min=1e-6)

        swin_n = add_encoder_sensor_noise(
            batch["swin"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std
        )
        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            z_slow = slow_enc(swin_n, batch["smask"]).float()

        fseq_n = add_encoder_sensor_noise(
            batch["fseq_raw"], rep, fast_enc.cfg.torque_noise_std, fast_enc.cfg.imu_acc_noise_std
        )
        fwins = fseq_n.unfold(1, L_f, 1).transpose(-1, -2).contiguous()  # (B, H+1, L_f, 97)
        fmsks = batch["fseq_mask"].unfold(1, L_f, 1).contiguous()        # (B, H+1, L_f)
        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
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
            sq_per_sample = (pb[k] - gb[k]).pow(2).mean(dim=(1, 2))  # (B,)
            dim_k = float(pb[k].shape[-1])
            if k == "root_pos":
                term = (sq_per_sample * w_rpos * w_sample).sum() / w_sum
            else:
                term = ((sq_per_sample * w_sample).sum() / w_sum) * wt_gt
            w_num = w_num + term * dim_k
            w_den = w_den + dim_k
        loss_state = w_num / w_den

        # Fast latent dynamics loss weighted by provenance/confidence/validity
        fast_sq = (pred_zf - zf_tgt).pow(2).mean(dim=(1, 2))  # (B,)
        loss_fast = (fast_sq * w_sample).sum() / w_sum

        # Slow invariance consistency loss weighted by provenance/confidence/validity
        pwin_n = add_encoder_sensor_noise(
            batch["pwin"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std
        )
        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            z_prev = slow_enc(pwin_n, batch["pmask"]).float()
        inv_w = batch["p_valid"] * w_sample
        loss_inv = ((z_slow - z_prev).pow(2).mean(dim=-1) * inv_w).sum() / inv_w.sum().clamp(min=1.0)

        total = loss_state + lam_fast * loss_fast + lam_inv * loss_inv
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for opt in opts:
            opt.step()

        if step in (0, cfg.wm_steps // 2, cfg.wm_steps - 1):
            loss_hist.append({
                "step": int(step),
                "loss_total": round(float(total.detach()), 5),
                "loss_state": round(float(loss_state.detach()), 5),
                "loss_fast": round(float(loss_fast.detach()), 5),
                "loss_inv": round(float(loss_inv.detach()), 5),
            })

    return {
        "wm_time_s": round(time.time() - t_start, 2),
        "updated_modules": updated_modules,
        "hist_provenance": hist_pool.provenance,
        "sim_rts_provenance": sim_rts_pool.provenance if sim_rts_pool is not None else None,
        "new_provenance": new_pool.provenance,
        "batch_split": {"sim_gt": b_old, "sim_rts": b_rts, "new": b_new},
        "wm_exposures": {
            "sim_gt_windows": int(b_old * cfg.wm_steps),
            "sim_rts_windows": int(b_rts * cfg.wm_steps),
            "new_windows": int(b_new * cfg.wm_steps),
            "n_new_valid_starts": n_new_valid,
            "new_exposures_per_valid_start": round(float(b_new * cfg.wm_steps / max(n_new_valid, 1)), 4),
            "n_sim_gt_valid_starts": n_old_valid,
            "n_sim_rts_valid_starts": n_rts_valid,
        },
        "sim_gt_root_pos_nominal_error_m": float(cfg.sim_gt_root_pos_nominal_error),
        "real_mocap_root_pos_nominal_error_m": float(cfg.real_mocap_root_pos_nominal_error),
        "real_est_root_pos_nominal_error_m": float(cfg.real_est_root_pos_nominal_error),
        "loss_hist": loss_hist,
    }


def train_anchored_bptt(
    bundle,
    ref_bundle,
    rep,
    tmp_env,
    payload: dict[str, Any],
    hist_pool: ExperiencePool,
    new_pool: ExperiencePool,
    cfg: ContinualBPTTCfg,
    *,
    sim_rts_pool: ExperiencePool | None = None,
    mirror_sym_gt_pool: ExperiencePool | None = None,
    mirror_sym_rts_pool: ExperiencePool | None = None,
    save_actor_steps: tuple[int, ...] = (),
    save_actor_callback: Callable[[int, Any, torch.nn.Module], Any] | None = None,
) -> dict[str, Any]:
    """Deterministic Actor BPTT with action anchoring and proper Critic return/write-back.

    Strictly freezes WM, Slow/Fast Encoders, LatentDynamics, AMP, and frozen teacher ref_bundle.
    Returns updated ``critic`` module and ``critic_state_dict`` so checkpoints NEVER drop Critic updates!
    """
    assert hist_pool.step_convention == STEP_CONVENTION_PRE
    assert new_pool.step_convention == STEP_CONVENTION_PRE
    if sim_rts_pool is not None:
        assert sim_rts_pool.step_convention == STEP_CONVENTION_PRE

    t_start = time.time()
    device = hist_pool.device
    cfg_d = payload["config"]
    eff_ctx = bundle.history_encoder.output_dim + bundle.fast_encoder.output_dim
    critic = build_q1_critic(
        rep_state_dim=rep.rep_state_dim,
        cmd_dim=3,
        phase_dim=0,
        context_dim=eff_ctx,
        hidden_dims=tuple(cfg_d["critic_hidden_dims"]),
    ).to(device)
    critic.load_state_dict(payload["critic"])

    wm_env = TaskWorldModelEnv(
        dynamics=bundle.dynamics,
        representation=rep,
        fk=tmp_env.fk,
        default_joint_pos=tmp_env.default_joint_pos,
        soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
        posture_weights=tmp_env.posture_weights,
        reward_cfg=bundle.env_cfg.reward,
        history_length=bundle.history_length,
        amp_module=bundle.amp_module,
        use_phase_clock_obs=False,
        actor_uses_context=True,
        latent_dynamics=bundle.latent_dynamics,
        use_torch_compile=cfg.use_torch_compile,
    )

    actor = bundle.actor.train()
    for p in actor.parameters():
        p.requires_grad_(True)
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    for mod in (bundle.dynamics, bundle.latent_dynamics, slow_enc, fast_enc, rep):
        mod.eval()
        mod.requires_grad_(False)
    if bundle.amp_module is not None:
        bundle.amp_module.discriminator.eval()
        bundle.amp_module.discriminator.requires_grad_(False)

    # Frozen reference teacher (original 10500)
    actor_ref = ref_bundle.actor.eval()
    slow_ref = ref_bundle.history_encoder.eval()
    fast_ref = ref_bundle.fast_encoder.eval()
    for mod in (actor_ref, slow_ref, fast_ref):
        mod.requires_grad_(False)

    saved_callbacks: dict[str, Any] = {}
    if save_actor_callback is not None and 0 in save_actor_steps:
        saved_callbacks["step0"] = save_actor_callback(0, bundle, critic)

    actor_params = list(actor.parameters())
    critic_params = list(critic.parameters())
    actor_opts = _build_q1_optimizers([actor], cfg.actor_lr, betas=(0.9, cfg.beta2), device=device)
    critic_opts = _build_q1_optimizers([critic], cfg.critic_lr, device=device)
    v_max = wm_env.max_step_reward / (1.0 - cfg.gamma)

    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)
    H_a = int(bundle.history_length)
    b_new = int(round(cfg.bptt_batch * cfg.new_start_fraction))
    b_rts = int(round(cfg.bptt_batch * cfg.sim_rts_start_fraction)) if (sim_rts_pool is not None and cfg.sim_rts_start_fraction > 0.0) else 0
    b_old = cfg.bptt_batch - b_new - b_rts
    if b_old < 0:
        raise ValueError(
            f"Invalid BPTT start fractions: new={cfg.new_start_fraction}, sim_rts={cfg.sim_rts_start_fraction}"
        )
    anc_new = int(round(cfg.anchor_batch * cfg.anchor_new_fraction))
    anc_rts = int(round(cfg.anchor_batch * cfg.anchor_sim_rts_fraction)) if (sim_rts_pool is not None and cfg.anchor_sim_rts_fraction > 0.0) else 0
    anc_old = cfg.anchor_batch - anc_new - anc_rts
    if anc_old < 0:
        raise ValueError(
            f"Invalid anchor fractions: new={cfg.anchor_new_fraction}, sim_rts={cfg.anchor_sim_rts_fraction}"
        )

    n_new_bptt_valid = int(new_pool.valid_bptt_starts(cfg.min_age, respect_valid=True)[0].numel())
    b_sim_total = b_old + b_rts
    anc_sim_total = anc_old + anc_rts

    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    mir_gen = torch.Generator(device=device).manual_seed(cfg.seed + 7777)
    use_amp = str(device).startswith("cuda")
    logs: list[dict[str, Any]] = []
    mirror_grad_telemetry: list[dict[str, Any]] = []
    use_mirror = bool(cfg.enable_mirror_loss and cfg.mirror_loss_weight > 0.0)
    mir_gt_pool = mirror_sym_gt_pool if mirror_sym_gt_pool is not None else hist_pool
    mir_rts_pool = mirror_sym_rts_pool if mirror_sym_rts_pool is not None else sim_rts_pool

    for step in range(1, cfg.bptt_steps + 1):
        # 1. Mixed imagination start batch
        parts = []
        if b_old > 0:
            parts.append(
                sample_bptt_starts(
                    hist_pool, b_old, L_s, L_f, H_a, cfg.min_age, True, gen,
                    align_slow_anchor=cfg.align_slow_anchor, slow_interval=cfg.slow_interval,
                )
            )
        if b_rts > 0 and sim_rts_pool is not None:
            parts.append(
                sample_bptt_starts(
                    sim_rts_pool, b_rts, L_s, L_f, H_a, cfg.min_age, True, gen,
                    align_slow_anchor=cfg.align_slow_anchor, slow_interval=cfg.slow_interval,
                )
            )
        if b_new > 0:
            parts.append(
                sample_bptt_starts(
                    new_pool, b_new, L_s, L_f, H_a, cfg.min_age, True, gen,
                    align_slow_anchor=cfg.align_slow_anchor, slow_interval=cfg.slow_interval,
                )
            )
        st_dict = {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}

        with torch.no_grad():
            eh = add_encoder_sensor_noise(
                st_dict["enc_history"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std
            )
            fh = add_encoder_sensor_noise(
                st_dict["fast_enc_history"], rep, fast_enc.cfg.torque_noise_std, fast_enc.cfg.imu_acc_noise_std
            )
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                z_s = slow_enc(eh, st_dict["enc_valid_mask"]).float().detach()
                z_f = fast_enc(fh, st_dict["fast_enc_valid_mask"]).float().detach()

        td_start = TensorDict(
            {
                "state": st_dict["state"],
                "prev_action": st_dict["prev_action"],
                "command": st_dict["command"],
                "sensor_window": st_dict["sensor_window"],
                "pad_mask": st_dict["pad_mask"],
                "z_slow": z_s,
                "z_fast": z_f,
                "sim_ctx": torch.cat([z_s, z_f], dim=-1),
            },
            batch_size=[cfg.bptt_batch],
            device=device,
        )

        # 2. Differentiable H-step BPTT rollout
        obs = wm_env.reset(td_start)
        ret = torch.zeros(obs.shape[0], device=device)
        survival = torch.ones_like(ret)
        rollout = []
        for t in range(cfg.bptt_horizon):
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                actions = actor(obs).float()
            next_obs, reward, term_prob, _, _ = wm_env.step(actions)
            rollout.append(
                TensorDict(
                    {"critic": obs["critic"], "reward": reward, "done": term_prob},
                    batch_size=reward.shape,
                ).detach()
            )
            ret = ret + (cfg.gamma ** t) * survival * reward
            survival = survival * (1.0 - term_prob)
            obs = next_obs

        critic.requires_grad_(False)
        last_val = critic(obs["critic"]).clamp(max=v_max).squeeze(-1)
        ret = ret + (cfg.gamma ** cfg.bptt_horizon) * last_val * survival
        loss_rl = (-ret).mean()

        # 3. Deterministic action anchoring (SIM-only or dual-pool SIM + new)
        loss_anc = torch.zeros((), device=device)
        anc_mse_old = 0.0
        anc_mse_new = 0.0
        if cfg.anchor_weight > 0.0:
            anc_parts = []
            if anc_old > 0:
                anc_parts.append(
                    sample_bptt_starts(
                        hist_pool, anc_old, L_s, L_f, H_a, cfg.min_age, True, gen,
                        align_slow_anchor=cfg.align_slow_anchor, slow_interval=cfg.slow_interval,
                    )
                )
            if anc_rts > 0 and sim_rts_pool is not None:
                anc_parts.append(
                    sample_bptt_starts(
                        sim_rts_pool, anc_rts, L_s, L_f, H_a, cfg.min_age, True, gen,
                        align_slow_anchor=cfg.align_slow_anchor, slow_interval=cfg.slow_interval,
                    )
                )
            if anc_new > 0:
                anc_parts.append(
                    sample_bptt_starts(
                        new_pool, anc_new, L_s, L_f, H_a, cfg.min_age, True, gen,
                        align_slow_anchor=cfg.align_slow_anchor, slow_interval=cfg.slow_interval,
                    )
                )
            anc = {k: torch.cat([p[k] for p in anc_parts], dim=0) for k in anc_parts[0]}

            with torch.no_grad():
                sw_n = rep.add_proprio_noise(anc["sensor_window"])
                eh_n = add_encoder_sensor_noise(
                    anc["enc_history"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std
                )
                fh_n = add_encoder_sensor_noise(
                    anc["fast_enc_history"], rep, fast_enc.cfg.torque_noise_std, fast_enc.cfg.imu_acc_noise_std
                )
                with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                    zs_ref = slow_ref(eh_n, anc["enc_valid_mask"]).float()
                    zf_ref = fast_ref(fh_n, anc["fast_enc_valid_mask"]).float()
                    zs_cur = slow_enc(eh_n, anc["enc_valid_mask"]).float()
                    zf_cur = fast_enc(fh_n, anc["fast_enc_valid_mask"]).float()
                    td_ref = TensorDict(
                        {"history": sw_n, "command": anc["command"], "context": torch.cat([zs_ref, zf_ref], dim=-1)},
                        batch_size=[cfg.anchor_batch],
                        device=device,
                    )
                    a_ref = actor_ref(td_ref).float().detach()
            td_cur = TensorDict(
                {"history": sw_n, "command": anc["command"], "context": torch.cat([zs_cur, zf_cur], dim=-1)},
                batch_size=[cfg.anchor_batch],
                device=device,
            )
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                a_cur = actor(td_cur).float()
            mse_per_sample = (a_cur - a_ref).pow(2).mean(dim=-1)
            loss_anc = mse_per_sample.mean()
            if anc_sim_total > 0:
                anc_mse_old = float(mse_per_sample[:anc_sim_total].mean().detach())
            if anc_new > 0:
                anc_mse_new = float(mse_per_sample[anc_sim_total:].mean().detach())

        # 3b. Optional Actor-only Mirror Symmetry Loss on symmetric SIM replay ONLY (never REAL, never updates WM/Enc)
        loss_mir = torch.zeros((), device=device)
        if use_mirror:
            mir_rts_n = (
                int(round(cfg.mirror_batch * cfg.mirror_sim_rts_fraction))
                if (mir_rts_pool is not None and cfg.mirror_sim_rts_fraction > 0.0)
                else 0
            )
            mir_gt_n = cfg.mirror_batch - mir_rts_n
            mir_parts = []
            if mir_gt_n > 0:
                mir_parts.append(
                    sample_bptt_starts(
                        mir_gt_pool, mir_gt_n, L_s, L_f, H_a, cfg.min_age, True, mir_gen,
                        align_slow_anchor=cfg.align_slow_anchor, slow_interval=cfg.slow_interval,
                    )
                )
            if mir_rts_n > 0 and mir_rts_pool is not None:
                mir_parts.append(
                    sample_bptt_starts(
                        mir_rts_pool, mir_rts_n, L_s, L_f, H_a, cfg.min_age, True, mir_gen,
                        align_slow_anchor=cfg.align_slow_anchor, slow_interval=cfg.slow_interval,
                    )
                )
            mir_b = {k: torch.cat([p[k] for p in mir_parts], dim=0) for k in mir_parts[0]}
            with torch.no_grad():
                sw_m = rep.add_proprio_noise(mir_b["sensor_window"])
                eh_m = add_encoder_sensor_noise(
                    mir_b["enc_history"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std
                )
                fh_m = add_encoder_sensor_noise(
                    mir_b["fast_enc_history"], rep, fast_enc.cfg.torque_noise_std, fast_enc.cfg.imu_acc_noise_std
                )
                with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                    zs_orig = slow_enc(eh_m, mir_b["enc_valid_mask"]).float()
                    zf_orig = fast_enc(fh_m, mir_b["fast_enc_valid_mask"]).float()
                    zs_mir = slow_enc(mirror_q1_enc_frame(eh_m), mir_b["enc_valid_mask"]).float()
                    zf_mir = fast_enc(mirror_q1_enc_frame(fh_m), mir_b["fast_enc_valid_mask"]).float()
                ctx_orig = torch.cat([zs_orig, zf_orig], dim=-1).detach()
                ctx_mir = torch.cat([zs_mir, zf_mir], dim=-1).detach()
            td_orig = TensorDict(
                {"history": sw_m, "command": mir_b["command"], "context": ctx_orig},
                batch_size=[cfg.mirror_batch],
                device=device,
            )
            td_mir = mirror_q1_actor_td(td_orig, mirror_context=ctx_mir)
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                a_orig = actor(td_orig).float()
                a_mir = actor(td_mir).float()
            loss_mir = ((a_mir - mirror_q1_dof(a_orig)) ** 2).mean()

        if use_mirror and step in (1, 10, 20, 40, cfg.bptt_steps):
            def _flat_g(loss_term: torch.Tensor) -> torch.Tensor:
                gs = torch.autograd.grad(loss_term, actor_params, retain_graph=True, allow_unused=True)
                return torch.cat([
                    (g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), device=device))
                    for g, p in zip(gs, actor_params, strict=True)
                ])
            g_rl_v = _flat_g(loss_rl)
            g_mir_v = _flat_g(cfg.mirror_loss_weight * loss_mir)
            g_anc_v = _flat_g(cfg.anchor_weight * loss_anc) if cfg.anchor_weight > 0.0 else torch.zeros_like(g_rl_v)
            n_rl = float(g_rl_v.norm().item())
            n_mir = float(g_mir_v.norm().item())
            n_anc = float(g_anc_v.norm().item())
            cos_mr = float(torch.dot(g_rl_v, g_mir_v).item() / max(n_rl * n_mir, 1e-12))
            mirror_grad_telemetry.append({
                "step": int(step),
                "mirror_mse": round(float(loss_mir.detach()), 6),
                "grad_norm_rl": round(n_rl, 5),
                "grad_norm_mir_weighted": round(n_mir, 5),
                "grad_norm_anc_weighted": round(n_anc, 5),
                "ratio_mir_over_rl": round(n_mir / max(n_rl, 1e-8), 4),
                "cos_mir_rl": round(cos_mr, 4),
            })

        loss_actor = loss_rl + cfg.anchor_weight * loss_anc + (cfg.mirror_loss_weight * loss_mir if use_mirror else 0.0)
        _optimize_step(
            actor_opts, loss_actor, actor_params, max_norm=cfg.grad_clip_norm, clip_value=cfg.grad_clip_value
        )

        # 4. Critic GAE update on detached rollout
        steps_td = torch.stack(rollout)
        with torch.no_grad():
            vals = critic(steps_td["critic"])
            last_v = critic(obs["critic"])
        returns = gae_returns(
            vals,
            last_v,
            steps_td["reward"].unsqueeze(-1),
            steps_td["done"].unsqueeze(-1),
            cfg.gamma,
            cfg.lam,
        ).clamp(max=v_max)
        flat_c = steps_td["critic"].reshape(-1, steps_td["critic"].shape[-1])
        flat_r = returns.reshape(-1, 1)
        critic.requires_grad_(True)
        n_c = flat_c.shape[0]
        mb = max(1, n_c // cfg.critic_minibatches)
        last_c_loss = 0.0
        for _ in range(cfg.critic_epochs):
            perm = torch.randperm(n_c, generator=gen, device=device)
            for i in range(0, n_c, mb):
                ii = perm[i : i + mb]
                with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                    c_loss = 0.5 * (critic(flat_c[ii]).float() - flat_r[ii]).pow(2).mean()
                _optimize_step(critic_opts, c_loss, critic_params, max_norm=cfg.grad_clip_norm)
                last_c_loss = float(c_loss.detach())

        if step in (1, cfg.bptt_steps // 2, cfg.bptt_steps) or step in save_actor_steps:
            logs.append({
                "step": int(step),
                "img_return": round(float(ret.detach().mean()), 4),
                "img_return_old": round(float(ret[:b_sim_total].detach().mean()), 4) if b_sim_total > 0 else None,
                "img_return_new": round(float(ret[b_sim_total:].detach().mean()), 4) if b_new > 0 else None,
                "anchor_mse": round(float(loss_anc.detach()), 5),
                "anchor_mse_old": round(anc_mse_old, 5),
                "anchor_mse_new": round(anc_mse_new, 5),
                "mirror_mse": round(float(loss_mir.detach()), 6) if use_mirror else 0.0,
                "critic_loss": round(last_c_loss, 5),
                "survival_end": round(float(survival.detach().mean()), 4),
            })

        if save_actor_callback is not None and step in save_actor_steps:
            saved_callbacks[f"step{step}"] = save_actor_callback(step, bundle, critic)

    return {
        "bptt_time_s": round(time.time() - t_start, 2),
        "bptt_exposures": {
            "sim_gt_starts": int(b_old * cfg.bptt_steps),
            "sim_rts_starts": int(b_rts * cfg.bptt_steps),
            "new_starts": int(b_new * cfg.bptt_steps),
            "n_new_valid_starts": n_new_bptt_valid,
            "new_exposures_per_valid_start": round(float(b_new * cfg.bptt_steps / max(n_new_bptt_valid, 1)), 4),
        },
        "bptt_log": logs,
        "mirror_grad_telemetry": mirror_grad_telemetry,
        "saved_callbacks": saved_callbacks,
        "critic": critic,
        "critic_state_dict": critic.state_dict(),
    }


def save_continual_checkpoint(
    payload_template: dict[str, Any],
    bundle,
    critic: torch.nn.Module | None,
    out_path: Path,
    *,
    counters_update: dict[str, Any] | None = None,
) -> Path:
    """Save a complete inheritable Fleet V3 checkpoint INCLUDING updated Critic, WM, Encoders, Actor."""
    payload = copy.deepcopy(payload_template)
    counters = dict(payload.get("counters", {}))
    if counters_update:
        counters.update(counters_update)
    payload["counters"] = counters
    payload["actor"] = {k: v.detach().cpu() for k, v in bundle.actor.state_dict().items()}
    payload["history_encoder"] = {k: v.detach().cpu() for k, v in bundle.history_encoder.state_dict().items()}
    payload["fast_encoder"] = {k: v.detach().cpu() for k, v in bundle.fast_encoder.state_dict().items()}
    payload["dynamics"] = {k: v.detach().cpu() for k, v in bundle.dynamics.state_dict().items()}
    payload["latent_dynamics"] = {k: v.detach().cpu() for k, v in bundle.latent_dynamics.state_dict().items()}
    if critic is not None:
        payload["critic"] = {k: v.detach().cpu() for k, v in critic.state_dict().items()}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    return out_path
