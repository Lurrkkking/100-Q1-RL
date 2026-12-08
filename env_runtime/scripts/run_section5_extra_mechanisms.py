#!/usr/bin/env python3
"""Extra Section 5 Mechanistic Ablations (Isolated from Formal Pretraining Config).

Evaluates 4 specific mechanisms requested after initial Section 5.1/5.2 diagnostics:
  1. Quantitative relation between WM prediction loss (SIM & REAL H1/H8/H24) and true MuJoCo FD
     Action Jacobian accuracy (cos, mag_ratio, sign_agree, H8 return grad cos).
  2. Small-scale standalone ablation of optional physical Action JVP supervision on SIM samples
     only (lam_jvp in {0.0, 0.05, 0.20}) without modifying the formal pretraining config.
  3. Clean 3-way separation of:
       (a) Real prediction gain (real holdout H1/H8/H24 drop),
       (b) Sim gradient forgetting (true MuJoCo FD Jacobian/return-grad degradation + SIM/REAL grad conflict),
       (c) Actor model exploitation (img_return vs true_sim_return divergence across BPTT steps 0..60).
  4. Full comparison of Dynamics-only vs Joint (and WM0 control) under deeper Actor updates
     (bptt_steps=60, evaluating step0, 10, 20, 40, 60 — never cherry-picking early checkpoints).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from supermimic.utils.gencoord_helpers import compute_gencoord_state, decompose_rep_state

from q1_supermimic.algo.q1_learners import _build_q1_optimizers, add_encoder_sensor_noise
from q1_supermimic.continual.collector import (
    OLD_DR_PRESETS,
    ShiftSpec,
    build_shift_eval_env,
    eval_shift_policy_live,
)
from q1_supermimic.continual.deep_diagnostics import (
    eval_encoder_health_and_drift,
    eval_multistep_sensitivity_and_return_grad_vs_mujoco,
    eval_pred_vs_true_reward_gap,
    eval_rear_payload_1step_jacobian_vs_mujoco,
    eval_sim_real_actor_grad_conflict_and_anchor_audit,
)
from q1_supermimic.continual.diagnostics import (
    eval_action_jacobians_suite,
    eval_wm_horizons,
)
from q1_supermimic.continual.payload_eval import (
    build_payload_mjmodel,
    eval_payload_suite,
)
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    ExperiencePool,
    build_pool_from_dict,
    build_pool_from_npz_sessions,
    extract_wm_windows,
    sample_wm_slice,
)
from q1_supermimic.continual.trainer import (
    ContinualBPTTCfg,
    ContinualWMCfg,
    compute_provenance_weights,
    rollout_wm_slow_fast,
    save_continual_checkpoint,
    train_anchored_bptt,
    train_continual_wm,
)
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

BASE_10500_CKPT = Path(
    "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/"
    "q1_fleet_v3_slowfast_mdwalk2_nostand_armcoll_10500/checkpoints/checkpoint_it10500.pt"
)
SIM_TRAIN_PT = Path("/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/sim_gt_10500_train_72k_prestep.pt")
SIM_VAL_PT = Path("/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/sim_gt_10500_val_24k_prestep.pt")
REAL_INDEX_JSON = Path("/root/autodl-tmp/fleet_v4_real_aware/real_data_audit/verified_policy_version_index.json")

PAYLOAD_MODES = ("unloaded", "rear_rigid", "rear_pendulum", "front_rigid", "front_pendulum", "front_pendulum_coll")
PAYLOAD_REGIMES = ("stand", "fwd_05", "bwd_04", "lat_l", "yaw_p", "start_stop_fwd")


def _load_real_pools(device: str) -> tuple[ExperiencePool, ExperiencePool, ExperiencePool]:
    idx = json.loads(REAL_INDEX_JSON.read_text(encoding="utf-8"))
    train_paths = [Path(r["npz_path"]) for r in idx if r["split"] == "train"]
    holdout_paths = [Path(r["npz_path"]) for r in idx if r["split"] in ("holdout", "holdout_r3")]
    challenge_paths = [Path(r["npz_path"]) for r in idx if r["split"] == "latest_10_eval_challenge"]
    return (
        build_pool_from_npz_sessions(train_paths, provenance=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device),
        build_pool_from_npz_sessions(holdout_paths, provenance=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device),
        build_pool_from_npz_sessions(challenge_paths, provenance=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device),
    )


def _eval_old6(bundle, env_cache: dict[str, tuple], device: str) -> dict[str, Any]:
    per_preset = {
        p: eval_shift_policy_live(bundle, ShiftSpec(p, p), device=device, cached_env=env_cache[p])
        for p in OLD_DR_PRESETS
    }
    vals = list(per_preset.values())
    return {
        "nominal": per_preset["nominal"],
        "old6_mean_rew": round(sum(v["rew_rate"] for v in vals) / len(vals), 3),
        "old6_mean_fall_pct": round(sum(v["fall_pct"] for v in vals) / len(vals), 2),
        "old6_mean_vx_rmse": round(sum(v["vx_rmse"] for v in vals) / len(vals), 4),
    }


@torch.no_grad()
def precompute_sim_physical_jacobian_bank(
    sim_train: ExperiencePool,
    env_cfg: Q1VelocityEnvCfg,
    rep,
    *,
    n_samples: int = 256,
    eps: float = 0.01,
    L_s: int = 64,
    L_f: int = 16,
    device: str = "cuda:0",
    seed: int = 2026,
) -> dict[str, torch.Tensor]:
    """Precompute exact 1-step MuJoCo physical central-FD Jacobians d(next_rep)/da on SIM nominal probes.

    Used strictly as a standalone diagnostic supervision bank for the optional SIM Action-JVP ablation.
    """
    t0 = time.time()
    bb, tt = sim_train.valid_wm_starts(1, 64, respect_valid=True)
    # Sample from nominal trajectories (first 24 trajs in 72k pool = 6 presets * 24 trajs -> preset 0 is nominal)
    nom_mask = bb < min(24, sim_train.shape[0])
    if nom_mask.any():
        bb, tt = bb[nom_mask], tt[nom_mask]
    gen = torch.Generator(device=device).manual_seed(seed)
    n = min(n_samples, int(bb.numel()))
    perm = torch.randperm(int(bb.numel()), generator=gen, device=device)[:n]
    b, t0_idx = bb[perm], tt[perm]

    w = extract_wm_windows(sim_train, b, t0_idx, 1, L_s, L_f, include_pair=False)
    s0 = w["seq_s"][:, 0]       # (N, 57)
    a0 = w["seq_a"][:, 0]       # (N, 22)
    swin = w["swin"]            # (N, L_s, 97)
    smask = w["smask"]          # (N, L_s)
    fwin = w["fseq_raw"][:, :L_f]
    fmask = w["fseq_mask"][:, :L_f]

    A_dim = 22
    rep_dim = int(rep.rep_state_dim)
    env = Q1VelocityEnv(
        Q1VelocityEnvCfg(
            num_envs=2 * A_dim,
            physics_dt=env_cfg.physics_dt,
            decimation=env_cfg.decimation,
            episode_length_s=20.0,
            use_ideal_pd=env_cfg.use_ideal_pd,
            include_visuals=False,
            action_scale=env_cfg.action_scale,
            action_bound=env_cfg.action_bound,
            init_pos_z=env_cfg.init_pos_z,
            reward=env_cfg.reward,
            dr=Q1DRCfg(enabled=False, eval_preset="nominal"),
        ),
        device=device,
    )
    env.reset()

    eye = torch.eye(A_dim, device=device, dtype=torch.float32) * float(eps)
    deltas = torch.cat([eye, -eye], dim=0)  # (44, 22)
    inv_2eps = 1.0 / (2.0 * float(eps))

    J_rep = torch.zeros((n, rep_dim, A_dim), device=device, dtype=torch.float32)
    for i in range(n):
        s_i = s0[i]
        root_pos = s_i[:3].unsqueeze(0).expand(2 * A_dim, -1) + env.scene.env_origins
        root_pose = torch.cat([root_pos, s_i[3:7].unsqueeze(0).expand(2 * A_dim, -1)], dim=-1)
        root_vel = torch.cat([s_i[29:32], s_i[32:35]]).unsqueeze(0).expand(2 * A_dim, -1)
        env.robot.write_root_link_pose_to_sim(root_pose)
        env.robot.write_root_link_velocity_to_sim(root_vel)
        env.robot.write_joint_state_to_sim(
            s_i[7:29].unsqueeze(0).expand(2 * A_dim, -1),
            s_i[35:57].unsqueeze(0).expand(2 * A_dim, -1),
        )
        env.scene.write_data_to_sim()
        if hasattr(env.sim.data, "qacc_warmstart"):
            env.sim.data.qacc_warmstart.zero_()
        env.sim.forward()
        env.scene.update(0.0)
        _, _, _, _, extras = env.step(a0[i].unsqueeze(0) + deltas)
        post_rep = compute_gencoord_state(extras["post_step_full_state"])  # (44, rep_dim)
        J_rep[i] = (post_rep[:A_dim] - post_rep[A_dim:]).transpose(0, 1) * inv_2eps

    env.close()
    print(f"  [JVP Bank] Precomputed exact MuJoCo 1-step J_rep for {n} SIM states in {time.time() - t0:.1f}s", flush=True)
    return {
        "rep0": rep.represent(s0),
        "aux0": rep.extract_aux_state(s0),
        "a0": a0,
        "swin": swin,
        "smask": smask,
        "fwin": fwin,
        "fmask": fmask,
        "J_rep": J_rep,
    }


def train_continual_wm_with_sim_jvp(
    bundle,
    rep,
    wm_cfg_dict: dict[str, Any],
    hist_pool: ExperiencePool,
    new_pool: ExperiencePool,
    cfg: ContinualWMCfg,
    *,
    jvp_bank: dict[str, torch.Tensor],
    lam_jvp: float,
    jvp_batch: int = 32,
    jvp_eps: float = 0.01,
) -> dict[str, Any]:
    """Standalone experimental Joint WM update adding randomized physical Action-JVP loss on SIM samples ONLY."""
    t_start = time.time()
    device = hist_pool.device
    dyn = bundle.dynamics.train()
    slow_enc = bundle.history_encoder.train()
    fast_enc = bundle.fast_encoder.train()
    ldyn = bundle.latent_dynamics.train()

    for mod in (dyn, ldyn):
        for n in mod.normalizers():
            n.eval()
    slow_enc.input_normalizer.eval()
    fast_enc.input_normalizer.eval()

    mods = [dyn, slow_enc, fast_enc, ldyn]
    params = [p for m in mods for p in m.parameters()]
    for p in params:
        p.requires_grad_(True)
    opts = _build_q1_optimizers(mods, cfg.wm_lr, device=device)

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

    # Per-channel Bryson inverse-variance scale for 54D rep_state:
    # [z(1), g(3), v_b(3), w_b(3), qj(22), vj(22)]
    inv_scales = torch.cat([
        torch.full((1,), 1.0 / 0.05, device=device),
        torch.full((3,), 1.0 / float(wm_cfg_dict["nominal_error_root_pose_ori"]), device=device),
        torch.full((3,), 1.0 / float(wm_cfg_dict["nominal_error_lin_vel"]), device=device),
        torch.full((3,), 1.0 / float(wm_cfg_dict["nominal_error_ang_vel"]), device=device),
        torch.full((22,), 1.0 / float(wm_cfg_dict["nominal_error_joint_pos"]), device=device),
        torch.full((22,), 1.0 / float(wm_cfg_dict["nominal_error_joint_vel"]), device=device),
    ])  # (54,)

    H = int(cfg.wm_horizon)
    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)
    b_new = int(round(cfg.wm_batch * cfg.new_fraction))
    b_old = cfg.wm_batch - b_new
    n_bank = int(jvp_bank["a0"].shape[0])

    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    use_amp = str(device).startswith("cuda")
    loss_hist = []

    for step in range(cfg.wm_steps):
        parts = [
            sample_wm_slice(hist_pool, b_old, H, L_s, L_f, cfg.min_age, True, gen),
            sample_wm_slice(new_pool, b_new, H, L_s, L_f, cfg.min_age, cfg.use_validity_mask, gen),
        ]
        batch = {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}

        all_rep = rep.represent(batch["seq_s"])
        all_aux = rep.extract_aux_state(batch["seq_s"])
        seq_a = batch["seq_a"]

        w_sample, w_rpos = compute_provenance_weights(
            batch["prov_id"], batch["conf"], batch["valid"], cfg, w_gt["root_pos"]
        )
        w_sum = w_sample.sum().clamp(min=1e-6)

        swin_n = add_encoder_sensor_noise(batch["swin"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std)
        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            z_slow = slow_enc(swin_n, batch["smask"]).float()

        fseq_n = add_encoder_sensor_noise(batch["fseq_raw"], rep, fast_enc.cfg.torque_noise_std, fast_enc.cfg.imu_acc_noise_std)
        fwins = fseq_n.unfold(1, L_f, 1).transpose(-1, -2).contiguous()
        fmsks = batch["fseq_mask"].unfold(1, L_f, 1).contiguous()
        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            z_fast_0 = fast_enc(fwins[:, 0], fmsks[:, 0]).float()
        with torch.no_grad():
            B_f = fwins.shape[0]
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                zf_tgt = fast_enc(fwins[:, 1 : 1 + H].reshape(B_f * H, L_f, 97), fmsks[:, 1 : 1 + H].reshape(B_f * H, L_f)).float().view(B_f, H, -1).detach()

        pred_rep, pred_aux, pred_zf = rollout_wm_slow_fast(dyn, ldyn, all_rep[:, 0], all_aux[:, 0], seq_a, z_slow, z_fast_0)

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
                term = (sq_per_sample * w_rpos * w_sample).sum() / w_sum
            else:
                term = ((sq_per_sample * w_sample).sum() / w_sum) * wt_gt
            w_num = w_num + term * dim_k
            w_den = w_den + dim_k
        loss_state = w_num / w_den

        loss_fast = ((pred_zf - zf_tgt).pow(2).mean(dim=(1, 2)) * w_sample).sum() / w_sum
        pwin_n = add_encoder_sensor_noise(batch["pwin"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std)
        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            z_prev = slow_enc(pwin_n, batch["pmask"]).float()
        inv_w = batch["p_valid"] * w_sample
        loss_inv = ((z_slow - z_prev).pow(2).mean(dim=-1) * inv_w).sum() / inv_w.sum().clamp(min=1.0)

        # Optional randomized physical Action-JVP loss on SIM samples ONLY
        loss_jvp = torch.zeros((), device=device)
        if lam_jvp > 0.0:
            ji = torch.randint(0, n_bank, (jvp_batch,), generator=gen, device=device)
            r_j = jvp_bank["rep0"][ji]
            au_j = jvp_bank["aux0"][ji]
            a_j = jvp_bank["a0"][ji]
            J_phys_j = jvp_bank["J_rep"][ji]  # (Bj, 54, 22)
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                zs_j = slow_enc(jvp_bank["swin"][ji], jvp_bank["smask"][ji]).float()
                zf_j = fast_enc(jvp_bank["fwin"][ji], jvp_bank["fmask"][ji]).float()
            ctx_j = torch.cat([zs_j, zf_j], dim=-1)
            # Random Rademacher / normalized Gaussian probe direction u in R^22
            u = torch.randn((jvp_batch, 22), generator=gen, device=device)
            u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            _, rp_plus = dyn(r_j, a_j + jvp_eps * u, au_j, ctx_j)
            _, rp_minus = dyn(r_j, a_j - jvp_eps * u, au_j, ctx_j)
            jvp_wm = (rp_plus - rp_minus) / (2.0 * jvp_eps)
            jvp_phys = torch.einsum("bij,bj->bi", J_phys_j, u)
            # Bryson-normalized JVP MSE (velocity + orientation + joint pos/vel)
            loss_jvp = ((jvp_wm - jvp_phys) * inv_scales.unsqueeze(0)).pow(2).mean()

        total = loss_state + lam_fast * loss_fast + lam_inv * loss_inv + lam_jvp * loss_jvp
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for opt in opts:
            opt.step()

        if step in (0, cfg.wm_steps // 2, cfg.wm_steps - 1):
            loss_hist.append({
                "step": int(step),
                "loss_state": round(float(loss_state.detach()), 5),
                "loss_jvp": round(float(loss_jvp.detach()), 5),
                "loss_total": round(float(total.detach()), 5),
            })

    return {
        "wm_time_s": round(time.time() - t_start, 2),
        "lam_jvp": lam_jvp,
        "loss_hist": loss_hist,
    }


def _run_deep_bptt_eval(
    name: str,
    bundle,
    ref_bundle,
    base_payload: dict[str, Any],
    rep,
    tmp_env: Q1VelocityEnv,
    sim_train: ExperiencePool,
    sim_val: ExperiencePool,
    real_train: ExperiencePool,
    real_holdout: ExperiencePool,
    real_challenge: ExperiencePool,
    env_cache: dict[str, tuple],
    payload_models: dict[str, Any],
    *,
    bptt_steps: int,
    save_steps: tuple[int, ...],
    out_dir: Path,
    device: str,
    cached_jac_refs: dict[str, Any],
) -> dict[str, Any]:
    # Post-WM mechanistic diagnostics (including true MuJoCo FD 1-step & H8/H24)
    jac_nom, probes, base_jacs, fd_jacs = eval_action_jacobians_suite(
        bundle,
        ref_bundle,
        rep,
        sim_val,
        probes=cached_jac_refs.get("probes"),
        base_jacs=cached_jac_refs.get("base_jacs"),
        fd_jacs=cached_jac_refs.get("fd_jacs"),
        n_probes=16,
        seed=314,
    )
    cached_jac_refs["probes"] = probes
    cached_jac_refs["base_jacs"] = base_jacs
    cached_jac_refs["fd_jacs"] = fd_jacs

    post_wm = {
        "wm_sim_val": eval_wm_horizons(bundle, rep, sim_val, max_windows=512, seed=701),
        "wm_real_holdout_4": eval_wm_horizons(bundle, rep, real_holdout, max_windows=512, seed=702),
        "wm_real_challenge_10": eval_wm_horizons(bundle, rep, real_challenge, max_windows=512, seed=703),
        "jac_nominal": jac_nom,
        "jac_rear_rigid_vs_mujoco_fd": eval_rear_payload_1step_jacobian_vs_mujoco(bundle, rep, mass_kg=2.5, n_probes=8, eps=0.01, device=device),
        "multistep_and_return_grad_vs_mujoco_fd": eval_multistep_sensitivity_and_return_grad_vs_mujoco(
            bundle, rep, tmp_env, sim_val, horizons=(1, 8, 24), return_horizon=8, n_probes=8, eps=0.01, seed=414
        ),
        "encoder_health": eval_encoder_health_and_drift(bundle, ref_bundle, sim_val, real_holdout),
        "sim_real_grad_conflict": eval_sim_real_actor_grad_conflict_and_anchor_audit(
            bundle, ref_bundle, rep, tmp_env, base_payload, sim_train, real_train, ContinualBPTTCfg(bptt_horizon=24, anchor_weight=2.0, seed=142), diag_batch=128
        ),
    }

    j_fd = jac_nom["cand_vs_mujoco_fd"]["J_dvx"]
    jr = post_wm["jac_rear_rigid_vs_mujoco_fd"]["J_dvx_vs_mujoco_fd"]
    rg = post_wm["multistep_and_return_grad_vs_mujoco_fd"]["return_grad_wm_vs_mujoco_fd"]
    print(
        f"  [{name} post-WM] sim_h8={post_wm['wm_sim_val']['h8']['vxy']:.4f} real4_h8={post_wm['wm_real_holdout_4']['h8']['vxy']:.4f} | "
        f"J_dvx_FD(cos={j_fd['cos_mean']:.3f}, mag={j_fd['mag_ratio_mean']:.2f}, sgn={j_fd['sign_agree_mean']:.2f}) "
        f"rear_J_cos={jr['cos_mean']:.3f} | H8_retGrad_cos={rg['cos_mean']:.3f} | "
        f"cos(gSim,gReal)={post_wm['sim_real_grad_conflict']['cos_rl_sim_vs_rl_real']:.3f}",
        flush=True,
    )

    stages: dict[str, Any] = {}
    ckpt_dir = out_dir / "checkpoints" / name

    def _cb(step: int, cur_bundle, cur_critic):
        old6 = _eval_old6(cur_bundle, env_cache, device)
        pay = eval_payload_suite(
            cur_bundle, modes=PAYLOAD_MODES, regimes=PAYLOAD_REGIMES, mass_kg=2.5, eval_steps=300, device=device, cached_models=payload_models
        )
        rgap = eval_pred_vs_true_reward_gap(cur_bundle, rep, tmp_env, sim_val, horizon=24, n_starts=32, seed=616)
        stages[f"step{step}"] = {"old6": old6, "payload": pay, "pred_vs_true_reward_gap": rgap}
        if step == max(save_steps):
            save_continual_checkpoint(
                base_payload, cur_bundle, cur_critic, ckpt_dir / f"ckpt_step{step:03d}.pt",
                counters_update={"extra_exp": name, "bptt_step": step},
            )
        rr = pay["rear_rigid"]["summary"]
        rp = pay["rear_pendulum"]["summary"]
        fp = pay["front_pendulum"]["summary"]
        print(
            f"  [{name} step{step:02d}] nom={old6['nominal']['rew_rate']:.2f} old6={old6['old6_mean_rew']:.2f} | "
            f"rear_rig(surv={rr['mean_surv_s']:.2f}s,vx={rr['mean_vx_rmse']:.3f}) rear_pnd(vx={rp['mean_vx_rmse']:.3f}) "
            f"front_pnd(surv={fp['mean_surv_s']:.2f}s) | "
            f"img_vs_true_ret={rgap['wm_pred_return_mean']:.2f}/{rgap['true_sim_return_mean']:.2f} (gap={rgap['signed_gap_wm_minus_true']:+.2f})",
            flush=True,
        )
        return {"logged": True}

    bptt_cfg = ContinualBPTTCfg(
        bptt_steps=bptt_steps,
        bptt_batch=512,
        bptt_horizon=24,
        new_start_fraction=0.5,
        anchor_weight=2.0,
        anchor_new_fraction=0.0,
        seed=142,
    )
    bptt_res = train_anchored_bptt(
        bundle, ref_bundle, rep, tmp_env, base_payload, sim_train, real_train, bptt_cfg,
        save_actor_steps=save_steps, save_actor_callback=_cb,
    )
    return {"name": name, "post_wm": post_wm, "bptt_log": bptt_res["bptt_log"], "stages": stages}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/root/autodl-tmp/fleet_v4_real_aware/section5_extra_mechanisms"))
    ap.add_argument("--wm-steps", type=int, default=100)
    ap.add_argument("--bptt-steps", type=int, default=60)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "section5_extra_mechanisms_report.json"
    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}

    def _save():
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    device = args.device
    base_payload = torch.load(BASE_10500_CKPT, map_location="cpu", weights_only=False)
    ref_bundle = load_checkpoint_bundle(BASE_10500_CKPT, device=device)
    tmp_env = Q1VelocityEnv(Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_bundle.env_cfg.reward), device=device)
    rep = make_q1_gencoord_representation(tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device)

    sim_train = build_pool_from_dict(torch.load(SIM_TRAIN_PT, map_location="cpu", weights_only=False), label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device)
    sim_val = build_pool_from_dict(torch.load(SIM_VAL_PT, map_location="cpu", weights_only=False), label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device)
    real_train, real_holdout, real_challenge = _load_real_pools(device)

    env_cache = {p: build_shift_eval_env(ref_bundle.env_cfg, ShiftSpec(p, p), device=device) for p in OLD_DR_PRESETS}
    payload_models = {m: build_payload_mjmodel(m, mass_kg=2.5, include_visuals=False) for m in PAYLOAD_MODES}
    cached_jac_refs: dict[str, Any] = {}
    save_steps = (0, 10, 20, 40, args.bptt_steps)

    # ------------------------------------------------------------------
    # Part A: Deeper Actor Updates (bptt_steps=60): Dyn-only vs Joint (+ WM0 ctrl)
    # ------------------------------------------------------------------
    report.setdefault("deep_actor_bptt60", {})
    deep_specs = [
        ("WM0_bptt60", ContinualWMCfg(wm_steps=0, update_dynamics=False, update_slow_encoder=False, update_fast_encoder=False, update_latent_dynamics=False, seed=42)),
        ("Dyn_only_bptt60", ContinualWMCfg(wm_steps=args.wm_steps, wm_batch=256, wm_lr=1e-4, new_fraction=0.5, update_dynamics=True, update_slow_encoder=False, update_fast_encoder=False, update_latent_dynamics=True, seed=42)),
        ("Joint_bptt60", ContinualWMCfg(wm_steps=args.wm_steps, wm_batch=256, wm_lr=1e-4, new_fraction=0.5, update_dynamics=True, update_slow_encoder=True, update_fast_encoder=True, update_latent_dynamics=True, seed=42)),
    ]
    for exp_name, wcfg in deep_specs:
        if exp_name in report["deep_actor_bptt60"]:
            continue
        print(f"\n=== [Part A Deep BPTT60: {exp_name}] ===", flush=True)
        b = load_checkpoint_bundle(BASE_10500_CKPT, device=device)
        wres = train_continual_wm(b, rep, base_payload["config"]["wm"], sim_train, real_train, wcfg)
        res = _run_deep_bptt_eval(
            exp_name, b, ref_bundle, base_payload, rep, tmp_env, sim_train, sim_val, real_train, real_holdout, real_challenge,
            env_cache, payload_models, bptt_steps=args.bptt_steps, save_steps=save_steps, out_dir=args.out_dir, device=device,
            cached_jac_refs=cached_jac_refs,
        )
        res["wm_result"] = wres
        report["deep_actor_bptt60"][exp_name] = res
        _save()

    # ------------------------------------------------------------------
    # Part B: Optional Physical Action-JVP Supervision on SIM Samples Only
    # ------------------------------------------------------------------
    report.setdefault("sim_jvp_ablation", {})
    jvp_bank = precompute_sim_physical_jacobian_bank(sim_train, ref_bundle.env_cfg, rep, n_samples=256, eps=0.01, device=device)
    for lam_jvp in (0.05, 0.20):
        exp_name = f"Joint_simJVP_{str(lam_jvp).replace('.', 'p')}_bptt60"
        if exp_name in report["sim_jvp_ablation"]:
            continue
        print(f"\n=== [Part B SIM Physical Action-JVP Ablation: {exp_name}] ===", flush=True)
        b = load_checkpoint_bundle(BASE_10500_CKPT, device=device)
        wcfg = ContinualWMCfg(wm_steps=args.wm_steps, wm_batch=256, wm_lr=1e-4, new_fraction=0.5, seed=42)
        wres = train_continual_wm_with_sim_jvp(
            b, rep, base_payload["config"]["wm"], sim_train, real_train, wcfg,
            jvp_bank=jvp_bank, lam_jvp=lam_jvp, jvp_batch=32, jvp_eps=0.01,
        )
        res = _run_deep_bptt_eval(
            exp_name, b, ref_bundle, base_payload, rep, tmp_env, sim_train, sim_val, real_train, real_holdout, real_challenge,
            env_cache, payload_models, bptt_steps=args.bptt_steps, save_steps=save_steps, out_dir=args.out_dir, device=device,
            cached_jac_refs=cached_jac_refs,
        )
        res["wm_result"] = wres
        report["sim_jvp_ablation"][exp_name] = res
        _save()

    for item in env_cache.values():
        item[0].close()
    tmp_env.close()
    print(f"\n[Section 5 Extra Mechanisms] COMPLETE -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
