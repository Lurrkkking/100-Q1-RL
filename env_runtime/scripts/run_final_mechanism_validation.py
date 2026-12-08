#!/usr/bin/env python3
"""Final Concentrated Mechanism Validation (2x2 Matrix from D_group_10500).

Arms (all initialized from D_group_10500, 25% SIM_GT + 25% SIM_RTS + 50% REAL_RTS,
WM100 + Actor BPTT60, saving step 0/5/10/20/30/40/60, preserving Foot Width & Anchor=2.0):
  1. D-Joint       : Mirror OFF, Action-JVP OFF
  2. D-Mirror      : Mirror ON (w=0.5, symmetric SIM replay ONLY), Action-JVP OFF
  3. D-JVP         : Mirror OFF, Action-JVP ON (lam_jvp=0.05, SIM_GT physical FD ONLY)
  4. D-Mirror-JVP  : Mirror ON (w=0.5), Action-JVP ON (lam_jvp=0.05)

Baselines evaluated under identical 9-point protocol:
  - BASE_10500
  - D_group_10500 (unmodified pretrain)
  - BASE10500_Joint (step20 from Section 6 + step60 from Section 5 extra mechanisms)

Supports --mode repeat --repeat-arms ... --seeds 1042,2042 for multi-seed confirmation
of winning arms without expanding the ablation matrix.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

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
)
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.scripts.eval_gait_symmetry import evaluate_gait_and_symmetry
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

BASE_10500_CKPT = Path(
    "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/"
    "q1_fleet_v3_slowfast_mdwalk2_nostand_armcoll_10500/checkpoints/checkpoint_it10500.pt"
)
DGROUP_10500_CKPT = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/runs/d_group_sim_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt"
)
BASE_JOINT_S20_CKPT = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/section6_validation/checkpoints/BASE10500_Joint_50GT_50REAL/ckpt_step020.pt"
)
BASE_JOINT_S60_CKPT = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/section5_extra_mechanisms/checkpoints/Joint_bptt60/ckpt_step060.pt"
)

DG_SIM_GT_TRAIN = Path("/root/autodl-tmp/fleet_v4_real_aware/sim_pools_d_group/d_group_10500_sim_gt_train_72k_prestep.pt")
DG_SIM_GT_VAL = Path("/root/autodl-tmp/fleet_v4_real_aware/sim_pools_d_group/d_group_10500_sim_gt_val_24k_prestep.pt")
DG_SIM_RTS_TRAIN = Path("/root/autodl-tmp/fleet_v4_real_aware/sim_pools_d_group/d_group_10500_sim_rts_train_72k_prestep.pt")
DG_SIM_RTS_VAL = Path("/root/autodl-tmp/fleet_v4_real_aware/sim_pools_d_group/d_group_10500_sim_rts_val_24k_prestep.pt")
BASE_SIM_VAL = Path("/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/sim_gt_10500_val_24k_prestep.pt")
REAL_INDEX_JSON = Path("/root/autodl-tmp/fleet_v4_real_aware/real_data_audit/verified_policy_version_index.json")

PAYLOAD_MODES = (
    "unloaded",
    "rear_rigid",
    "rear_pendulum",
    "front_rigid",
    "front_pendulum",
    "front_pendulum_coll",
)
PAYLOAD_REGIMES = ("stand", "fwd_05", "bwd_04", "lat_l", "yaw_p", "start_stop_fwd")
SAVE_STEPS = (0, 5, 10, 20, 30, 40, 60)
FULL_GAIT_STEPS = (0, 20, 40, 60)

# In 72k pool (6 presets x 24 trajs = 144 trajs), ONLY the first 4 presets (96 trajs:
# nominal, friction_low, friction_high, torso_payload) are physically L/R symmetric.
# arm_payload (96..119) and leg_payload (120..143) have asymmetric L/R masses and are strictly excluded from Mirror Loss!
SYMMETRIC_SIM_N_TRAJS = 96


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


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


def _slice_symmetric_pool(pool_dict: dict[str, Any], *, label_mode: str, device: str) -> ExperiencePool:
    """Extract strictly L/R symmetric SIM trajectories (first 96 of 144 = nominal, fric_low, fric_high, torso_payload)."""
    T = int(pool_dict["starts"].shape[1])
    return build_pool_from_dict(
        pool_dict,
        label_mode=label_mode,
        step_convention=STEP_CONVENTION_PRE,
        n_transitions=SYMMETRIC_SIM_N_TRAJS * T,
        device=device,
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
        "per_preset": per_preset,
    }


@torch.no_grad()
def precompute_sim_gt_jvp_bank(
    sim_gt_train: ExperiencePool,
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
    """Precompute exact 1-step MuJoCo physical central-FD Jacobians d(next_rep)/da on nominal SIM_GT states ONLY."""
    t0 = time.time()
    bb, tt = sim_gt_train.valid_wm_starts(1, 64, respect_valid=True)
    nom_mask = bb < min(24, sim_gt_train.shape[0])
    bb, tt = bb[nom_mask], tt[nom_mask]
    gen = torch.Generator(device=device).manual_seed(seed)
    n = min(n_samples, int(bb.numel()))
    perm = torch.randperm(int(bb.numel()), generator=gen, device=device)[:n]
    b, t0_idx = bb[perm], tt[perm]

    w = extract_wm_windows(sim_gt_train, b, t0_idx, 1, L_s, L_f, include_pair=False)
    s0 = w["seq_s"][:, 0]
    a0 = w["seq_a"][:, 0]
    swin, smask = w["swin"], w["smask"]
    fwin, fmask = w["fseq_raw"][:, :L_f], w["fseq_mask"][:, :L_f]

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
    deltas = torch.cat([eye, -eye], dim=0)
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
        post_rep = compute_gencoord_state(extras["post_step_full_state"])
        J_rep[i] = (post_rep[:A_dim] - post_rep[A_dim:]).transpose(0, 1) * inv_2eps

    env.close()
    print(f"  [JVP Bank] Precomputed MuJoCo 1-step J_rep on {n} D_group nominal SIM_GT states in {time.time() - t0:.1f}s", flush=True)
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


def train_continual_wm_3pool_optional_jvp(
    bundle,
    rep,
    wm_cfg_dict: dict[str, Any],
    sim_gt_pool: ExperiencePool,
    sim_rts_pool: ExperiencePool,
    real_pool: ExperiencePool,
    cfg: ContinualWMCfg,
    *,
    jvp_bank: dict[str, torch.Tensor] | None = None,
    lam_jvp: float = 0.0,
    jvp_batch: int = 32,
    jvp_eps: float = 0.01,
) -> dict[str, Any]:
    """3-pool (25% SIM_GT + 25% SIM_RTS + 50% REAL_RTS) Joint WM update with optional SIM_GT-only Action-JVP.

    Uses a dedicated RNG `jvp_gen` for JVP sampling so the main WM batch stream is 100% identical
    whether `lam_jvp == 0.0` or `lam_jvp > 0.0`. Logs exact JVP vs prediction gradient contributions.
    """
    t_start = time.time()
    device = sim_gt_pool.device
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
    inv_scales = torch.cat([
        torch.full((1,), 1.0 / 0.05, device=device),
        torch.full((3,), 1.0 / float(wm_cfg_dict["nominal_error_root_pose_ori"]), device=device),
        torch.full((3,), 1.0 / float(wm_cfg_dict["nominal_error_lin_vel"]), device=device),
        torch.full((3,), 1.0 / float(wm_cfg_dict["nominal_error_ang_vel"]), device=device),
        torch.full((22,), 1.0 / float(wm_cfg_dict["nominal_error_joint_pos"]), device=device),
        torch.full((22,), 1.0 / float(wm_cfg_dict["nominal_error_joint_vel"]), device=device),
    ])

    H = int(cfg.wm_horizon)
    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)
    b_new = int(round(cfg.wm_batch * cfg.new_fraction))
    b_rts = int(round(cfg.wm_batch * cfg.sim_rts_fraction))
    b_old = cfg.wm_batch - b_new - b_rts
    assert b_old >= 0 and b_rts >= 0 and b_new >= 0

    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    jvp_gen = torch.Generator(device=device).manual_seed(cfg.seed + 9999)
    use_amp = str(device).startswith("cuda")
    use_jvp = bool(lam_jvp > 0.0 and jvp_bank is not None)
    n_bank = int(jvp_bank["a0"].shape[0]) if use_jvp else 0

    loss_hist: list[dict[str, Any]] = []
    jvp_grad_telemetry: list[dict[str, Any]] = []

    for step in range(cfg.wm_steps):
        parts = []
        if b_old > 0:
            parts.append(sample_wm_slice(sim_gt_pool, b_old, H, L_s, L_f, cfg.min_age, True, gen))
        if b_rts > 0:
            parts.append(sample_wm_slice(sim_rts_pool, b_rts, H, L_s, L_f, cfg.min_age, True, gen))
        if b_new > 0:
            parts.append(sample_wm_slice(real_pool, b_new, H, L_s, L_f, cfg.min_age, cfg.use_validity_mask, gen))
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

        loss_pred = loss_state + lam_fast * loss_fast + lam_inv * loss_inv
        loss_jvp = torch.zeros((), device=device)

        if use_jvp:
            assert jvp_bank is not None
            ji = torch.randint(0, n_bank, (jvp_batch,), generator=jvp_gen, device=device)
            r_j = jvp_bank["rep0"][ji]
            au_j = jvp_bank["aux0"][ji]
            a_j = jvp_bank["a0"][ji]
            J_phys_j = jvp_bank["J_rep"][ji]
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                zs_j = slow_enc(jvp_bank["swin"][ji], jvp_bank["smask"][ji]).float()
                zf_j = fast_enc(jvp_bank["fwin"][ji], jvp_bank["fmask"][ji]).float()
            ctx_j = torch.cat([zs_j, zf_j], dim=-1)
            u = torch.randn((jvp_batch, 22), generator=jvp_gen, device=device)
            u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            _, rp_plus = dyn(r_j, a_j + jvp_eps * u, au_j, ctx_j)
            _, rp_minus = dyn(r_j, a_j - jvp_eps * u, au_j, ctx_j)
            jvp_wm = (rp_plus - rp_minus) / (2.0 * jvp_eps)
            jvp_phys = torch.einsum("bij,bj->bi", J_phys_j, u)
            loss_jvp = ((jvp_wm - jvp_phys) * inv_scales.unsqueeze(0)).pow(2).mean()

        if use_jvp and step in (0, cfg.wm_steps // 2, cfg.wm_steps - 1):
            def _flat_wm_g(loss_term: torch.Tensor) -> torch.Tensor:
                gs = torch.autograd.grad(loss_term, params, retain_graph=True, allow_unused=True)
                return torch.cat([
                    (g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), device=device))
                    for g, p in zip(gs, params, strict=True)
                ])
            gp = _flat_wm_g(loss_pred)
            gj = _flat_wm_g(lam_jvp * loss_jvp)
            np_v, nj_v = float(gp.norm().item()), float(gj.norm().item())
            cos_pj = float(torch.dot(gp, gj).item() / max(np_v * nj_v, 1e-12))
            jvp_grad_telemetry.append({
                "step": int(step),
                "loss_pred": round(float(loss_pred.detach()), 5),
                "loss_jvp_raw": round(float(loss_jvp.detach()), 5),
                "loss_jvp_weighted": round(float((lam_jvp * loss_jvp).detach()), 5),
                "grad_norm_pred": round(np_v, 5),
                "grad_norm_jvp_weighted": round(nj_v, 5),
                "ratio_jvp_over_pred": round(nj_v / max(np_v, 1e-8), 4),
                "cos_jvp_pred": round(cos_pj, 4),
            })

        total = loss_pred + (lam_jvp * loss_jvp if use_jvp else 0.0)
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
                "loss_fast": round(float(loss_fast.detach()), 5),
                "loss_inv": round(float(loss_inv.detach()), 5),
                "loss_jvp_raw": round(float(loss_jvp.detach()), 5) if use_jvp else 0.0,
                "loss_total": round(float(total.detach()), 5),
            })

    return {
        "wm_time_s": round(time.time() - t_start, 2),
        "batch_split": {"sim_gt": b_old, "sim_rts": b_rts, "new": b_new},
        "lam_jvp": lam_jvp,
        "loss_hist": loss_hist,
        "jvp_grad_telemetry": jvp_grad_telemetry,
    }


def _eval_baseline_checkpoint(
    name: str,
    ckpt_path: Path,
    ref_ckpt_path: Path,
    sim_val_gt: ExperiencePool,
    sim_val_rts: ExperiencePool,
    real_holdout: ExperiencePool,
    real_challenge: ExperiencePool,
    payload_models: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    print(f"\n=== [Baseline 9-Point Eval: {name}] ===", flush=True)
    bundle = load_checkpoint_bundle(ckpt_path, device=device)
    ref_bundle = load_checkpoint_bundle(ref_ckpt_path, device=device)
    tmp_env = Q1VelocityEnv(Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=bundle.env_cfg.reward), device=device)
    rep = make_q1_gencoord_representation(tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device)
    env_cache = {p: build_shift_eval_env(bundle.env_cfg, ShiftSpec(p, p), device=device) for p in OLD_DR_PRESETS}

    old6 = _eval_old6(bundle, env_cache, device)
    for item in env_cache.values():
        item[0].close()

    gait = evaluate_gait_and_symmetry(bundle, device=device, envs_per_regime=4, eval_steps=300)
    payload = eval_payload_suite(
        bundle, modes=PAYLOAD_MODES, regimes=PAYLOAD_REGIMES, mass_kg=2.5, eval_steps=300, device=device, cached_models=payload_models
    )
    wm_sim_gt = eval_wm_horizons(bundle, rep, sim_val_gt, max_windows=512, seed=701)
    wm_sim_rts = eval_wm_horizons(bundle, rep, sim_val_rts, max_windows=512, seed=704)
    wm_r4 = eval_wm_horizons(bundle, rep, real_holdout, max_windows=512, seed=702)
    wm_r10 = eval_wm_horizons(bundle, rep, real_challenge, max_windows=512, seed=703)
    jac_nom, _, _, _ = eval_action_jacobians_suite(bundle, ref_bundle, rep, sim_val_gt, n_probes=16, seed=314)
    jac_rear = eval_rear_payload_1step_jacobian_vs_mujoco(bundle, rep, mass_kg=2.5, n_probes=8, eps=0.01, device=device)
    ms_ret = eval_multistep_sensitivity_and_return_grad_vs_mujoco(
        bundle, rep, tmp_env, sim_val_gt, horizons=(1, 8, 24), return_horizons=(8, 24), n_probes=8, eps=0.01, seed=414
    )
    enc = eval_encoder_health_and_drift(bundle, ref_bundle, sim_val_gt, real_holdout)
    rgap = eval_pred_vs_true_reward_gap(bundle, rep, tmp_env, sim_val_gt, horizon=24, n_starts=32, seed=616)
    tmp_env.close()

    gs = gait["summary"]
    rr = payload["rear_rigid"]["summary"]
    rp = payload["rear_pendulum"]["summary"]
    fc = payload["front_pendulum_coll"]["summary"]
    print(
        f"  [{name}] old6_vx={old6['old6_mean_vx_rmse']:.4f} | gait(fw={gs['foot_width_mean_m']:.4f},<d0={gs['foot_width_below_d0_pct']:.1f}%,yaw08={gs['fwd08_yaw_drift_deg_s']:+.2f},bwd={gs['bwd04_yaw_drift_deg_s']:+.2f},legAsym={gs['fwd08_leg_rom_asym_pct']:.1f}%) | "
        f"rear(rig vx={rr['mean_vx_rmse']:.3f}/pMax={rr['max_abs_pitch_deg']:.1f}, pnd vx={rp['mean_vx_rmse']:.3f}/pMax={rp['max_abs_pitch_deg']:.1f}) | "
        f"front_coll(con={fc['total_payload_leg_contacts']},ov={fc['max_vx_overshoot']:.2f}) | "
        f"retGrad(H8/H24)={ms_ret['return_grads_by_horizon']['h8']['cos_mean']:.3f}/{ms_ret['return_grads_by_horizon']['h24']['cos_mean']:.3f}",
        flush=True,
    )
    return {
        "name": name,
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": _sha256_file(ckpt_path),
        "old6": old6,
        "gait_symmetry": gait,
        "payload": payload,
        "wm_sim_val_gt": wm_sim_gt,
        "wm_sim_val_rts": wm_sim_rts,
        "wm_real_holdout_4": wm_r4,
        "wm_real_challenge_10": wm_r10,
        "jac_nominal": jac_nom,
        "jac_rear_rigid_vs_mujoco_fd": jac_rear,
        "multistep_and_return_grad_vs_mujoco_fd": ms_ret,
        "encoder_health_and_drift": enc,
        "pred_vs_true_reward_gap": rgap,
    }


def _run_matrix_arm(
    arm_name: str,
    *,
    enable_mirror: bool,
    lam_jvp: float,
    wm_seed: int,
    bptt_seed: int,
    base_payload: dict[str, Any],
    ref_bundle,
    rep,
    tmp_env: Q1VelocityEnv,
    sim_gt_train: ExperiencePool,
    sim_gt_val: ExperiencePool,
    sim_rts_train: ExperiencePool,
    sim_rts_val: ExperiencePool,
    sym_gt_train: ExperiencePool,
    sym_rts_train: ExperiencePool,
    real_train: ExperiencePool,
    real_holdout: ExperiencePool,
    real_challenge: ExperiencePool,
    jvp_bank: dict[str, torch.Tensor],
    env_cache: dict[str, tuple],
    payload_models: dict[str, Any],
    cached_jac_refs: dict[str, Any],
    out_dir: Path,
    device: str,
) -> dict[str, Any]:
    t0 = time.time()
    print(
        f"\n=== [Arm: {arm_name}] Mirror={enable_mirror} (w=0.5 symSIM) | JVP={lam_jvp} (SIM_GT FD) | seeds=({wm_seed},{bptt_seed}) ===",
        flush=True,
    )
    bundle = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)

    wm_cfg = ContinualWMCfg(
        wm_steps=100,
        wm_batch=256,
        wm_lr=1e-4,
        wm_horizon=8,
        new_fraction=0.50,
        sim_rts_fraction=0.25,
        seed=wm_seed,
    )
    wm_res = train_continual_wm_3pool_optional_jvp(
        bundle,
        rep,
        base_payload["config"]["wm"],
        sim_gt_train,
        sim_rts_train,
        real_train,
        wm_cfg,
        jvp_bank=jvp_bank if lam_jvp > 0.0 else None,
        lam_jvp=lam_jvp,
        jvp_batch=32,
        jvp_eps=0.01,
    )
    if wm_res["jvp_grad_telemetry"]:
        jt = wm_res["jvp_grad_telemetry"][-1]
        print(
            f"  WM100 done ({wm_res['wm_time_s']}s) | JVP grad: ratio={jt['ratio_jvp_over_pred']:.4f}, cos(jvp,pred)={jt['cos_jvp_pred']:+.3f}",
            flush=True,
        )
    else:
        print(f"  WM100 done ({wm_res['wm_time_s']}s) | JVP=OFF", flush=True)

    # Post-WM full mechanistic diagnostics (REAL4/10 H1/8/24, FD Jacobian, H8 & H24 return grad, Encoder drift)
    jac_nom, probes, base_jacs, fd_jacs = eval_action_jacobians_suite(
        bundle,
        ref_bundle,
        rep,
        sim_gt_val,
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
        "wm_sim_val_gt": eval_wm_horizons(bundle, rep, sim_gt_val, max_windows=512, seed=701),
        "wm_sim_val_rts": eval_wm_horizons(bundle, rep, sim_rts_val, max_windows=512, seed=704),
        "wm_real_holdout_4": eval_wm_horizons(bundle, rep, real_holdout, max_windows=512, seed=702),
        "wm_real_challenge_10": eval_wm_horizons(bundle, rep, real_challenge, max_windows=512, seed=703),
        "jac_nominal": jac_nom,
        "jac_rear_rigid_vs_mujoco_fd": eval_rear_payload_1step_jacobian_vs_mujoco(bundle, rep, mass_kg=2.5, n_probes=8, eps=0.01, device=device),
        "multistep_and_return_grad_vs_mujoco_fd": eval_multistep_sensitivity_and_return_grad_vs_mujoco(
            bundle, rep, tmp_env, sim_gt_val, horizons=(1, 8, 24), return_horizons=(8, 24), n_probes=8, eps=0.01, seed=414
        ),
        "encoder_health_and_drift": eval_encoder_health_and_drift(bundle, ref_bundle, sim_gt_val, real_holdout),
        "sim_real_grad_conflict_and_anchor2_audit": eval_sim_real_actor_grad_conflict_and_anchor_audit(
            bundle, ref_bundle, rep, tmp_env, base_payload, sim_gt_train, real_train,
            ContinualBPTTCfg(bptt_horizon=24, anchor_weight=2.0, seed=bptt_seed), diag_batch=128
        ),
    }

    jf = jac_nom["cand_vs_mujoco_fd"]["J_dvx"]
    jr = post_wm["jac_rear_rigid_vs_mujoco_fd"]["J_dvx_vs_mujoco_fd"]
    rh8 = post_wm["multistep_and_return_grad_vs_mujoco_fd"]["return_grads_by_horizon"]["h8"]
    rh24 = post_wm["multistep_and_return_grad_vs_mujoco_fd"]["return_grads_by_horizon"]["h24"]
    eh = post_wm["encoder_health_and_drift"]
    print(
        f"  [post-WM] R4_H8={post_wm['wm_real_holdout_4']['h8']['vxy']:.4f} R10_H8={post_wm['wm_real_challenge_10']['h8']['vxy']:.4f} | "
        f"J_FD(c={jf['cos_mean']:.3f},m={jf['mag_ratio_mean']:.2f},s={jf['sign_agree_mean']:.2f}) rearJ={jr['cos_mean']:.3f} | "
        f"retGrad(H8/H24)={rh8['cos_mean']:.3f}/{rh24['cos_mean']:.3f} | "
        f"preAct(s/r)={eh['sim_action_shift']['pre_actor_rms']:.4f}/{eh['real_action_shift']['pre_actor_rms']:.4f}",
        flush=True,
    )

    stages: dict[str, Any] = {}
    ckpt_dir = out_dir / "checkpoints" / arm_name

    def _cb(step: int, cur_bundle, cur_critic):
        ckpt_p = save_continual_checkpoint(
            base_payload,
            cur_bundle,
            cur_critic,
            ckpt_dir / f"ckpt_step{step:03d}.pt",
            counters_update={"final_round_arm": arm_name, "bptt_step": step, "wm_seed": wm_seed, "bptt_seed": bptt_seed},
        )
        old6 = _eval_old6(cur_bundle, env_cache, device)
        pay = eval_payload_suite(
            cur_bundle, modes=PAYLOAD_MODES, regimes=PAYLOAD_REGIMES, mass_kg=2.5, eval_steps=300, device=device, cached_models=payload_models
        )
        rgap = eval_pred_vs_true_reward_gap(cur_bundle, rep, tmp_env, sim_gt_val, horizon=24, n_starts=32, seed=616)
        ev: dict[str, Any] = {
            "ckpt_path": str(ckpt_p),
            "ckpt_sha256": _sha256_file(ckpt_p),
            "old6": old6,
            "payload": pay,
            "pred_vs_true_reward_gap": rgap,
        }
        if step in FULL_GAIT_STEPS:
            ev["gait_symmetry"] = evaluate_gait_and_symmetry(cur_bundle, device=device, envs_per_regime=4, eval_steps=300)
        stages[f"step{step}"] = ev

        rr = pay["rear_rigid"]["summary"]
        rp = pay["rear_pendulum"]["summary"]
        fc = pay["front_pendulum_coll"]["summary"]
        g_str = ""
        if "gait_symmetry" in ev:
            gs = ev["gait_symmetry"]["summary"]
            g_str = f" | gait(fw={gs['foot_width_mean_m']:.3f},<d0={gs['foot_width_below_d0_pct']:.1f}%,yaw08={gs['fwd08_yaw_drift_deg_s']:+.2f},bwd={gs['bwd04_yaw_drift_deg_s']:+.2f},leg={gs['fwd08_leg_rom_asym_pct']:.1f}%)"
        print(
            f"  [step{step:02d}] old6_vx={old6['old6_mean_vx_rmse']:.4f} fall={old6['old6_mean_fall_pct']:.1f}% | "
            f"rear(rig vx={rr['mean_vx_rmse']:.3f}/p={rr['max_abs_pitch_deg']:.1f}, pnd vx={rp['mean_vx_rmse']:.3f}/p={rp['max_abs_pitch_deg']:.1f}) | "
            f"fcoll(surv={fc['mean_surv_s']:.2f}s,con={fc['total_payload_leg_contacts']},ov={fc['max_vx_overshoot']:.2f}) | "
            f"gap={rgap['signed_gap_wm_minus_true']:+.3f}{g_str}",
            flush=True,
        )
        return {"saved": True}

    bptt_cfg = ContinualBPTTCfg(
        bptt_steps=60,
        bptt_batch=512,
        bptt_horizon=24,
        new_start_fraction=0.50,
        sim_rts_start_fraction=0.25,
        anchor_weight=2.0,
        anchor_new_fraction=0.0,
        anchor_sim_rts_fraction=0.50,
        enable_mirror_loss=enable_mirror,
        mirror_loss_weight=0.5,
        mirror_batch=256,
        mirror_sim_rts_fraction=0.50,
        seed=bptt_seed,
    )
    bptt_res = train_anchored_bptt(
        bundle,
        ref_bundle,
        rep,
        tmp_env,
        base_payload,
        sim_gt_train,
        real_train,
        bptt_cfg,
        sim_rts_pool=sim_rts_train,
        mirror_sym_gt_pool=sym_gt_train,
        mirror_sym_rts_pool=sym_rts_train,
        save_actor_steps=SAVE_STEPS,
        save_actor_callback=_cb,
    )

    if bptt_res["mirror_grad_telemetry"]:
        mt0, mte = bptt_res["mirror_grad_telemetry"][0], bptt_res["mirror_grad_telemetry"][-1]
        print(
            f"  [Mirror Grad] step1 ratio={mt0['ratio_mir_over_rl']:.4f} cos={mt0['cos_mir_rl']:+.3f} -> "
            f"step60 ratio={mte['ratio_mir_over_rl']:.4f} cos={mte['cos_mir_rl']:+.3f}",
            flush=True,
        )

    return {
        "arm_name": arm_name,
        "enable_mirror": enable_mirror,
        "lam_jvp": lam_jvp,
        "wm_seed": wm_seed,
        "bptt_seed": bptt_seed,
        "elapsed_s": round(time.time() - t0, 2),
        "wm_result": wm_res,
        "post_wm_diagnostics": post_wm,
        "bptt_exposures": bptt_res["bptt_exposures"],
        "bptt_log": bptt_res["bptt_log"],
        "mirror_grad_telemetry": bptt_res["mirror_grad_telemetry"],
        "stages": stages,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Final Concentrated 2x2 Mechanism Validation from D_group_10500.")
    ap.add_argument("--out-dir", type=Path, default=Path("/root/autodl-tmp/fleet_v4_real_aware/final_round_validation"))
    ap.add_argument("--mode", choices=("main", "repeat"), default="main")
    ap.add_argument("--only-arm", type=str, default=None, help="Run only one matrix arm (for parallel execution).")
    ap.add_argument("--report-file", type=Path, default=None, help="Optional per-process report JSON path.")
    ap.add_argument("--repeat-arms", type=str, default="D-Mirror-JVP,D-Joint")
    ap.add_argument("--seeds", type=str, default="1042,2042")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_file if args.report_file is not None else (args.out_dir / "final_mechanism_validation_report.json")
    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}

    def _save():
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    device = args.device
    print(f"[Final Validation mode={args.mode}] Loading D_group_10500 & pools on {device}...", flush=True)
    base_payload = torch.load(DGROUP_10500_CKPT, map_location="cpu", weights_only=False)
    ref_bundle = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    tmp_env = Q1VelocityEnv(Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_bundle.env_cfg.reward), device=device)
    rep = make_q1_gencoord_representation(tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device)

    gt_tr_d = torch.load(DG_SIM_GT_TRAIN, map_location="cpu", weights_only=False)
    rts_tr_d = torch.load(DG_SIM_RTS_TRAIN, map_location="cpu", weights_only=False)
    sim_gt_train = build_pool_from_dict(gt_tr_d, label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device)
    sim_rts_train = build_pool_from_dict(rts_tr_d, label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device)
    sym_gt_train = _slice_symmetric_pool(gt_tr_d, label_mode=PROVENANCE_SIM_GT, device=device)
    sym_rts_train = _slice_symmetric_pool(rts_tr_d, label_mode=PROVENANCE_REAL_EST, device=device)

    sim_gt_val = build_pool_from_dict(torch.load(DG_SIM_GT_VAL, map_location="cpu", weights_only=False), label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device)
    sim_rts_val = build_pool_from_dict(torch.load(DG_SIM_RTS_VAL, map_location="cpu", weights_only=False), label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device)
    base_sim_val = build_pool_from_dict(torch.load(BASE_SIM_VAL, map_location="cpu", weights_only=False), label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device)
    real_train, real_holdout, real_challenge = _load_real_pools(device)

    payload_models = {m: build_payload_mjmodel(m, mass_kg=2.5, include_visuals=False) for m in PAYLOAD_MODES}
    env_cache = {p: build_shift_eval_env(ref_bundle.env_cfg, ShiftSpec(p, p), device=device) for p in OLD_DR_PRESETS}
    cached_jac_refs: dict[str, Any] = {}

    if args.mode == "main":
        # 1. Unified 9-point baselines (skip when running a single parallel arm worker)
        if args.only_arm is None:
            report.setdefault("baselines", {})
            baseline_specs = [
                ("BASE_10500", BASE_10500_CKPT, BASE_10500_CKPT, base_sim_val),
                ("D_group_10500", DGROUP_10500_CKPT, DGROUP_10500_CKPT, sim_gt_val),
                ("BASE10500_Joint_step20", BASE_JOINT_S20_CKPT, BASE_10500_CKPT, base_sim_val),
                ("BASE10500_Joint_step60", BASE_JOINT_S60_CKPT, BASE_10500_CKPT, base_sim_val),
            ]
            for bname, bckpt, rckpt, sval in baseline_specs:
                if bname in report["baselines"] or not bckpt.exists():
                    continue
                report["baselines"][bname] = _eval_baseline_checkpoint(
                    bname, bckpt, rckpt, sval, sim_rts_val, real_holdout, real_challenge, payload_models, device
                )
                _save()

        # 2. Precompute SIM_GT physical FD JVP bank once for D_group_10500
        jvp_bank = precompute_sim_gt_jvp_bank(sim_gt_train, ref_bundle.env_cfg, rep, n_samples=256, eps=0.01, device=device)

        # 3. 2x2 Experiment Matrix (seed 42 / 142)
        report.setdefault("matrix_arms", {})
        matrix_specs = [
            ("D-Joint", False, 0.0),
            ("D-Mirror", True, 0.0),
            ("D-JVP", False, 0.05),
            ("D-Mirror-JVP", True, 0.05),
        ]
        if args.only_arm is not None:
            matrix_specs = [s for s in matrix_specs if s[0] == args.only_arm]
            assert matrix_specs, f"Unknown --only-arm={args.only_arm!r}"
        for arm_name, use_mir, lam_jvp in matrix_specs:
            if arm_name in report["matrix_arms"]:
                print(f"  [Skip] {arm_name} already completed.", flush=True)
                continue
            report["matrix_arms"][arm_name] = _run_matrix_arm(
                arm_name,
                enable_mirror=use_mir,
                lam_jvp=lam_jvp,
                wm_seed=42,
                bptt_seed=142,
                base_payload=base_payload,
                ref_bundle=ref_bundle,
                rep=rep,
                tmp_env=tmp_env,
                sim_gt_train=sim_gt_train,
                sim_gt_val=sim_gt_val,
                sim_rts_train=sim_rts_train,
                sim_rts_val=sim_rts_val,
                sym_gt_train=sym_gt_train,
                sym_rts_train=sym_rts_train,
                real_train=real_train,
                real_holdout=real_holdout,
                real_challenge=real_challenge,
                jvp_bank=jvp_bank,
                env_cache=env_cache,
                payload_models=payload_models,
                cached_jac_refs=cached_jac_refs,
                out_dir=args.out_dir,
                device=device,
            )
            _save()

    else:
        # Multi-seed confirmation mode for winning arm(s)
        arm_cfg_map = {
            "D-Joint": (False, 0.0),
            "D-Mirror": (True, 0.0),
            "D-JVP": (False, 0.05),
            "D-Mirror-JVP": (True, 0.05),
        }
        jvp_bank = precompute_sim_gt_jvp_bank(sim_gt_train, ref_bundle.env_cfg, rep, n_samples=256, eps=0.01, device=device)
        report.setdefault("seed_replications", {})
        req_arms = [a.strip() for a in args.repeat_arms.split(",") if a.strip()]
        req_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        for arm_base in req_arms:
            use_mir, lam_jvp = arm_cfg_map[arm_base]
            for s in req_seeds:
                key = f"{arm_base}_seed{s}"
                if key in report["seed_replications"]:
                    continue
                report["seed_replications"][key] = _run_matrix_arm(
                    key,
                    enable_mirror=use_mir,
                    lam_jvp=lam_jvp,
                    wm_seed=s,
                    bptt_seed=s + 100,
                    base_payload=base_payload,
                    ref_bundle=ref_bundle,
                    rep=rep,
                    tmp_env=tmp_env,
                    sim_gt_train=sim_gt_train,
                    sim_gt_val=sim_gt_val,
                    sim_rts_train=sim_rts_train,
                    sim_rts_val=sim_rts_val,
                    sym_gt_train=sym_gt_train,
                    sym_rts_train=sym_rts_train,
                    real_train=real_train,
                    real_holdout=real_holdout,
                    real_challenge=real_challenge,
                    jvp_bank=jvp_bank,
                    env_cache=env_cache,
                    payload_models=payload_models,
                    cached_jac_refs=cached_jac_refs,
                    out_dir=args.out_dir,
                    device=device,
                )
                _save()

    for item in env_cache.values():
        item[0].close()
    tmp_env.close()
    print(f"\n[Final Validation mode={args.mode}] COMPLETE -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
