"""Deep Mechanistic Continual-Learning Diagnostics (Section 5.2 & Section 7).

All physical ground-truth comparisons (1-step Jacobian, H8/H24 multi-step action sensitivity,
H8 return gradient consistency, and H24 closed-loop pred-vs-true reward gap) are computed
directly against live MuJoCo physics (never solely against BASE_10500).
"""
from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn.functional as F
from supermimic.utils.gencoord_helpers import compute_gencoord_state, decompose_rep_state
from tensordict import TensorDict

from q1_supermimic.algo.q1_learners import add_encoder_sensor_noise
from q1_supermimic.algo.q1_models import build_q1_critic
from q1_supermimic.assets.q1_asset import (
    Q1_CANONICAL_JOINT_NAMES,
    Q1_INIT_POS_Z,
)
from q1_supermimic.continual.diagnostics import (
    PROPULSION_JOINT_INDICES,
    _compare_jacobians,
)
from q1_supermimic.continual.payload_eval import (
    EFFORT_LIM_CANON,
    KD_CANON,
    KP_CANON,
    Q_DEF_CANON,
    _quat_to_rotmat,
    build_payload_mjmodel,
)
from q1_supermimic.continual.pool import (
    ExperiencePool,
    extract_bptt_starts,
    extract_wm_windows,
    sample_bptt_starts,
)
from q1_supermimic.continual.trainer import ContinualBPTTCfg, rollout_wm_slow_fast
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg
from q1_supermimic.env.task_reward import compute_q1_task_reward
from q1_supermimic.env.task_wm_env import TaskWorldModelEnv


def _effective_rank(z: torch.Tensor) -> float:
    """Roy-Vetterli effective rank = exp(Shannon entropy of normalized singular values)."""
    zc = z.float() - z.float().mean(dim=0, keepdim=True)
    if zc.shape[0] < 2:
        return 0.0
    s = torch.linalg.svdvals(zc)
    s = s[s > 1e-8]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    ent = -(p * torch.log(p.clamp(min=1e-12))).sum()
    return float(torch.exp(ent).item())


@torch.no_grad()
def eval_encoder_health_and_drift(
    cand_bundle,
    ref_bundle,
    sim_pool: ExperiencePool,
    real_pool: ExperiencePool,
    *,
    max_samples: int = 512,
    min_age: int = 64,
    seed: int = 515,
) -> dict[str, Any]:
    """Evaluate Slow/Fast Encoder representation health, drift vs ref, Sim-Real latent gap, and pre-Actor action shift."""
    device = sim_pool.device
    slow_c = cand_bundle.history_encoder.eval()
    fast_c = cand_bundle.fast_encoder.eval()
    slow_r = ref_bundle.history_encoder.eval()
    fast_r = ref_bundle.fast_encoder.eval()
    actor_r = ref_bundle.actor.eval()
    actor_c = cand_bundle.actor.eval()
    L_s = int(slow_c.history_length)
    L_f = int(fast_c.history_length)
    H_a = int(cand_bundle.history_length)

    def _encode_pool(pool: ExperiencePool, s_seed: int) -> dict[str, torch.Tensor]:
        gen = torch.Generator(device=device).manual_seed(s_seed)
        bb, tt = pool.valid_bptt_starts(min_age, respect_valid=True)
        n = min(max_samples, int(bb.numel()))
        perm = torch.randperm(int(bb.numel()), generator=gen, device=device)[:n]
        st = extract_bptt_starts(pool, bb[perm], tt[perm], L_s, L_f, H_a)
        zs_c = slow_c(st["enc_history"], st["enc_valid_mask"]).float()
        zf_c = fast_c(st["fast_enc_history"], st["fast_enc_valid_mask"]).float()
        zs_r = slow_r(st["enc_history"], st["enc_valid_mask"]).float()
        zf_r = fast_r(st["fast_enc_history"], st["fast_enc_valid_mask"]).float()
        td_ref = TensorDict(
            {"history": st["sensor_window"], "command": st["command"], "context": torch.cat([zs_r, zf_r], dim=-1)},
            batch_size=[n],
            device=device,
        )
        td_pre = TensorDict(
            {"history": st["sensor_window"], "command": st["command"], "context": torch.cat([zs_c, zf_c], dim=-1)},
            batch_size=[n],
            device=device,
        )
        a_ref = actor_r(td_ref).float()
        a_pre_actor_drift = actor_r(td_pre).float()  # Frozen ref Actor fed NEW Encoder latents!
        a_cur = actor_c(td_pre).float()
        return {
            "zs_c": zs_c,
            "zf_c": zf_c,
            "zs_r": zs_r,
            "zf_r": zf_r,
            "a_ref": a_ref,
            "a_pre": a_pre_actor_drift,
            "a_cur": a_cur,
        }

    sim_e = _encode_pool(sim_pool, seed)
    real_e = _encode_pool(real_pool, seed + 1)

    def _stats(z_c: torch.Tensor, z_r: torch.Tensor) -> dict[str, float]:
        std_c = z_c.std(dim=0)
        diff = z_c - z_r
        cos = F.cosine_similarity(z_c, z_r, dim=-1)
        rel_drift = diff.norm(dim=-1) / z_r.norm(dim=-1).clamp(min=1e-6)
        return {
            "std_mean": round(float(std_c.mean().item()), 5),
            "std_min": round(float(std_c.min().item()), 5),
            "dead_dims_lt_1e3": int((std_c < 1e-3).sum().item()),
            "eff_rank": round(_effective_rank(z_c), 3),
            "drift_l2_mean": round(float(diff.norm(dim=-1).mean().item()), 5),
            "drift_rel_mean": round(float(rel_drift.mean().item()), 5),
            "cos_vs_ref": round(float(cos.mean().item()), 5),
        }

    def _act_shift(a_ref: torch.Tensor, a_pre: torch.Tensor, a_cur: torch.Tensor) -> dict[str, float]:
        d_pre = a_pre - a_ref
        d_cur = a_cur - a_ref
        return {
            "pre_actor_rms": round(float(d_pre.pow(2).mean().sqrt().item()), 5),
            "pre_actor_l2": round(float(d_pre.norm(dim=-1).mean().item()), 5),
            "pre_actor_max_abs": round(float(d_pre.abs().max().item()), 5),
            "cur_actor_rms": round(float(d_cur.pow(2).mean().sqrt().item()), 5),
            "cur_actor_l2": round(float(d_cur.norm(dim=-1).mean().item()), 5),
        }

    def _domain_gap(z_sim: torch.Tensor, z_real: torch.Tensor) -> dict[str, float]:
        mu_s, mu_r = z_sim.mean(dim=0), z_real.mean(dim=0)
        std_s = z_sim.std(dim=0).mean().clamp(min=1e-6)
        mean_shift = float((mu_s - mu_r).norm().item())
        # Normalized mean shift (dimensionless Mahalanobis-like proxy)
        norm_shift = float(((mu_s - mu_r).abs() / z_sim.std(dim=0).clamp(min=1e-4)).mean().item())
        cos_mu = float(F.cosine_similarity(mu_s.unsqueeze(0), mu_r.unsqueeze(0)).item())
        return {
            "mean_l2_gap": round(mean_shift, 5),
            "mean_zscore_gap": round(norm_shift, 4),
            "std_ratio_real_over_sim": round(float((z_real.std(dim=0).mean() / std_s).item()), 4),
            "mean_cos_sim_real": round(cos_mu, 4),
        }

    return {
        "sim_slow": _stats(sim_e["zs_c"], sim_e["zs_r"]),
        "sim_fast": _stats(sim_e["zf_c"], sim_e["zf_r"]),
        "real_slow": _stats(real_e["zs_c"], real_e["zs_r"]),
        "real_fast": _stats(real_e["zf_c"], real_e["zf_r"]),
        "sim_action_shift": _act_shift(sim_e["a_ref"], sim_e["a_pre"], sim_e["a_cur"]),
        "real_action_shift": _act_shift(real_e["a_ref"], real_e["a_pre"], real_e["a_cur"]),
        "sim_real_latent_gap": {
            "slow": _domain_gap(sim_e["zs_c"], real_e["zs_c"]),
            "fast": _domain_gap(sim_e["zf_c"], real_e["zf_c"]),
        },
    }


def eval_multistep_sensitivity_and_return_grad_vs_mujoco(
    cand_bundle,
    rep,
    tmp_env: Q1VelocityEnv,
    val_pool: ExperiencePool,
    *,
    horizons: tuple[int, ...] = (1, 8, 24),
    return_horizon: int = 8,
    return_horizons: tuple[int, ...] | None = None,
    n_probes: int = 8,
    eps: float = 0.01,
    gamma: float = 0.99,
    seed: int = 414,
) -> dict[str, Any]:
    """Compare WM H1/H8/H24 multi-step action sensitivity and H8/H24 BPTT return gradients directly vs MuJoCo FD."""
    device = val_pool.device
    ret_hs = tuple(sorted(set(return_horizons))) if return_horizons is not None else (int(return_horizon),)
    max_h = max(max(horizons), max(ret_hs))
    L_s = int(cand_bundle.history_encoder.history_length)
    L_f = int(cand_bundle.fast_encoder.history_length)

    bb, tt = val_pool.valid_wm_starts(max_h, 64, respect_valid=True)
    nom_mask = bb < min(8, val_pool.shape[0])
    if nom_mask.any():
        bb, tt = bb[nom_mask], tt[nom_mask]
    gen = torch.Generator(device=device).manual_seed(seed)
    n_p = min(n_probes, int(bb.numel()))
    perm = torch.randperm(int(bb.numel()), generator=gen, device=device)[:n_p]
    b, t0 = bb[perm], tt[perm]

    w = extract_wm_windows(val_pool, b, t0, max_h, L_s, L_f, include_pair=False)
    seq_s = w["seq_s"]  # (N, max_h+1, 57)
    seq_a = w["seq_a"]  # (N, max_h, 22)
    # Commands and prev_action along the window
    t_steps = t0.unsqueeze(1) + torch.arange(max_h, device=device).unsqueeze(0)
    seq_cmd = val_pool.command[b.unsqueeze(1), t_steps]  # (N, max_h, 3)
    prev_a0 = val_pool.prev_action[b, t0]  # (N, 22)

    dyn = cand_bundle.dynamics.eval()
    ldyn = cand_bundle.latent_dynamics.eval()
    slow_enc = cand_bundle.history_encoder.eval()
    fast_enc = cand_bundle.fast_encoder.eval()
    for mod in (dyn, ldyn, slow_enc, fast_enc):
        mod.requires_grad_(False)

    with torch.no_grad():
        z_s = slow_enc(w["swin"], w["smask"]).float()
        z_f0 = fast_enc(w["fseq_raw"][:, :L_f], w["fseq_mask"][:, :L_f]).float()
        rep0 = rep.represent(seq_s[:, 0])
        aux0 = rep.extract_aux_state(seq_s[:, 0])

    A_dim = 22
    prop_idx = list(PROPULSION_JOINT_INDICES)

    # 1. WM autograd multi-step sensitivity + H8/H24 return gradients w.r.t. a_0
    wm_J_vb: dict[int, torch.Tensor] = {h: torch.zeros((n_p, 3, A_dim), device=device) for h in horizons}
    wm_J_qp: dict[int, torch.Tensor] = {h: torch.zeros((n_p, len(prop_idx), A_dim), device=device) for h in horizons}
    wm_g_rets: dict[int, torch.Tensor] = {rh: torch.zeros((n_p, A_dim), device=device) for rh in ret_hs}
    max_ret_h = max(ret_hs)

    for i in range(n_p):
        a0 = seq_a[i : i + 1, 0].detach().clone().requires_grad_(True)
        a_rest = seq_a[i : i + 1, 1:].detach()
        a_seq_i = torch.cat([a0.unsqueeze(1), a_rest], dim=1)
        pred_rep, pred_aux, _ = rollout_wm_slow_fast(
            dyn, ldyn, rep0[i : i + 1], aux0[i : i + 1], a_seq_i, z_s[i : i + 1], z_f0[i : i + 1]
        )

        # Discounted task reward over each requested return horizon
        ret_i = torch.zeros((), device=device)
        pa_prev = prev_a0[i : i + 1]
        for k in range(max_ret_h):
            a_k = a_seq_i[:, k]
            r_k, _ = compute_q1_task_reward(
                aux_state=pred_aux[:, k],
                rep_state=pred_rep[:, k],
                action=a_k,
                last_action=pa_prev,
                cmd=seq_cmd[i : i + 1, k],
                fk=tmp_env.fk,
                default_joint_pos=tmp_env.default_joint_pos,
                soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
                posture_weights=tmp_env.posture_weights,
                cfg=cand_bundle.env_cfg.reward,
                dt=float(tmp_env.step_dt),
            )
            ret_i = ret_i + (gamma ** k) * r_k[0]
            pa_prev = a_k
            if (k + 1) in wm_g_rets:
                wm_g_rets[k + 1][i] = torch.autograd.grad(ret_i, a0, retain_graph=True)[0][0].detach()

        for hi_idx, h in enumerate(horizons):
            _, _, pv, _, pq, _ = decompose_rep_state(pred_rep[:, h - 1])
            for c in range(3):
                wm_J_vb[h][i, c] = torch.autograd.grad(pv[0, c], a0, retain_graph=True)[0][0].detach()
            for j_i, pj in enumerate(prop_idx):
                is_last = (hi_idx == len(horizons) - 1) and (j_i == len(prop_idx) - 1)
                wm_J_qp[h][i, j_i] = torch.autograd.grad(pq[0, pj], a0, retain_graph=not is_last)[0][0].detach()

    # 2. True MuJoCo physics central FD (44 parallel envs!)
    env = Q1VelocityEnv(
        Q1VelocityEnvCfg(
            num_envs=2 * A_dim,
            physics_dt=cand_bundle.env_cfg.physics_dt,
            decimation=cand_bundle.env_cfg.decimation,
            episode_length_s=20.0,
            use_ideal_pd=cand_bundle.env_cfg.use_ideal_pd,
            include_visuals=False,
            action_scale=cand_bundle.env_cfg.action_scale,
            action_bound=cand_bundle.env_cfg.action_bound,
            init_pos_z=cand_bundle.env_cfg.init_pos_z,
            reward=cand_bundle.env_cfg.reward,
            dr=Q1DRCfg(enabled=False, eval_preset="nominal"),
        ),
        device=device,
    )
    env.reset()

    eye = torch.eye(A_dim, device=device, dtype=torch.float32) * float(eps)
    deltas = torch.cat([eye, -eye], dim=0)  # (44, 22)
    inv_2eps = 1.0 / (2.0 * float(eps))

    fd_J_vb: dict[int, torch.Tensor] = {h: torch.zeros((n_p, 3, A_dim), device=device) for h in horizons}
    fd_J_qp: dict[int, torch.Tensor] = {h: torch.zeros((n_p, len(prop_idx), A_dim), device=device) for h in horizons}
    fd_g_rets: dict[int, torch.Tensor] = {rh: torch.zeros((n_p, A_dim), device=device) for rh in ret_hs}

    with torch.no_grad():
        for i in range(n_p):
            s_i = seq_s[i, 0].to(device)
            root_pos = s_i[:3].unsqueeze(0).expand(2 * A_dim, -1) + env.scene.env_origins
            root_quat = s_i[3:7].unsqueeze(0).expand(2 * A_dim, -1)
            root_pose = torch.cat([root_pos, root_quat], dim=-1)
            root_vel = torch.cat([s_i[29:32], s_i[32:35]]).unsqueeze(0).expand(2 * A_dim, -1)
            qj = s_i[7:29].unsqueeze(0).expand(2 * A_dim, -1)
            vj = s_i[35:57].unsqueeze(0).expand(2 * A_dim, -1)

            env.robot.write_root_link_pose_to_sim(root_pose)
            env.robot.write_root_link_velocity_to_sim(root_vel)
            env.robot.write_joint_state_to_sim(qj, vj)
            env.scene.write_data_to_sim()
            if hasattr(env.sim.data, "qacc_warmstart"):
                env.sim.data.qacc_warmstart.zero_()
            env.sim.forward()
            env.scene.update(0.0)
            env.last_action.copy_(prev_a0[i].unsqueeze(0).expand(2 * A_dim, -1))

            ret_sim = torch.zeros(2 * A_dim, device=device)
            pa_prev = prev_a0[i].unsqueeze(0).expand(2 * A_dim, -1)
            for k in range(max_h):
                if k == 0:
                    acts = seq_a[i, 0].unsqueeze(0) + deltas
                else:
                    acts = seq_a[i, k].unsqueeze(0).expand(2 * A_dim, -1)
                _, _, _, _, extras = env.step(acts)
                s_post = extras["post_step_full_state"]
                post_rep = compute_gencoord_state(s_post)
                if k < max_ret_h:
                    r_k, _ = compute_q1_task_reward(
                        aux_state=s_post[:, :7],
                        rep_state=post_rep,
                        action=acts,
                        last_action=pa_prev,
                        cmd=seq_cmd[i, k].unsqueeze(0).expand(2 * A_dim, -1),
                        fk=tmp_env.fk,
                        default_joint_pos=tmp_env.default_joint_pos,
                        soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
                        posture_weights=tmp_env.posture_weights,
                        cfg=cand_bundle.env_cfg.reward,
                        dt=float(tmp_env.step_dt),
                    )
                    ret_sim = ret_sim + (gamma ** k) * r_k
                    pa_prev = acts
                    if (k + 1) in fd_g_rets:
                        fd_g_rets[k + 1][i] = (ret_sim[:A_dim] - ret_sim[A_dim:]) * inv_2eps
                h_now = k + 1
                if h_now in horizons:
                    _, _, pv, _, pq, _ = decompose_rep_state(post_rep)
                    fd_J_vb[h_now][i] = (pv[:A_dim] - pv[A_dim:]).transpose(0, 1) * inv_2eps
                    fd_J_qp[h_now][i] = (pq[:A_dim, prop_idx] - pq[A_dim:, prop_idx]).transpose(0, 1) * inv_2eps

    env.close()

    primary_rh = ret_hs[0]
    out: dict[str, Any] = {
        "n_probes": n_p,
        "eps": eps,
        "return_horizon": primary_rh,
        "return_grad_wm_vs_mujoco_fd": _compare_jacobians(wm_g_rets[primary_rh], fd_g_rets[primary_rh]),
        "return_grads_by_horizon": {
            f"h{rh}": _compare_jacobians(wm_g_rets[rh], fd_g_rets[rh]) for rh in ret_hs
        },
        "multistep_sensitivity": {},
    }
    for h in horizons:
        out["multistep_sensitivity"][f"h{h}"] = {
            "J_vb_vs_mujoco_fd": _compare_jacobians(wm_J_vb[h], fd_J_vb[h]),
            "J_qprop_vs_mujoco_fd": _compare_jacobians(wm_J_qp[h], fd_J_qp[h]),
        }
    return out


@torch.no_grad()
def eval_pred_vs_true_reward_gap(
    bundle,
    rep,
    tmp_env: Q1VelocityEnv,
    val_pool: ExperiencePool,
    *,
    horizon: int = 24,
    n_starts: int = 32,
    gamma: float = 0.99,
    seed: int = 616,
) -> dict[str, Any]:
    """Roll out the exact same Actor from identical start states in WM vs true MuJoCo and measure reward gap."""
    device = val_pool.device
    L_s = int(bundle.history_encoder.history_length)
    L_f = int(bundle.fast_encoder.history_length)
    H_a = int(bundle.history_length)

    bb, tt = val_pool.valid_bptt_starts(64, respect_valid=True)
    nom_mask = bb < min(8, val_pool.shape[0])
    if nom_mask.any():
        bb, tt = bb[nom_mask], tt[nom_mask]
    gen = torch.Generator(device=device).manual_seed(seed)
    n = min(n_starts, int(bb.numel()))
    perm = torch.randperm(int(bb.numel()), generator=gen, device=device)[:n]
    st = extract_bptt_starts(val_pool, bb[perm], tt[perm], L_s, L_f, H_a)

    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    actor = bundle.actor.eval()
    z_s = slow_enc(st["enc_history"], st["enc_valid_mask"]).float()
    z_f = fast_enc(st["fast_enc_history"], st["fast_enc_valid_mask"]).float()

    wm_env = TaskWorldModelEnv(
        dynamics=bundle.dynamics.eval(),
        representation=rep,
        fk=tmp_env.fk,
        default_joint_pos=tmp_env.default_joint_pos,
        soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
        posture_weights=tmp_env.posture_weights,
        reward_cfg=bundle.env_cfg.reward,
        history_length=H_a,
        amp_module=None,  # Pure task reward for clean 1:1 comparison with MuJoCo task reward
        use_phase_clock_obs=False,
        actor_uses_context=True,
        latent_dynamics=bundle.latent_dynamics.eval(),
        use_torch_compile=False,
    )

    td_start = TensorDict(
        {
            "state": st["state"],
            "prev_action": st["prev_action"],
            "command": st["command"],
            "sensor_window": st["sensor_window"],
            "pad_mask": st["pad_mask"],
            "z_slow": z_s,
            "z_fast": z_f,
            "sim_ctx": torch.cat([z_s, z_f], dim=-1),
        },
        batch_size=[n],
        device=device,
    )
    obs_wm = wm_env.reset(td_start)
    ret_wm = torch.zeros(n, device=device)
    surv_wm = torch.ones(n, device=device)
    wm_actions = []
    for t in range(horizon):
        a_t = actor(obs_wm).float()
        wm_actions.append(a_t)
        obs_wm, _, term_p, task_r, _ = wm_env.step(a_t)
        ret_wm = ret_wm + (gamma ** t) * surv_wm * task_r
        surv_wm = surv_wm * (1.0 - term_p)

    # True MuJoCo closed-loop rollout from identical starts
    env = Q1VelocityEnv(
        Q1VelocityEnvCfg(
            num_envs=n,
            physics_dt=bundle.env_cfg.physics_dt,
            decimation=bundle.env_cfg.decimation,
            episode_length_s=20.0,
            use_ideal_pd=bundle.env_cfg.use_ideal_pd,
            include_visuals=False,
            action_scale=bundle.env_cfg.action_scale,
            action_bound=bundle.env_cfg.action_bound,
            init_pos_z=bundle.env_cfg.init_pos_z,
            reward=bundle.env_cfg.reward,
            dr=Q1DRCfg(enabled=False, eval_preset="nominal"),
        ),
        device=device,
    )
    env.reset()
    s0 = st["state"].to(device)
    root_pos = s0[:, :3] + env.scene.env_origins
    root_pose = torch.cat([root_pos, s0[:, 3:7]], dim=-1)
    root_vel = torch.cat([s0[:, 29:32], s0[:, 32:35]], dim=-1)
    env.robot.write_root_link_pose_to_sim(root_pose)
    env.robot.write_root_link_velocity_to_sim(root_vel)
    env.robot.write_joint_state_to_sim(s0[:, 7:29], s0[:, 35:57])
    env.scene.write_data_to_sim()
    if hasattr(env.sim.data, "qacc_warmstart"):
        env.sim.data.qacc_warmstart.zero_()
    env.sim.forward()
    env.scene.update(0.0)
    env.last_action.copy_(st["prev_action"])
    env.commands.copy_(st["command"])

    hist = st["sensor_window"].clone()
    enc_hist = st["enc_history"].clone()
    enc_mask = st["enc_valid_mask"].clone()
    z_s_sim = z_s.clone()
    ret_true = torch.zeros(n, device=device)
    alive_true = torch.ones(n, device=device)
    pa_prev = st["prev_action"].clone()
    bound = float(bundle.env_cfg.action_bound)

    for t in range(horizon):
        z_f_sim = fast_enc(enc_hist[:, -L_f:], enc_mask[:, -L_f:]).float()
        td_s = TensorDict(
            {"history": hist, "command": st["command"], "context": torch.cat([z_s_sim, z_f_sim], dim=-1)},
            batch_size=[n],
            device=device,
        )
        a_t = torch.clamp(actor(td_s).float(), -bound, bound)
        obs_dict, _, term, _, extras = env.step(a_t)
        s_post = extras["post_step_full_state"]
        r_t, _ = compute_q1_task_reward(
            aux_state=s_post[:, :7],
            rep_state=compute_gencoord_state(s_post),
            action=a_t,
            last_action=pa_prev,
            cmd=st["command"],
            fk=tmp_env.fk,
            default_joint_pos=tmp_env.default_joint_pos,
            soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
            posture_weights=tmp_env.posture_weights,
            cfg=bundle.env_cfg.reward,
            dt=float(tmp_env.step_dt),
        )
        ret_true = ret_true + (gamma ** t) * alive_true * r_t
        alive_true = alive_true * (~term).float()
        pa_prev = a_t
        o_act = obs_dict["actor"]
        o_enc = torch.cat([o_act, obs_dict["motor_torque"], obs_dict["imu_accel"]], dim=-1)
        hist = torch.cat([hist[:, 1:], o_act.unsqueeze(1)], dim=1)
        enc_hist = torch.cat([enc_hist[:, 1:], o_enc.unsqueeze(1)], dim=1)
        enc_mask = torch.cat([enc_mask[:, 1:], torch.ones((n, 1), dtype=torch.bool, device=device)], dim=1)

    env.close()

    gap = ret_wm - ret_true
    return {
        "n_starts": n,
        "horizon": horizon,
        "wm_pred_return_mean": round(float(ret_wm.mean().item()), 4),
        "true_sim_return_mean": round(float(ret_true.mean().item()), 4),
        "signed_gap_wm_minus_true": round(float(gap.mean().item()), 4),
        "abs_gap_mean": round(float(gap.abs().mean().item()), 4),
        "wm_surv_end": round(float(surv_wm.mean().item()), 4),
        "true_surv_end": round(float(alive_true.mean().item()), 4),
    }


def eval_sim_real_actor_grad_conflict_and_anchor_audit(
    bundle,
    ref_bundle,
    rep,
    tmp_env: Q1VelocityEnv,
    payload: dict[str, Any],
    sim_pool: ExperiencePool,
    real_pool: ExperiencePool,
    bptt_cfg: ContinualBPTTCfg,
    *,
    diag_batch: int = 128,
) -> dict[str, Any]:
    """Audit SIM vs REAL Actor BPTT gradient conflict and Anchor=2 gradient dominance/alignment."""
    device = sim_pool.device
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
    critic.eval().requires_grad_(False)

    wm_env = TaskWorldModelEnv(
        dynamics=bundle.dynamics.eval(),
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
        latent_dynamics=bundle.latent_dynamics.eval(),
        use_torch_compile=False,
    )
    for mod in (bundle.dynamics, bundle.latent_dynamics, bundle.history_encoder, bundle.fast_encoder, rep):
        mod.eval().requires_grad_(False)
    if bundle.amp_module is not None:
        bundle.amp_module.discriminator.eval().requires_grad_(False)

    actor = bundle.actor.eval()
    actor_params = list(actor.parameters())
    for p in actor_params:
        p.requires_grad_(True)

    L_s = int(bundle.history_encoder.history_length)
    L_f = int(bundle.fast_encoder.history_length)
    H_a = int(bundle.history_length)
    v_max = wm_env.max_step_reward / (1.0 - bptt_cfg.gamma)
    gen = torch.Generator(device=device).manual_seed(bptt_cfg.seed + 1234)
    use_amp = str(device).startswith("cuda")

    def _bptt_rl_grad(pool: ExperiencePool) -> tuple[torch.Tensor, float, float]:
        st = sample_bptt_starts(pool, diag_batch, L_s, L_f, H_a, bptt_cfg.min_age, True, gen)
        with torch.no_grad():
            z_s = bundle.history_encoder(st["enc_history"], st["enc_valid_mask"]).float()
            z_f = bundle.fast_encoder(st["fast_enc_history"], st["fast_enc_valid_mask"]).float()
        td_s = TensorDict(
            {
                "state": st["state"],
                "prev_action": st["prev_action"],
                "command": st["command"],
                "sensor_window": st["sensor_window"],
                "pad_mask": st["pad_mask"],
                "z_slow": z_s,
                "z_fast": z_f,
                "sim_ctx": torch.cat([z_s, z_f], dim=-1),
            },
            batch_size=[diag_batch],
            device=device,
        )
        obs = wm_env.reset(td_s)
        ret = torch.zeros(diag_batch, device=device)
        surv = torch.ones(diag_batch, device=device)
        for t in range(bptt_cfg.bptt_horizon):
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                a = actor(obs).float()
            obs, r, term_p, _, _ = wm_env.step(a)
            ret = ret + (bptt_cfg.gamma ** t) * surv * r
            surv = surv * (1.0 - term_p)
        last_v = critic(obs["critic"]).clamp(max=v_max).squeeze(-1)
        ret = ret + (bptt_cfg.gamma ** bptt_cfg.bptt_horizon) * last_v * surv
        loss = (-ret).mean()
        gs = torch.autograd.grad(loss, actor_params, allow_unused=True)
        vec = torch.cat([
            (g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), device=device))
            for g, p in zip(gs, actor_params, strict=True)
        ])
        return vec, float(ret.detach().mean().item()), float(surv.detach().mean().item())

    def _anchor_grad(pool: ExperiencePool, weight: float) -> tuple[torch.Tensor, float]:
        anc = sample_bptt_starts(pool, diag_batch, L_s, L_f, H_a, bptt_cfg.min_age, True, gen)
        with torch.no_grad():
            zs_ref = ref_bundle.history_encoder.eval()(anc["enc_history"], anc["enc_valid_mask"]).float()
            zf_ref = ref_bundle.fast_encoder.eval()(anc["fast_enc_history"], anc["fast_enc_valid_mask"]).float()
            zs_cur = bundle.history_encoder(anc["enc_history"], anc["enc_valid_mask"]).float()
            zf_cur = bundle.fast_encoder(anc["fast_enc_history"], anc["fast_enc_valid_mask"]).float()
            a_ref = ref_bundle.actor.eval()(
                TensorDict({"history": anc["sensor_window"], "command": anc["command"], "context": torch.cat([zs_ref, zf_ref], dim=-1)}, batch_size=[diag_batch], device=device)
            ).float().detach()
        a_cur = actor(
            TensorDict({"history": anc["sensor_window"], "command": anc["command"], "context": torch.cat([zs_cur, zf_cur], dim=-1)}, batch_size=[diag_batch], device=device)
        ).float()
        mse = F.mse_loss(a_cur, a_ref)
        loss = weight * mse
        gs = torch.autograd.grad(loss, actor_params, allow_unused=True)
        vec = torch.cat([
            (g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), device=device))
            for g, p in zip(gs, actor_params, strict=True)
        ])
        return vec, float(mse.detach().item())

    g_sim, ret_sim, surv_sim = _bptt_rl_grad(sim_pool)
    g_real, ret_real, surv_real = _bptt_rl_grad(real_pool)
    g_anc_sim_w2, mse_sim = _anchor_grad(sim_pool, 2.0)
    g_anc_real_w2, mse_real = _anchor_grad(real_pool, 2.0)

    def _cos(u: torch.Tensor, v: torch.Tensor) -> float:
        nu, nv = float(u.norm().item()), float(v.norm().item())
        if nu < 1e-12 or nv < 1e-12:
            return 0.0
        return round(float(torch.dot(u, v).item() / (nu * nv)), 4)

    g_rl_mix = 0.5 * (g_sim + g_real)
    return {
        "diag_batch": diag_batch,
        "sim_img_return": round(ret_sim, 4),
        "real_img_return": round(ret_real, 4),
        "sim_surv_end": round(surv_sim, 4),
        "real_surv_end": round(surv_real, 4),
        "grad_norm_rl_sim": round(float(g_sim.norm().item()), 5),
        "grad_norm_rl_real": round(float(g_real.norm().item()), 5),
        "grad_norm_rl_mix50": round(float(g_rl_mix.norm().item()), 5),
        "grad_norm_anc2_sim": round(float(g_anc_sim_w2.norm().item()), 5),
        "grad_norm_anc2_real": round(float(g_anc_real_w2.norm().item()), 5),
        "ratio_anc2_sim_over_rl_mix": round(float(g_anc_sim_w2.norm().item() / max(float(g_rl_mix.norm().item()), 1e-8)), 4),
        "anchor_mse_sim": round(mse_sim, 6),
        "anchor_mse_real": round(mse_real, 6),
        "cos_rl_sim_vs_rl_real": _cos(g_sim, g_real),
        "cos_rl_sim_vs_anc2_sim": _cos(g_sim, g_anc_sim_w2),
        "cos_rl_real_vs_anc2_sim": _cos(g_real, g_anc_sim_w2),
        "cos_rl_mix_vs_anc2_sim": _cos(g_rl_mix, g_anc_sim_w2),
    }


def eval_rear_payload_1step_jacobian_vs_mujoco(
    cand_bundle,
    rep,
    *,
    mass_kg: float = 2.5,
    n_probes: int = 8,
    eps: float = 0.01,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Collect dynamic probe states on rear_rigid 2.5 kg MuJoCo robot and compare WM 1-step Jacobian vs true MuJoCo FD."""
    model = build_payload_mjmodel("rear_rigid", mass_kg=mass_kg, include_visuals=False)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    qpos_idx = np.array(
        [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in Q1_CANONICAL_JOINT_NAMES],
        dtype=np.int32,
    )
    dof_idx = np.array(
        [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in Q1_CANONICAL_JOINT_NAMES],
        dtype=np.int32,
    )
    def _s_slice(name: str) -> slice:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        return slice(int(model.sensor_adr[sid]), int(model.sensor_adr[sid]) + int(model.sensor_dim[sid]))

    sl_gyro = _s_slice("imu_ang_vel")
    sl_acc = _s_slice("imu_lin_acc")

    data.qpos[0:3] = (0.0, 0.0, Q1_INIT_POS_Z)
    data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    data.qpos[qpos_idx] = Q_DEF_CANON
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    actor = cand_bundle.actor.eval()
    slow_enc = cand_bundle.history_encoder.eval()
    fast_enc = cand_bundle.fast_encoder.eval()
    dyn = cand_bundle.dynamics.eval()
    h_len = int(cand_bundle.history_length)
    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)
    bound = float(cand_bundle.env_cfg.action_bound)
    act_scale = float(cand_bundle.env_cfg.action_scale)

    last_action = np.zeros(22, dtype=np.float32)
    last_tau = np.zeros(22, dtype=np.float32)

    def _get_obs() -> tuple[np.ndarray, np.ndarray]:
        R = _quat_to_rotmat(data.qpos[3:7])
        g_b = R.T @ np.array([0.0, 0.0, -1.0])
        w_b = data.sensordata[sl_gyro].copy()
        q_rel = data.qpos[qpos_idx] - Q_DEF_CANON
        dq = data.qvel[dof_idx]
        obs72 = np.concatenate([g_b, w_b, q_rel, dq, last_action]).astype(np.float32)
        acc = data.sensordata[sl_acc].copy().astype(np.float32)
        enc97 = np.concatenate([obs72, last_tau, acc]).astype(np.float32)
        return obs72, enc97

    def _state57() -> np.ndarray:
        R = _quat_to_rotmat(data.qpos[3:7])
        w_w = R @ data.qvel[3:6]  # MuJoCo freejoint qvel[3:6] is body-frame; state_57[32:35] is world-frame
        return np.concatenate([
            data.qpos[0:3],
            data.qpos[3:7],
            data.qpos[qpos_idx],
            data.qvel[0:3],
            w_w,
            data.qvel[dof_idx],
        ]).astype(np.float32)

    o0, e0 = _get_obs()
    hist = torch.from_numpy(o0).to(device).view(1, 1, 72).repeat(1, h_len, 1)
    enc_hist = torch.from_numpy(e0).to(device).view(1, 1, 97).repeat(1, L_s, 1)
    enc_mask = torch.zeros((1, L_s), dtype=torch.bool, device=device)
    enc_mask[:, -1] = True

    # Collect probes at steady walking frames (t = 70, 82, 94, ...)
    capture_steps = set(70 + 12 * k for k in range(n_probes))
    probes_list = []
    cmd = torch.tensor([[0.5, 0.0, 0.0]], device=device, dtype=torch.float32)

    with torch.no_grad():
        for t in range(70 + 12 * n_probes):
            z_s = slow_enc(enc_hist, enc_mask).float()
            z_f = fast_enc(enc_hist[:, -L_f:], enc_mask[:, -L_f:]).float()
            td = TensorDict({"history": hist, "command": cmd, "context": torch.cat([z_s, z_f], dim=-1)}, batch_size=[1], device=device)
            act = torch.clamp(actor(td).float(), -bound, bound)[0].cpu().numpy()
            if t in capture_steps:
                probes_list.append({
                    "qpos": data.qpos.copy(),
                    "qvel": data.qvel.copy(),
                    "state_57": _state57(),
                    "action": act.copy(),
                    "ctx": torch.cat([z_s, z_f], dim=-1).detach().clone(),
                })
            q_tgt = Q_DEF_CANON + act_scale * act
            tau_acc = np.zeros(22, dtype=np.float64)
            for _ in range(4):
                tau = np.clip(KP_CANON * (q_tgt - data.qpos[qpos_idx]) - KD_CANON * data.qvel[dof_idx], -EFFORT_LIM_CANON, EFFORT_LIM_CANON)
                data.qfrc_applied[:] = 0.0
                data.qfrc_applied[dof_idx] = tau
                mujoco.mj_step(model, data)
                tau_acc += tau
            last_action = act.astype(np.float32)
            last_tau = (tau_acc / 4.0).astype(np.float32)
            if float(data.qpos[2]) < 0.30:
                break
            o_n, e_n = _get_obs()
            hist = torch.cat([hist[:, 1:], torch.from_numpy(o_n).to(device).view(1, 1, 72)], dim=1)
            enc_hist = torch.cat([enc_hist[:, 1:], torch.from_numpy(e_n).to(device).view(1, 1, 97)], dim=1)
            enc_mask = torch.cat([enc_mask[:, 1:], torch.ones((1, 1), dtype=torch.bool, device=device)], dim=1)

    n_got = len(probes_list)
    if n_got == 0:
        return {"n_probes": 0}

    A_dim = 22
    prop_idx = list(PROPULSION_JOINT_INDICES)
    wm_J_dvx = torch.zeros((n_got, A_dim), device=device)
    wm_J_dw = torch.zeros((n_got, 3, A_dim), device=device)
    wm_J_dvj = torch.zeros((n_got, len(prop_idx), A_dim), device=device)
    fd_J_dvx = torch.zeros((n_got, A_dim), device=device)
    fd_J_dw = torch.zeros((n_got, 3, A_dim), device=device)
    fd_J_dvj = torch.zeros((n_got, len(prop_idx), A_dim), device=device)

    for i, pr in enumerate(probes_list):
        s_t = torch.from_numpy(pr["state_57"]).to(device).unsqueeze(0)
        r0 = rep.represent(s_t)
        au0 = rep.extract_aux_state(s_t)
        a_t = torch.from_numpy(pr["action"]).to(device).unsqueeze(0).requires_grad_(True)
        _, next_r = dyn(r0, a_t, au0, pr["ctx"])
        _, _, pv, pw, _, pvj = decompose_rep_state(next_r)
        _, _, cv, cw, _, cvj = decompose_rep_state(r0)
        wm_J_dvx[i] = torch.autograd.grad(pv[0, 0] - cv[0, 0], a_t, retain_graph=True)[0][0].detach()
        for c in range(3):
            wm_J_dw[i, c] = torch.autograd.grad(pw[0, c] - cw[0, c], a_t, retain_graph=True)[0][0].detach()
        for j_i, pj in enumerate(prop_idx):
            wm_J_dvj[i, j_i] = torch.autograd.grad(pvj[0, pj] - cvj[0, pj], a_t, retain_graph=(j_i < len(prop_idx) - 1))[0][0].detach()

        # Exact MuJoCo CPU central FD on rear_rigid 2.5 kg model
        def _step_once(act_vec: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            data.qpos[:] = pr["qpos"]
            data.qvel[:] = pr["qvel"]
            data.qacc_warmstart[:] = 0.0
            mujoco.mj_forward(model, data)
            qt = Q_DEF_CANON + act_scale * act_vec
            for _ in range(4):
                tau = np.clip(KP_CANON * (qt - data.qpos[qpos_idx]) - KD_CANON * data.qvel[dof_idx], -EFFORT_LIM_CANON, EFFORT_LIM_CANON)
                data.qfrc_applied[:] = 0.0
                data.qfrc_applied[dof_idx] = tau
                mujoco.mj_step(model, data)
            R = _quat_to_rotmat(data.qpos[3:7])
            vb = R.T @ data.qvel[0:3]
            wb = data.qvel[3:6].copy()  # MuJoCo freejoint qvel[3:6] is already body-frame angular velocity
            vj = data.qvel[dof_idx][prop_idx]
            return float(vb[0]), wb, vj.copy()

        inv_2e = 1.0 / (2.0 * float(eps))
        for j in range(A_dim):
            ap = pr["action"].copy()
            am = pr["action"].copy()
            ap[j] += eps
            am[j] -= eps
            vxp, wp, vjp = _step_once(ap)
            vxm, wm_, vjm = _step_once(am)
            fd_J_dvx[i, j] = (vxp - vxm) * inv_2e
            fd_J_dw[i, :, j] = torch.from_numpy((wp - wm_) * inv_2e).to(device)
            fd_J_dvj[i, :, j] = torch.from_numpy((vjp - vjm) * inv_2e).to(device)

    return {
        "n_probes": n_got,
        "payload_mode": f"rear_rigid_{mass_kg}kg",
        "J_dvx_vs_mujoco_fd": _compare_jacobians(wm_J_dvx, fd_J_dvx),
        "J_dw_vs_mujoco_fd": _compare_jacobians(wm_J_dw, fd_J_dw),
        "J_dvj_prop_vs_mujoco_fd": _compare_jacobians(wm_J_dvj, fd_J_dvj),
    }
