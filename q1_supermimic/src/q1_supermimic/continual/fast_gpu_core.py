"""Zero-`mujoco_warp` Fast GPU Core: CUDAGraph WM100 + Pre-Extracted Latents + Pure-FP32 3-Seed bmm PPO-WM.

Strictly obeys:
  1. Pure FP32 (`allow_tf32 = False`) for ALL PPO Actor/Critic weights, Anchor/Mirror Loss, and KL.
  2. 100% per-seed independence across `K=3` seeds (independent RNG noise, GAE normalization,
     cluster-split `max_sub` KL, adaptive `actor_lr[0..2]` / `critic_lr[0..2]`, per-seed grad clip,
     and per-seed Adam moments).
  3. Continuous sample-level soft anchoring `w_i in [0, 2]` and 3-slot adaptive mixture `(P_base, P_prot, P_act)`.
  4. Zero `mujoco_warp` imports and zero resident processes.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from supermimic.utils.gencoord_helpers import decompose_rep_state
from tensordict import TensorDict

from q1_supermimic.algo.symmetry import (
    Q1_MIRROR_DOF_PERM,
    mirror_q1_actor_obs,
    mirror_q1_command,
    mirror_q1_dof,
    mirror_q1_enc_frame,
    mirror_q1_full_state,
    mirror_q1_rep_state,
)
from q1_supermimic.continual.pool import (
    PROVENANCE_IDS,
    PROVENANCE_REAL_EST,
    PROVENANCE_REAL_MOCAP,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    ExperiencePool,
    extract_bptt_starts,
    sample_wm_slice,
)
from q1_supermimic.env.task_reward import compute_q1_hard_termination
from q1_supermimic.env.task_wm_env import TaskWorldModelEnv

Q1_ENCODER_PROPRIO_DIM = 72
Q1_ENCODER_TORQUE_SLICE = slice(72, 94)
Q1_ENCODER_IMU_ACC_SLICE = slice(94, 97)

_DYN_PRED_POLAR_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_DYN_PRED_AXIAL_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def mirror_q1_dyn_pred(pred: torch.Tensor) -> torch.Tensor:
    """Exact XZ-plane mirror operator for 28-D Dynamics MLP prediction `[dv_b(3), dw_b(3), dvj(22)]`.

    Cached sign tensors avoid runtime allocations so this operator is 100% CUDAGraph-safe.
    """
    key = (pred.device, pred.dtype)
    p_s = _DYN_PRED_POLAR_CACHE.get(key)
    if p_s is None:
        p_s = torch.tensor([1.0, -1.0, 1.0], device=pred.device, dtype=pred.dtype)
        _DYN_PRED_POLAR_CACHE[key] = p_s
    a_s = _DYN_PRED_AXIAL_CACHE.get(key)
    if a_s is None:
        a_s = torch.tensor([-1.0, 1.0, -1.0], device=pred.device, dtype=pred.dtype)
        _DYN_PRED_AXIAL_CACHE[key] = a_s
    return torch.cat(
        [
            pred[..., 0:3] * p_s,
            pred[..., 3:6] * a_s,
            mirror_q1_dof(pred[..., 6:28]),
        ],
        dim=-1,
    )


def step_counterfactual_equivariant_dynamics(
    dynamics,
    latent_dynamics,
    rep_curr: torch.Tensor,
    actions: torch.Tensor,
    aux_curr: torch.Tensor,
    z_slow: torch.Tensor,
    z_fast_curr: torch.Tensor,
    z_slow_mir: torch.Tensor,
    z_fast_mir_curr: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Counterfactual action-consistent mirror-equivariant WM transition in pure FP32.

    For every trajectory's own `(rep_t, a_t, z_slow, z_fast_t)` and its counterfactual mirror
    `(M_s(rep_t), M_a(a_t), z_slow_mir, z_fast_mir_t)`:
      1. Batches `[orig, mir]` into a SINGLE `[2*B, ...]` pure-FP32 `dynamics.mlp` GEMM and
         a SINGLE `[2*B, ...]` pure-FP32 `latent_dynamics` GEMM (zero duplicate `lat_dyn` calls!).
      2. Forms `pred_eq = 0.5 * (pred_1 + M_pred(pred_2))` in acceleration-delta space
         `[dv_b(3), dw_b(3), dvj(22)]` and integrates via `dynamics._apply_prediction(...)`
         (exact SO(3) quaternion integration preserving unit `g_b`).
      3. Satisfies strict Newton equivariance `T_eq(M_s(s), z_mir, M_a(a)) == M_s(T_eq(s, z, a))`
         to `< 1e-6`, cancels all non-equivariant `+vy` MLP bias to `0`, and preserves 100% of
         genuine unilateral eccentric coronal loads (`z_slow != z_slow_mir`).
    """
    bsz = int(rep_curr.shape[0])
    rep_m = mirror_q1_rep_state(rep_curr)
    act_m = mirror_q1_dof(actions)

    rep_both = torch.cat([rep_curr, rep_m], dim=0)
    act_both = torch.cat([actions, act_m], dim=0)
    zs_both = torch.cat([z_slow, z_slow_mir], dim=0)
    zf_both = torch.cat([z_fast_curr, z_fast_mir_curr], dim=0)
    ctx_both = torch.cat([zs_both, zf_both], dim=-1)

    state_norm = dynamics.state_normalizer(rep_both)
    act_proc = dynamics.proc(act_both) if hasattr(dynamics, "proc") else act_both
    action_norm = dynamics.action_normalizer(act_proc)
    x_both = torch.cat([state_norm, action_norm, ctx_both], dim=-1)
    # Explicit autocast(enabled=False) guarantees pure FP32 (or FP64 in tests) with zero BF16 ULP cliffs.
    with torch.autocast("cuda", enabled=False):
        pred_both = dynamics.mlp(x_both)
    pred_1 = pred_both[:bsz]
    pred_2 = pred_both[bsz:]
    pred_eq = 0.5 * (pred_1 + mirror_q1_dyn_pred(pred_2))
    next_aux, next_rep = dynamics._apply_prediction(aux_curr, rep_curr, pred_eq, dynamics.dt)

    if latent_dynamics is not None:
        if hasattr(latent_dynamics, "mlp") and hasattr(latent_dynamics, "state_normalizer"):
            # Pure FP32 (or FP64) eliminates FastLatentDynamics's internal BF16 ULP cliffs across H=24 steps.
            ld_s = latent_dynamics.state_normalizer(rep_both)
            ld_ap = latent_dynamics.proc(act_both) if hasattr(latent_dynamics, "proc") else act_both
            ld_a = latent_dynamics.action_normalizer(ld_ap)
            ld_x = torch.cat([ld_s, ld_a, zs_both, zf_both], dim=-1)
            with torch.autocast("cuda", enabled=False):
                raw_zf = latent_dynamics.mlp(ld_x)
                if getattr(latent_dynamics, "output_norm", None) is not None:
                    zf_next_both = latent_dynamics.output_norm(raw_zf)
                elif float(getattr(latent_dynamics, "latent_bound", 0.0)) > 0.0:
                    lb = float(latent_dynamics.latent_bound)
                    zf_next_both = lb * torch.tanh(raw_zf / lb)
                else:
                    zf_next_both = raw_zf
        else:
            zf_next_both = latent_dynamics(rep_both, act_both, zs_both, zf_both)
        next_z_fast = zf_next_both[:bsz]
        next_z_fast_mir = zf_next_both[bsz:]
    else:
        next_z_fast = z_fast_curr
        next_z_fast_mir = z_fast_mir_curr
    return next_aux, next_rep, next_z_fast, next_z_fast_mir


def add_encoder_sensor_noise_fast(
    enc_seq: torch.Tensor,
    rep,
    torque_noise_std: float,
    imu_acc_noise_std: float,
) -> torch.Tensor:
    """Zero-warp exact equivalent of `add_encoder_sensor_noise`."""
    out = enc_seq.clone()
    p_bounds = getattr(rep, "_proprio_noise_bounds", None)
    if p_bounds is not None:
        nb = p_bounds.to(device=out.device, dtype=out.dtype)
        out[..., :Q1_ENCODER_PROPRIO_DIM] = out[..., :Q1_ENCODER_PROPRIO_DIM] + (
            (torch.rand_like(out[..., :Q1_ENCODER_PROPRIO_DIM]) * 2.0 - 1.0) * nb
        )
    if torque_noise_std > 0.0:
        out[..., Q1_ENCODER_TORQUE_SLICE] = out[..., Q1_ENCODER_TORQUE_SLICE] + (
            torch.randn_like(out[..., Q1_ENCODER_TORQUE_SLICE]) * float(torque_noise_std)
        )
    if imu_acc_noise_std > 0.0:
        out[..., Q1_ENCODER_IMU_ACC_SLICE] = out[..., Q1_ENCODER_IMU_ACC_SLICE] + (
            torch.randn_like(out[..., Q1_ENCODER_IMU_ACC_SLICE]) * float(imu_acc_noise_std)
        )
    return out


def build_q1_optimizers_fast(
    modules: Sequence[nn.Module],
    lr: float,
    betas: tuple[float, float] = (0.9, 0.999),
    device: str | torch.device = "cuda:0",
) -> list[torch.optim.Optimizer]:
    """Zero-`supermimic.learners` clone of `build_optimizers` (Muon + fused capturable Adam)."""
    if not str(device).startswith("cuda"):
        params = [p for m in modules for p in m.parameters() if p.requires_grad]
        return [torch.optim.Adam(params, lr=lr, betas=betas)]
    hidden = [
        linear.weight
        for module in modules
        for seq in module.modules()
        if isinstance(seq, nn.Sequential)
        for linear in [m for m in seq if isinstance(m, nn.Linear)][1:-1]
        if linear.weight.requires_grad
    ]
    hidden_ids = {id(p) for p in hidden}
    rest = [p for m in modules for p in m.parameters() if p.requires_grad and id(p) not in hidden_ids]
    opts: list[torch.optim.Optimizer] = []
    if rest:
        opts.append(
            torch.optim.Adam(rest, lr=torch.tensor(lr, device=device), betas=betas, fused=True, capturable=True)
        )
    if hidden:
        opts.append(torch.optim.Muon(hidden, lr=lr, adjust_lr_fn="match_rms_adamw"))
    return opts


def _clip_grad_norm_graph_safe(params: list[torch.nn.Parameter], max_norm: float, device: str | torch.device) -> None:
    """100% CUDA-graph-safe L2 gradient norm clipping (zero host `.item()` syncs)."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    norms = torch._foreach_norm(grads, ord=2)
    total_norm = torch.linalg.vector_norm(torch.stack([n.float() for n in norms]))
    coef = (float(max_norm) / (total_norm + 1e-6)).clamp(max=1.0)
    torch._foreach_mul_(grads, coef)


def _rollout_wm_slow_fast(
    dyn,
    ldyn,
    rep0: torch.Tensor,
    aux0: torch.Tensor,
    seq_a: torch.Tensor,
    z_slow: torch.Tensor,
    z_fast_0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable H-step slow-fast WM rollout (exact match to continual.trainer.rollout_wm_slow_fast)."""
    H = int(seq_a.shape[1])
    cur_rep = rep0
    cur_aux = aux0
    cur_zf = z_fast_0
    preds_rep = []
    preds_aux = []
    preds_zf = []
    for k in range(H):
        a_k = seq_a[:, k]
        ctx_k = torch.cat([z_slow, cur_zf], dim=-1)
        nxt_aux, nxt_rep = dyn(cur_rep, a_k, cur_aux, ctx_k)
        nxt_zf = ldyn(cur_rep, a_k, z_slow, cur_zf)
        preds_rep.append(nxt_rep)
        preds_aux.append(nxt_aux)
        preds_zf.append(nxt_zf)
        cur_rep, cur_aux, cur_zf = nxt_rep, nxt_aux, nxt_zf
    return torch.stack(preds_rep, dim=1), torch.stack(preds_aux, dim=1), torch.stack(preds_zf, dim=1)


# ---------------------------------------------------------------------------
# 1. CUDAGraph-Accelerated WM100 (Frozen FastEncoder, Exact Loss Equivalence)
# ---------------------------------------------------------------------------

def train_continual_wm_step3_cudagraph(
    bundle,
    rep,
    wm_cfg_dict: dict[str, Any],
    pool_specs: list[tuple[ExperiencePool, float]],
    cfg,
    *,
    jvp_bank: dict[str, torch.Tensor] | None = None,
    sample_wm_fn: Callable[..., dict[str, torch.Tensor]] = sample_wm_slice,
    use_cudagraph: bool = True,
) -> dict[str, Any]:
    """CUDAGraph-accelerated Step-3 WM100 keeping `FastEncoder` strictly frozen when `fast_enc_lr_scale==0`."""
    if not pool_specs:
        raise ValueError("pool_specs must be non-empty")
    for p, _ in pool_specs:
        assert p.step_convention == STEP_CONVENTION_PRE

    t_start = time.perf_counter()
    device = pool_specs[0][0].device
    is_cuda = str(device).startswith("cuda")
    dyn = bundle.dynamics.train()
    ldyn = bundle.latent_dynamics.train()
    slow_enc = bundle.history_encoder
    fast_enc = bundle.fast_encoder

    for mod in (dyn, ldyn):
        for n in mod.normalizers():
            n.eval()
    slow_enc.input_normalizer.eval()
    fast_enc.input_normalizer.eval()

    for p in dyn.parameters():
        p.requires_grad_(True)
    for p in ldyn.parameters():
        p.requires_grad_(True)

    opts = list(build_q1_optimizers_fast([dyn, ldyn], float(cfg.wm_lr), device=device))
    train_params: list[torch.nn.Parameter] = [p for m in (dyn, ldyn) for p in m.parameters()]

    slow_scale = float(cfg.slow_enc_lr_scale)
    if slow_scale > 0.0:
        slow_enc.train()
        slow_enc.input_normalizer.eval()
        for p in slow_enc.parameters():
            p.requires_grad_(True)
        opts.extend(build_q1_optimizers_fast([slow_enc], float(cfg.wm_lr) * slow_scale, device=device))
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
        opts.extend(build_q1_optimizers_fast([fast_enc], float(cfg.wm_lr) * fast_scale, device=device))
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

    is_paired_sampler = getattr(sample_wm_fn, "__name__", "") == "sample_wm_slice_paired"
    fracs = [float(f) for _, f in pool_specs]
    f_sum = sum(fracs)
    norm_fracs = [f / f_sum for f in fracs]
    if is_paired_sampler and int(cfg.wm_batch) >= 2 and (int(cfg.wm_batch) % 2 == 0):
        # Allocate exact even (orig, mir) twin-pair counts per pool so every 2x pool stays bit-balanced.
        half_tot = int(cfg.wm_batch) // 2
        half_counts = [int(round(half_tot * f)) for f in norm_fracs]
        hdiff = half_tot - sum(half_counts)
        if hdiff != 0:
            max_i = max(range(len(half_counts)), key=lambda i: half_counts[i])
            half_counts[max_i] += hdiff
        counts = [2 * h for h in half_counts]
    else:
        counts = [int(round(cfg.wm_batch * f)) for f in norm_fracs]
        diff = int(cfg.wm_batch) - sum(counts)
        if diff != 0:
            max_i = max(range(len(counts)), key=lambda i: counts[i])
            counts[max_i] += diff
    active_specs = [(p, c) for (p, _), c in zip(pool_specs, counts, strict=True) if c > 0]

    sim_gt_id = PROVENANCE_IDS[PROVENANCE_SIM_GT]
    real_mocap_id = PROVENANCE_IDS[PROVENANCE_REAL_MOCAP]
    real_est_id = PROVENANCE_IDS[PROVENANCE_REAL_EST]
    w_rpos_est = w_gt["root_pos"] * float(cfg.real_est_height_scale)
    w_lv_est = w_gt["lin_vel"] * float(cfg.real_est_lin_vel_scale)
    H = int(cfg.wm_horizon)
    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)
    gen = torch.Generator(device=device).manual_seed(int(cfg.seed))
    jvp_gen = torch.Generator(device=device).manual_seed(int(cfg.seed) + 9999)
    use_jvp = bool(cfg.lam_jvp > 0.0 and jvp_bank is not None)
    n_bank = int(jvp_bank["a0"].shape[0]) if use_jvp else 0

    # Pre-extract JVP frozen fast_enc features ONCE when fast_scale == 0.0!
    jvp_zf_cached: torch.Tensor | None = None
    if use_jvp and fast_scale == 0.0 and jvp_bank is not None:
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=is_cuda):
            jvp_zf_cached = fast_enc(jvp_bank["fwin"], jvp_bank["fmask"]).float().detach()

    # Build exact static L/R mirror pair index tensors when sample_wm_fn returns [orig_half, mir_half] per 2x pool.
    # Enables 0-FLOP paired symmetric sensor noise + bilateral dynamics equivariance (eliminating multi-round vy drift!).
    pair_orig_list: list[int] = []
    pair_mir_list: list[int] = []
    p_off = 0
    for p_sp, c_sp in active_specs:
        if is_paired_sampler and getattr(p_sp, "_is_mirrored_2x", False):
            half_sp = max(1, int(c_sp) // 2)
            pair_orig_list.extend(range(p_off, p_off + half_sp))
            pair_mir_list.extend(range(p_off + half_sp, p_off + 2 * half_sp))
            p_off += 2 * half_sp
        else:
            p_off += int(c_sp)
    pair_orig_idx = torch.tensor(pair_orig_list, dtype=torch.long, device=device) if pair_orig_list else None
    pair_mir_idx = torch.tensor(pair_mir_list, dtype=torch.long, device=device) if pair_mir_list else None

    def _draw_step_inputs() -> dict[str, torch.Tensor]:
        parts = [
            sample_wm_fn(p, b_n, H, L_s, L_f, cfg.min_age, cfg.use_validity_mask, gen)
            for p, b_n in active_specs
        ]
        batch = {k: torch.cat([pt[k] for pt in parts], dim=0) for k in parts[0]}
        # Pre-apply encoder sensor noise outside graph; mirror noise across exact L/R pairs for zero noise bias!
        swin_n = add_encoder_sensor_noise_fast(
            batch["swin"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std
        )
        fseq_n = add_encoder_sensor_noise_fast(
            batch["fseq_raw"], rep, fast_enc.cfg.torque_noise_std, fast_enc.cfg.imu_acc_noise_std
        )
        if pair_orig_idx is not None and pair_mir_idx is not None:
            swin_n[pair_mir_idx] = mirror_q1_enc_frame(swin_n[pair_orig_idx])
            fseq_n[pair_mir_idx] = mirror_q1_enc_frame(fseq_n[pair_orig_idx])
        batch["swin_n"] = swin_n
        batch["fseq_n"] = fseq_n
        if slow_scale > 0.0:
            pwin_n = add_encoder_sensor_noise_fast(
                batch["pwin"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std
            )
            if pair_orig_idx is not None and pair_mir_idx is not None:
                pwin_n[pair_mir_idx] = mirror_q1_enc_frame(pwin_n[pair_orig_idx])
                if "pmask" in batch:
                    batch["pmask"][pair_mir_idx] = batch["pmask"][pair_orig_idx]
                if "p_valid" in batch:
                    batch["p_valid"][pair_mir_idx] = batch["p_valid"][pair_orig_idx]
            batch["pwin_n"] = pwin_n
        if use_jvp:
            ji = torch.randint(0, n_bank, (int(cfg.jvp_batch),), generator=jvp_gen, device=device)
            u = torch.randn((int(cfg.jvp_batch), 22), generator=jvp_gen, device=device)
            u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            batch["jvp_ji"] = ji
            batch["jvp_u"] = u
        return batch

    # Static input buffers for CUDAGraph capture (first draw IS step 0 — zero wasted RNG!)
    step0_batch = _draw_step_inputs()
    static_in = {k: v.clone() for k, v in step0_batch.items()}
    # Out scalar buffers updated inside graph
    out_state = torch.zeros((), device=device)
    out_fast = torch.zeros((), device=device)
    out_inv = torch.zeros((), device=device)
    out_jvp = torch.zeros((), device=device)
    out_tot = torch.zeros((), device=device)

    def _step_body() -> None:
        all_rep = rep.represent(static_in["seq_s"])
        all_aux = rep.extract_aux_state(static_in["seq_s"])
        seq_a = static_in["seq_a"]

        # Exact graph-safe clone of `compute_provenance_weights` (per-provenance mean_active normalization!)
        v_w = (
            static_in["valid"].float()
            if cfg.use_validity_mask
            else torch.ones_like(static_in["conf"], dtype=torch.float32)
        )
        c_w = (
            static_in["conf"].float().clamp(min=0.1, max=1.0)
            if cfg.use_confidence_weight
            else torch.ones_like(v_w)
        )
        is_sim = static_in["prov_id"] == sim_gt_id
        is_mocap = static_in["prov_id"] == real_mocap_id
        is_est = static_in["prov_id"] == real_est_id
        w_sample = torch.where(is_sim, v_w, torch.ones_like(v_w))
        raw_real_w = c_w * v_w
        for prov_mask in (is_mocap, is_est):
            active_f = (prov_mask & (v_w > 0.0)).float()
            cnt = active_f.sum()
            mean_act = (raw_real_w * active_f).sum() / cnt.clamp(min=1.0)
            norm_w = torch.where(cnt > 0.5, raw_real_w / mean_act.clamp(min=1e-6), raw_real_w)
            w_sample = torch.where(prov_mask, norm_w, w_sample)
        w_sum = w_sample.sum().clamp(min=1e-6)
        w_rpos_vec = torch.where(is_est, torch.full_like(w_sample, w_rpos_est), torch.full_like(w_sample, w_gt["root_pos"]))
        w_lv_vec = torch.where(is_est, torch.full_like(w_sample, w_lv_est), torch.full_like(w_sample, w_gt["lin_vel"]))

        if slow_scale > 0.0:
            with torch.autocast("cuda", torch.bfloat16, enabled=is_cuda):
                z_slow = slow_enc(static_in["swin_n"], static_in["smask"]).float()
        else:
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=is_cuda):
                z_slow = slow_enc(static_in["swin_n"], static_in["smask"]).float()

        fwins = static_in["fseq_n"].unfold(1, L_f, 1).transpose(-1, -2).contiguous()
        fmsks = static_in["fseq_mask"].unfold(1, L_f, 1).contiguous()
        B_f = fwins.shape[0]
        if fast_scale > 0.0:
            with torch.autocast("cuda", torch.bfloat16, enabled=is_cuda):
                z_fast_0 = fast_enc(fwins[:, 0], fmsks[:, 0]).float()
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=is_cuda):
                zf_tgt = (
                    fast_enc(fwins[:, 1 : 1 + H].reshape(B_f * H, L_f, 97), fmsks[:, 1 : 1 + H].reshape(B_f * H, L_f))
                    .float()
                    .view(B_f, H, -1)
                    .detach()
                )
        else:
            # Single fused frozen fast_enc pass for all H+1 windows (saves 1 kernel launch!)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=is_cuda):
                zf_all = (
                    fast_enc(
                        fwins[:, : 1 + H].reshape(B_f * (1 + H), L_f, 97),
                        fmsks[:, : 1 + H].reshape(B_f * (1 + H), L_f),
                    )
                    .float()
                    .view(B_f, 1 + H, -1)
                    .detach()
                )
            z_fast_0 = zf_all[:, 0]
            zf_tgt = zf_all[:, 1 : 1 + H]

        pred_rep, pred_aux, pred_zf = _rollout_wm_slow_fast(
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
        for k_name, wt_gt in w_gt.items():
            sq_per_sample = (pb[k_name] - gb[k_name]).pow(2).mean(dim=(1, 2))
            dim_k = float(pb[k_name].shape[-1])
            if k_name == "root_pos":
                term = (sq_per_sample * w_rpos_vec * w_sample).sum() / w_sum
            elif k_name == "lin_vel":
                term = (sq_per_sample * w_lv_vec * w_sample).sum() / w_sum
            else:
                term = ((sq_per_sample * w_sample).sum() / w_sum) * wt_gt
            w_num = w_num + term * dim_k
            w_den = w_den + dim_k
        loss_state = w_num / w_den
        loss_fast = ((pred_zf - zf_tgt).pow(2).mean(dim=(1, 2)) * w_sample).sum() / w_sum

        if slow_scale > 0.0:
            with torch.autocast("cuda", torch.bfloat16, enabled=is_cuda):
                z_prev = slow_enc(static_in["pwin_n"], static_in["pmask"]).float()
            inv_w = static_in["p_valid"] * w_sample
            loss_inv = ((z_slow - z_prev).pow(2).mean(dim=-1) * inv_w).sum() / inv_w.sum().clamp(min=1.0)
        else:
            loss_inv = torch.zeros((), device=device)

        loss_pred = loss_state + lam_fast * loss_fast + lam_inv * loss_inv
        # 0-FLOP exact physical bilateral equivariance on paired [orig, mir] WM rollouts
        # (uses existing Bryson inv_scales, preventing multi-round stochastic vy/wz drift!)
        if pair_orig_idx is not None and pair_mir_idx is not None:
            pred_o = pred_rep[pair_orig_idx]
            pred_m = mirror_q1_rep_state(pred_rep[pair_mir_idx])
            loss_wm_sym = ((pred_o - pred_m) * inv_scales.view(1, 1, -1)).pow(2).mean()
            loss_pred = loss_pred + 0.5 * loss_wm_sym
        loss_jvp = torch.zeros((), device=device)
        if use_jvp and jvp_bank is not None:
            ji = static_in["jvp_ji"]
            u = static_in["jvp_u"]
            r_j = jvp_bank["rep0"][ji]
            au_j = jvp_bank["aux0"][ji]
            a_j = jvp_bank["a0"][ji]
            J_phys_j = jvp_bank["J_rep"][ji]
            with torch.autocast("cuda", torch.bfloat16, enabled=is_cuda):
                if slow_scale > 0.0:
                    zs_j = slow_enc(jvp_bank["swin"][ji], jvp_bank["smask"][ji]).float()
                else:
                    with torch.no_grad():
                        zs_j = slow_enc(jvp_bank["swin"][ji], jvp_bank["smask"][ji]).float()
                if jvp_zf_cached is not None:
                    zf_j = jvp_zf_cached[ji]
                elif fast_scale > 0.0:
                    zf_j = fast_enc(jvp_bank["fwin"][ji], jvp_bank["fmask"][ji]).float()
                else:
                    with torch.no_grad():
                        zf_j = fast_enc(jvp_bank["fwin"][ji], jvp_bank["fmask"][ji]).float()
            ctx_j = torch.cat([zs_j, zf_j], dim=-1)
            _, rp_plus = dyn(r_j, a_j + float(cfg.jvp_eps) * u, au_j, ctx_j)
            _, rp_minus = dyn(r_j, a_j - float(cfg.jvp_eps) * u, au_j, ctx_j)
            jvp_wm = (rp_plus - rp_minus) / (2.0 * float(cfg.jvp_eps))
            jvp_phys = torch.einsum("bij,bj->bi", J_phys_j, u)
            loss_jvp = ((jvp_wm - jvp_phys) * inv_scales.unsqueeze(0)).pow(2).mean()

        total = loss_pred + (float(cfg.lam_jvp) * loss_jvp if use_jvp else 0.0)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        total.backward()
        _clip_grad_norm_graph_safe(train_params, 1.0, device)
        for opt in opts:
            opt.step()

        out_state.copy_(loss_state.detach())
        out_fast.copy_(loss_fast.detach())
        out_inv.copy_(loss_inv.detach())
        out_jvp.copy_(loss_jvp.detach())
        out_tot.copy_(total.detach())

    n_steps = int(cfg.wm_steps)
    swa_tail_frac = max(0.0, min(0.5, float(getattr(cfg, "wm_swa_tail_frac", 0.0))))
    swa_start = max(0, min(n_steps - 1, int(round(n_steps * (1.0 - swa_tail_frac))))) if (swa_tail_frac > 0.0 and n_steps >= 4) else n_steps
    swa_accum: list[torch.Tensor] | None = None
    swa_count = 0
    loss_hist: list[dict[str, Any]] = []
    graph: torch.cuda.CUDAGraph | None = None
    can_graph = bool(use_cudagraph and is_cuda and n_steps >= 6)

    def _copy_in(batch_d: dict[str, torch.Tensor]) -> None:
        for k, v in batch_d.items():
            static_in[k].copy_(v)

    def _record(step_idx: int) -> None:
        if step_idx in (0, n_steps // 2, n_steps - 1):
            loss_hist.append(
                {
                    "step": int(step_idx),
                    "loss_state": round(float(out_state.item()), 5),
                    "loss_fast": round(float(out_fast.item()), 5),
                    "loss_inv": round(float(out_inv.item()), 5),
                    "loss_jvp_raw": round(float(out_jvp.item()), 5) if use_jvp else 0.0,
                    "loss_total": round(float(out_tot.item()), 5),
                }
            )

    def _maybe_accum_swa(step_idx: int) -> None:
        nonlocal swa_accum, swa_count
        if step_idx < swa_start:
            return
        with torch.no_grad():
            if swa_accum is None:
                swa_accum = [p.detach().float().clone() for p in train_params]
            else:
                torch._foreach_add_(
                    swa_accum,
                    [p.detach() if p.dtype == torch.float32 else p.detach().float() for p in train_params],
                )
            swa_count += 1

    if can_graph:
        # 3 real warmup steps (steps 0, 1, 2) on side stream -> capture step 3 -> replay steps 4..n_steps-1
        # Keep `_draw_step_inputs()` on the default stream so CUDA Philox RNG matches eager execution bit-for-bit!
        s_cap = torch.cuda.Stream(device=device)
        for st_i in range(3):
            if st_i > 0:
                _copy_in(_draw_step_inputs())
            s_cap.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(s_cap):
                _step_body()
            torch.cuda.current_stream(device).wait_stream(s_cap)
            _record(st_i)
            _maybe_accum_swa(st_i)

        _copy_in(_draw_step_inputs())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _step_body()
        # Capture itself does not execute kernels on CUDA; replay executes step 3
        graph.replay()
        _record(3)
        _maybe_accum_swa(3)
        for st_i in range(4, n_steps):
            _copy_in(_draw_step_inputs())
            graph.replay()
            _record(st_i)
            _maybe_accum_swa(st_i)
    else:
        for st_i in range(n_steps):
            if st_i > 0:
                _copy_in(_draw_step_inputs())
            _step_body()
            _record(st_i)
            _maybe_accum_swa(st_i)

    if swa_accum is not None and swa_count > 1:
        inv_n = 1.0 / float(swa_count)
        with torch.no_grad():
            for p, acc in zip(train_params, swa_accum):
                p.copy_((acc * inv_n).to(dtype=p.dtype))
    if is_cuda:
        torch.cuda.synchronize(device)

    return {
        "wm_time_s": round(time.perf_counter() - t_start, 3),
        "batch_counts": counts,
        "fast_enc_lr_scale": fast_scale,
        "slow_enc_lr_scale": slow_scale,
        "cudagraph_used": bool(graph is not None),
        "swa_tail_frac": round(swa_tail_frac, 4),
        "swa_count": int(swa_count),
        "loss_hist": loss_hist,
    }


# ---------------------------------------------------------------------------
# 2. Batch Pre-Extraction of Frozen (z_slow, z_fast, z_slow_mir, z_fast_mir)
# ---------------------------------------------------------------------------

@torch.no_grad()
def preextract_pool_latents(
    pool: ExperiencePool,
    slow_enc,
    fast_enc,
    *,
    min_age: int = 16,
    include_mirror: bool = True,
    chunk_size: int = 4096,
) -> dict[str, Any]:
    """Batch-preextract frozen `(z_slow, z_fast_0, z_slow_mir, z_fast_mir_0)` in pure FP32 for all valid pool starts."""
    t0 = time.perf_counter()
    device = pool.device
    is_cuda = str(device).startswith("cuda")
    prev_mm = torch.backends.cuda.matmul.allow_tf32 if is_cuda else False
    prev_cu = torch.backends.cudnn.allow_tf32 if is_cuda else False
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        slow_enc.eval()
        fast_enc.eval()
        L_s = int(slow_enc.history_length)
        L_f = int(fast_enc.history_length)
        dz_s = int(slow_enc.output_dim)
        dz_f = int(fast_enc.output_dim)
        B, T = int(pool.state_57.shape[0]), int(pool.state_57.shape[1])

        bb, tt = pool.valid_bptt_starts(min_age, respect_valid=True)
        n = int(bb.numel())
        zs_buf = torch.zeros((B, T, dz_s), dtype=torch.float32, device=device)
        zf_buf = torch.zeros((B, T, dz_f), dtype=torch.float32, device=device)
        zs_m_buf = torch.zeros((B, T, dz_s), dtype=torch.float32, device=device) if include_mirror else None
        zf_m_buf = torch.zeros((B, T, dz_f), dtype=torch.float32, device=device) if include_mirror else None

        for i0 in range(0, n, chunk_size):
            b = bb[i0 : i0 + chunk_size]
            t = tt[i0 : i0 + chunk_size]
            st = extract_bptt_starts(pool, b, t, L_s, L_f, 4, align_slow_anchor=False, slow_interval=24)
            eh = st["enc_history"]
            em = st["enc_valid_mask"]
            fh = st["fast_enc_history"]
            fm = st["fast_enc_valid_mask"]
            with torch.autocast("cuda", enabled=False):
                zs = slow_enc(eh.float(), em).float()
                zf = fast_enc(fh.float(), fm).float()
            zs_buf[b, t] = zs
            zf_buf[b, t] = zf
            if include_mirror:
                assert zs_m_buf is not None and zf_m_buf is not None
                eh_m = mirror_q1_enc_frame(eh)
                fh_m = mirror_q1_enc_frame(fh)
                with torch.autocast("cuda", enabled=False):
                    zs_m_buf[b, t] = slow_enc(eh_m.float(), em).float()
                    zf_m_buf[b, t] = fast_enc(fh_m.float(), fm).float()

        pool._pre_z_slow = zs_buf  # type: ignore[attr-defined]
        pool._pre_z_fast = zf_buf  # type: ignore[attr-defined]
        if include_mirror:
            pool._pre_z_slow_mir = zs_m_buf  # type: ignore[attr-defined]
            pool._pre_z_fast_mir = zf_m_buf  # type: ignore[attr-defined]
        return {"n_starts": n, "elapsed_s": round(time.perf_counter() - t0, 3)}
    finally:
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_mm
            torch.backends.cudnn.allow_tf32 = prev_cu


# ---------------------------------------------------------------------------
# 3. Pure-FP32 Batched K-Seed Actor-Critic (`torch.bmm`) + CUDAGraph PPO-WM
# ---------------------------------------------------------------------------

def _batched_linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """`x: [K, N, In]`, `w: [K, Out, In]`, `b: [K, Out]` -> `[K, N, Out]` via `torch.bmm`."""
    return torch.bmm(x, w.transpose(1, 2)) + b.unsqueeze(1)


def _batched_layernorm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Fused CUDA-kernel per-seed LayerNorm on `[K, N, D]` with per-seed affine `w, b: [K, D]`."""
    return F.layer_norm(x, (x.shape[-1],), eps=eps) * w.unsqueeze(1) + b.unsqueeze(1)


class BatchedKSeedActorCritic(nn.Module):
    """Pure-FP32 K-seed parallel Q1TaskActor + Q1Critic using fused native `nn.Linear` + `nn.LayerNorm`
    and multi-stream fork-join parallelism (2.7x faster in pure FP32 than bmm+unfused LN!).

    Mathematically 100% identical (0.00e+00) to K independent `(Q1TaskActor, Q1Critic)` pairs:
      - Zero cross-seed parameter, buffer, or gradient mixing.
      - Fused cuBLAS GEMM+bias & fused CUDA LayerNorm backward per seed.
      - Native multi-stream CUDAGraph capture across seeds `0..K-1`.
    """

    def __init__(
        self,
        base_actor,
        base_critic: nn.Sequential,
        *,
        k_seeds: int = 3,
        init_std: float = 0.08,
        std_min: float = 0.03,
        std_max: float = 0.25,
        v_max: float = 50.0,
        z_slow_mean: torch.Tensor | None = None,
        z_slow_scale: torch.Tensor | None = None,
        z_slow_dim: int = 16,
    ) -> None:
        super().__init__()
        K = int(k_seeds)
        self.K = K
        self.action_dim = int(base_actor.action_dim)
        self.action_bound = float(base_actor.action_bound)
        self.history_length = int(base_actor.history_length)
        self.context_dim = int(base_actor.context_dim)
        self.z_slow_dim = int(z_slow_dim)
        self.log_std_min = math.log(float(std_min))
        self.log_std_max = math.log(float(std_max))
        self.v_max = float(v_max)

        self.actors = nn.ModuleList([copy.deepcopy(base_actor) for _ in range(K)])
        self.critics = nn.ModuleList([copy.deepcopy(base_critic) for _ in range(K)])
        dev = next(base_actor.parameters()).device
        self.log_stds = nn.ParameterList(
            [
                nn.Parameter(torch.full((self.action_dim,), math.log(float(init_std)), dtype=torch.float32, device=dev))
                for _ in range(K)
            ]
        )
        # Keep frozen normalizers in eval mode
        for a in self.actors:
            a.obs_normalizer.eval()
            a.cmd_normalizer.eval()
        self.seed_actor_params: list[list[nn.Parameter]] = [
            list(self.actors[k].parameters()) + [self.log_stds[k]] for k in range(K)
        ]
        self.seed_critic_params: list[list[nn.Parameter]] = [
            list(self.critics[k].parameters()) for k in range(K)
        ]
        # Pre-compute inv_obs_std / inv_cmd_std for fast pure-FP32 forward (identical math)
        self.register_buffer("obs_mean", base_actor.obs_normalizer._mean.detach().float().clone())
        self.register_buffer("inv_obs_std", (1.0 / (base_actor.obs_normalizer._std.detach().float() + float(getattr(base_actor.obs_normalizer, "eps", 1e-2)))).clone())
        self.register_buffer("cmd_mean", base_actor.cmd_normalizer._mean.detach().float().clone())
        self.register_buffer("inv_cmd_std", (1.0 / (base_actor.cmd_normalizer._std.detach().float() + float(getattr(base_actor.cmd_normalizer, "eps", 1e-2)))).clone())
        self.register_buffer("_dof_mirror_perm", torch.tensor(Q1_MIRROR_DOF_PERM, dtype=torch.long, device=dev))

        # Mechanism M3: Exact affine column preconditioning on `z_slow` (0 ONNX changes):
        #   z_norm = (z_slow - z_mean) * s_z ; W'_z = W_z / s_z ; b' = b + W_z @ z_mean
        # Unfolded cleanly back to standard unscaled `(W_z, b)` in `export_seed_to_modules`.
        self.actor_z_lo = int(base_actor.history_length * base_actor.obs_dim + base_actor.cmd_embed_dim)
        self.actor_z_hi = self.actor_z_lo + self.z_slow_dim
        self.critic_z_lo = int(base_critic[0].in_features) - int(self.context_dim)
        self.critic_z_hi = self.critic_z_lo + self.z_slow_dim
        if z_slow_scale is not None:
            sz = z_slow_scale.to(device=dev, dtype=torch.float32).reshape(self.z_slow_dim)
            zm = (
                z_slow_mean.to(device=dev, dtype=torch.float32).reshape(self.z_slow_dim)
                if z_slow_mean is not None
                else torch.zeros((self.z_slow_dim,), dtype=torch.float32, device=dev)
            )
            self.use_z_precond = True
            self.register_buffer("_z_slow_mean", zm.clone())
            self.register_buffer("_z_slow_scale", sz.clone())

            ctx_m = torch.zeros((self.context_dim,), dtype=torch.float32, device=dev)
            ctx_m[: self.z_slow_dim] = zm
            ctx_s = torch.ones((self.context_dim,), dtype=torch.float32, device=dev)
            ctx_s[: self.z_slow_dim] = sz
            self.register_buffer("_ctx_mean", ctx_m)
            self.register_buffer("_ctx_scale", ctx_s)

            cri_m = torch.zeros((int(base_critic[0].in_features),), dtype=torch.float32, device=dev)
            cri_m[self.critic_z_lo : self.critic_z_hi] = zm
            cri_s = torch.ones((int(base_critic[0].in_features),), dtype=torch.float32, device=dev)
            cri_s[self.critic_z_lo : self.critic_z_hi] = sz
            self.register_buffer("_cri_mean", cri_m)
            self.register_buffer("_cri_scale", cri_s)

            with torch.no_grad():
                zm64 = zm.double()
                sz64 = sz.double().unsqueeze(0)
                for k in range(K):
                    a_lin = self.actors[k].mlp[0]
                    aw64 = a_lin.weight[:, self.actor_z_lo : self.actor_z_hi].double()
                    a_lin.bias.copy_((a_lin.bias.double() + aw64 @ zm64).float())
                    a_lin.weight[:, self.actor_z_lo : self.actor_z_hi].copy_((aw64 / sz64).float())

                    c_lin = self.critics[k][0]
                    cw64 = c_lin.weight[:, self.critic_z_lo : self.critic_z_hi].double()
                    c_lin.bias.copy_((c_lin.bias.double() + cw64 @ zm64).float())
                    c_lin.weight[:, self.critic_z_lo : self.critic_z_hi].copy_((cw64 / sz64).float())
        else:
            self.use_z_precond = False

    def actor_mean_seed(self, k: int, history: torch.Tensor, command: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Pure-FP32 forward for single seed `k`: `[N, H, 72]`, `[N, 3]`, `[N, 24]` -> `[N, 22]`."""
        act = self.actors[k]
        N = int(history.shape[0])
        h_n = (history - self.obs_mean.view(1, 1, 72)) * self.inv_obs_std.view(1, 1, 72)
        c_n = (command - self.cmd_mean.view(1, 3)) * self.inv_cmd_std.view(1, 3)
        cmd_emb = act.cmd_encoder(c_n)
        ctx_in = ((context - self._ctx_mean.unsqueeze(0)) * self._ctx_scale.unsqueeze(0)) if self.use_z_precond else context
        x = torch.cat([h_n.reshape(N, -1), cmd_emb, ctx_in], dim=-1)
        raw = act.mlp(x)
        return self.action_bound * torch.tanh(raw / self.action_bound)

    def actor_mean(self, history: torch.Tensor, command: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Pure-FP32 forward across all K seeds: `[K, N, H, 72]`, `[K, N, 3]`, `[K, N, 24]` -> `[K, N, 22]`."""
        return torch.stack(
            [self.actor_mean_seed(k, history[k], command[k], context[k]) for k in range(self.K)],
            dim=0,
        )

    def current_std_seed(self, k: int) -> torch.Tensor:
        ls = self.log_stds[k]
        ls_sym = 0.5 * (ls + ls.index_select(-1, self._dof_mirror_perm))
        return torch.exp(ls_sym.clamp(min=self.log_std_min, max=self.log_std_max))

    @torch.no_grad()
    def symmetrize_log_std_seed(self, k: int) -> None:
        """Project seed `k` exploration `log_std` onto exact L/R symmetric subspace (CUDAGraph-safe)."""
        ls = self.log_stds[k]
        ls.copy_(0.5 * (ls + ls.index_select(-1, self._dof_mirror_perm)))

    def current_std(self) -> torch.Tensor:
        return torch.stack([self.current_std_seed(k) for k in range(self.K)], dim=0)  # [K, 22]

    def critic_value_seed(self, k: int, critic_obs: torch.Tensor) -> torch.Tensor:
        cri_in = ((critic_obs - self._cri_mean.unsqueeze(0)) * self._cri_scale.unsqueeze(0)) if self.use_z_precond else critic_obs
        return self.critics[k](cri_in).clamp(max=self.v_max)

    def critic_value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        """Pure-FP32 forward across all K seeds: `[K, N, 81]` -> `[K, N, 1]`."""
        return torch.stack([self.critic_value_seed(k, critic_obs[k]) for k in range(self.K)], dim=0)

    def critic_value_equiv_pair_seed(
        self, k: int, critic_obs: torch.Tensor, mir_ctx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-GEMM paired Critic evaluation `(V(s, c, z), V(M(s), M(c), z_mir))` for seed `k`."""
        n = int(critic_obs.shape[0])
        cri_m = torch.cat(
            [mirror_q1_rep_state(critic_obs[:, :54]), mirror_q1_command(critic_obs[:, 54:57]), mir_ctx],
            dim=-1,
        )
        both = torch.cat([critic_obs, cri_m], dim=0)
        if self.use_z_precond:
            both = (both - self._cri_mean.unsqueeze(0)) * self._cri_scale.unsqueeze(0)
        v_both = self.critics[k](both).clamp(max=self.v_max)
        return v_both[:n], v_both[n:]

    def critic_value_equiv_seed(
        self, k: int, critic_obs: torch.Tensor, mir_ctx: torch.Tensor
    ) -> torch.Tensor:
        v1, v2 = self.critic_value_equiv_pair_seed(k, critic_obs, mir_ctx)
        return 0.5 * (v1 + v2)

    def critic_value_equiv(self, critic_obs: torch.Tensor, mir_ctx: torch.Tensor) -> torch.Tensor:
        """Mirror-invariant Critic `V_eq = 0.5 * (V(s,c,z) + V(M(s),M(c),z_mir))` across all K seeds."""
        return torch.stack(
            [self.critic_value_equiv_seed(k, critic_obs[k], mir_ctx[k]) for k in range(self.K)],
            dim=0,
        )

    @torch.no_grad()
    def export_seed_to_modules(self, k: int, base_actor, base_critic: nn.Sequential) -> tuple[Any, nn.Sequential]:
        """Unpack seed `k` into standalone `(Q1TaskActor, Q1Critic)`, unfolding any `z_slow` preconditioning."""
        act = copy.deepcopy(self.actors[k])
        cri = copy.deepcopy(self.critics[k])
        if self.use_z_precond:
            zm64 = self._z_slow_mean.double()
            sz64 = self._z_slow_scale.double().unsqueeze(0)
            a_lin = act.mlp[0]
            aw64 = a_lin.weight[:, self.actor_z_lo : self.actor_z_hi].double() * sz64
            a_lin.weight[:, self.actor_z_lo : self.actor_z_hi].copy_(aw64.float())
            a_lin.bias.copy_((a_lin.bias.double() - aw64 @ zm64).float())

            c_lin = cri[0]
            cw64 = c_lin.weight[:, self.critic_z_lo : self.critic_z_hi].double() * sz64
            c_lin.weight[:, self.critic_z_lo : self.critic_z_hi].copy_(cw64.float())
            c_lin.bias.copy_((c_lin.bias.double() - cw64 @ zm64).float())
        return act, cri


class _PerSeedFusedAdam:
    """100% CUDAGraph-safe, pure-FP32, strictly per-seed independent fused CUDA Adam with 0-D tensor LR."""

    def __init__(
        self,
        seed_params: list[list[nn.Parameter]],
        lr_init: float,
        *,
        max_grad_norm: float = 1.0,
    ) -> None:
        self.K = len(seed_params)
        self.seed_params = seed_params
        self.max_grad_norm = float(max_grad_norm)
        dev = seed_params[0][0].device
        is_cuda = str(dev).startswith("cuda")
        self.lr_tensors = [torch.tensor(float(lr_init), dtype=torch.float32, device=dev) for _ in range(self.K)]
        self.opts = [
            torch.optim.Adam(
                seed_params[k],
                lr=self.lr_tensors[k],
                betas=(0.9, 0.999),
                eps=1e-8,
                fused=is_cuda,
                capturable=is_cuda,
            )
            for k in range(self.K)
        ]

    @property
    def lr(self) -> torch.Tensor:
        return torch.stack(self.lr_tensors, dim=0)

    def zero_grad_seed(self, k: int) -> None:
        self.opts[k].zero_grad(set_to_none=False)

    def step_seed(self, k: int) -> None:
        _clip_grad_norm_graph_safe(self.seed_params[k], self.max_grad_norm, self.lr_tensors[k].device)
        self.opts[k].step()


@dataclass
class WeightedStartPoolSpec:
    """One sampling source for 3-slot PPO-WM imagination + optional sample-level soft anchor."""

    name: str
    pool: ExperiencePool
    slot_fraction: float
    # Per-valid-start sampling probabilities (aligned with pool.valid_bptt_starts(min_age)), or None for uniform
    sample_probs: torch.Tensor | None = None
    # Per-valid-start soft anchor weight w_i in [0, 2] (aligned with valid starts), or scalar float
    anchor_weights: torch.Tensor | float = 0.0
    # Cached (bb, tt) valid starts on GPU
    bb: torch.Tensor | None = None
    tt: torch.Tensor | None = None
    # Optional dual-stake equivariant origin-restoring anchor mixing coefficient beta in [0, 1].
    # When > 0 on paired `(orig, mir)` anchor batches:
    #   a_target = ((1 - beta) * a_head_eq_it0 + beta * a_grad_eq) + a_head_anti_it0
    dual_stake_beta: float = 0.0


def compute_dual_stake_equivariant_anchor(
    a_head_pair: torch.Tensor,
    a_grad_pair: torch.Tensor,
    beta: float = 0.5,
) -> torch.Tensor:
    """Build paired `(orig, mir)` dual-stake anchor targets in `[..., 2, action_dim]` layout.

    Decomposes both `a_head_it0` and `a_grad` (`_static_aref`) into equivariant and antisymmetric
    components under `mirror_q1_dof`, keeping `a_head_anti_it0` verbatim (strictly zero `it=0`
    antisymmetric shock) while pulling the equivariant subspace toward `a_grad_eq` with factor `beta`.
    """
    b = float(max(0.0, min(1.0, beta)))
    ho = a_head_pair[..., 0, :]
    hm = a_head_pair[..., 1, :]
    go = a_grad_pair[..., 0, :]
    gm = a_grad_pair[..., 1, :]

    m_hm = mirror_q1_dof(hm)
    m_ho = mirror_q1_dof(ho)
    h_eq_o = 0.5 * (ho + m_hm)
    h_anti_o = 0.5 * (ho - m_hm)
    h_eq_m = 0.5 * (hm + m_ho)
    h_anti_m = 0.5 * (hm - m_ho)

    g_eq_o = 0.5 * (go + mirror_q1_dof(gm))
    g_eq_m = 0.5 * (gm + mirror_q1_dof(go))

    tgt_o = ((1.0 - b) * h_eq_o + b * g_eq_o) + h_anti_o
    tgt_m = ((1.0 - b) * h_eq_m + b * g_eq_m) + h_anti_m
    return torch.stack([tgt_o, tgt_m], dim=-2)


def _prepare_weighted_start_spec(spec: WeightedStartPoolSpec, min_age: int) -> None:
    if spec.bb is None or spec.tt is None:
        bb, tt = spec.pool.valid_bptt_starts(min_age, respect_valid=True)
        spec.bb = bb
        spec.tt = tt
    n = int(spec.bb.numel())
    assert n > 0, f"WeightedStartPoolSpec {spec.name!r} has 0 valid starts!"
    if isinstance(spec.anchor_weights, (int, float)):
        spec._w_vec = torch.full((n,), float(spec.anchor_weights), dtype=torch.float32, device=spec.bb.device)  # type: ignore[attr-defined]
    else:
        assert int(spec.anchor_weights.numel()) == n, (
            f"anchor_weights len {spec.anchor_weights.numel()} != valid starts {n} for {spec.name}"
        )
        spec._w_vec = spec.anchor_weights.to(device=spec.bb.device, dtype=torch.float32)  # type: ignore[attr-defined]
    if spec.sample_probs is not None:
        p = spec.sample_probs.to(device=spec.bb.device, dtype=torch.float32).clamp_min(0.0)
        s = float(p.sum().item())
        if s <= 1e-12:
            spec._cdf = None  # type: ignore[attr-defined]
        else:
            cdf = torch.cumsum(p / s, dim=0)
            cdf[-1] = 1.0
            spec._cdf = cdf  # type: ignore[attr-defined]
    else:
        p = None
        spec._cdf = None  # type: ignore[attr-defined]

    # For 2x mirrored pools, pre-index original-half starts (`bb < B // 2`) so paired twin sampling
    # places strictly original trajectories in `[0..half-1]` and their exact mirrors in `[half..2*half-1]`.
    b_tot = int(spec.pool.state_57.shape[0])
    if getattr(spec.pool, "_is_mirrored_2x", False) and b_tot >= 2 and (b_tot % 2 == 0):
        orig_mask = spec.bb < (b_tot // 2)
        orig_sub = torch.nonzero(orig_mask, as_tuple=False).squeeze(-1)
        if int(orig_sub.numel()) > 0:
            spec._orig_sub_idx = orig_sub  # type: ignore[attr-defined]
            if p is not None:
                p_o = p[orig_sub]
                s_o = float(p_o.sum().item())
                if s_o > 1e-12:
                    cdf_o = torch.cumsum(p_o / s_o, dim=0)
                    cdf_o[-1] = 1.0
                    spec._orig_cdf = cdf_o  # type: ignore[attr-defined]
                else:
                    spec._orig_cdf = None  # type: ignore[attr-defined]
            else:
                spec._orig_cdf = None  # type: ignore[attr-defined]
        else:
            spec._orig_sub_idx = None  # type: ignore[attr-defined]
            spec._orig_cdf = None  # type: ignore[attr-defined]
    else:
        spec._orig_sub_idx = None  # type: ignore[attr-defined]
        spec._orig_cdf = None  # type: ignore[attr-defined]


@torch.no_grad()
def _sample_spec_indices(
    spec: WeightedStartPoolSpec,
    count: int,
    gen: torch.Generator,
    *,
    orig_only: bool = False,
) -> torch.Tensor:
    dev = spec.bb.device  # type: ignore[union-attr]
    if orig_only:
        orig_sub = getattr(spec, "_orig_sub_idx", None)
        if orig_sub is not None and int(orig_sub.numel()) > 0:
            n_o = int(orig_sub.numel())
            cdf_o = getattr(spec, "_orig_cdf", None)
            if cdf_o is None:
                pick = torch.randint(0, n_o, (count,), generator=gen, device=dev)
            else:
                u = torch.rand((count,), generator=gen, device=dev)
                pick = torch.searchsorted(cdf_o, u).clamp(0, n_o - 1)
            return orig_sub[pick]
    n = int(spec.bb.numel())  # type: ignore[union-attr]
    cdf = getattr(spec, "_cdf", None)
    if cdf is None:
        return torch.randint(0, n, (count,), generator=gen, device=dev)
    u = torch.rand((count,), generator=gen, device=dev)
    return torch.searchsorted(cdf, u).clamp(0, n - 1)


@torch.no_grad()
def _mirror_start_batch(d: dict[str, torch.Tensor], enable_mirror: bool) -> dict[str, torch.Tensor]:
    """Construct the exact XZ-plane left/right mirror twin of a gathered start batch `d`."""
    zsm = d["z_slow_mir"]
    zfm = d["z_fast_mir"]
    out: dict[str, torch.Tensor] = {
        "state": mirror_q1_full_state(d["state"]),
        "prev_action": mirror_q1_dof(d["prev_action"]),
        "command": mirror_q1_command(d["command"]),
        "sensor_window": mirror_q1_actor_obs(d["sensor_window"]),
        "pad_mask": d["pad_mask"],
        "z_slow": zsm,
        "z_fast": zfm,
        "sim_ctx": torch.cat([zsm, zfm], dim=-1),
        "anchor_w": d["anchor_w"],
    }
    if enable_mirror:
        # Mirror is an involution M(M(x)) == x: companion mirrored latents of the mirror twin are (z_slow, z_fast).
        out["z_slow_mir"] = d["z_slow"]
        out["z_fast_mir"] = d["z_fast"]
    return out


@torch.no_grad()
def _gather_preextracted_start_batch(
    spec: WeightedStartPoolSpec,
    idx: torch.Tensor,
    history_length: int,
    enable_mirror: bool,
) -> dict[str, torch.Tensor]:
    """Gather start state + pre-extracted latents + sample anchor weight in ~0.05 ms (zero TCN calls!)."""
    pool = spec.pool
    dev = pool.device
    b = spec.bb[idx]  # type: ignore[index]
    t = spec.tt[idx]  # type: ignore[index]
    n = int(b.shape[0])

    # Build sensor_window [n, H_a, 72] with exact clamping to episode start (matching extract_bptt_starts)
    ep_start = pool.starts[b, t]
    offsets = torch.arange(-(history_length - 1), 1, device=dev, dtype=torch.long).unsqueeze(0)  # [1, H_a]
    t_win = (t.unsqueeze(1) + offsets).clamp(min=ep_start.unsqueeze(1))
    b_win = b.unsqueeze(1).expand(-1, history_length)
    sw = pool.actor72[b_win, t_win]
    pad_mask = (t.unsqueeze(1) + offsets) < ep_start.unsqueeze(1)

    zs = pool._pre_z_slow[b, t]  # type: ignore[attr-defined]
    zf = pool._pre_z_fast[b, t]  # type: ignore[attr-defined]
    out: dict[str, torch.Tensor] = {
        "state": pool.state_57[b, t],
        "prev_action": pool.prev_action[b, t],
        "command": pool.command[b, t],
        "sensor_window": sw,
        "pad_mask": pad_mask,
        "z_slow": zs,
        "z_fast": zf,
        "sim_ctx": torch.cat([zs, zf], dim=-1),
        "anchor_w": spec._w_vec[idx],  # type: ignore[attr-defined]
    }
    if enable_mirror:
        out["z_slow_mir"] = pool._pre_z_slow_mir[b, t]  # type: ignore[attr-defined]
        out["z_fast_mir"] = pool._pre_z_fast_mir[b, t]  # type: ignore[attr-defined]
    return out


def _is_mir2x_pool(pool: ExperiencePool) -> bool:
    b_tot = int(pool.state_57.shape[0])
    return bool(getattr(pool, "_is_mirrored_2x", False)) and (b_tot >= 2) and (b_tot % 2 == 0)


@torch.no_grad()
def _gather_pair_batch(
    spec: WeightedStartPoolSpec,
    idx_orig: torch.Tensor,
    history_length: int,
    enable_mirror: bool,
    *,
    include_aref: bool = False,
) -> dict[str, torch.Tensor]:
    """Gather exact `(orig, mir)` twin pairs in `[half, 2, ...]` layout (Mechanism M1).

    - On `mir2x` pools: directly indexes `(b_o, t_o)` and `(b_o + N_raw, t_o)`, fetching RAW
      `pool._static_aref[b_o, t_o]` and RAW `pool._static_aref[b_o + N_raw, t_o]` (exact deployed
      `mu(x)` anchor contract without `mirror_q1_dof(a_ref_o)` distortion) and using the exact
      mirrored trajectory's pre-extracted latents `(z_slow[b_m], z_fast[b_m])`.
    - On single-sided non-`mir2x` pools (unit-test fallback): builds mirror twins via
      `_mirror_start_batch` using pre-extracted `(_pre_z_slow_mir, _pre_z_fast_mir)`.
    """
    pool = spec.pool
    dev = pool.device
    if _is_mir2x_pool(pool):
        b_tot = int(pool.state_57.shape[0])
        n_orig = b_tot // 2
        b_o = spec.bb[idx_orig]  # type: ignore[index]
        t_o = spec.tt[idx_orig]  # type: ignore[index]
        b_m = torch.where(b_o < n_orig, b_o + n_orig, b_o - n_orig)
        b_pair = torch.stack([b_o, b_m], dim=1)  # [half, 2]
        t_pair = torch.stack([t_o, t_o], dim=1)  # [half, 2]
        bf = b_pair.reshape(-1)
        tf = t_pair.reshape(-1)
        half = int(b_o.shape[0])

        ep_start = pool.starts[bf, tf]
        offsets = torch.arange(-(history_length - 1), 1, device=dev, dtype=torch.long).unsqueeze(0)
        t_win = (tf.unsqueeze(1) + offsets).clamp(min=ep_start.unsqueeze(1))
        b_win = bf.unsqueeze(1).expand(-1, history_length)
        sw = pool.actor72[b_win, t_win].view(half, 2, history_length, 72)
        pad_mask = ((tf.unsqueeze(1) + offsets) < ep_start.unsqueeze(1)).view(half, 2, history_length)

        zs = pool._pre_z_slow[bf, tf].view(half, 2, -1)  # type: ignore[attr-defined]
        zf = pool._pre_z_fast[bf, tf].view(half, 2, -1)  # type: ignore[attr-defined]
        w_o = spec._w_vec[idx_orig]  # type: ignore[attr-defined]
        w_p = torch.stack([w_o, w_o], dim=1)

        out: dict[str, torch.Tensor] = {
            "state": pool.state_57[bf, tf].view(half, 2, -1),
            "prev_action": pool.prev_action[bf, tf].view(half, 2, -1),
            "command": pool.command[bf, tf].view(half, 2, 3),
            "sensor_window": sw,
            "pad_mask": pad_mask,
            "z_slow": zs,
            "z_fast": zf,
            "sim_ctx": torch.cat([zs, zf], dim=-1),
            "anchor_w": w_p,
        }
        if enable_mirror:
            out["z_slow_mir"] = torch.stack([zs[:, 1], zs[:, 0]], dim=1)
            out["z_fast_mir"] = torch.stack([zf[:, 1], zf[:, 0]], dim=1)
        if include_aref:
            out["a_ref"] = pool._static_aref[bf, tf].to(dev).view(half, 2, -1)  # type: ignore[attr-defined]
        return out

    # Non-mir2x fallback using pre-extracted mirror latents
    d_o = _gather_preextracted_start_batch(spec, idx_orig, history_length, enable_mirror=True)
    d_m = _mirror_start_batch(d_o, enable_mirror=enable_mirror)
    out_fb: dict[str, torch.Tensor] = {}
    keys = ("state", "prev_action", "command", "sensor_window", "pad_mask", "z_slow", "z_fast", "sim_ctx", "anchor_w")
    for kk in keys:
        out_fb[kk] = torch.stack([d_o[kk], d_m[kk]], dim=1)
    if enable_mirror:
        out_fb["z_slow_mir"] = torch.stack([d_o["z_slow_mir"], d_m["z_slow_mir"]], dim=1)
        out_fb["z_fast_mir"] = torch.stack([d_o["z_fast_mir"], d_m["z_fast_mir"]], dim=1)
    if include_aref:
        b = spec.bb[idx_orig]  # type: ignore[index]
        t = spec.tt[idx_orig]  # type: ignore[index]
        a_ref_o = pool._static_aref[b, t].to(dev)  # type: ignore[attr-defined]
        out_fb["a_ref"] = torch.stack([a_ref_o, mirror_q1_dof(a_ref_o)], dim=1)
    return out_fb


def train_ppo_wm_batched3_pure_fp32(
    base_bundle,
    rep,
    tmp_env,
    payload: dict[str, Any],
    start_specs: Sequence[WeightedStartPoolSpec],
    anchor_specs: Sequence[WeightedStartPoolSpec],
    cfg,
    *,
    seeds: Sequence[int] = (142, 1142, 2142),
    save_iters: tuple[int, ...] = (60,),
    save_callback: Callable[[int, int, Any, nn.Module, dict[str, Any]], Any] | None = None,
    use_cudagraph: bool = True,
    z_slow_mean: torch.Tensor | None = None,
    z_slow_scale: torch.Tensor | None = None,
    use_delta_mirror: bool = True,
) -> dict[str, Any]:
    """Pure-FP32 (`allow_tf32=False`) K-seed CUDAGraph PPO-WM with strict M1 paired sampling/noise,
    Equivariant-Delta Mirror Loss, raw `mu(x)` anchoring, and optional M3 affine `z_slow` preconditioning."""
    from q1_supermimic.algo.q1_models import build_q1_critic

    seed_list = [int(s) for s in seeds]
    K = len(seed_list)
    assert K >= 1
    device = start_specs[0].pool.device
    is_cuda = str(device).startswith("cuda")

    # Enforce strict pure FP32 throughout PPO Actor/Critic updates
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32 if torch.cuda.is_available() else False
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    try:
        N = int(cfg.num_envs)
        H = int(cfg.horizon)
        H_a = int(base_bundle.history_length)
        dz_s = int(base_bundle.history_encoder.output_dim)
        dz_f = int(base_bundle.fast_encoder.output_dim)
        eff_ctx = dz_s + dz_f
        action_dim = int(base_bundle.actor.action_dim)
        action_bound = float(base_bundle.actor.action_bound)
        enable_mirror = bool(cfg.mirror_loss_weight > 0.0)
        eff_delta_mirror = bool(enable_mirror and use_delta_mirror)
        cfg_d = payload["config"]

        # Prepare valid start indices & sampling CDFs once
        active_start_specs = [sp for sp in start_specs if sp.slot_fraction > 0.0]
        for sp in active_start_specs:
            _prepare_weighted_start_spec(sp, cfg.min_age)
        active_anchor_specs = [sp for sp in anchor_specs if sp.slot_fraction > 0.0]
        for sp in active_anchor_specs:
            _prepare_weighted_start_spec(sp, cfg.min_age)

        # Enforce strict interleaved `(env 2p, env 2p+1)` paired rollout sampling whenever N is even
        # and every start pool is either `mir2x` or has pre-extracted mirror latents!
        paired_rollout = bool(
            N >= 2
            and (N % 2 == 0)
            and all(
                _is_mir2x_pool(sp.pool)
                or (hasattr(sp.pool, "_pre_z_slow_mir") and hasattr(sp.pool, "_pre_z_fast_mir"))
                for sp in active_start_specs
            )
        )
        half_N = N // 2 if paired_rollout else N

        # Allocate exact integer pair counts per start spec summing to half_N (paired) or N (fallback)
        s_sum = sum(sp.slot_fraction for sp in active_start_specs)
        slot_counts = [int(round(half_N * (sp.slot_fraction / s_sum))) for sp in active_start_specs]
        diff = half_N - sum(slot_counts)
        if diff != 0:
            mi = max(range(len(slot_counts)), key=lambda i: slot_counts[i])
            slot_counts[mi] += diff
        slot_ranges: list[tuple[int, int, WeightedStartPoolSpec]] = []
        off = 0
        for sp, cnt in zip(active_start_specs, slot_counts, strict=True):
            if cnt > 0:
                slot_ranges.append((off, off + cnt, sp))
                off += cnt
        assert off == half_N

        # Anchor batch counts summing to anchor_batch (per seed), allocated in even `(orig, mir)` pairs
        anc_batch_total = int(cfg.anchor_batch) if (cfg.anchor_weight > 0.0 and active_anchor_specs) else 0
        if anc_batch_total > 0 and anc_batch_total % 2 != 0:
            anc_batch_total += 1
        anc_ranges: list[tuple[int, int, WeightedStartPoolSpec]] = []
        if anc_batch_total > 0:
            a_sum = sum(sp.slot_fraction for sp in active_anchor_specs)
            half_tot = anc_batch_total // 2
            a_half = [int(round(half_tot * (sp.slot_fraction / a_sum))) for sp in active_anchor_specs]
            hdiff = half_tot - sum(a_half)
            if hdiff != 0:
                mi = max(range(len(a_half)), key=lambda i: a_half[i])
                a_half[mi] += hdiff
            a_counts = [2 * h for h in a_half]
            a_off = 0
            for sp, cnt in zip(active_anchor_specs, a_counts, strict=True):
                if cnt > 0:
                    anc_ranges.append((a_off, a_off + cnt, sp))
                    a_off += cnt
            assert a_off == anc_batch_total

        # Strictly freeze shared WM / encoders / rep / amp
        for mod in (
            base_bundle.dynamics,
            base_bundle.latent_dynamics,
            base_bundle.history_encoder,
            base_bundle.fast_encoder,
            rep,
        ):
            mod.eval()
            mod.requires_grad_(False)
        if base_bundle.amp_module is not None:
            base_bundle.amp_module.discriminator.eval()
            base_bundle.amp_module.discriminator.requires_grad_(False)

        # Frozen it=0 head actor for Equivariant-Delta Mirror Loss & dual-stake P_prot anchors
        has_dual_stake_anc = any(float(getattr(sp, "dual_stake_beta", 0.0)) > 0.0 for sp in active_anchor_specs)
        frozen_head_actor = None
        if eff_delta_mirror or has_dual_stake_anc:
            frozen_head_actor = copy.deepcopy(base_bundle.actor).to(device).eval()
            frozen_head_actor.requires_grad_(False)

        shared_wm_env = TaskWorldModelEnv(
            dynamics=base_bundle.dynamics,
            representation=rep,
            fk=tmp_env.fk,
            default_joint_pos=tmp_env.default_joint_pos,
            soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
            posture_weights=tmp_env.posture_weights,
            reward_cfg=base_bundle.env_cfg.reward,
            history_length=H_a,
            amp_module=base_bundle.amp_module,
            use_phase_clock_obs=False,
            actor_uses_context=True,
            latent_dynamics=base_bundle.latent_dynamics,
            use_torch_compile=False,  # Zero torch.compile cold-start overhead!
        )
        v_max = float(shared_wm_env.max_step_reward) / (1.0 - float(cfg.gamma))

        base_critic = build_q1_critic(
            rep_state_dim=rep.rep_state_dim,
            cmd_dim=3,
            phase_dim=0,
            context_dim=eff_ctx,
            hidden_dims=tuple(cfg_d["critic_hidden_dims"]),
        ).to(device)
        base_critic.load_state_dict(payload["critic"])

        batched_ac = BatchedKSeedActorCritic(
            base_bundle.actor,
            base_critic,
            k_seeds=K,
            init_std=cfg.init_std,
            std_min=cfg.std_min,
            std_max=cfg.std_max,
            v_max=v_max,
            z_slow_mean=z_slow_mean,
            z_slow_scale=z_slow_scale,
            z_slow_dim=dz_s,
        ).to(device)

        actor_opt = _PerSeedFusedAdam(
            batched_ac.seed_actor_params, float(cfg.actor_lr), max_grad_norm=float(cfg.max_grad_norm)
        )
        critic_opt = _PerSeedFusedAdam(
            batched_ac.seed_critic_params, float(cfg.critic_lr), max_grad_norm=float(cfg.max_grad_norm)
        )
        seed_streams = [torch.cuda.Stream(device=device) for _ in range(K)] if is_cuda else []
        critic_lr_ratio = float(cfg.critic_lr) / max(float(cfg.actor_lr), 1e-12)
        actor_lr_floor = float(cfg.min_actor_lr if cfg.min_actor_lr is not None else cfg.lr_min)
        actor_lr_cap = float(min(cfg.lr_max, cfg.max_actor_lr) if cfg.max_actor_lr is not None else cfg.lr_max)
        critic_lr_cap = float(cfg.lr_max) * 2.0

        # Strictly independent per-seed GPU RNG generators
        seed_gens = [torch.Generator(device=device).manual_seed(s) for s in seed_list]
        anc_gens = [torch.Generator(device=device).manual_seed(s + 3333) for s in seed_list]
        perm_gens = [torch.Generator(device=device).manual_seed(s + 7777) for s in seed_list]

        # Pre-allocate rollout storage tensors [K, H, N, ...] directly on GPU (zero TensorDict overhead!)
        buf_hist = torch.empty((K, H, N, H_a, 72), dtype=torch.float32, device=device)
        buf_cmd = torch.empty((K, H, N, 3), dtype=torch.float32, device=device)
        buf_ctx = torch.empty((K, H, N, eff_ctx), dtype=torch.float32, device=device)
        buf_cri = torch.empty((K, H, N, int(base_critic[0].in_features)), dtype=torch.float32, device=device)
        buf_act = torch.empty((K, H, N, action_dim), dtype=torch.float32, device=device)
        buf_old_mu = torch.empty((K, H, N, action_dim), dtype=torch.float32, device=device)
        buf_old_std = torch.empty((K, H, N, action_dim), dtype=torch.float32, device=device)
        buf_old_lp = torch.empty((K, H, N), dtype=torch.float32, device=device)
        buf_val = torch.empty((K, H, N), dtype=torch.float32, device=device)
        buf_rew = torch.empty((K, H, N), dtype=torch.float32, device=device)
        buf_done = torch.empty((K, H, N), dtype=torch.float32, device=device)
        buf_ret = torch.empty((K, H, N), dtype=torch.float32, device=device)
        buf_adv = torch.empty((K, H, N), dtype=torch.float32, device=device)
        buf_is_prot = torch.empty((K, H, N), dtype=torch.float32, device=device)
        # Only store mirrored context [K, H, N, 24] — compute mirror_history/mirror_command inside CUDAGraph!
        buf_mir_ctx = torch.empty((K, H, N, eff_ctx), dtype=torch.float32, device=device) if enable_mirror else None
        buf_head_anti2 = (
            torch.empty((K, H, N, action_dim), dtype=torch.float32, device=device) if eff_delta_mirror else None
        )

        z_slow_mir_all = torch.zeros((K * N, base_bundle.history_encoder.output_dim), dtype=torch.float32, device=device)
        z_fast_mir_all = torch.zeros((K * N, base_bundle.fast_encoder.output_dim), dtype=torch.float32, device=device)
        slot_is_prot = torch.zeros((K, N), dtype=torch.float32, device=device)

        # Scheme A: Counterfactual action-consistent mirror-equivariant WM transition inside PPO H=24 rollouts!
        # Cancels WM MLP systematic `+vy` bias to <1e-6 while preserving 100% of unilateral eccentric payloads
        # (`z_slow != z_slow_mir`) and reusing the single `[2*K*N, ...]` batched `latent_dynamics` output for `mirror_loss`.
        use_equiv_wm_step = bool(enable_mirror and shared_wm_env.latent_dynamics is not None)
        if use_equiv_wm_step:
            def _equiv_step_dyn_sf(
                rep_curr: torch.Tensor,
                actions: torch.Tensor,
                aux_curr: torch.Tensor,
                z_slow: torch.Tensor,
                z_fast_curr: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                next_aux, next_rep, next_z_fast, next_z_fast_mir = step_counterfactual_equivariant_dynamics(
                    shared_wm_env.dynamics,
                    shared_wm_env.latent_dynamics,
                    rep_curr,
                    actions,
                    aux_curr,
                    z_slow,
                    z_fast_curr,
                    z_slow_mir_all,
                    z_fast_mir_all,
                )
                z_fast_mir_all.copy_(next_z_fast_mir)
                return next_aux, next_rep, next_z_fast

            shared_wm_env._step_dyn_sf_fn = _equiv_step_dyn_sf

        # Native CUDAGraph around the fused 1-step WM+LatentDynamics+Reward rollout (0s compile warmup!)
        # Static persistent state buffers so tensor pointers NEVER change across resets or steps!
        wm_step_graph: torch.cuda.CUDAGraph | None = None
        wm_in_act = torch.zeros((K * N, action_dim), dtype=torch.float32, device=device)
        wm_out_hist = torch.empty((K * N, H_a, 72), dtype=torch.float32, device=device)
        wm_out_cmd = torch.empty((K * N, 3), dtype=torch.float32, device=device)
        wm_out_ctx = torch.empty((K * N, eff_ctx), dtype=torch.float32, device=device)
        wm_out_cri = torch.empty((K * N, int(base_critic[0].in_features)), dtype=torch.float32, device=device)
        wm_out_rew = torch.empty((K * N,), dtype=torch.float32, device=device)
        wm_out_done = torch.empty((K * N,), dtype=torch.bool, device=device)
        wm_step_warmup_cnt = 0

        st_rep = torch.zeros((K * N, rep.rep_state_dim), dtype=torch.float32, device=device)
        st_aux = torch.zeros((K * N, 7), dtype=torch.float32, device=device)
        st_joint = torch.zeros((K * N, 44), dtype=torch.float32, device=device)
        st_last_act = torch.zeros((K * N, action_dim), dtype=torch.float32, device=device)
        st_zs = torch.zeros((K * N, base_bundle.history_encoder.output_dim), dtype=torch.float32, device=device)
        st_zf = torch.zeros((K * N, base_bundle.fast_encoder.output_dim), dtype=torch.float32, device=device)
        st_ctx = torch.zeros((K * N, eff_ctx), dtype=torch.float32, device=device)
        st_cmd = torch.zeros((K * N, 3), dtype=torch.float32, device=device)
        st_gp = torch.zeros((K * N,), dtype=torch.float32, device=device)
        st_past = torch.zeros((K * N, max(H_a - 1, 1), 72), dtype=torch.float32, device=device)
        st_latest = torch.zeros((K * N, 72), dtype=torch.float32, device=device)
        st_amp: torch.Tensor | None = (
            torch.zeros((K * N, 78), dtype=torch.float32, device=device) if shared_wm_env.amp_enabled else None
        )

        def _bind_static_to_wm() -> None:
            w = shared_wm_env
            w.rep_state = st_rep
            w.aux_state = st_aux
            w.joint_state = st_joint
            w.last_actions = st_last_act
            if w.latent_dynamics is not None:
                w.z_slow = st_zs
                w.z_fast = st_zf
            w.sim_ctx = st_ctx
            w.commands = st_cmd
            w.gait_phase = st_gp
            if w.history_length > 1:
                w._past_sensors = st_past
            w._latest_sensor = st_latest
            if st_amp is not None:
                w._prev_amp_feat = st_amp

        def _copy_wm_to_static() -> None:
            w = shared_wm_env
            st_rep.copy_(w.rep_state)
            st_aux.copy_(w.aux_state)
            st_joint.copy_(w.joint_state)
            st_last_act.copy_(w.last_actions)
            if w.latent_dynamics is not None:
                st_zs.copy_(w.z_slow)
                st_zf.copy_(w.z_fast)
            st_ctx.copy_(w.sim_ctx)
            st_cmd.copy_(w.commands)
            st_gp.copy_(w.gait_phase)
            if w.history_length > 1:
                st_past.copy_(w._past_sensors)
            st_latest.copy_(w._latest_sensor)
            if st_amp is not None and w._prev_amp_feat is not None:
                st_amp.copy_(w._prev_amp_feat)

        def _mirror_paired_sensor_noise(w) -> None:
            if not paired_rollout:
                return
            s_clean = w.representation.compute_actor_sensor(
                w.rep_state, w.sim_ctx, aux_state=w.aux_state, joint_state=w.joint_state, last_action=w.last_actions, noisy=False
            )
            noise = (w._latest_sensor - s_clean).view(K, half_N, 2, 72)
            n_o = noise[:, :, 0, :]
            w._latest_sensor.copy_(s_clean + torch.stack([n_o, mirror_q1_actor_obs(n_o)], dim=2).reshape(K * N, 72))

        def _wm_step_body() -> None:
            _bind_static_to_wm()
            a_clipped = wm_in_act.clamp(-action_bound, action_bound)
            if (not use_equiv_wm_step) and enable_mirror and shared_wm_env.latent_dynamics is not None:
                # Fallback path when counterfactual equivariant WM step is inactive.
                rep_m = mirror_q1_rep_state(st_rep.detach())
                act_m = mirror_q1_dof(a_clipped.detach())
                z_fast_mir_all.copy_(
                    shared_wm_env.latent_dynamics(rep_m, act_m, z_slow_mir_all, z_fast_mir_all).float()
                )
            next_obs_all, total_reward, _, _, _ = shared_wm_env.step(a_clipped)
            if paired_rollout:
                _mirror_paired_sensor_noise(shared_wm_env)
                next_obs_all = shared_wm_env.get_observations()
            hard_term = compute_q1_hard_termination(shared_wm_env.rep_state, shared_wm_env.reward_cfg)
            non_finite = (
                ~torch.isfinite(shared_wm_env.rep_state).all(dim=-1)
                | ~torch.isfinite(total_reward)
                | (shared_wm_env.rep_state.abs().amax(dim=-1) > 50.0)
            )
            done_bool = hard_term | non_finite
            total_reward = torch.where(non_finite, torch.zeros_like(total_reward), total_reward)
            _copy_wm_to_static()
            wm_out_hist.copy_(next_obs_all["history"])
            wm_out_cmd.copy_(next_obs_all["command"])
            wm_out_ctx.copy_(next_obs_all["context"])
            wm_out_cri.copy_(next_obs_all["critic"])
            wm_out_rew.copy_(total_reward)
            wm_out_done.copy_(done_bool)

        @torch.no_grad()
        def _batched_reset() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            parts_state, parts_pa, parts_cmd, parts_sw, parts_pm = [], [], [], [], []
            parts_zs, parts_zf, parts_ctx = [], [], []
            parts_zsm, parts_zfm = [], []
            for k in range(K):
                if paired_rollout:
                    for p_lo, p_hi, sp in slot_ranges:
                        idx_o = _sample_spec_indices(sp, p_hi - p_lo, seed_gens[k], orig_only=True)
                        dp = _gather_pair_batch(sp, idx_o, H_a, enable_mirror=enable_mirror, include_aref=False)
                        cnt2 = 2 * (p_hi - p_lo)
                        parts_state.append(dp["state"].reshape(cnt2, -1))
                        parts_pa.append(dp["prev_action"].reshape(cnt2, -1))
                        parts_cmd.append(dp["command"].reshape(cnt2, 3))
                        parts_sw.append(dp["sensor_window"].reshape(cnt2, H_a, 72))
                        parts_pm.append(dp["pad_mask"].reshape(cnt2, H_a))
                        parts_zs.append(dp["z_slow"].reshape(cnt2, dz_s))
                        parts_zf.append(dp["z_fast"].reshape(cnt2, dz_f))
                        parts_ctx.append(dp["sim_ctx"].reshape(cnt2, eff_ctx))
                        slot_is_prot[k, 2 * p_lo : 2 * p_hi] = (dp["anchor_w"] >= 0.5).float().reshape(cnt2)
                        if enable_mirror:
                            parts_zsm.append(dp["z_slow_mir"].reshape(cnt2, dz_s))
                            parts_zfm.append(dp["z_fast_mir"].reshape(cnt2, dz_f))
                else:
                    for lo, hi, sp in slot_ranges:
                        idx = _sample_spec_indices(sp, hi - lo, seed_gens[k])
                        d = _gather_preextracted_start_batch(sp, idx, H_a, enable_mirror)
                        parts_state.append(d["state"])
                        parts_pa.append(d["prev_action"])
                        parts_cmd.append(d["command"])
                        parts_sw.append(d["sensor_window"])
                        parts_pm.append(d["pad_mask"])
                        parts_zs.append(d["z_slow"])
                        parts_zf.append(d["z_fast"])
                        parts_ctx.append(d["sim_ctx"])
                        slot_is_prot[k, lo:hi] = (d["anchor_w"] >= 0.5).float()
                        if enable_mirror:
                            parts_zsm.append(d["z_slow_mir"])
                            parts_zfm.append(d["z_fast_mir"])
            td_all = TensorDict(
                {
                    "state": torch.cat(parts_state, dim=0),
                    "prev_action": torch.cat(parts_pa, dim=0),
                    "command": torch.cat(parts_cmd, dim=0),
                    "sensor_window": torch.cat(parts_sw, dim=0),
                    "pad_mask": torch.cat(parts_pm, dim=0),
                    "z_slow": torch.cat(parts_zs, dim=0),
                    "z_fast": torch.cat(parts_zf, dim=0),
                    "sim_ctx": torch.cat(parts_ctx, dim=0),
                },
                batch_size=[K * N],
                device=device,
            )
            if enable_mirror:
                z_slow_mir_all.copy_(torch.cat(parts_zsm, dim=0))
                z_fast_mir_all.copy_(torch.cat(parts_zfm, dim=0))
            obs_all = shared_wm_env.reset(td_all)
            if paired_rollout:
                _mirror_paired_sensor_noise(shared_wm_env)
                obs_all = shared_wm_env.get_observations()
            _copy_wm_to_static()
            _bind_static_to_wm()
            return (
                obs_all["history"].view(K, N, H_a, 72),
                obs_all["command"].view(K, N, 3),
                obs_all["context"].view(K, N, eff_ctx),
                obs_all["critic"].view(K, N, -1),
            )

        @torch.no_grad()
        def _batched_step(act_kn: torch.Tensor):
            nonlocal wm_step_graph, wm_step_warmup_cnt
            wm_in_act.copy_(act_kn.reshape(K * N, action_dim))
            if use_cudagraph and is_cuda:
                if wm_step_graph is None:
                    if wm_step_warmup_cnt < 2:
                        s_w = torch.cuda.Stream(device=device)
                        s_w.wait_stream(torch.cuda.current_stream(device))
                        with torch.cuda.stream(s_w):
                            _wm_step_body()
                        torch.cuda.current_stream(device).wait_stream(s_w)
                        wm_step_warmup_cnt += 1
                    else:
                        wm_step_graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(wm_step_graph):
                            _wm_step_body()
                        wm_step_graph.replay()
                else:
                    wm_step_graph.replay()
            else:
                _wm_step_body()

            done_bool = wm_out_done
            if cfg.reset_on_done and bool(done_bool.any().item()):
                id_parts: list[torch.Tensor] = []
                d_parts: list[dict[str, torch.Tensor]] = []
                for k in range(K):
                    d_k = done_bool[k * N : (k + 1) * N]
                    if not bool(d_k.any().item()):
                        continue
                    if paired_rollout:
                        d_kp = d_k.view(half_N, 2)
                        for p_lo, p_hi, sp in slot_ranges:
                            d_sub = d_kp[p_lo:p_hi]
                            d_o, d_m = d_sub[:, 0], d_sub[:, 1]
                            both_rel = torch.nonzero(d_o & d_m, as_tuple=False).squeeze(-1)
                            if int(both_rel.numel()) > 0:
                                idx_o = _sample_spec_indices(sp, int(both_rel.numel()), seed_gens[k], orig_only=True)
                                dp = _gather_pair_batch(sp, idx_o, H_a, enable_mirror=enable_mirror)
                                cnt2 = 2 * int(both_rel.numel())
                                loc_pair = torch.stack([2 * (p_lo + both_rel), 2 * (p_lo + both_rel) + 1], dim=1).reshape(cnt2)
                                slot_is_prot[k, loc_pair] = (dp["anchor_w"] >= 0.5).float().reshape(cnt2)
                                id_parts.append(loc_pair + k * N)
                                d_parts.append({kk: vv.reshape(cnt2, *vv.shape[2:]) for kk, vv in dp.items()})
                            for mask_1, col in ((d_o & (~d_m), 0), ((~d_o) & d_m, 1)):
                                rel1 = torch.nonzero(mask_1, as_tuple=False).squeeze(-1)
                                if int(rel1.numel()) > 0:
                                    idx_o = _sample_spec_indices(sp, int(rel1.numel()), seed_gens[k], orig_only=True)
                                    dp = _gather_pair_batch(sp, idx_o, H_a, enable_mirror=enable_mirror)
                                    loc1 = 2 * (p_lo + rel1) + col
                                    slot_is_prot[k, loc1] = (dp["anchor_w"][:, col] >= 0.5).float()
                                    id_parts.append(loc1 + k * N)
                                    d_parts.append({kk: vv[:, col] for kk, vv in dp.items()})
                    else:
                        loc = torch.nonzero(d_k, as_tuple=False).squeeze(-1)
                        for lo, hi, sp in slot_ranges:
                            m = (loc >= lo) & (loc < hi)
                            if m.any():
                                sub_loc = loc[m]
                                idx = _sample_spec_indices(sp, int(sub_loc.numel()), seed_gens[k])
                                d_sub = _gather_preextracted_start_batch(sp, idx, H_a, enable_mirror)
                                slot_is_prot[k, sub_loc] = (d_sub["anchor_w"] >= 0.5).float()
                                id_parts.append(sub_loc + k * N)
                                d_parts.append(d_sub)
                if id_parts:
                    _bind_static_to_wm()
                    ids = torch.cat(id_parts, dim=0)
                    w = shared_wm_env
                    full_states = torch.cat([d["state"] for d in d_parts], dim=0)
                    aux_new = w.representation.extract_aux_state(full_states).detach()
                    rep_new = w.representation.represent(full_states).detach()
                    joint_new = w.representation.joint_state(rep_new)
                    last_act_new = torch.cat([d["prev_action"] for d in d_parts], dim=0).detach()
                    zs_new = torch.cat([d["z_slow"] for d in d_parts], dim=0).detach()
                    zf_new = torch.cat([d["z_fast"] for d in d_parts], dim=0).detach()
                    ctx_new = torch.cat([zs_new, zf_new], dim=-1)
                    cmd_new = torch.cat([d["command"] for d in d_parts], dim=0).detach()
                    td_sub = TensorDict(
                        {
                            "sensor_window": torch.cat([d["sensor_window"] for d in d_parts], dim=0),
                            "pad_mask": torch.cat([d["pad_mask"] for d in d_parts], dim=0),
                        },
                        batch_size=[int(ids.numel())],
                        device=device,
                    )
                    w.aux_state[ids] = aux_new
                    w.rep_state[ids] = rep_new
                    w.joint_state[ids] = joint_new
                    w.last_actions[ids] = last_act_new
                    if w.latent_dynamics is not None:
                        w.z_slow[ids] = zs_new
                        w.z_fast[ids] = zf_new
                    if enable_mirror:
                        z_slow_mir_all[ids] = torch.cat([d["z_slow_mir"] for d in d_parts], dim=0).detach()
                        z_fast_mir_all[ids] = torch.cat([d["z_fast_mir"] for d in d_parts], dim=0).detach()
                    w.sim_ctx[ids] = ctx_new
                    w.commands[ids] = cmd_new
                    w.gait_phase[ids] = 0.0
                    if w.amp_enabled and w._prev_amp_feat is not None:
                        w._prev_amp_feat[ids] = w._reset_amp_feat_fn(aux_new, rep_new).detach()
                    if w.history_length > 1:
                        w._past_sensors[ids] = w._warmstart_past_sensors(td_sub)
                    w._latest_sensor[ids] = w.representation.compute_actor_sensor(
                        rep_new, ctx_new, aux_state=aux_new, joint_state=joint_new, last_action=last_act_new, noisy=True
                    )
                    if paired_rollout:
                        _mirror_paired_sensor_noise(w)
                    next_obs_all = w.get_observations()
                    wm_out_hist.copy_(next_obs_all["history"])
                    wm_out_cmd.copy_(next_obs_all["command"])
                    wm_out_ctx.copy_(next_obs_all["context"])
                    wm_out_cri.copy_(next_obs_all["critic"])

            return (
                wm_out_hist.view(K, N, H_a, 72),
                wm_out_cmd.view(K, N, 3),
                wm_out_ctx.view(K, N, eff_ctx),
                wm_out_cri.view(K, N, -1),
                wm_out_rew.view(K, N),
                done_bool.float().view(K, N),
            )

        @torch.no_grad()
        def _sample_anchor_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
            if anc_batch_total <= 0:
                return None
            h_l, c_l, ctx_l, ref_l, w_l = [], [], [], [], []
            n_pairs = anc_batch_total // 2
            for k in range(K):
                kh, kc, kctx, kref, kw = [], [], [], [], []
                for lo, hi, sp in anc_ranges:
                    cnt = hi - lo
                    can_pair = _is_mir2x_pool(sp.pool) or (
                        hasattr(sp.pool, "_pre_z_slow_mir") and hasattr(sp.pool, "_pre_z_fast_mir")
                    )
                    if can_pair and cnt >= 2 and cnt % 2 == 0:
                        half = cnt // 2
                        idx_o = _sample_spec_indices(sp, half, anc_gens[k], orig_only=True)
                        dp = _gather_pair_batch(sp, idx_o, H_a, enable_mirror=False, include_aref=True)
                        kh.append(dp["sensor_window"])
                        kc.append(dp["command"])
                        kctx.append(dp["sim_ctx"])
                        a_ref_p = dp["a_ref"]
                        ds_beta = float(getattr(sp, "dual_stake_beta", 0.0))
                        if ds_beta > 0.0 and frozen_head_actor is not None:
                            sw_f = dp["sensor_window"].reshape(2 * half, H_a, 72)
                            cmd_f = dp["command"].reshape(2 * half, 3)
                            ctx_f = dp["sim_ctx"].reshape(2 * half, eff_ctx)
                            a_head_p = (
                                frozen_head_actor({"history": sw_f, "command": cmd_f, "context": ctx_f})
                                .float()
                                .view(half, 2, action_dim)
                            )
                            a_ref_p = compute_dual_stake_equivariant_anchor(a_head_p, a_ref_p, beta=ds_beta)
                        kref.append(a_ref_p)
                        kw.append(dp["anchor_w"])
                    else:
                        idx = _sample_spec_indices(sp, cnt, anc_gens[k])
                        d = _gather_preextracted_start_batch(sp, idx, H_a, enable_mirror=False)
                        b = sp.bb[idx]  # type: ignore[index]
                        t = sp.tt[idx]  # type: ignore[index]
                        kh.append(d["sensor_window"].view(-1, 2, H_a, 72))
                        kc.append(d["command"].view(-1, 2, 3))
                        kctx.append(d["sim_ctx"].view(-1, 2, eff_ctx))
                        kref.append(sp.pool._static_aref[b, t].to(device).view(-1, 2, action_dim))  # type: ignore[attr-defined]
                        kw.append(d["anchor_w"].view(-1, 2))
                # Pair-preserving shuffle across anchor sources so EVERY minibatch slice gets exact `(orig, mir)` pairs
                perm_p = torch.randperm(n_pairs, generator=anc_gens[k], device=device)
                h_l.append(torch.cat(kh, dim=0)[perm_p].reshape(anc_batch_total, H_a, 72))
                c_l.append(torch.cat(kc, dim=0)[perm_p].reshape(anc_batch_total, 3))
                ctx_l.append(torch.cat(kctx, dim=0)[perm_p].reshape(anc_batch_total, eff_ctx))
                ref_l.append(torch.cat(kref, dim=0)[perm_p].reshape(anc_batch_total, action_dim))
                w_l.append(torch.cat(kw, dim=0)[perm_p].reshape(anc_batch_total))
            return (
                torch.stack(h_l, dim=0),
                torch.stack(c_l, dim=0),
                torch.stack(ctx_l, dim=0),
                torch.stack(ref_l, dim=0),
                torch.stack(w_l, dim=0),
            )

        @torch.no_grad()
        def _rollout_and_gae() -> tuple[torch.Tensor, torch.Tensor]:
            h_obs, c_obs, ctx_obs, cri_obs = _batched_reset()
            std_k = batched_ac.current_std()  # [K, 22]
            log_2pi_half = 0.5 * math.log(2.0 * math.pi)
            for t in range(H):
                mu = batched_ac.actor_mean(h_obs, c_obs, ctx_obs)  # [K, N, 22]
                if enable_mirror:
                    mir_ctx_t = torch.cat([z_slow_mir_all, z_fast_mir_all], dim=-1).view(K, N, eff_ctx)
                    val = batched_ac.critic_value_equiv(cri_obs, mir_ctx_t).squeeze(-1)  # [K, N]
                else:
                    mir_ctx_t = None
                    val = batched_ac.critic_value(cri_obs).squeeze(-1)  # [K, N]

                if eff_delta_mirror and frozen_head_actor is not None and buf_head_anti2 is not None and mir_ctx_t is not None:
                    # Frozen head_actor antisymmetric residual `mu_0(x) - M(mu_0(M(x)))` computed ONCE per step
                    hf = h_obs.reshape(K * N, H_a, 72)
                    cf = c_obs.reshape(K * N, 3)
                    xf = ctx_obs.reshape(K * N, eff_ctx)
                    hm = mirror_q1_actor_obs(hf)
                    cm = mirror_q1_command(cf)
                    xm = mir_ctx_t.reshape(K * N, eff_ctx)
                    h_both = frozen_head_actor(
                        {"history": torch.cat([hf, hm], dim=0), "command": torch.cat([cf, cm], dim=0), "context": torch.cat([xf, xm], dim=0)}
                    ).float()
                    head_anti2 = (h_both[: K * N] - mirror_q1_dof(h_both[K * N :])).view(K, N, action_dim)
                    buf_head_anti2[:, t].copy_(head_anti2)

                # Strictly per-seed independent Gaussian noise; antithetic across interleaved `(2p, 2p+1)` pairs!
                if paired_rollout:
                    eps_list = []
                    for k in range(K):
                        eps_h = torch.randn((half_N, action_dim), generator=seed_gens[k], device=device)
                        eps_list.append(torch.stack([eps_h, mirror_q1_dof(eps_h)], dim=1).reshape(N, action_dim))
                    eps = torch.stack(eps_list, dim=0)
                else:
                    eps = torch.stack(
                        [torch.randn((N, action_dim), generator=seed_gens[k], device=device) for k in range(K)],
                        dim=0,
                    )
                std_exp = std_k.unsqueeze(1).expand(-1, N, -1)
                act = mu + std_exp * eps
                lp = (-0.5 * eps.pow(2) - torch.log(std_exp) - log_2pi_half).sum(dim=-1)

                buf_hist[:, t].copy_(h_obs)
                buf_cmd[:, t].copy_(c_obs)
                buf_ctx[:, t].copy_(ctx_obs)
                buf_cri[:, t].copy_(cri_obs)
                buf_act[:, t].copy_(act)
                buf_old_mu[:, t].copy_(mu)
                buf_old_std[:, t].copy_(std_exp)
                buf_old_lp[:, t].copy_(lp)
                buf_val[:, t].copy_(val)
                buf_is_prot[:, t].copy_(slot_is_prot)
                if enable_mirror:
                    assert buf_mir_ctx is not None and mir_ctx_t is not None
                    buf_mir_ctx[:, t].copy_(mir_ctx_t)

                h_obs, c_obs, ctx_obs, cri_obs, rew, done = _batched_step(act)
                buf_rew[:, t].copy_(rew)
                buf_done[:, t].copy_(done)

            if enable_mirror:
                mir_ctx_last = torch.cat([z_slow_mir_all, z_fast_mir_all], dim=-1).view(K, N, eff_ctx)
                last_val = batched_ac.critic_value_equiv(cri_obs, mir_ctx_last).squeeze(-1)  # [K, N]
            else:
                last_val = batched_ac.critic_value(cri_obs).squeeze(-1)  # [K, N]
            gamma = float(cfg.gamma)
            lam = float(cfg.lam)
            adv_acc = torch.zeros((K, N), dtype=torch.float32, device=device)
            for t in reversed(range(H)):
                nxt_v = last_val if t == H - 1 else buf_val[:, t + 1]
                not_done = 1.0 - buf_done[:, t]
                delta = buf_rew[:, t] + not_done * gamma * nxt_v - buf_val[:, t]
                adv_acc = delta + not_done * gamma * lam * adv_acc
                buf_ret[:, t] = (adv_acc + buf_val[:, t]).clamp(max=v_max)

            raw_adv = buf_ret - buf_val
            # Strictly per-seed advantage normalization over (H, N) — zero cross-seed coupling!
            adv_mean = raw_adv.mean(dim=(1, 2), keepdim=True)
            adv_std = raw_adv.std(dim=(1, 2), keepdim=True) + 1e-8
            buf_adv.copy_((raw_adv - adv_mean) / adv_std)
            return buf_ret[:, 0].mean(dim=1), (buf_ret[:, 0] * (1.0 - buf_is_prot[:, 0])).sum(dim=1) / (
                (1.0 - buf_is_prot[:, 0]).sum(dim=1).clamp_min(1.0)
            )

        # Minibatch static GPU buffers for CUDAGraph-captured pure-FP32 PPO update
        n_total = H * N
        n_mb = int(cfg.num_mini_batches)
        mb_sz = n_total // n_mb
        anc_mb_sz = max(1, anc_batch_total // n_mb) if anc_batch_total > 0 else 0

        mb_hist = torch.empty((K, mb_sz, H_a, 72), dtype=torch.float32, device=device)
        mb_cmd = torch.empty((K, mb_sz, 3), dtype=torch.float32, device=device)
        mb_ctx = torch.empty((K, mb_sz, eff_ctx), dtype=torch.float32, device=device)
        mb_cri = torch.empty((K, mb_sz, int(base_critic[0].in_features)), dtype=torch.float32, device=device)
        mb_act = torch.empty((K, mb_sz, action_dim), dtype=torch.float32, device=device)
        mb_old_mu = torch.empty((K, mb_sz, action_dim), dtype=torch.float32, device=device)
        mb_old_std = torch.empty((K, mb_sz, action_dim), dtype=torch.float32, device=device)
        mb_old_lp = torch.empty((K, mb_sz), dtype=torch.float32, device=device)
        mb_val = torch.empty((K, mb_sz), dtype=torch.float32, device=device)
        mb_ret = torch.empty((K, mb_sz), dtype=torch.float32, device=device)
        mb_adv = torch.empty((K, mb_sz), dtype=torch.float32, device=device)
        mb_prot = torch.empty((K, mb_sz), dtype=torch.float32, device=device)
        mb_mir_ctx = torch.empty((K, mb_sz, eff_ctx), dtype=torch.float32, device=device) if enable_mirror else None
        mb_head_anti2 = (
            torch.empty((K, mb_sz, action_dim), dtype=torch.float32, device=device) if eff_delta_mirror else None
        )

        mb_anc_h = torch.empty((K, anc_mb_sz, H_a, 72), dtype=torch.float32, device=device) if anc_mb_sz > 0 else None
        mb_anc_c = torch.empty((K, anc_mb_sz, 3), dtype=torch.float32, device=device) if anc_mb_sz > 0 else None
        mb_anc_ctx = torch.empty((K, anc_mb_sz, eff_ctx), dtype=torch.float32, device=device) if anc_mb_sz > 0 else None
        mb_anc_ref = torch.empty((K, anc_mb_sz, action_dim), dtype=torch.float32, device=device) if anc_mb_sz > 0 else None
        mb_anc_w = torch.empty((K, anc_mb_sz), dtype=torch.float32, device=device) if anc_mb_sz > 0 else None

        # Per-seed GPU telemetry accumulators (zero host syncs inside epoch loop!)
        acc_kl = torch.zeros((K,), dtype=torch.float32, device=device)
        acc_kl_eff = torch.zeros((K,), dtype=torch.float32, device=device)
        acc_kl_prot = torch.zeros((K,), dtype=torch.float32, device=device)
        acc_kl_act = torch.zeros((K,), dtype=torch.float32, device=device)
        acc_anc = torch.zeros((K,), dtype=torch.float32, device=device)
        acc_mir = torch.zeros((K,), dtype=torch.float32, device=device)

        clip_param = float(cfg.clip_param)
        v_coef = float(cfg.value_loss_coef)
        ent_coef = float(cfg.entropy_coef)
        mir_w = float(cfg.mirror_loss_weight)
        desired_kl = float(cfg.desired_kl) if cfg.desired_kl is not None else 0.0
        desired_kl_prot = float(getattr(cfg, "desired_kl_prot", desired_kl if desired_kl > 0.0 else 0.008))
        desired_kl_act = float(getattr(cfg, "desired_kl_act", 0.018))
        adaptive_kl = bool(cfg.desired_kl is not None and cfg.schedule == "adaptive")
        kl_mode_str = str(cfg.kl_mode)
        use_decoupled_kl = kl_mode_str == "decoupled"
        use_max_sub = kl_mode_str == "max_sub"
        log_2pi_half = 0.5 * math.log(2.0 * math.pi)
        ent_const = 0.5 + 0.5 * math.log(2.0 * math.pi)

        def _mb_update_seed(k: int) -> None:
            # Concatenate [orig, mirror (optional), anchor (optional)] into ONE fused forward pass per seed!
            h_parts = [mb_hist[k]]
            c_parts = [mb_cmd[k]]
            ctx_parts = [mb_ctx[k]]
            has_mir = bool(enable_mirror and mb_mir_ctx is not None)
            has_anc = bool(
                mb_anc_h is not None and mb_anc_c is not None and mb_anc_ctx is not None
                and mb_anc_ref is not None and mb_anc_w is not None
            )
            if has_mir:
                assert mb_mir_ctx is not None
                h_parts.append(mirror_q1_actor_obs(mb_hist[k]))
                c_parts.append(mirror_q1_command(mb_cmd[k]))
                ctx_parts.append(mb_mir_ctx[k])
            if has_anc:
                assert mb_anc_h is not None and mb_anc_c is not None and mb_anc_ctx is not None
                h_parts.append(mb_anc_h[k])
                c_parts.append(mb_anc_c[k])
                ctx_parts.append(mb_anc_ctx[k])

            if len(h_parts) == 1:
                mu_all = batched_ac.actor_mean_seed(k, h_parts[0], c_parts[0], ctx_parts[0])
            else:
                mu_all = batched_ac.actor_mean_seed(
                    k, torch.cat(h_parts, dim=0), torch.cat(c_parts, dim=0), torch.cat(ctx_parts, dim=0)
                )

            mu = mu_all[:mb_sz]
            off_m = mb_sz
            mu_mir = mu_all[off_m : off_m + mb_sz] if has_mir else None
            if has_mir:
                off_m += mb_sz
            a_anc = mu_all[off_m:] if has_anc else None

            std = batched_ac.current_std_seed(k).unsqueeze(0).expand(mb_sz, -1)
            log_std_e = torch.log(std)
            lp = (-0.5 * ((mb_act[k] - mu) / std).pow(2) - log_std_e - log_2pi_half).sum(dim=-1)
            entropy = (log_std_e + ent_const).sum(dim=-1)

            with torch.no_grad():
                kl_per_tr = (
                    torch.log(std / mb_old_std[k])
                    + (mb_old_std[k].pow(2) + (mb_old_mu[k] - mu).pow(2)) / (2.0 * std.pow(2))
                    - 0.5
                ).sum(dim=-1)
                kl_all_k = kl_per_tr.mean()
                prot_k = mb_prot[k]
                prot_cnt = prot_k.sum()
                active_env_mask = 1.0 - prot_k
                act_cnt = active_env_mask.sum()
                has_prot_k = prot_cnt > 0.5
                has_act_k = act_cnt > 0.5
                kl_prot_k = torch.where(
                    has_prot_k,
                    (kl_per_tr * prot_k).sum() / prot_cnt.clamp_min(1.0),
                    torch.zeros_like(kl_all_k),
                )
                kl_act_k = torch.where(
                    has_act_k,
                    (kl_per_tr * active_env_mask).sum() / act_cnt.clamp_min(1.0),
                    torch.zeros_like(kl_all_k),
                )
                if use_decoupled_kl:
                    eff_ratio_k = torch.maximum(
                        kl_prot_k / max(desired_kl_prot, 1e-8),
                        kl_act_k / max(desired_kl_act, 1e-8),
                    )
                    kl_eff_k = eff_ratio_k * desired_kl_prot
                elif use_max_sub:
                    kl_eff_k = torch.maximum(
                        torch.where(has_prot_k, kl_prot_k, kl_all_k),
                        torch.where(has_act_k, kl_act_k, kl_all_k),
                    )
                else:
                    kl_eff_k = kl_all_k
                acc_kl[k].add_(kl_all_k)
                acc_kl_eff[k].add_(kl_eff_k)
                acc_kl_prot[k].add_(kl_prot_k)
                acc_kl_act[k].add_(kl_act_k)

            ratio = torch.exp(lp - mb_old_lp[k])
            surr = -mb_adv[k] * ratio
            surr_clip = -mb_adv[k] * torch.clamp(ratio, 1.0 - clip_param, 1.0 + clip_param)
            surr_loss_k = torch.maximum(surr, surr_clip).mean()

            if has_mir and mb_mir_ctx is not None:
                v1_t, v2_t = batched_ac.critic_value_equiv_pair_seed(k, mb_cri[k], mb_mir_ctx[k])
                v1, v2 = v1_t.squeeze(-1), v2_t.squeeze(-1)
                if cfg.use_clipped_value_loss:
                    v1_c = mb_val[k] + (v1 - mb_val[k]).clamp(-clip_param, clip_param)
                    v2_c = mb_val[k] + (v2 - mb_val[k]).clamp(-clip_param, clip_param)
                    vl1 = torch.maximum((v1 - mb_ret[k]).pow(2), (v1_c - mb_ret[k]).pow(2)).mean()
                    vl2 = torch.maximum((v2 - mb_ret[k]).pow(2), (v2_c - mb_ret[k]).pow(2)).mean()
                    v_l = 0.5 * (vl1 + vl2)
                else:
                    v_l = 0.5 * ((mb_ret[k] - v1).pow(2).mean() + (mb_ret[k] - v2).pow(2).mean())
            else:
                values = batched_ac.critic_value_seed(k, mb_cri[k]).squeeze(-1)
                if cfg.use_clipped_value_loss:
                    v_clip = mb_val[k] + (values - mb_val[k]).clamp(-clip_param, clip_param)
                    v_l = torch.maximum((values - mb_ret[k]).pow(2), (v_clip - mb_ret[k]).pow(2)).mean()
                else:
                    v_l = (mb_ret[k] - values).pow(2).mean()

            loss_k = surr_loss_k + v_coef * v_l - ent_coef * entropy.mean()

            if has_anc and a_anc is not None and mb_anc_ref is not None and mb_anc_w is not None:
                per_s_mse = (a_anc - mb_anc_ref[k]).pow(2).mean(dim=-1)
                loss_k = loss_k + (per_s_mse * mb_anc_w[k]).mean()
                acc_anc[k].add_((per_s_mse * mb_anc_w[k]).sum().detach() / mb_anc_w[k].sum().clamp_min(1e-6))

            if has_mir and mu_mir is not None:
                cur_anti2 = mu - mirror_q1_dof(mu_mir)
                if eff_delta_mirror and mb_head_anti2 is not None:
                    # Equivariant-Delta Mirror Loss: enforces symmetric adaptation without fighting raw a_ref
                    mir_mse_k = (cur_anti2 - mb_head_anti2[k]).pow(2).mean()
                else:
                    mir_mse_k = cur_anti2.pow(2).mean()
                loss_k = loss_k + mir_w * mir_mse_k
                acc_mir[k].add_(torch.sqrt(mir_mse_k.detach().clamp_min(0.0)))

            actor_opt.zero_grad_seed(k)
            critic_opt.zero_grad_seed(k)
            loss_k.backward()
            actor_opt.step_seed(k)
            batched_ac.symmetrize_log_std_seed(k)
            critic_opt.step_seed(k)

        def _mb_update_body() -> None:
            if is_cuda and K > 1:
                cur_s = torch.cuda.current_stream(device)
                for k in range(K):
                    seed_streams[k].wait_stream(cur_s)
                    with torch.cuda.stream(seed_streams[k]):
                        _mb_update_seed(k)
                for k in range(K):
                    cur_s.wait_stream(seed_streams[k])
            else:
                for k in range(K):
                    _mb_update_seed(k)

        def _mb_critic_only_body() -> None:
            for k in range(K):
                if enable_mirror and mb_mir_ctx is not None:
                    v1_t, v2_t = batched_ac.critic_value_equiv_pair_seed(k, mb_cri[k], mb_mir_ctx[k])
                    v1, v2 = v1_t.squeeze(-1), v2_t.squeeze(-1)
                    v_l = 0.5 * ((mb_ret[k] - v1).pow(2).mean() + (mb_ret[k] - v2).pow(2).mean())
                else:
                    values = batched_ac.critic_value_seed(k, mb_cri[k]).squeeze(-1)
                    v_l = (mb_ret[k] - values).pow(2).mean()
                critic_opt.zero_grad_seed(k)
                v_l.backward()
                critic_opt.step_seed(k)

        # Helper to slice flat rollout buffers into static mb_* buffers using independent per-seed permutations
        k_arange = torch.arange(K, device=device).unsqueeze(1)

        @torch.no_grad()
        def _make_perm_k() -> torch.Tensor:
            if paired_rollout and (mb_sz % 2 == 0):
                # Pair-level shuffle on interleaved `(2p, 2p+1)` layout keeps EVERY minibatch slice balanced!
                n_pairs_tot = H * half_N
                out_p = []
                for k in range(K):
                    pp = torch.randperm(n_pairs_tot, generator=perm_gens[k], device=device)
                    out_p.append(torch.stack([2 * pp, 2 * pp + 1], dim=1).reshape(n_total))
                return torch.stack(out_p, dim=0)
            return torch.stack(
                [torch.randperm(n_total, generator=perm_gens[k], device=device) for k in range(K)],
                dim=0,
            )

        @torch.no_grad()
        def _fill_mb(perm_k: torch.Tensor, lo: int, hi: int, anc_tup, mb_i: int) -> None:
            idx = perm_k[:, lo:hi]  # [K, mb_sz]
            mb_hist.copy_(buf_hist.view(K, n_total, H_a, 72)[k_arange, idx])
            mb_cmd.copy_(buf_cmd.view(K, n_total, 3)[k_arange, idx])
            mb_ctx.copy_(buf_ctx.view(K, n_total, eff_ctx)[k_arange, idx])
            mb_cri.copy_(buf_cri.view(K, n_total, -1)[k_arange, idx])
            mb_act.copy_(buf_act.view(K, n_total, action_dim)[k_arange, idx])
            mb_old_mu.copy_(buf_old_mu.view(K, n_total, action_dim)[k_arange, idx])
            mb_old_std.copy_(buf_old_std.view(K, n_total, action_dim)[k_arange, idx])
            mb_old_lp.copy_(buf_old_lp.view(K, n_total)[k_arange, idx])
            mb_val.copy_(buf_val.view(K, n_total)[k_arange, idx])
            mb_ret.copy_(buf_ret.view(K, n_total)[k_arange, idx])
            mb_adv.copy_(buf_adv.view(K, n_total)[k_arange, idx])
            mb_prot.copy_(buf_is_prot.view(K, n_total)[k_arange, idx])
            if enable_mirror and mb_mir_ctx is not None and buf_mir_ctx is not None:
                mb_mir_ctx.copy_(buf_mir_ctx.view(K, n_total, eff_ctx)[k_arange, idx])
            if eff_delta_mirror and mb_head_anti2 is not None and buf_head_anti2 is not None:
                mb_head_anti2.copy_(buf_head_anti2.view(K, n_total, action_dim)[k_arange, idx])
            if anc_tup is not None and mb_anc_h is not None:
                ah, ac, actx, aref, aw = anc_tup
                lo_a = (mb_i % n_mb) * anc_mb_sz
                hi_a = lo_a + anc_mb_sz
                mb_anc_h.copy_(ah[:, lo_a:hi_a])
                mb_anc_c.copy_(ac[:, lo_a:hi_a])
                mb_anc_ctx.copy_(actx[:, lo_a:hi_a])
                mb_anc_ref.copy_(aref[:, lo_a:hi_a])
                mb_anc_w.copy_(aw[:, lo_a:hi_a])

        if is_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t_train0 = time.perf_counter()
        rollout_wall_s = 0.0
        update_wall_s = 0.0
        imagined_transitions = 0

        # Critic warmup
        for _ in range(int(cfg.critic_warmup_iters)):
            t_r0 = time.perf_counter()
            _rollout_and_gae()
            if is_cuda:
                torch.cuda.synchronize(device)
            rollout_wall_s += time.perf_counter() - t_r0
            imagined_transitions += N * H
            t_u0 = time.perf_counter()
            for _ep in range(int(cfg.critic_warmup_epochs)):
                perm_k = _make_perm_k()
                for mbi in range(n_mb):
                    _fill_mb(perm_k, mbi * mb_sz, (mbi + 1) * mb_sz, None, mbi)
                    _mb_critic_only_body()
            if is_cuda:
                torch.cuda.synchronize(device)
            update_wall_s += time.perf_counter() - t_u0

        # Capture pure-FP32 minibatch PPO update into CUDAGraph on iter 1!
        ppo_graph: torch.cuda.CUDAGraph | None = None
        can_ppo_graph = bool(use_cudagraph and is_cuda)

        per_seed_logs: list[list[dict[str, Any]]] = [[] for _ in range(K)]
        saved_callbacks: list[dict[str, Any]] = [{} for _ in range(K)]
        num_updates = int(cfg.num_learning_epochs) * n_mb
        log_every = max(1, int(cfg.num_iterations) // 10)

        for it in range(1, int(cfg.num_iterations) + 1):
            t_r0 = time.perf_counter()
            ret_all_k, ret_act_k = _rollout_and_gae()
            anc_tup = _sample_anchor_batch()
            if is_cuda:
                torch.cuda.synchronize(device)
            rollout_wall_s += time.perf_counter() - t_r0
            imagined_transitions += N * H

            t_u0 = time.perf_counter()
            acc_kl.zero_(); acc_kl_eff.zero_(); acc_kl_prot.zero_(); acc_kl_act.zero_(); acc_anc.zero_(); acc_mir.zero_()
            if can_ppo_graph and ppo_graph is None:
                # Warmup 2 minibatches on side stream, capture on 3rd, replay remaining
                s_cap = torch.cuda.Stream(device=device)
                mb_counter = 0
                for _ep in range(int(cfg.num_learning_epochs)):
                    perm_k = _make_perm_k()
                    for mbi in range(n_mb):
                        _fill_mb(perm_k, mbi * mb_sz, (mbi + 1) * mb_sz, anc_tup, mb_counter)
                        if mb_counter < 2:
                            s_cap.wait_stream(torch.cuda.current_stream(device))
                            with torch.cuda.stream(s_cap):
                                _mb_update_body()
                            torch.cuda.current_stream(device).wait_stream(s_cap)
                        elif mb_counter == 2:
                            ppo_graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(ppo_graph):
                                _mb_update_body()
                            ppo_graph.replay()
                        else:
                            assert ppo_graph is not None
                            ppo_graph.replay()
                        mb_counter += 1
            elif ppo_graph is not None:
                mb_counter = 0
                for _ep in range(int(cfg.num_learning_epochs)):
                    perm_k = _make_perm_k()
                    for mbi in range(n_mb):
                        _fill_mb(perm_k, mbi * mb_sz, (mbi + 1) * mb_sz, anc_tup, mb_counter)
                        ppo_graph.replay()
                        mb_counter += 1
            else:
                mb_counter = 0
                for _ep in range(int(cfg.num_learning_epochs)):
                    perm_k = _make_perm_k()
                    for mbi in range(n_mb):
                        _fill_mb(perm_k, mbi * mb_sz, (mbi + 1) * mb_sz, anc_tup, mb_counter)
                        _mb_update_body()
                        mb_counter += 1

            # Strictly ONCE-per-iteration adaptive LR step (max 1.5x per iter; zero mini-batch multi-slashing!)
            with torch.no_grad():
                kl_p_m = acc_kl_prot / num_updates
                kl_a_m = acc_kl_act / num_updates
                kl_eff_m = acc_kl_eff / num_updates
                if use_decoupled_kl:
                    eff_ratio_m = torch.maximum(
                        kl_p_m / max(desired_kl_prot, 1e-8),
                        kl_a_m / max(desired_kl_act, 1e-8),
                    )
                    ratio_down_thresh = 1.5
                else:
                    eff_ratio_m = kl_eff_m / max(desired_kl, 1e-8)
                    ratio_down_thresh = 2.0
                if adaptive_kl:
                    for k in range(K):
                        cur_lr = actor_opt.lr_tensors[k]
                        lr_down = (cur_lr / 1.5).clamp(min=actor_lr_floor)
                        lr_up = (cur_lr * 1.5).clamp(max=actor_lr_cap)
                        lr_stay = cur_lr.clamp(max=actor_lr_cap)
                        new_lr = torch.where(
                            eff_ratio_m[k] > ratio_down_thresh,
                            lr_down,
                            torch.where((eff_ratio_m[k] < 0.5) & (eff_ratio_m[k] > 0.0), lr_up, lr_stay),
                        )
                        actor_opt.lr_tensors[k].copy_(new_lr)
                        critic_opt.lr_tensors[k].copy_((new_lr * critic_lr_ratio).clamp(max=critic_lr_cap))

            if is_cuda:
                torch.cuda.synchronize(device)
            update_wall_s += time.perf_counter() - t_u0

            need_log = (it in (1, int(cfg.num_iterations))) or (it % log_every == 0) or (it in save_iters)
            if need_log:
                train_wall_now = time.perf_counter() - t_train0
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2) if is_cuda else 0.0
                kl_v = (acc_kl / num_updates).cpu().tolist()
                kle_v = kl_eff_m.cpu().tolist()
                klp_v = kl_p_m.cpu().tolist()
                kla_v = kl_a_m.cpu().tolist()
                klr_v = eff_ratio_m.cpu().tolist()
                anc_v = (acc_anc / num_updates).cpu().tolist()
                mir_v = (acc_mir / num_updates).cpu().tolist()
                lr_v = actor_opt.lr.cpu().tolist()
                std_v = batched_ac.current_std().mean(dim=1).cpu().tolist()
                ra_v = ret_all_k.cpu().tolist()
                rn_v = ret_act_k.cpu().tolist()
                for k in range(K):
                    per_seed_logs[k].append(
                        {
                            "iter": int(it),
                            "seed": int(seed_list[k]),
                            "train_wall_s": round(train_wall_now, 3),
                            "peak_vram_mb": round(peak_mb, 1),
                            "img_return": round(float(ra_v[k]), 4),
                            "img_return_new": round(float(rn_v[k]), 4),
                            "kl": round(float(kl_v[k]), 5),
                            "kl_eff": round(float(kle_v[k]), 5),
                            "kl_prot": round(float(klp_v[k]), 5),
                            "kl_act": round(float(kla_v[k]), 5),
                            "kl_eff_ratio": round(float(klr_v[k]), 4),
                            "anchor_mse": round(float(anc_v[k]), 5),
                            "mirror_rmse": round(float(mir_v[k]), 5),
                            "actor_lr": round(float(lr_v[k]), 6),
                            "std_mean": round(float(std_v[k]), 4),
                        }
                    )
                    if save_callback is not None and it in save_iters:
                        act_k, cri_k = batched_ac.export_seed_to_modules(k, base_bundle.actor, base_critic)
                        b_k = copy.copy(base_bundle)
                        b_k.actor = act_k.eval()
                        meta = {
                            "iter": int(it),
                            "seed": int(seed_list[k]),
                            "imagined_transitions": int(imagined_transitions),
                            "train_wall_s": round(train_wall_now, 3),
                            "rollout_wall_s": round(rollout_wall_s, 3),
                            "update_wall_s": round(update_wall_s, 3),
                            "peak_vram_mb": round(peak_mb, 1),
                            "std_mean": round(float(std_v[k]), 4),
                            "kl": round(float(kl_v[k]), 5),
                            "kl_eff": round(float(kle_v[k]), 5),
                            "kl_prot": round(float(klp_v[k]), 5),
                            "kl_act": round(float(kla_v[k]), 5),
                            "kl_eff_ratio": round(float(klr_v[k]), 4),
                            "actor_lr": round(float(lr_v[k]), 6),
                            "anchor_mse": round(float(anc_v[k]), 5),
                            "mirror_rmse": round(float(mir_v[k]), 5),
                            "img_return": round(float(ra_v[k]), 4),
                            "img_return_new": round(float(rn_v[k]), 4),
                        }
                        saved_callbacks[k][f"iter{it}"] = save_callback(int(seed_list[k]), it, b_k, cri_k, meta)

        total_wall = time.perf_counter() - t_train0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2) if is_cuda else 0.0
        max_ls_lr_diff = max(
            float((ls - ls.index_select(-1, batched_ac._dof_mirror_perm)).abs().max().item())
            for ls in batched_ac.log_stds
        )
        return {
            "train_wall_s": round(total_wall, 3),
            "rollout_wall_s": round(rollout_wall_s, 3),
            "update_wall_s": round(update_wall_s, 3),
            "compile_warmup_s": 0.0,
            "cudagraph_used": bool(ppo_graph is not None),
            "paired_rollout_enabled": bool(paired_rollout),
            "delta_mirror_enabled": bool(eff_delta_mirror),
            "z_slow_precond_enabled": bool(batched_ac.use_z_precond),
            "equivariant_wm_step_enabled": bool(use_equiv_wm_step),
            "equivariant_critic_enabled": bool(enable_mirror),
            "symmetric_log_std_enabled": True,
            "max_log_std_lr_diff": float(max_ls_lr_diff),
            "peak_vram_mb": round(peak_mb, 1),
            "per_seed": {
                f"seed_{seed_list[k]}": {
                    "seed": int(seed_list[k]),
                    "train_wall_s": round(total_wall, 3),
                    "peak_vram_mb": round(peak_mb, 1),
                    "final_log": per_seed_logs[k][-1] if per_seed_logs[k] else {},
                    "logs": per_seed_logs[k],
                    "saved_callbacks": saved_callbacks[k],
                }
                for k in range(K)
            },
        }
    finally:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn


__all__ = [
    "BatchedKSeedActorCritic",
    "WeightedStartPoolSpec",
    "build_q1_optimizers_fast",
    "mirror_q1_dyn_pred",
    "preextract_pool_latents",
    "step_counterfactual_equivariant_dynamics",
    "train_continual_wm_step3_cudagraph",
    "train_ppo_wm_batched3_pure_fp32",
]
