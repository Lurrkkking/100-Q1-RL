"""P2: Estimated-state World Model Compatibility & Short-Budget Actor BPTT Experiment.

Uniformly initializes from trained Fleet V3 checkpoint_it10000.pt without modifying V3
architecture, reward, DR, or AMP. Compares under fixed data & update budgets:
  V3_init      : pretrained baseline (0 updates)
  A_gt         : GT 57D physical state supervision (oracle upper bound)
  B_e1_velonly : local diagnostic — GT 57D with only root_lin_vel_w replaced by E1
  B_e1_full    : end-to-end E1 estimated 57D pipeline (ZERO GT root state)
  C_e2_velonly : local diagnostic — GT 57D with only root_lin_vel_w replaced by E2
  C_e2_full    : end-to-end E2 estimated 57D pipeline (ZERO GT root state)
  D_e3_conf    : end-to-end E3 (fusion) estimated 57D pipeline + confidence weighting (ZERO GT)

Evaluates ALL WMs on the EXACT SAME Simulator GT held-out trajectories (new OOD fit + old ID
retention) at 1 / 8 / 24-step horizons. Then runs short-budget Actor BPTT updates (using estimated
start states for B/C/D and GT start states for A) and evaluates final Actors in real MuJoCo
physics strictly using Simulator GT metrics.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import tyro
from tensordict import TensorDict

from q1_supermimic.algo.q1_learners import (
    Q1ActorCriticLearner,
    Q1PolicyLearnerCfg,
    _build_q1_optimizers,
    add_encoder_sensor_noise,
)
from q1_supermimic.algo.q1_models import build_q1_critic
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.env.task_wm_env import TaskWorldModelEnv
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle
from q1_supermimic.state_estimation.data import SUB, ctrl_index, load_run
from q1_supermimic.state_estimation.e1_ekf import quat_wxyz_to_R
from q1_supermimic.state_estimation.e2_learned import build_e2_frames, episode_start_index
from q1_supermimic.state_estimation.q1_kinematics import Q1LegKinematics
from q1_supermimic.state_estimation.runners import (
    load_e2_checkpoint,
    run_e1,
    run_e2,
    run_e3_uncertainty_fusion,
)
from supermimic.utils.gencoord_helpers import compute_gencoord_state, decompose_rep_state

# Import eval_locomotion_preset from eval_fleet_v3.py for real-physics GT Actor evaluation
_spec = importlib.util.spec_from_file_location(
    "eval_fleet_v3", str(Path(__file__).resolve().parents[1] / "eval_fleet_v3.py")
)
_ev = importlib.util.module_from_spec(_spec)
sys.modules["eval_fleet_v3"] = _ev
_spec.loader.exec_module(_ev)
_ev._register_eval_ood_presets()


@dataclass
class Cli:
    data_dir: str = "env_runtime/runs/state_estimation/dataset_v1"
    e2_ckpt: str = "env_runtime/runs/state_estimation/e2/e2_tcn_w32.pt"
    v3_ckpt: str = "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/q1_fleet_v3_slowfast_10000/checkpoints/checkpoint_it10000.pt"
    out_json: str = "env_runtime/runs/state_estimation/wm_compat_results.json"
    device: str = "cuda:0"
    wm_steps: int = 400
    wm_batch: int = 256
    wm_lr: float = 1e-4
    wm_horizon: int = 8
    run_bptt: bool = True
    bptt_steps: int = 60
    bptt_batch: int = 512
    bptt_lr: float = 5e-5
    seed: int = 42


NEW_OOD_PRESETS = [
    "heldout_low_friction",
    "heldout_heavy_combined",
    "ood_ice_friction",
    "ood_heavy_torso_3p5kg",
    "ood_asym_limb_heavy",
    "ood_extreme_combined",
]
OLD_ID_PRESETS = ["nominal", "friction_low", "torso_payload"]


def _load_trajs(dd: Path, specs: list[tuple[str, str, list[int]]]):
    inps, gts, cmds, def_j = [], [], [], None
    for fn, nz, indices in specs:
        inp, gt, ma, meta = load_run(dd / fn, noise=nz, seed=303)
        sel = torch.tensor(indices, dtype=torch.long)
        inps.append({k: v[sel] for k, v in inp.items()})
        gts.append({k: v[sel] for k, v in gt.items()})
        cmds.append(ma["command"][sel])
        def_j = torch.tensor(meta["default_joint_pos"])
    inp_all = {k: torch.cat([x[k] for x in inps], 0) for k in inps[0]}
    gt_all = {k: torch.cat([x[k] for x in gts], 0) for k in gts[0]}
    cmd_all = torch.cat(cmds, 0)
    return inp_all, gt_all, cmd_all, def_j


def _select_split_indices(dd: Path, fn: str, split_name: str, lo: int = 0, hi: int | None = None) -> list[int]:
    _, _, ma, _ = load_run(dd / fn, noise="clean", seed=0)
    idx = [i for i, s in enumerate(ma["split"]) if s == split_name]
    return idx[lo:hi]


def build_arm_datasets(cli: Cli, kin: Q1LegKinematics, e2_model):
    dd = Path(cli.data_dir)
    # 1. Adaptation train set: 14 clean + 14 noisy (first half) of each of 6 new OOD presets (168)
    #    + 12 clean + 12 noisy from train split of 3 old ID presets (72) => 240 trajectories total
    tr_specs = []
    ev_new_specs = []
    for p in NEW_OOD_PRESETS:
        for var in ("clean", "noisy"):
            fn = f"{p}__{var}.pt"
            all_ood = _select_split_indices(dd, fn, "test_ood")
            tr_specs.append((fn, "nominal", all_ood[:14]))
            ev_new_specs.append((fn, "nominal", all_ood[14:28]))
    ev_old_specs = []
    for p in OLD_ID_PRESETS:
        for var in ("clean", "noisy"):
            fn = f"{p}__{var}.pt"
            tr_idx = _select_split_indices(dd, fn, "train")
            te_idx = _select_split_indices(dd, fn, "test")
            tr_specs.append((fn, "nominal", tr_idx[:12]))
            ev_old_specs.append((fn, "nominal", te_idx[:14]))

    print(f"Loading WM train ({sum(len(s[2]) for s in tr_specs)} trajs), "
          f"eval_new ({sum(len(s[2]) for s in ev_new_specs)}), "
          f"eval_old ({sum(len(s[2]) for s in ev_old_specs)})...", flush=True)
    tr_inp, tr_gt, tr_cmd, def_j = _load_trajs(dd, tr_specs)
    evn_inp, evn_gt, evn_cmd, _ = _load_trajs(dd, ev_new_specs)
    evo_inp, evo_gt, evo_cmd, _ = _load_trajs(dd, ev_old_specs)

    def _pack_common(inp, gt, cmd):
        B, TS = inp["q"].shape[:2]
        T = TS // SUB
        enc97 = build_e2_frames(inp, def_j, use_torque=True)  # (B, T, 97) strictly deployable!
        starts = episode_start_index(inp["reset_ctrl"])
        return {
            "gt_state_57": gt["post_full_state"].float(),     # (B, T, 57) GT
            "enc97": enc97.float(),                           # (B, T, 97) deployable sensors
            "actor72": enc97[..., :72].float(),               # (B, T, 72) deployable proprio
            "action": inp["action"].float(),                  # (B, T, 22)
            "prev_action": inp["prev_action"].float(),        # (B, T, 22)
            "command": cmd.float(),                           # (B, T, 3)
            "reset": inp["reset_ctrl"].bool(),                # (B, T)
            "terminated": gt["terminated"].bool(),            # (B, T)
            "starts": starts.long(),                          # (B, T)
        }

    tr = _pack_common(tr_inp, tr_gt, tr_cmd)
    ev_new = _pack_common(evn_inp, evn_gt, evn_cmd)
    ev_old = _pack_common(evo_inp, evo_gt, evo_cmd)

    # Run estimators on train inputs ONLY (never touching tr_gt!)
    print("Running E1 / E2 / E3 on adaptation train trajectories...", flush=True)
    b_e1 = run_e1(kin, tr_inp, contact_mode="kin")
    b_e2 = run_e2(e2_model, kin, tr_inp, def_j, use_torque=True, device=cli.device)
    b_e3 = run_e3_uncertainty_fusion(b_e1, b_e2, tr_inp)
    b_e3_sm = run_e3_uncertainty_fusion(b_e1, b_e2, tr_inp, offline_smooth_half_win=2, tag="E3-fusion-smooth2")

    # Velocity-only local diagnostic states (GT 57D with ONLY root_lin_vel_w replaced)
    R_gt = quat_wxyz_to_R(tr["gt_state_57"][..., 3:7].double())
    def _vel_only(v_b_est):
        s = tr["gt_state_57"].clone()
        s[..., 29:32] = (R_gt @ v_b_est.double().unsqueeze(-1)).squeeze(-1).float()
        return s

    arm_states = {
        "A_gt": (tr["gt_state_57"], torch.ones_like(b_e1.confidence, dtype=torch.float32), False),
        "B_e1_velonly": (_vel_only(b_e1.v_b), torch.ones_like(b_e1.confidence, dtype=torch.float32), False),
        "B_e1_full": (b_e1.full_state_57.float(), torch.ones_like(b_e1.confidence, dtype=torch.float32), False),
        "C_e2_velonly": (_vel_only(b_e2.v_b), torch.ones_like(b_e2.confidence, dtype=torch.float32), False),
        "C_e2_full": (b_e2.full_state_57.float(), torch.ones_like(b_e2.confidence, dtype=torch.float32), False),
        "D_e3_conf": (b_e3.full_state_57.float(), b_e3.confidence.float(), True),
        "D_e3_smooth_conf": (b_e3_sm.full_state_57.float(), b_e3_sm.confidence.float(), True),
    }

    # Explicit GT-leakage assertions: tr_inp has zero GT keys, and all full end-to-end arms
    # differ materially from GT on both root_pos_xy and root_lin_vel.
    assert all("gt" not in k for k in tr_inp.keys()), f"GT key leaked into tr_inp: {list(tr_inp.keys())}"
    for arm in ("B_e1_full", "C_e2_full", "D_e3_conf", "D_e3_smooth_conf"):
        st = arm_states[arm][0]
        d_xy = float((st[..., :2] - tr["gt_state_57"][..., :2]).abs().mean())
        d_vel = float((st[..., 29:32] - tr["gt_state_57"][..., 29:32]).abs().mean())
        assert d_xy > 0.01 and d_vel > 1e-3, f"Leakage check failed for {arm}: d_xy={d_xy}, d_vel={d_vel}"
        print(f"  [leakage-check PASS] {arm}: mean |est-gt| xy={d_xy:.3f} m, vel={d_vel:.4f} m/s", flush=True)

    return tr, arm_states, ev_new, ev_old


def _gather_causal_enc(enc97: torch.Tensor, starts: torch.Tensor, b: torch.Tensor, t: torch.Tensor, L: int):
    """Gather (N, L, 97) causal window and (N, L) valid mask ending at (b, t)."""
    offs = torch.arange(-L + 1, 1, device=enc97.device)
    tt = t[:, None] + offs[None]
    s0 = starts[b, t][:, None]
    valid = tt >= s0
    tt_clamped = torch.maximum(tt, s0)
    win = enc97[b[:, None], tt_clamped]
    return win, valid


def _valid_window_starts(starts: torch.Tensor, terminated: torch.Tensor, H: int, min_age: int = 16):
    """Return all (b, t0) pairs where t0..t0+H lie in the same non-terminated episode and t0-s0 >= min_age."""
    B, T = starts.shape
    t_idx = torch.arange(T)[None].expand(B, T)
    ok = torch.zeros(B, T, dtype=torch.bool)
    for t0 in range(min_age, T - H - 1):
        same_ep = (starts[:, t0 + H] == starts[:, t0])
        no_term = ~terminated[:, t0 : t0 + H + 1].any(dim=1)
        age_ok = (t_idx[:, t0] - starts[:, t0]) >= min_age
        ok[:, t0] = same_ep & no_term & age_ok
    bb, tt = torch.nonzero(ok, as_tuple=True)
    return bb, tt


@torch.no_grad()
def evaluate_wm_on_gt(
    bundle,
    rep,
    ev: dict[str, torch.Tensor],
    device: str,
    horizons: tuple[int, ...] = (1, 8, 24),
    n_samples: int = 1024,
    seed: int = 999,
) -> dict[str, Any]:
    """Evaluate WM + Slow/Fast Encoders + LatentDynamics on shared Simulator GT held-out slices."""
    max_h = max(horizons)
    bb, tt = _valid_window_starts(ev["starts"], ev["terminated"], max_h, min_age=64)
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(bb), generator=gen)[: min(n_samples, len(bb))]
    b = bb[perm].to(device)
    t0 = tt[perm].to(device)

    gt_s = ev["gt_state_57"].to(device)
    enc97 = ev["enc97"].to(device)
    act = ev["action"].to(device)
    starts = ev["starts"].to(device)

    offs = torch.arange(max_h + 1, device=device)
    seq_states = gt_s[b[:, None], t0[:, None] + offs[None]]          # (N, H+1, 57) GT!
    seq_actions = act[b[:, None], t0[:, None] + offs[:-1][None] + 1] # post_full_state[t0] -> action[t0+1] -> post_full_state[t0+1]
    all_rep = rep.represent(seq_states)
    all_aux = rep.extract_aux_state(seq_states)

    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    dyn = bundle.dynamics.eval()
    ldyn = bundle.latent_dynamics.eval()

    swin, smask = _gather_causal_enc(enc97, starts, b, t0, slow_enc.history_length)
    fwin, fmask = _gather_causal_enc(enc97, starts, b, t0, fast_enc.history_length)
    z_slow = slow_enc(swin, smask).float()
    z_fast = fast_enc(fwin, fmask).float()

    # Open-loop recursive rollout from GT (rep_0, aux_0)
    cur_rep = all_rep[:, 0]
    cur_aux = all_aux[:, 0]
    cur_zf = z_fast
    preds_rep, preds_aux = [], []
    for k in range(max_h):
        a_k = seq_actions[:, k]
        ctx_k = torch.cat([z_slow, cur_zf], dim=-1)
        nxt_aux, nxt_rep = dyn(cur_rep, a_k, cur_aux, ctx_k)
        nxt_zf = ldyn(cur_rep, a_k, z_slow, cur_zf)
        cur_rep, cur_aux, cur_zf = nxt_rep, nxt_aux, nxt_zf
        preds_rep.append(cur_rep)
        preds_aux.append(cur_aux)
    preds_rep = torch.stack(preds_rep, 1)  # (N, max_h, 54)
    preds_aux = torch.stack(preds_aux, 1)  # (N, max_h, 7)

    out: dict[str, Any] = {"n_slices": int(len(b))}
    for h in horizons:
        pr = preds_rep[:, :h]
        gr = all_rep[:, 1 : 1 + h]
        pa = preds_aux[:, :h]
        ga = all_aux[:, 1 : 1 + h]
        pz, pg, pv, pw, pq, pvj = decompose_rep_state(pr)
        gz, gg, gv, gw, gq, gvj = decompose_rep_state(gr)
        pos_err = (pa[..., :3] - ga[..., :3]).norm(dim=-1)
        # Also evaluate AT step h specifically
        v_at = (pv[:, -1] - gv[:, -1])
        out[f"h{h}"] = {
            "lin_vel_rmse": float((pv - gv).pow(2).mean().sqrt()),
            "lin_vel_xy_rmse": float((pv[..., :2] - gv[..., :2]).pow(2).mean().sqrt()),
            "lin_vel_at_h_xy_rmse": float(v_at[..., :2].pow(2).mean().sqrt()),
            "ang_vel_rmse": float((pw - gw).pow(2).mean().sqrt()),
            "height_rmse": float((pz - gz).pow(2).mean().sqrt()),
            "root_pos_rmse": float(pos_err.pow(2).mean().sqrt()),
            "root_pos_at_h_rmse": float(pos_err[:, -1].pow(2).mean().sqrt()),
            "ori_g_rmse": float((pg - gg).pow(2).mean().sqrt()),
            "joint_pos_rmse": float((pq - gq).pow(2).mean().sqrt()),
            "joint_vel_rmse": float((pvj - gvj).pow(2).mean().sqrt()),
        }
    return out


def finetune_wm_arm(
    arm_name: str,
    ckpt_path: Path,
    tr: dict[str, torch.Tensor],
    train_state_57: torch.Tensor,
    train_conf: torch.Tensor,
    use_conf_weight: bool,
    cli: Cli,
):
    """Fresh-init V3 WM/Encoders/LatentDyn and run fixed-budget supervised updates (NO Actor updates)."""
    torch.manual_seed(cli.seed)
    bundle = load_checkpoint_bundle(ckpt_path, device=cli.device)
    payload = torch.load(ckpt_path, map_location=cli.device, weights_only=False)
    cfg_d = payload["config"]
    wm_d = cfg_d["wm"]

    env_cfg = bundle.env_cfg
    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(
            num_envs=1, physics_dt=env_cfg.physics_dt, decimation=env_cfg.decimation,
            use_ideal_pd=env_cfg.use_ideal_pd, include_visuals=False,
            action_scale=env_cfg.action_scale, action_bound=env_cfg.action_bound,
            init_pos_z=env_cfg.init_pos_z, reward=env_cfg.reward,
        ),
        device=cli.device,
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk,
        tmp_env.step_dt, env_cfg.decimation, cli.device,
    )

    dyn = bundle.dynamics.train()
    slow_enc = bundle.history_encoder.train()
    fast_enc = bundle.fast_encoder.train()
    ldyn = bundle.latent_dynamics.train()
    # Keep normalizers frozen in eval mode during short continual fine-tuning
    for mod in (dyn, ldyn):
        for n in mod.normalizers():
            n.eval()
    slow_enc.input_normalizer.eval()
    fast_enc.input_normalizer.eval()

    mods = [dyn, slow_enc, fast_enc, ldyn]
    params = [p for m in mods for p in m.parameters()]
    opts = _build_q1_optimizers(mods, cli.wm_lr, device=cli.device)

    weights_map = {
        "root_pos": 1.0 / (float(wm_d["nominal_error_root_pose_pos"]) ** 2),
        "root_ori": 1.0 / (float(wm_d["nominal_error_root_pose_ori"]) ** 2),
        "joint_pos": 1.0 / (float(wm_d["nominal_error_joint_pos"]) ** 2),
        "joint_vel": 1.0 / (float(wm_d["nominal_error_joint_vel"]) ** 2),
        "lin_vel": 1.0 / (float(wm_d["nominal_error_lin_vel"]) ** 2),
        "ang_vel": 1.0 / (float(wm_d["nominal_error_ang_vel"]) ** 2),
    }
    lam_fast = float(wm_d["fast_pred_loss_weight"])
    lam_inv = float(wm_d["consistency_loss_weight"])
    H = cli.wm_horizon
    L_s = slow_enc.history_length
    L_f = fast_enc.history_length

    bb_all, tt_all = _valid_window_starts(tr["starts"], tr["terminated"], H, min_age=L_s)
    bb_all, tt_all = bb_all.to(cli.device), tt_all.to(cli.device)

    st_d = train_state_57.to(cli.device)
    cf_d = train_conf.to(cli.device)
    enc_d = tr["enc97"].to(cli.device)
    act_d = tr["action"].to(cli.device)
    starts_d = tr["starts"].to(cli.device)
    offs_h = torch.arange(H + 1, device=cli.device)
    offs_f = torch.arange(-L_f + 1, H + 1, device=cli.device)  # length L_f + H

    gen = torch.Generator(device=cli.device).manual_seed(cli.seed + 17)
    loss_log = []

    for step in range(cli.wm_steps):
        idx = torch.randint(0, len(bb_all), (cli.wm_batch,), generator=gen, device=cli.device)
        b = bb_all[idx]
        t0 = tt_all[idx]

        seq_s = st_d[b[:, None], t0[:, None] + offs_h[None]]             # (B, H+1, 57)
        seq_a = act_d[b[:, None], t0[:, None] + offs_h[:-1][None] + 1]   # (B, H, 22)
        all_rep = rep.represent(seq_s)
        all_aux = rep.extract_aux_state(seq_s)

        # Sample-level confidence weight in [0.1, 1.0], normalized to mean 1
        if use_conf_weight:
            c_seq = cf_d[b[:, None], t0[:, None] + offs_h[None]]         # (B, H+1)
            w_sample = c_seq.amin(dim=1).clamp(min=0.1, max=1.0)
            w_sample = w_sample / w_sample.mean().clamp(min=1e-6)
        else:
            w_sample = torch.ones(cli.wm_batch, device=cli.device)

        # Slow context with deployable sensor noise
        swin, smask = _gather_causal_enc(enc_d, starts_d, b, t0, L_s)
        swin_n = add_encoder_sensor_noise(swin, rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std)
        with torch.autocast("cuda", torch.bfloat16):
            z_slow = slow_enc(swin_n, smask).float()

        # Fast context sequence with shared noise (exact V3 formulation)
        tt_f = t0[:, None] + offs_f[None]
        s0_b = starts_d[b, t0][:, None]
        fseq_mask = tt_f >= s0_b
        fseq_raw = enc_d[b[:, None], torch.maximum(tt_f, s0_b)]
        fseq_n = add_encoder_sensor_noise(fseq_raw, rep, fast_enc.cfg.torque_noise_std, fast_enc.cfg.imu_acc_noise_std)
        fwins = fseq_n.unfold(1, L_f, 1).transpose(-1, -2).contiguous()  # (B, H+1, L_f, 97)
        fmsks = fseq_mask.unfold(1, L_f, 1).contiguous()
        with torch.autocast("cuda", torch.bfloat16):
            z_fast_0 = fast_enc(fwins[:, 0], fmsks[:, 0]).float()
        with torch.no_grad():
            B_f = fwins.shape[0]
            with torch.autocast("cuda", torch.bfloat16):
                zf_tgt = fast_enc(
                    fwins[:, 1 : 1 + H].reshape(B_f * H, L_f, 97),
                    fmsks[:, 1 : 1 + H].reshape(B_f * H, L_f),
                ).float().view(B_f, H, -1).detach()

        # Recursive rollout (NO teacher forcing)
        cur_r, cur_a, cur_zf = all_rep[:, 0], all_aux[:, 0], z_fast_0
        pr_list, pa_list, pzf_list = [], [], []
        for k in range(H):
            ctx_k = torch.cat([z_slow, cur_zf], dim=-1)
            nxt_a, nxt_r = dyn(cur_r, seq_a[:, k], cur_a, ctx_k)
            nxt_zf = ldyn(cur_r, seq_a[:, k], z_slow, cur_zf)
            cur_r, cur_a, cur_zf = nxt_r, nxt_a, nxt_zf
            pr_list.append(cur_r); pa_list.append(cur_a); pzf_list.append(cur_zf)
        pred_rep = torch.stack(pr_list, 1)
        pred_aux = torch.stack(pa_list, 1)
        pred_zf = torch.stack(pzf_list, 1)

        # Weighted Bryson-scaled physical state loss
        gt_rep = all_rep[:, 1 : 1 + H]
        gt_aux = all_aux[:, 1 : 1 + H]
        pb = dict(rep.loss_blocks(pred_rep, pred_aux))
        gb = dict(rep.loss_blocks(gt_rep, gt_aux))
        _, _, pv, pw, _, _ = decompose_rep_state(pred_rep)
        _, _, gv, gw, _, _ = decompose_rep_state(gt_rep)
        pb["lin_vel"], gb["lin_vel"] = pv, gv
        pb["ang_vel"], gb["ang_vel"] = pw, gw

        w_num, w_den = 0.0, 0.0
        for k, wt in weights_map.items():
            sq = (pb[k] - gb[k]).pow(2).mean(dim=(1, 2))  # (B,)
            dim_k = pb[k].shape[-1]
            w_num = w_num + (sq * w_sample).mean() * wt * dim_k
            w_den = w_den + dim_k
        loss_state = w_num / w_den
        loss_fast = (pred_zf - zf_tgt).pow(2).mean()

        # Slow consistency loss (same episode delta in [64, 128])
        delta = torch.randint(64, 129, (cli.wm_batch,), generator=gen, device=cli.device)
        t_prev = t0 - delta
        p_valid = (t_prev >= starts_d[b, t0] + L_s - 1).float()
        t_prev_c = torch.maximum(t_prev, starts_d[b, t0])
        pwin, pmask = _gather_causal_enc(enc_d, starts_d, b, t_prev_c, L_s)
        pwin_n = add_encoder_sensor_noise(pwin, rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std)
        with torch.autocast("cuda", torch.bfloat16):
            z_prev = slow_enc(pwin_n, pmask).float()
        loss_inv = ((z_slow - z_prev).pow(2).mean(-1) * p_valid).sum() / p_valid.sum().clamp(min=1.0)

        total = loss_state + lam_fast * loss_fast + lam_inv * loss_inv
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for opt in opts:
            opt.step()

        if step in (0, 100, 200, 399):
            loss_log.append({"step": step, "loss_state": float(loss_state.detach()), "loss_fast": float(loss_fast.detach())})

    return bundle, rep, tmp_env, payload, loss_log


def run_short_bptt_and_eval(
    arm_name: str,
    bundle,
    rep,
    tmp_env: Q1VelocityEnv,
    payload: dict,
    tr: dict[str, torch.Tensor],
    start_state_57: torch.Tensor,
    cli: Cli,
) -> dict[str, Any]:
    """Short-budget Actor BPTT update using adapted WM + arm-specific start states,
    then evaluate the resulting Actor in REAL MuJoCo physics using Simulator GT metrics."""
    torch.manual_seed(cli.seed + 100)
    cfg_d = payload["config"]
    eff_ctx = bundle.history_encoder.output_dim + bundle.fast_encoder.output_dim
    critic = build_q1_critic(
        rep_state_dim=rep.rep_state_dim, cmd_dim=3, phase_dim=0,
        context_dim=eff_ctx, hidden_dims=tuple(cfg_d["critic_hidden_dims"]),
    ).to(cli.device)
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
    )
    pol_cfg = Q1PolicyLearnerCfg(
        lr=cli.bptt_lr, critic_lr=cli.bptt_lr * 2.0, num_batches=1,
        batch_size=cli.bptt_batch, horizon=24, use_cuda_graph=False,
    )
    learner = Q1ActorCriticLearner(
        actor=bundle.actor, critic=critic, wm_env=wm_env, cfg=pol_cfg,
        history_encoder=bundle.history_encoder, fast_encoder=bundle.fast_encoder, device=cli.device,
    )

    L_s = bundle.history_encoder.history_length
    L_f = bundle.fast_encoder.history_length
    H_a = bundle.history_length
    bb_all, tt_all = _valid_window_starts(tr["starts"], tr["terminated"], 1, min_age=L_s)
    bb_all, tt_all = bb_all.to(cli.device), tt_all.to(cli.device)
    st_d = start_state_57.to(cli.device)
    enc_d = tr["enc97"].to(cli.device)
    act72_d = tr["actor72"].to(cli.device)
    pact_d = tr["prev_action"].to(cli.device)
    cmd_d = tr["command"].to(cli.device)
    starts_d = tr["starts"].to(cli.device)

    gen = torch.Generator(device=cli.device).manual_seed(cli.seed + 555)
    bptt_metrics = []
    for step in range(cli.bptt_steps):
        idx = torch.randint(0, len(bb_all), (cli.bptt_batch,), generator=gen, device=cli.device)
        b = bb_all[idx]
        t0 = tt_all[idx]
        swin, smask = _gather_causal_enc(enc_d, starts_d, b, t0, L_s)
        fwin, fmask = _gather_causal_enc(enc_d, starts_d, b, t0, L_f)
        # Actor causal proprio window (B, H_a, 72) + pad_mask
        offs_a = torch.arange(-H_a + 1, 1, device=cli.device)
        tta = t0[:, None] + offs_a[None]
        s0b = starts_d[b, t0][:, None]
        pad_mask = tta < s0b
        sensor_win = act72_d[b[:, None], torch.maximum(tta, s0b)]
        td = TensorDict(
            {
                "state": st_d[b, t0],
                "prev_action": pact_d[b, t0],
                "command": cmd_d[b, t0],
                "sensor_window": sensor_win,
                "pad_mask": pad_mask,
                "enc_history": swin,
                "enc_valid_mask": smask,
                "fast_enc_history": fwin,
                "fast_enc_valid_mask": fmask,
            },
            batch_size=[cli.bptt_batch],
            device=cli.device,
        )
        m = learner.update([td])
        if step in (0, cli.bptt_steps - 1):
            bptt_metrics.append({k: float(v) for k, v in m.items() if "return" in k or "task_reward" in k or "survival" in k})

    # Real-physics Simulator GT evaluation of the updated Actor!
    eval_presets = ["nominal", "heldout_heavy_combined", "ood_heavy_torso_3p5kg", "ood_ice_friction", "ood_extreme_combined"]
    real_gt = {}
    for p in eval_presets:
        r = _ev.eval_locomotion_preset(
            bundle, p, device=cli.device, envs_per_regime=4, eval_steps=300,
            eval_seed=2026, add_sensor_noise=True,
        )
        real_gt[p] = {
            "fall_rate": r["fall_rate"],
            "survival_s": r["survival_s"],
            "vx_rmse": r["vx_rmse"],
            "vy_rmse": r["vy_rmse"],
            "wz_rmse": r["wz_rmse"],
            "task_reward_rate": r["task_reward_rate"],
            "act_rate_mean": r["act_rate_mean"],
            "foot_slip_mps": r["foot_slip_mps"],
        }
    return {"bptt_log": bptt_metrics, "real_sim_gt_eval": real_gt}


def main(cli: Cli) -> None:
    t0 = time.time()
    kin = Q1LegKinematics()
    e2_model, _ = load_e2_checkpoint(cli.e2_ckpt, device=cli.device)
    ckpt_path = Path(cli.v3_ckpt)

    tr, arm_states, ev_new, ev_old = build_arm_datasets(cli, kin, e2_model)

    results: dict[str, Any] = {
        "config": vars(cli),
        "new_ood_presets": NEW_OOD_PRESETS,
        "old_id_presets": OLD_ID_PRESETS,
        "wm_arms": {},
        "bptt_arms": {},
    }

    # 0. Pretrained V3_init baseline (0 WM updates, 0 BPTT updates)
    b0 = load_checkpoint_bundle(ckpt_path, device=cli.device)
    env_cfg = b0.env_cfg
    tmp0 = Q1VelocityEnv(
        Q1VelocityEnvCfg(
            num_envs=1, physics_dt=env_cfg.physics_dt, decimation=env_cfg.decimation,
            use_ideal_pd=env_cfg.use_ideal_pd, include_visuals=False,
            action_scale=env_cfg.action_scale, action_bound=env_cfg.action_bound,
            init_pos_z=env_cfg.init_pos_z, reward=env_cfg.reward,
        ),
        device=cli.device,
    )
    rep0 = make_q1_gencoord_representation(
        tmp0.default_joint_pos, tmp0.soft_joint_pos_limits, tmp0.fk, tmp0.step_dt, env_cfg.decimation, cli.device
    )
    results["wm_arms"]["V3_init"] = {
        "eval_new_ood": evaluate_wm_on_gt(b0, rep0, ev_new, cli.device),
        "eval_old_retention": evaluate_wm_on_gt(b0, rep0, ev_old, cli.device),
    }
    print(f"[V3_init] new_ood h8_vxy={results['wm_arms']['V3_init']['eval_new_ood']['h8']['lin_vel_xy_rmse']:.4f} "
          f"h24_vxy={results['wm_arms']['V3_init']['eval_new_ood']['h24']['lin_vel_xy_rmse']:.4f} | "
          f"old h8_vxy={results['wm_arms']['V3_init']['eval_old_retention']['h8']['lin_vel_xy_rmse']:.4f}", flush=True)
    if cli.run_bptt:
        eval_presets = ["nominal", "heldout_heavy_combined", "ood_heavy_torso_3p5kg", "ood_ice_friction", "ood_extreme_combined"]
        r0 = {}
        for p in eval_presets:
            r = _ev.eval_locomotion_preset(b0, p, device=cli.device, envs_per_regime=4, eval_steps=300, eval_seed=2026, add_sensor_noise=True)
            r0[p] = {k: r[k] for k in ("fall_rate", "survival_s", "vx_rmse", "vy_rmse", "wz_rmse", "task_reward_rate", "act_rate_mean", "foot_slip_mps")}
        results["bptt_arms"]["V3_init"] = {"real_sim_gt_eval": r0}
    tmp0.close()

    bptt_target_arms = {"A_gt", "B_e1_full", "C_e2_full", "D_e3_conf", "D_e3_smooth_conf"}
    for arm_name, (st_57, conf, use_cw) in arm_states.items():
        ta = time.time()
        bundle, rep, tmp_env, payload, loss_log = finetune_wm_arm(
            arm_name, ckpt_path, tr, st_57, conf, use_cw, cli
        )
        en = evaluate_wm_on_gt(bundle, rep, ev_new, cli.device)
        eo = evaluate_wm_on_gt(bundle, rep, ev_old, cli.device)
        results["wm_arms"][arm_name] = {
            "loss_log": loss_log,
            "eval_new_ood": en,
            "eval_old_retention": eo,
            "uses_gt_root": arm_name in ("A_gt", "B_e1_velonly", "C_e2_velonly"),
            "diagnostic_type": "gt_oracle" if arm_name == "A_gt" else ("vel_only_diag" if "velonly" in arm_name else "end_to_end_est"),
        }
        print(f"[{arm_name}] ({time.time()-ta:.1f}s) new_ood h8_vxy={en['h8']['lin_vel_xy_rmse']:.4f} "
              f"h24_vxy={en['h24']['lin_vel_xy_rmse']:.4f} h8_pos={en['h8']['root_pos_rmse']:.4f} | "
              f"old h8_vxy={eo['h8']['lin_vel_xy_rmse']:.4f}", flush=True)

        # Stage 2: Short-budget Actor BPTT (only on end-to-end arms + A_gt, gated on WM stability)
        if cli.run_bptt and arm_name in bptt_target_arms:
            if en["h8"]["lin_vel_xy_rmse"] < 0.25 and eo["h8"]["lin_vel_xy_rmse"] < 0.20:
                tb = time.time()
                bptt_res = run_short_bptt_and_eval(arm_name, bundle, rep, tmp_env, payload, tr, st_57, cli)
                results["bptt_arms"][arm_name] = bptt_res
                nom_r = bptt_res["real_sim_gt_eval"]["nominal"]["task_reward_rate"]
                hvy_r = bptt_res["real_sim_gt_eval"]["ood_heavy_torso_3p5kg"]["task_reward_rate"]
                ext_r = bptt_res["real_sim_gt_eval"]["ood_extreme_combined"]["task_reward_rate"]
                print(f"  [BPTT {arm_name}] ({time.time()-tb:.1f}s) real GT rew: nom={nom_r:.2f} heavy3.5={hvy_r:.2f} ext={ext_r:.2f}", flush=True)
            else:
                results["bptt_arms"][arm_name] = {"skipped": "WM gate failed"}
        tmp_env.close()

    out_p = Path(cli.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Cli))
