"""Few-shot Continual WM-RL Compatibility Experiment Runner.

Phases:
  verify  : (1) Verify SIM_GT continual RL works & ablate mixed replay + action anchoring
            (2) Ablate REAL_EST root_pos Bryson nominal error (0.01 / 0.025 / 0.05) + confidence
  matrix  : Full controlled few-shot budget matrix:
              - shift_heavy_6kg_com        : 3k / 6k / 15k / 120k x (SIM_GT, E3_97d, E3_75d)
              - shift_weak_0p65_damp       : 3k / 6k / 15k        x (SIM_GT, E3_97d, E3_75d)
              - shift_ultra_ice_0p15_heavy : 15k                  x (SIM_GT, E3_97d, E3_75d)

All final evaluations use independent Simulator GT (both WM open-loop prediction and real
MuJoCo physics policy rollouts). Zero edits to V3 base checkpoint, architecture, reward, or DR.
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
import tyro

from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle
from q1_supermimic.state_estimation.continual import (
    ContinualBPTTCfg,
    ContinualWMCfg,
    ExperiencePool,
    build_pool_from_dict,
    gather_causal_enc,
    train_anchored_bptt,
    train_continual_wm,
)
from supermimic.utils.gencoord_helpers import decompose_rep_state


def _load_mod(name: str, rel: str):
    sp = importlib.util.spec_from_file_location(name, str(Path(__file__).resolve().parent / rel))
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    sp.loader.exec_module(mod)
    return mod

_sh = _load_mod("screen_headroom", "screen_headroom.py")
_cd = _load_mod("collect_continual_data", "collect_continual_data.py")
TARGET_SHIFTS = _cd.TARGET_SHIFTS
RETENTION_SPECS = {
    "nominal": _sh.ShiftSpec("nominal", "nominal"),
    "friction_low": _sh.ShiftSpec("friction_low", "friction_low"),
    "torso_payload": _sh.ShiftSpec("torso_payload", "torso_payload"),
}


@dataclass
class Cli:
    phase: str = "verify"    # verify | matrix
    v3_ckpt: str = "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/q1_fleet_v3_slowfast_10000/checkpoints/checkpoint_it10000.pt"
    data_dir: str = "env_runtime/runs/fewshot_continual/data"
    out_dir: str = "env_runtime/runs/fewshot_continual"
    device: str = "cuda:0"
    wm_steps: int = 300
    bptt_steps: int = 80
    anchor_weight: float = 2.0
    est_root_pos_nom: float = 0.025
    seed: int = 42


@torch.no_grad()
def eval_wm_gt(bundle, rep, ev_d: dict[str, torch.Tensor], device: str, n_samples: int = 512, seed: int = 777) -> dict[str, Any]:
    """Evaluate WM + Slow/Fast Encoders + LatentDyn on disjoint Simulator GT held-out windows."""
    max_h = 24
    pool = ExperiencePool(
        state_57=ev_d["gt_state_57"], enc97=ev_d["enc97"], actor72=ev_d["actor72"],
        action=ev_d["action"], prev_action=ev_d["prev_action"], command=ev_d["command"],
        starts=ev_d["starts"], terminated=ev_d["terminated"], provenance="SIM_GT", device=device,
    )
    bb, tt = pool.valid_starts(max_h, min_age=16, respect_valid=False)
    gen = torch.Generator(device=device).manual_seed(seed)
    perm = torch.randperm(len(bb), generator=gen, device=device)[: min(n_samples, len(bb))]
    b, t0 = bb[perm], tt[perm]
    offs = torch.arange(max_h + 1, device=device)
    seq_s = pool.state_57[b[:, None], t0[:, None] + offs[None]]
    seq_a = pool.action[b[:, None], t0[:, None] + offs[:-1][None] + 1]
    ar = rep.represent(seq_s)
    aa = rep.extract_aux_state(seq_s)

    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    dyn = bundle.dynamics.eval()
    ldyn = bundle.latent_dynamics.eval()
    sw, sm = gather_causal_enc(pool.enc97, pool.starts, b, t0, slow_enc.history_length)
    fw, fm = gather_causal_enc(pool.enc97, pool.starts, b, t0, fast_enc.history_length)
    zs = slow_enc(sw, sm).float()
    zf = fast_enc(fw, fm).float()

    cr, ca, cz = ar[:, 0], aa[:, 0], zf
    prs, pas = [], []
    for k in range(max_h):
        ca, cr = dyn(cr, seq_a[:, k], ca, torch.cat([zs, cz], -1))
        cz = ldyn(cr, seq_a[:, k], zs, cz)
        prs.append(cr); pas.append(ca)
    prs = torch.stack(prs, 1)
    pas = torch.stack(pas, 1)

    out: dict[str, Any] = {"n_slices": int(len(b))}
    for h in (1, 8, 24):
        pz, pg, pv, pw, pq, pvj = decompose_rep_state(prs[:, :h])
        gz, gg, gv, gw, gq, gvj = decompose_rep_state(ar[:, 1 : 1 + h])
        perr = (pas[:, :h, :3] - aa[:, 1 : 1 + h, :3]).norm(dim=-1)
        out[f"h{h}"] = {
            "vxy": round(float((pv[..., :2] - gv[..., :2]).pow(2).mean().sqrt()), 4),
            "pos": round(float(perr.pow(2).mean().sqrt()), 4),
            "ori_g": round(float((pg - gg).pow(2).mean().sqrt()), 4),
            "qj": round(float((pq - gq).pow(2).mean().sqrt()), 4),
            "vj": round(float((pvj - gvj).pow(2).mean().sqrt()), 3),
        }
    return out


def build_eval_env_cache(env_cfg, target_spec, device: str) -> dict[str, tuple]:
    cache = {"target": _sh.build_shift_eval_env(env_cfg, target_spec, device=device, envs_per_regime=4, eval_steps=300)}
    for rn, rspec in RETENTION_SPECS.items():
        cache[rn] = _sh.build_shift_eval_env(env_cfg, rspec, device=device, envs_per_regime=4, eval_steps=300)
    return cache


def eval_actor_real_gt(bundle, target_spec, device: str, env_cache: dict[str, tuple] | None = None) -> dict[str, Any]:
    """Evaluate adapted Actor in real MuJoCo physics strictly with Simulator GT metrics."""
    out = {"target": _sh.eval_shift(bundle, target_spec, device=device, envs_per_regime=4, eval_steps=300,
                                    cached_env=None if env_cache is None else env_cache["target"])}
    ret = {}
    for rn, rspec in RETENTION_SPECS.items():
        ret[rn] = _sh.eval_shift(bundle, rspec, device=device, envs_per_regime=4, eval_steps=300,
                                 cached_env=None if env_cache is None else env_cache[rn])
    out["retention"] = ret
    out["retention_mean_rew"] = round(sum(v["rew_rate"] for v in ret.values()) / len(ret), 3)
    out["retention_mean_fall"] = round(sum(v["fall_pct"] for v in ret.values()) / len(ret), 2)
    out["retention_mean_vx"] = round(sum(v["vx_rmse"] for v in ret.values()) / len(ret), 4)
    return out


def run_one_arm(
    arm_label: str,
    ckpt_path: Path,
    ref_bundle,
    hist_pool: ExperiencePool,
    new_pool: ExperiencePool,
    target_spec,
    ev_new_d: dict[str, torch.Tensor],
    ev_old_d: dict[str, torch.Tensor],
    wm_cfg: ContinualWMCfg,
    bptt_cfg: ContinualBPTTCfg,
    device: str,
    env_cache: dict[str, tuple] | None = None,
    tmp_env_shared=None,
    rep_shared=None,
) -> dict[str, Any]:
    torch.manual_seed(wm_cfg.seed)
    bundle = load_checkpoint_bundle(ckpt_path, device=device)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    env_cfg = bundle.env_cfg
    if tmp_env_shared is not None and rep_shared is not None:
        tmp_env, rep = tmp_env_shared, rep_shared
        own_tmp = False
    else:
        tmp_env = Q1VelocityEnv(
            Q1VelocityEnvCfg(
                num_envs=1, physics_dt=env_cfg.physics_dt, decimation=env_cfg.decimation,
                use_ideal_pd=env_cfg.use_ideal_pd, include_visuals=False,
                action_scale=env_cfg.action_scale, action_bound=env_cfg.action_bound,
                init_pos_z=env_cfg.init_pos_z, reward=env_cfg.reward,
            ),
            device=device,
        )
        rep = make_q1_gencoord_representation(
            tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk,
            tmp_env.step_dt, env_cfg.decimation, device,
        )
        own_tmp = True

    # Stage 1: WM-only update
    wm_info = train_continual_wm(bundle, rep, payload["config"]["wm"], hist_pool, new_pool, wm_cfg)
    wm_new = eval_wm_gt(bundle, rep, ev_new_d, device)
    wm_old = eval_wm_gt(bundle, rep, ev_old_d, device)

    # Stage 2: Short-budget anchored Actor BPTT
    bptt_info = train_anchored_bptt(bundle, ref_bundle, rep, tmp_env, payload, hist_pool, new_pool, bptt_cfg)
    pol_gt = eval_actor_real_gt(bundle, target_spec, device, env_cache=env_cache)
    if own_tmp:
        tmp_env.close()

    t_pol = pol_gt["target"]
    print(
        f"[{arm_label:34s}] WM new_h8={wm_new['h8']['vxy']:.4f} old_h8={wm_old['h8']['vxy']:.4f} | "
        f"TGT fall={t_pol['fall_pct']:4.1f}% vx={t_pol['vx_rmse']:.3f} rew={t_pol['rew_rate']:.2f} | "
        f"OLD fall={pol_gt['retention_mean_fall']:4.1f}% rew={pol_gt['retention_mean_rew']:.2f} | "
        f"t={wm_info['wm_time_s']+bptt_info['bptt_time_s']:.1f}s",
        flush=True,
    )
    return {
        "arm": arm_label,
        "new_transitions": new_pool.n_transitions,
        "new_provenance": new_pool.provenance,
        "wm_cfg": vars(wm_cfg),
        "bptt_cfg": vars(bptt_cfg),
        "wm_info": wm_info,
        "wm_eval_new_gt": wm_new,
        "wm_eval_old_gt": wm_old,
        "bptt_info": bptt_info,
        "policy_eval_gt": pol_gt,
    }


def eval_v3_baseline(ckpt_path: Path, target_spec, ev_new_d, ev_old_d, device: str) -> dict[str, Any]:
    b0 = load_checkpoint_bundle(ckpt_path, device=device)
    env_cfg = b0.env_cfg
    tmp0 = Q1VelocityEnv(
        Q1VelocityEnvCfg(
            num_envs=1, physics_dt=env_cfg.physics_dt, decimation=env_cfg.decimation,
            use_ideal_pd=env_cfg.use_ideal_pd, include_visuals=False,
            action_scale=env_cfg.action_scale, action_bound=env_cfg.action_bound,
            init_pos_z=env_cfg.init_pos_z, reward=env_cfg.reward,
        ),
        device=device,
    )
    rep0 = make_q1_gencoord_representation(
        tmp0.default_joint_pos, tmp0.soft_joint_pos_limits, tmp0.fk, tmp0.step_dt, env_cfg.decimation, device
    )
    wm_new = eval_wm_gt(b0, rep0, ev_new_d, device)
    wm_old = eval_wm_gt(b0, rep0, ev_old_d, device)
    pol_gt = eval_actor_real_gt(b0, target_spec, device)
    tmp0.close()
    t_pol = pol_gt["target"]
    print(
        f"[{'V3_init ('+target_spec.name+')':34s}] WM new_h8={wm_new['h8']['vxy']:.4f} old_h8={wm_old['h8']['vxy']:.4f} | "
        f"TGT fall={t_pol['fall_pct']:4.1f}% vx={t_pol['vx_rmse']:.3f} rew={t_pol['rew_rate']:.2f} | "
        f"OLD fall={pol_gt['retention_mean_fall']:4.1f}% rew={pol_gt['retention_mean_rew']:.2f}",
        flush=True,
    )
    return {"wm_eval_new_gt": wm_new, "wm_eval_old_gt": wm_old, "policy_eval_gt": pol_gt}


def run_verify(cli: Cli) -> None:
    dd = Path(cli.data_dir)
    ckpt = Path(cli.v3_ckpt)
    ref_bundle = load_checkpoint_bundle(ckpt, device=cli.device)
    hist_d = torch.load(dd / "sim_gt_replay.pt", weights_only=False)
    ev_old_d = torch.load(dd / "eval_old_gt.pt", weights_only=False)
    hist_pool = build_pool_from_dict(hist_d, "SIM_GT", None, device=cli.device)

    tname = "shift_heavy_6kg_com"
    spec = TARGET_SHIFTS[tname]
    tr_blob = torch.load(dd / f"target_{tname}_train.pt", weights_only=False)
    tr_d = tr_blob["data"]
    ev_new_d = torch.load(dd / f"target_{tname}_eval_gt.pt", weights_only=False)

    res: dict[str, Any] = {"target": tname, "target_diag": tr_blob["diag"], "arms": {}}
    res["V3_init"] = eval_v3_baseline(ckpt, spec, ev_new_d, ev_old_d, cli.device)

    # 1. Verify SIM_GT continual RL itself works (15k transitions = 5 min) + replay & anchor ablation
    pool_gt_15k = build_pool_from_dict(tr_d, "SIM_GT", 15000, device=cli.device)
    gt_abls = [
        ("GT_15k_noreplay_noanc", ContinualWMCfg(wm_steps=cli.wm_steps, new_fraction=1.0, seed=cli.seed),
         ContinualBPTTCfg(bptt_steps=cli.bptt_steps, new_start_fraction=1.0, anchor_weight=0.0, seed=cli.seed + 10)),
        ("GT_15k_replay_noanc", ContinualWMCfg(wm_steps=cli.wm_steps, new_fraction=0.5, seed=cli.seed),
         ContinualBPTTCfg(bptt_steps=cli.bptt_steps, new_start_fraction=0.5, anchor_weight=0.0, seed=cli.seed + 10)),
        ("GT_15k_replay_anc1", ContinualWMCfg(wm_steps=cli.wm_steps, new_fraction=0.5, seed=cli.seed),
         ContinualBPTTCfg(bptt_steps=cli.bptt_steps, new_start_fraction=0.5, anchor_weight=1.0, seed=cli.seed + 10)),
        ("GT_15k_replay_anc2", ContinualWMCfg(wm_steps=cli.wm_steps, new_fraction=0.5, seed=cli.seed),
         ContinualBPTTCfg(bptt_steps=cli.bptt_steps, new_start_fraction=0.5, anchor_weight=2.0, seed=cli.seed + 10)),
        ("GT_15k_replay_anc5", ContinualWMCfg(wm_steps=cli.wm_steps, new_fraction=0.5, seed=cli.seed),
         ContinualBPTTCfg(bptt_steps=cli.bptt_steps, new_start_fraction=0.5, anchor_weight=5.0, seed=cli.seed + 10)),
    ]
    for name, wc, bc in gt_abls:
        res["arms"][name] = run_one_arm(name, ckpt, ref_bundle, hist_pool, pool_gt_15k, spec, ev_new_d, ev_old_d, wc, bc, cli.device)

    # 2. Ablate REAL_EST root_pos Bryson nominal error (0.01 / 0.025 / 0.05) + confidence on E3_97d (15k)
    pool_e3_15k = build_pool_from_dict(tr_d, "E3_97d", 15000, device=cli.device)
    # Leakage guard
    assert float((pool_e3_15k.state_57[..., 29:32] - pool_gt_15k.state_57[..., 29:32]).abs().mean()) > 1e-3
    e3_abls = [
        ("E3_97d_15k_rpos0p01_conf", ContinualWMCfg(wm_steps=cli.wm_steps, new_fraction=0.5, est_root_pos_nominal_error=0.01, use_confidence_weight=True, seed=cli.seed)),
        ("E3_97d_15k_rpos0p025_conf", ContinualWMCfg(wm_steps=cli.wm_steps, new_fraction=0.5, est_root_pos_nominal_error=0.025, use_confidence_weight=True, seed=cli.seed)),
        ("E3_97d_15k_rpos0p05_conf", ContinualWMCfg(wm_steps=cli.wm_steps, new_fraction=0.5, est_root_pos_nominal_error=0.05, use_confidence_weight=True, seed=cli.seed)),
        ("E3_97d_15k_rpos0p025_noconf", ContinualWMCfg(wm_steps=cli.wm_steps, new_fraction=0.5, est_root_pos_nominal_error=0.025, use_confidence_weight=False, seed=cli.seed)),
    ]
    bc_e3 = ContinualBPTTCfg(bptt_steps=cli.bptt_steps, new_start_fraction=0.5, anchor_weight=cli.anchor_weight, seed=cli.seed + 10)
    for name, wc in e3_abls:
        res["arms"][name] = run_one_arm(name, ckpt, ref_bundle, hist_pool, pool_e3_15k, spec, ev_new_d, ev_old_d, wc, bc_e3, cli.device)

    out_p = Path(cli.out_dir) / "verify_gt_and_bryson.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out_p, "w"), indent=2)
    print(f"Saved {out_p}", flush=True)


def run_verify_e3_so3(cli: Cli) -> None:
    """Fast re-verification of REAL_EST root_pos Bryson scale + confidence after SO(3) adapter fix."""
    dd = Path(cli.data_dir)
    ckpt = Path(cli.v3_ckpt)
    ref_bundle = load_checkpoint_bundle(ckpt, device=cli.device)
    hist_d = torch.load(dd / "sim_gt_replay.pt", weights_only=False)
    ev_old_d = torch.load(dd / "eval_old_gt.pt", weights_only=False)
    hist_pool = build_pool_from_dict(hist_d, "SIM_GT", None, device=cli.device)

    tname = "shift_heavy_6kg_com"
    spec = TARGET_SHIFTS[tname]
    tr_blob = torch.load(dd / f"target_{tname}_train.pt", weights_only=False)
    tr_d = tr_blob["data"]
    ev_new_d = torch.load(dd / f"target_{tname}_eval_gt.pt", weights_only=False)
    ec = ref_bundle.env_cfg
    env_cache = build_eval_env_cache(ec, spec, cli.device)
    tmp_env, rep = env_cache["nominal"][0], env_cache["nominal"][1]

    pool_e3_97 = build_pool_from_dict(tr_d, "E3_97d", 15000, device=cli.device)
    pool_e3_75 = build_pool_from_dict(tr_d, "E3_75d", 15000, device=cli.device)
    pool_gt_15k = build_pool_from_dict(tr_d, "SIM_GT", 15000, device=cli.device)
    assert float((pool_e3_97.state_57[..., 29:32] - pool_gt_15k.state_57[..., 29:32]).abs().mean()) > 1e-3

    out_p = Path(cli.out_dir) / "verify_e3_so3.json"
    res: dict[str, Any] = {"target": tname, "target_diag": tr_blob["diag"], "arms": {}}
    bc = ContinualBPTTCfg(bptt_steps=cli.bptt_steps, new_start_fraction=0.5, anchor_weight=cli.anchor_weight, seed=cli.seed + 10)
    for name, pl, rpos, use_c in [
        ("E3_97d_15k_rpos0p01_conf", pool_e3_97, 0.01, True),
        ("E3_97d_15k_rpos0p025_conf", pool_e3_97, 0.025, True),
        ("E3_97d_15k_rpos0p05_conf", pool_e3_97, 0.05, True),
        ("E3_97d_15k_rpos0p025_noconf", pool_e3_97, 0.025, False),
        ("E3_75d_15k_rpos0p025_conf", pool_e3_75, 0.025, True),
    ]:
        wc = ContinualWMCfg(wm_steps=cli.wm_steps, new_fraction=0.5, est_root_pos_nominal_error=rpos,
                            use_confidence_weight=use_c, seed=cli.seed)
        res["arms"][name] = run_one_arm(
            name, ckpt, ref_bundle, hist_pool, pl, spec, ev_new_d, ev_old_d, wc, bc, cli.device,
            env_cache=env_cache, tmp_env_shared=tmp_env, rep_shared=rep,
        )
        json.dump(res, open(out_p, "w"), indent=2)
    print(f"Saved {out_p}", flush=True)


def run_matrix(cli: Cli) -> None:
    dd = Path(cli.data_dir)
    ckpt = Path(cli.v3_ckpt)
    ref_bundle = load_checkpoint_bundle(ckpt, device=cli.device)
    hist_d = torch.load(dd / "sim_gt_replay.pt", weights_only=False)
    ev_old_d = torch.load(dd / "eval_old_gt.pt", weights_only=False)
    hist_pool = build_pool_from_dict(hist_d, "SIM_GT", None, device=cli.device)
    ec = ref_bundle.env_cfg
    ret_cache = {rn: _sh.build_shift_eval_env(ec, rspec, device=cli.device, envs_per_regime=4, eval_steps=300)
                 for rn, rspec in RETENTION_SPECS.items()}
    tmp_env, rep_shared = ret_cache["nominal"][0], ret_cache["nominal"][1]

    schedule: list[tuple[str, list[int]]] = [
        ("shift_heavy_6kg_com", [3000, 6000, 15000, 120000]),
        ("shift_weak_0p65_damp", [3000, 6000, 15000]),
        ("shift_ultra_ice_0p15_heavy", [15000]),
    ]

    out_p = Path(cli.out_dir) / "fewshot_matrix_results.json"
    res: dict[str, Any] = json.load(open(out_p)) if out_p.exists() else {"config": vars(cli), "targets": {}}

    for tname, budgets in schedule:
        spec = TARGET_SHIFTS[tname]
        tr_blob = torch.load(dd / f"target_{tname}_train.pt", weights_only=False)
        tr_d = tr_blob["data"]
        ev_new_d = torch.load(dd / f"target_{tname}_eval_gt.pt", weights_only=False)
        env_cache = dict(ret_cache)
        env_cache["target"] = _sh.build_shift_eval_env(ec, spec, device=cli.device, envs_per_regime=4, eval_steps=300)

        t_out: dict[str, Any] = res["targets"].get(tname, {
            "target_diag": tr_blob["diag"],
            "V3_init": eval_v3_baseline(ckpt, spec, ev_new_d, ev_old_d, cli.device),
            "runs": {},
        })

        for budget in budgets:
            pool_gt_ref = build_pool_from_dict(tr_d, "SIM_GT", budget, device=cli.device)
            for mode in ("SIM_GT", "E3_97d", "E3_75d"):
                key = f"{budget}_{mode}"
                if key in t_out["runs"]:
                    print(f"[skip] {tname}:{key}", flush=True)
                    continue
                new_pool = pool_gt_ref if mode == "SIM_GT" else build_pool_from_dict(tr_d, mode, budget, device=cli.device)
                if mode != "SIM_GT":
                    d_v = float((new_pool.state_57[..., 29:32] - pool_gt_ref.state_57[..., 29:32]).abs().mean())
                    assert d_v > 1e-3, f"GT leakage detected for {tname} {budget} {mode}"
                wc = ContinualWMCfg(
                    wm_steps=cli.wm_steps, new_fraction=0.5,
                    est_root_pos_nominal_error=cli.est_root_pos_nom,
                    use_confidence_weight=True, use_validity_mask=True, seed=cli.seed,
                )
                bc = ContinualBPTTCfg(
                    bptt_steps=cli.bptt_steps, new_start_fraction=0.5,
                    anchor_weight=cli.anchor_weight, seed=cli.seed + 10,
                )
                t_out["runs"][key] = run_one_arm(
                    f"{tname[:12]}:{key}", ckpt, ref_bundle, hist_pool, new_pool, spec, ev_new_d, ev_old_d, wc, bc, cli.device,
                    env_cache=env_cache, tmp_env_shared=tmp_env, rep_shared=rep_shared,
                )
                res["targets"][tname] = t_out
                json.dump(res, open(out_p, "w"), indent=2)
        env_cache["target"][0].close()

    print(f"Saved complete matrix to {out_p}", flush=True)


def main(cli: Cli) -> None:
    if cli.phase == "verify":
        run_verify(cli)
    elif cli.phase == "verify_e3_so3":
        run_verify_e3_so3(cli)
    elif cli.phase == "matrix":
        run_matrix(cli)
    else:
        raise ValueError(cli.phase)


if __name__ == "__main__":
    main(tyro.cli(Cli))
