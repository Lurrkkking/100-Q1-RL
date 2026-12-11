#!/usr/bin/env python3
"""Root-cause isolation audit for Step 1: why 100% Same-Domain Real-Style Old-6 backfired
without re-pretraining D_group_10500.

Runs entirely on CPU (no GPU conflict) and exports:
  /root/autodl-tmp/fleet_v4_real_aware/step1_ppowm_mechanism_fix/audit/samedom_root_cause_audit.json

Measures:
  1. WM100 training loss & gradient norm ratios across all 4 Post-WM families (3 seeds each).
  2. Parameter drift ||dW||/||W|| across history_encoder, fast_encoder, dynamics, latent_dynamics.
  3. Latent representation drift (dz_slow, dz_fast, cos) and Zero-PPO Actor0 action perturbation
     (MSE, Linf) on both Real-Style Old-6 val and Ideal Old-6 val.
  4. Zero-PPO (Post-WM@it0) closed-loop Real-Style MuJoCo evaluation (5 paired seeds x 3 train seeds)
     on RS Old-3 60s and RS Target Key-3, proving collapse starts BEFORE a single PPO step.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from q1_supermimic.continual.pool import build_pool_from_dict
from q1_supermimic.continual.realstyle_sim import RealStyleSimCfg
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle
from run_final_mechanism_validation import DGROUP_10500_CKPT, DG_SIM_GT_VAL
from run_ppo_wm_predeploy_acceptance import (
    build_acceptance_mjmodel,
    load_lightweight_policy,
    run_batched_episodes,
)
from run_step1_ppowm_mechanism_fix import (
    AUDIT_DIR,
    CONDITION,
    EVAL_SEEDS_10,
    HARD_OLD3,
    RS_OLD6_GT_VAL,
    TRAIN_SEEDS,
    WM_DIR,
)

WM_FAMILIES = (
    "WM_IdealOld_UnmirRTS",
    "WM_SameDom_UnmirRTS",
    "WM_SameDom_MirRTS",
    "WM_SameDom_MirComp",
)
IT0_SEEDS = list(EVAL_SEEDS_10[:5])  # 5 paired seeds: 9001..9401


def _collect_wm_log_stats() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fam in WM_FAMILIES:
        s0_state, s0_fast, s0_tot, s0_gn, s99_state, s99_fast, s99_gn = [], [], [], [], [], [], []
        for s in TRAIN_SEEDS:
            lp = WM_DIR / f"{fam}_s{s}_wm_log.json"
            d = json.loads(lp.read_text(encoding="utf-8"))
            h0, h99 = d["loss_hist"][0], d["loss_hist"][-1]
            g0, g99 = d["jvp_grad_telemetry"][0], d["jvp_grad_telemetry"][-1]
            s0_state.append(h0["loss_state"])
            s0_fast.append(h0["loss_fast"])
            s0_tot.append(h0["loss_total"])
            s0_gn.append(g0["grad_norm_pred"])
            s99_state.append(h99["loss_state"])
            s99_fast.append(h99["loss_fast"])
            s99_gn.append(g99["grad_norm_pred"])
        out[fam] = {
            "step0_loss_state": round(float(np.mean(s0_state)), 5),
            "step0_loss_fast": round(float(np.mean(s0_fast)), 5),
            "step0_loss_total": round(float(np.mean(s0_tot)), 5),
            "step0_grad_norm_pred": round(float(np.mean(s0_gn)), 5),
            "step99_loss_state": round(float(np.mean(s99_state)), 5),
            "step99_loss_fast": round(float(np.mean(s99_fast)), 5),
            "step99_grad_norm_pred": round(float(np.mean(s99_gn)), 5),
        }
    return out


def _sample_val_windows(pool_path: Path, enc_len: int, h_len: int, n_samples: int = 1024, seed: int = 2026) -> dict[str, torch.Tensor]:
    raw = torch.load(pool_path, map_location="cpu", weights_only=False)
    pool = build_pool_from_dict(raw, device="cpu")
    bb, tt = pool.valid_bptt_starts(min_age=enc_len)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randint(0, int(bb.numel()), (n_samples,), generator=g)
    b_idx = bb[perm]
    t_idx = tt[perm]
    enc_hist, mask = pool.gather_causal_window(pool.enc97, b_idx, t_idx, enc_len)
    act_hist, _ = pool.gather_causal_window(pool.actor72, b_idx, t_idx, h_len)
    cmd = pool.command[b_idx, t_idx].float()
    return {"enc_hist": enc_hist.float(), "act_hist": act_hist.float(), "cmd": cmd, "mask": mask}


@torch.no_grad()
def _compute_drift_and_actor0_perturbation() -> dict[str, Any]:
    base_pl = torch.load(DGROUP_10500_CKPT, map_location="cpu", weights_only=False)
    p0 = load_lightweight_policy(DGROUP_10500_CKPT, device="cpu")
    enc_len = int(p0.slow_enc.history_length)
    fast_len = int(p0.fast_enc.history_length)
    h_len = int(p0.history_length)

    val_sets = {
        "rs_old6_val": _sample_val_windows(RS_OLD6_GT_VAL, enc_len, h_len, n_samples=1024, seed=2026),
        "ideal_old6_val": _sample_val_windows(DG_SIM_GT_VAL, enc_len, h_len, n_samples=1024, seed=2027),
    }

    base_feats: dict[str, dict[str, torch.Tensor]] = {}
    for vn, vs in val_sets.items():
        eh, ah, cmd, mt = vs["enc_hist"], vs["act_hist"], vs["cmd"], vs["mask"]
        z_s0 = p0.slow_enc(eh, mt).float()
        z_f0 = p0.fast_enc(eh[:, -fast_len:], mt[:, -fast_len:]).float()
        a0 = p0.actor({"history": ah, "command": cmd, "context": torch.cat([z_s0, z_f0], dim=-1)}).float()
        base_feats[vn] = {"z_s": z_s0, "z_f": z_f0, "a0": a0}

    modules = ("history_encoder", "fast_encoder", "dynamics", "latent_dynamics", "actor")
    out: dict[str, Any] = {}
    for fam in WM_FAMILIES:
        fam_w = {m: [] for m in modules}
        fam_lat = {vn: {"dz_slow_l2": [], "z_slow_cos": [], "dz_fast_l2": [], "z_fast_cos": [], "actor0_mse": [], "actor0_linf": []} for vn in val_sets}
        for s in TRAIN_SEEDS:
            ckpt_p = WM_DIR / f"{fam}_s{s}.pt"
            pl = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            for m in modules:
                d_sq, w_sq = 0.0, 0.0
                for k, v0 in base_pl[m].items():
                    if not torch.is_floating_point(v0):
                        continue
                    v1 = pl[m][k]
                    d_sq += float((v1 - v0).pow(2).sum().item())
                    w_sq += float(v0.pow(2).sum().item())
                fam_w[m].append(100.0 * (d_sq ** 0.5) / max(w_sq ** 0.5, 1e-12))

            p1 = load_lightweight_policy(ckpt_p, device="cpu")
            for vn, vs in val_sets.items():
                eh, ah, cmd, mt = vs["enc_hist"], vs["act_hist"], vs["cmd"], vs["mask"]
                z_s1 = p1.slow_enc(eh, mt).float()
                z_f1 = p1.fast_enc(eh[:, -fast_len:], mt[:, -fast_len:]).float()
                a1 = p1.actor({"history": ah, "command": cmd, "context": torch.cat([z_s1, z_f1], dim=-1)}).float()
                bf = base_feats[vn]
                fam_lat[vn]["dz_slow_l2"].append(float((z_s1 - bf["z_s"]).norm(dim=-1).mean().item()))
                fam_lat[vn]["z_slow_cos"].append(float(F.cosine_similarity(z_s1, bf["z_s"], dim=-1).mean().item()))
                fam_lat[vn]["dz_fast_l2"].append(float((z_f1 - bf["z_f"]).norm(dim=-1).mean().item()))
                fam_lat[vn]["z_fast_cos"].append(float(F.cosine_similarity(z_f1, bf["z_f"], dim=-1).mean().item()))
                fam_lat[vn]["actor0_mse"].append(float((a1 - bf["a0"]).pow(2).mean().item()))
                fam_lat[vn]["actor0_linf"].append(float((a1 - bf["a0"]).abs().max(dim=-1).values.mean().item()))

        out[fam] = {
            "weight_drift_pct": {
                m: {"mean": round(float(np.mean(vs)), 4), "std": round(float(np.std(vs, ddof=0)), 4)}
                for m, vs in fam_w.items()
            },
            "latent_and_actor0": {
                vn: {k: round(float(np.mean(vs)), 6) for k, vs in d.items()}
                for vn, d in fam_lat.items()
            },
        }
    return out


def _eval_it0_worker(args: tuple[str, str, str]) -> dict[str, Any]:
    label, fam, ckpt_path = args
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    rs_cfg = RealStyleSimCfg(enabled=True)
    policy = load_lightweight_policy(Path(ckpt_path), device="cpu")

    tasks = [(c, "omni60", "omni60_switch") for c in HARD_OLD3] + [
        (CONDITION, "steady30", "steady30_bwd04"),
        (CONDITION, "rep30_ss", "rep30_ss_bwd"),
        (CONDITION, "rep30_ss", "rep30_ss_fwd"),
    ]
    models: dict[str, mujoco.MjModel] = {}
    for cond, _, _ in tasks:
        if cond not in models:
            models[cond] = build_acceptance_mjmodel(cond, cfg=rs_cfg, include_visuals=False)

    eps: list[dict[str, Any]] = []
    for cond, suite, reg in tasks:
        res_eps, _ = run_batched_episodes(policy, models[cond], rs_cfg, cond, suite, reg, IT0_SEEDS)
        eps.extend(res_eps)

    old3 = [e for e in eps if e["condition"] in HARD_OLD3]
    tk3 = [e for e in eps if e["condition"] == CONDITION]
    tbwd = [e for e in eps if e["condition"] == CONDITION and e["regime"] == "steady30_bwd04"]
    return {
        "label": label,
        "family": fam,
        "rs_old3_fall_pct": round(100.0 * float(np.mean([e["fell"] for e in old3])), 2),
        "rs_old3_surv_s": round(float(np.mean([e["surv_s"] for e in old3])), 2),
        "rs_tgt_key3_fall_pct": round(100.0 * float(np.mean([e["fell"] for e in tk3])), 2),
        "rs_tgt_bwd30_fall_pct": round(100.0 * float(np.mean([e["fell"] for e in tbwd])), 2),
        "rs_tgt_bwd30_surv_s": round(float(np.mean([e["surv_s"] for e in tbwd])), 2),
        "per_old3_fall": {
            c: round(100.0 * float(np.mean([e["fell"] for e in old3 if e["condition"] == c])), 2)
            for c in HARD_OLD3
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Step 1 Root-Cause Isolation Audit (CPU) ===", flush=True)
    wm_logs = _collect_wm_log_stats()
    drift = _compute_drift_and_actor0_perturbation()

    work = [("D_group_10500", "D_group_10500", str(DGROUP_10500_CKPT))]
    for fam in WM_FAMILIES:
        for s in TRAIN_SEEDS:
            work.append((f"{fam}_s{s}@it0", fam, str(WM_DIR / f"{fam}_s{s}.pt")))

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(13, len(work))) as pool:
        it0_raw = pool.map(_eval_it0_worker, work)

    it0_by_fam: dict[str, Any] = {}
    for fam in ("D_group_10500",) + WM_FAMILIES:
        rows = [r for r in it0_raw if r["family"] == fam]
        it0_by_fam[fam] = {
            "n_ckpts": len(rows),
            "rs_old3_fall_pct_mean": round(float(np.mean([r["rs_old3_fall_pct"] for r in rows])), 2),
            "rs_old3_fall_pct_std_train": round(float(np.std([r["rs_old3_fall_pct"] for r in rows], ddof=0)), 2),
            "rs_old3_surv_s_mean": round(float(np.mean([r["rs_old3_surv_s"] for r in rows])), 2),
            "rs_tgt_key3_fall_pct_mean": round(float(np.mean([r["rs_tgt_key3_fall_pct"] for r in rows])), 2),
            "rs_tgt_bwd30_fall_pct_mean": round(float(np.mean([r["rs_tgt_bwd30_fall_pct"] for r in rows])), 2),
            "rs_tgt_bwd30_surv_s_mean": round(float(np.mean([r["rs_tgt_bwd30_surv_s"] for r in rows])), 2),
            "per_ckpt": rows,
        }

    out = {
        "n_eval_seeds_it0": len(IT0_SEEDS),
        "eval_seeds_it0": IT0_SEEDS,
        "wm_train_logs": wm_logs,
        "weight_and_latent_drift": drift,
        "post_wm_it0_closed_loop": it0_by_fam,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    out_p = AUDIT_DIR / "samedom_root_cause_audit.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n[Done in {out['wall_s']}s] Saved -> {out_p}", flush=True)
    for fam in ("D_group_10500",) + WM_FAMILIES:
        r = it0_by_fam[fam]
        extra = ""
        if fam in drift:
            wd = drift[fam]["weight_drift_pct"]
            ld = drift[fam]["latent_and_actor0"]["rs_old6_val"]
            wl = wm_logs[fam]
            extra = (
                f" | loss0={wl['step0_loss_state']:.4f} gn0={wl['step0_grad_norm_pred']:.3f}"
                f" | dW_fast={wd['fast_encoder']['mean']:.2f}% dz_fast={ld['dz_fast_l2']:.3f}"
                f" a0_mse={ld['actor0_mse']:.5f}"
            )
        print(
            f"  {fam:22s} | it0 Old3={r['rs_old3_fall_pct_mean']:5.1f}%±{r['rs_old3_fall_pct_std_train']:4.1f}%"
            f" | TgtK3={r['rs_tgt_key3_fall_pct_mean']:5.1f}% | TgtBwd30={r['rs_tgt_bwd30_fall_pct_mean']:5.1f}% ({r['rs_tgt_bwd30_surv_s_mean']:.1f}s)"
            f"{extra}",
            flush=True,
        )


if __name__ == "__main__":
    main()
