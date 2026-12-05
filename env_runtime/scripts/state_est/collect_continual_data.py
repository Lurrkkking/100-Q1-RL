"""Collect historical SIM_GT replay and new-regime continual adaptation pools (frozen V3_init).

Creates strictly isolated datasets under ``env_runtime/runs/fewshot_continual/data/``:
  1. ``sim_gt_replay.pt``      : Historical SIM_GT replay across the 6 standard training DR presets
                                 (144 trajs x 500 steps = 72,000 transitions, provenance=SIM_GT).
  2. ``eval_old_gt.pt``        : Strictly disjoint old-regime GT held-out WM eval set (48 trajs).
  3. For each target shift regime (``shift_heavy_6kg_com``, ``shift_weak_0p65_damp``,
     ``shift_ultra_ice_0p15_heavy``):
     - ``target_<name>_train.pt`` : 240 trajs x 500 steps = 120,000 transitions (piecewise multi-cmd
       walking so any prefix 3k/6k/15k/120k covers all motion axes!), storing:
         * ``gt_state_57`` (SIM_GT oracle)
         * ``e3_97d_state_57``, ``e3_97d_conf``, ``e3_97d_valid`` (E3_fusion_97d, ZERO GT input)
         * ``e3_75d_state_57``, ``e3_75d_conf``, ``e3_75d_valid`` (E3_fusion_75d, ZERO GT & ZERO effort)
         * ``enc97`` (deployable noisy 97D sensor frames), ``action``, ``prev_action``, ``command``,
           ``reset``, ``terminated``, ``starts``
       Plus estimation accuracy diagnostics of E3_97d and E3_75d on the shifted regime.
     - ``target_<name>_eval_gt.pt`` : Strictly disjoint 42-traj GT held-out WM eval set.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import tyro
from tensordict import TensorDict

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.algo.q1_learners import add_encoder_sensor_noise
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.scripts.evaluate import EVAL_REGIMES, load_checkpoint_bundle
from q1_supermimic.state_estimation.data import NOISE, SUB, ctrl_index
from q1_supermimic.state_estimation.e1_ekf import quat_wxyz_to_R, so3_exp
from q1_supermimic.state_estimation.e2_learned import build_e2_frames, episode_start_index
from q1_supermimic.state_estimation.q1_kinematics import Q1LegKinematics
from q1_supermimic.state_estimation.runners import (
    load_e2_checkpoint,
    run_e1,
    run_e2,
    run_e3_uncertainty_fusion,
)

# Import helpers from screen_headroom and collect_dataset without duplicating logic
def _load_mod(name: str, rel: str):
    sp = importlib.util.spec_from_file_location(name, str(Path(__file__).resolve().parent / rel))
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    sp.loader.exec_module(mod)
    return mod

_sh = _load_mod("screen_headroom", "screen_headroom.py")
_cd = _load_mod("collect_dataset", "collect_dataset.py")

TARGET_SHIFTS: dict[str, Any] = {
    "shift_heavy_6kg_com": _sh.ShiftSpec(
        "shift_heavy_6kg_com", "ood_heavy_torso_3p5kg",
        torso_mass_override=6.0, torso_pos_override=(0.06, 0.0, 0.18), com_x_override=0.04,
    ),
    "shift_weak_0p65_damp": _sh.ShiftSpec(
        "shift_weak_0p65_damp", "ood_heavy_torso_3p5kg",
        torso_mass_override=2.5, kp_scale_left_leg=0.65, kp_scale_right_leg=0.65,
        effort_scale_left_leg=0.70, effort_scale_right_leg=0.70, extra_leg_damping=0.8,
    ),
    "shift_ultra_ice_0p15_heavy": _sh.ShiftSpec(
        "shift_ultra_ice_0p15_heavy", "ood_heavy_torso_3p5kg",
        friction_override=0.15, torso_mass_override=4.0,
    ),
}

OLD_DR_PRESETS = ["nominal", "friction_low", "friction_high", "torso_payload", "arm_payload", "leg_payload"]


@dataclass
class Cli:
    v3_ckpt: str = "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/q1_fleet_v3_slowfast_10000/checkpoints/checkpoint_it10000.pt"
    e2_97d: str = "env_runtime/runs/state_estimation/e2/e2_tcn_w32.pt"
    e2_75d: str = "env_runtime/runs/state_estimation/e2/e2_tcn_w32_notorque.pt"
    out_dir: str = "env_runtime/runs/fewshot_continual/data"
    device: str = "cuda:0"
    steps: int = 500
    seed: int = 9100


def _yaw_R(yaw: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(yaw), torch.sin(yaw)
    z, o = torch.zeros_like(yaw), torch.ones_like(yaw)
    return torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, o], -1)], -2)


def _add_nominal_sensor_noise(raw_sens: dict[str, torch.Tensor], gt_quat: torch.Tensor, seed: int) -> dict[str, torch.Tensor]:
    """Convert raw simulator substeps into strictly deployable noisy inputs (NO GT keys)."""
    nc = NOISE["nominal"]
    g = torch.Generator().manual_seed(seed)
    B, TS = raw_sens["q"].shape[:2]
    R_gt = quat_wxyz_to_R(gt_quat.double())
    rn = lambda *sh: torch.randn(*sh, generator=g, dtype=torch.float64)
    yaw_off = (torch.rand(B, generator=g, dtype=torch.float64) * 2 - 1) * np.pi
    bias = rn(B, 3) * np.radians(nc.ahrs_bias_deg); bias[:, 2] = 0
    white = rn(B, TS, 3) * np.radians(nc.ahrs_white_deg); white[..., 2] = 0
    R_ahrs = _yaw_R(yaw_off)[:, None] @ R_gt @ so3_exp(bias)[:, None] @ so3_exp(white)
    return {
        "t": torch.arange(TS, dtype=torch.float64)[None].expand(B, TS) * 0.005,
        "q": raw_sens["q"].double() + rn(B, TS, 22) * nc.q_white,
        "dq": raw_sens["dq"].double() + rn(B, TS, 22) * nc.dq_white,
        "tau": raw_sens["tau"].double() + rn(B, TS, 22) * nc.tau_white,
        "gyro": raw_sens["gyro"].double() + rn(B, 1, 3) * nc.gyro_bias + rn(B, TS, 3) * nc.gyro_white,
        "acc": raw_sens["acc"].double() + rn(B, 1, 3) * nc.acc_bias + rn(B, TS, 3) * nc.acc_white,
        "R_ahrs": R_ahrs,
        "action": raw_sens["action"].double(),
        "prev_action": raw_sens["prev_action"].double(),
        "reset_ctrl": raw_sens["reset_ctrl"].bool(),
        "reset_sub": raw_sens["reset_sub"].bool(),
    }


@torch.no_grad()
def rollout_pool(
    bundle,
    spec: Any,
    num_envs: int,
    steps: int,
    seed: int,
    device: str,
    piecewise_cmds: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
    """Collect ``num_envs x steps`` trajectories under ``spec`` with frozen V3_init."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    env_cfg = bundle.env_cfg
    hist_len = bundle.history_length

    cfg = Q1VelocityEnvCfg(
        num_envs=num_envs, physics_dt=env_cfg.physics_dt, decimation=env_cfg.decimation,
        episode_length_s=steps * env_cfg.step_dt + 2.0, use_ideal_pd=env_cfg.use_ideal_pd,
        include_visuals=False, action_scale=env_cfg.action_scale, action_bound=env_cfg.action_bound,
        init_pos_z=env_cfg.init_pos_z, reward=env_cfg.reward,
        dr=Q1DRCfg(enabled=False, eval_preset=spec.dr_preset),
    )
    env = Q1VelocityEnv(cfg, device=device)
    _sh.apply_shift_to_env(env, spec)
    geom_rows = _cd._foot_sphere_geom_rows(env)
    gyro_adr = _cd._sensor_adr(env, "imu_ang_vel")
    acc_adr = _cd._sensor_adr(env, "imu_lin_acc")
    rep_noise = make_q1_gencoord_representation(
        env.default_joint_pos, env.soft_joint_pos_limits, env.fk, env.step_dt, cfg.decimation, device
    )

    regimes = list(EVAL_REGIMES.values())
    gen = torch.Generator(device="cpu").manual_seed(seed + 13)

    def _sample_cmd_row(n: int) -> torch.Tensor:
        lo_x, hi_x = env_cfg.cmd_vx_range
        lo_y, hi_y = env_cfg.cmd_vy_range
        lo_w, hi_w = env_cfg.cmd_wz_range
        c = torch.stack([
            torch.empty(n).uniform_(lo_x, hi_x, generator=gen),
            torch.empty(n).uniform_(lo_y, hi_y, generator=gen),
            torch.empty(n).uniform_(lo_w, hi_w, generator=gen),
        ], -1)
        u = torch.rand(n, generator=gen)
        stand = u < 0.15
        single = (u >= 0.15) & (u < 0.50)
        axis = torch.randint(0, 3, (n,), generator=gen)
        keep = torch.nn.functional.one_hot(axis, 3).float()
        c = torch.where(single[:, None], c * keep, c)
        c[stand] = 0.0
        return c.to(device)

    cmd = torch.zeros((num_envs, 3), device=device)
    for e in range(num_envs):
        cmd[e] = torch.tensor(regimes[e % len(regimes)], device=device)
    env.set_fixed_commands(cmd)
    obs = env.reset()

    def _oa(o): return rep_noise.add_proprio_noise(o["actor"])
    def _oe(o):
        raw = torch.cat([o["actor"], o["motor_torque"], o["imu_accel"]], -1)
        return add_encoder_sensor_noise(raw, rep_noise, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std)

    hist = _oa(obs).unsqueeze(1).repeat(1, hist_len, 1)
    enc_len, fast_len = slow_enc.history_length, fast_enc.history_length
    ctx_int = max(1, slow_enc.cfg.context_update_interval_steps)
    enc_hist = _oe(obs).unsqueeze(1).repeat(1, enc_len, 1)
    enc_mask = torch.zeros((num_envs, enc_len), dtype=torch.bool, device=device)
    enc_mask[:, -1] = True
    z_slow = torch.zeros((num_envs, slow_enc.output_dim), device=device)
    smoother = CausalContextSmoother(num_envs, slow_enc.output_dim, enabled=slow_enc.cfg.context_smoothing_enabled,
                                     beta=slow_enc.cfg.context_smoothing_beta,
                                     num_anchors=slow_enc.cfg.context_smoothing_num_anchors, device=device)
    all_ids = torch.arange(num_envs, device=device)

    keys = ["sens/q", "sens/dq", "sens/tau", "sens/gyro", "sens/acc", "gt/root_pos", "gt/root_quat",
            "gt/root_lin_vel_w", "gt/root_ang_vel_w", "gt/sphere_pos_w", "gt/sphere_vel_w",
            "ctrl/action", "ctrl/prev_action", "ctrl/command", "ctrl/reward_gt", "ctrl/r_track_lin_gt",
            "ctrl/terminated", "ctrl/truncated", "gt/post_full_state"]
    rec: dict[str, list] = {k: [] for k in keys}
    reset_flag = [torch.ones(num_envs, dtype=torch.bool, device=device)]

    for s in range(steps):
        if piecewise_cmds and s > 0 and s % 100 == 0:
            # Every 2.0 s, cycle half envs through canonical eval regimes and half through random cmds
            for e in range(num_envs):
                if e % 2 == 0:
                    cmd[e] = torch.tensor(regimes[(e + s // 100) % len(regimes)], device=device)
            rand_mask = torch.arange(num_envs) % 2 == 1
            cmd[rand_mask] = _sample_cmd_row(int(rand_mask.sum()))
            env.set_fixed_commands(cmd)

        if s % ctx_int == 0:
            z_slow = smoother.push_and_compute(all_ids, slow_enc(enc_hist, enc_mask))
        z_fast = fast_enc(enc_hist[:, -fast_len:], enc_mask[:, -fast_len:])
        actions = actor(TensorDict({"history": hist, "command": cmd, "context": torch.cat([z_slow, z_fast], -1)},
                                   batch_size=[num_envs], device=device))
        next_obs, _, term, trunc = _cd.step_and_record(env, actions, rec, geom_rows, gyro_adr, acc_adr)
        done = (term | trunc).bool()
        reset_flag.append(done.clone())
        na = _oa(next_obs)
        hist = torch.where(done.view(-1, 1, 1), na.unsqueeze(1), torch.cat([hist[:, 1:], na.unsqueeze(1)], 1))
        fn = _oe(next_obs)
        enc_hist = torch.where(done.view(-1, 1, 1), fn.unsqueeze(1), torch.cat([enc_hist[:, 1:], fn.unsqueeze(1)], 1))
        rm = torch.zeros_like(enc_mask); rm[:, -1] = True
        enc_mask = torch.where(done.unsqueeze(-1), rm, torch.cat([enc_mask[:, 1:], torch.ones((num_envs, 1), dtype=torch.bool, device=device)], 1))
        smoother.reset(done)

    def_j = env.default_joint_pos.cpu().clone()
    env.close()

    reset_ctrl = torch.stack(reset_flag[:-1], 1).cpu()
    TS = steps * SUB
    reset_sub = torch.zeros((num_envs, TS), dtype=torch.bool)
    reset_sub[:, ::SUB] = reset_ctrl

    raw_sens = {
        "q": torch.stack(rec["sens/q"], 1).cpu(),
        "dq": torch.stack(rec["sens/dq"], 1).cpu(),
        "tau": torch.stack(rec["sens/tau"], 1).cpu(),
        "gyro": torch.stack(rec["sens/gyro"], 1).cpu(),
        "acc": torch.stack(rec["sens/acc"], 1).cpu(),
        "action": torch.stack(rec["ctrl/action"], 1).cpu(),
        "prev_action": torch.stack(rec["ctrl/prev_action"], 1).cpu(),
        "reset_ctrl": reset_ctrl,
        "reset_sub": reset_sub,
    }
    gt_pack = {
        "gt_state_57": torch.stack(rec["gt/post_full_state"], 1).cpu().float(),
        "gt_quat_sub": torch.stack(rec["gt/root_quat"], 1).cpu(),
        "gt_v_w_sub": torch.stack(rec["gt/root_lin_vel_w"], 1).cpu(),
        "command": torch.stack(rec["ctrl/command"], 1).cpu().float(),
        "terminated": torch.stack(rec["ctrl/terminated"], 1).cpu().bool(),
    }
    return raw_sens, gt_pack, def_j


def pack_dataset(
    raw_sens: dict[str, torch.Tensor],
    gt_pack: dict[str, torch.Tensor],
    def_j: torch.Tensor,
    seed: int,
    *,
    run_estimators: bool,
    kin: Q1LegKinematics | None = None,
    m97=None,
    m75=None,
    device: str = "cuda:0",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    inp = _add_nominal_sensor_noise(raw_sens, gt_pack["gt_quat_sub"], seed=seed)
    enc97 = build_e2_frames(inp, def_j, use_torque=True).float()
    starts = episode_start_index(inp["reset_ctrl"]).long()

    out: dict[str, torch.Tensor] = {
        "gt_state_57": gt_pack["gt_state_57"].float(),
        "enc97": enc97,
        "actor72": enc97[..., :72].clone(),
        "action": raw_sens["action"].float(),
        "prev_action": raw_sens["prev_action"].float(),
        "command": gt_pack["command"].float(),
        "reset": inp["reset_ctrl"].bool(),
        "terminated": gt_pack["terminated"].bool(),
        "starts": starts,
    }
    diag: dict[str, Any] = {
        "n_trajs": int(enc97.shape[0]),
        "steps": int(enc97.shape[1]),
        "n_transitions": int(enc97.shape[0] * enc97.shape[1]),
        "term_count": int(gt_pack["terminated"].sum()),
    }

    if run_estimators:
        assert kin is not None and m97 is not None and m75 is not None
        assert all("gt" not in k for k in inp.keys())
        b_e1 = run_e1(kin, inp, contact_mode="kin")
        b_e2_97 = run_e2(m97, kin, inp, def_j, use_torque=True, device=device, tag="E2-w32-97d")
        b_e2_75 = run_e2(m75, kin, inp, def_j, use_torque=False, device=device, tag="E2-w32-75d")
        b_e3_97 = run_e3_uncertainty_fusion(b_e1, b_e2_97, inp, tag="E3-fusion-97d")
        b_e3_75 = run_e3_uncertainty_fusion(b_e1, b_e2_75, inp, tag="E3-fusion-75d")

        # Measure estimation accuracy on this new shifted regime for full transparency
        ci = ctrl_index(enc97.shape[1])
        R_gt_c = quat_wxyz_to_R(gt_pack["gt_quat_sub"][:, ci].double())
        v_gt_b = (R_gt_c.transpose(-1, -2) @ gt_pack["gt_v_w_sub"][:, ci].double().unsqueeze(-1)).squeeze(-1)
        m_valid = (~inp["reset_ctrl"]) & (~gt_pack["terminated"]); m_valid[:, 0] = False

        for tag, b in [("e3_97d", b_e3_97), ("e3_75d", b_e3_75)]:
            out[f"{tag}_state_57"] = b.full_state_57.float()
            out[f"{tag}_conf"] = b.confidence.float()
            out[f"{tag}_valid"] = b.overall_valid().bool()
            err = (b.v_b - v_gt_b)[m_valid]
            hz = (b.full_state_57[..., 2] - gt_pack["gt_state_57"][..., 2].double())[m_valid]
            diag[f"{tag}_vxy_rmse"] = round(float(err[:, :2].norm(dim=-1).pow(2).mean().sqrt()), 4)
            diag[f"{tag}_vz_rmse"] = round(float(err[:, 2].pow(2).mean().sqrt()), 4)
            diag[f"{tag}_height_mm"] = round(float(hz.pow(2).mean().sqrt() * 1e3), 2)
            diag[f"{tag}_valid_frac"] = round(float(b.overall_valid().float().mean()), 4)

    return out, diag


def _concat_packs(packs: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {k: torch.cat([p[k] for p in packs], 0) for k in packs[0]}


def main(cli: Cli) -> None:
    t0 = time.time()
    out_dir = Path(cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_checkpoint_bundle(Path(cli.v3_ckpt), device=cli.device)
    kin = Q1LegKinematics()
    m97, _ = load_e2_checkpoint(cli.e2_97d, device=cli.device)
    m75, _ = load_e2_checkpoint(cli.e2_75d, device=cli.device)
    summary: dict[str, Any] = {}

    # 1. Historical SIM_GT replay bank (6 standard DR presets x 24 trajs = 144 trajs = 72,000 transitions)
    p_hist = out_dir / "sim_gt_replay.pt"
    if not p_hist.exists():
        packs = []
        for pi, pname in enumerate(OLD_DR_PRESETS):
            raw, gtp, def_j = rollout_pool(bundle, _sh.ShiftSpec(pname, pname), 24, cli.steps, cli.seed + pi, cli.device, piecewise_cmds=True)
            pk, _ = pack_dataset(raw, gtp, def_j, cli.seed + 100 + pi, run_estimators=False)
            packs.append(pk)
        hist_ds = _concat_packs(packs)
        torch.save(hist_ds, p_hist)
        summary["sim_gt_replay"] = {"n_trajs": int(hist_ds["gt_state_57"].shape[0]), "transitions": int(hist_ds["gt_state_57"].shape[0] * cli.steps)}
        print(f"[saved] {p_hist} {summary['sim_gt_replay']}", flush=True)

    # 2. Disjoint Old-regime GT held-out eval set (nominal, friction_low, torso_payload x 16 = 48 trajs)
    p_ev_old = out_dir / "eval_old_gt.pt"
    if not p_ev_old.exists():
        packs = []
        for pi, pname in enumerate(["nominal", "friction_low", "torso_payload"]):
            raw, gtp, def_j = rollout_pool(bundle, _sh.ShiftSpec(pname, pname), 16, cli.steps, cli.seed + 500 + pi, cli.device, piecewise_cmds=True)
            pk, _ = pack_dataset(raw, gtp, def_j, cli.seed + 600 + pi, run_estimators=False)
            packs.append(pk)
        ev_old = _concat_packs(packs)
        torch.save(ev_old, p_ev_old)
        summary["eval_old_gt"] = {"n_trajs": int(ev_old["gt_state_57"].shape[0])}
        print(f"[saved] {p_ev_old} {summary['eval_old_gt']}", flush=True)

    # 3. Target shift regimes: 240-traj (120k transitions) train pool + 42-traj disjoint GT eval set
    for ti, (tname, spec) in enumerate(TARGET_SHIFTS.items()):
        p_tr = out_dir / f"target_{tname}_train.pt"
        p_ev = out_dir / f"target_{tname}_eval_gt.pt"
        if not p_tr.exists():
            tt = time.time()
            # Collect in 2 chunks of 120 envs to keep GPU memory light and fast
            raws, gtps = [], []
            for ci_c in range(2):
                r_c, g_c, def_j = rollout_pool(bundle, spec, 120, cli.steps, cli.seed + 1000 * (ti + 1) + 50 * ci_c, cli.device, piecewise_cmds=True)
                raws.append(r_c); gtps.append(g_c)
            raw = _concat_packs(raws); gtp = _concat_packs(gtps)
            tr_ds, diag = pack_dataset(raw, gtp, def_j, cli.seed + 2000 * (ti + 1), run_estimators=True, kin=kin, m97=m97, m75=m75, device=cli.device)
            torch.save({"data": tr_ds, "diag": diag}, p_tr)
            summary[f"{tname}_train"] = diag
            print(f"[saved] {p_tr} ({time.time()-tt:.1f}s) diag={diag}", flush=True)
        if not p_ev.exists():
            raw, gtp, def_j = rollout_pool(bundle, spec, 42, cli.steps, cli.seed + 5000 + 100 * ti, cli.device, piecewise_cmds=True)
            ev_ds, diag_e = pack_dataset(raw, gtp, def_j, cli.seed + 6000 + 100 * ti, run_estimators=False)
            torch.save(ev_ds, p_ev)
            summary[f"{tname}_eval_gt"] = diag_e
            print(f"[saved] {p_ev} {diag_e}", flush=True)

    json.dump(summary, open(out_dir / "collection_summary.json", "w"), indent=2)
    print(f"All continual pools ready in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Cli))
