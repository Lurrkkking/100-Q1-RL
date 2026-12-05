"""Mandatory comprehensive benchmark for E0 / E1 / E2 / E3 on identical held-out trajectories.

Evaluates strictly against Simulator GT and computes exact V3 task reward fidelity via
``compute_q1_task_reward``. Never uses GT as runtime input (except explicitly labelled
``*_oracle`` simulation diagnostic upper bounds).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import tyro

from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle
from q1_supermimic.state_estimation.data import (
    EXTREME_PRESETS,
    HELDOUT_PRESETS,
    ID_PRESETS,
    SUB,
    ctrl_index,
    load_run,
)
from q1_supermimic.state_estimation.metrics import compute_estimation_metrics, compute_reward_fidelity
from q1_supermimic.state_estimation.q1_kinematics import Q1LegKinematics
from q1_supermimic.state_estimation.runners import (
    benchmark_cpu_latency,
    load_e2_checkpoint,
    run_e0,
    run_e1,
    run_e2,
    run_e3_learned_contact_ekf,
    run_e3_uncertainty_fusion,
)


@dataclass
class Cli:
    data_dir: str = "env_runtime/runs/state_estimation/dataset_v1"
    e2_w32: str = "env_runtime/runs/state_estimation/e2/e2_tcn_w32.pt"
    e2_w16: str = "env_runtime/runs/state_estimation/e2/e2_tcn_w16.pt"
    e2_notq: str = "env_runtime/runs/state_estimation/e2/e2_tcn_w32_notorque.pt"
    v3_ckpt: str = "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/q1_fleet_v3_slowfast_10000/checkpoints/checkpoint_it10000.pt"
    out_json: str = "env_runtime/runs/state_estimation/benchmark_results.json"
    device: str = "cuda:0"


def _concat_runs(items: list[tuple[dict, dict, dict, dict]]):
    """Concatenate multiple (inp, gt, ma, meta) slices along batch dim 0."""
    inp = {k: torch.cat([x[0][k] for x in items], 0) for k in items[0][0]}
    gt = {k: torch.cat([x[1][k] for x in items], 0) for k in items[0][1]}
    cmd = torch.cat([x[2]["command"] for x in items], 0)
    return inp, gt, cmd, items[0][3]


def _slice_run(path: Path, noise: str, split_filter: set[str], max_envs: int | None = None, seed: int = 101):
    inp, gt, ma, meta = load_run(path, noise=noise, seed=seed)
    idx = [i for i, s in enumerate(ma["split"]) if s in split_filter]
    if max_envs is not None:
        idx = idx[:max_envs]
    sel = torch.tensor(idx, dtype=torch.long)
    inp_s = {k: v[sel] for k, v in inp.items()}
    gt_s = {k: v[sel] for k, v in gt.items()}
    ma_s = {"command": ma["command"][sel], "cmd_mode": ma["cmd_mode"][sel]}
    return inp_s, gt_s, ma_s, meta


def _gt_at_ctrl(gt: dict[str, torch.Tensor], T_ctrl: int) -> dict[str, torch.Tensor]:
    ci = ctrl_index(T_ctrl)
    return {
        "root_pos": gt["root_pos"][:, ci],
        "quat": gt["quat"][:, ci],
        "R": gt["R"][:, ci],
        "v_w": gt["v_w"][:, ci],
        "v_b": gt["v_b"][:, ci],
        "w_b": gt["w_b"][:, ci],
        "foot_contact": gt["foot_contact"][:, ci],
        "foot_slip": gt["foot_slip"][:, ci],
        "post_full_state": gt["post_full_state"],
        "terminated": gt["terminated"],
    }


def eval_group(
    name: str,
    inp: dict[str, torch.Tensor],
    gt: dict[str, torch.Tensor],
    cmd: torch.Tensor,
    meta: dict,
    kin: Q1LegKinematics,
    models: dict[str, Any],
    reward_ctx: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    T = inp["q"].shape[1] // SUB
    gt_c = _gt_at_ctrl(gt, T)
    def_j = torch.tensor(meta["default_joint_pos"])
    mass = float(meta["robot_mass_kg"])

    bundles: dict[str, Any] = {}
    bundles["E0_kin_raw"] = run_e0(kin, inp, contact_mode="kin", lpf_alpha=1.0, robot_mass=mass)
    bundles["E0_kin_lpf"] = run_e0(kin, inp, contact_mode="kin", lpf_alpha=0.1, robot_mass=mass)
    bundles["E0_oracle"] = run_e0(
        kin, inp, contact_mode="oracle", lpf_alpha=0.1, robot_mass=mass,
        oracle_contact=gt["foot_contact"].double(),
    )
    bundles["E1_ckf"] = run_e1(kin, inp, contact_mode="kin", robot_mass=mass)
    bundles["E1_oracle"] = run_e1(
        kin, inp, contact_mode="oracle", robot_mass=mass,
        oracle_contact=gt["foot_contact"].double(), tag="E1-oracle",
    )
    bundles["E2_w32_97d"] = run_e2(models["w32"], kin, inp, def_j, use_torque=True, device=device, tag="E2-w32-97d")
    bundles["E2_w16_97d"] = run_e2(models["w16"], kin, inp, def_j, use_torque=True, device=device, tag="E2-w16-97d")
    bundles["E2_w32_75d"] = run_e2(models["notq"], kin, inp, def_j, use_torque=False, device=device, tag="E2-w32-75d")
    bundles["E3_lcontact_ekf"] = run_e3_learned_contact_ekf(
        models["w32"], kin, inp, def_j, use_torque=True, device=device, tag="E3-lcontact-EKF"
    )
    bundles["E3_fusion_97d"] = run_e3_uncertainty_fusion(
        bundles["E1_ckf"], bundles["E2_w32_97d"], inp, tag="E3-fusion-97d"
    )
    bundles["E3_fusion_75d"] = run_e3_uncertainty_fusion(
        bundles["E1_ckf"], bundles["E2_w32_75d"], inp, tag="E3-fusion-75d"
    )

    out: dict[str, Any] = {"n_trajs": int(inp["q"].shape[0]), "steps_per_traj": T, "estimators": {}}
    for ename, b in bundles.items():
        em = compute_estimation_metrics(b, gt_c, cmd, inp["reset_ctrl"])
        rf = compute_reward_fidelity(
            b.full_state_57, gt_c["post_full_state"], inp["action"], inp["prev_action"],
            cmd, inp["reset_ctrl"], gt_c["terminated"],
            fk=reward_ctx["fk"],
            default_joint_pos=reward_ctx["default_joint_pos"],
            soft_joint_pos_limits=reward_ctx["soft_joint_pos_limits"],
            posture_weights=reward_ctx["posture_weights"],
            reward_cfg=reward_ctx["reward_cfg"],
            dt=0.02,
            device=device,
        )
        out["estimators"][ename] = {
            "version": b.estimator_version,
            "deployable": b.metadata.get("deployable", True),
            "requires_effort": b.metadata.get("requires_effort", False),
            "metrics": em,
            "reward_fidelity": rf,
        }
    return out


def main(cli: Cli) -> None:
    t_start = time.time()
    dd = Path(cli.data_dir)
    kin = Q1LegKinematics()
    m_w32, b32 = load_e2_checkpoint(cli.e2_w32, device=cli.device)
    m_w16, b16 = load_e2_checkpoint(cli.e2_w16, device=cli.device)
    m_notq, bnq = load_e2_checkpoint(cli.e2_notq, device=cli.device)
    models = {"w32": m_w32, "w16": m_w16, "notq": m_notq}

    # Build lightweight 1-env Q1VelocityEnv strictly to reuse exact FK & reward config
    v3_bundle = load_checkpoint_bundle(Path(cli.v3_ckpt), device=cli.device)
    env_cfg = v3_bundle.env_cfg
    tmp_cfg = Q1VelocityEnvCfg(
        num_envs=1, physics_dt=env_cfg.physics_dt, decimation=env_cfg.decimation,
        use_ideal_pd=env_cfg.use_ideal_pd, include_visuals=False,
        action_scale=env_cfg.action_scale, action_bound=env_cfg.action_bound,
        init_pos_z=env_cfg.init_pos_z, reward=env_cfg.reward,
    )
    tmp_env = Q1VelocityEnv(tmp_cfg, device=cli.device)
    reward_ctx = {
        "fk": tmp_env.fk,
        "default_joint_pos": tmp_env.default_joint_pos,
        "soft_joint_pos_limits": tmp_env.soft_joint_pos_limits,
        "posture_weights": tmp_env.posture_weights,
        "reward_cfg": env_cfg.reward,
    }

    # Define evaluation groups (all strictly held-out trajectories!)
    groups: list[tuple[str, list[tuple[str, str, set[str], int | None]]]] = [
        ("id_test_clean", [(f"{p}__{v}.pt", "clean", {"test"}, None) for p in ID_PRESETS for v in ("clean", "noisy")]),
        ("id_test_nominal_noise", [(f"{p}__{v}.pt", "nominal", {"test"}, None) for p in ID_PRESETS for v in ("clean", "noisy")]),
        ("id_test_heavy_noise", [(f"{p}__{v}.pt", "heavy", {"test"}, None) for p in ID_PRESETS for v in ("clean", "noisy")]),
        ("dynswitch_nominal_noise", [(f"{p}__{v}.pt", "nominal", {"test_dynswitch"}, None)
                                     for p in ("nominal", "friction_low", "torso_payload") for v in ("clean", "noisy")]),
        ("heldout_low_friction", [(f"heldout_low_friction__{v}.pt", "nominal", {"test_ood"}, 28) for v in ("clean", "noisy")]),
        ("heldout_heavy_combined", [(f"heldout_heavy_combined__{v}.pt", "nominal", {"test_ood"}, 28) for v in ("clean", "noisy")]),
        ("ood_ice_friction", [(f"ood_ice_friction__{v}.pt", "nominal", {"test_ood"}, 28) for v in ("clean", "noisy")]),
        ("ood_ice_heavy_noise", [(f"ood_ice_friction__{v}.pt", "heavy", {"test_ood"}, 28) for v in ("clean", "noisy")]),
        ("ood_heavy_torso_3p5kg", [(f"ood_heavy_torso_3p5kg__{v}.pt", "nominal", {"test_ood"}, 28) for v in ("clean", "noisy")]),
        ("ood_asym_limb_heavy", [(f"ood_asym_limb_heavy__{v}.pt", "nominal", {"test_ood"}, 28) for v in ("clean", "noisy")]),
        ("ood_extreme_combined", [(f"ood_extreme_combined__{v}.pt", "nominal", {"test_ood"}, 28) for v in ("clean", "noisy")]),
    ]

    results: dict[str, Any] = {
        "e2_params": {"w32_97d": b32["n_params"], "w16_97d": b16["n_params"], "w32_75d": bnq["n_params"]},
        "groups": {},
    }

    for gname, specs in groups:
        tg = time.time()
        items = [_slice_run(dd / fn, nz, sp, max_envs=mx) for fn, nz, sp, mx in specs]
        inp, gt, cmd, meta = _concat_runs(items)
        results["groups"][gname] = eval_group(gname, inp, gt, cmd, meta, kin, models, reward_ctx, cli.device)
        e_tab = results["groups"][gname]["estimators"]
        summary = " | ".join(
            f"{k}:{e_tab[k]['metrics']['vxy_rmse']:.3f}"
            for k in ("E0_kin_lpf", "E1_ckf", "E2_w32_97d", "E2_w32_75d", "E3_fusion_97d")
        )
        print(f"[{gname}] n={inp['q'].shape[0]} ({time.time()-tg:.1f}s) vxy_rmse: {summary}", flush=True)

    # CPU single-thread inference latency
    results["cpu_latency_ms"] = benchmark_cpu_latency(kin, m_w32, m_w16, m_notq)
    print("CPU latency [ms]:", results["cpu_latency_ms"], flush=True)

    out_p = Path(cli.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_p} in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Cli))
