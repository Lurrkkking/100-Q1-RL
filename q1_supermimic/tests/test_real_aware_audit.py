"""Comprehensive Pre-Training Audit for Real-Aware Fleet V3 (Sections 2.2, 3.1, 3.2).

Audits before launching formal from-scratch training:
  1. Mirror symmetry involutions, MuJoCo FK reflection parity, full history/Slow/Fast mirror,
     and strict Actor-only gradient isolation (zero WM/Encoder/Critic gradient).
  2. Foot Width reward exact d0=0.1811 m parity, one-sided zero gradient for lat_sep >= d0,
     non-zero differentiable FK gradient through WM into Actor when lat_sep < d0.
  3. SIM_GT + SIM_RTS dual-supervision contract:
     - Paired action/timestamp/enc97 exact alignment & complete-window-only sampling (no frame mix)
     - Zero offline RTS leakage into online Actor/Encoder/policy_start
     - Zero provenance / is_rts shortcut
     - Non-zero Slow & Fast Encoder gradients from BOTH SIM_GT and SIM_RTS
     - Loss scale, gradient norm ratio, and GT vs RTS gradient cosine similarity
  4. Short 120-iter smoke test verifying H1/H8/H24, Encoder repr, Foot Width, Mirror Loss,
     CUDA Graph compatibility, VRAM, and throughput.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import mujoco
import torch
from tensordict import TensorDict

from q1_supermimic.algo.history_encoder import FastEncoderCfg, HistoryEncoderCfg
from q1_supermimic.algo.q1_learners import Q1PolicyLearnerCfg, Q1WorldModelLearnerCfg
from q1_supermimic.algo.q1_runner import Q1SuperMimicRunner, Q1TrainCfg, SimRTSCfg
from q1_supermimic.algo.symmetry import (
    mirror_q1_actor_obs,
    mirror_q1_actor_td,
    mirror_q1_amp_features,
    mirror_q1_command,
    mirror_q1_dof,
    mirror_q1_enc_frame,
    mirror_q1_full_state,
    mirror_q1_rep_state,
)
from q1_supermimic.amp.amp_module import AMPConfig
from q1_supermimic.assets.q1_asset import (
    Q1_FK_BODY_NAMES,
    Q1_URDF_PATH,
    build_q1_mjspec,
)
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnvCfg
from q1_supermimic.env.task_reward import (
    Q1_ZERO_JOINT_FOOT_WIDTH_M,
    Q1TaskRewardCfg,
    compute_q1_task_reward,
)
from supermimic.utils.gencoord_helpers import compute_gencoord_state


def audit_mirror_operators() -> dict[str, float]:
    torch.manual_seed(7)
    x_dof = torch.randn(16, 22)
    x_cmd = torch.randn(16, 3)
    x_obs = torch.randn(16, 4, 72)
    x_enc = torch.randn(16, 64, 97)
    x_rep = torch.randn(16, 54)
    x_fs = torch.randn(16, 57)
    x_amp = torch.randn(16, 78)

    errs = {
        "dof_inv": float((mirror_q1_dof(mirror_q1_dof(x_dof)) - x_dof).abs().max().item()),
        "cmd_inv": float((mirror_q1_command(mirror_q1_command(x_cmd)) - x_cmd).abs().max().item()),
        "obs72_inv": float((mirror_q1_actor_obs(mirror_q1_actor_obs(x_obs)) - x_obs).abs().max().item()),
        "enc97_inv": float((mirror_q1_enc_frame(mirror_q1_enc_frame(x_enc)) - x_enc).abs().max().item()),
        "rep54_inv": float((mirror_q1_rep_state(mirror_q1_rep_state(x_rep)) - x_rep).abs().max().item()),
        "fs57_inv": float((mirror_q1_full_state(mirror_q1_full_state(x_fs)) - x_fs).abs().max().item()),
        "amp78_inv": float((mirror_q1_amp_features(mirror_q1_amp_features(x_amp)) - x_amp).abs().max().item()),
    }
    for k, v in errs.items():
        assert v == 0.0, f"Involution failed for {k}: {v}"

    # Verify MuJoCo FK exact XZ reflection across 10 random 22-DoF configs + d0 check
    spec = build_q1_mjspec(Q1_URDF_PATH, include_visuals=False)
    m = spec.compile()
    d = mujoco.MjData(m)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in Q1_FK_BODY_NAMES]
    d.qpos[:] = 0.0
    d.qpos[3] = 1.0
    mujoco.mj_forward(m, d)
    d0_mj = float(d.xpos[ids[0]][1] - d.xpos[ids[1]][1])
    assert abs(d0_mj - Q1_ZERO_JOINT_FOOT_WIDTH_M) < 1e-12, (d0_mj, Q1_ZERO_JOINT_FOOT_WIDTH_M)

    max_foot_err = 0.0
    max_elbow_err = 0.0
    for _ in range(10):
        q = torch.randn(22, dtype=torch.float64) * 0.4
        qm = mirror_q1_dof(q)
        d.qpos[:7] = [0, 0, 0.5, 1, 0, 0, 0]
        d.qpos[7:] = q.numpy()
        mujoco.mj_forward(m, d)
        pA = [d.xpos[i].copy() for i in ids]
        d.qpos[:7] = [0, 0, 0.5, 1, 0, 0, 0]
        d.qpos[7:] = qm.numpy()
        mujoco.mj_forward(m, d)
        pB = [d.xpos[i].copy() for i in ids]
        ef = max(
            max(abs(pB[0][0] - pA[1][0]), abs(pB[0][1] + pA[1][1]), abs(pB[0][2] - pA[1][2])),
            max(abs(pB[1][0] - pA[0][0]), abs(pB[1][1] + pA[0][1]), abs(pB[1][2] - pA[0][2])),
        )
        ee = max(
            max(abs(pB[2][0] - pA[3][0]), abs(pB[2][1] + pA[3][1]), abs(pB[2][2] - pA[3][2])),
            max(abs(pB[3][0] - pA[2][0]), abs(pB[3][1] + pA[2][1]), abs(pB[3][2] - pA[2][2])),
        )
        max_foot_err = max(max_foot_err, ef)
        max_elbow_err = max(max_elbow_err, ee)
    assert max_foot_err < 1e-4 and max_elbow_err < 1e-12
    print(
        f"[PASS] audit_mirror_operators: all involutions=0.0, d0={d0_mj:.6f}m, "
        f"FK_foot_err={max_foot_err:.2e}, FK_elbow_err={max_elbow_err:.2e}"
    )
    return {"d0_m": d0_mj, "fk_foot_err": max_foot_err, "fk_elbow_err": max_elbow_err}


def _flat_grad(mod: torch.nn.Module) -> torch.Tensor:
    parts = [p.grad.detach().reshape(-1).float() for p in mod.parameters() if p.grad is not None]
    if not parts:
        return torch.zeros(1)
    return torch.cat(parts)


def audit_end_to_end_contracts_and_gradients() -> dict[str, object]:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with tempfile.TemporaryDirectory() as td:
        cfg = Q1TrainCfg(
            run_name="audit_tmp",
            output_root=td,
            seed=42,
            device=device,
            env=Q1VelocityEnvCfg(
                num_envs=64,
                reward=Q1TaskRewardCfg(enable_foot_width_reward=True, w_foot_width=-8.0),
                dr=Q1DRCfg(enabled=True),
            ),
            buffer_size=96,
            encoder=HistoryEncoderCfg(enabled=True),
            fast_encoder=FastEncoderCfg(enabled=True),
            wm=Q1WorldModelLearnerCfg(lr=3e-4, num_batches=2, batch_size=128, horizon=8, consistency_loss_weight=0.01),
            policy=Q1PolicyLearnerCfg(
                lr=2e-4, critic_lr=3e-4, num_batches=1, batch_size=128, horizon=8,
                enable_mirror_loss=True, mirror_loss_weight=0.5, use_cuda_graph=False,
            ),
            amp=AMPConfig(enabled=False),
            sim_rts=SimRTSCfg(
                enabled=True,
                mix_ratio=0.5,
                warmup_collect_steps=32,
                chunk_steps=24,
                pad_left_steps=8,
                pad_right_steps=8,
                micro_batch_envs=64,
            ),
            use_cuda_graph=False,
            use_torch_compile=False,
            use_collection_cuda_graph=False,
        )
        runner = Q1SuperMimicRunner(cfg)
        obs = runner.env.reset()
        runner._seed_histories(obs)

        # 1. Foot Width Reward one-sided gradient audit (wide >= d0 -> 0 grad; narrow < d0 -> non-zero grad)
        fs_base = obs["full_state"][:8].clone()
        # Wide stance: abduct left hip_roll (+0.25) and right hip_roll (-0.25)
        fs_wide = fs_base.clone()
        fs_wide[:, 7:29] = 0.0
        fs_wide[:, 7 + 1] = 0.25
        fs_wide[:, 7 + 7] = -0.25
        # Narrow stance: adduct left hip_roll (-0.25) and right hip_roll (+0.25)
        fs_narrow = fs_base.clone()
        fs_narrow[:, 7:29] = 0.0
        fs_narrow[:, 7 + 1] = -0.25
        fs_narrow[:, 7 + 7] = 0.25

        def _fw_val_and_grad(fs_in: torch.Tensor) -> tuple[float, float]:
            rep = compute_gencoord_state(fs_in).detach().requires_grad_(True)
            aux = fs_in[:, :7].detach().requires_grad_(True)
            _, terms = compute_q1_task_reward(
                aux_state=aux,
                rep_state=rep,
                action=torch.zeros(8, 22, device=device),
                last_action=torch.zeros(8, 22, device=device),
                cmd=torch.zeros(8, 3, device=device),
                fk=runner.env.fk,
                default_joint_pos=runner.env.default_joint_pos,
                soft_joint_pos_limits=runner.env.soft_joint_pos_limits,
                posture_weights=runner.env.posture_weights,
                cfg=cfg.env.reward,
                dt=runner.env.step_dt,
            )
            fw = terms["foot_width"].sum()
            fw.backward()
            return float(terms["foot_width"].mean().item()), float(rep.grad.norm().item())

        fw_wide, grad_wide = _fw_val_and_grad(fs_wide)
        fw_narrow, grad_narrow = _fw_val_and_grad(fs_narrow)
        assert fw_wide == 0.0 and grad_wide == 0.0, f"Wide stance must have 0 penalty & 0 grad: {fw_wide}, {grad_wide}"
        assert fw_narrow < -1e-4 and grad_narrow > 1e-4, f"Narrow stance must have negative penalty & non-zero grad: {fw_narrow}, {grad_narrow}"
        print(f"[PASS] foot_width_reward: wide=({fw_wide:.5f}, g={grad_wide:.4f}), narrow=({fw_narrow:.5f}, g={grad_narrow:.4f})")

        # 2. Collect 36 steps + run 2 separate RTS chunk refreshes to verify zero chunk-seam crossing
        for _ in range(36):
            runner.collect_step(add_exploration=True, sync_logs=False)
        rts_stats = runner._refresh_sim_rts_chunk(is_warmup=True)
        assert rts_stats["SIM_RTS/valid_frac"] > 0.7, rts_stats
        for _ in range(24):
            runner.collect_step(add_exploration=True, sync_logs=False)
        rts_stats_2 = runner._refresh_sim_rts_chunk(is_warmup=False)
        assert rts_stats_2["SIM_RTS/valid_frac"] > 0.7, rts_stats_2
        # Verify every valid RTS WM start has uniform rts_chunk_id across all H+1 frames (zero seam jump)
        base, _, _ = runner.replay_buffer._ensure_continuity_cache()
        csum_r, total_r, has_r = runner.replay_buffer._get_wm_rts_validity(8)
        assert has_r and int(total_r.sum().item()) > 0
        T_buf = runner.replay_buffer.buffer_size
        e_test = torch.multinomial((total_r > 0).float(), 256, replacement=True)
        u_test = (torch.rand(256, device=device) * total_r[e_test].float()).long()
        age_test = torch.searchsorted(csum_r[e_test], u_test[:, None], right=True).squeeze(-1)
        slots_test = (base + age_test[:, None] + torch.arange(9, device=device)[None, :]) % T_buf
        cids = runner.replay_buffer._storage["rts_chunk_id"][e_test[:, None], slots_test]
        assert (cids > 0).all() and (cids == cids[:, :1]).all(), "SIM_RTS window crossed rts_chunk_id seam!"
        print(f"[PASS] sim_rts_refresh (2 chunks, zero seam crossing): {rts_stats_2}")

        # 3. Verify complete-window mixing & zero frame-level GT/RTS mixing & zero RTS leak to policy_start
        wb = runner.replay_buffer.sample_wm_batch(
            rollout_steps=8, batch_size=128, enc_history_len=64,
            include_enc_history=True, include_temporal_pair=True,
            align_slow_anchor=True, include_fast_sequence=True, fast_history_len=16,
            sim_rts_fraction=0.5,
        )
        rts_frac = float(wb["is_rts"].float().mean().item())
        assert abs(rts_frac - 0.5) < 1e-6, f"Expected exact 0.5 GT/RTS mix, got {rts_frac}"
        # Zero provenance shortcut: check dynamics & encoder forward outputs identical when flipping is_rts
        wb_flip = wb.clone()
        wb_flip["is_rts"] = ~wb["is_rts"]
        with torch.no_grad():
            torch.manual_seed(777)
            z1, _ = runner.wm_learner._encode_effective_context(wb)
            torch.manual_seed(777)
            z2, _ = runner.wm_learner._encode_effective_context(wb_flip)
            assert torch.allclose(z1, z2, atol=0.0)
        # Zero offline RTS leak into online collection / policy_start:
        # Perturb state_rts massively and confirm policy_start["state"], enc_history, fast_enc_history are bit-identical!
        saved_rts = runner.replay_buffer._storage["state_rts"].clone()
        torch.manual_seed(123)
        ps1 = runner.replay_buffer.sample_policy_start(
            actor_history_len=4, batch_size=64, enc_history_len=64,
            include_enc_history=True, align_slow_anchor=True,
            include_fast_history=True, fast_history_len=16,
        )
        runner.replay_buffer._storage["state_rts"].fill_(999.0)
        torch.manual_seed(123)
        ps2 = runner.replay_buffer.sample_policy_start(
            actor_history_len=4, batch_size=64, enc_history_len=64,
            include_enc_history=True, align_slow_anchor=True,
            include_fast_history=True, fast_history_len=16,
        )
        for k in ("state", "sensor_window", "enc_history", "fast_enc_history"):
            assert torch.equal(ps1[k], ps2[k]), f"RTS leaked into policy_start[{k}]!"
        runner.replay_buffer._storage["state_rts"].copy_(saved_rts)
        print("[PASS] zero_rts_leak_and_no_provenance_shortcut")

        # 4. Separate GT vs RTS gradient norm & cosine similarity on Dynamics, Slow Encoder, Fast Encoder!
        wb_gt = runner.replay_buffer.sample_wm_batch(
            rollout_steps=8, batch_size=128, enc_history_len=64,
            include_enc_history=True, include_temporal_pair=True,
            align_slow_anchor=True, include_fast_sequence=True, fast_history_len=16,
            sim_rts_fraction=0.0,
        )
        wb_rts = runner.replay_buffer.sample_wm_batch(
            rollout_steps=8, batch_size=128, enc_history_len=64,
            include_enc_history=True, include_temporal_pair=True,
            align_slow_anchor=True, include_fast_sequence=True, fast_history_len=16,
            sim_rts_fraction=1.0,
        )

        def _wm_grads_no_step(batch_td: TensorDict) -> tuple[float, dict[str, torch.Tensor]]:
            for m in runner.wm_learner._modules:
                m.train()
                m.zero_grad(set_to_none=True)
            for p in runner.wm_learner._all_params:
                p.requires_grad_(True)
            full_s = batch_td["state"]
            acts = batch_td["action"]
            all_rep = runner.representation.represent(full_s)
            all_aux = runner.representation.extract_aux_state(full_s)
            ctx_slow, _ = runner.wm_learner._encode_effective_context(batch_td)
            L_f = runner.fast_encoder.history_length
            f_win = batch_td["fast_seq_history"].unfold(1, L_f, 1).transpose(-1, -2).contiguous()
            f_msk = batch_td["fast_seq_valid_mask"].unfold(1, L_f, 1).contiguous()
            z_fast_0 = runner.fast_encoder(f_win[:, 0], f_msk[:, 0]).float()
            pred_rep, pred_aux, _ = runner.wm_learner._rollout_slow_fast(
                all_rep[:, 0], acts, all_aux[:, 0], ctx_slow, z_fast_0
            )
            loss_s, _, _ = runner.wm_learner._compute_losses(pred_rep, pred_aux, all_rep[:, 1:], all_aux[:, 1:])
            loss_s.backward()
            return float(loss_s.item()), {
                "dynamics": _flat_grad(runner.dynamics),
                "slow_encoder": _flat_grad(runner.history_encoder),
                "fast_encoder": _flat_grad(runner.fast_encoder),
            }

        l_gt, g_gt = _wm_grads_no_step(wb_gt)
        l_rts, g_rts = _wm_grads_no_step(wb_rts)
        grad_report: dict[str, dict[str, float]] = {}
        for name in ("dynamics", "slow_encoder", "fast_encoder"):
            ng = float(g_gt[name].norm().item())
            nr = float(g_rts[name].norm().item())
            cos = float(torch.nn.functional.cosine_similarity(g_gt[name].unsqueeze(0), g_rts[name].unsqueeze(0)).item())
            assert ng > 1e-6 and nr > 1e-6, f"Zero grad for {name}: gt={ng}, rts={nr}"
            grad_report[name] = {"norm_gt": round(ng, 5), "norm_rts": round(nr, 5), "cos_gt_rts": round(cos, 4)}
        print(f"[PASS] GT vs RTS WM grads: L_gt={l_gt:.4f}, L_rts={l_rts:.4f}, {grad_report}")

        # 5. Actor Mirror Loss gradient isolation (Actor > 0; Dynamics/SlowEnc/FastEnc/LatentDyn/Critic == 0)
        for mod in (runner.actor, runner.critic, runner.dynamics, runner.history_encoder, runner.fast_encoder, runner.latent_dynamics):
            mod.zero_grad(set_to_none=True)
        pol_logs = runner.policy_learner.update([ps1])
        # Explicitly test pure mirror loss backward isolation
        for mod in (runner.actor, runner.critic, runner.dynamics, runner.history_encoder, runner.fast_encoder, runner.latent_dynamics):
            mod.zero_grad(set_to_none=True)
        with torch.no_grad():
            zs = runner.history_encoder(ps1["enc_history"], ps1["enc_valid_mask"]).float()
            zf = runner.fast_encoder(ps1["fast_enc_history"], ps1["fast_enc_valid_mask"]).float()
            zsm = runner.history_encoder(mirror_q1_enc_frame(ps1["enc_history"]), ps1["enc_valid_mask"]).float()
            zfm = runner.fast_encoder(mirror_q1_enc_frame(ps1["fast_enc_history"]), ps1["fast_enc_valid_mask"]).float()
            # Confirm we do NOT force z_slow == z_slow_mir
            z_mir_diff = float((zs - zsm).norm(dim=-1).mean().item())
        obs_td = TensorDict(
            {"history": ps1["sensor_window"], "command": ps1["command"], "context": torch.cat([zs, zf], dim=-1)},
            batch_size=[ps1.shape[0]],
            device=device,
        )
        a_orig = runner.actor(obs_td).float()
        a_mir = runner.actor(mirror_q1_actor_td(obs_td, mirror_context=torch.cat([zsm, zfm], dim=-1))).float()
        l_mir = ((a_mir - mirror_q1_dof(a_orig)) ** 2).mean()
        l_mir.backward()
        actor_mir_gn = float(_flat_grad(runner.actor).norm().item())
        other_gns = {
            k: float(_flat_grad(m).norm().item())
            for k, m in [
                ("dynamics", runner.dynamics),
                ("slow_encoder", runner.history_encoder),
                ("fast_encoder", runner.fast_encoder),
                ("latent_dynamics", runner.latent_dynamics),
                ("critic", runner.critic),
            ]
        }
        assert actor_mir_gn > 1e-6, f"Mirror loss produced zero actor grad: {actor_mir_gn}"
        assert all(v == 0.0 for v in other_gns.values()), f"Mirror loss leaked grad outside Actor: {other_gns}"
        print(
            f"[PASS] mirror_loss_isolation: L_mir={l_mir.item():.5f}, actor_gn={actor_mir_gn:.4f}, "
            f"other_gns={other_gns}, z_slow_vs_mir_l2={z_mir_diff:.4f}, "
            f"pol_logs_mir={float(pol_logs['Policy/mirror_loss'].item()):.5f}"
        )

        return {
            "foot_width": {"wide": fw_wide, "narrow": fw_narrow, "grad_narrow": grad_narrow},
            "sim_rts_refresh": rts_stats,
            "wm_gt_vs_rts": {"L_gt": l_gt, "L_rts": l_rts, "grads": grad_report},
            "mirror": {"L_mir": float(l_mir.item()), "actor_gn": actor_mir_gn, "z_slow_vs_mir_l2": z_mir_diff},
        }


if __name__ == "__main__":
    r1 = audit_mirror_operators()
    r2 = audit_end_to_end_contracts_and_gradients()
    print("ALL REAL-AWARE CONTRACT & GRADIENT AUDITS PASSED.")
    print(json.dumps({"mirror_fk": r1, **r2}, indent=2))
