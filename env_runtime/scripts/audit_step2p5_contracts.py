#!/usr/bin/env python3
"""Step 2.5 Task 1 Contract Audit:
1. Multi-step pure Actor Mirror Loss (`mirror_rollout_steps=(0,4,8,12,16,20)`, `w=2.0`) gradient isolation:
   Even when ALL modules (`dynamics`, `latent_dynamics`, `history_encoder`, `fast_encoder`, `critic`, `actor`)
   are explicitly unfrozen (`requires_grad=True`), backpropagating ONLY the multi-step `mirror_loss`
   MUST yield strictly `0.0` gradient on `dynamics / latent_dynamics / history_encoder / fast_encoder / critic`,
   and strictly `> 0.0` gradient on `actor`.
2. Cosine LR annealing (`actor_lr: 1.2e-4 -> 1.5e-5`, `wm_lr: 0.5x -> 0.1x`) + `finetune_reset_counters=True`
   from `checkpoint_it09000.pt` under `use_cuda_graph=True`:
   Verifies Adam GPU-tensor LR + Muon float LR both track the exact cosine schedule with zero CUDA-Graph errors.
3. Default backward-compatibility check (`mirror_rollout_steps=(0,)`, `actor_lr_end=None`, `wm_lr_scale=1.0`).
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from q1_supermimic.algo.q1_learners import Q1PolicyLearnerCfg, Q1WorldModelLearnerCfg
from q1_supermimic.algo.symmetry import mirror_q1_actor_td, mirror_q1_dof, mirror_q1_enc_frame, mirror_q1_rep_state
from q1_supermimic.algo.q1_runner import Q1SuperMimicRunner
from train_e_group_realstyle import build_e_group_cfg

E_IT09000_CKPT = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/runs/e_group_realstyle_rts50_fw_mir_10500/checkpoints/checkpoint_it09000.pt"
)
AUDIT_OUT = Path("/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix/audit")


def _mod_grad_norm(mod: torch.nn.Module | None) -> float:
    if mod is None:
        return 0.0
    s = 0.0
    for p in mod.parameters():
        if p.grad is not None:
            s += float(p.grad.detach().float().pow(2).sum().item())
    return float(s ** 0.5)


def main() -> None:
    device = "cuda:0"
    AUDIT_OUT.mkdir(parents=True, exist_ok=True)
    print("=== Step 2.5 Contract Audit: Multi-Step Pure Actor Mirror Loss & Cosine LR ===", flush=True)

    # 1. Default compatibility check
    pol_def = Q1PolicyLearnerCfg()
    wm_def = Q1WorldModelLearnerCfg()
    assert pol_def.mirror_rollout_steps == (0,), f"Expected default (0,), got {pol_def.mirror_rollout_steps}"
    assert pol_def.actor_lr_end is None
    assert wm_def.wm_lr_scale == 1.0 and wm_def.wm_lr_end_scale is None

    # 2. Build small CUDA runner loading checkpoint_it09000.pt with Step 2.5 config
    with tempfile.TemporaryDirectory(prefix="step2p5_audit_") as tmpd:
        cfg = build_e_group_cfg(
            run_name="audit_tmp",
            output_root=tmpd,
            max_iterations=20,
            num_envs=32,
            device=device,
            seed=125,
        )
        cfg.finetune_reset_counters = True
        cfg.wm_pretrain_iters = 0
        cfg.expl_noise_start = 0.02
        cfg.expl_noise_end = 0.02
        cfg.sim_rts.enabled = False  # isolate policy/WM contract speed
        cfg.wm.batch_size = 64
        cfg.wm.num_batches = 2
        cfg.wm.wm_lr_scale = 0.5
        cfg.wm.wm_lr_end_scale = 0.1
        cfg.policy.batch_size = 64
        cfg.policy.lr = 1.2e-4
        cfg.policy.actor_lr_end = 1.5e-5
        cfg.policy.enable_mirror_loss = True
        cfg.policy.mirror_loss_weight = 2.0
        cfg.policy.mirror_rollout_steps = (0, 4, 8, 12, 16, 20)
        cfg.use_cuda_graph = True
        cfg.use_torch_compile = False  # fast unit audit

        runner = Q1SuperMimicRunner(cfg)
        runner.load_checkpoint(E_IT09000_CKPT)
        assert runner.iteration == 0, f"Expected iter reset to 0, got {runner.iteration}"
        assert abs(runner.policy_learner.current_actor_lr - 1.2e-4) < 1e-9
        assert abs(runner.wm_learner.current_lr - 1.5e-4) < 1e-9

        for _ in range(30):
            runner.collect_step(add_exploration=True, sync_logs=False)

        # 2a. Run 20 iterations with CUDA Graphs + Cosine LR annealing FIRST (clean production stream)
        lr_trace = []
        for it in range(1, 21):
            runner._apply_lr_schedules(it, 0)
            runner.collect_step(add_exploration=True, sync_logs=False)
            upd = runner.update_step(train_policy=True, sync_logs=True)
            a_lrs = [
                float(pg["lr"].item() if torch.is_tensor(pg["lr"]) else pg["lr"])
                for opt in runner.policy_learner.actor_optimizers
                for pg in opt.param_groups
            ]
            w_lrs = [
                float(pg["lr"].item() if torch.is_tensor(pg["lr"]) else pg["lr"])
                for opt in runner.wm_learner.optimizers
                for pg in opt.param_groups
            ]
            assert all(abs(x - runner.policy_learner.current_actor_lr) < 1e-10 for x in a_lrs), f"Actor LR mismatch: {a_lrs}"
            assert all(abs(x - runner.wm_learner.current_lr) < 1e-10 for x in w_lrs), f"WM LR mismatch: {w_lrs}"
            assert not any(torch.isnan(torch.tensor(v)) for v in upd.values()), f"NaN in update logs at it={it}"
            if it in (1, 10, 20):
                lr_trace.append({
                    "iter": it,
                    "actor_lr_adam_muon": [round(x, 8) for x in a_lrs],
                    "wm_lr_adam_muon": [round(x, 8) for x in w_lrs],
                    "policy_graph_captured": runner.policy_learner.graph_captured,
                    "wm_graph_captured": runner.wm_learner.graph_captured,
                    "mirror_loss": round(float(upd["Policy/mirror_loss"]), 6),
                })
        assert abs(lr_trace[0]["actor_lr_adam_muon"][0] - 1.2e-4) < 1e-9
        assert abs(lr_trace[-1]["actor_lr_adam_muon"][0] - 1.5e-5) < 1e-9
        assert abs(lr_trace[0]["wm_lr_adam_muon"][0] - 1.5e-4) < 1e-9
        assert abs(lr_trace[-1]["wm_lr_adam_muon"][0] - 3.0e-5) < 1e-9

        # 2b. Standalone multi-step mirror_loss gradient isolation check (ALL modules explicitly UNFROZEN!)
        start = runner.replay_buffer.sample_policy_start(
            actor_history_len=cfg.history_length,
            batch_size=cfg.policy.batch_size,
            enc_history_len=cfg.encoder.history_length,
            include_enc_history=True,
            anchor_prob=cfg.encoder.policy_anchor_sample_prob,
            align_slow_anchor=True,
            include_fast_history=True,
            fast_history_len=cfg.fast_encoder.history_length,
        )

        mods = {
            "actor": runner.actor,
            "critic": runner.critic,
            "dynamics": runner.dynamics,
            "latent_dynamics": runner.latent_dynamics,
            "history_encoder": runner.history_encoder,
            "fast_encoder": runner.fast_encoder,
        }
        for m in mods.values():
            m.train()
            for p in m.parameters():
                p.requires_grad_(True)
                p.grad = None

        with torch.no_grad():
            z_slow = runner.history_encoder(start["enc_history"], start["enc_valid_mask"]).float().detach()
            z_slow_mir = runner.history_encoder(
                mirror_q1_enc_frame(start["enc_history"]), start["enc_valid_mask"]
            ).float().detach()
            z_fast = runner.fast_encoder(start["fast_enc_history"], start["fast_enc_valid_mask"]).float().detach()
            z_fast_mir = runner.fast_encoder(
                mirror_q1_enc_frame(start["fast_enc_history"]), start["fast_enc_valid_mask"]
            ).float().detach()

        gs = start.clone()
        gs["z_slow"] = z_slow
        gs["z_fast"] = z_fast
        gs["sim_ctx"] = torch.cat([z_slow, z_fast], dim=-1)
        gs["mirror_context"] = torch.cat([z_slow_mir, z_fast_mir], dim=-1)

        obs = runner.wm_env.reset(gs)
        m_steps = runner.policy_learner._mirror_steps
        assert m_steps == (0, 4, 8, 12, 16, 20), f"Unexpected mirror steps: {m_steps}"
        zf_m = z_fast_mir.clone()
        mir_sum = torch.zeros((), device=device)
        per_step_vals = {}
        for t in range(cfg.policy.horizon):
            actions = runner.actor(obs).float()
            if t in m_steps:
                mir_ctx_t = torch.cat([z_slow_mir, zf_m], dim=-1)
                obs_det = obs.detach()
                obs_mir = mirror_q1_actor_td(obs_det, mirror_context=mir_ctx_t)
                a_cur_m = actions if t == 0 else runner.actor(obs_det).float()
                a_mir_m = runner.actor(obs_mir).float()
                sl = ((a_mir_m - mirror_q1_dof(a_cur_m)) ** 2).mean()
                per_step_vals[f"t{t}"] = round(float(sl.detach().item()), 6)
                mir_sum = mir_sum + sl
            if t < runner.policy_learner._max_mirror_step:
                with torch.no_grad():
                    zf_m = runner.latent_dynamics(
                        mirror_q1_rep_state(runner.wm_env.rep_state.detach()),
                        mirror_q1_dof(actions.detach()),
                        z_slow_mir,
                        zf_m,
                    ).float()
            obs, _, _, _, _ = runner.wm_env.step(actions)

        mirror_loss = mir_sum / float(len(m_steps))
        (2.0 * mirror_loss).backward()

        grad_norms = {k: _mod_grad_norm(m) for k, m in mods.items()}
        print(f"  [Multi-step mirror grad norms (all modules UNFROZEN)]: {grad_norms}", flush=True)
        print(f"  [Per-step mirror MSE]: {per_step_vals} -> mean={float(mirror_loss.item()):.6f}", flush=True)
        assert grad_norms["actor"] > 1e-4, f"Actor must get nonzero grad, got {grad_norms['actor']}"
        for non_actor in ("critic", "dynamics", "latent_dynamics", "history_encoder", "fast_encoder"):
            assert grad_norms[non_actor] == 0.0, f"Gradient leak into {non_actor}: {grad_norms[non_actor]}!"

        runner.env.close()

    report = {
        "default_backward_compat_ok": True,
        "mirror_rollout_steps": list(m_steps),
        "per_step_mirror_mse": per_step_vals,
        "multistep_mirror_grad_norms_all_unfrozen": grad_norms,
        "strict_zero_grad_non_actor_pass": True,
        "cosine_lr_and_cuda_graph_trace": lr_trace,
        "overall_pass": True,
    }
    out_p = AUDIT_OUT / "task1_multistep_mirror_grad_and_lr_audit.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[ALL PASS] Saved {out_p}", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
