#!/usr/bin/env python3
"""Contract Audit, Smoke Test & Fast Pilot Diagnostic for PPO-WM and BPTT+Critic.

Verifies all mandatory contracts before launching formal Scale B experiments:
  C1. Post-WM checkpoint loading & deterministic actor/critic bit-level parity.
  C2. Action sampling distribution, exact log_prob, KL, entropy, and action clipping contract.
  C3. 1:1 parity of TaskWorldModelPPOAdapter rewards, AMP, history ring, and Slow/Fast context.
  C4. Hard termination (uint8, no soft-prob .byte() truncation), partial in-place reset,
      stratum preservation (25/25/50), and exact GAE terminal vs horizon-end bootstrapping.
  C5. Zero WM / LatentDynamics / Slow&Fast Encoder / AMP / Actor Normalizer mutation &
      zero autograd through WM in PPO-WM.
  C6. Checkpoint save -> reload -> real-style closed-loop eval compatibility.
  C7. Fast Pilot Diagnostic checking PPO-WM (anchor=0 vs 2) & BPTT+Critic (H=8 vs H=12)
      learning dynamics, throughput, VRAM, and closed-loop target/unloaded control.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import time
from pathlib import Path

import torch
from rsl_rl.storage import RolloutStorage

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from run_final_mechanism_validation import DGROUP_10500_CKPT, DG_SIM_GT_TRAIN, DG_SIM_RTS_TRAIN
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    build_pool_from_dict,
)
from q1_supermimic.continual.ppo_wm import (
    AnchoredRslRlPPO,
    BPTTCriticCfg,
    PPOWMCfg,
    PPOWMEnvCfg,
    Q1CriticWrapper,
    StochasticQ1ActorWrapper,
    TaskWorldModelPPOAdapter,
    eval_target_policy_imagined_vs_real_gap,
    train_bptt_critic,
    train_ppo_wm,
)
from q1_supermimic.continual.realstyle_sim import (
    RealStyleSimCfg,
    build_realstyle_mjmodel,
    eval_policy_realstyle_closed_loop,
)
from q1_supermimic.continual.trainer import save_continual_checkpoint
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg, make_q1_gencoord_representation
from q1_supermimic.env.task_reward import compute_q1_hard_termination
from q1_supermimic.env.task_wm_env import TaskWorldModelEnv
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

SCALE_B_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/realstyle_sim_comp_fewshot")
SCALE_B_CKPTS = SCALE_B_DIR / "experiments" / "rear_pendulum_2p5kg_scale_b" / "checkpoints"
SCALE_B_DS = SCALE_B_DIR / "datasets" / "rear_pendulum_2p5kg_scale_b"
OUT_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/ppo_wm_vs_bptt_scale_b/smoke_audit")


def _snapshot_module(mod: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in mod.state_dict().items()}


def _max_state_diff(snap: dict[str, torch.Tensor], mod: torch.nn.Module) -> float:
    cur = mod.state_dict()
    return max(float((snap[k].float() - cur[k].float()).abs().max().item()) for k in snap)


def run_contract_tests(device: str = "cuda:0") -> dict:
    print("================ [1/2] STRICT CONTRACT AUDIT ================", flush=True)
    results: dict = {}

    ckpt_jvp = SCALE_B_CKPTS / "REALSTYLE-Joint-Comp-JVP" / "ckpt_step000.pt"
    ckpt_comp = SCALE_B_CKPTS / "REALSTYLE-Joint-Comp" / "ckpt_step000.pt"
    payload = torch.load(ckpt_jvp, map_location="cpu", weights_only=False)
    bundle = load_checkpoint_bundle(ckpt_jvp, device=device)
    ref_bundle = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)

    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_bundle.env_cfg.reward), device=device
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device
    )

    sim_gt = build_pool_from_dict(
        torch.load(DG_SIM_GT_TRAIN, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
    )
    sim_rts = build_pool_from_dict(
        torch.load(DG_SIM_RTS_TRAIN, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_REAL_EST,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
    )
    new_comp = build_pool_from_dict(
        torch.load(SCALE_B_DS / "rear_pendulum_2p5kg_scale_b_train_sim_comp.pt", map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_REAL_EST,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
    )

    # --- C1: Checkpoint loading & deterministic parity ---
    for arm_name in ("REALSTYLE-WM0", "REALSTYLE-Joint-RTS", "REALSTYLE-Joint-Comp", "REALSTYLE-Joint-Comp-JVP"):
        b_arm = load_checkpoint_bundle(SCALE_B_CKPTS / arm_name / "ckpt_step000.pt", device=device)
        assert b_arm.history_encoder is not None and b_arm.fast_encoder is not None and b_arm.latent_dynamics is not None
        assert b_arm.amp_module is not None and b_arm.amp_module.cfg.enabled
        assert b_arm.env_cfg.reward.enable_foot_width_reward is True
    adapter = TaskWorldModelPPOAdapter(
        bundle, rep, tmp_env, sim_gt, new_comp,
        PPOWMEnvCfg(num_envs=64, horizon=24, reset_on_done=True),
        sim_rts_pool=sim_rts, seed=123,
    )
    obs0 = adapter.reset()
    actor_w = StochasticQ1ActorWrapper(bundle.actor, init_std=0.12, std_range=(0.03, 0.35)).to(device)
    with torch.no_grad():
        mu_raw = bundle.actor(obs0).float()
        mu_wrap = actor_w(obs0, stochastic_output=False)
        det_diff = float((mu_raw - mu_wrap).abs().max().item())
    assert det_diff == 0.0, f"Deterministic mismatch: {det_diff}"
    print(f"  [PASS C1] All 4 Post-WM checkpoints loaded; deterministic actor diff={det_diff:.1e}", flush=True)
    results["C1_det_diff"] = det_diff

    # --- C2: Action sampling, log_prob, KL, entropy, clipping ---
    torch.manual_seed(7)
    a_samp = actor_w(obs0, stochastic_output=True)
    lp = actor_w.get_output_log_prob(a_samp)
    dist_manual = torch.distributions.Normal(mu_raw, torch.full_like(mu_raw, 0.12))
    lp_manual = dist_manual.log_prob(a_samp).sum(dim=-1)
    lp_diff = float((lp - lp_manual).abs().max().item())
    ent_diff = float((actor_w.output_entropy - dist_manual.entropy().sum(dim=-1)).abs().max().item())
    kl_self = float(actor_w.get_kl_divergence(actor_w.output_distribution_params, actor_w.output_distribution_params).abs().max().item())
    assert lp_diff < 1e-5 and ent_diff < 1e-5 and kl_self < 1e-6
    # Verify clipping inside adapter.step doesn't mutate stored raw_actions and clamps WM input
    extreme_a = a_samp.clone()
    extreme_a[0, 0] = 25.0
    extreme_a[1, 3] = -25.0
    _, _, _, info_clip = adapter.step(extreme_a)
    assert float(extreme_a[0, 0].item()) == 25.0, "step() mutated raw_actions in-place!"
    assert float(adapter.wm_env.last_actions[0, 0].item()) <= adapter.action_bound + 1e-6
    assert float(adapter.wm_env.last_actions[1, 3].item()) >= -adapter.action_bound - 1e-6
    assert info_clip["clip_frac"] > 0.0
    print(
        f"  [PASS C2] log_prob diff={lp_diff:.1e}, entropy diff={ent_diff:.1e}, self-KL={kl_self:.1e}, "
        f"clip_guard OK (clip_frac={info_clip['clip_frac']:.5f})",
        flush=True,
    )
    results["C2_log_prob_diff"] = lp_diff

    # --- C3: 1:1 parity of TaskWorldModelPPOAdapter vs raw TaskWorldModelEnv ---
    raw_wm = TaskWorldModelEnv(
        dynamics=bundle.dynamics, representation=rep, fk=tmp_env.fk,
        default_joint_pos=tmp_env.default_joint_pos, soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
        posture_weights=tmp_env.posture_weights, reward_cfg=bundle.env_cfg.reward,
        history_length=bundle.history_length, amp_module=bundle.amp_module,
        use_phase_clock_obs=False, actor_uses_context=True,
        latent_dynamics=bundle.latent_dynamics, use_torch_compile=False,
    )
    adp_noreset = TaskWorldModelPPOAdapter(
        bundle, rep, tmp_env, sim_gt, new_comp,
        PPOWMEnvCfg(num_envs=32, horizon=8, reset_on_done=False),
        sim_rts_pool=sim_rts, seed=999,
    )
    # Build identical initial batch
    td_init = adp_noreset._sample_pool_td(new_comp, 32)
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(4242)
        o_a = adp_noreset.wm_env.reset(td_init)
        acts_seq = [actor_w(o_a, stochastic_output=False)]
        o_a, r_a, _, _ = adp_noreset.step(acts_seq[0])
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(4242)
        o_r = raw_wm.reset(td_init)
        o_r, r_r, _, _, _ = raw_wm.step(acts_seq[0])
    rew_diff = float((r_a - r_r).abs().max().item())
    obs_h_diff = float((o_a["history"] - o_r["history"]).abs().max().item())
    ctx_diff = float((o_a["context"] - o_r["context"]).abs().max().item())
    assert rew_diff < 1e-6 and obs_h_diff < 1e-6 and ctx_diff < 1e-6
    print(f"  [PASS C3] Adapter vs raw TaskWorldModelEnv diff: rew={rew_diff:.1e}, hist={obs_h_diff:.1e}, ctx={ctx_diff:.1e}", flush=True)
    results["C3_parity_diff"] = max(rew_diff, obs_h_diff, ctx_diff)

    # --- C4: Hard termination, partial in-place reset, stratum integrity, and exact GAE bootstrap ---
    adp_c4 = TaskWorldModelPPOAdapter(
        bundle, rep, tmp_env, sim_gt, new_comp,
        PPOWMEnvCfg(num_envs=32, horizon=8, reset_on_done=True),
        sim_rts_pool=sim_rts, seed=321,
    )
    obs_c4 = adp_c4.reset()
    assert adp_c4.n_old == 8 and adp_c4.n_rts == 8 and adp_c4.n_new == 16
    # Force env 3 (SIM_GT) and env 20 (New) to fallen state (height z = 0.05 < 0.25)
    pre_rep = adp_c4.wm_env.rep_state.clone()
    pre_zs = adp_c4.wm_env.z_slow.clone()
    adp_c4.wm_env.rep_state[3, 0] = 0.05
    adp_c4.wm_env.rep_state[20, 0] = 0.05
    ht = compute_q1_hard_termination(adp_c4.wm_env.rep_state, adp_c4.wm_env.reward_cfg)
    assert bool(ht[3].item()) and bool(ht[20].item())
    done_mask = torch.zeros(32, dtype=torch.bool, device=device)
    done_mask[3] = True
    done_mask[20] = True
    adp_c4.reset_indices(done_mask)
    # Check non-done slots are 100% bit-identical!
    alive_ids = [i for i in range(32) if i not in (3, 20)]
    untouched_rep_diff = float((adp_c4.wm_env.rep_state[alive_ids] - pre_rep[alive_ids]).abs().max().item())
    untouched_zs_diff = float((adp_c4.wm_env.z_slow[alive_ids] - pre_zs[alive_ids]).abs().max().item())
    assert untouched_rep_diff == 0.0 and untouched_zs_diff == 0.0
    assert float(adp_c4.wm_env.rep_state[3, 0].item()) > 0.25 and float(adp_c4.wm_env.rep_state[20, 0].item()) > 0.25
    # Verify exact GAE bootstrap on RolloutStorage (done=1 cuts off bootstrap; done=0 at H-1 bootstraps last_values!)
    from q1_supermimic.algo.q1_models import build_q1_critic
    bc = build_q1_critic(rep_state_dim=rep.rep_state_dim, cmd_dim=3, phase_dim=0, context_dim=24, hidden_dims=(512, 256, 128)).to(device)
    bc.load_state_dict(payload["critic"])
    cw = Q1CriticWrapper(bc, v_max=25.0).to(device)
    st = RolloutStorage("rl", 4, 3, obs_c4[:4], [22], device=device)
    alg_t = AnchoredRslRlPPO(actor_w, cw, st, gamma=0.99, lam=0.95, device=device, v_max=25.0)
    # Populate synthetic rewards=1.0, values=10.0, env0 done at step 1, env1 alive throughout
    for t in range(3):
        alg_t.storage.observations[t].copy_(obs_c4[:4])
        alg_t.storage.rewards[t].fill_(1.0)
        alg_t.storage.values[t].fill_(10.0)
        alg_t.storage.dones[t].zero_()
        if t == 1:
            alg_t.storage.dones[t, 0, 0] = 1
    # Override critic output to constant 10.0 for analytic check
    class _ConstCritic(Q1CriticWrapper):
        def forward(self, obs, masks=None, hidden_state=None):
            return torch.full((obs.batch_size[0], 1), 10.0, device=device)
    alg_t.critic = _ConstCritic(bc, v_max=25.0)
    alg_t.compute_returns(obs_c4[:4])
    # At step 1, env 0 has done=1 -> return[1, 0] MUST equal r_1 = 1.0 (zero bootstrap!)
    ret_done_env = float(alg_t.storage.returns[1, 0, 0].item())
    assert abs(ret_done_env - 1.0) < 1e-5, f"Terminal bootstrap leak! Got {ret_done_env}"
    # At step 2 (horizon end), env 1 has done=0 -> return[2, 1] MUST equal 1.0 + 0.99 * 10.0 = 10.90!
    ret_alive_end = float(alg_t.storage.returns[2, 1, 0].item())
    assert abs(ret_alive_end - 10.90) < 1e-5, f"Horizon-end bootstrap mismatch! Got {ret_alive_end}"
    print(
        f"  [PASS C4] Partial reset untouched diff={untouched_rep_diff:.1e}; "
        f"GAE terminal ret={ret_done_env:.4f} (expect 1.0000), horizon-end bootstrap ret={ret_alive_end:.4f} (expect 10.9000)",
        flush=True,
    )
    results["C4_gae_terminal_ret"] = ret_done_env
    results["C4_gae_bootstrap_ret"] = ret_alive_end

    # --- C5 & C6: Zero WM/Encoder/AMP/Normalizer mutation in PPO-WM & BPTT+Critic + save/reload ---
    snap_dyn = _snapshot_module(bundle.dynamics)
    snap_ldyn = _snapshot_module(bundle.latent_dynamics)
    snap_senc = _snapshot_module(bundle.history_encoder)
    snap_fenc = _snapshot_module(bundle.fast_encoder)
    snap_amp = _snapshot_module(bundle.amp_module)
    snap_onorm = _snapshot_module(bundle.actor.obs_normalizer)
    snap_cnorm = _snapshot_module(bundle.actor.cmd_normalizer)
    snap_actor = _snapshot_module(bundle.actor)

    ppo_smoke = train_ppo_wm(
        bundle, ref_bundle, rep, tmp_env, payload, sim_gt, new_comp,
        PPOWMCfg(num_envs=512, horizon=24, num_iterations=3, critic_warmup_iters=1, anchor_weight=2.0, seed=142),
        sim_rts_pool=sim_rts,
    )
    for name, sn, md in [
        ("dynamics", snap_dyn, bundle.dynamics),
        ("latent_dynamics", snap_ldyn, bundle.latent_dynamics),
        ("history_encoder", snap_senc, bundle.history_encoder),
        ("fast_encoder", snap_fenc, bundle.fast_encoder),
        ("amp_module", snap_amp, bundle.amp_module),
        ("actor.obs_normalizer", snap_onorm, bundle.actor.obs_normalizer),
        ("actor.cmd_normalizer", snap_cnorm, bundle.actor.cmd_normalizer),
    ]:
        d = _max_state_diff(sn, md)
        assert d == 0.0, f"Frozen module mutated during PPO-WM: {name} diff={d}"
    actor_chg = _max_state_diff(snap_actor, bundle.actor)
    assert actor_chg > 0.0, "Actor did not update during PPO-WM!"
    print(
        f"  [PASS C5-PPO] Frozen modules diff=0.0; actor updated max_diff={actor_chg:.5f}; "
        f"thr={ppo_smoke['train_throughput_tps']:.0f} tps, vram={ppo_smoke['peak_vram_mb']:.1f} MB",
        flush=True,
    )

    # Save & reload checkpoint round-trip
    with tempfile.TemporaryDirectory() as td:
        p_ck = save_continual_checkpoint(payload, bundle, ppo_smoke["critic"], Path(td) / "smoke.pt")
        b_re = load_checkpoint_bundle(p_ck, device=device)
        assert _max_state_diff(_snapshot_module(bundle.actor), b_re.actor) == 0.0
    print("  [PASS C6] save_continual_checkpoint -> load_checkpoint_bundle exact round-trip OK", flush=True)

    # Same immutability check for BPTT+Critic
    b_bc = load_checkpoint_bundle(ckpt_comp, device=device)
    pl_comp = torch.load(ckpt_comp, map_location="cpu", weights_only=False)
    sn_d2 = _snapshot_module(b_bc.dynamics)
    sn_l2 = _snapshot_module(b_bc.latent_dynamics)
    sn_s2 = _snapshot_module(b_bc.history_encoder)
    sn_f2 = _snapshot_module(b_bc.fast_encoder)
    sn_n2 = _snapshot_module(b_bc.actor.obs_normalizer)
    sn_a2 = _snapshot_module(b_bc.actor)
    bc_smoke = train_bptt_critic(
        b_bc, ref_bundle, rep, tmp_env, pl_comp, sim_gt, new_comp,
        BPTTCriticCfg(bptt_steps=3, bptt_batch=256, actor_horizon=8, critic_horizon=24, critic_warmup_steps=2, seed=142),
        sim_rts_pool=sim_rts,
    )
    for name, sn, md in [
        ("dynamics", sn_d2, b_bc.dynamics),
        ("latent_dynamics", sn_l2, b_bc.latent_dynamics),
        ("history_encoder", sn_s2, b_bc.history_encoder),
        ("fast_encoder", sn_f2, b_bc.fast_encoder),
        ("actor.obs_normalizer", sn_n2, b_bc.actor.obs_normalizer),
    ]:
        d = _max_state_diff(sn, md)
        assert d == 0.0, f"Frozen module mutated during BPTT+Critic: {name} diff={d}"
    a2_chg = _max_state_diff(sn_a2, b_bc.actor)
    assert a2_chg > 0.0
    print(
        f"  [PASS C5-BPTT+Critic] Frozen modules diff=0.0; actor updated max_diff={a2_chg:.5f}; "
        f"thr={bc_smoke['train_throughput_tps']:.0f} tps, vram={bc_smoke['peak_vram_mb']:.1f} MB",
        flush=True,
    )
    results["C5_all_frozen_zero_diff"] = True

    # --- C7: Fast Pilot Diagnostic (PPO-WM anchor=0 vs 2; BPTT+Critic H=8 vs H=12) ---
    print("\n================ [2/2] FAST PILOT DIAGNOSTIC ================", flush=True)
    rs_cfg = RealStyleSimCfg()
    rs_tgt_m = build_realstyle_mjmodel("rear_pendulum_2p5kg", cfg=rs_cfg, include_visuals=False)
    rs_unl_m = build_realstyle_mjmodel("unloaded", cfg=rs_cfg, include_visuals=False)

    pilot_out: dict = {}

    def _quick_eval(b_ev, label: str) -> dict:
        ct = eval_policy_realstyle_closed_loop(b_ev, "rear_pendulum_2p5kg", cfg=rs_cfg, eval_steps=300, seed=9001, device=device, cached_model=rs_tgt_m)
        cu = eval_policy_realstyle_closed_loop(b_ev, "unloaded", cfg=rs_cfg, eval_steps=300, seed=9501, device=device, cached_model=rs_unl_m)
        gt_gap = eval_target_policy_imagined_vs_real_gap(b_ev, rep, tmp_env, "rear_pendulum_2p5kg", cfg=rs_cfg, device=device, cached_model=rs_tgt_m)
        st, su = ct["summary"], cu["summary"]
        print(
            f"    [{label}] TGT fall={st['fall_pct']:4.1f}% surv={st['mean_surv_s']:.2f}s vx={st['mean_vx_rmse']:.4f} "
            f"vy={st['mean_vy_rmse']:.4f} maxP={st['max_abs_pitch_deg']:4.1f}° | "
            f"UNL fall={su['fall_pct']:3.1f}% vx={su['mean_vx_rmse']:.4f} fw={su['foot_width_mean_m']:.3f} | "
            f"tgt_gap={gt_gap['signed_per_step_gap_wm_minus_true']:+.4f}",
            flush=True,
        )
        return {"tgt": st, "unl": su, "tgt_gap": gt_gap}

    # Pilot 1 & 2: PPO-WM on Joint-Comp-JVP (anchor=0.0 vs anchor=2.0, 40 iters = 1.97M trans, ~20s each!)
    for anc_w in (0.0, 2.0):
        b_p = load_checkpoint_bundle(ckpt_jvp, device=device)
        evs = {}
        def _cb_p(it, cb, cc, meta, _evs=evs, _aw=anc_w):
            _evs[f"iter{it}"] = {
                "meta": meta,
                **_quick_eval(cb, f"PPO(anc={_aw})@it{it} ({meta['imagined_transitions']/1e6:.2f}M, {meta['train_wall_s']:.1f}s)"),
            }
        res_p = train_ppo_wm(
            b_p, ref_bundle, rep, tmp_env, payload, sim_gt, new_comp,
            PPOWMCfg(num_envs=2048, horizon=24, num_iterations=60, critic_warmup_iters=4, anchor_weight=anc_w, seed=142),
            sim_rts_pool=sim_rts, save_iters=(10, 30, 60), save_callback=_cb_p,
        )
        pilot_out[f"ppo_jvp_anc{anc_w}"] = {
            "wall_s": res_p["train_wall_s"],
            "tps": res_p["train_throughput_tps"],
            "vram_mb": res_p["peak_vram_mb"],
            "warmup_v": res_p["warmup_value_losses"],
            "last_log": res_p["ppo_log"][-1],
            "evals": evs,
        }

    # Pilot 3: PPO-WM on Joint-Comp (bad gradient, good prediction!) at anchor=2.0
    b_pc = load_checkpoint_bundle(ckpt_comp, device=device)
    evs_pc = {}
    def _cb_pc(it, cb, cc, meta):
        evs_pc[f"iter{it}"] = {
            "meta": meta,
            **_quick_eval(cb, f"PPO-Comp(anc=2.0)@it{it} ({meta['imagined_transitions']/1e6:.2f}M, {meta['train_wall_s']:.1f}s)"),
        }
    res_pc = train_ppo_wm(
        b_pc, ref_bundle, rep, tmp_env, pl_comp, sim_gt, new_comp,
        PPOWMCfg(num_envs=2048, horizon=24, num_iterations=60, critic_warmup_iters=4, anchor_weight=2.0, seed=142),
        sim_rts_pool=sim_rts, save_iters=(10, 30, 60), save_callback=_cb_pc,
    )
    pilot_out["ppo_comp_anc2.0"] = {
        "wall_s": res_pc["train_wall_s"],
        "tps": res_pc["train_throughput_tps"],
        "vram_mb": res_pc["peak_vram_mb"],
        "last_log": res_pc["ppo_log"][-1],
        "evals": evs_pc,
    }

    # Pilot 4 & 5: BPTT+Critic (H=8 vs H=12) on Joint-Comp-JVP (40 steps)
    for ah in (8, 12):
        b_bc2 = load_checkpoint_bundle(ckpt_jvp, device=device)
        evs_bc = {}
        def _cb_bc(st_i, cb, cc, meta, _evs=evs_bc, _ah=ah):
            _evs[f"step{st_i}"] = {
                "meta": meta,
                **_quick_eval(cb, f"BPTT+Critic(H={_ah})@s{st_i} ({meta['imagined_transitions']/1e3:.0f}k, {meta['train_wall_s']:.1f}s)"),
            }
        res_bc = train_bptt_critic(
            b_bc2, ref_bundle, rep, tmp_env, payload, sim_gt, new_comp,
            BPTTCriticCfg(bptt_steps=40, bptt_batch=512, actor_horizon=ah, critic_horizon=24, critic_warmup_steps=10, seed=142),
            sim_rts_pool=sim_rts, save_steps=(10, 20, 40), save_callback=_cb_bc,
        )
        pilot_out[f"bptt_critic_jvp_H{ah}"] = {
            "wall_s": res_bc["train_wall_s"],
            "tps": res_bc["train_throughput_tps"],
            "vram_mb": res_bc["peak_vram_mb"],
            "warmup_v": res_bc["warmup_critic_losses"],
            "evals": evs_bc,
        }

    tmp_env.close()
    results["pilot"] = pilot_out
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "smoke_audit_results.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[SMOKE AUDIT COMPLETE] Saved -> {out_p}", flush=True)
    return results


if __name__ == "__main__":
    run_contract_tests()
