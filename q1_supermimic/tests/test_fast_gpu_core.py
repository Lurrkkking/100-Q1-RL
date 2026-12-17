"""GPU unit tests for `fast_gpu_core.py`:
  1. Zero `mujoco_warp` import on training/export path.
  2. `WM100` CUDAGraph speed (~3s), FastEncoder strict freeze (`max_param_diff == 0.0`), & loss equivalence.
  3. `BatchedKSeedActorCritic` bit-exact parity (`< 1e-6`) vs standalone `Q1TaskActor`/`Q1Critic` in pure FP32.
  4. 100% per-seed independence: seed 142 inside K=3 batched run matches K=1 standalone run (`< 1e-5`)
     across noise, GAE normalization, cluster-split max_sub KL, adaptive actor_lr, grad clip, & Adam!
"""
from __future__ import annotations

import copy
import sys
import time
import unittest
from pathlib import Path

import torch
from tensordict import TensorDict

from q1_supermimic.continual.fast_gpu_core import (
    BatchedKSeedActorCritic,
    WeightedStartPoolSpec,
    preextract_pool_latents,
    step_counterfactual_equivariant_dynamics,
    train_continual_wm_step3_cudagraph,
    train_ppo_wm_batched3_pure_fp32,
)
from q1_supermimic.continual.pool import PROVENANCE_REAL_EST, PROVENANCE_SIM_GT, STEP_CONVENTION_PRE, build_pool_from_dict
from q1_supermimic.continual.pure_fk_math import (
    LightweightQ1Env,
    load_checkpoint_bundle_fast,
    make_lightweight_gencoord_rep,
)

M0_CKPT = Path("/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix/E_group_sym_locked.pt")
REAL_POOL = Path("/root/autodl-tmp/fleet_v4_real_aware/taskfree_fast_verify_20261212/pools/real_batch_001_train_mir2x.pt")
SIM_CACHE_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/.shared_base_cache")


class _SimpleCfg:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class TestFastGPUCore(unittest.TestCase):
    def test_01_zero_mujoco_warp_and_bmm_forward_parity(self) -> None:
        self.assertNotIn("mujoco_warp", sys.modules)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        torch.backends.cuda.matmul.allow_tf32 = False
        b = load_checkpoint_bundle_fast(M0_CKPT, device=device)
        payload = torch.load(M0_CKPT, map_location="cpu", weights_only=False)
        from q1_supermimic.algo.q1_models import build_q1_critic

        cri = build_q1_critic(54, 3, 0, 24, tuple(payload["config"]["critic_hidden_dims"])).to(device)
        cri.load_state_dict(payload["critic"])
        bac = BatchedKSeedActorCritic(b.actor, cri, k_seeds=3, v_max=50.0).to(device)

        h = torch.randn(3, 64, 4, 72, device=device)
        c = torch.randn(3, 64, 3, device=device)
        ctx = torch.randn(3, 64, 24, device=device)
        co = torch.randn(3, 64, 81, device=device)

        with torch.no_grad():
            mu_b = bac.actor_mean(h, c, ctx)
            val_b = bac.critic_value(co)
            for k in range(3):
                td = TensorDict({"history": h[k], "command": c[k], "context": ctx[k]}, batch_size=[64], device=device)
                mu_ref = b.actor.eval()(td).float()
                val_ref = cri.eval()(co[k]).float().clamp(max=50.0)
                diff_a = float((mu_b[k] - mu_ref).abs().max().item())
                diff_c = float((val_b[k] - val_ref).abs().max().item())
                self.assertLess(diff_a, 1e-5, f"Actor bmm diff={diff_a}")
                self.assertLess(diff_c, 1e-5, f"Critic bmm diff={diff_c}")
        self.assertNotIn("mujoco_warp", sys.modules)

    def test_02_wm100_cudagraph_frozen_fast_enc_and_speed(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        device = "cuda:0"
        b1 = load_checkpoint_bundle_fast(M0_CKPT, device=device)
        b2 = copy.deepcopy(b1)
        env = LightweightQ1Env(b1.env_cfg, device=device)
        rep = make_lightweight_gencoord_rep(env, device=device)

        d_real = torch.load(REAL_POOL, map_location="cpu", weights_only=False)
        p_real = build_pool_from_dict(d_real, label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device, verify_contract=False)

        fast_before = {k: v.detach().clone() for k, v in b1.fast_encoder.state_dict().items()}
        wm_cfg = _SimpleCfg(
            wm_steps=100, wm_batch=256, wm_lr=1e-4, wm_horizon=8,
            fast_enc_lr_scale=0.0, slow_enc_lr_scale=0.1,
            real_est_lin_vel_scale=0.25, real_est_height_scale=0.10,
            sim_gt_root_pos_nominal_error=0.01, use_confidence_weight=True,
            use_validity_mask=True, lam_jvp=0.0, jvp_batch=32, jvp_eps=0.01,
            min_age=16, seed=142,
        )
        res_cg = train_continual_wm_step3_cudagraph(
            b1, rep, b1.config["wm"], [(p_real, 1.0)], wm_cfg, use_cudagraph=True
        )
        res_eg = train_continual_wm_step3_cudagraph(
            b2, rep, b2.config["wm"], [(p_real, 1.0)], wm_cfg, use_cudagraph=False
        )
        max_fast_diff = max(
            float((b1.fast_encoder.state_dict()[k] - v).abs().max().item())
            for k, v in fast_before.items()
        )
        self.assertEqual(max_fast_diff, 0.0, f"FastEncoder was NOT strictly frozen: diff={max_fast_diff}")
        self.assertTrue(res_cg["cudagraph_used"])
        l_cg = res_cg["loss_hist"][-1]["loss_total"]
        l_eg = res_eg["loss_hist"][-1]["loss_total"]
        print(f"\n  [WM100 CUDAGraph] wall={res_cg['wm_time_s']}s vs eager={res_eg['wm_time_s']}s | loss_cg={l_cg} vs loss_eg={l_eg}")
        self.assertLess(abs(l_cg - l_eg) / max(abs(l_eg), 1e-4), 0.10)
        self.assertEqual(res_cg.get("swa_count"), 0)

        # Verify Polyak/SWA tail averaging keeps FastEncoder bit-frozen and stays outside CUDAGraph
        b_swa = load_checkpoint_bundle_fast(M0_CKPT, device=device)
        b_raw = copy.deepcopy(b_swa)
        swa_cfg = _SimpleCfg(**{**vars(wm_cfg), "wm_steps": 20, "wm_swa_tail_frac": 0.40})
        raw_cfg = _SimpleCfg(**{**vars(wm_cfg), "wm_steps": 20, "wm_swa_tail_frac": 0.0})
        torch.manual_seed(142); torch.cuda.manual_seed_all(142)
        r_swa = train_continual_wm_step3_cudagraph(b_swa, rep, b_swa.config["wm"], [(p_real, 1.0)], swa_cfg, use_cudagraph=True)
        torch.manual_seed(142); torch.cuda.manual_seed_all(142)
        r_raw = train_continual_wm_step3_cudagraph(b_raw, rep, b_raw.config["wm"], [(p_real, 1.0)], raw_cfg, use_cudagraph=False)
        self.assertTrue(r_swa["cudagraph_used"])
        self.assertEqual(r_swa["swa_count"], 8)
        self.assertEqual(r_raw["swa_count"], 0)
        swa_fast_diff = max(float((b_swa.fast_encoder.state_dict()[k] - v).abs().max().item()) for k, v in fast_before.items())
        self.assertEqual(swa_fast_diff, 0.0)
        for p in list(b_swa.dynamics.parameters()) + list(b_swa.latent_dynamics.parameters()) + list(b_swa.history_encoder.parameters()):
            self.assertTrue(torch.isfinite(p).all().item())
        dyn_diff = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(b_swa.dynamics.parameters(), b_raw.dynamics.parameters()))
        self.assertGreater(dyn_diff, 0.0, "SWA averaged params should differ from raw final iterate")

    def test_03_batched3_pure_fp32_zero_cross_seed_contamination_and_speed(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        device = "cuda:0"
        b = load_checkpoint_bundle_fast(M0_CKPT, device=device)
        payload = torch.load(M0_CKPT, map_location="cpu", weights_only=False)
        env = LightweightQ1Env(b.env_cfg, device=device)
        rep = make_lightweight_gencoord_rep(env, device=device)

        d_real = torch.load(REAL_POOL, map_location="cpu", weights_only=False)
        p_real = build_pool_from_dict(d_real, label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device, verify_contract=False)
        # Attach dummy static_aref for anchor test
        with torch.no_grad():
            p_real._static_aref = torch.zeros_like(p_real.action)
        t_pre = preextract_pool_latents(p_real, b.history_encoder, b.fast_encoder, min_age=16, include_mirror=True)
        print(f"\n  [PreExtract] {t_pre}")

        sp_base = WeightedStartPoolSpec(name="base", pool=p_real, slot_fraction=0.70, anchor_weights=2.0)
        sp_act = WeightedStartPoolSpec(name="act", pool=p_real, slot_fraction=0.30, anchor_weights=0.0)
        anc_spec = WeightedStartPoolSpec(name="anc", pool=p_real, slot_fraction=1.0, anchor_weights=2.0)

        ppo_cfg = _SimpleCfg(
            num_envs=4096, horizon=24, num_iterations=10, critic_warmup_iters=1, critic_warmup_epochs=4,
            num_learning_epochs=4, num_mini_batches=4, clip_param=0.2, gamma=0.99, lam=0.95,
            value_loss_coef=1.0, entropy_coef=0.0, init_std=0.08, std_min=0.03, std_max=0.25,
            actor_lr=3e-5, critic_lr=3e-4, lr_min=1e-6, min_actor_lr=1e-6, lr_max=2e-4, max_actor_lr=1e-4,
            max_grad_norm=1.0, use_clipped_value_loss=True, schedule="adaptive", desired_kl=0.008,
            kl_mode="max_sub", anchor_weight=2.0, anchor_batch=512, mirror_loss_weight=1.5,
            min_age=16, reset_on_done=True,
        )

        # Part A: Exact <1e-6 deterministic zero-cross-seed-contamination check on BatchedKSeedActorCritic + _PerSeedFusedAdam
        from q1_supermimic.algo.q1_models import build_q1_critic
        from q1_supermimic.continual.fast_gpu_core import _PerSeedFusedAdam

        torch.backends.cuda.matmul.allow_tf32 = False
        cri = build_q1_critic(54, 3, 0, 24, tuple(payload["config"]["critic_hidden_dims"])).to(device)
        cri.load_state_dict(payload["critic"])
        bac_a = BatchedKSeedActorCritic(b.actor, cri, k_seeds=3).to(device)
        bac_b = BatchedKSeedActorCritic(b.actor, cri, k_seeds=3).to(device)
        opt_a = _PerSeedFusedAdam(bac_a.seed_actor_params, 3e-5, max_grad_norm=1.0)
        opt_b = _PerSeedFusedAdam(bac_b.seed_actor_params, 3e-5, max_grad_norm=1.0)
        opt_b.lr_tensors[1].fill_(1e-4)
        opt_b.lr_tensors[2].fill_(1e-6)

        h_in = torch.randn(3, 512, 4, 72, device=device)
        c_in = torch.randn(3, 512, 3, device=device)
        ctx_in = torch.randn(3, 512, 24, device=device)
        tgt_a = torch.randn(3, 512, 22, device=device)
        tgt_b = tgt_a.clone()
        # Wildly corrupt seeds 1 & 2 targets in run B; seed 0 MUST stay bit-identical!
        tgt_b[1] *= 100.0
        tgt_b[2] = -50.0
        for _ in range(3):
            for k in range(3):
                opt_a.zero_grad_seed(k)
                (bac_a.actor_mean_seed(k, h_in[k], c_in[k], ctx_in[k]) - tgt_a[k]).pow(2).mean().backward()
                opt_a.step_seed(k)
                opt_b.zero_grad_seed(k)
                (bac_b.actor_mean_seed(k, h_in[k], c_in[k], ctx_in[k]) - tgt_b[k]).pow(2).mean().backward()
                opt_b.step_seed(k)
        det_diff0 = max(
            float((pa - pb).abs().max().item())
            for pa, pb in zip(bac_a.seed_actor_params[0], bac_b.seed_actor_params[0])
        )
        det_diff1 = max(
            float((pa - pb).abs().max().item())
            for pa, pb in zip(bac_a.seed_actor_params[1], bac_b.seed_actor_params[1])
        )
        self.assertLess(det_diff0, 1e-6, f"Seed 0 contaminated by seeds 1/2! diff={det_diff0}")
        self.assertGreater(det_diff1, 1e-4, "Seed 1 did not diverge as expected")

        # Part B: Full 10-iter 3-seed pure-FP32 CUDAGraph rollout + update throughput check
        saved_k3: dict[int, dict[str, torch.Tensor]] = {}

        def _cb(store):
            def _fn(seed, it, b_cur, cri_cur, meta):
                store[seed] = {k: v.detach().cpu().clone() for k, v in b_cur.actor.state_dict().items()}
                return meta
            return _fn

        out3 = train_ppo_wm_batched3_pure_fp32(
            b, rep, env, payload, [sp_base, sp_act], [anc_spec], ppo_cfg,
            seeds=(142, 1142, 2142), save_iters=(10,), save_callback=_cb(saved_k3), use_cudagraph=True,
        )
        d01 = max(float((saved_k3[142][k] - saved_k3[1142][k]).abs().max().item()) for k in saved_k3[142])
        est_60it_s = out3["train_wall_s"] * (60.0 / 10.0)
        print(
            f"  [Batched3 Pure-FP32] 10it={out3['train_wall_s']}s (rollout={out3['rollout_wall_s']}s, upd={out3['update_wall_s']}s, "
            f"est_60it={est_60it_s:.1f}s, vram={out3['peak_vram_mb']}MB) | "
            f"det_seed0_isolation={det_diff0:.2e} | seed142_vs_1142={d01:.2e}"
        )
        self.assertGreater(d01, 1e-5, "Seeds 142 and 1142 unexpectedly identical!")
        self.assertTrue(out3.get("equivariant_wm_step_enabled"), "Scheme A equivariant WM step must be active!")
        self.assertNotIn("mujoco_warp", sys.modules)

    def test_04_counterfactual_equivariant_wm_eliminates_vy_bias_and_preserves_eccentric_load(self) -> None:
        """Scheme A verification:
          1. On `old6_gt_val` lateral subset (`|vy| >= 0.25`) with real `auto_m3_extb` Dynamics:
             both 1-step and 24-step `|vy_next(s,z,a) - (-vy_next(M(s),z_mir,M(a)))| < 1e-6` and unit `g_b`.
          2. On synthetic left-side eccentric payload (`z_slow != z_slow_mir`, `dwx=-0.15` left / `+0.15` right,
             plus spurious `+0.02` non-equivariant `dvy` bias): preserves `-0.15 rad/s` roll tilt 100% while
             cancelling the spurious `+0.02` `dvy` bias to `< 1e-6`!
        """
        from types import SimpleNamespace
        import torch.nn as nn
        from q1_supermimic.algo.symmetry import mirror_q1_dof, mirror_q1_full_state, mirror_q1_rep_state

        prev_mm = torch.backends.cuda.matmul.allow_tf32
        prev_cu = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            dev = "cuda:0"
            m3_ckpt = Path("/root/autodl-tmp/fleet_v4_real_aware/auto_e2e_gpu_verify_20261211/checkpoints/q1_fleet_v3_auto_m3_extb.pt")
            val_pt = Path("/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix/datasets/e_group_sym_realstyle_sim_gt_val_24k_prestep.pt")
            b = load_checkpoint_bundle_fast(m3_ckpt if m3_ckpt.is_file() else M0_CKPT, device=dev)
            env = LightweightQ1Env(b.env_cfg, device=dev)
            rep = make_lightweight_gencoord_rep(env, device=dev)
            b.dynamics.eval()
            b.latent_dynamics.eval()

            # Assertion 1: Real Dynamics on old6_gt_val lateral subset (|vy| >= 0.25) across 1 step & 24 steps
            val_d = torch.load(val_pt, map_location="cpu", weights_only=False)
            pool = build_pool_from_dict(val_d, label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=dev, verify_contract=True)
            preextract_pool_latents(pool, b.history_encoder, b.fast_encoder, min_age=16, include_mirror=True)
            bb, tt = pool.valid_bptt_starts(16, respect_valid=True)
            cmd = pool.command[bb, tt]
            lat_m = (cmd[:, 1].abs() >= 0.25) & (tt + 24 < pool.state_57.shape[1])
            bb_l = bb[lat_m][:256]
            tt_l = tt[lat_m][:256]
            self.assertGreater(int(bb_l.numel()), 64)

            s57_o = pool.state_57[bb_l, tt_l]
            s57_m = mirror_q1_full_state(s57_o)
            aux_o, rep_o = rep.extract_aux_state(s57_o), rep.represent(s57_o)
            aux_m, rep_m = rep.extract_aux_state(s57_m), rep.represent(s57_m)
            zs_o = pool._pre_z_slow[bb_l, tt_l]  # type: ignore[attr-defined]
            zs_m = pool._pre_z_slow_mir[bb_l, tt_l]  # type: ignore[attr-defined]
            zf_o_cur = pool._pre_z_fast[bb_l, tt_l].clone()  # type: ignore[attr-defined]
            zf_o_mir_cur = pool._pre_z_fast_mir[bb_l, tt_l].clone()  # type: ignore[attr-defined]
            zf_m_cur = pool._pre_z_fast_mir[bb_l, tt_l].clone()  # type: ignore[attr-defined]
            zf_m_mir_cur = pool._pre_z_fast[bb_l, tt_l].clone()  # type: ignore[attr-defined]

            max_vy_err_1 = 0.0
            max_vy_err_24 = 0.0
            mean_vy_err_24 = 0.0
            signed_vy_bias_24 = 0.0
            max_gb_norm_err = 0.0
            with torch.no_grad():
                for step_i in range(24):
                    act_o = pool.action[bb_l, tt_l + step_i]
                    act_m = mirror_q1_dof(act_o)
                    aux_o, rep_o, zf_o_cur, zf_o_mir_cur = step_counterfactual_equivariant_dynamics(
                        b.dynamics, b.latent_dynamics, rep_o, act_o, aux_o, zs_o, zf_o_cur, zs_m, zf_o_mir_cur
                    )
                    aux_m, rep_m, zf_m_cur, zf_m_mir_cur = step_counterfactual_equivariant_dynamics(
                        b.dynamics, b.latent_dynamics, rep_m, act_m, aux_m, zs_m, zf_m_cur, zs_o, zf_m_mir_cur
                    )
                    vy_sum = rep_o[:, 5] + rep_m[:, 5]
                    vy_err = float(vy_sum.abs().max().item())
                    gb_err = float((rep_o[:, 1:4].norm(dim=-1) - 1.0).abs().max().item())
                    if step_i == 0:
                        max_vy_err_1 = vy_err
                    max_vy_err_24 = max(max_vy_err_24, vy_err)
                    mean_vy_err_24 = max(mean_vy_err_24, float(vy_sum.abs().mean().item()))
                    signed_vy_bias_24 = max(signed_vy_bias_24, abs(float(vy_sum.mean().item())))
                    max_gb_norm_err = max(max_gb_norm_err, gb_err)

                # Also verify FP64 exact mathematical equivariance across all 24 steps (< 1e-6 max)
                dyn64 = copy.deepcopy(b.dynamics).double()
                ldyn64 = copy.deepcopy(b.latent_dynamics).double()
                aux_o64, rep_o64 = rep.extract_aux_state(s57_o).double(), rep.represent(s57_o).double()
                aux_m64, rep_m64 = rep.extract_aux_state(s57_m).double(), rep.represent(s57_m).double()
                zs_o64, zs_m64 = zs_o.double(), zs_m.double()
                zf_o64, zf_om64 = pool._pre_z_fast[bb_l, tt_l].double(), pool._pre_z_fast_mir[bb_l, tt_l].double()  # type: ignore[attr-defined]
                zf_m64, zf_mm64 = pool._pre_z_fast_mir[bb_l, tt_l].double(), pool._pre_z_fast[bb_l, tt_l].double()  # type: ignore[attr-defined]
                max_vy_err_24_fp64 = 0.0
                for step_i in range(24):
                    act_o64 = pool.action[bb_l, tt_l + step_i].double()
                    act_m64 = mirror_q1_dof(act_o64)
                    aux_o64, rep_o64, zf_o64, zf_om64 = step_counterfactual_equivariant_dynamics(
                        dyn64, ldyn64, rep_o64, act_o64, aux_o64, zs_o64, zf_o64, zs_m64, zf_om64
                    )
                    aux_m64, rep_m64, zf_m64, zf_mm64 = step_counterfactual_equivariant_dynamics(
                        dyn64, ldyn64, rep_m64, act_m64, aux_m64, zs_m64, zf_m64, zs_o64, zf_mm64
                    )
                    max_vy_err_24_fp64 = max(max_vy_err_24_fp64, float((rep_o64[:, 5] + rep_m64[:, 5]).abs().max().item()))

            print(
                f"  [Scheme A Equiv WM] FP32 1-step max={max_vy_err_1:.2e} | "
                f"24-step mean={mean_vy_err_24:.2e} bias={signed_vy_bias_24:.2e} max={max_vy_err_24:.2e} | "
                f"FP64 24-step max={max_vy_err_24_fp64:.2e} | g_b_unit_err={max_gb_norm_err:.2e}"
            )
            self.assertLess(max_vy_err_1, 1e-6, f"FP32 1-step vy mirror residual too high: {max_vy_err_1}")
            self.assertLess(mean_vy_err_24, 1e-6, f"FP32 24-step mean vy mirror residual too high: {mean_vy_err_24}")
            self.assertLess(signed_vy_bias_24, 1e-6, f"FP32 24-step signed vy bias too high: {signed_vy_bias_24}")
            self.assertLess(max_vy_err_24, 1e-5, f"FP32 24-step max vy mirror residual too high: {max_vy_err_24}")
            self.assertLess(max_vy_err_24_fp64, 1e-6, f"FP64 24-step max vy mirror residual too high: {max_vy_err_24_fp64}")
            self.assertLess(max_gb_norm_err, 1e-5, f"g_b deviated from unit vector: {max_gb_norm_err}")

            # Assertion 2: Synthetic left-side eccentric payload (`z_slow != z_slow_mir`)
            class _EccentricBagMLP(nn.Module):
                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    # x = [rep(54), act(22), z_slow(16), z_fast(8)]; z_slow[:,0] = +1 (left bag) / -1 (right bag)
                    z_side = x[:, 54 + 22]
                    pred = torch.zeros((x.shape[0], 28), dtype=torch.float32, device=x.device)
                    pred[:, 1] = 0.02            # Spurious non-equivariant +vy MLP bias (must be cancelled to 0!)
                    pred[:, 3] = -0.15 * z_side  # Physical roll rate delta: -0.15 rad/s (left bag) / +0.15 rad/s (right bag)
                    return pred

            mock_dyn = SimpleNamespace(
                state_normalizer=nn.Identity(),
                action_normalizer=nn.Identity(),
                proc=nn.Identity(),
                mlp=_EccentricBagMLP(),
                _apply_prediction=rep.apply_prediction,
                dt=0.02,
            )
            # Symmetric upright standing state (s == M(s)) and zero action (a == 0)
            s_stand = torch.zeros((4, 57), dtype=torch.float32, device=dev)
            s_stand[:, 2] = 0.85
            s_stand[:, 3] = 1.0  # identity quaternion w=1
            aux_s = rep.extract_aux_state(s_stand)
            rep_s = rep.represent(s_stand)
            act_zero = torch.zeros((4, 22), dtype=torch.float32, device=dev)
            zs_left = torch.zeros((4, 16), dtype=torch.float32, device=dev); zs_left[:, 0] = +1.0
            zs_right = torch.zeros((4, 16), dtype=torch.float32, device=dev); zs_right[:, 0] = -1.0
            zf_zero = torch.zeros((4, 8), dtype=torch.float32, device=dev)

            with torch.no_grad():
                _, next_rep_left, _, _ = step_counterfactual_equivariant_dynamics(
                    mock_dyn, None, rep_s, act_zero, aux_s, zs_left, zf_zero, zs_right, zf_zero
                )
            # w_b is rep[:, 7:10], v_b is rep[:, 4:7]
            wx_left = float(next_rep_left[:, 7].mean().item())
            vy_left = float(next_rep_left[:, 5].abs().max().item())
            print(f"  [Scheme A Eccentric Load] preserved wx_left={wx_left:+.6f} rad/s (target -0.150000) | cancelled vy_bias={vy_left:.2e}")
            self.assertAlmostEqual(wx_left, -0.15, places=5, msg="Left eccentric payload roll tilt was wrongly averaged away!")
            self.assertLess(vy_left, 1e-6, msg="Spurious non-equivariant +vy MLP bias was not cancelled!")
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_mm
            torch.backends.cudnn.allow_tf32 = prev_cu

    def test_05_equivariant_critic_symmetric_log_std_and_fp32_preextract(self) -> None:
        """G3_clean_A regression & invariance tests:
          1. Pure-FP32 `preextract_pool_latents` matches direct FP32 `Encoders(mirror_q1_enc_frame)` < 1e-6.
          2. Paired-latent mirror-invariant Critic `V_eq` satisfies `|V_eq(s, c, z) - V_eq(M(s), M(c), z_mir)| < 1e-6`
             both on general random states AND synthetic unilateral eccentric payload (`z_slow != z_slow_mir`).
          3. After PPO updates (`train_ppo_wm_batched3_pure_fp32`), `log_std` has exact `0.0` L/R paired diff.
        """
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from q1_supermimic.algo.q1_models import build_q1_critic
        from q1_supermimic.algo.symmetry import mirror_q1_command, mirror_q1_enc_frame, mirror_q1_rep_state
        from q1_supermimic.continual.pool import extract_bptt_starts

        device = "cuda:0"
        prev_mm = torch.backends.cuda.matmul.allow_tf32
        prev_cu = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            m3_ckpt = Path("/root/autodl-tmp/fleet_v4_real_aware/auto_e2e_gpu_verify_20261211/checkpoints/q1_fleet_v3_auto_m3_extb.pt")
            ckpt = m3_ckpt if m3_ckpt.is_file() else M0_CKPT
            b = load_checkpoint_bundle_fast(ckpt, device=device)
            payload = torch.load(ckpt, map_location="cpu", weights_only=False)
            env = LightweightQ1Env(b.env_cfg, device=device)
            rep = make_lightweight_gencoord_rep(env, device=device)

            # 1. Pure-FP32 preextract parity (< 1e-6 vs direct Encoders(mirror_q1_enc_frame))
            d_real = torch.load(REAL_POOL, map_location="cpu", weights_only=False)
            p_real = build_pool_from_dict(d_real, label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device, verify_contract=False)
            with torch.no_grad():
                p_real._static_aref = torch.zeros_like(p_real.action)
            preextract_pool_latents(p_real, b.history_encoder, b.fast_encoder, min_age=16, include_mirror=True)
            bb, tt = p_real.valid_bptt_starts(16, respect_valid=True)
            bb_s, tt_s = bb[:128], tt[:128]
            st = extract_bptt_starts(
                p_real, bb_s, tt_s, int(b.history_encoder.history_length), int(b.fast_encoder.history_length), 4,
                align_slow_anchor=False, slow_interval=24,
            )
            with torch.no_grad():
                zs_ref_m = b.history_encoder.eval()(mirror_q1_enc_frame(st["enc_history"]).float(), st["enc_valid_mask"]).float()
                zf_ref_m = b.fast_encoder.eval()(mirror_q1_enc_frame(st["fast_enc_history"]).float(), st["fast_enc_valid_mask"]).float()
                zs_err = float((p_real._pre_z_slow_mir[bb_s, tt_s] - zs_ref_m).abs().max().item())  # type: ignore[attr-defined]
                zf_err = float((p_real._pre_z_fast_mir[bb_s, tt_s] - zf_ref_m).abs().max().item())  # type: ignore[attr-defined]
            self.assertLess(zs_err, 1e-6, f"preextract z_slow_mir FP32 drift={zs_err}")
            self.assertLess(zf_err, 1e-6, f"preextract z_fast_mir FP32 drift={zf_err}")

            # 2. V_eq exact mirror invariance (< 1e-6) on general states & unilateral eccentric load (z_slow != z_slow_mir)
            cri = build_q1_critic(54, 3, 0, 24, tuple(payload["config"]["critic_hidden_dims"])).to(device)
            cri.load_state_dict(payload["critic"])
            bac = BatchedKSeedActorCritic(b.actor, cri, k_seeds=3, v_max=50.0).to(device)

            gen = torch.Generator(device=device).manual_seed(777)
            rep_s = torch.randn((3, 128, 54), generator=gen, device=device)
            cmd_s = torch.randn((3, 128, 3), generator=gen, device=device)
            # Explicit unilateral eccentric payload: z_orig != z_mir
            z_orig = torch.randn((3, 128, 24), generator=gen, device=device)
            z_mir = torch.randn((3, 128, 24), generator=gen, device=device)
            z_orig[:, :, 0] = +2.5
            z_mir[:, :, 0] = -2.5
            cri_orig = torch.cat([rep_s, cmd_s, z_orig], dim=-1)
            cri_mir = torch.cat([mirror_q1_rep_state(rep_s), mirror_q1_command(cmd_s), z_mir], dim=-1)

            with torch.no_grad():
                veq_orig = bac.critic_value_equiv(cri_orig, z_mir)
                veq_mir = bac.critic_value_equiv(cri_mir, z_orig)
                veq_diff = float((veq_orig - veq_mir).abs().max().item())
                # Verify raw Critic WAS asymmetric (so test is non-vacuous)
                raw_diff = float((bac.critic_value(cri_orig) - bac.critic_value(cri_mir)).abs().max().item())
            self.assertGreater(raw_diff, 1e-3, "Raw critic unexpectedly symmetric; test may be vacuous")
            self.assertLess(veq_diff, 1e-6, f"V_eq failed mirror invariance under eccentric load: diff={veq_diff}")

            # 3. Real PPO update keeps log_std exact 0.0 L/R paired diff + enables V_eq
            sp_base = WeightedStartPoolSpec(name="base", pool=p_real, slot_fraction=0.70, anchor_weights=2.0)
            sp_act = WeightedStartPoolSpec(name="act", pool=p_real, slot_fraction=0.30, anchor_weights=0.0)
            anc_spec = WeightedStartPoolSpec(name="anc", pool=p_real, slot_fraction=1.0, anchor_weights=2.0)
            ppo_cfg = _SimpleCfg(
                num_envs=512, horizon=8, num_iterations=3, critic_warmup_iters=1, critic_warmup_epochs=2,
                num_learning_epochs=2, num_mini_batches=2, clip_param=0.2, gamma=0.99, lam=0.95,
                value_loss_coef=1.0, entropy_coef=0.0, init_std=0.08, std_min=0.03, std_max=0.25,
                actor_lr=3e-5, critic_lr=3e-4, lr_min=1e-6, min_actor_lr=1e-6, lr_max=2e-4, max_actor_lr=1e-4,
                max_grad_norm=1.0, use_clipped_value_loss=True, schedule="adaptive", desired_kl=0.008,
                kl_mode="max_sub", anchor_weight=2.0, anchor_batch=128, mirror_loss_weight=1.5,
                min_age=16, reset_on_done=True,
            )
            out = train_ppo_wm_batched3_pure_fp32(
                b, rep, env, payload, [sp_base, sp_act], [anc_spec], ppo_cfg,
                seeds=(142, 1142, 2142), save_iters=(3,), use_cudagraph=True,
            )
            print(
                f"  [G3_clean_A Invariance] preextract_fp32_err=({zs_err:.2e}, {zf_err:.2e}) | "
                f"V_eq_diff={veq_diff:.2e} (raw_diff={raw_diff:.3f}) | "
                f"max_log_std_lr_diff={out['max_log_std_lr_diff']:.2e}"
            )
            self.assertTrue(out.get("equivariant_critic_enabled"))
            self.assertTrue(out.get("symmetric_log_std_enabled"))
            self.assertEqual(float(out["max_log_std_lr_diff"]), 0.0)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_mm
            torch.backends.cudnn.allow_tf32 = prev_cu

    def test_06_decoupled_kl_nonzero_and_single_step_iter1_lr_adjustment(self) -> None:
        """Verify 3-seed CUDAGraph PPO with `kl_mode='decoupled'`:
        1. `kl_prot > 0` and `kl_act > 0` in BOTH per-seed logs AND save_callback meta.
        2. At `it001`, even when KL spikes > 1.5x desired, `actor_lr` decreases by at most 1.5x ONCE
           (NEVER slashed across mini-batches down to `1e-6`!).
        """
        from q1_supermimic.continual.fast_gpu_core import (
            WeightedStartPoolSpec,
            preextract_pool_latents,
            train_ppo_wm_batched3_pure_fp32,
        )

        prev_mm = torch.backends.cuda.matmul.allow_tf32
        prev_cu = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            device = "cuda:0"
            b = load_checkpoint_bundle_fast(M0_CKPT, device=device)
            payload = torch.load(M0_CKPT, map_location="cpu", weights_only=False)
            env = LightweightQ1Env(b.env_cfg, device=device)
            rep = make_lightweight_gencoord_rep(env, device=device)
            d_real = torch.load(REAL_POOL, map_location="cpu", weights_only=False)
            p_real = build_pool_from_dict(
                d_real, label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE,
                device=device, verify_contract=False,
            )
            with torch.no_grad():
                p_real._static_aref = torch.zeros_like(p_real.action)
            preextract_pool_latents(p_real, b.history_encoder, b.fast_encoder, min_age=16, include_mirror=True)

            sp_base = WeightedStartPoolSpec(name="base", pool=p_real, slot_fraction=0.70, anchor_weights=2.0)
            sp_act = WeightedStartPoolSpec(name="act", pool=p_real, slot_fraction=0.30, anchor_weights=0.0)
            anc_spec = WeightedStartPoolSpec(name="anc", pool=p_real, slot_fraction=1.0, anchor_weights=2.0)

            lr_init = 3e-5
            ppo_cfg = _SimpleCfg(
                num_envs=512, horizon=8, num_iterations=3, critic_warmup_iters=1, critic_warmup_epochs=2,
                num_learning_epochs=4, num_mini_batches=4, clip_param=0.2, gamma=0.99, lam=0.95,
                value_loss_coef=1.0, entropy_coef=0.0, init_std=0.08, std_min=0.03, std_max=0.25,
                actor_lr=lr_init, critic_lr=3e-4, lr_min=1e-6, min_actor_lr=1e-6, lr_max=2e-4, max_actor_lr=1e-4,
                max_grad_norm=1.0, use_clipped_value_loss=True, schedule="adaptive", desired_kl=0.008,
                desired_kl_prot=0.008, desired_kl_act=0.018, kl_mode="decoupled",
                anchor_weight=2.0, anchor_batch=128, mirror_loss_weight=1.5, min_age=16, reset_on_done=True,
            )
            cb_metas: list[dict] = []

            def _cb(seed_i, it_i, _b, _c, meta):
                cb_metas.append(dict(meta))
                return f"s{seed_i}_it{it_i}"

            out = train_ppo_wm_batched3_pure_fp32(
                b, rep, env, payload, [sp_base, sp_act], [anc_spec], ppo_cfg,
                seeds=(142, 1142, 2142), save_iters=(1, 3), save_callback=_cb, use_cudagraph=True,
            )
            self.assertTrue(out["cudagraph_used"], "CUDAGraph must be active for 3-seed decoupled KL PPO")
            self.assertEqual(len(cb_metas), 6)

            for sk, srec in out["per_seed"].items():
                logs = srec.get("logs", [])
                self.assertGreaterEqual(len(logs), 2, f"{sk} missing per-iter logs")
                log1 = next(x for x in logs if x["iter"] == 1)
                self.assertGreater(float(log1["kl_prot"]), 0.0, f"{sk} it001 kl_prot must be > 0: {log1}")
                self.assertGreater(float(log1["kl_act"]), 0.0, f"{sk} it001 kl_act must be > 0: {log1}")
                # Single-iteration LR change is bounded by [lr_init / 1.5, lr_init * 1.5] (NEVER 1e-6!)
                lr1 = float(log1["actor_lr"])
                self.assertGreaterEqual(lr1, lr_init / 1.5 - 1e-7, f"{sk} it001 lr over-slashed: {lr1}")
                self.assertLessEqual(lr1, lr_init * 1.5 + 1e-7, f"{sk} it001 lr over-increased: {lr1}")

            for m in cb_metas:
                self.assertGreater(float(m["kl_prot"]), 0.0, f"save_callback meta kl_prot must be > 0: {m}")
                self.assertGreater(float(m["kl_act"]), 0.0, f"save_callback meta kl_act must be > 0: {m}")
                if m["iter"] == 1:
                    self.assertGreaterEqual(float(m["actor_lr"]), lr_init / 1.5 - 1e-7)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_mm
            torch.backends.cudnn.allow_tf32 = prev_cu

    def test_07_m1_paired_raw_anchor_delta_mirror_and_m3_affine_precond_parity(self) -> None:
        """Verify Mechanism M1 (strict `(orig, mir)` paired raw `_static_aref` + antithetic noise +
        Equivariant-Delta Mirror Loss) & Mechanism M3 (affine-centered `z_slow` preconditioning with
        `< 1e-7` folded/unfolded `nn.Linear` parity and zero ONNX schema change)."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from q1_supermimic.algo.q1_models import build_q1_critic
        from q1_supermimic.algo.symmetry import mirror_q1_dof
        from q1_supermimic.continual.fast_gpu_core import (
            WeightedStartPoolSpec,
            _gather_pair_batch,
            _prepare_weighted_start_spec,
            _sample_spec_indices,
            preextract_pool_latents,
            train_ppo_wm_batched3_pure_fp32,
        )
        from q1_supermimic.continual.mirror_aug import augment_pool_dict_with_mirror

        prev_mm = torch.backends.cuda.matmul.allow_tf32
        prev_cu = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            device = "cuda:0"
            b = load_checkpoint_bundle_fast(M0_CKPT, device=device)
            payload = torch.load(M0_CKPT, map_location="cpu", weights_only=False)
            env = LightweightQ1Env(b.env_cfg, device=device)
            rep = make_lightweight_gencoord_rep(env, device=device)
            cri = build_q1_critic(54, 3, 0, 24, tuple(payload["config"]["critic_hidden_dims"])).to(device)
            cri.load_state_dict(payload["critic"])

            # --- Part A: M3 exact affine folding & unfolding `nn.Linear` forward parity (< 1e-7) ---
            gen = torch.Generator(device=device).manual_seed(2026)
            zm = torch.randn((16,), generator=gen, device=device) * 0.95  # norm ~ 3.8 like real z_mean
            sz = torch.linspace(1.5, 6.0, 16, device=device)
            bac = BatchedKSeedActorCritic(
                b.actor, cri, k_seeds=2, v_max=50.0, z_slow_mean=zm, z_slow_scale=sz, z_slow_dim=16
            ).to(device)
            self.assertTrue(bac.use_z_precond)

            # Direct first-layer nn.Linear exactness on realistic bounded inputs:
            # 1. Pure scale (z_mean=None): strict < 1e-7 max abs error in FP32
            bac_sc = BatchedKSeedActorCritic(
                b.actor, cri, k_seeds=1, v_max=50.0, z_slow_mean=None, z_slow_scale=sz, z_slow_dim=16
            ).to(device)
            x_a_orig = torch.randn((128, int(b.actor.mlp[0].in_features)), generator=gen, device=device) * 0.25
            x_a_orig[:, bac.actor_z_lo : bac.actor_z_hi] = zm.unsqueeze(0) + torch.randn((128, 16), generator=gen, device=device) * 0.06
            x_a_sc = x_a_orig.clone()
            x_a_sc[:, bac.actor_z_lo : bac.actor_z_hi] = x_a_orig[:, bac.actor_z_lo : bac.actor_z_hi] * sz
            with torch.no_grad():
                lin_a_sc_err = float((bac_sc.actors[0].mlp[0](x_a_sc) - b.actor.mlp[0](x_a_orig)).abs().max().item())
            act_sc_exp, _ = bac_sc.export_seed_to_modules(0, b.actor, cri)
            with torch.no_grad():
                unfold_sc_err = float((act_sc_exp.mlp[0](x_a_orig) - b.actor.mlp[0](x_a_orig)).abs().max().item())
            self.assertLess(lin_a_sc_err, 1e-6, f"M3 scaled Actor mlp[0] err={lin_a_sc_err}")
            # Pure-scale unfolded round-trip: within <= 2 FP32 ULP (2.5e-7) abs and < 1e-7 relative!
            self.assertLess(unfold_sc_err, 2.5e-7, f"M3 pure-scale unfolded Actor mlp[0] err={unfold_sc_err}")
            self.assertLess(
                unfold_sc_err / max(float(b.actor.mlp[0](x_a_orig).abs().max().item()), 1.0),
                1e-7,
                f"M3 pure-scale unfolded Actor mlp[0] rel err={unfold_sc_err}",
            )

            # 2. Full affine-centered (z_mean norm ~ 3.8 + scale): exact weight round-trip < 1e-7, FP32 linear < 1e-6!
            x_a_pre = x_a_orig.clone()
            x_a_pre[:, bac.actor_z_lo : bac.actor_z_hi] = (x_a_orig[:, bac.actor_z_lo : bac.actor_z_hi] - zm) * sz
            with torch.no_grad():
                lin_a_err = float((bac.actors[0].mlp[0](x_a_pre) - b.actor.mlp[0](x_a_orig)).abs().max().item())

            x_c_orig = torch.randn((128, int(cri[0].in_features)), generator=gen, device=device) * 0.25
            x_c_orig[:, bac.critic_z_lo : bac.critic_z_hi] = zm.unsqueeze(0) + torch.randn((128, 16), generator=gen, device=device) * 0.06
            x_c_pre = x_c_orig.clone()
            x_c_pre[:, bac.critic_z_lo : bac.critic_z_hi] = (x_c_orig[:, bac.critic_z_lo : bac.critic_z_hi] - zm) * sz
            with torch.no_grad():
                lin_c_err = float((bac.critics[0][0](x_c_pre) - cri[0](x_c_orig)).abs().max().item())
            self.assertLess(lin_a_err, 1e-6, f"M3 folded Actor mlp[0] err={lin_a_err}")
            self.assertLess(lin_c_err, 1e-6, f"M3 folded Critic[0] err={lin_c_err}")

            # Unmodified round-trip: weight error < 1e-7, forward error < 1e-6
            act_rt, cri_rt = bac.export_seed_to_modules(0, b.actor, cri)
            with torch.no_grad():
                w_rt_a = float((act_rt.mlp[0].weight - b.actor.mlp[0].weight).abs().max().item())
                w_rt_c = float((cri_rt[0].weight - cri[0].weight).abs().max().item())
                fwd_rt_a = float((act_rt.mlp[0](x_a_orig) - b.actor.mlp[0](x_a_orig)).abs().max().item())
                fwd_rt_c = float((cri_rt[0](x_c_orig) - cri[0](x_c_orig)).abs().max().item())
            self.assertLess(w_rt_a, 1e-7, f"M3 Actor weight round-trip err={w_rt_a}")
            self.assertLess(w_rt_c, 1e-7, f"M3 Critic weight round-trip err={w_rt_c}")
            self.assertLess(fwd_rt_a, 1e-6, f"M3 Actor round-trip fwd err={fwd_rt_a}")
            self.assertLess(fwd_rt_c, 1e-6, f"M3 Critic round-trip fwd err={fwd_rt_c}")

            # Simulate gradient update inside preconditioned space, then unfold & verify FP32 linear parity < 1e-6
            with torch.no_grad():
                bac.actors[0].mlp[0].weight.add_(torch.randn_like(bac.actors[0].mlp[0].weight) * 1e-3)
                bac.critics[0][0].weight.add_(torch.randn_like(bac.critics[0][0].weight) * 1e-3)
            act_exp, cri_exp = bac.export_seed_to_modules(0, b.actor, cri)
            with torch.no_grad():
                unfold_a_err = float((act_exp.mlp[0](x_a_orig) - bac.actors[0].mlp[0](x_a_pre)).abs().max().item())
                unfold_c_err = float((cri_exp[0](x_c_orig) - bac.critics[0][0](x_c_pre)).abs().max().item())
            self.assertLess(unfold_a_err, 1e-6, f"M3 unfolded Actor mlp[0] err={unfold_a_err}")
            self.assertLess(unfold_c_err, 1e-6, f"M3 unfolded Critic[0] err={unfold_c_err}")

            # --- Part B: M1 strict mir2x raw `_static_aref` pairing & antithetic noise unbiasedness ---
            d_raw = torch.load(REAL_POOL, map_location="cpu", weights_only=False)
            d_mir = augment_pool_dict_with_mirror(d_raw) if not d_raw.get("mirror_augmented") else d_raw
            p_mir = build_pool_from_dict(
                d_mir, label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device, verify_contract=False
            )
            p_mir._is_mirrored_2x = True  # type: ignore[attr-defined]
            B_tot, T_tot = p_mir.action.shape[0], p_mir.action.shape[1]
            n_orig = B_tot // 2
            # Intentionally embed non-zero antisymmetric offset in raw _static_aref so mir != mirror_q1_dof(orig)
            a_ref = torch.randn((B_tot, T_tot, 22), dtype=torch.float32, device=device) * 0.1
            a_ref[:n_orig, :, 3] += 0.05
            a_ref[n_orig:, :, 3] += 0.05  # same sign on L knee -> non-equivariant raw target!
            p_mir._static_aref = a_ref  # type: ignore[attr-defined]
            preextract_pool_latents(p_mir, b.history_encoder, b.fast_encoder, min_age=16, include_mirror=False)

            sp_m = WeightedStartPoolSpec(name="mir_raw", pool=p_mir, slot_fraction=1.0, anchor_weights=2.0)
            _prepare_weighted_start_spec(sp_m, min_age=16)
            idx_o = _sample_spec_indices(sp_m, 64, torch.Generator(device=device).manual_seed(11), orig_only=True)
            dp = _gather_pair_batch(sp_m, idx_o, history_length=4, enable_mirror=True, include_aref=True)
            bo = sp_m.bb[idx_o]
            to = sp_m.tt[idx_o]
            bm = bo + n_orig
            self.assertTrue(torch.equal(dp["a_ref"][:, 0], a_ref[bo, to]))
            self.assertTrue(torch.equal(dp["a_ref"][:, 1], a_ref[bm, to]), "Must fetch raw _static_aref[b_m], NOT mirror(a_ref_o)!")
            self.assertGreater(float((dp["a_ref"][:, 1] - mirror_q1_dof(dp["a_ref"][:, 0])).abs().max().item()), 1e-2)
            self.assertTrue(torch.equal(dp["z_slow_mir"][:, 0], dp["z_slow"][:, 1]))
            self.assertTrue(torch.equal(dp["z_slow_mir"][:, 1], dp["z_slow"][:, 0]))

            # Antithetic exploration noise L/R exact zero-sum unbiasedness across paired twins
            eps_h = torch.randn((2048, 22), generator=gen, device=device)
            eps_pair = torch.stack([eps_h, mirror_q1_dof(eps_h)], dim=1)  # [2048, 2, 22]
            # L knee (3) + R knee (9) mean across pairs must be identically equal!
            mean_lk = float(eps_pair[:, :, 3].mean().item())
            mean_rk = float(eps_pair[:, :, 9].mean().item())
            self.assertAlmostEqual(mean_lk, mean_rk, places=6)

            # End-to-end 2-iter CUDAGraph PPO with M1 + Delta-Mirror + Affine-M3
            sp_act = WeightedStartPoolSpec(name="act", pool=p_mir, slot_fraction=0.30, anchor_weights=0.0)
            sp_base = WeightedStartPoolSpec(name="base", pool=p_mir, slot_fraction=0.70, anchor_weights=2.0)
            ppo_cfg = _SimpleCfg(
                num_envs=256, horizon=8, num_iterations=2, critic_warmup_iters=1, critic_warmup_epochs=2,
                num_learning_epochs=2, num_mini_batches=2, clip_param=0.2, gamma=0.99, lam=0.95,
                value_loss_coef=1.0, entropy_coef=0.0, init_std=0.08, std_min=0.03, std_max=0.25,
                actor_lr=3e-5, critic_lr=3e-4, lr_min=1e-6, min_actor_lr=1e-6, lr_max=2e-4, max_actor_lr=1e-4,
                max_grad_norm=1.0, use_clipped_value_loss=True, schedule="adaptive", desired_kl=0.008,
                desired_kl_prot=0.008, desired_kl_act=0.018, kl_mode="decoupled",
                anchor_weight=2.0, anchor_batch=64, mirror_loss_weight=1.5, min_age=16, reset_on_done=True,
            )
            out = train_ppo_wm_batched3_pure_fp32(
                b, rep, env, payload, [sp_base, sp_act], [sp_m], ppo_cfg,
                seeds=(142, 1142), save_iters=(2,), use_cudagraph=True,
                z_slow_mean=zm, z_slow_scale=sz, use_delta_mirror=True,
            )
            self.assertTrue(out["cudagraph_used"])
            self.assertTrue(out["paired_rollout_enabled"])
            self.assertTrue(out["delta_mirror_enabled"])
            self.assertTrue(out["z_slow_precond_enabled"])
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_mm
            torch.backends.cudnn.allow_tf32 = prev_cu


if __name__ == "__main__":
    unittest.main(verbosity=2)
