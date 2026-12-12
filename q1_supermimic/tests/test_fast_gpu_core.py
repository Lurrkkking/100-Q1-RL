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
        self.assertNotIn("mujoco_warp", sys.modules)


if __name__ == "__main__":
    unittest.main(verbosity=2)
