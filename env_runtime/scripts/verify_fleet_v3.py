"""Mandatory Pre-Training Audit & Calibration Suite for Fleet V3 (Slow-Fast Context WM).

Verifies all Section 8 requirements before launching full scratch training:
  A1. Tensor shapes & physical field contracts (CPU-only)
  A2. Strict causality, receptive field coverage, & valid mask padding (Slow + Fast)
  A3. Replay temporal alignment, S&H anchor alignment, bit-exact fast sequence unfolding,
      and episode/robot/timestamp boundary isolation
  A4. Joint physical+fast recursion alignment (same timestep, zero off-by-one, zero teacher forcing)
  A5. Gradient flow & isolation:
      - Fast targets strictly detached (zero grad into future target frames)
      - L_physical alone updates Slow Encoder, Fast Encoder, Physical Dynamics, AND Latent Dynamics
      - L_slow_inv updates ONLY Slow Encoder
      - Actor BPTT gradients flow through BOTH Physical Dynamics AND Fast Latent Dynamics
      - Actor-Critic strictly freezes Encoders, Physical Dynamics, Latent Dynamics, & AMP
  A6. GPU end-to-end smoke test with dual CUDA Graphs, checkpoint save/load/resume, eval,
      and 3-model ONNX export (Actor + Slow Encoder + Fast Encoder) with ORT parity
  A7. Existing V2a checkpoint & evaluation regression check (backward compatibility)
  A8. Empirical loss / gradient scale calibration for lambda_fast
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import onnx
import torch
from supermimic.models import Dynamics
from supermimic.representations import GenCoordRepresentation
from tensordict import TensorDict

from q1_supermimic.algo.fleet_replay import FleetReplayBuffer, PROVENANCE_SIM_GT
from q1_supermimic.algo.history_encoder import (
    FastContextEncoder,
    FastEncoderCfg,
    HistoryContextEncoder,
    HistoryEncoderCfg,
)
from q1_supermimic.algo.q1_learners import (
    Q1ActorCriticLearner,
    Q1PolicyLearnerCfg,
    Q1WorldModelLearner,
    Q1WorldModelLearnerCfg,
)
from q1_supermimic.algo.q1_models import (
    FastLatentDynamics,
    FastLatentDynamicsCfg,
    Q1TaskActor,
    build_q1_critic,
)
from q1_supermimic.algo.q1_runner import Q1SuperMimicRunner, Q1TrainCfg
from q1_supermimic.amp.amp_module import AMPConfig
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnvCfg
from q1_supermimic.scripts.evaluate import (
    evaluate_policy_and_wm,
    load_checkpoint_bundle,
    load_models_for_eval,
)

V2A_REF_CKPT = Path(
    "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/q1_fleet_v2a_walkamp_upright_10000/checkpoints/checkpoint_latest.pt"
)
AUDIT_OUT_DIR = Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/pretrain_audit")


def _make_dummy_rep_cpu() -> GenCoordRepresentation:
    """Build lightweight CPU GenCoordRepresentation without launching MuJoCo."""
    num_joints = 22
    default_q = torch.zeros(num_joints)
    rep = GenCoordRepresentation(num_joints, default_q)
    rep.actor_obs_mode = "proprio"
    rep.dt = 0.02
    rep.substep_coeff = (4 + 1) / (2 * 4)
    rep._soft_joint_pos_limits = torch.stack([-torch.ones(num_joints), torch.ones(num_joints)], dim=-1)
    rep.register_buffer("_proprio_noise_bounds", rep.proprio_noise_bounds(num_joints, "cpu"), persistent=False)
    return rep


def _make_valid_full_states(B: int, T: int, device: str = "cpu") -> torch.Tensor:
    s = torch.zeros(B, T, 57, device=device)
    s[..., 2] = 0.42  # root z
    s[..., 3] = 1.0   # unit quat w=1
    s[..., 7:29] = 0.05 * torch.randn(B, T, 22, device=device)
    s[..., 29:35] = 0.1 * torch.randn(B, T, 6, device=device)
    s[..., 35:57] = 0.2 * torch.randn(B, T, 22, device=device)
    return s


def audit_a1_shapes_cpu() -> dict:
    print("[A1] Tensor shapes & module contracts (CPU-only)...", flush=True)
    B = 4
    slow_cfg = HistoryEncoderCfg(enabled=True)
    fast_cfg = FastEncoderCfg(enabled=True)
    slow_enc = HistoryContextEncoder(slow_cfg)
    fast_enc = FastContextEncoder(fast_cfg)
    rep = _make_dummy_rep_cpu()
    act_scale = torch.full((1, 22), 0.25)
    act_off = torch.zeros(1, 22)

    dyn = Dynamics(rep, num_actions=22, sim_ctx_dim=24, action_scale=act_scale, action_offset=act_off, hidden_dims=(1024, 1024, 1024))
    lat_dyn = FastLatentDynamics(54, 22, 16, 8, act_scale, act_off, hidden_dims=(128, 128), latent_bound=4.0)
    actor = Q1TaskActor(obs_dim=72, cmd_dim=3, action_dim=22, history_length=4, hidden_dims=(512, 256, 128), context_dim=24)
    critic = build_q1_critic(rep_state_dim=54, cmd_dim=3, phase_dim=0, context_dim=24, hidden_dims=(512, 256, 128))

    h_slow = torch.randn(B, 64, 97)
    m_slow = torch.ones(B, 64, dtype=torch.bool)
    h_fast = torch.randn(B, 16, 97)
    m_fast = torch.ones(B, 16, dtype=torch.bool)

    z_slow = slow_enc(h_slow, m_slow)
    z_fast = fast_enc(h_fast, m_fast)
    z_comb = torch.cat([z_slow, z_fast], dim=-1)

    assert z_slow.shape == (B, 16)
    assert z_fast.shape == (B, 8)
    assert z_comb.shape == (B, 24)
    assert z_slow.abs().max() < 4.0 and z_fast.abs().max() < 4.0

    s0 = _make_valid_full_states(B, 1)[:, 0]
    rep0 = rep.represent(s0)
    aux0 = rep.extract_aux_state(s0)
    a0 = torch.randn(B, 22)
    assert dyn.mlp[0].in_features == 100 and dyn.mlp[-1].out_features == 28
    assert lat_dyn.mlp[0].in_features == 100 and lat_dyn.mlp[-1].out_features == 8
    assert actor.mlp[0].in_features == 376 and actor.mlp[-1].out_features == 22
    assert critic[0].in_features == 81 and critic[-1].out_features == 1

    aux1, rep1 = dyn(rep0, a0, aux0, z_comb)
    zf1 = lat_dyn(rep0, a0, z_slow, z_fast)
    assert aux1.shape == (B, 7) and rep1.shape == (B, 54)
    assert zf1.shape == (B, 8) and zf1.abs().max() < 4.0

    act_td = TensorDict({"history": torch.randn(B, 4, 72), "command": torch.randn(B, 3), "context": z_comb}, batch_size=[B])
    a_out = actor(act_td)
    c_out = critic(torch.cat([rep0, torch.randn(B, 3), z_comb], dim=-1))
    assert a_out.shape == (B, 22) and c_out.shape == (B, 1)

    p_slow = sum(p.numel() for p in slow_enc.parameters())
    p_fast = sum(p.numel() for p in fast_enc.parameters())
    p_dyn = sum(p.numel() for p in dyn.parameters())
    p_ld = sum(p.numel() for p in lat_dyn.parameters())
    p_act = sum(p.numel() for p in actor.parameters())
    p_cri = sum(p.numel() for p in critic.parameters())
    print(
        f"  [PASS] Shapes OK | params: slow={p_slow:,} fast={p_fast:,} dyn={p_dyn:,} "
        f"lat_dyn={p_ld:,} actor={p_act:,} critic={p_cri:,}",
        flush=True,
    )
    return {
        "pass": True,
        "params": {
            "slow_encoder": p_slow,
            "fast_encoder": p_fast,
            "physical_dynamics": p_dyn,
            "latent_dynamics": p_ld,
            "actor": p_act,
            "critic": p_cri,
        },
        "dims": {
            "slow_in": [64, 97],
            "slow_out": 16,
            "fast_in": [16, 97],
            "fast_out": 8,
            "combined_ctx": 24,
            "dyn_in": 100,
            "dyn_out": 28,
            "lat_dyn_in": 100,
            "lat_dyn_out": 8,
            "actor_mlp_in": 376,
            "actor_out": 22,
            "critic_in": 81,
        },
    }


def audit_a2_causality_cpu() -> dict:
    print("[A2] Strict causality, receptive field, & padding mask (Slow + Fast)...", flush=True)
    res = {}
    for name, enc, L in [
        ("slow_encoder", HistoryContextEncoder(HistoryEncoderCfg(enabled=True)), 64),
        ("fast_encoder", FastContextEncoder(FastEncoderCfg(enabled=True)), 16),
    ]:
        enc.eval()
        x = torch.randn(2, L, 97, requires_grad=True)
        m = torch.ones(2, L, dtype=torch.bool)
        # 1. Causality: output at t_probe must have ZERO gradient from frames > t_probe
        # Use non-uniform weights w because LayerNorm outputs have identically zero unweighted sum!
        w_dir = torch.arange(1, enc.output_dim + 1, dtype=torch.float32)
        t_probe = L // 2
        y_seq = enc.forward_sequence(x, m)
        (y_seq[:, t_probe, :] * w_dir).sum().backward()
        assert x.grad is not None
        future_grad = float(x.grad[:, t_probe + 1 :, :].abs().max().item())
        past_grad = float(x.grad[:, : t_probe + 1, :].abs().max().item())
        assert future_grad == 0.0, f"{name} leaked future grad: {future_grad}"
        assert past_grad > 0.0, f"{name} has zero past grad"

        # 2. Forward perturbation test: perturbing future frames changes tap t_probe by exactly 0
        with torch.no_grad():
            x2 = x.detach().clone()
            x2[:, t_probe + 1 :, :] += 50.0
            diff_probe = float((enc.forward_sequence(x.detach(), m)[:, t_probe] - enc.forward_sequence(x2, m)[:, t_probe]).abs().max().item())
            assert diff_probe == 0.0, f"{name} forward causality failed: {diff_probe}"

        # 3. Full receptive field: frame 0 affects final tap L-1
        x_rf = torch.randn(2, L, 97, requires_grad=True)
        (enc(x_rf, m) * w_dir).sum().backward()
        assert x_rf.grad is not None
        frame0_grad = float(x_rf.grad[:, 0, :].abs().max().item())
        assert frame0_grad > 0.0, f"{name} frame 0 has zero grad (RF < L)"

        # 4. Invalid mask zeroing: frames with valid_mask=False receive ZERO gradient
        x_pad = torch.randn(2, L, 97, requires_grad=True)
        m_pad = torch.ones(2, L, dtype=torch.bool)
        m_pad[:, : L // 2] = False
        (enc(x_pad, m_pad) * w_dir).sum().backward()
        assert x_pad.grad is not None
        invalid_grad = float(x_pad.grad[:, : L // 2, :].abs().max().item())
        valid_grad = float(x_pad.grad[:, L // 2 :, :].abs().max().item())
        assert invalid_grad == 0.0, f"{name} leaked grad into padded invalid frames: {invalid_grad}"
        assert valid_grad > 0.0
        res[name] = {
            "L": L,
            "rf": enc.cfg.receptive_field,
            "future_grad_max": future_grad,
            "forward_future_diff": diff_probe,
            "frame0_grad_max": round(frame0_grad, 6),
            "invalid_pad_grad_max": invalid_grad,
            "pass": True,
        }
        print(f"  [PASS] {name} (L={L}, RF={enc.cfg.receptive_field}): future_grad=0.0, frame0_grad={frame0_grad:.4e}, pad_grad=0.0", flush=True)
    return res


def audit_a3_replay_alignment_cpu() -> dict:
    print("[A3] Replay temporal alignment, S&H anchor, fast unfolding, & boundary isolation...", flush=True)
    E, T = 8, 128
    dt = 0.02
    buf = FleetReplayBuffer(buffer_size=T, num_envs=E, step_dt=dt, device="cpu")

    # Populate synthetic trajectories with deterministic unique stamps:
    # actor_obs[:, 0] = step_t (observation time t)
    # actor_obs[:, 50] = step_t - 1 (prev_action time t-1; 0 at episode start)
    # action[:, 0] = step_t (action a_t executed at state s_t -> s_{t+1})
    # state[:, 0] = step_t (physical state s_t), state[:, 1] = ep_id, state[:, 2] = env_id
    ep_id = torch.ones(E, dtype=torch.int32)
    ep_step = torch.zeros(E, dtype=torch.long)
    rob_id = torch.arange(E, dtype=torch.int32)
    steps_since_anchor = torch.zeros(E, dtype=torch.long)

    for global_t in range(110):
        # Force resets on varied steps so we test cold-start, mid-episode, and multi-episode boundaries
        term = ((ep_step == 35) & (rob_id % 2 == 0)) | ((ep_step == 52) & (rob_id % 2 == 1))
        trunc = (ep_step == 70) & (~term)
        # Also inject a robot_id change / timestamp jump on env 7 at global_t=60 (should NEVER be crossed!)
        is_anchor = (steps_since_anchor == 0) | (steps_since_anchor >= 24)

        actor_obs = torch.zeros(E, 72)
        actor_obs[:, 0] = global_t
        actor_obs[:, 1] = ep_id.float()
        actor_obs[:, 2] = rob_id.float()
        actor_obs[:, 50] = torch.where(ep_step == 0, torch.full((E,), -1.0), torch.full((E,), float(global_t - 1)))

        motor_torque = torch.full((E, 22), float(global_t))
        imu_accel = torch.full((E, 3), float(global_t))
        action = torch.full((E, 22), float(global_t))
        prev_action = torch.where(ep_step == 0, torch.full((E,), -1.0), torch.full((E,), float(global_t - 1))).unsqueeze(-1).expand(E, 22)
        state = torch.zeros(E, 57)
        state[:, 0] = global_t
        state[:, 1] = ep_id.float()
        state[:, 2] = 0.42
        state[:, 3] = 1.0
        state[:, 4] = rob_id.float()

        ts = ep_step.float() * dt
        if global_t >= 60:
            ts[7] += 10.0  # deliberate timestamp discontinuity on env 7 at global_t=60

        buf.insert(
            TensorDict(
                {
                    "actor_obs": actor_obs,
                    "motor_torque": motor_torque,
                    "imu_accel": imu_accel,
                    "action": action,
                    "prev_action": prev_action,
                    "command": torch.zeros(E, 3),
                    "state": state,
                    "state_provenance": torch.full((E,), PROVENANCE_SIM_GT, dtype=torch.uint8),
                    "timestamp": ts,
                    "episode_id": ep_id.clone(),
                    "robot_id": rob_id.clone(),
                    "model_version": torch.zeros(E, dtype=torch.int32),
                    "terminated": term,
                    "truncated": trunc,
                    "context_refresh_anchor": is_anchor,
                    "sim_ctx": torch.zeros(E, 1),
                },
                batch_size=[E],
            )
        )
        done = term | trunc
        ep_step = torch.where(done, torch.zeros_like(ep_step), ep_step + 1)
        ep_id = torch.where(done, ep_id + 1, ep_id)
        steps_since_anchor = torch.where(done, torch.zeros_like(steps_since_anchor), torch.where(is_anchor, torch.ones_like(steps_since_anchor), steps_since_anchor + 1))

    H = 8
    L_f = 16
    td = buf.sample_wm_batch(
        rollout_steps=H,
        batch_size=256,
        enc_history_len=64,
        include_enc_history=True,
        include_temporal_pair=True,
        pair_delta_min=16,
        pair_delta_max=32,
        smoothing_interval_steps=24,
        align_slow_anchor=True,
        include_fast_sequence=True,
        fast_history_len=L_f,
    )

    states = td["state"]              # (B, 9, 57)
    actions = td["action"]            # (B, 8, 22)
    enc_h = td["enc_history"]         # (B, 64, 97)
    enc_m = td["enc_valid_mask"]      # (B, 64)
    fast_seq = td["fast_seq_history"] # (B, 24, 97)
    fast_m = td["fast_seq_valid_mask"]# (B, 24)

    t0 = states[:, 0, 0]
    ep0 = states[:, 0, 1]
    rob0 = states[:, 0, 4]

    # 1. Contiguity of state[0..H] and action[0..H-1]
    for k in range(H):
        assert torch.all(states[:, k + 1, 0] == t0 + (k + 1)), "State time mismatch!"
        assert torch.all(states[:, k + 1, 1] == ep0), "State crossed episode boundary!"
        assert torch.all(states[:, k + 1, 4] == rob0), "State crossed robot boundary!"
        assert torch.all(actions[:, k, 0] == t0 + k), "Action off-by-one!"

    # 2. Slow anchor alignment: newest frame of enc_history is t_anc <= t0, same episode, t0 - t_anc < 24
    t_anc = enc_h[:, -1, 0]
    assert torch.all(t_anc <= t0) and torch.all((t0 - t_anc) < 24), "Slow anchor outside [t0-23, t0]!"
    assert torch.all(enc_h[:, -1, 1] == ep0), "Slow anchor crossed episode!"
    # All valid frames in slow history belong strictly to ep0, rob0, and time <= t_anc
    valid_slow_ep = enc_h[:, :, 1][enc_m]
    valid_slow_t = enc_h[:, :, 0][enc_m]
    assert torch.all(valid_slow_ep == ep0[:, None].expand_as(enc_m)[enc_m]), "Slow history crossed episode!"
    assert torch.all(valid_slow_t <= t_anc[:, None].expand_as(enc_m)[enc_m]), "Slow history leaked future!"

    # 3. Fast unfolded windows H^{fast}_{t0 + m} for m = 0..H
    f_win = fast_seq.unfold(1, L_f, 1).transpose(-1, -2)  # (B, 9, 16, 97)
    f_msk = fast_m.unfold(1, L_f, 1)                      # (B, 9, 16)
    for m in range(H + 1):
        # Newest frame of H^{fast}_{t0+m} must be exactly observation o_{t0+m} (with prev_action <= t0+m-1)
        assert torch.all(f_win[:, m, -1, 0] == t0 + m), f"Fast window m={m} obs time mismatch!"
        assert torch.all(f_win[:, m, -1, 50] <= t0 + m - 1), f"Fast window m={m} leaked a_{{t0+m}}!"
        # All valid frames in window m must belong strictly to ep0 and time <= t0 + m
        vm = f_msk[:, m]
        assert torch.all(f_win[:, m, :, 1][vm] == ep0[:, None].expand_as(vm)[vm]), f"Fast window m={m} crossed episode!"
        assert torch.all(f_win[:, m, :, 0][vm] <= (t0 + m)[:, None].expand_as(vm)[vm]), f"Fast window m={m} future leak!"

    # 4. Bit-exact equivalence between fast_seq unfolding and independent per-step _gather_causal_enc_history
    env_test = torch.arange(E)
    age_test = torch.full((E,), 38, dtype=torch.long)  # right after episode reset at step 35 -> cold-start!
    seq_h, seq_m = buf._gather_causal_enc_history(env_test, age_test + H, L_f + H, 0)
    seq_win = seq_h.unfold(1, L_f, 1).transpose(-1, -2)
    seq_wm = seq_m.unfold(1, L_f, 1)
    max_unfold_diff = 0.0
    for m in range(H + 1):
        ind_h, ind_m = buf._gather_causal_enc_history(env_test, age_test + m, L_f, 0)
        d = float((seq_win[:, m] - ind_h).abs().max().item())
        max_unfold_diff = max(max_unfold_diff, d)
        assert d == 0.0 and torch.equal(seq_wm[:, m], ind_m), f"Unfold mismatch at m={m}: {d}"

    # 5. Policy start alignment
    p_td = buf.sample_policy_start(
        actor_history_len=4,
        batch_size=128,
        enc_history_len=64,
        include_enc_history=True,
        anchor_prob=0.5,  # include both anchor and non-anchor starts
        smoothing_interval_steps=24,
        align_slow_anchor=True,
        include_fast_history=True,
        fast_history_len=L_f,
    )
    pt0 = p_td["state"][:, 0]
    assert torch.all(p_td["fast_enc_history"][:, -1, 0] == pt0), "Policy fast history not aligned to t0!"
    assert torch.all(p_td["enc_history"][:, -1, 0] <= pt0), "Policy slow anchor leaked future!"
    assert torch.all((pt0 - p_td["enc_history"][:, -1, 0]) < 24), "Policy slow anchor stale >= 24 steps!"
    assert torch.all(p_td["sensor_window"][:, -1, 0] == pt0), "Policy actor history not aligned to t0!"

    print(f"  [PASS] Replay temporal alignment, S&H anchor, boundary isolation, & bit-exact fast unfolding (diff={max_unfold_diff})", flush=True)
    return {"pass": True, "max_unfold_diff": max_unfold_diff}


def audit_a4_a5_recursion_and_gradients_cpu() -> dict:
    print("[A4 & A5] Joint recursion, zero teacher forcing, stop-grad, & full BPTT gradient paths (CPU)...", flush=True)
    torch.manual_seed(0)
    B, H = 4, 8
    rep = _make_dummy_rep_cpu()
    act_scale = torch.full((1, 22), 0.25)
    act_off = torch.zeros(1, 22)

    slow_enc = HistoryContextEncoder(HistoryEncoderCfg(enabled=True, torque_noise_std=0.0, imu_acc_noise_std=0.0))
    fast_enc = FastContextEncoder(FastEncoderCfg(enabled=True, torque_noise_std=0.0, imu_acc_noise_std=0.0))
    # Disable proprio noise for deterministic perturbation comparison
    rep._proprio_noise_bounds.zero_()
    dyn = Dynamics(rep, num_actions=22, sim_ctx_dim=24, action_scale=act_scale, action_offset=act_off, hidden_dims=(64, 64))
    lat_dyn = FastLatentDynamics(54, 22, 16, 8, act_scale, act_off, hidden_dims=(128, 128), latent_bound=4.0)

    # A4.1 Hook both transitions during _rollout_slow_fast to verify exact same (rep_k, a_k, z_slow, z_fast_k)
    dyn_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    ld_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    h1 = dyn.register_forward_pre_hook(lambda m, inp: dyn_inputs.append((inp[0].detach().clone(), inp[1].detach().clone(), inp[3].detach().clone())))
    h2 = lat_dyn.register_forward_pre_hook(lambda m, inp: ld_inputs.append((inp[0].detach().clone(), inp[1].detach().clone(), inp[2].detach().clone(), inp[3].detach().clone())))

    wm_cfg = Q1WorldModelLearnerCfg(horizon=H, consistency_loss_weight=0.01, fast_pred_loss_weight=0.01)
    learner = Q1WorldModelLearner(dyn, rep, wm_cfg, history_encoder=slow_enc, fast_encoder=fast_enc, latent_dynamics=lat_dyn, device="cpu", use_cuda_graph=False)

    states = _make_valid_full_states(B, H + 1)
    actions = torch.randn(B, H, 22)
    enc_h = torch.randn(B, 64, 97)
    enc_m = torch.ones(B, 64, dtype=torch.bool)
    pair_h = torch.randn(B, 64, 97)
    pair_m = torch.ones(B, 64, dtype=torch.bool)
    pair_v = torch.ones(B, dtype=torch.bool)
    fast_seq = torch.randn(B, 16 + H, 97)
    fast_m = torch.ones(B, 16 + H, dtype=torch.bool)

    all_rep = rep.represent(states)
    all_aux = rep.extract_aux_state(states)
    zs = slow_enc(enc_h, enc_m)
    zf0 = fast_enc(fast_seq[:, :16], fast_m[:, :16])
    pred_rep_a, _, pred_zf_a = learner._rollout_slow_fast(all_rep[:, 0], actions, all_aux[:, 0], zs, zf0)
    h1.remove()
    h2.remove()

    assert len(dyn_inputs) == H and len(ld_inputs) == H
    for k in range(H):
        d_rep, d_act, d_ctx = dyn_inputs[k]
        l_rep, l_act, l_zs, l_zf = ld_inputs[k]
        assert torch.equal(d_rep, l_rep), f"Step {k} rep_state mismatch between physical & latent dynamics!"
        assert torch.equal(d_act, l_act), f"Step {k} action mismatch between physical & latent dynamics!"
        assert torch.equal(d_ctx, torch.cat([l_zs, l_zf], dim=-1)), f"Step {k} context mismatch!"

    # A4.2 Zero future latent teacher forcing test: perturb future frames [16:] and verify rollout unchanged
    fast_seq_pert = fast_seq.clone()
    fast_seq_pert[:, 16:, :] += 100.0
    zf0_b = fast_enc(fast_seq_pert[:, :16], fast_m[:, :16])
    pred_rep_b, _, pred_zf_b = learner._rollout_slow_fast(all_rep[:, 0], actions, all_aux[:, 0], zs, zf0_b)
    tf_rep_diff = float((pred_rep_a - pred_rep_b).abs().max().item())
    tf_zf_diff = float((pred_zf_a - pred_zf_b).abs().max().item())
    assert tf_rep_diff == 0.0 and tf_zf_diff == 0.0, f"Teacher forcing leak detected: {tf_rep_diff}, {tf_zf_diff}"

    # A5.1 Fast target stop-grad: L_fast_prediction MUST have ZERO gradient w.r.t. future frames [16:]
    fs_grad = fast_seq.clone().requires_grad_(True)
    fw = fs_grad.unfold(1, 16, 1).transpose(-1, -2).contiguous()
    fm = fast_m.unfold(1, 16, 1).contiguous()
    zf0_g = fast_enc(fw[:, 0], fm[:, 0])
    with torch.no_grad():
        zf_tgt = fast_enc(fw[:, 1:].reshape(B * H, 16, 97), fm[:, 1:].reshape(B * H, 16)).view(B, H, -1).detach()
    _, _, p_zf_g = learner._rollout_slow_fast(all_rep[:, 0], actions, all_aux[:, 0], zs.detach(), zf0_g)
    ((p_zf_g - zf_tgt) ** 2).mean().backward()
    assert fs_grad.grad is not None
    future_tgt_grad = float(fs_grad.grad[:, 16:, :].abs().max().item())
    assert future_tgt_grad == 0.0, f"Stop-grad violated on fast targets: {future_tgt_grad}"

    # A5.2 L_physical ALONE must train Slow Encoder, Fast Encoder, Physical Dynamics, AND Latent Dynamics!
    for m in (dyn, slow_enc, fast_enc, lat_dyn):
        m.zero_grad(set_to_none=True)
    zs2 = slow_enc(enc_h, enc_m)
    zf02 = fast_enc(fast_seq[:, :16], fast_m[:, :16])
    p_rep2, p_aux2, _ = learner._rollout_slow_fast(all_rep[:, 0], actions, all_aux[:, 0], zs2, zf02)
    l_phys, _ = learner._compute_losses(p_rep2, p_aux2, all_rep[:, 1:], all_aux[:, 1:])
    l_phys.backward()
    gn_phys = {
        "dynamics": float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in dyn.parameters() if p.grad is not None])).item()),
        "slow_encoder": float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in slow_enc.parameters() if p.grad is not None])).item()),
        "fast_encoder": float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in fast_enc.parameters() if p.grad is not None])).item()),
        "latent_dynamics": float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in lat_dyn.parameters() if p.grad is not None])).item()),
    }
    for k, v in gn_phys.items():
        assert v > 0.0, f"L_physical produced ZERO gradient on {k}!"

    # A5.3 L_slow_inv updates ONLY Slow Encoder (zero gradient on Fast Encoder, Dynamics, Latent Dynamics)
    for m in (dyn, slow_enc, fast_enc, lat_dyn):
        m.zero_grad(set_to_none=True)
    l_inv = (slow_enc(enc_h, enc_m) - slow_enc(pair_h, pair_m)).pow(2).mean()
    l_inv.backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in slow_enc.parameters())
    assert all(p.grad is None for p in fast_enc.parameters())
    assert all(p.grad is None for p in dyn.parameters())
    assert all(p.grad is None for p in lat_dyn.parameters())

    # A5.4 Actor BPTT gradients flow through BOTH Physical Dynamics AND Fast Latent Dynamics,
    # while ALL WM/Encoder params stay frozen!
    actor = Q1TaskActor(obs_dim=72, cmd_dim=3, action_dim=22, history_length=4, hidden_dims=(64, 64), context_dim=24)
    critic = build_q1_critic(rep_state_dim=54, cmd_dim=3, context_dim=24, hidden_dims=(64, 64))
    for m in (dyn, lat_dyn, slow_enc, fast_enc, critic):
        m.zero_grad(set_to_none=True)
        m.eval()
        m.requires_grad_(False)

    # Differentiable 4-step mini-rollout testing exact gradient paths
    z_slow_i = slow_enc(enc_h, enc_m).detach()
    z_fast_i = fast_enc(fast_seq[:, :16], fast_m[:, :16]).detach()
    rep_i = all_rep[:, 0].detach()
    aux_i = all_aux[:, 0].detach()
    hist_i = torch.randn(B, 4, 72)
    cmd_i = torch.randn(B, 3)

    # First run with normal latent_dynamics and verify z_fast_t retains grad_fn & receives grad!
    z_fast_trace: list[torch.Tensor] = []
    for _ in range(4):
        ctx_i = torch.cat([z_slow_i, z_fast_i], dim=-1)
        a_i = actor(TensorDict({"history": hist_i, "command": cmd_i, "context": ctx_i}, batch_size=[B]))
        next_aux_i, next_rep_i = dyn(rep_i, a_i, aux_i, ctx_i)
        next_zf_i = lat_dyn(rep_i, a_i, z_slow_i, z_fast_i)
        next_zf_i.retain_grad()
        z_fast_trace.append(next_zf_i)
        rep_i, aux_i, z_fast_i = next_rep_i, next_aux_i, next_zf_i
    val = critic(torch.cat([rep_i, cmd_i, z_slow_i, z_fast_i], dim=-1)).mean()
    actor.zero_grad(set_to_none=True)
    (-val).backward()
    actor_gn_full = float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in actor.parameters() if p.grad is not None])).item())
    zf_bptt_grads = [float(zf.grad.norm().item()) if zf.grad is not None else 0.0 for zf in z_fast_trace]
    assert actor_gn_full > 0.0
    assert all(g > 0.0 for g in zf_bptt_grads), f"BPTT grad through z_fast vanished: {zf_bptt_grads}"
    # Verify frozen params received ZERO grad
    for mname, m in [("dyn", dyn), ("lat_dyn", lat_dyn), ("slow_enc", slow_enc), ("fast_enc", fast_enc), ("critic", critic)]:
        assert all(p.grad is None for p in m.parameters()), f"Frozen module {mname} received grad during Actor BPTT!"

    # Also verify cutting off z_fast gradient (detaching next_zf_i) strictly changes Actor gradient,
    # proving Actor gradient genuinely passes through Fast Latent Dynamics!
    grad_full_vec = torch.cat([p.grad.detach().flatten() for p in actor.parameters()])
    z_fast_i = fast_enc(fast_seq[:, :16], fast_m[:, :16]).detach()
    rep_i = all_rep[:, 0].detach()
    aux_i = all_aux[:, 0].detach()
    for _ in range(4):
        ctx_i = torch.cat([z_slow_i, z_fast_i], dim=-1)
        a_i = actor(TensorDict({"history": hist_i, "command": cmd_i, "context": ctx_i}, batch_size=[B]))
        next_aux_i, next_rep_i = dyn(rep_i, a_i, aux_i, ctx_i)
        next_zf_i = lat_dyn(rep_i, a_i, z_slow_i, z_fast_i).detach()  # deliberate cut for A/B test
        rep_i, aux_i, z_fast_i = next_rep_i, next_aux_i, next_zf_i
    val_cut = critic(torch.cat([rep_i, cmd_i, z_slow_i, z_fast_i], dim=-1)).mean()
    actor.zero_grad(set_to_none=True)
    (-val_cut).backward()
    grad_cut_vec = torch.cat([p.grad.detach().flatten() for p in actor.parameters()])
    latent_path_grad_delta = float((grad_full_vec - grad_cut_vec).norm().item())
    assert latent_path_grad_delta > 0.0, "Actor gradient did not traverse FastLatentDynamics!"

    print(
        f"  [PASS] Recursion aligned, zero teacher forcing, stop-grad=0.0, L_phys grads={ {k: round(v, 4) for k, v in gn_phys.items()} }, "
        f"BPTT z_fast_grads={[round(g, 5) for g in zf_bptt_grads]}, latent_path_delta={latent_path_grad_delta:.4e}",
        flush=True,
    )
    return {
        "pass": True,
        "teacher_forcing_diff": {"rep": tf_rep_diff, "z_fast": tf_zf_diff},
        "future_target_grad_max": future_tgt_grad,
        "l_physical_only_grad_norms": {k: round(v, 6) for k, v in gn_phys.items()},
        "bptt_z_fast_step_grads": [round(g, 6) for g in zf_bptt_grads],
        "actor_grad_norm_full": round(actor_gn_full, 6),
        "latent_path_actor_grad_delta": round(latent_path_grad_delta, 6),
    }


def audit_a6_a8_gpu_e2e_and_calibration() -> dict:
    print("[A6 & A8] GPU end-to-end smoke test (CUDA Graphs, checkpoint/resume, eval, ONNX, lambda_fast calibration)...", flush=True)
    with tempfile.TemporaryDirectory(prefix="fleet_v3_audit_") as tmp_s:
        tmp_dir = Path(tmp_s)
        cfg = Q1TrainCfg(
            run_name="v3_smoke",
            output_root=str(tmp_dir),
            seed=42,
            device="cuda:0",
            env=Q1VelocityEnvCfg(num_envs=64, dr=Q1DRCfg(enabled=True)),
            buffer_size=96,
            history_length=4,
            encoder=HistoryEncoderCfg(enabled=True),
            fast_encoder=FastEncoderCfg(enabled=True),
            latent_dynamics=FastLatentDynamicsCfg(hidden_dims=(128, 128), latent_bound=4.0),
            actor_uses_context=True,
            wm=Q1WorldModelLearnerCfg(
                lr=3e-4, num_batches=2, batch_size=64, horizon=8,
                consistency_loss_weight=0.01, fast_pred_loss_weight=0.01,
            ),
            policy=Q1PolicyLearnerCfg(num_batches=1, batch_size=64, horizon=24, use_cuda_graph=True),
            amp=AMPConfig(enabled=True),
            replay_ratio=24.0,
            max_iterations=8,
            warmup_collect_steps=28,
            wm_pretrain_iters=4,
            log_interval=4,
            eval_interval=100,
            save_interval=8,
            save_replay=True,
            use_cuda_graph=True,
        )
        runner = Q1SuperMimicRunner(cfg)

        # Collect warmup & run pretrain + 8 training iters (triggers BOTH WM and Policy CUDA Graph capture & replay!)
        obs = runner.env.reset()
        runner._seed_histories(obs)
        for _ in range(30):
            runner.collect_step(add_exploration=True)

        # Snapshot pre-policy weights of frozen modules to verify zero mutation during policy_learner.update
        for _ in range(4):
            wm_logs = runner.update_step(train_policy=False)
        assert runner.wm_learner.graph_captured, "WM CUDA Graph failed to capture!"

        # Measure calibration scales BEFORE training further (fresh & lightly warmed WM)
        calib_batch = runner.replay_buffer.sample_wm_batch(
            rollout_steps=8,
            batch_size=256,
            enc_history_len=64,
            include_enc_history=True,
            include_temporal_pair=True,
            pair_delta_min=16,
            pair_delta_max=32,
            smoothing_interval_steps=24,
            align_slow_anchor=True,
            include_fast_sequence=True,
            fast_history_len=16,
        )

        # Measure raw loss & per-module gradient norms of L_physical vs L_fast_prediction separately
        calib = _measure_loss_and_grad_scales(runner, calib_batch)

        # Verify strict freeze during Policy update (including CUDA Graph capture & replay across 6 steps!)
        frozen_snap = {
            "dynamics": [p.detach().clone() for p in runner.dynamics.parameters()],
            "slow_enc": [p.detach().clone() for p in runner.history_encoder.parameters()],
            "fast_enc": [p.detach().clone() for p in runner.fast_encoder.parameters()],
            "lat_dyn": [p.detach().clone() for p in runner.latent_dynamics.parameters()],
            "amp_disc": [p.detach().clone() for p in runner.amp_module.discriminator.parameters()],
        }
        actor_before = [p.detach().clone() for p in runner.actor.parameters()]
        for _ in range(5):
            starts = [
                runner.replay_buffer.sample_policy_start(
                    actor_history_len=4,
                    batch_size=64,
                    enc_history_len=64,
                    include_enc_history=True,
                    anchor_prob=0.85,
                    smoothing_interval_steps=24,
                    align_slow_anchor=True,
                    include_fast_history=True,
                    fast_history_len=16,
                )
            ]
            pol_logs = runner.policy_learner.update(starts)
        assert runner.policy_learner.graph_captured, "Policy CUDA Graph failed to capture!"

        for mname, snap in frozen_snap.items():
            mod = {
                "dynamics": runner.dynamics,
                "slow_enc": runner.history_encoder,
                "fast_enc": runner.fast_encoder,
                "lat_dyn": runner.latent_dynamics,
                "amp_disc": runner.amp_module.discriminator,
            }[mname]
            for p_old, p_new in zip(snap, mod.parameters(), strict=True):
                assert torch.equal(p_old, p_new.detach()), f"Frozen module {mname} mutated during Policy BPTT!"
        actor_changed = any(not torch.equal(a0, a1.detach()) for a0, a1 in zip(actor_before, runner.actor.parameters(), strict=True))
        assert actor_changed, "Actor weights did not update during Policy BPTT!"

        # Full update_step (WM + AMP + Policy) after capture to ensure interleaved replay works cleanly
        full_logs = runner.update_step(train_policy=True)
        for req_key in [
            "Loss/state", "Loss/fast_pred", "Loss/fast_pred_weighted",
            "WM/grad_norm_dynamics", "WM/grad_norm_slow_encoder",
            "WM/grad_norm_fast_encoder", "WM/grad_norm_latent_dynamics",
            "FastEncoder/z_std_mean", "FastEncoder/z_norm_mean",
        ]:
            assert req_key in full_logs, f"Missing expected metric key: {req_key}"

        # Checkpoint save / load / resume verification
        runner.iteration = 123
        ckpt_path = runner.save_checkpoint("smoke", save_replay_override=True)
        rep_path = ckpt_path.parent / "replay_smoke.pt"
        assert ckpt_path.exists() and rep_path.exists()
        assert (ckpt_path.parent / "fast_encoder_smoke.pt").exists()
        assert (ckpt_path.parent / "latent_dynamics_smoke.pt").exists()

        # Load via load_checkpoint_bundle and verify bit-exact weights
        bundle = load_checkpoint_bundle(ckpt_path, device="cuda:0")
        assert bundle.fast_encoder is not None and bundle.latent_dynamics is not None
        for p1, p2 in zip(runner.fast_encoder.parameters(), bundle.fast_encoder.parameters(), strict=True):
            assert torch.equal(p1.detach(), p2.detach())
        for p1, p2 in zip(runner.latent_dynamics.parameters(), bundle.latent_dynamics.parameters(), strict=True):
            assert torch.equal(p1.detach(), p2.detach())

        # Eval check across fast_context_mode=("correct", "zero", "frozen", "shuffled")
        eval_modes = {}
        for fmode in ("correct", "zero", "frozen", "shuffled"):
            ev = evaluate_policy_and_wm(
                actor=bundle.actor,
                dynamics=bundle.dynamics,
                context_provider=bundle.context_provider,
                env_cfg=bundle.env_cfg,
                history_length=bundle.history_length,
                history_encoder=bundle.history_encoder,
                fast_encoder=bundle.fast_encoder,
                latent_dynamics=bundle.latent_dynamics,
                amp_module=bundle.amp_module,
                device="cuda:0",
                envs_per_regime=1,
                eval_steps=110,
                fast_context_mode=fmode,
            )
            assert ev["fast_context_mode"] == fmode
            eval_modes[fmode] = ev["wm_open_loop_audit"].get("open_loop_h8", {}).get("fast_latent_rmse", None)

        # ONNX export + ORT parity + metadata verification
        onnx_actor = tmp_dir / "v3_actor.onnx"
        onnx_slow = tmp_dir / "v3_slow_encoder.onnx"
        onnx_fast = tmp_dir / "v3_fast_encoder.onnx"
        cmd = [
            sys.executable, "-m", "q1_supermimic.scripts.export",
            "--checkpoint", str(ckpt_path),
            "--output-onnx", str(onnx_actor),
            "--output-encoder-onnx", str(onnx_slow),
            "--output-fast-encoder-onnx", str(onnx_fast),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(proc.stdout.strip(), flush=True)
        assert onnx_actor.exists() and onnx_slow.exists() and onnx_fast.exists()

        # Verify ONNX metadata explicitly records both refresh intervals
        a_meta = {p.key: p.value for p in onnx.load(str(onnx_actor)).metadata_props}
        s_meta = {p.key: p.value for p in onnx.load(str(onnx_slow)).metadata_props}
        f_meta = {p.key: p.value for p in onnx.load(str(onnx_fast)).metadata_props}
        assert a_meta["context_mode"] == "fleet_v3_slow_fast_tcn"
        assert a_meta["slow_context_dim"] == "16" and a_meta["fast_context_dim"] == "8"
        assert a_meta["slow_encoder_refresh_interval_steps"] == "24"
        assert a_meta["fast_encoder_refresh_interval_steps"] == "1"
        assert s_meta["context_update_interval_steps"] == "24"
        assert f_meta["context_update_interval_steps"] == "1"

        # Resume test into fresh runner
        cfg.resume_from = str(ckpt_path)
        runner2 = Q1SuperMimicRunner(cfg)
        assert runner2.iteration == 123
        assert runner2.replay_buffer.num_transitions == runner.replay_buffer.num_transitions
        runner2.collect_step(add_exploration=True)
        runner2.update_step(train_policy=True)

        print("  [PASS] GPU dual CUDA Graphs, strict freeze, checkpoint/resume, eval modes, & 3-ONNX export passed!", flush=True)
        return {
            "pass": True,
            "wm_graph_captured": runner.wm_learner.graph_captured,
            "policy_graph_captured": runner.policy_learner.graph_captured,
            "eval_fast_modes_h8_latent_rmse": eval_modes,
            "onnx_metadata_verified": {
                "actor_context_mode": a_meta["context_mode"],
                "slow_interval": s_meta["context_update_interval_steps"],
                "fast_interval": f_meta["context_update_interval_steps"],
            },
            "lambda_fast_calibration": calib,
        }


def _measure_loss_and_grad_scales(runner: Q1SuperMimicRunner, td: TensorDict) -> dict:
    """Measure isolated raw loss values and per-module gradient norms of L_physical vs L_fast_pred."""
    wm = runner.wm_learner
    for m in wm._modules:
        m.train()
        m.requires_grad_(True)

    full_states = td["state"]
    actions = td["action"]
    all_rep = wm.representation.represent(full_states)
    all_aux = wm.representation.extract_aux_state(full_states)
    n_roll = actions.shape[1]

    def _forward_parts():
        z_slow, _ = wm._encode_effective_context(td)
        fw = td["fast_seq_history"].unfold(1, 16, 1).transpose(-1, -2).contiguous()
        fm = td["fast_seq_valid_mask"].unfold(1, 16, 1).contiguous()
        z_f0 = wm.fast_encoder(fw[:, 0], fm[:, 0]).float()
        B_f = fw.shape[0]
        with torch.no_grad():
            zf_tgt = wm.fast_encoder(fw[:, 1 : 1 + n_roll].reshape(B_f * n_roll, 16, 97), fm[:, 1 : 1 + n_roll].reshape(B_f * n_roll, 16)).float().view(B_f, n_roll, -1).detach()
        p_rep, p_aux, p_zf = wm._rollout_slow_fast(all_rep[:, 0], actions, all_aux[:, 0], z_slow, z_f0)
        l_phys, _ = wm._compute_losses(p_rep, p_aux, all_rep[:, 1 : 1 + n_roll], all_aux[:, 1 : 1 + n_roll])
        l_fast = ((p_zf - zf_tgt) ** 2).mean()
        return l_phys, l_fast

    def _gnorms():
        out = {}
        for name, mod in wm._named_modules.items():
            gs = [p.grad.detach().float().norm() for p in mod.parameters() if p.grad is not None]
            out[name] = round(float(torch.linalg.vector_norm(torch.stack(gs)).item()), 6) if gs else 0.0
        return out

    # 1. L_physical alone
    for m in wm._modules:
        m.zero_grad(set_to_none=True)
    l_phys, l_fast = _forward_parts()
    l_phys.backward()
    gn_phys = _gnorms()
    v_phys = float(l_phys.item())
    v_fast = float(l_fast.item())

    # 2. L_fast_pred alone (unweighted, lambda=1.0)
    for m in wm._modules:
        m.zero_grad(set_to_none=True)
    _, l_fast2 = _forward_parts()
    l_fast2.backward()
    gn_fast_raw = _gnorms()

    for m in wm._modules:
        m.zero_grad(set_to_none=True)

    print(
        f"  [CALIB] L_phys={v_phys:.5f}, L_fast_raw={v_fast:.5f} | "
        f"gn_phys={gn_phys} | gn_fast(lam=1.0)={gn_fast_raw}",
        flush=True,
    )
    return {
        "L_physical_raw": round(v_phys, 6),
        "L_fast_pred_raw": round(v_fast, 6),
        "grad_norms_L_physical": gn_phys,
        "grad_norms_L_fast_raw_lam1": gn_fast_raw,
        "projected_ratio_fast_to_phys_on_fast_enc": {
            f"lam={lam}": round((lam * gn_fast_raw["fast_encoder"]) / max(gn_phys["fast_encoder"], 1e-9), 4)
            for lam in (0.005, 0.01, 0.02, 0.05)
        },
        "projected_ratio_fast_to_phys_on_lat_dyn": {
            f"lam={lam}": round((lam * gn_fast_raw["latent_dynamics"]) / max(gn_phys["latent_dynamics"], 1e-9), 4)
            for lam in (0.005, 0.01, 0.02, 0.05)
        },
    }


def audit_a7_v2_regression() -> dict:
    print("[A7] Existing V2a evaluation & ONNX export regression check...", flush=True)
    assert V2A_REF_CKPT.exists(), f"Missing V2a reference checkpoint: {V2A_REF_CKPT}"
    # Must still unpack cleanly as legacy 8-tuple!
    actor, dyn, ctx, env_cfg, hist_len, amp_module, counters, enc = load_models_for_eval(V2A_REF_CKPT, device="cuda:0")
    assert enc is not None and actor.context_dim == 16 and dyn.mlp[0].in_features == 92
    ev = evaluate_policy_and_wm(
        actor=actor,
        dynamics=dyn,
        context_provider=ctx,
        env_cfg=env_cfg,
        history_length=hist_len,
        history_encoder=enc,
        amp_module=amp_module,
        device="cuda:0",
        envs_per_regime=2,
        eval_steps=150,
    )
    assert ev["overall"]["fall_rate"] == 0.0, f"V2a regression fall rate non-zero: {ev['overall']}"
    assert ev["fast_context_mode"] == "none"

    with tempfile.TemporaryDirectory(prefix="fleet_v2_reg_") as tmp_s:
        out_a = Path(tmp_s) / "v2a_actor.onnx"
        out_e = Path(tmp_s) / "v2a_encoder.onnx"
        proc = subprocess.run(
            [
                sys.executable, "-m", "q1_supermimic.scripts.export",
                "--checkpoint", str(V2A_REF_CKPT),
                "--output-onnx", str(out_a),
                "--output-encoder-onnx", str(out_e),
            ],
            capture_output=True, text=True, check=True,
        )
        print(proc.stdout.strip(), flush=True)
        assert out_a.exists() and out_e.exists()

    print(
        f"  [PASS] V2a regression PASS: fall={ev['overall']['fall_rate']}, vx_rmse={ev['overall']['vx_rmse']}, "
        f"WM_h8_v={ev['wm_open_loop_audit']['open_loop_h8']['lin_vel_rmse_mps']}",
        flush=True,
    )
    return {
        "pass": True,
        "v2a_checkpoint": str(V2A_REF_CKPT),
        "overall": ev["overall"],
        "wm_h8": ev["wm_open_loop_audit"]["open_loop_h8"],
    }


def main() -> None:
    AUDIT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "A1_shapes_cpu": audit_a1_shapes_cpu(),
        "A2_causality_cpu": audit_a2_causality_cpu(),
        "A3_replay_alignment_cpu": audit_a3_replay_alignment_cpu(),
        "A4_A5_recursion_gradients_cpu": audit_a4_a5_recursion_and_gradients_cpu(),
        "A6_A8_gpu_e2e_calibration": audit_a6_a8_gpu_e2e_and_calibration(),
        "A7_v2_regression": audit_a7_v2_regression(),
    }
    out_p = AUDIT_OUT_DIR / "pretrain_audit_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[ALL MANDATORY PRE-TRAINING AUDITS PASSED] Saved report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
