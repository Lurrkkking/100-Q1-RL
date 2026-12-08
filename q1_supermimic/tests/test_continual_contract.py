"""Deterministic unit tests & live MuJoCo regression tests for Fleet V3 Continual Learning contract."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

import q1_supermimic
from q1_supermimic.continual.collector import (
    ShiftSpec,
    collect_pre_step_sim_gt,
    verify_policy_action_consistency,
)
from q1_supermimic.continual.pool import (
    PROVENANCE_IDS,
    PROVENANCE_REAL_EST,
    PROVENANCE_REAL_MOCAP,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_POST,
    STEP_CONVENTION_PRE,
    ExperiencePool,
    adapt_post_step_dict,
    build_pool_from_dict,
    build_pool_from_npz_sessions,
    extract_bptt_starts,
    extract_wm_windows,
)
from q1_supermimic.continual.trainer import (
    ContinualBPTTCfg,
    ContinualWMCfg,
    compute_provenance_weights,
    save_continual_checkpoint,
    train_anchored_bptt,
)
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

BASE_10500_CKPT = Path(
    "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/"
    "q1_fleet_v3_slowfast_mdwalk2_nostand_armcoll_10500/checkpoints/checkpoint_it10500.pt"
)
LEGACY_POST_EVAL_PT = Path(
    "/root/autodl-tmp/worktrees/supermimic_state_est/env_runtime/runs/fewshot_continual/data/eval_old_gt.pt"
)


def _make_known_pre_step_pool(B: int = 2, T: int = 80, *, device: str = "cpu") -> ExperiencePool:
    """Synthetic linear dynamics: state_57[b, t+1, 0] == state_57[b, t, 0] + action[b, t, 0]."""
    state_57 = torch.zeros((B, T, 57), dtype=torch.float32)
    action = torch.zeros((B, T, 22), dtype=torch.float32)
    prev_action = torch.zeros((B, T, 22), dtype=torch.float32)
    command = torch.zeros((B, T, 3), dtype=torch.float32)
    actor72 = torch.zeros((B, T, 72), dtype=torch.float32)
    enc97 = torch.zeros((B, T, 97), dtype=torch.float32)
    starts = torch.zeros((B, T), dtype=torch.long)
    terminated = torch.zeros((B, T), dtype=torch.bool)
    truncated = torch.zeros((B, T), dtype=torch.bool)
    timestamp = torch.arange(T, dtype=torch.float64)[None, :].expand(B, T).clone() * 0.02
    episode_id = torch.ones((B, T), dtype=torch.long)

    for b in range(B):
        for t in range(T):
            # Unique action signature per (b, t)
            action[b, t, :] = float(b * 1000 + t + 1) * 0.01
            prev_action[b, t, :] = 0.0 if t == 0 else action[b, t - 1, :]
            command[b, t, :] = float(t) * 0.001
            if t > 0:
                state_57[b, t, 0] = state_57[b, t - 1, 0] + action[b, t - 1, 0]
            state_57[b, t, 1] = float(t)  # tag timestep index in channel 1
            actor72[b, t, 0] = float(t)
            actor72[b, t, 50:72] = prev_action[b, t, :]
            enc97[b, t, :72] = actor72[b, t]
            enc97[b, t, 72] = float(t)

    return ExperiencePool(
        state_57=state_57,
        enc97=enc97,
        actor72=actor72,
        action=action,
        prev_action=prev_action,
        command=command,
        starts=starts,
        terminated=terminated,
        truncated=truncated,
        timestamp=timestamp,
        episode_id=episode_id,
        provenance=PROVENANCE_SIM_GT,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
    )


def test_unified_import_not_922565c() -> None:
    pkg_path = str(Path(q1_supermimic.__file__).resolve())
    expected_root = str((Path(__file__).resolve().parents[1] / "src" / "q1_supermimic").resolve())
    assert "supermimic_state_est" not in pkg_path, f"Shadowed by legacy 922565c worktree: {pkg_path}"
    assert pkg_path.startswith(expected_root), f"Expected active worktree {expected_root}, got: {pkg_path}"
    print(f"[PASS] test_unified_import_not_922565c ({pkg_path})")


def test_pre_step_exact_action_indexing() -> None:
    pool = _make_known_pre_step_pool(B=2, T=80, device="cpu")
    rep = pool.verify_pre_step_contract(strict=True)
    assert rep["actor72_vs_prev_action_max"] == 0.0
    assert rep["prev_action_next_vs_action_max"] == 0.0

    b = torch.tensor([0, 1], dtype=torch.long)
    t0 = torch.tensor([20, 35], dtype=torch.long)
    H = 8
    w = extract_wm_windows(pool, b, t0, H, L_s=16, L_f=8, include_pair=True, min_age=16)
    seq_s = w["seq_s"]  # (2, 9, 57)
    seq_a = w["seq_a"]  # (2, 8, 22)

    # Exact transition check: state[k+1, 0] - state[k, 0] == action[k, 0] for every k = 0..H-1
    delta_s = seq_s[:, 1:, 0] - seq_s[:, :-1, 0]
    assert torch.allclose(delta_s, seq_a[:, :, 0], atol=1e-6), f"Mismatch: {delta_s} vs {seq_a[:, :, 0]}"
    # Verify exact timestep tags (NO +1 action shift!)
    for i, (bi, ti) in enumerate([(0, 20), (1, 35)]):
        for k in range(H):
            expected_a = float(bi * 1000 + (ti + k) + 1) * 0.01
            assert abs(float(seq_a[i, k, 0]) - expected_a) < 1e-6
        # Verify fast encoder unfold windows end at t0, t0+1, ..., t0+H
        fw = w["fseq_raw"][i].unfold(0, 8, 1).transpose(-1, -2)  # (H+1, 8, 97)
        for k in range(H + 1):
            assert abs(float(fw[k, -1, 72]) - float(ti + k)) < 1e-6

    # Verify BPTT starts alignment
    st = extract_bptt_starts(pool, b, t0, L_s=16, L_f=8, H_a=4)
    for i, (bi, ti) in enumerate([(0, 20), (1, 35)]):
        assert abs(float(st["state"][i, 1]) - float(ti)) < 1e-6
        expected_prev_a = float(bi * 1000 + (ti - 1) + 1) * 0.01
        assert abs(float(st["prev_action"][i, 0]) - expected_prev_a) < 1e-6
        assert torch.allclose(st["sensor_window"][i, -1, 50:72], st["prev_action"][i], atol=1e-6)
        assert abs(float(st["sensor_window"][i, -1, 0]) - float(ti)) < 1e-6
        assert abs(float(st["sensor_window"][i, 0, 0]) - float(ti - 3)) < 1e-6
        assert not st["pad_mask"][i].any()
    print("[PASS] test_pre_step_exact_action_indexing")


def test_legacy_post_step_adapter() -> None:
    """Construct exact POST-step trajectory and verify explicit adapter recovers PRE-step transitions."""
    B, T = 2, 60
    # True underlying transitions: s_{k} --(a_k)--> s_{k+1}
    # Legacy POST-step stores at slot t: state_post[t] = s_{t+1}, action_post[t] = a_t, actor72[t, 50:72] = a_t
    a_true = torch.zeros((B, T, 22), dtype=torch.float32)
    s_post = torch.zeros((B, T, 57), dtype=torch.float32)
    actor72 = torch.zeros((B, T, 72), dtype=torch.float32)
    enc97 = torch.zeros((B, T, 97), dtype=torch.float32)
    cmd = torch.zeros((B, T, 3), dtype=torch.float32)
    prev_a_old = torch.zeros((B, T, 22), dtype=torch.float32)
    starts = torch.zeros((B, T), dtype=torch.long)
    term = torch.zeros((B, T), dtype=torch.bool)

    for b in range(B):
        s_val = 0.0
        for t in range(T):
            a_t = float(b * 1000 + t + 1) * 0.01
            a_true[b, t, :] = a_t
            prev_a_old[b, t, :] = 0.0 if t == 0 else a_true[b, t - 1, :]
            cmd[b, t, 0] = float(t) * 0.01
            s_val = s_val + a_t  # post-step state AFTER a_t
            s_post[b, t, 0] = s_val
            actor72[b, t, 50:72] = a_true[b, t, :]
            enc97[b, t, :72] = actor72[b, t]

    raw_post = {
        "gt_state_57": s_post,
        "enc97": enc97,
        "actor72": actor72,
        "action": a_true,
        "prev_action": prev_a_old,
        "command": cmd,
        "starts": starts,
        "terminated": term,
    }

    # Passing POST-step directly as PRE_STEP MUST fail strict contract verification!
    try:
        build_pool_from_dict(raw_post, label_mode="SIM_GT", step_convention=STEP_CONVENTION_PRE, device="cpu")
        raise RuntimeError("Should have rejected mislabeled POST_STEP data!")
    except AssertionError:
        pass

    # Passing without step_convention MUST fail!
    try:
        build_pool_from_dict(raw_post, label_mode="SIM_GT", device="cpu")
        raise RuntimeError("Should have required explicit step_convention!")
    except ValueError:
        pass

    # Passing with explicit step_convention=POST_STEP adapts cleanly to PRE_STEP!
    pool = build_pool_from_dict(raw_post, label_mode="SIM_GT", step_convention=STEP_CONVENTION_POST, device="cpu")
    assert pool.step_convention == STEP_CONVENTION_PRE
    assert pool.metadata.get("adapted_from") == STEP_CONVENTION_POST

    w = extract_wm_windows(pool, torch.tensor([0, 1]), torch.tensor([20, 25]), H=8, L_s=16, L_f=8)
    delta_s = w["seq_s"][:, 1:, 0] - w["seq_s"][:, :-1, 0]
    assert torch.allclose(delta_s, w["seq_a"][:, :, 0], atol=1e-6)

    # Also test real legacy 10000 archive if present
    if LEGACY_POST_EVAL_PT.exists():
        leg_d = torch.load(LEGACY_POST_EVAL_PT, map_location="cpu", weights_only=False)
        leg_pool = build_pool_from_dict(leg_d, label_mode="SIM_GT", step_convention=STEP_CONVENTION_POST, device="cpu")
        rep = leg_pool.verify_pre_step_contract(strict=True)
        assert rep["actor72_vs_prev_action_max"] < 1e-5
        assert rep["prev_action_next_vs_action_max"] < 1e-5
        assert rep["legal_wm8_starts"] > 0
    print("[PASS] test_legacy_post_step_adapter")


def test_boundary_invalid_and_timestamp_gap_rejection() -> None:
    pool = _make_known_pre_step_pool(B=1, T=120, device="cpu")
    # Inject 4 distinct breaks:
    # 1. Episode boundary at t=30
    starts = pool.starts.clone()
    starts[:, 30:] = 30
    # 2. Terminated at t=55
    terminated = pool.terminated.clone()
    terminated[:, 55] = True
    # 3. Invalid mask at t=75
    valid = pool.valid.clone()
    valid[:, 75] = False
    # 4. Timestamp discontinuity (0.20s jump > 0.03s) between t=95 and t=96
    ts = pool.timestamp.clone()
    ts[:, 96:] += 0.20

    p2 = ExperiencePool(
        state_57=pool.state_57,
        enc97=pool.enc97,
        actor72=pool.actor72,
        action=pool.action,
        prev_action=pool.prev_action,
        command=pool.command,
        starts=starts,
        terminated=terminated,
        truncated=pool.truncated,
        valid=valid,
        timestamp=ts,
        episode_id=pool.episode_id,
        provenance=PROVENANCE_SIM_GT,
        step_convention=STEP_CONVENTION_PRE,
        device="cpu",
    )

    bb, tt = p2.valid_wm_starts(horizon=8, min_age=4, respect_valid=True)
    tt_set = set(tt.tolist())
    # Must NEVER span across t=30 (episode start), t=55 (term), t=75 (invalid), or t=95->96 (dt gap)
    for t0 in tt_set:
        span = range(t0, t0 + 9)
        assert not (t0 < 30 and t0 + 8 >= 30), f"Crossed episode boundary: t0={t0}"
        assert not (t0 <= 55 and t0 + 8 > 55), f"Crossed terminated: t0={t0}"
        assert 75 not in span, f"Included invalid frame 75: t0={t0}"
        assert not (t0 <= 95 and t0 + 8 >= 96), f"Crossed timestamp gap 95->96: t0={t0}"
        # Backward causal min_age=4 must also not cross breaks
        assert not (t0 >= 30 and t0 - 4 < 30), f"History crossed ep boundary: t0={t0}"
        assert not (t0 > 55 and t0 - 4 <= 55), f"History crossed terminated: t0={t0}"
        assert not (t0 >= 96 and t0 - 4 <= 95), f"History crossed dt gap: t0={t0}"

    # Verify causal window gathering clamps at timestamp gap t=96
    win, mask = p2.gather_causal_window(p2.enc97, torch.tensor([0]), torch.tensor([98]), length=10)
    # Only frames 96, 97, 98 (last 3 slots) should be valid!
    assert mask[0, -3:].all() and not mask[0, :-3].any(), f"Expected last 3 valid after dt gap, got {mask[0]}"
    assert torch.allclose(win[0, 0], p2.enc97[0, 96]), "Padded slot must clamp to earliest valid frame 96"

    # Verify cross-session isolation in build_pool_from_npz_sessions
    with tempfile.TemporaryDirectory() as tmpd:
        p1 = Path(tmpd) / "s1.npz"
        p2_path = Path(tmpd) / "s2.npz"
        for sp in (p1, p2_path):
            np.savez(
                sp,
                state_57=pool.state_57[:1, :40].numpy(),
                enc97=pool.enc97[:1, :40].numpy(),
                actor72=pool.actor72[:1, :40].numpy(),
                action=pool.action[:1, :40].numpy(),
                prev_action=pool.prev_action[:1, :40].numpy(),
                command=pool.command[:1, :40].numpy(),
                starts=pool.starts[:1, :40].numpy(),
                terminated=pool.terminated[:1, :40].numpy(),
                truncated=pool.truncated[:1, :40].numpy(),
                timestamp=pool.timestamp[:1, :40].numpy(),
                conf=np.full((1, 40), 0.85, dtype=np.float32),
                valid=np.ones((1, 40), dtype=bool),
            )
            sp.with_suffix(".meta.json").write_text('{"step_convention": "PRE_STEP"}', encoding="utf-8")
        cat_pool = build_pool_from_npz_sessions(
            [p1, p2_path], provenance=PROVENANCE_REAL_MOCAP, device="cpu", verify_contract=True
        )
        assert cat_pool.provenance == PROVENANCE_REAL_MOCAP
        _, cat_tt = cat_pool.valid_wm_starts(horizon=8, min_age=4, respect_valid=True)
        for t0 in cat_tt.tolist():
            assert not (t0 < 40 and t0 + 8 >= 40), f"Crossed session boundary at 40: t0={t0}"
    print("[PASS] test_boundary_invalid_and_timestamp_gap_rejection")


def test_provenance_bryson_and_confidence_weights() -> None:
    cfg = ContinualWMCfg(
        sim_gt_root_pos_nominal_error=0.01,
        real_mocap_root_pos_nominal_error=0.05,
        real_est_root_pos_nominal_error=0.05,
        use_confidence_weight=True,
        use_validity_mask=True,
    )
    prov_id = torch.tensor([
        PROVENANCE_IDS[PROVENANCE_SIM_GT],
        PROVENANCE_IDS[PROVENANCE_SIM_GT],
        PROVENANCE_IDS[PROVENANCE_REAL_MOCAP],
        PROVENANCE_IDS[PROVENANCE_REAL_MOCAP],
        PROVENANCE_IDS[PROVENANCE_REAL_MOCAP],
        PROVENANCE_IDS[PROVENANCE_REAL_EST],
    ])
    conf = torch.tensor([1.0, 1.0, 0.5, 1.0, 0.9, 0.8])
    valid = torch.tensor([True, False, True, True, False, True])

    w_sample, w_rpos = compute_provenance_weights(prov_id, conf, valid, cfg, w_gt_root_pos=1.0 / (0.01 ** 2))
    # Bryson weights
    assert abs(float(w_rpos[0]) - 10000.0) < 1e-3
    assert abs(float(w_rpos[2]) - 400.0) < 1e-3
    assert abs(float(w_rpos[5]) - 400.0) < 1e-3
    # Invalid samples strictly 0
    assert float(w_sample[1]) == 0.0
    assert float(w_sample[4]) == 0.0
    # REAL_MOCAP confidence ratio preserved (conf=1.0 gets 2x conf=0.5!) and active mean == 1.0
    assert abs(float(w_sample[3] / w_sample[2]) - 2.0) < 1e-5
    assert abs(float(0.5 * (w_sample[2] + w_sample[3])) - 1.0) < 1e-5
    print("[PASS] test_provenance_bryson_and_confidence_weights")


def test_live_sim_alignment_and_critic_writeback() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    bundle = load_checkpoint_bundle(BASE_10500_CKPT, device=device)

    # 1. Collect short PRE-step trajectory using frozen 10500
    pack, diag = collect_pre_step_sim_gt(
        bundle, ShiftSpec("nominal", "nominal"), num_envs=4, steps=40, seed=12345, device=device, piecewise_cmds=False
    )
    assert diag["max_pre_next_state_mismatch"] < 1e-6, f"Pre/post mismatch: {diag}"
    pack["step_convention"] = STEP_CONVENTION_PRE
    pack["provenance"] = PROVENANCE_SIM_GT

    pool = build_pool_from_dict(pack, label_mode="SIM_GT", device=device, verify_contract=True)
    rep_audit = pool.verify_pre_step_contract(strict=True)
    assert rep_audit["actor72_vs_prev_action_max"] < 1e-6
    assert rep_audit["prev_action_next_vs_action_max"] < 1e-6

    # 2. Verify offline 10500 policy action replay matches recorded action[t]
    act_audit = verify_policy_action_consistency(bundle, pool, max_samples=160, seed=7)
    assert act_audit["passed"], f"Action consistency failed: {act_audit}"
    print(f"  [sim] action consistency max_abs_diff={act_audit['max_abs_diff']:.2e}")

    # 3. Live physics 1-step transition regression check:
    # Step a fresh Q1VelocityEnv from recorded state_57[0, t] with action[0, t] -> matches state_57[0, t+1]!
    env_cfg = bundle.env_cfg
    env = Q1VelocityEnv(
        Q1VelocityEnvCfg(
            num_envs=1,
            physics_dt=env_cfg.physics_dt,
            decimation=env_cfg.decimation,
            use_ideal_pd=env_cfg.use_ideal_pd,
            include_visuals=False,
            action_scale=env_cfg.action_scale,
            action_bound=env_cfg.action_bound,
            init_pos_z=env_cfg.init_pos_z,
            reward=env_cfg.reward,
            dr=Q1DRCfg(enabled=False, eval_preset="nominal"),
        ),
        device=device,
    )
    env.reset()
    t_test = 20
    env_test = 1  # forward walking (0.6 m/s) for strong action excitation
    s_t = pool.state_57[env_test, t_test]
    a_t = pool.action[env_test, t_test]
    s_tp1_rec = pool.state_57[env_test, t_test + 1]
    def _sim_step_from(s_init: torch.Tensor, act_in: torch.Tensor) -> torch.Tensor:
        root_pose = torch.cat([s_init[:3] + env.scene.env_origins[0], s_init[3:7]]).unsqueeze(0)
        root_vel = torch.cat([s_init[29:32], s_init[32:35]]).unsqueeze(0)
        env.robot.write_root_link_pose_to_sim(root_pose)
        env.robot.write_root_link_velocity_to_sim(root_vel)
        env.robot.write_joint_state_to_sim(s_init[7:29].unsqueeze(0), s_init[35:57].unsqueeze(0))
        env.scene.write_data_to_sim()
        if hasattr(env.sim.data, "qacc_warmstart"):
            env.sim.data.qacc_warmstart.zero_()
        env.sim.forward()
        env.scene.update(0.0)
        _, _, _, _, ex = env.step(act_in.unsqueeze(0))
        return ex["post_step_full_state"][0]

    s_tp1_sim = _sim_step_from(s_t, a_t)
    s_tp1_wrong_prev = _sim_step_from(s_t, pool.action[env_test, t_test - 1])
    s_tp1_wrong_next = _sim_step_from(s_t, pool.action[env_test, t_test + 1])

    err_pos = float((s_tp1_sim[:3] - s_tp1_rec[:3]).abs().max().item())
    err_q = float((s_tp1_sim[7:29] - s_tp1_rec[7:29]).abs().max().item())
    err_v = float((s_tp1_sim[29:35] - s_tp1_rec[29:35]).abs().max().item())
    err_q_prev = float((s_tp1_wrong_prev[7:29] - s_tp1_rec[7:29]).abs().max().item())
    err_q_next = float((s_tp1_wrong_next[7:29] - s_tp1_rec[7:29]).abs().max().item())
    assert err_pos < 5e-3 and err_q < 5e-3 and err_v < 0.1, (
        f"Live MuJoCo transition mismatch! err_pos={err_pos}, err_q={err_q}, err_v={err_v}"
    )
    assert err_q < 0.2 * min(err_q_prev, err_q_next), (
        f"Causal action alignment check failed: err_q(a[t])={err_q:.5f} vs a[t-1]={err_q_prev:.5f}, a[t+1]={err_q_next:.5f}"
    )
    print(
        f"  [sim] live 1-step MuJoCo alignment: pos={err_pos:.2e}, qj={err_q:.2e}, vel={err_v:.2e} "
        f"(vs wrong a[t-1] qj={err_q_prev:.2e}, a[t+1] qj={err_q_next:.2e})"
    )

    # 4. Verify Critic is updated and written back to checkpoint!
    rep = make_q1_gencoord_representation(
        env.default_joint_pos, env.soft_joint_pos_limits, env.fk, env.step_dt, env_cfg.decimation, device
    )
    payload = torch.load(BASE_10500_CKPT, map_location=device, weights_only=False)
    ref_bundle = load_checkpoint_bundle(BASE_10500_CKPT, device=device)
    init_critic_sum = sum(float(v.float().abs().sum().item()) for v in payload["critic"].values())
    bptt_cfg = ContinualBPTTCfg(bptt_steps=2, bptt_batch=16, bptt_horizon=4, anchor_batch=16, min_age=8, seed=99)
    bptt_out = train_anchored_bptt(bundle, ref_bundle, rep, env, payload, pool, pool, bptt_cfg)
    with tempfile.TemporaryDirectory() as tmpd:
        ckpt_out = save_continual_checkpoint(payload, bundle, bptt_out["critic"], Path(tmpd) / "test_ckpt.pt")
        reloaded = torch.load(ckpt_out, map_location="cpu", weights_only=False)
        saved_critic_sum = sum(float(v.float().abs().sum().item()) for v in reloaded["critic"].values())
        assert abs(saved_critic_sum - init_critic_sum) > 1e-4, "Updated Critic was NOT written back to checkpoint!"
        for k, v in bptt_out["critic"].state_dict().items():
            assert torch.allclose(reloaded["critic"][k], v.detach().cpu(), atol=0.0), f"Critic key mismatch: {k}"
    env.close()
    print("[PASS] test_live_sim_alignment_and_critic_writeback")


def test_sample_valid_vs_context_valid_separation() -> None:
    """Verify sample_valid restricts WM/BPTT supervision while preserving full causal history prefix."""
    pool = _make_known_pre_step_pool(B=1, T=200)
    # Mark [90..150] (inclusive) as supervision-eligible while [0..89] remains context_valid only.
    sv = torch.zeros((1, 200), dtype=torch.bool)
    sv[:, 90:151] = True
    # Also mark t=120 auto_valid=False (context_valid=False) -> sample_valid must stay False at t=120!
    v = torch.ones((1, 200), dtype=torch.bool)
    v[:, 120] = False
    p_trim = ExperiencePool(
        state_57=pool.state_57,
        enc97=pool.enc97,
        actor72=pool.actor72,
        action=pool.action,
        prev_action=pool.prev_action,
        command=pool.command,
        starts=pool.starts,
        terminated=pool.terminated,
        truncated=pool.truncated,
        conf=pool.conf,
        valid=v,
        sample_valid=sv,
        timestamp=pool.timestamp,
        episode_id=pool.episode_id,
        provenance=PROVENANCE_REAL_EST,
        step_convention=STEP_CONVENTION_PRE,
        device="cpu",
    )
    assert not bool(p_trim.sample_valid[0, 120]), "sample_valid must NEVER override valid=False!"
    # WM H=8 windows: entire [t0..t0+8] must lie inside [90..150] and exclude 120
    bb_w, tt_w = p_trim.valid_wm_starts(horizon=8, min_age=16, respect_valid=True)
    for t0 in tt_w.tolist():
        assert 90 <= t0 and t0 + 8 <= 150, f"WM window escaped sample_valid range: {t0}..{t0+8}"
        assert 120 not in range(t0, t0 + 9), f"WM window included auto_invalid frame 120: {t0}"
    # BPTT starts: t0 in [90..150] excluding 120 -> 61 - 1 = 60 starts
    bb_b, tt_b = p_trim.valid_bptt_starts(min_age=16, respect_valid=True)
    assert len(tt_b) == 60 and int(tt_b.min()) == 90 and int(tt_b.max()) == 150
    assert 120 not in set(tt_b.tolist())
    # Causal Slow Encoder history at t0=90 must read full unbroken 64 frames [27..90]!
    swin, smask = p_trim.gather_causal_window(p_trim.enc97, torch.tensor([0]), torch.tensor([90]), 64)
    assert bool(smask.all()), "Slow Encoder causal history prefix [27..89] must be 100% intact!"
    assert torch.allclose(swin[0, 0], pool.enc97[0, 27]), "First slot of 64-frame window at t=90 must equal frame 27"

    # Also verify exact counts on real E1 dataset if present
    e1_root = Path("/root/autodl-tmp/fleet_v3_continual_r2/real_est_e1")
    if e1_root.exists():
        npzs = sorted(e1_root.rglob("*.npz"))
        p_full = build_pool_from_npz_sessions(
            npzs, provenance=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device="cpu", verify_contract=True
        )
        p_e1 = build_pool_from_npz_sessions(
            npzs,
            provenance=PROVENANCE_REAL_EST,
            step_convention=STEP_CONVENTION_PRE,
            device="cpu",
            sample_valid_ranges=[(90, 663), (114, 586)],
            verify_contract=True,
        )
        assert p_e1.shape == p_full.shape == (1, 1911), "Must preserve full original sessions without physical truncation!"
        assert torch.equal(p_e1.starts, p_full.starts), "Must NOT alter episode starts!"
        assert torch.equal(p_e1.context_refresh_anchor, p_full.context_refresh_anchor), "Must NOT alter Slow refresh phase!"
        _, tt_wm16 = p_e1.valid_wm_starts(8, 16, respect_valid=True)
        _, tt_wm64 = p_e1.valid_wm_starts(8, 64, respect_valid=True)
        _, tt_bp16 = p_e1.valid_bptt_starts(16, respect_valid=True)
        _, tt_bp64 = p_e1.valid_bptt_starts(64, respect_valid=True)
        assert len(tt_wm16) == 912 and len(tt_wm64) == 912, f"Expected 912 WM H=8 windows, got {len(tt_wm16)}/{len(tt_wm64)}"
        assert len(tt_bp16) == 1024 and len(tt_bp64) == 1024, f"Expected 1024 BPTT starts, got {len(tt_bp16)}/{len(tt_bp64)}"
        active_cmd = p_e1.command[0].norm(dim=-1) >= 0.05
        assert int((p_e1.sample_valid[0] & active_cmd).sum()) == 823, "Must preserve all 823 active motion frames!"
        # Verify Slow Encoder 64-frame history at first active frames of ep1 (t=90) and ep2 (t=1228+114=1342)
        for t_check in (90, 1228 + 114):
            _, m64 = p_e1.gather_causal_window(p_e1.enc97, torch.tensor([0]), torch.tensor([t_check]), 64)
            assert bool(m64.all()), f"Slow Encoder 64-frame causal history broken at t={t_check}!"
    print("[PASS] test_sample_valid_vs_context_valid_separation")


if __name__ == "__main__":
    test_unified_import_not_922565c()
    test_pre_step_exact_action_indexing()
    test_legacy_post_step_adapter()
    test_boundary_invalid_and_timestamp_gap_rejection()
    test_provenance_bryson_and_confidence_weights()
    test_sample_valid_vs_context_valid_separation()
    test_live_sim_alignment_and_critic_writeback()
    print("ALL CONTINUAL CONTRACT & ALIGNMENT TESTS PASSED!")
