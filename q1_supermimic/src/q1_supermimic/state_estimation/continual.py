"""Few-shot continual WM-RL primitives (independent of V3 core architecture).

Supports:
  - Mixed historical SIM_GT replay + new experience sampling (exact transition budgets:
    3k / 6k / 15k / 120k transitions).
  - Provenance-aware WM supervision (separate ``est_root_pos_nominal_error`` on REAL_EST
    batches without altering SIM_GT supervision, plus per-sample confidence & validity mask).
  - Historical action anchoring for deterministic Actor BPTT against frozen V3_init
    (actor + encoders) on old-regime historical observations to prevent forgetting.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from tensordict import TensorDict

from q1_supermimic.algo.q1_learners import _build_q1_optimizers, _optimize_step, add_encoder_sensor_noise
from q1_supermimic.algo.q1_models import build_q1_critic
from q1_supermimic.env.task_wm_env import TaskWorldModelEnv
from supermimic.learners.policy_learner import gae_returns
from supermimic.utils.gencoord_helpers import decompose_rep_state


@dataclass
class ContinualWMCfg:
    wm_steps: int = 300
    wm_batch: int = 256
    wm_lr: float = 1e-4
    wm_horizon: int = 8
    new_fraction: float = 0.5                  # fraction of each WM batch drawn from new pool
    est_root_pos_nominal_error: float = 0.025  # Bryson scale for root_pos on REAL_EST ONLY (SIM_GT stays 0.01)
    est_state_loss_weight: float = 1.0         # relative provenance weight on REAL_EST samples
    use_confidence_weight: bool = True
    use_validity_mask: bool = True
    min_age: int = 16                          # minimum causal history frames before window start
    seed: int = 42


@dataclass
class ContinualBPTTCfg:
    bptt_steps: int = 60
    bptt_batch: int = 512
    bptt_horizon: int = 24
    actor_lr: float = 1e-4
    critic_lr: float = 2e-4
    gamma: float = 0.99
    lam: float = 0.95
    beta2: float = 0.95
    grad_clip_norm: float = 1.0
    grad_clip_value: float = 0.1
    critic_epochs: int = 4
    critic_minibatches: int = 4
    new_start_fraction: float = 0.5            # fraction of BPTT imagination starts from new pool
    anchor_weight: float = 2.0                 # L2 action anchoring on historical old-regime observations
    anchor_batch: int = 512
    seed: int = 142


class ExperiencePool:
    """In-memory trajectory pool with explicit provenance, confidence, and validity masks."""

    def __init__(
        self,
        *,
        state_57: torch.Tensor,
        enc97: torch.Tensor,
        actor72: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        command: torch.Tensor,
        starts: torch.Tensor,
        terminated: torch.Tensor,
        provenance: str,
        conf: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        device: str = "cuda:0",
    ) -> None:
        assert provenance in ("SIM_GT", "REAL_EST"), provenance
        self.provenance = provenance
        self.is_est = provenance == "REAL_EST"
        self.device = device
        self.state_57 = state_57.float().to(device)
        self.enc97 = enc97.float().to(device)
        self.actor72 = actor72.float().to(device)
        self.action = action.float().to(device)
        self.prev_action = prev_action.float().to(device)
        self.command = command.float().to(device)
        self.starts = starts.long().to(device)
        self.terminated = terminated.bool().to(device)
        B, T = self.starts.shape
        self.conf = torch.ones((B, T), dtype=torch.float32, device=device) if conf is None else conf.float().to(device)
        self.valid = torch.ones((B, T), dtype=torch.bool, device=device) if valid is None else valid.bool().to(device)
        self._index_cache: dict[tuple[int, int, bool], tuple[torch.Tensor, torch.Tensor]] = {}

    @property
    def n_transitions(self) -> int:
        return int(self.starts.numel())

    def valid_starts(self, horizon: int, min_age: int, respect_valid: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        key = (horizon, min_age, respect_valid)
        if key in self._index_cache:
            return self._index_cache[key]
        B, T = self.starts.shape
        t_idx = torch.arange(T, device=self.device)[None].expand(B, T)
        ok = torch.zeros((B, T), dtype=torch.bool, device=self.device)
        for t0 in range(min_age, T - horizon - 1):
            same_ep = self.starts[:, t0 + horizon] == self.starts[:, t0]
            no_term = ~self.terminated[:, t0 : t0 + horizon + 1].any(dim=1)
            age_ok = (t_idx[:, t0] - self.starts[:, t0]) >= min_age
            m = same_ep & no_term & age_ok
            if respect_valid:
                m = m & self.valid[:, t0 : t0 + horizon + 1].all(dim=1)
            ok[:, t0] = m
        bb, tt = torch.nonzero(ok, as_tuple=True)
        assert len(bb) > 0, f"No valid windows found (H={horizon}, min_age={min_age}, prov={self.provenance})"
        self._index_cache[key] = (bb, tt)
        return bb, tt


def build_pool_from_dict(
    d: dict[str, torch.Tensor],
    label_mode: str,
    n_transitions: int | None = None,
    device: str = "cuda:0",
) -> ExperiencePool:
    """Slice exact first ``n_transitions`` (multiple of T) and attach requested label provenance."""
    B_tot, T = d["starts"].shape
    if n_transitions is None:
        K = B_tot
    else:
        assert n_transitions % T == 0, f"n_transitions={n_transitions} must be multiple of T={T}"
        K = min(B_tot, n_transitions // T)
        assert K * T == n_transitions, f"Requested {n_transitions} > available {B_tot * T}"
    sl = slice(0, K)

    if label_mode == "SIM_GT":
        st, cf, va, prov = d["gt_state_57"][sl], None, None, "SIM_GT"
    elif label_mode == "E3_97d":
        st = d["e3_97d_state_57"][sl]
        cf = d["e3_97d_conf"][sl]
        va = d["e3_97d_valid"][sl]
        prov = "REAL_EST"
    elif label_mode == "E3_75d":
        st = d["e3_75d_state_57"][sl]
        cf = d["e3_75d_conf"][sl]
        va = d["e3_75d_valid"][sl]
        prov = "REAL_EST"
    else:
        raise ValueError(label_mode)

    return ExperiencePool(
        state_57=st,
        enc97=d["enc97"][sl],
        actor72=d["actor72"][sl],
        action=d["action"][sl],
        prev_action=d["prev_action"][sl],
        command=d["command"][sl],
        starts=d["starts"][sl],
        terminated=d["terminated"][sl],
        provenance=prov,
        conf=cf,
        valid=va,
        device=device,
    )


def gather_causal_enc(enc97: torch.Tensor, starts: torch.Tensor, b: torch.Tensor, t: torch.Tensor, L: int):
    offs = torch.arange(-L + 1, 1, device=enc97.device)
    tt = t[:, None] + offs[None]
    s0 = starts[b, t][:, None]
    valid = tt >= s0
    win = enc97[b[:, None], torch.maximum(tt, s0)]
    return win, valid


def _sample_wm_slice(
    pool: ExperiencePool,
    batch: int,
    H: int,
    L_s: int,
    L_f: int,
    min_age: int,
    respect_valid: bool,
    gen: torch.Generator,
) -> dict[str, torch.Tensor]:
    bb, tt = pool.valid_starts(H, min_age, respect_valid=respect_valid)
    idx = torch.randint(0, len(bb), (batch,), generator=gen, device=pool.device)
    b, t0 = bb[idx], tt[idx]
    offs_h = torch.arange(H + 1, device=pool.device)
    offs_f = torch.arange(-L_f + 1, H + 1, device=pool.device)

    seq_s = pool.state_57[b[:, None], t0[:, None] + offs_h[None]]           # (B, H+1, 57)
    seq_a = pool.action[b[:, None], t0[:, None] + offs_h[:-1][None] + 1]    # (B, H, 22)
    swin, smask = gather_causal_enc(pool.enc97, pool.starts, b, t0, L_s)

    tt_f = t0[:, None] + offs_f[None]
    s0 = pool.starts[b, t0][:, None]
    fseq_mask = tt_f >= s0
    fseq_raw = pool.enc97[b[:, None], torch.maximum(tt_f, s0)]

    # Slow temporal consistency pair
    delta = torch.randint(32, 97, (batch,), generator=gen, device=pool.device)
    t_prev = t0 - delta
    p_valid = (t_prev >= pool.starts[b, t0] + min_age).float()
    pwin, pmask = gather_causal_enc(pool.enc97, pool.starts, b, torch.maximum(t_prev, pool.starts[b, t0]), L_s)

    c_seq = pool.conf[b[:, None], t0[:, None] + offs_h[None]].amin(dim=1)
    v_seq = pool.valid[b[:, None], t0[:, None] + offs_h[None]].all(dim=1)
    is_est = torch.full((batch,), pool.is_est, dtype=torch.bool, device=pool.device)
    return {
        "seq_s": seq_s, "seq_a": seq_a, "swin": swin, "smask": smask,
        "fseq_raw": fseq_raw, "fseq_mask": fseq_mask,
        "pwin": pwin, "pmask": pmask, "p_valid": p_valid,
        "conf": c_seq, "valid": v_seq, "is_est": is_est,
    }


def train_continual_wm(
    bundle,
    rep,
    wm_cfg_dict: dict[str, Any],
    hist_pool: ExperiencePool,
    new_pool: ExperiencePool,
    cfg: ContinualWMCfg,
) -> dict[str, Any]:
    """Mixed-replay, provenance- & confidence-aware WM + Slow/Fast Encoder + LatentDyn update."""
    t_start = time.time()
    device = hist_pool.device
    dyn = bundle.dynamics.train()
    slow_enc = bundle.history_encoder.train()
    fast_enc = bundle.fast_encoder.train()
    ldyn = bundle.latent_dynamics.train()
    # Keep normalizers frozen for continual stability
    for mod in (dyn, ldyn):
        for n in mod.normalizers():
            n.eval()
    slow_enc.input_normalizer.eval()
    fast_enc.input_normalizer.eval()

    mods = [dyn, slow_enc, fast_enc, ldyn]
    params = [p for m in mods for p in m.parameters()]
    opts = _build_q1_optimizers(mods, cfg.wm_lr, device=device)

    # SIM_GT nominal errors (unchanged V3 contract)
    w_gt = {
        "root_pos": 1.0 / (float(wm_cfg_dict["nominal_error_root_pose_pos"]) ** 2),
        "root_ori": 1.0 / (float(wm_cfg_dict["nominal_error_root_pose_ori"]) ** 2),
        "joint_pos": 1.0 / (float(wm_cfg_dict["nominal_error_joint_pos"]) ** 2),
        "joint_vel": 1.0 / (float(wm_cfg_dict["nominal_error_joint_vel"]) ** 2),
        "lin_vel": 1.0 / (float(wm_cfg_dict["nominal_error_lin_vel"]) ** 2),
        "ang_vel": 1.0 / (float(wm_cfg_dict["nominal_error_ang_vel"]) ** 2),
    }
    # REAL_EST root_pos Bryson weight (tested independently without altering SIM_GT!)
    w_est_root_pos = 1.0 / (float(cfg.est_root_pos_nominal_error) ** 2)
    lam_fast = float(wm_cfg_dict["fast_pred_loss_weight"])
    lam_inv = float(wm_cfg_dict["consistency_loss_weight"])

    H = cfg.wm_horizon
    L_s = slow_enc.history_length
    L_f = fast_enc.history_length
    b_new = int(round(cfg.wm_batch * cfg.new_fraction))
    b_old = cfg.wm_batch - b_new

    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    loss_hist = []

    for step in range(cfg.wm_steps):
        parts = []
        if b_old > 0:
            parts.append(_sample_wm_slice(hist_pool, b_old, H, L_s, L_f, cfg.min_age, True, gen))
        if b_new > 0:
            parts.append(_sample_wm_slice(new_pool, b_new, H, L_s, L_f, cfg.min_age, cfg.use_validity_mask, gen))
        batch = {k: torch.cat([p[k] for p in parts], 0) for k in parts[0]}

        all_rep = rep.represent(batch["seq_s"])
        all_aux = rep.extract_aux_state(batch["seq_s"])
        seq_a = batch["seq_a"]

        # Provenance + confidence + validity per-sample weight
        is_est = batch["is_est"]
        w_sample = torch.ones(cfg.wm_batch, device=device)
        if is_est.any():
            c_w = batch["conf"].clamp(min=0.1, max=1.0) if cfg.use_confidence_weight else torch.ones_like(batch["conf"])
            v_w = batch["valid"].float() if cfg.use_validity_mask else torch.ones_like(batch["conf"])
            est_w = cfg.est_state_loss_weight * c_w * v_w
            # Normalize estimated weights to preserve mean weight = est_state_loss_weight
            est_mean = est_w[is_est].mean().clamp(min=1e-6)
            est_w = est_w * (cfg.est_state_loss_weight / est_mean)
            w_sample = torch.where(is_est, est_w, w_sample)

        swin_n = add_encoder_sensor_noise(batch["swin"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std)
        with torch.autocast("cuda", torch.bfloat16):
            z_slow = slow_enc(swin_n, batch["smask"]).float()

        fseq_n = add_encoder_sensor_noise(batch["fseq_raw"], rep, fast_enc.cfg.torque_noise_std, fast_enc.cfg.imu_acc_noise_std)
        fwins = fseq_n.unfold(1, L_f, 1).transpose(-1, -2).contiguous()
        fmsks = batch["fseq_mask"].unfold(1, L_f, 1).contiguous()
        with torch.autocast("cuda", torch.bfloat16):
            z_fast_0 = fast_enc(fwins[:, 0], fmsks[:, 0]).float()
        with torch.no_grad():
            B_f = fwins.shape[0]
            with torch.autocast("cuda", torch.bfloat16):
                zf_tgt = fast_enc(
                    fwins[:, 1 : 1 + H].reshape(B_f * H, L_f, 97),
                    fmsks[:, 1 : 1 + H].reshape(B_f * H, L_f),
                ).float().view(B_f, H, -1).detach()

        cur_r, cur_a, cur_zf = all_rep[:, 0], all_aux[:, 0], z_fast_0
        pr_list, pa_list, pzf_list = [], [], []
        for k in range(H):
            ctx_k = torch.cat([z_slow, cur_zf], dim=-1)
            nxt_a, nxt_r = dyn(cur_r, seq_a[:, k], cur_a, ctx_k)
            nxt_zf = ldyn(cur_r, seq_a[:, k], z_slow, cur_zf)
            cur_r, cur_a, cur_zf = nxt_r, nxt_a, nxt_zf
            pr_list.append(cur_r); pa_list.append(cur_a); pzf_list.append(cur_zf)
        pred_rep = torch.stack(pr_list, 1)
        pred_aux = torch.stack(pa_list, 1)
        pred_zf = torch.stack(pzf_list, 1)

        gt_rep, gt_aux = all_rep[:, 1 : 1 + H], all_aux[:, 1 : 1 + H]
        pb = dict(rep.loss_blocks(pred_rep, pred_aux))
        gb = dict(rep.loss_blocks(gt_rep, gt_aux))
        _, _, pv, pw, _, _ = decompose_rep_state(pred_rep)
        _, _, gv, gw, _, _ = decompose_rep_state(gt_rep)
        pb["lin_vel"], gb["lin_vel"] = pv, gv
        pb["ang_vel"], gb["ang_vel"] = pw, gw

        w_num, w_den = 0.0, 0.0
        for k, wt_gt in w_gt.items():
            sq_per_sample = (pb[k] - gb[k]).pow(2).mean(dim=(1, 2))  # (B,)
            dim_k = pb[k].shape[-1]
            if k == "root_pos" and is_est.any():
                wt_vec = torch.where(is_est, torch.full_like(w_sample, w_est_root_pos), torch.full_like(w_sample, wt_gt))
                w_num = w_num + (sq_per_sample * wt_vec * w_sample).mean() * dim_k
            else:
                w_num = w_num + (sq_per_sample * w_sample).mean() * wt_gt * dim_k
            w_den = w_den + dim_k
        loss_state = w_num / w_den
        loss_fast = (pred_zf - zf_tgt).pow(2).mean()

        pwin_n = add_encoder_sensor_noise(batch["pwin"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std)
        with torch.autocast("cuda", torch.bfloat16):
            z_prev = slow_enc(pwin_n, batch["pmask"]).float()
        pv_m = batch["p_valid"]
        loss_inv = ((z_slow - z_prev).pow(2).mean(-1) * pv_m).sum() / pv_m.sum().clamp(min=1.0)

        total = loss_state + lam_fast * loss_fast + lam_inv * loss_inv
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for opt in opts:
            opt.step()

        if step in (0, cfg.wm_steps // 2, cfg.wm_steps - 1):
            loss_hist.append({"step": step, "loss_state": round(float(loss_state.detach()), 4)})

    return {"wm_time_s": round(time.time() - t_start, 2), "loss_hist": loss_hist}


def _sample_bptt_starts(
    pool: ExperiencePool,
    batch: int,
    L_s: int,
    L_f: int,
    H_a: int,
    min_age: int,
    respect_valid: bool,
    gen: torch.Generator,
) -> dict[str, torch.Tensor]:
    bb, tt = pool.valid_starts(1, min_age, respect_valid=respect_valid)
    idx = torch.randint(0, len(bb), (batch,), generator=gen, device=pool.device)
    b, t0 = bb[idx], tt[idx]
    swin, smask = gather_causal_enc(pool.enc97, pool.starts, b, t0, L_s)
    fwin, fmask = gather_causal_enc(pool.enc97, pool.starts, b, t0, L_f)
    offs_a = torch.arange(-H_a + 1, 1, device=pool.device)
    tta = t0[:, None] + offs_a[None]
    s0b = pool.starts[b, t0][:, None]
    pad_mask = tta < s0b
    sensor_win = pool.actor72[b[:, None], torch.maximum(tta, s0b)]
    return {
        "state": pool.state_57[b, t0],
        "prev_action": pool.prev_action[b, t0],
        "command": pool.command[b, t0],
        "sensor_window": sensor_win,
        "pad_mask": pad_mask,
        "enc_history": swin,
        "enc_valid_mask": smask,
        "fast_enc_history": fwin,
        "fast_enc_valid_mask": fmask,
    }


def train_anchored_bptt(
    bundle,
    ref_bundle,
    rep,
    tmp_env,
    payload: dict[str, Any],
    hist_pool: ExperiencePool,
    new_pool: ExperiencePool,
    cfg: ContinualBPTTCfg,
) -> dict[str, Any]:
    """Short-budget deterministic Actor BPTT with historical old-regime action anchoring.

    Strictly freezes WM, Slow/Fast Encoders, LatentDynamics, AMP, and reference V3_init
    (actor_ref + slow_ref + fast_ref). New-regime imagination starts use ``new_pool.state_57``
    (strictly estimated 57D for REAL_EST arms; ZERO GT start-state leakage).
    """
    t_start = time.time()
    device = hist_pool.device
    cfg_d = payload["config"]
    eff_ctx = bundle.history_encoder.output_dim + bundle.fast_encoder.output_dim
    critic = build_q1_critic(
        rep_state_dim=rep.rep_state_dim, cmd_dim=3, phase_dim=0,
        context_dim=eff_ctx, hidden_dims=tuple(cfg_d["critic_hidden_dims"]),
    ).to(device)
    critic.load_state_dict(payload["critic"])

    wm_env = TaskWorldModelEnv(
        dynamics=bundle.dynamics,
        representation=rep,
        fk=tmp_env.fk,
        default_joint_pos=tmp_env.default_joint_pos,
        soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
        posture_weights=tmp_env.posture_weights,
        reward_cfg=bundle.env_cfg.reward,
        history_length=bundle.history_length,
        amp_module=bundle.amp_module,
        use_phase_clock_obs=False,
        actor_uses_context=True,
        latent_dynamics=bundle.latent_dynamics,
    )

    actor = bundle.actor.train()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    for mod in (bundle.dynamics, bundle.latent_dynamics, slow_enc, fast_enc, rep):
        mod.eval()
        mod.requires_grad_(False)
    if bundle.amp_module is not None:
        bundle.amp_module.discriminator.eval()
        bundle.amp_module.discriminator.requires_grad_(False)

    # Frozen reference policy + encoders for historical action anchoring
    actor_ref = ref_bundle.actor.eval()
    slow_ref = ref_bundle.history_encoder.eval()
    fast_ref = ref_bundle.fast_encoder.eval()
    for mod in (actor_ref, slow_ref, fast_ref):
        mod.requires_grad_(False)

    actor_params = list(actor.parameters())
    critic_params = list(critic.parameters())
    actor_opts = _build_q1_optimizers([actor], cfg.actor_lr, betas=(0.9, cfg.beta2), device=device)
    critic_opts = _build_q1_optimizers([critic], cfg.critic_lr, device=device)
    v_max = wm_env.max_step_reward / (1.0 - cfg.gamma)

    L_s = slow_enc.history_length
    L_f = fast_enc.history_length
    H_a = bundle.history_length
    b_new = int(round(cfg.bptt_batch * cfg.new_start_fraction))
    b_old = cfg.bptt_batch - b_new
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    logs = []

    for step in range(cfg.bptt_steps):
        # 1. Mixed imagination start batch (SIM_GT historical + new experience)
        parts = []
        if b_old > 0:
            parts.append(_sample_bptt_starts(hist_pool, b_old, L_s, L_f, H_a, 16, True, gen))
        if b_new > 0:
            parts.append(_sample_bptt_starts(new_pool, b_new, L_s, L_f, H_a, 16, True, gen))
        st_dict = {k: torch.cat([p[k] for p in parts], 0) for k in parts[0]}

        with torch.no_grad():
            eh = add_encoder_sensor_noise(st_dict["enc_history"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std)
            fh = add_encoder_sensor_noise(st_dict["fast_enc_history"], rep, fast_enc.cfg.torque_noise_std, fast_enc.cfg.imu_acc_noise_std)
            with torch.autocast("cuda", torch.bfloat16):
                z_s = slow_enc(eh, st_dict["enc_valid_mask"]).float().detach()
                z_f = fast_enc(fh, st_dict["fast_enc_valid_mask"]).float().detach()

        td_start = TensorDict(
            {
                "state": st_dict["state"],
                "prev_action": st_dict["prev_action"],
                "command": st_dict["command"],
                "sensor_window": st_dict["sensor_window"],
                "pad_mask": st_dict["pad_mask"],
                "z_slow": z_s,
                "z_fast": z_f,
                "sim_ctx": torch.cat([z_s, z_f], -1),
            },
            batch_size=[cfg.bptt_batch],
            device=device,
        )

        # 2. Differentiable 24-step BPTT rollout
        obs = wm_env.reset(td_start)
        ret = torch.zeros(obs.shape[0], device=device)
        survival = torch.ones_like(ret)
        rollout = []
        for t in range(cfg.bptt_horizon):
            with torch.autocast("cuda", torch.bfloat16):
                actions = actor(obs).float()
            next_obs, reward, term_prob, _, _ = wm_env.step(actions)
            rollout.append(
                TensorDict({"critic": obs["critic"], "reward": reward, "done": term_prob}, batch_size=reward.shape).detach()
            )
            ret = ret + (cfg.gamma ** t) * survival * reward
            survival = survival * (1.0 - term_prob)
            obs = next_obs

        critic.requires_grad_(False)
        last_val = critic(obs["critic"]).clamp(max=v_max).squeeze(-1)
        ret = ret + (cfg.gamma ** cfg.bptt_horizon) * last_val * survival
        loss_rl = (-ret).mean()

        # 3. Deterministic historical action anchoring on old-regime replay
        loss_anc = torch.zeros((), device=device)
        if cfg.anchor_weight > 0.0:
            anc = _sample_bptt_starts(hist_pool, cfg.anchor_batch, L_s, L_f, H_a, 16, True, gen)
            with torch.no_grad():
                sw_n = rep.add_proprio_noise(anc["sensor_window"])
                eh_n = add_encoder_sensor_noise(anc["enc_history"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std)
                fh_n = add_encoder_sensor_noise(anc["fast_enc_history"], rep, fast_enc.cfg.torque_noise_std, fast_enc.cfg.imu_acc_noise_std)
                with torch.autocast("cuda", torch.bfloat16):
                    zs_ref = slow_ref(eh_n, anc["enc_valid_mask"]).float()
                    zf_ref = fast_ref(fh_n, anc["fast_enc_valid_mask"]).float()
                    zs_cur = slow_enc(eh_n, anc["enc_valid_mask"]).float()
                    zf_cur = fast_enc(fh_n, anc["fast_enc_valid_mask"]).float()
                    td_ref = TensorDict(
                        {"history": sw_n, "command": anc["command"], "context": torch.cat([zs_ref, zf_ref], -1)},
                        batch_size=[cfg.anchor_batch], device=device,
                    )
                    a_ref = actor_ref(td_ref).float().detach()
            td_cur = TensorDict(
                {"history": sw_n, "command": anc["command"], "context": torch.cat([zs_cur, zf_cur], -1)},
                batch_size=[cfg.anchor_batch], device=device,
            )
            with torch.autocast("cuda", torch.bfloat16):
                a_cur = actor(td_cur).float()
            loss_anc = F.mse_loss(a_cur, a_ref)

        loss_actor = loss_rl + cfg.anchor_weight * loss_anc
        _optimize_step(actor_opts, loss_actor, actor_params, max_norm=cfg.grad_clip_norm, clip_value=cfg.grad_clip_value)

        # 4. Critic GAE update on detached rollout
        steps_td = torch.stack(rollout)
        with torch.no_grad():
            vals = critic(steps_td["critic"])
            last_v = critic(obs["critic"])
        returns = gae_returns(
            vals,
            last_v,
            steps_td["reward"].unsqueeze(-1),
            steps_td["done"].unsqueeze(-1),
            cfg.gamma,
            cfg.lam,
        ).clamp(max=v_max)
        flat_c = steps_td["critic"].reshape(-1, steps_td["critic"].shape[-1])
        flat_r = returns.reshape(-1, 1)
        critic.requires_grad_(True)
        n_c = flat_c.shape[0]
        mb = max(1, n_c // cfg.critic_minibatches)
        for _ in range(cfg.critic_epochs):
            perm = torch.randperm(n_c, device=device)
            for i in range(0, n_c, mb):
                ii = perm[i : i + mb]
                with torch.autocast("cuda", torch.bfloat16):
                    c_loss = 0.5 * (critic(flat_c[ii]).float() - flat_r[ii]).pow(2).mean()
                _optimize_step(critic_opts, c_loss, critic_params, max_norm=cfg.grad_clip_norm)

        if step in (0, cfg.bptt_steps - 1):
            logs.append({
                "step": step,
                "img_return": round(float(ret.detach().mean()), 3),
                "anchor_mse": round(float(loss_anc.detach()), 5),
                "survival_end": round(float(survival.detach().mean()), 3),
            })

    return {"bptt_time_s": round(time.time() - t_start, 2), "bptt_log": logs}
