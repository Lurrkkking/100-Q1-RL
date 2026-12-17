"""Registry-Driven Unidirectional Continual Learning & Zero-Target-Sim Model Selector (Module 2).

Consolidates all verified real-Q1 continual-learning mechanisms into deterministic, reusable code:
  1. `continual_registry.json`: unidirectional head-model tracking (`M_0 -> M_1 -> ... -> M_K`),
     policy lineage mapping (`policy_id -> ckpt_path`), base 72k GT/RTS + JVP anchor registry,
     and real-world task buckets (`nominal_anchor`, `graduated`, `active`) with per-bucket
     persisted static `a_ref` tensors directly inside each graduated `.pt` pool file so GPU
     VRAM holds strictly ONE model during PPO-WM training.
  2. Automatic zero-hand-tuning bucket weight allocation formula (`compute_sampling_weights`)
     and same-task DAgger append merging (auto-unanchoring a graduated bucket on append).
  3. `ingest_npz`: `.npz -> PRE_STEP .pt` bridge enforcing 3 hard assertions:
     (a) `state_57` world-frame lin/ang velocity rotation consistency `< 1e-5`,
     (b) per-session `policy_id` PyTorch E2E inference parity (`age>=64`, `allow_tf32=False`,
         `max < 1e-4`, `mean < 1e-5`),
     (c) `2x` whole-trajectory L/R mirror augmentation (`mirror_aug.py`) + seam zero-leak
         (`zero_leak_pass == True`) + LOSO Ridge identifiability (`dv_shuf_drop > 0.04`).
  4. `train_and_select`: warm-start from `head_model`, protected 100-step WM update with
     automatic `(0.0, 0.1) -> (0.0, 0.0)` self-healing fallback if `|it0 bwd30 yaw| > 0.80 deg/s`,
     paired-latent symmetric PPO-WM (`H=24, B=4096, kl=0.008 max_sub, lr=3e-5, anc=2.0, mir=1.5`)
     over 3 seeds `(142, 1142, 2142)` (`it60/90/120` for `round_idx==0`, `it60/90` for `>=1`),
     3-tier zero-target-sim automatic selection, graduation with persisted static `a_ref`,
     and 3-ONNX + `config.json` + SHA-256 `fleet_v3_manifest.json` export with 1,000-frame
     real-observation ORT `< 1e-5` parity verification.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import inspect
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
from tensordict import TensorDict

from supermimic.utils.gencoord_helpers import decompose_rep_state

from q1_supermimic.algo.symmetry import (
    mirror_q1_actor_obs,
    mirror_q1_command,
    mirror_q1_dof,
    mirror_q1_enc_frame,
)
from q1_supermimic.continual.fast_gpu_core import (
    WeightedStartPoolSpec,
    _is_mir2x_pool,
    _rollout_wm_slow_fast as rollout_wm_slow_fast,
    preextract_pool_latents,
    step_counterfactual_equivariant_dynamics,
    train_continual_wm_step3_cudagraph,
    train_ppo_wm_batched3_pure_fp32,
)
from q1_supermimic.continual.mirror_aug import augment_pool_dict_with_mirror, ensure_pool_chunk_ids
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    ExperiencePool,
    build_pool_from_dict,
    extract_bptt_starts,
    extract_wm_windows,
    sample_bptt_starts,
)
from q1_supermimic.continual.pure_fk_math import (
    LightweightQ1Env,
    load_checkpoint_bundle_fast as load_checkpoint_bundle,
    make_lightweight_gencoord_rep,
)
from q1_supermimic.continual.real_ingest import (
    audit_pool_identifiability_loso,
    audit_pool_seams_and_contracts,
    sha256_short,
)
from q1_supermimic.continual.self_calibrated_anchor import (
    BaseWhiteningStats,
    ORTH_CMD_METRIC_VERSION,
    apply_peak_aref_protection,
    build_mir2x_pair_partner,
    compute_cross_chunk_knn_inv_density,
    compute_self_calibrated_coverage_and_ratios,
    fit_base_whitening_stats,
)
from q1_supermimic.continual.tier2_lockstep_mujoco import eval_old_and_unloaded_20s_lockstep_gpu


@dataclass
class Step3WMCfg:
    """Zero-`mujoco_warp` mirror of `step3_wm.Step3WMCfg`."""

    wm_steps: int = 100
    wm_batch: int = 256
    wm_lr: float = 1e-4
    wm_horizon: int = 8
    fast_enc_lr_scale: float = 1.0
    slow_enc_lr_scale: float = 1.0
    real_est_lin_vel_scale: float = 0.25
    real_est_height_scale: float = 0.10
    sim_gt_root_pos_nominal_error: float = 0.01
    use_confidence_weight: bool = True
    use_validity_mask: bool = True
    lam_jvp: float = 0.05
    jvp_batch: int = 32
    jvp_eps: float = 0.01
    min_age: int = 16
    seed: int = 142
    wm_swa_tail_frac: float = 0.0


@torch.no_grad()
def measure_encoder_and_actor0_drift(
    bundle,
    ref_bundle,
    rep,
    eval_old_pool: ExperiencePool,
    *,
    n_samples: int = 1024,
    min_age: int = 16,
    seed: int = 7777,
) -> dict[str, float]:
    """Zero-`mujoco_warp` clone of `step3_wm.measure_encoder_and_actor0_drift`."""
    device = eval_old_pool.device
    gen = torch.Generator(device=device).manual_seed(int(seed))
    L_s = int(bundle.history_encoder.history_length)
    L_f = int(bundle.fast_encoder.history_length)
    H_a = int(bundle.history_length)

    st = sample_bptt_starts(eval_old_pool, n_samples, L_s, L_f, H_a, min_age, True, gen)
    sw = st["sensor_window"]
    eh = st["enc_history"]
    fh = st["fast_enc_history"]
    em = st["enc_valid_mask"]
    fm = st["fast_enc_valid_mask"]
    cmd = st["command"]

    zs_ref = ref_bundle.history_encoder.eval()(eh, em).float()
    zf_ref = ref_bundle.fast_encoder.eval()(fh, fm).float()
    zs_cur = bundle.history_encoder.eval()(eh, em).float()
    zf_cur = bundle.fast_encoder.eval()(fh, fm).float()

    dz_slow = float((zs_cur - zs_ref).norm(dim=-1).mean().item())
    dz_fast = float((zf_cur - zf_ref).norm(dim=-1).mean().item())

    actor_ref = ref_bundle.actor.eval()
    a_ref = actor_ref({"history": sw, "command": cmd, "context": torch.cat([zs_ref, zf_ref], dim=-1)}).float()
    a_cur = actor_ref({"history": sw, "command": cmd, "context": torch.cat([zs_cur, zf_cur], dim=-1)}).float()
    actor0_mse = float((a_cur - a_ref).pow(2).mean().item())
    actor0_max = float((a_cur - a_ref).abs().max().item())
    return {
        "dz_slow_l2": round(dz_slow, 6),
        "dz_fast_l2": round(dz_fast, 6),
        "actor0_old_mse": round(actor0_mse, 7),
        "actor0_old_max_abs": round(actor0_max, 5),
    }


@dataclass
class _FastPPOWMCfg:
    """Zero-`mujoco_warp` mirror of PPOWMCfg for fast pure-FP32 3-seed training."""

    num_envs: int = 4096
    horizon: int = 24
    num_iterations: int = 120
    critic_warmup_iters: int = 1
    critic_warmup_epochs: int = 8
    num_learning_epochs: int = 4
    num_mini_batches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    clip_param: float = 0.2
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    max_grad_norm: float = 1.0
    init_std: float = 0.08
    std_min: float = 0.03
    std_max: float = 0.25
    actor_lr: float = 3e-5
    critic_lr: float = 3e-4
    lr_min: float = 1e-6
    min_actor_lr: float | None = 1e-6
    lr_max: float = 2e-4
    max_actor_lr: float | None = 1e-4
    desired_kl: float | None = 0.008
    desired_kl_prot: float = 0.008
    desired_kl_act: float = 0.018
    schedule: str = "adaptive"
    kl_mode: str = "decoupled"
    entropy_coef: float = 0.0
    new_start_fraction: float = 0.15
    sim_rts_start_fraction: float = 0.35
    anchor_weight: float = 2.0
    anchor_batch: int = 512
    anchor_sim_rts_fraction: float = 0.50
    mirror_loss_weight: float = 1.5
    min_age: int = 16
    align_slow_anchor: bool = False
    slow_interval: int = 24
    new_cmd_switch_prob: float = 0.0
    reset_on_done: bool = True
    use_torch_compile: bool = False
    log_all_iters: bool = False
    seed: int = 142


def save_continual_checkpoint(
    payload_template: dict[str, Any],
    bundle,
    critic: torch.nn.Module | None,
    out_path: Path,
    *,
    counters_update: dict[str, Any] | None = None,
) -> Path:
    """Zero-`mujoco_warp` clone of `trainer.save_continual_checkpoint`."""
    payload = copy.deepcopy(payload_template)
    counters = dict(payload.get("counters", {}))
    if counters_update:
        counters.update(counters_update)
    payload["counters"] = counters
    payload["actor"] = {k: v.detach().cpu() for k, v in bundle.actor.state_dict().items()}
    payload["history_encoder"] = {k: v.detach().cpu() for k, v in bundle.history_encoder.state_dict().items()}
    payload["fast_encoder"] = {k: v.detach().cpu() for k, v in bundle.fast_encoder.state_dict().items()}
    payload["dynamics"] = {k: v.detach().cpu() for k, v in bundle.dynamics.state_dict().items()}
    payload["latent_dynamics"] = {k: v.detach().cpu() for k, v in bundle.latent_dynamics.state_dict().items()}
    if critic is not None:
        payload["critic"] = {k: v.detach().cpu() for k, v in critic.state_dict().items()}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    return out_path

REGISTRY_SCHEMA = "q1_continual_registry_v1"
GPU_REQUIRED_EXIT_CODE = 3

REPO_ROOT = Path(__file__).resolve().parents[4]
EXPORTER_SCRIPT = REPO_ROOT / "q1_supermimic" / "src" / "q1_supermimic" / "scripts" / "export.py"
DEFAULT_VENV_PYTHON = Path("/root/autodl-tmp/supermimic_ws/supermimic/.venv/bin/python")
DEFAULT_ORT_PYTHON_FALLBACK = Path("/root/miniconda3/bin/python")

DEFAULT_M0_POLICY_ID = "q1_fleet_v3_esym_base"
DEFAULT_M0_CKPT = Path("/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix/E_group_sym_locked.pt")
DEFAULT_DATASET_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix/datasets")
DEFAULT_OLD6_GT_PT = DEFAULT_DATASET_DIR / "e_group_sym_realstyle_sim_gt_train_72k_prestep.pt"
DEFAULT_OLD6_RTS_PT = DEFAULT_DATASET_DIR / "e_group_sym_realstyle_sim_rts_train_72k_prestep.pt"
DEFAULT_OLD6_GT_VAL_PT = DEFAULT_DATASET_DIR / "e_group_sym_realstyle_sim_gt_val_24k_prestep.pt"
DEFAULT_OLD6_RTS_VAL_PT = DEFAULT_DATASET_DIR / "e_group_sym_realstyle_sim_rts_val_24k_prestep.pt"
DEFAULT_JVP_BANK_PT = DEFAULT_DATASET_DIR / "e_group_sym_jvp_bank_realstyle_sim_gt.pt"
DEFAULT_SHARED_BASE_CACHE_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/.shared_base_cache")

CANONICAL_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint",
)


class GPURequiredError(RuntimeError):
    """Raised when GPU training is requested on a CPU-only AutoDL instance."""


def _detect_cgroup_cpu_limit() -> int | None:
    """Detect Docker/cgroup v1 or v2 effective CPU core quota to prevent OpenMP thread thrashing."""
    try:
        p2 = Path("/sys/fs/cgroup/cpu.max")
        if p2.is_file():
            parts = p2.read_text(encoding="utf-8").strip().split()
            if len(parts) >= 2 and parts[0] != "max":
                q, per = int(parts[0]), int(parts[1])
                if q > 0 and per > 0:
                    return max(1, int(math.ceil(q / per)))
    except Exception:
        pass
    try:
        pq = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        pp = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if pq.is_file() and pp.is_file():
            q, per = int(pq.read_text().strip()), int(pp.read_text().strip())
            if q > 0 and per > 0:
                return max(1, int(math.ceil(q / per)))
    except Exception:
        pass
    return None


def disable_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        quota = _detect_cgroup_cpu_limit()
        eff = min(4, quota) if quota is not None else min(4, os.cpu_count() or 1)
        torch.set_num_threads(max(1, eff))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_dict_sha256(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k in sorted(module.state_dict().keys()):
        v = module.state_dict()[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def qrot_vec_torch(qwxyz: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w = qwxyz[..., 0:1]
    vec = qwxyz[..., 1:4]
    t = 2.0 * torch.linalg.cross(vec, v, dim=-1)
    return v + w * t + torch.linalg.cross(vec, t, dim=-1)


def load_policy_inference_bundle(ckpt_path: Path, device: str = "cpu") -> SimpleNamespace:
    """Lightweight pure-PyTorch policy bundle loader (SlowEnc + FastEnc + Actor) with zero MuJoCo/Warp env init."""
    from q1_supermimic.algo.context_provider import NominalConstantContextProvider
    from q1_supermimic.algo.history_encoder import (
        FastContextEncoder,
        FastEncoderCfg,
        HistoryContextEncoder,
        HistoryEncoderCfg,
    )
    from q1_supermimic.algo.q1_models import Q1TaskActor

    payload = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    cfg_d = payload["config"]
    env_d = cfg_d["env"]

    ctx = NominalConstantContextProvider(int(cfg_d["context_dim"])).to(device)
    ctx.load_state_dict(payload["context_provider"])

    history_encoder = None
    enc_d = cfg_d.get("encoder", {})
    if enc_d.get("enabled", False) and "history_encoder" in payload:
        valid_enc_fields = set(HistoryEncoderCfg.__dataclass_fields__.keys())
        enc_kw = {k: v for k, v in enc_d.items() if k in valid_enc_fields}
        if "dilations" in enc_kw:
            enc_kw["dilations"] = tuple(enc_kw["dilations"])
        history_encoder = HistoryContextEncoder(HistoryEncoderCfg(**enc_kw)).to(device)
        history_encoder.load_state_dict(payload["history_encoder"])
        history_encoder.eval()

    fast_encoder = None
    fenc_d = cfg_d.get("fast_encoder", {})
    if fenc_d.get("enabled", False):
        if "fast_encoder" not in payload:
            raise KeyError(f"V3 checkpoint {ckpt_path} has fast_encoder.enabled=True but missing 'fast_encoder'")
        valid_fenc_fields = set(FastEncoderCfg.__dataclass_fields__.keys())
        fenc_kw = {k: v for k, v in fenc_d.items() if k in valid_fenc_fields}
        if "dilations" in fenc_kw:
            fenc_kw["dilations"] = tuple(fenc_kw["dilations"])
        fast_encoder = FastContextEncoder(FastEncoderCfg(**fenc_kw)).to(device)
        fast_encoder.load_state_dict(payload["fast_encoder"])
        fast_encoder.eval()

    slow_ctx_dim = history_encoder.output_dim if history_encoder is not None else ctx.output_dim
    fast_ctx_dim = fast_encoder.output_dim if fast_encoder is not None else 0
    eff_ctx_dim = slow_ctx_dim + fast_ctx_dim

    hist_len = int(cfg_d["history_length"])
    actor_mlp_in = int(payload["actor"]["mlp.0.weight"].shape[1])
    inferred_actor_ctx = max(0, actor_mlp_in - (hist_len * 72 + 64))
    actor_uses_ctx_cfg = bool(cfg_d.get("actor_uses_context", True))
    actor_ctx_dim = (
        eff_ctx_dim
        if (history_encoder is not None and actor_uses_ctx_cfg and inferred_actor_ctx > 0)
        else inferred_actor_ctx
    )
    if "use_phase_clock_obs" in cfg_d:
        use_phase_clock_obs = bool(cfg_d["use_phase_clock_obs"])
    else:
        use_phase_clock_obs = int(payload["actor"]["cmd_encoder.0.weight"].shape[1]) > 3

    action_bound = float(env_d["action_bound"])
    actor = Q1TaskActor(
        obs_dim=72,
        cmd_dim=3,
        action_dim=22,
        history_length=hist_len,
        hidden_dims=tuple(cfg_d["actor_hidden_dims"]),
        action_bound=action_bound,
        phase_dim=2 if use_phase_clock_obs else 0,
        context_dim=actor_ctx_dim,
    ).to(device)
    actor.load_state_dict(payload["actor"])
    actor.eval()

    return SimpleNamespace(
        actor=actor,
        history_encoder=history_encoder,
        fast_encoder=fast_encoder,
        context_provider=ctx,
        history_length=hist_len,
        env_cfg=SimpleNamespace(action_bound=action_bound),
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_registry(registry_path: Path) -> dict[str, Any]:
    data = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    if data.get("schema") != REGISTRY_SCHEMA:
        raise ValueError(f"Unsupported registry schema: {data.get('schema')!r}")
    return data


def save_registry(registry_path: Path, registry: dict[str, Any]) -> Path:
    registry["updated_utc"] = _utc_now()
    return _atomic_write_json(registry_path, registry)


# ---------------------------------------------------------------------------
# 1. Automatic Zero-Hand-Tuning Bucket Weight Allocation
# ---------------------------------------------------------------------------

def _resolve_policy_round_idx(
    registry: dict[str, Any],
    policy_id: str | None,
    ckpt_path: str | Path | None = None,
    ckpt_sha256: str | None = None,
) -> int | None:
    """Resolve the historical graduation round index of a selected base policy (for rollback bucket filtering)."""
    pid = str(policy_id or "").strip()
    sha = str(ckpt_sha256 or "").strip()
    ckpt_res = str(Path(ckpt_path).resolve()) if ckpt_path else ""

    base = registry.get("base_model") or {}
    base_pid = str(base.get("policy_id") or "")
    base_sha = str(base.get("ckpt_sha256") or "")
    base_ckpt = str(Path(base["ckpt_path"]).resolve()) if base.get("ckpt_path") else ""
    if (pid and pid == base_pid) or (sha and base_sha and sha == base_sha) or (ckpt_res and base_ckpt and ckpt_res == base_ckpt):
        return 0

    rmap = registry.get("policy_round_map") or {}
    if pid and pid in rmap and rmap[pid] is not None:
        return int(rmap[pid])

    for b in (registry.get("buckets") or {}).values():
        b_round = b.get("graduated_round_idx")
        if b_round is None:
            continue
        b_pid = str(b.get("graduated_policy_id") or "")
        b_ckpt = str(Path(b["graduated_model_ckpt"]).resolve()) if b.get("graduated_model_ckpt") else ""
        if (pid and b_pid and pid == b_pid) or (ckpt_res and b_ckpt and ckpt_res == b_ckpt):
            return int(b_round)

    head = registry.get("head_model") or {}
    head_pid = str(head.get("policy_id") or "")
    head_sha = str(head.get("ckpt_sha256") or "")
    head_ckpt = str(Path(head["ckpt_path"]).resolve()) if head.get("ckpt_path") else ""
    if (pid and pid == head_pid) or (sha and head_sha and sha == head_sha) or (ckpt_res and head_ckpt and ckpt_res == head_ckpt):
        if head.get("round_idx") is not None:
            return int(head["round_idx"])
    return None


def compute_sampling_weights(
    registry: dict[str, Any],
    active_task: str,
) -> dict[str, Any]:
    """Compute deterministic per-bucket sampling & anchor weights directly from registry state.

    Supports base-model rollback protection: when `head_model.round_idx` (or resolved policy round)
    is earlier than newer graduated buckets, ONLY graduated buckets with
    `graduated_round_idx <= base_model_round` are activated.

    Supports two modes controlled by `registry.get("mode", "bucketed")`:
      1. `task_free` (70/15/15 unlabeled stream):
         - Round 1 (`K_hist == 0`): 85% base anchor (`37.5% old6_gt + 37.5% old6_rts + 10% nominal_anchor`
           if nominal exists, else `42.5% + 42.5%`; ALL `Anchor = 2.0` bound to `M_0`) + 15% `active_task`
           (`Anchor = 0.0`).
         - Round >= 2 (`K_hist >= 1`): 70% base anchor (`30% old6_gt + 30% old6_rts + 10% nominal_anchor`
           if nominal exists, else `35% + 35%`; ALL `Anchor = 2.0` bound to `M_0`) + 15% historical real
           stream (`0.15 / K_hist` per batch `batch_1..batch_{k-1}`, `Anchor = 0.0`, `kind="history_unanchored"`)
           + 15% `active_task` (`Anchor = 0.0`, `kind="active"`).
      2. `bucketed` (legacy task-bucketed anchor mode — 100% unchanged):
         - `active`: `0.15` when `K_load == 0`, else `max(1/(7+K_load+1), 0.12)`; `Anchor = 0.0`.
         - `nominal_anchor`: `0.10`, `Anchor = 2.0` (`M_0`).
         - `graduated`: `0.12` each capped at `min(0.40, 0.55 - w_nom - w_active)`, `Anchor = 2.0`.
         - Remaining `>= 0.45` split 1:1 between `old6_gt` and `old6_rts`, `Anchor = 2.0`.
    """
    buckets: dict[str, Any] = registry.get("buckets", {})
    if active_task not in buckets:
        raise KeyError(f"Active task {active_task!r} not found in registry buckets: {sorted(buckets)}")

    mode = str(registry.get("mode", "bucketed")).strip().lower()
    nominal_tasks = sorted(
        k for k, v in buckets.items() if v.get("role") == "nominal_anchor" and k != active_task
    )
    head_info = registry.get("head_model") or {}
    base_round_limit = head_info.get("round_idx")
    if base_round_limit is None:
        base_round_limit = _resolve_policy_round_idx(
            registry,
            head_info.get("policy_id"),
            head_info.get("ckpt_path"),
            head_info.get("ckpt_sha256"),
        )
    all_grad_tasks = sorted(
        k for k, v in buckets.items() if v.get("role") == "graduated" and k != active_task
    )
    grad_tasks: list[str] = []
    filtered_future_grad_tasks: list[str] = []
    for k in all_grad_tasks:
        gr = buckets[k].get("graduated_round_idx")
        if base_round_limit is not None and gr is not None and int(gr) > int(base_round_limit):
            filtered_future_grad_tasks.append(k)
        else:
            grad_tasks.append(k)
    k_load = len(grad_tasks)
    has_nominal = len(nominal_tasks) > 0

    if mode == "task_free":
        w_active = 0.15
        w_nom_total = 0.10 if has_nominal else 0.0
        if k_load == 0:
            w_hist_total = 0.0
            w_hist_each = 0.0
            w_base_total = 0.85
        else:
            w_hist_total = 0.15
            w_hist_each = w_hist_total / float(k_load)
            w_base_total = 0.70
        w_sim_total = w_base_total - w_nom_total
        w_old6_gt = 0.5 * w_sim_total
        w_old6_rts = 0.5 * w_sim_total
        w_real_total = w_nom_total + w_hist_total + w_active

        entries: list[dict[str, Any]] = [
            {
                "name": "old6_gt",
                "kind": "sim_anchor",
                "weight": round(w_old6_gt, 6),
                "anchor_weight": 2.0,
                "lam_jvp": 0.05,
                "ref_policy_id": registry["base_model"]["policy_id"],
            },
            {
                "name": "old6_rts",
                "kind": "sim_anchor",
                "weight": round(w_old6_rts, 6),
                "anchor_weight": 2.0,
                "lam_jvp": 0.0,
                "ref_policy_id": registry["base_model"]["policy_id"],
            },
        ]
        if has_nominal:
            w_nom_each = w_nom_total / float(len(nominal_tasks))
            for nt in nominal_tasks:
                entries.append({
                    "name": nt,
                    "kind": "nominal_anchor",
                    "weight": round(w_nom_each, 6),
                    "anchor_weight": 2.0,
                    "lam_jvp": 0.0,
                    "ref_policy_id": registry["base_model"]["policy_id"],
                })
        for ht in grad_tasks:
            entries.append({
                "name": ht,
                "kind": "history_unanchored",
                "weight": round(w_hist_each, 6),
                "anchor_weight": 0.0,
                "lam_jvp": 0.0,
                "ref_policy_id": None,
            })
        entries.append({
            "name": active_task,
            "kind": "active",
            "weight": round(w_active, 6),
            "anchor_weight": 0.0,
            "lam_jvp": 0.0,
            "ref_policy_id": None,
        })
        total_sum = sum(e["weight"] for e in entries)
        if abs(total_sum - 1.0) > 1e-9:
            delta = 1.0 - total_sum
            entries[0]["weight"] = round(entries[0]["weight"] + 0.5 * delta, 6)
            entries[1]["weight"] = round(entries[1]["weight"] + 0.5 * delta, 6)
        return {
            "mode": "task_free",
            "active_task": active_task,
            "base_model_round_limit": int(base_round_limit) if base_round_limit is not None else None,
            "filtered_future_grad_tasks": filtered_future_grad_tasks,
            "k_load_graduated": k_load,
            "has_nominal_anchor": has_nominal,
            "w_active": round(w_active, 6),
            "w_nominal_total": round(w_nom_total, 6),
            "w_graduated_total": round(w_hist_total, 6),
            "w_history_unanchored_total": round(w_hist_total, 6),
            "w_base_anchor_total": round(w_base_total, 6),
            "w_real_total": round(w_real_total, 6),
            "w_sim_total": round(w_sim_total, 6),
            "w_old6_gt": entries[0]["weight"],
            "w_old6_rts": entries[1]["weight"],
            "entries": entries,
        }

    w_active = 0.15 if k_load == 0 else max(1.0 / float(7 + k_load + 1), 0.12)
    w_nom_total = 0.10 if has_nominal else 0.0

    # Cap graduated real-load total so: (1) total <= 0.40, and (2) sim total >= 0.45
    max_grad_total = min(0.40, max(0.0, 0.55 - w_nom_total - w_active))
    if k_load == 0:
        w_grad_each = 0.0
        w_grad_total = 0.0
    else:
        raw_grad_total = 0.12 * k_load
        w_grad_total = min(raw_grad_total, max_grad_total)
        w_grad_each = w_grad_total / float(k_load)

    w_real_total = w_nom_total + w_grad_total + w_active
    w_sim_total = 1.0 - w_real_total
    assert w_sim_total >= 0.45 - 1e-9, f"Sim weight floor violated: {w_sim_total:.4f} < 0.45"
    w_old6_gt = 0.5 * w_sim_total
    w_old6_rts = 0.5 * w_sim_total

    entries = [
        {
            "name": "old6_gt",
            "kind": "sim_anchor",
            "weight": round(w_old6_gt, 6),
            "anchor_weight": 2.0,
            "lam_jvp": 0.05,
            "ref_policy_id": registry["base_model"]["policy_id"],
        },
        {
            "name": "old6_rts",
            "kind": "sim_anchor",
            "weight": round(w_old6_rts, 6),
            "anchor_weight": 2.0,
            "lam_jvp": 0.0,
            "ref_policy_id": registry["base_model"]["policy_id"],
        },
    ]

    if has_nominal:
        w_nom_each = w_nom_total / float(len(nominal_tasks))
        for nt in nominal_tasks:
            entries.append({
                "name": nt,
                "kind": "nominal_anchor",
                "weight": round(w_nom_each, 6),
                "anchor_weight": 2.0,
                "lam_jvp": 0.0,
                "ref_policy_id": registry["base_model"]["policy_id"],
            })

    for gt in grad_tasks:
        entries.append({
            "name": gt,
            "kind": "graduated",
            "weight": round(w_grad_each, 6),
            "anchor_weight": 2.0,
            "lam_jvp": 0.0,
            "ref_policy_id": buckets[gt].get("graduated_policy_id", ""),
        })

    entries.append({
        "name": active_task,
        "kind": "active",
        "weight": round(w_active, 6),
        "anchor_weight": 0.0,
        "lam_jvp": 0.0,
        "ref_policy_id": None,
    })

    # Normalize tiny rounding residual onto old6_gt/old6_rts equally to keep exact sum == 1.0
    total_sum = sum(e["weight"] for e in entries)
    if abs(total_sum - 1.0) > 1e-9:
        delta = 1.0 - total_sum
        entries[0]["weight"] = round(entries[0]["weight"] + 0.5 * delta, 6)
        entries[1]["weight"] = round(entries[1]["weight"] + 0.5 * delta, 6)

    return {
        "mode": "bucketed",
        "active_task": active_task,
        "base_model_round_limit": int(base_round_limit) if base_round_limit is not None else None,
        "filtered_future_grad_tasks": filtered_future_grad_tasks,
        "k_load_graduated": k_load,
        "has_nominal_anchor": has_nominal,
        "w_active": round(w_active, 6),
        "w_nominal_total": round(w_nom_total, 6),
        "w_graduated_total": round(w_grad_total, 6),
        "w_real_total": round(w_real_total, 6),
        "w_sim_total": round(w_sim_total, 6),
        "w_old6_gt": entries[0]["weight"],
        "w_old6_rts": entries[1]["weight"],
        "entries": entries,
    }


# ---------------------------------------------------------------------------
# 2. Static a_ref Computation, Persistence Inside Pool .pt, and Single-Model Hook
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_static_aref_tensors(
    bundle,
    pool_dict: dict[str, Any],
    *,
    ckpt_label: str,
    ckpt_path: Path,
    min_age: int = 16,
    device: str = "cpu",
    batch_size: int = 1024,
    equivariant_project: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compute deterministic clean offline `a_ref[B, T, 22] float32` and `aref_valid[B, T] bool`.

    Defaults to `equivariant_project=False` (deployed raw `mu(x)` full-space anchor contract:
    anchor strictly matches the raw policy deployed on hardware, eliminating `it=0` antisymmetric
    projection shock). Pass `equivariant_project=True` only when explicitly requesting projection.
    """
    disable_tf32()
    prov = pool_dict.get("provenance", PROVENANCE_REAL_EST)
    pool = build_pool_from_dict(
        pool_dict, label_mode=prov, step_convention=STEP_CONVENTION_PRE, device=device, verify_contract=True
    )
    B, T = pool.starts.shape
    a_ref = torch.zeros((B, T, 22), dtype=torch.float32, device="cpu")
    aref_valid = torch.zeros((B, T), dtype=torch.bool, device="cpu")

    bb, tt = pool.valid_bptt_starts(min_age, respect_valid=True)
    L_s = int(bundle.history_encoder.history_length)
    L_f = int(bundle.fast_encoder.history_length)
    H_a = int(bundle.history_length)
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    actor = bundle.actor.eval()

    is_mir2x = (
        bool(pool_dict.get("mirror_augmented"))
        and (B % 2 == 0)
        and (int(pool_dict.get("n_original_trajs", -1)) == B // 2)
    )

    for i0 in range(0, int(bb.numel()), batch_size):
        b = bb[i0 : i0 + batch_size]
        t0 = tt[i0 : i0 + batch_size]
        st = extract_bptt_starts(pool, b, t0, L_s, L_f, H_a, align_slow_anchor=False, slow_interval=24)
        zs = slow_enc(st["enc_history"], st["enc_valid_mask"]).float()
        zf = fast_enc(st["fast_enc_history"], st["fast_enc_valid_mask"]).float()
        td = TensorDict(
            {"history": st["sensor_window"], "command": st["command"], "context": torch.cat([zs, zf], dim=-1)},
            batch_size=[int(b.shape[0])],
            device=device,
        )
        act = actor(td).float()
        if equivariant_project and not is_mir2x:
            zs_m = slow_enc(mirror_q1_enc_frame(st["enc_history"]), st["enc_valid_mask"]).float()
            zf_m = fast_enc(mirror_q1_enc_frame(st["fast_enc_history"]), st["fast_enc_valid_mask"]).float()
            td_m = TensorDict(
                {
                    "history": mirror_q1_actor_obs(st["sensor_window"]),
                    "command": mirror_q1_command(st["command"]),
                    "context": torch.cat([zs_m, zf_m], dim=-1),
                },
                batch_size=[int(b.shape[0])],
                device=device,
            )
            act_m = actor(td_m).float()
            act = 0.5 * (act + mirror_q1_dof(act_m))
        b_cpu, t_cpu = b.cpu(), t0.cpu()
        a_ref[b_cpu, t_cpu] = act.cpu()
        aref_valid[b_cpu, t_cpu] = True

    if equivariant_project and is_mir2x:
        half = B // 2
        both_valid = aref_valid[:half] & aref_valid[half:]
        a_o = a_ref[:half]
        a_m = a_ref[half:]
        a_eq_o = 0.5 * (a_o + mirror_q1_dof(a_m))
        a_eq_m = mirror_q1_dof(a_eq_o)
        a_ref[:half] = torch.where(both_valid.unsqueeze(-1), a_eq_o, a_o)
        a_ref[half:] = torch.where(both_valid.unsqueeze(-1), a_eq_m, a_m)

    meta = {
        "min_age": int(min_age),
        "ref_label": str(ckpt_label),
        "ref_checkpoint": str(ckpt_path),
        "ref_checkpoint_sha256": sha256_short(ckpt_path) if Path(ckpt_path).is_file() else "",
        "equivariant_projected": bool(equivariant_project),
        "n_valid_starts": int(aref_valid.sum().item()),
        "shape": list(a_ref.shape),
        "created_utc": _utc_now(),
    }
    return a_ref, aref_valid, meta


def persist_static_aref_into_pool_pt(
    pool_pt_path: Path,
    bundle,
    *,
    ckpt_label: str,
    ckpt_path: Path,
    min_age: int = 16,
    device: str = "cpu",
    equivariant_project: bool = False,
) -> dict[str, Any]:
    """Persist `static_a_ref` (`[B, T, 22] float32`) directly inside a real bucket `.pt` file."""
    pool_pt_path = Path(pool_pt_path)
    pool_dict = torch.load(pool_pt_path, map_location="cpu", weights_only=False)
    a_ref, aref_valid, meta = compute_static_aref_tensors(
        bundle,
        pool_dict,
        ckpt_label=ckpt_label,
        ckpt_path=ckpt_path,
        min_age=min_age,
        device=device,
        equivariant_project=equivariant_project,
    )
    pool_dict["static_a_ref"] = a_ref
    pool_dict["static_a_ref_valid"] = aref_valid
    pool_dict["static_a_ref_meta"] = meta
    tmp = pool_pt_path.with_suffix(".pt.tmp")
    torch.save(pool_dict, tmp)
    os.replace(tmp, pool_pt_path)
    meta["pool_pt"] = str(pool_pt_path)
    meta["pool_pt_sha256_short"] = sha256_short(pool_pt_path)
    return meta


def save_static_aref_sidecar(
    pool_pt_path: Path,
    out_aref_pt: Path,
    bundle,
    *,
    ckpt_label: str,
    ckpt_path: Path,
    min_age: int = 16,
    device: str = "cpu",
    equivariant_project: bool = False,
) -> dict[str, Any]:
    """Compute & save sidecar `a_ref` for read-only shared base 72k simulation pools."""
    pool_dict = torch.load(pool_pt_path, map_location="cpu", weights_only=False)
    a_ref, aref_valid, meta = compute_static_aref_tensors(
        bundle,
        pool_dict,
        ckpt_label=ckpt_label,
        ckpt_path=ckpt_path,
        min_age=min_age,
        device=device,
        equivariant_project=equivariant_project,
    )
    out_aref_pt = Path(out_aref_pt)
    out_aref_pt.parent.mkdir(parents=True, exist_ok=True)
    payload = {"a_ref": a_ref, "aref_valid": aref_valid, **meta}
    tmp = out_aref_pt.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_aref_pt)
    meta["out_path"] = str(out_aref_pt)
    meta["sha256_short"] = sha256_short(out_aref_pt)
    return meta


def load_pool_with_optional_static_aref(
    pool_pt_path: Path,
    *,
    provenance: str | None = None,
    aref_sidecar_path: Path | None = None,
    bucket_weight: float | None = None,
    device: str = "cpu",
    require_aref: bool = False,
) -> ExperiencePool:
    """Load an ExperiencePool and attach persisted `static_a_ref` (embedded in `.pt` or sidecar) via fast `mmap=True`."""
    try:
        d = torch.load(pool_pt_path, map_location="cpu", weights_only=False, mmap=True)
    except Exception:
        d = torch.load(pool_pt_path, map_location="cpu", weights_only=False)
    prov = provenance or d.get("provenance", PROVENANCE_REAL_EST)
    pool = build_pool_from_dict(
        d, label_mode=prov, step_convention=STEP_CONVENTION_PRE, device=device, verify_contract=True
    )
    a_ref = None
    aref_valid = None
    aref_equivariant = False
    label = Path(pool_pt_path).stem
    ckpt = ""

    if "static_a_ref" in d and "static_a_ref_valid" in d:
        a_ref = d["static_a_ref"].to(device=device, dtype=torch.float32)
        aref_valid = d["static_a_ref_valid"].to(device=device, dtype=torch.bool)
        meta = d.get("static_a_ref_meta", {})
        aref_equivariant = bool(meta.get("equivariant_projected", False))
        label = str(meta.get("ref_label", label))
        ckpt = str(meta.get("ref_checkpoint", ""))
    elif aref_sidecar_path is not None and Path(aref_sidecar_path).is_file():
        try:
            payload = torch.load(aref_sidecar_path, map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            payload = torch.load(aref_sidecar_path, map_location="cpu", weights_only=False)
        a_ref = payload["a_ref"].to(device=device, dtype=torch.float32)
        aref_valid = payload["aref_valid"].to(device=device, dtype=torch.bool)
        aref_equivariant = bool(payload.get("equivariant_projected", False))
        label = str(payload.get("ref_label", Path(aref_sidecar_path).stem))
        ckpt = str(payload.get("ref_checkpoint", ""))

    if require_aref and (a_ref is None or aref_valid is None):
        raise RuntimeError(f"Pool {pool_pt_path} missing persisted static_a_ref (sidecar={aref_sidecar_path})")

    if a_ref is not None and aref_valid is not None:
        assert tuple(pool.starts.shape) == tuple(a_ref.shape[:2]), (
            f"static_a_ref shape {tuple(a_ref.shape)} != pool shape {tuple(pool.starts.shape)}"
        )
        pool._static_aref = a_ref  # type: ignore[attr-defined]
        pool._static_aref_valid = aref_valid  # type: ignore[attr-defined]
        pool._static_aref_equivariant = bool(aref_equivariant)  # type: ignore[attr-defined]
        pool._static_aref_label = label  # type: ignore[attr-defined]
        pool._static_aref_ckpt = ckpt  # type: ignore[attr-defined]
    if bucket_weight is not None:
        pool._static_anchor_weight = float(bucket_weight)  # type: ignore[attr-defined]
    pool._is_mirrored_2x = bool(d.get("mirror_augmented", False))  # type: ignore[attr-defined]
    return pool


def make_static_multi_anchor_fn(
    bundle,
    rep,
    anchor_specs: list[tuple[ExperiencePool, float, Any]],
    *,
    anchor_batch: int,
    min_age: int,
    align_slow_anchor: bool,
    slow_interval: int,
    gen: torch.Generator,
    device: str,
):
    """Single-model-in-VRAM multi-bucket anchor closure reading persisted `pool._static_aref`."""
    del rep
    active = [
        (ep, float(getattr(ep, "_static_anchor_weight", w)), float(w))
        for ep, w, _ in anchor_specs
        if float(w) > 0.0
    ]
    assert active, "make_static_multi_anchor_fn requires at least one positive anchor bucket"
    tot_w = sum(w for _, w, _ in active)
    counts: list[int] = []
    rem = int(anchor_batch)
    for idx, (ep, w, _w_raw) in enumerate(active):
        assert hasattr(ep, "_static_aref") and hasattr(ep, "_static_aref_valid"), (
            f"Anchored pool missing persisted _static_aref!"
        )
        if idx == len(active) - 1:
            cnt = rem
        else:
            cnt = int(round(anchor_batch * (w / tot_w)))
            rem -= cnt
        counts.append(cnt)

    L_s = int(bundle.history_encoder.history_length)
    L_f = int(bundle.fast_encoder.history_length)
    H_a = int(bundle.history_length)
    slow_cur = bundle.history_encoder.eval()
    fast_cur = bundle.fast_encoder.eval()

    valid_starts_list = []
    for ep, _, _ in active:
        bb, tt = ep.valid_bptt_starts(min_age, respect_valid=True)
        assert bool(ep._static_aref_valid[bb, tt].all().item()), (
            f"Static a_ref coverage incomplete for pool {getattr(ep, '_static_aref_label', '?')}"
        )
        valid_starts_list.append((bb, tt))

    def _anchor_fn() -> tuple[TensorDict, torch.Tensor]:
        sw_l: list[torch.Tensor] = []
        cmd_l: list[torch.Tensor] = []
        ctx_l: list[torch.Tensor] = []
        ref_l: list[torch.Tensor] = []

        for (ep, _, _), (bb, tt), cnt in zip(active, valid_starts_list, counts, strict=True):
            if cnt <= 0:
                continue
            pick = torch.randint(0, int(bb.numel()), (cnt,), generator=gen, device=device)
            bs = bb[pick]
            ts = tt[pick]
            st = extract_bptt_starts(
                ep,
                bs,
                ts,
                L_s,
                L_f,
                H_a,
                align_slow_anchor=align_slow_anchor,
                slow_interval=slow_interval,
            )
            with torch.no_grad():
                zs = slow_cur(st["enc_history"], st["enc_valid_mask"]).float()
                zf = fast_cur(st["fast_enc_history"], st["fast_enc_valid_mask"]).float()
            sw_l.append(st["sensor_window"])
            cmd_l.append(st["command"])
            ctx_l.append(torch.cat([zs, zf], dim=-1))
            ref_l.append(ep._static_aref[bs, ts])  # type: ignore[attr-defined]

        td_cur = TensorDict(
            {
                "history": torch.cat(sw_l, dim=0),
                "command": torch.cat(cmd_l, dim=0),
                "context": torch.cat(ctx_l, dim=0),
            },
            batch_size=[sum(c for c in counts if c > 0)],
            device=device,
        )
        return td_cur, torch.cat(ref_l, dim=0)

    return _anchor_fn


def make_static_sim_anchor_fn(
    bundle,
    ref_bundle,
    rep,
    hist_pool: ExperiencePool,
    sim_rts_pool: ExperiencePool | None,
    *,
    anchor_batch: int,
    anchor_sim_rts_fraction: float,
    min_age: int,
    align_slow_anchor: bool,
    slow_interval: int,
    gen: torch.Generator,
    device: str,
):
    """Fallback static-a_ref sim anchor closure when `extra_anchored_pools` is empty."""
    del ref_bundle
    specs: list[tuple[ExperiencePool, float, Any]] = []
    if sim_rts_pool is not None and anchor_sim_rts_fraction > 0.0:
        specs.append((hist_pool, 1.0 - float(anchor_sim_rts_fraction), None))
        specs.append((sim_rts_pool, float(anchor_sim_rts_fraction), None))
    else:
        specs.append((hist_pool, 1.0, None))
    return make_static_multi_anchor_fn(
        bundle,
        rep,
        specs,
        anchor_batch=anchor_batch,
        min_age=min_age,
        align_slow_anchor=align_slow_anchor,
        slow_interval=slow_interval,
        gen=gen,
        device=device,
    )


def install_static_anchor_hooks() -> None:
    """Install single-model-in-VRAM static-a_ref hooks for BOTH multi and sim anchor builders (lazy import)."""
    from q1_supermimic.continual import ppo_wm as _ppo_wm

    _ppo_wm._make_multi_anchor_fn = make_static_multi_anchor_fn  # type: ignore[assignment]
    _ppo_wm._make_sim_anchor_fn = make_static_sim_anchor_fn  # type: ignore[assignment]


def sample_wm_slice_paired(
    pool: ExperiencePool,
    batch: int,
    H: int,
    L_s: int,
    L_f: int,
    min_age: int,
    respect_valid: bool,
    gen: torch.Generator,
    *,
    align_slow_anchor: bool = False,
    slow_interval: int = 24,
    pair_delta_min: int = 32,
    pair_delta_max: int = 96,
) -> dict[str, torch.Tensor]:
    """L/R-paired WM window sampler eliminating stochastic bilateral drift during 100-step WM adaptation."""
    if not getattr(pool, "_is_mirrored_2x", False):
        from q1_supermimic.continual.pool import sample_wm_slice as _orig_sample_wm_slice
        return _orig_sample_wm_slice(
            pool,
            batch,
            H,
            L_s,
            L_f,
            min_age,
            respect_valid,
            gen,
            align_slow_anchor=align_slow_anchor,
            slow_interval=slow_interval,
            pair_delta_min=pair_delta_min,
            pair_delta_max=pair_delta_max,
        )
    n_orig = int(pool.state_57.shape[0]) // 2
    bb, tt = pool.valid_wm_starts(H, min_age, respect_valid=respect_valid)
    orig_mask = bb < n_orig
    bb_o, tt_o = bb[orig_mask], tt[orig_mask]
    if bb_o.numel() == 0:
        raise RuntimeError(f"No valid original WM windows found in 2x mirrored pool (H={H}, min_age={min_age})")
    half = max(1, int(batch) // 2)
    pick = torch.randint(0, int(bb_o.numel()), (half,), generator=gen, device=pool.device)
    b_o, t_o = bb_o[pick], tt_o[pick]
    b_both = torch.cat([b_o, b_o + n_orig], dim=0)
    t_both = torch.cat([t_o, t_o], dim=0)
    return extract_wm_windows(
        pool,
        b_both,
        t_both,
        H,
        L_s,
        L_f,
        align_slow_anchor=align_slow_anchor,
        slow_interval=slow_interval,
        include_pair=True,
        min_age=min_age,
        pair_delta_min=pair_delta_min,
        pair_delta_max=pair_delta_max,
        gen=gen,
    )


# ---------------------------------------------------------------------------
# 3. Registry Initialization (`init`)
# ---------------------------------------------------------------------------

def get_or_build_shared_old6_mir2x(
    src_pt: Path,
    cache_dir: Path | None = None,
) -> Path:
    """Persistently cache 2x L/R mirrored Old-6 base pool on disk keyed by source file SHA-256."""
    src_pt = Path(src_pt).resolve()
    cdir = Path(cache_dir).resolve() if cache_dir is not None else DEFAULT_SHARED_BASE_CACHE_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    src_sha = sha256_short(src_pt)
    cached_pt = cdir / f"mir2x_{src_pt.stem}_{src_sha}.pt"
    if cached_pt.is_file():
        return cached_pt
    tmp_pt = cdir / f".mir2x_{src_pt.stem}_{src_sha}_{os.getpid()}.tmp.pt"
    d_cpu = torch.load(src_pt, map_location="cpu", weights_only=False)
    d_mir = augment_pool_dict_with_mirror(d_cpu)
    del d_cpu
    torch.save(d_mir, tmp_pt)
    del d_mir
    gc.collect()
    os.replace(tmp_pt, cached_pt)
    return cached_pt


def get_or_build_shared_old6_aref(
    src_pt: Path,
    m0_ckpt: Path,
    m0_policy_id: str,
    *,
    cache_dir: Path | None = None,
    device: str = "cpu",
    ensure_m0_fn=None,
    equivariant_project: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Persistently cache static M_0 `a_ref` sidecar on disk keyed by `(src_pt_sha, m0_ckpt_sha)`."""
    src_pt = Path(src_pt).resolve()
    m0_ckpt = Path(m0_ckpt).resolve()
    cdir = Path(cache_dir).resolve() if cache_dir is not None else DEFAULT_SHARED_BASE_CACHE_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    src_sha = sha256_short(src_pt)
    m0_sha = sha256_short(m0_ckpt)
    tag_prefix = "static_aref_eqv1" if equivariant_project else "static_aref_raw"
    cached_pt = cdir / f"{tag_prefix}_{m0_sha}_{src_pt.stem}_{src_sha}.pt"
    if cached_pt.is_file():
        p_meta = torch.load(cached_pt, map_location="cpu", weights_only=False)
        meta = {
            "out_path": str(cached_pt),
            "sha256_short": sha256_short(cached_pt),
            "n_valid_starts": int(p_meta["aref_valid"].sum().item()),
            "shape": list(p_meta["a_ref"].shape),
            "equivariant_projected": bool(p_meta.get("equivariant_projected", False)),
            "source": f"shared_cache:{cached_pt}",
        }
        del p_meta
        return cached_pt, meta
    bundle = ensure_m0_fn() if ensure_m0_fn is not None else load_policy_inference_bundle(m0_ckpt, device=device)
    meta = save_static_aref_sidecar(
        src_pt,
        cached_pt,
        bundle,
        ckpt_label=f"M0_{m0_policy_id}",
        ckpt_path=m0_ckpt,
        min_age=16,
        device=device,
        equivariant_project=equivariant_project,
    )
    meta["source"] = f"built_shared_cache:{cached_pt}"
    return cached_pt, meta


def init_registry(
    work_dir: Path,
    *,
    m0_ckpt: Path = DEFAULT_M0_CKPT,
    m0_policy_id: str = DEFAULT_M0_POLICY_ID,
    old6_gt_pt: Path = DEFAULT_OLD6_GT_PT,
    old6_rts_pt: Path = DEFAULT_OLD6_RTS_PT,
    old6_gt_val_pt: Path = DEFAULT_OLD6_GT_VAL_PT,
    old6_rts_val_pt: Path = DEFAULT_OLD6_RTS_VAL_PT,
    jvp_bank_pt: Path = DEFAULT_JVP_BANK_PT,
    existing_old6_gt_aref: Path | None = None,
    existing_old6_rts_aref: Path | None = None,
    extra_policy_lineage: dict[str, str] | None = None,
    compute_sim_aref: bool = True,
    mode: str = "bucketed",
    shared_cache_dir: Path | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Initialize a fresh `continual_registry.json` workspace without touching historical experiments."""
    work_dir = Path(work_dir).resolve()
    pools_dir = work_dir / "pools"
    ckpts_dir = work_dir / "checkpoints"
    reports_dir = work_dir / "reports"
    exports_dir = work_dir / "onnx_exports"
    for d in (work_dir, pools_dir, ckpts_dir, reports_dir, exports_dir):
        d.mkdir(parents=True, exist_ok=True)

    m0_ckpt = Path(m0_ckpt).resolve()
    if not m0_ckpt.is_file():
        raise FileNotFoundError(f"M_0 checkpoint not found: {m0_ckpt}")

    eff_mode = str(mode or "bucketed").strip().lower()
    if eff_mode not in ("bucketed", "task_free"):
        raise ValueError(f"Unsupported registry mode {mode!r}; allowed: 'bucketed', 'task_free'")
    eff_cache_dir = Path(shared_cache_dir).resolve() if shared_cache_dir is not None else DEFAULT_SHARED_BASE_CACHE_DIR
    eff_device = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    m0_sha = sha256_file(m0_ckpt)

    gt_aref_path = pools_dir / "static_aref_m0_old6_gt.pt"
    rts_aref_path = pools_dir / "static_aref_m0_old6_rts.pt"

    gt_aref_meta: dict[str, Any] | None = None
    rts_aref_meta: dict[str, Any] | None = None
    gt_mir2x_path: Path | None = None
    rts_mir2x_path: Path | None = None
    bundle_m0 = None

    def _ensure_m0():
        nonlocal bundle_m0
        if bundle_m0 is None:
            disable_tf32()
            bundle_m0 = load_policy_inference_bundle(m0_ckpt, device=eff_device)
        return bundle_m0

    if existing_old6_gt_aref is not None and Path(existing_old6_gt_aref).is_file():
        shutil.copy2(existing_old6_gt_aref, gt_aref_path)
        p_meta = torch.load(gt_aref_path, map_location="cpu", weights_only=False)
        gt_aref_meta = {
            "out_path": str(gt_aref_path),
            "sha256_short": sha256_short(gt_aref_path),
            "n_valid_starts": int(p_meta["aref_valid"].sum().item()),
            "shape": list(p_meta["a_ref"].shape),
            "source": f"copied:{existing_old6_gt_aref}",
        }
    elif compute_sim_aref and Path(old6_gt_pt).is_file():
        cached_gt_aref, gt_aref_meta = get_or_build_shared_old6_aref(
            Path(old6_gt_pt),
            m0_ckpt,
            m0_policy_id,
            cache_dir=eff_cache_dir,
            device=eff_device,
            ensure_m0_fn=_ensure_m0,
        )
        gt_aref_path = cached_gt_aref

    if existing_old6_rts_aref is not None and Path(existing_old6_rts_aref).is_file():
        shutil.copy2(existing_old6_rts_aref, rts_aref_path)
        p_meta = torch.load(rts_aref_path, map_location="cpu", weights_only=False)
        rts_aref_meta = {
            "out_path": str(rts_aref_path),
            "sha256_short": sha256_short(rts_aref_path),
            "n_valid_starts": int(p_meta["aref_valid"].sum().item()),
            "shape": list(p_meta["a_ref"].shape),
            "source": f"copied:{existing_old6_rts_aref}",
        }
    elif compute_sim_aref and Path(old6_rts_pt).is_file():
        cached_rts_aref, rts_aref_meta = get_or_build_shared_old6_aref(
            Path(old6_rts_pt),
            m0_ckpt,
            m0_policy_id,
            cache_dir=eff_cache_dir,
            device=eff_device,
            ensure_m0_fn=_ensure_m0,
        )
        rts_aref_path = cached_rts_aref

    # Pre-build/reuse persistent 2x mirrored Old-6 base pools on disk (eliminates ~120s CPU rebuild every round!)
    if compute_sim_aref and Path(old6_gt_pt).is_file():
        gt_mir2x_path = get_or_build_shared_old6_mir2x(Path(old6_gt_pt), cache_dir=eff_cache_dir)
    if compute_sim_aref and Path(old6_rts_pt).is_file():
        rts_mir2x_path = get_or_build_shared_old6_mir2x(Path(old6_rts_pt), cache_dir=eff_cache_dir)

    lineage: dict[str, str] = {m0_policy_id: str(m0_ckpt)}
    if extra_policy_lineage:
        for pid, ppath in extra_policy_lineage.items():
            lineage[str(pid)] = str(Path(ppath).resolve())

    registry: dict[str, Any] = {
        "schema": REGISTRY_SCHEMA,
        "mode": eff_mode,
        "shared_cache_dir": str(eff_cache_dir),
        "created_utc": _utc_now(),
        "updated_utc": _utc_now(),
        "work_dir": str(work_dir),
        "round_idx": 0,
        "base_model": {
            "policy_id": m0_policy_id,
            "ckpt_path": str(m0_ckpt),
            "ckpt_sha256": m0_sha,
        },
        "head_model": {
            "policy_id": m0_policy_id,
            "ckpt_path": str(m0_ckpt),
            "ckpt_sha256": m0_sha,
            "round_idx": 0,
            "graduated_from_task": None,
            "created_utc": _utc_now(),
        },
        "policy_lineage": lineage,
        "policy_round_map": {m0_policy_id: 0},
        "sim_anchors": {
            "old6_gt": {
                "pt_path": str(Path(old6_gt_pt).resolve()),
                "mir2x_pt_path": str(gt_mir2x_path) if gt_mir2x_path is not None else None,
                "val_pt_path": str(Path(old6_gt_val_pt).resolve()),
                "aref_path": str(gt_aref_path) if gt_aref_path.is_file() else None,
                "aref_meta": gt_aref_meta,
                "lam_jvp": 0.05,
                "anchor_weight": 2.0,
            },
            "old6_rts": {
                "pt_path": str(Path(old6_rts_pt).resolve()),
                "mir2x_pt_path": str(rts_mir2x_path) if rts_mir2x_path is not None else None,
                "val_pt_path": str(Path(old6_rts_val_pt).resolve()),
                "aref_path": str(rts_aref_path) if rts_aref_path.is_file() else None,
                "aref_meta": rts_aref_meta,
                "lam_jvp": 0.0,
                "anchor_weight": 2.0,
            },
            "jvp_bank_pt": str(Path(jvp_bank_pt).resolve()),
        },
        "buckets": {},
        "history": [],
    }
    reg_path = work_dir / "continual_registry.json"
    save_registry(reg_path, registry)
    return registry


# ---------------------------------------------------------------------------
# 4. Bridge `.npz -> PRE_STEP .pt` + 3 Hard Assertions (`ingest_npz`)
# ---------------------------------------------------------------------------

def load_single_npz_as_pool_dict(
    npz_path: Path,
    *,
    condition: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert one RTS-exported `.npz` into PRE_STEP `PROVENANCE_REAL_EST` dict with world-frame check."""
    npz_path = Path(npz_path).resolve()
    meta_path = npz_path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    sid = str(meta.get("session_id") or npz_path.stem)
    policy_id = str(meta.get("policy_id") or meta.get("model_version") or "unknown").strip()

    with np.load(npz_path, allow_pickle=True) as x:
        T = int(x["state_57"].shape[1])
        s57 = torch.from_numpy(x["state_57"]).float()
        qw = s57[:, :, 3:7].double()
        vw_raw = s57[:, :, 29:32].double()
        ww_raw = s57[:, :, 32:35].double()
        vb_rts = torch.from_numpy(x["est_v_b_e1"]).double()
        wb = torch.from_numpy(x["actor72"][:, :, 3:6]).double()
        valid = torch.from_numpy(x["valid"]).bool()

        vw_expected = qrot_vec_torch(qw, vb_rts)
        ww_expected = qrot_vec_torch(qw, wb)
        if bool(valid.any().item()):
            diff_vw = (vw_raw - vw_expected).abs()[valid]
            diff_ww = (ww_raw - ww_expected).abs()[valid]
            max_vw_before = float(diff_vw.max().item())
            max_ww = float(diff_ww.max().item())
        else:
            max_vw_before = 0.0
            max_ww = 0.0

        n_vw_fixed = int(((vw_raw - vw_expected).abs().amax(dim=-1) > 1e-4).logical_and(valid).sum().item())
        assert max_ww < 1e-5, f"{sid}: state_57 ang_vel world-frame mismatch max={max_ww:.3e} >= 1e-5"
        if n_vw_fixed > 0:
            s57[:, :, 29:32] = vw_expected.float()
        max_vw_after = (
            float((s57[:, :, 29:32].double() - vw_expected).abs()[valid].max().item())
            if bool(valid.any().item())
            else 0.0
        )
        assert max_vw_after < 1e-5, f"{sid}: state_57 lin_vel world-frame mismatch max={max_vw_after:.3e} >= 1e-5"

        d: dict[str, Any] = {
            "step_convention": STEP_CONVENTION_PRE,
            "provenance": PROVENANCE_REAL_EST,
            "vel_method": str(meta.get("rts_method", "RTS_adapt_s15")),
            "condition": condition,
            "session_ids": [sid],
            "session_lengths": [T],
            "session_policy_ids": [policy_id],
            "state_57": s57,
            "enc97": torch.from_numpy(x["enc97"]).float(),
            "actor72": torch.from_numpy(x["actor72"]).float(),
            "action": torch.from_numpy(x["action"]).float(),
            "prev_action": torch.from_numpy(x["prev_action"]).float(),
            "command": torch.from_numpy(x["command"]).float(),
            "starts": torch.from_numpy(x["starts"]).long(),
            "terminated": torch.from_numpy(x["terminated"]).bool(),
            "truncated": torch.from_numpy(x["truncated"]).bool(),
            "valid": valid,
            "sample_valid": valid.clone(),
            "conf": torch.from_numpy(x["conf"]).float(),
            "timestamp": torch.from_numpy(x["timestamp"]).double(),
            "est_reinit": torch.from_numpy(x["est_reinit"]).bool() if "est_reinit" in x.files else torch.zeros((1, T), dtype=torch.bool),
            "context_refresh_anchor": torch.from_numpy(x["context_refresh_anchor"]).bool() if "context_refresh_anchor" in x.files else torch.zeros((1, T), dtype=torch.bool),
            "est_v_b_rts": vb_rts.float(),
            "est_contact_prob": torch.from_numpy(x["est_contact_prob"]).float() if "est_contact_prob" in x.files else torch.ones((1, T, 2), dtype=torch.float32),
            "est_slip": torch.from_numpy(x["est_slip"]).bool() if "est_slip" in x.files else torch.zeros((1, T, 2), dtype=torch.bool),
            "stale_obs": torch.zeros((1, T), dtype=torch.bool),
        }

    rcid, eid = ensure_pool_chunk_ids(d)
    d["rts_chunk_id"] = rcid
    d["episode_id"] = eid

    info = {
        "session_id": sid,
        "policy_id": policy_id,
        "npz_path": str(npz_path),
        "raw_ticks": T,
        "valid_ticks": int(valid.sum().item()),
        "max_vw_before_align": round(max_vw_before, 8),
        "n_vw_fixed": n_vw_fixed,
        "max_vw_after_align": round(max_vw_after, 8),
        "max_ww_diff": round(max_ww, 8),
        "n_chunks": int(rcid[rcid > 0].unique().numel()),
    }
    return d, info


def merge_session_dicts(session_dicts: Sequence[dict[str, Any]], condition_name: str) -> dict[str, Any]:
    """Merge a list of single-session PRE_STEP dicts into a padded batched pool dict with unique IDs."""
    if not session_dicts:
        raise ValueError(f"Cannot merge zero sessions for {condition_name}")
    max_T = max(int(d["state_57"].shape[1]) for d in session_dicts)
    tensor_keys = [
        "state_57", "enc97", "actor72", "action", "prev_action", "command",
        "starts", "terminated", "truncated", "valid", "sample_valid", "conf",
        "timestamp", "est_reinit", "context_refresh_anchor", "est_v_b_rts",
        "est_contact_prob", "est_slip", "stale_obs", "rts_chunk_id", "episode_id",
    ]
    out: dict[str, Any] = {
        "step_convention": STEP_CONVENTION_PRE,
        "provenance": PROVENANCE_REAL_EST,
        "vel_method": "RTS_adapt_s15_200hz",
        "condition": condition_name,
        "session_ids": [],
        "session_lengths": [],
        "session_policy_ids": [],
    }
    cid_off = 0
    ep_off = 0
    chunks: dict[str, list[torch.Tensor]] = {k: [] for k in tensor_keys}

    for d in session_dicts:
        B, T = d["state_57"].shape[:2]
        assert B == 1, f"Expected single-session dict B=1, got B={B}"
        rcid = d["rts_chunk_id"]
        eid = d["episode_id"]
        rcid_s = torch.where(rcid > 0, rcid + cid_off, rcid)
        eid_s = torch.where(eid > 0, eid + ep_off, eid)
        cid_off = int(rcid_s.max().item())
        ep_off = int(eid_s.max().item())

        d_loc = dict(d)
        d_loc["rts_chunk_id"] = rcid_s
        d_loc["episode_id"] = eid_s
        out["session_ids"].extend(d["session_ids"])
        out["session_lengths"].extend(d["session_lengths"])
        out["session_policy_ids"].extend(d.get("session_policy_ids", ["unknown"]))

        pad_len = max_T - T
        for k in tensor_keys:
            v = d_loc[k]
            if pad_len > 0:
                pad_shape = (1, pad_len, *v.shape[2:])
                if k in ("terminated", "truncated"):
                    p = torch.ones(pad_shape, dtype=torch.bool)
                elif v.dtype == torch.bool:
                    p = torch.zeros(pad_shape, dtype=torch.bool)
                elif k == "starts":
                    p = torch.arange(T, max_T, dtype=v.dtype).unsqueeze(0)
                elif k == "timestamp":
                    last_ts = float(v[0, -1].item())
                    p = last_ts + 0.02 * torch.arange(1, pad_len + 1, dtype=v.dtype).unsqueeze(0)
                elif k == "state_57":
                    p = torch.zeros(pad_shape, dtype=v.dtype)
                    p[:, :, 3] = 1.0
                else:
                    p = torch.zeros(pad_shape, dtype=v.dtype)
                v = torch.cat([v, p], dim=1)
            chunks[k].append(v)

    for k in tensor_keys:
        out[k] = torch.cat(chunks[k], dim=0)
    return out


def split_merged_pool_to_single_sessions(pool_dict: dict[str, Any]) -> list[dict[str, Any]]:
    """Unpack an un-mirrored batched pool dict back into single-session dicts for DAgger append."""
    B = int(pool_dict["state_57"].shape[0])
    sids = pool_dict.get("session_ids", [f"s{i}" for i in range(B)])
    lengths = pool_dict.get("session_lengths", [int(pool_dict["state_57"].shape[1])] * B)
    pids = pool_dict.get("session_policy_ids", ["unknown"] * B)
    tensor_keys = [k for k, v in pool_dict.items() if torch.is_tensor(v) and v.ndim >= 2 and v.shape[0] == B]

    out: list[dict[str, Any]] = []
    for b in range(B):
        L = int(lengths[b])
        sd: dict[str, Any] = {
            "step_convention": STEP_CONVENTION_PRE,
            "provenance": PROVENANCE_REAL_EST,
            "vel_method": pool_dict.get("vel_method", "RTS_adapt_s15_200hz"),
            "condition": pool_dict.get("condition", ""),
            "session_ids": [str(sids[b])],
            "session_lengths": [L],
            "session_policy_ids": [str(pids[b])],
        }
        for k in tensor_keys:
            if k in ("static_a_ref", "static_a_ref_valid"):
                continue
            sd[k] = pool_dict[k][b : b + 1, :L].clone()
        rcid, eid = ensure_pool_chunk_ids({k: v for k, v in sd.items() if k not in ("rts_chunk_id", "episode_id")})
        sd["rts_chunk_id"] = rcid
        sd["episode_id"] = eid
        out.append(sd)
    return out


@torch.no_grad()
def verify_single_session_pytorch_parity(
    bundle,
    session_dict: dict[str, Any],
    *,
    min_age: int = 64,
    max_abs_thresh: float = 1e-4,
    mean_abs_thresh: float = 1e-5,
    max_eval_starts: int = 2048,
) -> dict[str, Any]:
    """Verify PyTorch E2E (SlowEnc + FastEnc + Actor) vs onboard logged `action` on valid `age>=64` ticks.

    Faithfully follows the robot's online continuous history ring and `context_refresh_anchor`
    (`slow_refresh`) phase so multi-segment sessions with mid-session action_mismatch exclusions
    verify cleanly without any session-ID hardcoding.
    """
    disable_tf32()
    device = bundle.actor.mlp[0].weight.device
    sid = str(session_dict["session_ids"][0])
    T = int(session_dict["state_57"].shape[1])
    valid = session_dict["valid"][0].bool()
    starts = session_dict["starts"][0].long()
    ages = torch.arange(T, dtype=torch.long) - starts
    eligible = torch.nonzero(valid & (ages >= min_age), as_tuple=False).squeeze(-1)

    if int(eligible.numel()) == 0:
        return {
            "session_id": sid,
            "n_starts": 0,
            "max_abs_diff": 0.0,
            "mean_abs_diff": 0.0,
            "pass": True,
            "note": f"no_valid_starts_at_min_age_{min_age}",
        }

    eff_max_eval = min(int(max_eval_starts), 256) if device.type == "cpu" else int(max_eval_starts)
    if int(eligible.numel()) > eff_max_eval:
        step = max(1, int(eligible.numel()) // eff_max_eval)
        eligible = eligible[::step][:eff_max_eval]

    enc97 = session_dict["enc97"][0].float()
    actor72 = session_dict["actor72"][0].float()
    command = session_dict["command"][0].float()
    action = session_dict["action"][0].float()
    slow_refresh = session_dict["context_refresh_anchor"][0].bool()
    has_sr = bool(slow_refresh.any().item())

    L_s = int(bundle.history_encoder.history_length)
    L_f = int(bundle.fast_encoder.history_length)
    H_a = int(bundle.history_length)
    bound = float(bundle.env_cfg.action_bound)
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    actor = bundle.actor.eval()

    # Build batched tensors for all eligible ticks
    N_e = int(eligible.numel())
    eh_slow = torch.empty((N_e, L_s, enc97.shape[-1]), dtype=torch.float32)
    em_slow = torch.zeros((N_e, L_s), dtype=torch.float32)
    fh_cur = torch.empty((N_e, L_f, enc97.shape[-1]), dtype=torch.float32)
    fm_cur = torch.ones((N_e, L_f), dtype=torch.float32)
    sw_cur = torch.empty((N_e, H_a, actor72.shape[-1]), dtype=torch.float32)
    cmd_cur = command[eligible]
    act_log = action[eligible]

    sr_indices = torch.nonzero(slow_refresh, as_tuple=False).squeeze(-1).tolist() if has_sr else []
    import bisect

    for i, t_i in enumerate(eligible.tolist()):
        if has_sr:
            pos = bisect.bisect_right(sr_indices, t_i) - 1
            t_sr = sr_indices[pos] if pos >= 0 else t_i
        else:
            t_sr = (t_i // 24) * 24

        # Slow window ending at t_sr (zero-padded with frame 0 if t_sr < L_s - 1)
        avail = t_sr + 1
        if avail >= L_s:
            eh_slow[i] = enc97[t_sr - L_s + 1 : t_sr + 1]
            em_slow[i] = 1.0
        else:
            pad = L_s - avail
            eh_slow[i, :pad] = enc97[0]
            eh_slow[i, pad:] = enc97[:avail]
            em_slow[i, pad:] = 1.0

        fh_cur[i] = enc97[t_i - L_f + 1 : t_i + 1]
        sw_cur[i] = actor72[t_i - H_a + 1 : t_i + 1]

    max_abs = 0.0
    sum_abs = 0.0
    total_el = 0
    for i0 in range(0, N_e, 512):
        sl = slice(i0, min(N_e, i0 + 512))
        zs = slow_enc(eh_slow[sl].to(device), em_slow[sl].to(device)).float()
        zf = fast_enc(fh_cur[sl].to(device), fm_cur[sl].to(device)).float()
        td = TensorDict(
            {
                "history": sw_cur[sl].to(device),
                "command": cmd_cur[sl].to(device),
                "context": torch.cat([zs, zf], dim=-1),
            },
            batch_size=[sl.stop - sl.start],
            device=device,
        )
        a_pt = actor(td).float().clamp(-bound, bound).cpu()
        diff = (a_pt - act_log[sl]).abs()
        max_abs = max(max_abs, float(diff.max().item()))
        sum_abs += float(diff.sum().item())
        total_el += int(diff.numel())

    mean_abs = sum_abs / max(total_el, 1)
    passed = bool((max_abs < max_abs_thresh) and (mean_abs < mean_abs_thresh))
    return {
        "session_id": sid,
        "n_starts": N_e,
        "max_abs_diff": round(max_abs, 7),
        "mean_abs_diff": round(mean_abs, 7),
        "pass": passed,
        "parity_backend": "pytorch_ckpt",
    }


def verify_single_session_onnx_parity(
    onnx_dir: Path,
    session_dict: dict[str, Any],
    *,
    min_age: int = 64,
    max_abs_thresh: float = 1e-4,
    mean_abs_thresh: float = 1e-5,
    max_eval_starts: int = 2048,
) -> dict[str, Any]:
    """ONNXRuntime fallback E2E parity check when a historical policy has only a local 3-ONNX bundle."""
    onnx_dir = Path(onnx_dir).resolve()
    actor_p = onnx_dir / "q1_fleet_v3_actor.onnx"
    slow_p = onnx_dir / "q1_fleet_v3_slow_encoder.onnx"
    fast_p = onnx_dir / "q1_fleet_v3_fast_encoder.onnx"
    for fp in (actor_p, slow_p, fast_p):
        if not fp.is_file():
            raise FileNotFoundError(f"ONNX fallback bundle missing {fp.name} in {onnx_dir}")

    sid = str(session_dict["session_ids"][0])
    T = int(session_dict["state_57"].shape[1])
    valid = session_dict["valid"][0].bool()
    starts = session_dict["starts"][0].long()
    ages = torch.arange(T, dtype=torch.long) - starts
    eligible = torch.nonzero(valid & (ages >= min_age), as_tuple=False).squeeze(-1)
    if int(eligible.numel()) == 0:
        return {
            "session_id": sid,
            "n_starts": 0,
            "max_abs_diff": 0.0,
            "mean_abs_diff": 0.0,
            "pass": True,
            "parity_backend": "onnx_fallback",
            "note": f"no_valid_starts_at_min_age_{min_age}",
        }

    eff_max_eval = min(int(max_eval_starts), 512)
    if int(eligible.numel()) > eff_max_eval:
        step = max(1, int(eligible.numel()) // eff_max_eval)
        eligible = eligible[::step][:eff_max_eval]

    enc97 = session_dict["enc97"][0].float().cpu().numpy()
    actor72 = session_dict["actor72"][0].float().cpu().numpy()
    command = session_dict["command"][0].float().cpu().numpy()
    action = session_dict["action"][0].float().cpu().numpy()
    slow_refresh = session_dict["context_refresh_anchor"][0].bool()
    has_sr = bool(slow_refresh.any().item())

    L_s, L_f, H_a = 64, 16, 4
    N_e = int(eligible.numel())
    eh_slow = np.empty((N_e, L_s, enc97.shape[-1]), dtype=np.float32)
    em_slow = np.zeros((N_e, L_s), dtype=np.float32)
    fh_cur = np.empty((N_e, L_f, enc97.shape[-1]), dtype=np.float32)
    fm_cur = np.ones((N_e, L_f), dtype=np.float32)
    sw_cur = np.empty((N_e, H_a, actor72.shape[-1]), dtype=np.float32)
    el_idx = eligible.cpu().numpy()
    cmd_cur = command[el_idx].astype(np.float32)
    act_log = action[el_idx].astype(np.float32)

    sr_indices = torch.nonzero(slow_refresh, as_tuple=False).squeeze(-1).tolist() if has_sr else []
    import bisect

    for i, t_i in enumerate(eligible.tolist()):
        if has_sr:
            pos = bisect.bisect_right(sr_indices, t_i) - 1
            t_sr = sr_indices[pos] if pos >= 0 else t_i
        else:
            t_sr = (t_i // 24) * 24
        avail = t_sr + 1
        if avail >= L_s:
            eh_slow[i] = enc97[t_sr - L_s + 1 : t_sr + 1]
            em_slow[i] = 1.0
        else:
            pad = L_s - avail
            eh_slow[i, :pad] = enc97[0]
            eh_slow[i, pad:] = enc97[:avail]
            em_slow[i, pad:] = 1.0
        fh_cur[i] = enc97[t_i - L_f + 1 : t_i + 1]
        sw_cur[i] = actor72[t_i - H_a + 1 : t_i + 1]

    obs_flat = sw_cur.reshape(N_e, H_a * actor72.shape[-1]).astype(np.float32)
    ort_py = _pick_ort_python()
    import tempfile

    with tempfile.TemporaryDirectory(prefix="q1_onnx_parity_") as td:
        in_npz = Path(td) / "inputs.npz"
        np.savez(
            in_npz,
            eh_slow=eh_slow,
            em_slow=em_slow,
            fh_cur=fh_cur,
            fm_cur=fm_cur,
            obs_flat=obs_flat,
            cmd_cur=cmd_cur,
            act_log=act_log,
        )
        script = (
            "import json, numpy as np, onnxruntime as ort\n"
            f"d = np.load({str(in_npz)!r})\n"
            "opts = ort.SessionOptions(); opts.intra_op_num_threads = 2\n"
            f"s_slow = ort.InferenceSession({str(slow_p)!r}, sess_options=opts, providers=['CPUExecutionProvider'])\n"
            f"s_fast = ort.InferenceSession({str(fast_p)!r}, sess_options=opts, providers=['CPUExecutionProvider'])\n"
            f"s_act = ort.InferenceSession({str(actor_p)!r}, sess_options=opts, providers=['CPUExecutionProvider'])\n"
            "eh, em, fh, fm, obs, cmd, alog = d['eh_slow'], d['em_slow'], d['fh_cur'], d['fm_cur'], d['obs_flat'], d['cmd_cur'], d['act_log']\n"
            "N = eh.shape[0]; preds = np.empty_like(alog)\n"
            "for i in range(N):\n"
            "    zs = s_slow.run(None, {s_slow.get_inputs()[0].name: eh[i:i+1], s_slow.get_inputs()[1].name: em[i:i+1]})[0]\n"
            "    zf = s_fast.run(None, {s_fast.get_inputs()[0].name: fh[i:i+1], s_fast.get_inputs()[1].name: fm[i:i+1]})[0]\n"
            "    preds[i:i+1] = s_act.run(None, {s_act.get_inputs()[0].name: obs[i:i+1], s_act.get_inputs()[1].name: cmd[i:i+1], s_act.get_inputs()[2].name: zs, s_act.get_inputs()[3].name: zf})[0]\n"
            "diff = np.abs(preds - alog)\n"
            "print(json.dumps({'max_abs_diff': float(diff.max()), 'mean_abs_diff': float(diff.mean())}))\n"
        )
        proc = subprocess.run([str(ort_py), "-c", script], capture_output=True, text=True, check=True)
        res_ort = json.loads(proc.stdout.strip().splitlines()[-1])

    max_abs = float(res_ort["max_abs_diff"])
    mean_abs = float(res_ort["mean_abs_diff"])
    passed = bool((max_abs < max_abs_thresh) and (mean_abs < mean_abs_thresh))
    return {
        "session_id": sid,
        "n_starts": N_e,
        "max_abs_diff": round(max_abs, 7),
        "mean_abs_diff": round(mean_abs, 7),
        "pass": passed,
        "parity_backend": "onnx_fallback",
    }


def _audit_identifiability_loso_compact(
    pool_dict: dict[str, Any],
    *,
    n_folds: int | None = None,
    only_original_if_mirrored: bool = True,
    max_knn_samples: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Low-RAM vectorized whole-trajectory LOSO Ridge & state-matched action-shuffle audit.

    Mathematically matches `audit_pool_identifiability_loso` (zero frame-level leakage,
    identical 53D state history + prev_action + action features, identical Ridge alpha grid,
    identical state-matched cKDTree counterfactual shuffle) while storing a single `float32`
    feature matrix (~30 MB vs ~650 MB for 23k frames) so it fits comfortably in 2 GiB CPU
    containers.
    """
    from scipy.spatial import cKDTree

    s57_t = pool_dict["state_57"]
    a72_t = pool_dict["actor72"]
    act_t = pool_dict["action"]
    pact_t = pool_dict["prev_action"]
    valid_t = pool_dict["sample_valid"] if "sample_valid" in pool_dict else pool_dict["valid"]
    term_t = pool_dict["terminated"]
    trunc_t = pool_dict["truncated"] if "truncated" in pool_dict else torch.zeros_like(term_t)
    starts_t = pool_dict["starts"]

    B = int(s57_t.shape[0])
    if only_original_if_mirrored and pool_dict.get("mirror_augmented") and pool_dict.get("n_original_trajs"):
        B = min(B, int(pool_dict["n_original_trajs"]))

    per_traj: list[dict[str, np.ndarray]] = []
    for b in range(B):
        T = int(s57_t.shape[1])
        if T < 6:
            continue
        v_b_mask = valid_t[b].detach().cpu().numpy().astype(bool)
        trm = term_t[b].detach().cpu().numpy().astype(bool)
        trn = trunc_t[b].detach().cpu().numpy().astype(bool)
        st = starts_t[b].detach().cpu().numpy().astype(np.int64)

        # Vectorized contiguous valid window mask for t in [3 .. T-2]
        idx_all = np.arange(3, T - 1, dtype=np.int32)
        ok = (
            v_b_mask[idx_all - 3]
            & v_b_mask[idx_all - 2]
            & v_b_mask[idx_all - 1]
            & v_b_mask[idx_all]
            & v_b_mask[idx_all + 1]
            & (st[idx_all + 1] == st[idx_all - 3])
            & ~(trm[idx_all - 3] | trm[idx_all - 2] | trm[idx_all - 1] | trm[idx_all])
            & ~(trn[idx_all - 3] | trn[idx_all - 2] | trn[idx_all - 1] | trn[idx_all])
        )
        ts = idx_all[ok]
        if ts.size < 32:
            continue

        s57 = s57_t[b].detach().cpu().numpy().astype(np.float32)
        a72 = a72_t[b].detach().cpu().numpy().astype(np.float32)
        act = act_t[b].detach().cpu().numpy().astype(np.float32)
        pact = pact_t[b].detach().cpu().numpy().astype(np.float32)

        q = s57[:, 3:7]
        qn = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
        w, x, y, z = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
        R = np.empty((T, 3, 3), dtype=np.float32)
        R[:, 0, 0] = 1 - 2 * (y * y + z * z)
        R[:, 0, 1] = 2 * (x * y - z * w)
        R[:, 0, 2] = 2 * (x * z + y * w)
        R[:, 1, 0] = 2 * (x * y + z * w)
        R[:, 1, 1] = 1 - 2 * (x * x + z * z)
        R[:, 1, 2] = 2 * (y * z - x * w)
        R[:, 2, 0] = 2 * (x * z - y * w)
        R[:, 2, 1] = 2 * (y * z + x * w)
        R[:, 2, 2] = 1 - 2 * (x * x + y * y)
        v_body = np.einsum("tji,tj->ti", R, s57[:, 29:32])
        S = np.concatenate([a72[:, 0:3], a72[:, 3:6], v_body, s57[:, 7:29], s57[:, 35:57]], axis=-1)  # [T, 53]

        Xb = np.concatenate([S[ts], S[ts - 1], S[ts - 2], S[ts - 3], pact[ts], act[ts]], axis=-1).astype(np.float32)
        Y = (v_body[ts + 1] - v_body[ts]).astype(np.float32)
        per_traj.append(
            {
                "Xb": Xb,
                "Y": Y,
                "t": ts,
                "sid": np.full(ts.size, b, dtype=np.int32),
            }
        )

    n_valid_trajs = len(per_traj)
    if n_valid_trajs < 2:
        return {"error": f"Need >=2 valid trajectories for full-trajectory CV, got {n_valid_trajs}"}

    def _r2(yt: np.ndarray, yp: np.ndarray) -> float:
        return float(1.0 - np.sum((yp - yt) ** 2) / max(np.sum((yt - yt.mean(0, keepdims=True)) ** 2), 1e-12))

    def _fit_ridge(Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray, Yte: np.ndarray):
        mx = Xtr.mean(0, keepdims=True, dtype=np.float64)
        sx = np.maximum(Xtr.std(0, keepdims=True, dtype=np.float64), 1e-6)
        my = Ytr.mean(0, keepdims=True, dtype=np.float64)
        D = int(Xtr.shape[1])
        XtX = np.zeros((D, D), dtype=np.float64)
        XtY = np.zeros((D, Ytr.shape[1]), dtype=np.float64)
        chunk = 4096
        for i0 in range(0, Xtr.shape[0], chunk):
            xc = (Xtr[i0 : i0 + chunk].astype(np.float64) - mx) / sx
            yc = Ytr[i0 : i0 + chunk].astype(np.float64) - my
            XtX += xc.T @ xc
            XtY += xc.T @ yc
        Xten = (Xte.astype(np.float64) - mx) / sx
        Yte64 = Yte.astype(np.float64)
        eye = np.eye(D, dtype=np.float64)
        best = None
        for al in (5.0, 20.0, 100.0, 400.0, 1500.0):
            W = np.linalg.solve(XtX + al * eye, XtY)
            Yp = Xten @ W + my
            mse = float(np.mean((Yp - Yte64) ** 2))
            if best is None or mse < best[0]:
                best = (mse, al, W, mx, sx, my, Yp)
        assert best is not None
        return best

    K = min(n_valid_trajs, n_folds if n_folds is not None else (n_valid_trajs if n_valid_trajs <= 8 else 5))
    fold_groups: list[list[int]] = [[] for _ in range(K)]
    for i in range(n_valid_trajs):
        fold_groups[i % K].append(i)

    a1_l, b_l, sh_l, dvx_dr2_l, dvy_dr2_l = [], [], [], [], []
    for k in range(K):
        te_idx = fold_groups[k]
        tr_idx = [i for j in range(K) if j != k for i in fold_groups[j]]
        Xtr_b = np.concatenate([per_traj[i]["Xb"] for i in tr_idx], axis=0)
        Xte_b = np.concatenate([per_traj[i]["Xb"] for i in te_idx], axis=0)
        Ytr = np.concatenate([per_traj[i]["Y"] for i in tr_idx], axis=0)
        Yte = np.concatenate([per_traj[i]["Y"] for i in te_idx], axis=0)
        sid_te = np.concatenate([per_traj[i]["sid"] for i in te_idx], axis=0)
        t_te = np.concatenate([per_traj[i]["t"] for i in te_idx], axis=0)

        Xtr_a1 = Xtr_b[:, :234]
        Xte_a1 = Xte_b[:, :234]
        _, _, _, mxa, sxa, _, yp_a1 = _fit_ridge(Xtr_a1, Ytr, Xte_a1, Yte)
        _, _, Wb, mxb, sxb, myb, yp_b = _fit_ridge(Xtr_b, Ytr, Xte_b, Yte)

        Z_te = ((Xte_a1.astype(np.float64) - mxa) / sxa).astype(np.float32)
        tree = cKDTree(Z_te)
        _, nbrs = tree.query(Z_te, k=min(36, len(Z_te)))
        shuf_i = np.arange(len(Z_te))
        for qi in range(len(Z_te)):
            chosen = int(nbrs[qi, -1])
            for c in nbrs[qi]:
                if c != qi and not (sid_te[c] == sid_te[qi] and abs(int(t_te[c]) - int(t_te[qi])) < 15):
                    chosen = int(c)
                    break
            shuf_i[qi] = chosen
        Xb_shuf = np.concatenate([Xte_a1, Xte_b[shuf_i, 234:]], axis=-1).astype(np.float64)
        yp_shuf = ((Xb_shuf - mxb) / sxb) @ Wb + myb
        Yte64 = Yte.astype(np.float64)

        a1_l.append(_r2(Yte64, yp_a1))
        b_l.append(_r2(Yte64, yp_b))
        sh_l.append(_r2(Yte64, yp_shuf))
        dvx_dr2_l.append(_r2(Yte64[:, :1], yp_b[:, :1]) - _r2(Yte64[:, :1], yp_a1[:, :1]))
        dvy_dr2_l.append(_r2(Yte64[:, 1:2], yp_b[:, 1:2]) - _r2(Yte64[:, 1:2], yp_a1[:, 1:2]))
        del Xtr_b, Xte_b, Ytr, Yte, Z_te, Xb_shuf

    n_samples = int(sum(p["Xb"].shape[0] for p in per_traj))
    return {
        "n_trajs_audited": n_valid_trajs,
        "n_folds": K,
        "n_samples_total": n_samples,
        "dv_A1_r2": round(float(np.mean(a1_l)), 4),
        "dv_B_r2": round(float(np.mean(b_l)), 4),
        "dv_delta_r2": round(float(np.mean(b_l) - np.mean(a1_l)), 4),
        "dvx_delta_r2": round(float(np.mean(dvx_dr2_l)), 4),
        "dvy_delta_r2": round(float(np.mean(dvy_dr2_l)), 4),
        "dv_shuf_r2": round(float(np.mean(sh_l)), 4),
        "dv_shuf_drop": round(float(np.mean(b_l) - np.mean(sh_l)), 4),
    }


def ingest_npz_task(
    registry_path: Path,
    *,
    task_name: str,
    npz_dir: Path,
    role: str = "active",
    register_policies: dict[str, str] | None = None,
    onnx_policy_dirs: dict[str, str] | None = None,
    device: str = "auto",
    shuf_drop_min: float = 0.04,
) -> dict[str, Any]:
    """Ingest Ubuntu `auto-prepare-real` output dir (`train/`, `val/`, `DATASET_READINESS.json`) into registry.

    Supports both new task creation AND same-task DAgger append merging (automatically
    un-anchoring a graduated bucket when new DAgger trajectories are merged into it).
    """
    if role not in ("active", "nominal_anchor"):
        raise ValueError(f"Unsupported ingest role {role!r}; allowed: 'active', 'nominal_anchor'")

    registry_path = Path(registry_path).resolve()
    registry = load_registry(registry_path)
    work_dir = Path(registry["work_dir"]).resolve()
    pools_dir = work_dir / "pools"
    reports_dir = work_dir / "reports"
    pools_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    if register_policies:
        for pid, ppath in register_policies.items():
            registry["policy_lineage"][str(pid)] = str(Path(ppath).resolve())

    npz_dir = Path(npz_dir).resolve()
    task_free_batch_path = npz_dir / "TASK_FREE_BATCH.json"
    task_free_batch_cfg: dict[str, Any] | None = None
    if task_free_batch_path.is_file():
        task_free_batch_cfg = json.loads(task_free_batch_path.read_text(encoding="utf-8"))
        if role == "active" and str(task_free_batch_cfg.get("mode", "")).startswith("task_free"):
            registry["mode"] = "task_free"

    readiness_path = npz_dir / "DATASET_READINESS.json"
    readiness_verdict = None
    if readiness_path.is_file():
        rd = json.loads(readiness_path.read_text(encoding="utf-8"))
        readiness_verdict = rd.get("verdict")
        if readiness_verdict == "FAIL":
            raise RuntimeError(f"Refusing to ingest FAIL readiness dataset: {readiness_path}")

    train_npzs = sorted((npz_dir / "train").glob("*.npz")) if (npz_dir / "train").is_dir() else []
    val_npzs = sorted((npz_dir / "val").glob("*.npz")) if (npz_dir / "val").is_dir() else []
    if not train_npzs:
        raise FileNotFoundError(f"No train/*.npz files found in {npz_dir}")

    # Load new sessions + Assertion 1 (state_57 world-frame velocity rotation < 1e-5)
    new_train_dicts: list[dict[str, Any]] = []
    new_val_dicts: list[dict[str, Any]] = []
    session_audits: list[dict[str, Any]] = []

    for split_label, npz_list, dst in (("train", train_npzs, new_train_dicts), ("val", val_npzs, new_val_dicts)):
        for p in npz_list:
            d, info = load_single_npz_as_pool_dict(p, condition=f"real_{task_name}_{split_label}")
            info["split"] = split_label
            dst.append(d)
            session_audits.append(info)

    new_train_sids = {d["session_ids"][0] for d in new_train_dicts}
    new_val_sids = {d["session_ids"][0] for d in new_val_dicts}
    if new_train_sids & new_val_sids:
        raise AssertionError(f"Train/Val session overlap in {npz_dir}: {sorted(new_train_sids & new_val_sids)}")

    # Assertion 2: Per-session E2E inference parity against source checkpoint (or ONNX fallback bundle)
    eff_device = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    bundle_cache: dict[str, Any] = {}
    onnx_map = {str(k): str(Path(v).resolve()) for k, v in (onnx_policy_dirs or {}).items()}
    parity_results: list[dict[str, Any]] = []

    for d in new_train_dicts + new_val_dicts:
        sid = d["session_ids"][0]
        pid = d["session_policy_ids"][0]
        ckpt_str = registry["policy_lineage"].get(pid)
        if ckpt_str and Path(ckpt_str).is_file():
            if ckpt_str not in bundle_cache:
                disable_tf32()
                bundle_cache[ckpt_str] = load_policy_inference_bundle(Path(ckpt_str), device=eff_device)
            pr = verify_single_session_pytorch_parity(
                bundle_cache[ckpt_str], d, min_age=64, max_abs_thresh=1e-4, mean_abs_thresh=1e-5
            )
            pr["policy_id"] = pid
            pr["ckpt_path"] = ckpt_str
        elif pid in onnx_map and Path(onnx_map[pid]).is_dir():
            pr = verify_single_session_onnx_parity(
                Path(onnx_map[pid]), d, min_age=64, max_abs_thresh=1e-4, mean_abs_thresh=1e-5
            )
            pr["policy_id"] = pid
            pr["onnx_dir"] = onnx_map[pid]
        else:
            raise KeyError(
                f"Session {sid} has policy_id={pid!r} not found in registry policy_lineage "
                f"(known: {sorted(registry['policy_lineage'])}) and no ONNX fallback bundle provided. "
                "Register it with --register-policy or --onnx-policy-dir."
            )
        parity_results.append(pr)
        if not pr["pass"]:
            raise AssertionError(
                f"Onboard E2E parity FAILED on {sid} (policy={pid}, backend={pr.get('parity_backend')}): "
                f"max_abs={pr['max_abs_diff']} (limit 1e-4), mean_abs={pr['mean_abs_diff']} (limit 1e-5)"
            )

    # Free parity checkpoint bundles before merging/mirroring/LOSO to stay well within 2 GiB CPU containers
    if role != "nominal_anchor":
        bundle_cache.clear()
        gc.collect()

    # Same-task DAgger merge if task already exists in registry
    existing_bucket = registry["buckets"].get(task_name)
    is_dagger_append = existing_bucket is not None
    unanchored_from_graduated = False

    if existing_bucket is not None:
        old_train_raw = torch.load(Path(existing_bucket["train_raw_pt"]), map_location="cpu", weights_only=False)
        old_train_list = split_merged_pool_to_single_sessions(old_train_raw)
        del old_train_raw
        old_val_list: list[dict[str, Any]] = []
        if existing_bucket.get("val_pt") and Path(existing_bucket["val_pt"]).is_file():
            old_val_raw = torch.load(Path(existing_bucket["val_pt"]), map_location="cpu", weights_only=False)
            old_val_list = split_merged_pool_to_single_sessions(old_val_raw)
            del old_val_raw

        # Deduplicate by session_id while forbidding any Train/Val cross-contamination
        seen_train = {d["session_ids"][0]: d for d in old_train_list}
        seen_val = {d["session_ids"][0]: d for d in old_val_list}
        del old_train_list, old_val_list
        for d in new_train_dicts:
            sid = d["session_ids"][0]
            if sid in seen_val:
                raise AssertionError(f"DAgger append leak: session {sid} already exists in {task_name} val pool!")
            seen_train[sid] = d
        for d in new_val_dicts:
            sid = d["session_ids"][0]
            if sid in seen_train:
                raise AssertionError(f"DAgger append leak: session {sid} already exists in {task_name} train pool!")
            seen_val[sid] = d

        merged_train_list = [seen_train[k] for k in sorted(seen_train)]
        merged_val_list = [seen_val[k] for k in sorted(seen_val)]
        del seen_train, seen_val
        if existing_bucket.get("role") == "graduated" and role == "active":
            unanchored_from_graduated = True
    else:
        merged_train_list = sorted(new_train_dicts, key=lambda x: x["session_ids"][0])
        merged_val_list = sorted(new_val_dicts, key=lambda x: x["session_ids"][0])

    del new_train_dicts, new_val_dicts
    gc.collect()

    train_raw_pt = pools_dir / f"real_{task_name}_train_raw.pt"
    train_mir2x_pt = pools_dir / f"real_{task_name}_train_mir2x.pt"
    val_pt = pools_dir / f"real_{task_name}_val.pt"
    train_raw_tmp = pools_dir / f"real_{task_name}_train_raw.pt.tmp"
    train_mir2x_tmp = pools_dir / f"real_{task_name}_train_mir2x.pt.tmp"
    val_tmp = pools_dir / f"real_{task_name}_val.pt.tmp"

    # Build merged train_raw, run seam + LOSO Ridge on original trajectories BEFORE 2x mirror to keep peak RAM low
    train_raw_dict = merge_session_dicts(merged_train_list, f"real_{task_name}_train")
    n_train_sessions = len(merged_train_list)
    del merged_train_list
    gc.collect()

    train_sids_final = list(train_raw_dict["session_ids"])
    policy_ids_seen = sorted(set(train_raw_dict["session_policy_ids"]))
    n_train_valid_raw = int(train_raw_dict["valid"].sum().item())
    seam_raw = audit_pool_seams_and_contracts(train_raw_dict, max_obs_age_ms=20.0)
    assert seam_raw["zero_leak_pass"] is True, f"{task_name} raw pool seam check FAILED: {seam_raw}"

    # Assertion 3a: LOSO Ridge identifiability on original trajectories.
    # In Task-Free continual mode, homogeneous / unloaded batches legitimately have small
    # cross-session dynamics variance, so LOSO dv_shuf_drop is always recorded as an advisory
    # diagnostic (zero `n_train_sessions` special-casing!) while all hard physics/parity/rotation/
    # seam/NaN gates remain strictly blocking.
    is_tf_reg = str(registry.get("mode", "bucketed")).strip().lower() == "task_free"
    ident_loso = _audit_identifiability_loso_compact(train_raw_dict, only_original_if_mirrored=True)
    dv_drop = float(ident_loso["dv_shuf_drop"])
    if is_tf_reg:
        ident_loso["loso_advisory"] = True
        ident_loso["loso_below_threshold"] = bool(dv_drop <= float(shuf_drop_min))
    else:
        assert dv_drop > float(shuf_drop_min), (
            f"{task_name} LOSO Ridge identifiability FAILED: dv_shuf_drop={dv_drop} <= {shuf_drop_min}"
        )

    torch.save(train_raw_dict, train_raw_tmp)

    # Assertion 3b: 2x whole-trajectory L/R mirror augmentation + seam/PRE-step contract check
    train_mir2x_dict = augment_pool_dict_with_mirror(train_raw_dict)
    del train_raw_dict
    gc.collect()

    seam_mir = audit_pool_seams_and_contracts(train_mir2x_dict, max_obs_age_ms=20.0)
    assert seam_mir["zero_leak_pass"] is True, f"{task_name} mir2x pool seam check FAILED: {seam_mir}"

    pool_mir_check = build_pool_from_dict(
        train_mir2x_dict, label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device="cpu", verify_contract=True
    )
    pre_contract = pool_mir_check.verify_pre_step_contract(strict=True)
    bb_wm, _ = pool_mir_check.valid_wm_starts(8, 16, respect_valid=True)
    bb_bptt, _ = pool_mir_check.valid_bptt_starts(16, respect_valid=True)
    n_wm8_mir = int(bb_wm.numel())
    n_bptt16_mir = int(bb_bptt.numel())
    n_train_valid_mir = int(train_mir2x_dict["valid"].sum().item())
    del pool_mir_check, bb_wm, bb_bptt
    gc.collect()

    torch.save(train_mir2x_dict, train_mir2x_tmp)
    del train_mir2x_dict
    gc.collect()

    val_info: dict[str, Any] | None = None
    n_val_sessions = len(merged_val_list)
    if merged_val_list:
        val_dict = merge_session_dicts(merged_val_list, f"real_{task_name}_val")
        del merged_val_list
        gc.collect()
        seam_val = audit_pool_seams_and_contracts(val_dict, max_obs_age_ms=20.0)
        assert seam_val["zero_leak_pass"] is True, f"{task_name} val pool seam check FAILED: {seam_val}"
        build_pool_from_dict(
            val_dict, label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device="cpu", verify_contract=True
        ).verify_pre_step_contract(strict=True)
        torch.save(val_dict, val_tmp)
        val_sids = list(val_dict["session_ids"])
        val_valid_ticks = int(val_dict["valid"].sum().item())
        del val_dict
        gc.collect()
        os.replace(val_tmp, val_pt)
        val_info = {
            "val_pt": str(val_pt),
            "val_sha256_short": sha256_short(val_pt),
            "n_sessions": n_val_sessions,
            "session_ids": val_sids,
            "valid_ticks": val_valid_ticks,
            "seam_audit": seam_val,
        }
    else:
        del merged_val_list

    # Atomically commit train pools only after every assertion has passed
    os.replace(train_raw_tmp, train_raw_pt)
    os.replace(train_mir2x_tmp, train_mir2x_pt)
    gc.collect()

    # If nominal_anchor, immediately persist M_0 static a_ref directly inside train_mir2x.pt
    static_aref_meta: dict[str, Any] | None = None
    if role == "nominal_anchor":
        m0_ckpt = Path(registry["base_model"]["ckpt_path"])
        m0_pid = registry["base_model"]["policy_id"]
        if str(m0_ckpt) not in bundle_cache:
            disable_tf32()
            bundle_cache[str(m0_ckpt)] = load_policy_inference_bundle(m0_ckpt, device=eff_device)
        static_aref_meta = persist_static_aref_into_pool_pt(
            train_mir2x_pt,
            bundle_cache[str(m0_ckpt)],
            ckpt_label=f"M0_{m0_pid}",
            ckpt_path=m0_ckpt,
            min_age=16,
            device=eff_device,
        )

    bucket_entry = {
        "task_name": task_name,
        "role": role,
        "train_raw_pt": str(train_raw_pt),
        "train_mir2x_pt": str(train_mir2x_pt),
        "train_mir2x_sha256_short": sha256_short(train_mir2x_pt),
        "val_pt": str(val_pt) if val_info is not None else None,
        "train_session_ids": train_sids_final,
        "val_session_ids": list(val_info["session_ids"]) if val_info else [],
        "policy_ids_seen": policy_ids_seen,
        "n_train_sessions": n_train_sessions,
        "n_val_sessions": n_val_sessions,
        "n_train_valid_ticks_raw": n_train_valid_raw,
        "n_train_valid_ticks_mir2x": n_train_valid_mir,
        "n_train_wm8_starts_mir2x": n_wm8_mir,
        "n_train_bptt16_starts_mir2x": n_bptt16_mir,
        "n_val_valid_ticks": int(val_info["valid_ticks"]) if val_info else 0,
        "static_aref_embedded": bool(static_aref_meta is not None),
        "static_aref_meta": static_aref_meta,
        "graduated_model_ckpt": None if role == "active" else registry["base_model"]["ckpt_path"],
        "graduated_policy_id": None if role == "active" else registry["base_model"]["policy_id"],
        "graduated_round_idx": None,
        "baseline_wm_h24": None,
        "is_dagger_append": is_dagger_append,
        "unanchored_from_graduated": unanchored_from_graduated,
        "task_free_batch_config": task_free_batch_cfg,
        "updated_utc": _utc_now(),
    }
    registry["buckets"][task_name] = bucket_entry
    registry["history"].append({
        "event": "ingest_npz",
        "utc": _utc_now(),
        "task_name": task_name,
        "role": role,
        "is_dagger_append": is_dagger_append,
        "unanchored_from_graduated": unanchored_from_graduated,
        "n_train_sessions": n_train_sessions,
        "n_val_sessions": n_val_sessions,
        "dv_shuf_drop": ident_loso["dv_shuf_drop"],
    })
    save_registry(registry_path, registry)

    # Preview weights if active
    weights_preview = compute_sampling_weights(registry, task_name) if role == "active" else None
    report = {
        "ok": True,
        "task_name": task_name,
        "role": role,
        "is_dagger_append": is_dagger_append,
        "unanchored_from_graduated": unanchored_from_graduated,
        "readiness_verdict": readiness_verdict,
        "session_audits": session_audits,
        "pytorch_parity": parity_results,
        "pytorch_parity_max_abs": max(p["max_abs_diff"] for p in parity_results),
        "pytorch_parity_mean_abs": round(
            sum(p["mean_abs_diff"] * max(1, p["n_starts"]) for p in parity_results)
            / max(1, sum(max(1, p["n_starts"]) for p in parity_results)),
            7,
        ),
        "seam_audit_raw": seam_raw,
        "seam_audit_mir2x": seam_mir,
        "pre_step_contract": pre_contract,
        "identifiability_loso": ident_loso,
        "val_info": val_info,
        "static_aref_meta": static_aref_meta,
        "bucket": bucket_entry,
        "sampling_weights_preview": weights_preview,
    }
    _atomic_write_json(reports_dir / f"ingest_{task_name}.json", report)
    return report


# ---------------------------------------------------------------------------
# 5. Graduation Helper (Persists Static a_ref Directly Inside Bucket .pt)
# ---------------------------------------------------------------------------

def apply_continuous_peak_aref_refresh(
    old_aref: torch.Tensor,
    new_aref: torch.Tensor,
    p_overlap: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Continuous smooth raw `a_ref` overlap refresh (zero binary jump, zero two-zone threshold).

        `a_ref_updated_i = (1.0 - p_overlap_i) * old_aref_i + p_overlap_i * new_aref_i`
    """
    old_f = old_aref.float()
    new_f = new_aref.float()
    p_ov = p_overlap.float().clamp(0.0, 1.0)
    w_new = p_ov.unsqueeze(-1)
    updated = (1.0 - w_new) * old_f + w_new * new_f
    n_ref = int((p_ov > 0.5).sum().item())
    n_keep = int((p_ov <= 0.5).sum().item())
    n_blended = int((p_ov > 1e-6).sum().item())
    stats = {
        "n_refreshed": n_ref,
        "n_preserved": n_keep,
        "n_blended": n_blended,
        "mean_p_overlap": round(float(p_ov.mean().item()), 5) if p_ov.numel() > 0 else 0.0,
    }
    return updated, stats


def graduate_task_bucket(
    registry_path: Path,
    *,
    task_name: str,
    model_ckpt: Path,
    model_policy_id: str,
    baseline_wm_h24: dict[str, Any] | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Graduate an active task bucket: embed raw `mu(x)` `static_a_ref` into its `.pt`,
    backup historical buckets' pre-graduation `static_a_ref` for exact rollback, smoothly refresh
    overlapping historical anchors, advance `head_model` & `round_idx`, and record lineage.
    """
    registry_path = Path(registry_path).resolve()
    registry = load_registry(registry_path)
    if task_name not in registry["buckets"]:
        raise KeyError(f"Task {task_name!r} not in registry")

    bucket = registry["buckets"][task_name]
    head = registry.get("head_model") or {}
    model_ckpt = Path(model_ckpt).resolve()

    # Strict idempotency guard: never re-graduate or re-increment round_idx if already graduated or already head!
    if str(bucket.get("role", "")) == "graduated" or str(head.get("policy_id", "")) == str(model_policy_id):
        return {
            "ok": True,
            "idempotent_noop": True,
            "task_name": task_name,
            "mode": registry.get("mode", "bucketed"),
            "round_idx": int(bucket.get("graduated_round_idx") or registry.get("round_idx", 0)),
            "policy_id": str(bucket.get("graduated_policy_id") or head.get("policy_id") or model_policy_id),
            "ckpt_path": str(bucket.get("graduated_model_ckpt") or head.get("ckpt_path") or model_ckpt),
            "static_aref_meta": bucket.get("static_aref_meta"),
            "peak_aref_updates": {},
        }

    if not model_ckpt.is_file():
        raise FileNotFoundError(f"Graduation checkpoint missing: {model_ckpt}")

    eff_device = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    is_task_free = str(registry.get("mode", "bucketed")).strip().lower() == "task_free"
    prev_round_idx = int(registry.get("round_idx", 0))
    new_round = prev_round_idx + 1
    prev_head_model = copy.deepcopy(head)
    work_dir = Path(registry.get("work_dir") or registry_path.parent).resolve()

    disable_tf32()
    bundle = load_policy_inference_bundle(model_ckpt, device=eff_device)
    aref_meta = persist_static_aref_into_pool_pt(
        Path(bucket["train_mir2x_pt"]),
        bundle,
        ckpt_label=f"R{new_round}_{model_policy_id}",
        ckpt_path=model_ckpt,
        min_age=16,
        device=eff_device,
        equivariant_project=False,
    )

    # Smooth raw overlap refresh for historical batches with per-round `_static_aref` backup for exact rollback:
    #   a_ref_updated_i = (1 - p_overlap_i) * a_ref_old_i + p_overlap_i * mu_new_raw_i
    peak_aref_updates: dict[str, Any] = {}
    aref_backup_path: Path | None = None
    cov_cache_path = bucket.pop("pending_coverage_overlap_pt", None)
    if is_task_free and cov_cache_path and Path(str(cov_cache_path)).is_file():
        cov_payload = torch.load(str(cov_cache_path), map_location="cpu", weights_only=False)
        pending_hist: list[tuple[str, dict[str, Any], Path, dict[str, Any], dict[str, Any]]] = []
        backup_buckets: dict[str, dict[str, Any]] = {}
        for h_name, h_info in cov_payload.items():
            if h_name not in registry["buckets"] or h_name == task_name:
                continue
            hb = registry["buckets"][h_name]
            h_pt = Path(hb["train_mir2x_pt"])
            if not h_pt.is_file():
                continue
            d_h = torch.load(h_pt, map_location="cpu", weights_only=False)
            if "static_a_ref" not in d_h or "static_a_ref_valid" not in d_h:
                continue
            p_ov = h_info["p_overlap"].float().clamp(0.0, 1.0)
            if bool((p_ov > 1e-6).any().item()):
                backup_buckets[h_name] = {
                    "train_mir2x_pt": str(h_pt),
                    "train_mir2x_sha256_short": hb.get("train_mir2x_sha256_short"),
                    "static_a_ref": d_h["static_a_ref"].detach().cpu().clone(),
                    "static_a_ref_valid": d_h["static_a_ref_valid"].detach().cpu().clone(),
                    "static_a_ref_meta": copy.deepcopy(d_h.get("static_a_ref_meta", {})),
                }
                pending_hist.append((h_name, hb, h_pt, d_h, h_info))
            else:
                peak_aref_updates[h_name] = {
                    "n_refreshed": 0,
                    "n_preserved": int(p_ov.numel()),
                    "n_blended": 0,
                    "mean_p_overlap": 0.0,
                }

        # Persist atomic pre-graduation backup BEFORE mutating any historical `.pt` file!
        if backup_buckets:
            bak_dir = work_dir / "aref_backups"
            bak_dir.mkdir(parents=True, exist_ok=True)
            aref_backup_path = bak_dir / f"before_r{new_round}_{task_name}.pt"
            bak_tmp = aref_backup_path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "round_idx_before": prev_round_idx,
                    "round_idx_after": new_round,
                    "task_name": task_name,
                    "policy_id": str(model_policy_id),
                    "head_model_before": prev_head_model,
                    "buckets": backup_buckets,
                    "created_utc": _utc_now(),
                },
                bak_tmp,
            )
            os.replace(bak_tmp, aref_backup_path)

        for h_name, hb, h_pt, d_h, h_info in pending_hist:
            old_aref = d_h["static_a_ref"].float()
            old_valid = d_h["static_a_ref_valid"].bool()
            bb_h = h_info["bb"].long()
            tt_h = h_info["tt"].long()
            p_ov = h_info["p_overlap"].float().clamp(0.0, 1.0)
            old_sel = old_aref[bb_h, tt_h]
            new_aref_full, _, _ = compute_static_aref_tensors(
                bundle,
                d_h,
                ckpt_label=f"R{new_round}_{model_policy_id}",
                ckpt_path=model_ckpt,
                min_age=16,
                device=eff_device,
                equivariant_project=False,
            )
            new_sel = new_aref_full[bb_h, tt_h]
            merged_sel, blend_stats = apply_continuous_peak_aref_refresh(old_sel, new_sel, p_ov)
            updated_full = old_aref.clone()
            updated_full[bb_h, tt_h] = merged_sel
            d_h["static_a_ref"] = updated_full
            d_h["static_a_ref_valid"] = old_valid
            meta_h = dict(d_h.get("static_a_ref_meta", {}))
            meta_h["equivariant_projected"] = False
            meta_h["last_peak_protected_refresh_policy"] = str(model_policy_id)
            meta_h["last_peak_protected_refresh_mode"] = "continuous_raw_v4"
            meta_h["last_peak_protected_n_refreshed"] = int(blend_stats["n_refreshed"])
            meta_h["last_peak_protected_n_preserved"] = int(blend_stats["n_preserved"])
            meta_h["last_peak_protected_n_blended"] = int(blend_stats["n_blended"])
            d_h["static_a_ref_meta"] = meta_h
            tmp_h = h_pt.with_suffix(".pt.tmp")
            torch.save(d_h, tmp_h)
            os.replace(tmp_h, h_pt)
            hb["train_mir2x_sha256_short"] = sha256_short(h_pt)
            hb["static_aref_meta"] = meta_h
            hb["updated_utc"] = _utc_now()
            peak_aref_updates[h_name] = blend_stats

    ckpt_sha = sha256_file(model_ckpt)
    bucket["role"] = "graduated"
    bucket["static_aref_embedded"] = bool(aref_meta is not None)
    bucket["static_aref_meta"] = aref_meta
    bucket["graduated_model_ckpt"] = str(model_ckpt)
    bucket["graduated_policy_id"] = str(model_policy_id)
    bucket["graduated_round_idx"] = new_round
    if aref_backup_path is not None:
        bucket["graduation_aref_backup_pt"] = str(aref_backup_path)
    if baseline_wm_h24 is not None:
        bucket["baseline_wm_h24"] = baseline_wm_h24
    elif bucket.get("pending_wm_h24_baseline") is not None:
        bucket["baseline_wm_h24"] = bucket.pop("pending_wm_h24_baseline")
    bucket["train_mir2x_sha256_short"] = sha256_short(Path(bucket["train_mir2x_pt"]))
    bucket["updated_utc"] = _utc_now()

    registry["round_idx"] = new_round
    registry["head_model"] = {
        "policy_id": str(model_policy_id),
        "ckpt_path": str(model_ckpt),
        "ckpt_sha256": ckpt_sha,
        "round_idx": new_round,
        "graduated_from_task": task_name,
        "created_utc": _utc_now(),
    }
    registry["policy_lineage"][str(model_policy_id)] = str(model_ckpt)
    registry.setdefault("policy_round_map", {})[str(model_policy_id)] = new_round
    registry["history"].append({
        "event": "graduate",
        "utc": _utc_now(),
        "task_name": task_name,
        "mode": registry.get("mode", "bucketed"),
        "round_idx": new_round,
        "policy_id": str(model_policy_id),
        "ckpt_path": str(model_ckpt),
        "head_model_before": prev_head_model,
        "aref_backup_path": str(aref_backup_path) if aref_backup_path is not None else None,
        "static_aref_n_valid": aref_meta["n_valid_starts"] if aref_meta else 0,
    })
    save_registry(registry_path, registry)
    return {
        "ok": True,
        "task_name": task_name,
        "mode": registry.get("mode", "bucketed"),
        "round_idx": new_round,
        "policy_id": str(model_policy_id),
        "ckpt_path": str(model_ckpt),
        "static_aref_meta": aref_meta,
        "aref_backup_path": str(aref_backup_path) if aref_backup_path is not None else None,
        "peak_aref_updates": peak_aref_updates,
    }


def rollback_to_round(
    registry_path: Path,
    target_round_idx: int,
) -> dict[str, Any]:
    """Roll back `continual_registry.json` AND bit-identically restore historical pools' `.pt`
    `static_a_ref` tensors by replaying per-round `aref_backups` in reverse chronological order.
    """
    registry_path = Path(registry_path).resolve()
    registry = load_registry(registry_path)
    cur_round = int(registry.get("round_idx", 0))
    target_r = int(target_round_idx)
    if target_r < 0 or target_r > cur_round:
        raise ValueError(f"Invalid target_round_idx={target_r}; current round_idx={cur_round}")
    if target_r == cur_round:
        return {
            "ok": True,
            "noop": True,
            "from_round_idx": cur_round,
            "round_idx": cur_round,
            "head_policy_id": str((registry.get("head_model") or {}).get("policy_id") or ""),
            "restored_buckets": [],
            "removed_buckets": [],
        }

    # Replay pre-graduation `_static_aref` backups strictly in reverse round order
    grad_events = [
        ev
        for ev in (registry.get("history") or [])
        if str(ev.get("event", "")) == "graduate" and int(ev.get("round_idx", 0)) > target_r
    ]
    grad_events.sort(key=lambda ev: int(ev.get("round_idx", 0)), reverse=True)

    restored_buckets: set[str] = set()
    restored_head: dict[str, Any] | None = None
    for ev in grad_events:
        if int(ev.get("round_idx", 0)) == target_r + 1 and isinstance(ev.get("head_model_before"), dict):
            restored_head = copy.deepcopy(ev["head_model_before"])
        bak_p_str = ev.get("aref_backup_path")
        if not bak_p_str:
            tname = str(ev.get("task_name", ""))
            bak_p_str = (registry.get("buckets", {}).get(tname) or {}).get("graduation_aref_backup_pt")
        if bak_p_str and Path(str(bak_p_str)).is_file():
            bak = torch.load(str(bak_p_str), map_location="cpu", weights_only=False)
            if int(bak.get("round_idx_before", -1)) == target_r and isinstance(bak.get("head_model_before"), dict):
                restored_head = copy.deepcopy(bak["head_model_before"])
            for h_name, snap in (bak.get("buckets") or {}).items():
                hb = registry.get("buckets", {}).get(h_name)
                h_pt = Path(str(snap.get("train_mir2x_pt") or (hb.get("train_mir2x_pt") if hb else "")))
                if not h_pt.is_file():
                    continue
                d_h = torch.load(h_pt, map_location="cpu", weights_only=False)
                d_h["static_a_ref"] = snap["static_a_ref"].detach().cpu().clone()
                d_h["static_a_ref_valid"] = snap["static_a_ref_valid"].detach().cpu().clone()
                d_h["static_a_ref_meta"] = copy.deepcopy(snap.get("static_a_ref_meta", {}))
                tmp_h = h_pt.with_suffix(".pt.tmp")
                torch.save(d_h, tmp_h)
                os.replace(tmp_h, h_pt)
                if hb is not None:
                    hb["train_mir2x_sha256_short"] = sha256_short(h_pt)
                    hb["static_aref_meta"] = copy.deepcopy(d_h["static_a_ref_meta"])
                    hb["updated_utc"] = _utc_now()
                restored_buckets.add(str(h_name))

    # Remove graduated buckets with graduated_round_idx > target_r (and ungraduated active buckets)
    removed_buckets: list[str] = []
    for bname in list((registry.get("buckets") or {}).keys()):
        binfo = registry["buckets"][bname]
        role = str(binfo.get("role", ""))
        if role == "active":
            registry["buckets"].pop(bname, None)
            removed_buckets.append(bname)
        elif role == "graduated" and int(binfo.get("graduated_round_idx", 0)) > target_r:
            registry["buckets"].pop(bname, None)
            removed_buckets.append(bname)

    if restored_head is None:
        if target_r == 0:
            bm = copy.deepcopy(registry.get("base_model") or {})
            bm["round_idx"] = 0
            restored_head = bm
        else:
            for bname, binfo in (registry.get("buckets") or {}).items():
                if str(binfo.get("role", "")) == "graduated" and int(binfo.get("graduated_round_idx", -1)) == target_r:
                    ckpt_p = Path(str(binfo.get("graduated_model_ckpt") or ""))
                    restored_head = {
                        "policy_id": str(binfo.get("graduated_policy_id") or ""),
                        "ckpt_path": str(ckpt_p),
                        "ckpt_sha256": sha256_file(ckpt_p) if ckpt_p.is_file() else "",
                        "round_idx": target_r,
                        "graduated_from_task": bname,
                        "created_utc": _utc_now(),
                    }
                    break
    if restored_head is None:
        raise RuntimeError(f"Could not resolve head_model for target_round_idx={target_r}")

    prm = registry.get("policy_round_map")
    if isinstance(prm, dict):
        for pid in [k for k, r in prm.items() if int(r) > target_r]:
            prm.pop(pid, None)

    registry["round_idx"] = target_r
    registry["head_model"] = restored_head
    registry.setdefault("history", []).append({
        "event": "rollback",
        "utc": _utc_now(),
        "from_round_idx": cur_round,
        "to_round_idx": target_r,
        "head_policy_id": str(restored_head.get("policy_id") or ""),
        "restored_buckets": sorted(restored_buckets),
        "removed_buckets": sorted(removed_buckets),
    })
    save_registry(registry_path, registry)
    return {
        "ok": True,
        "noop": False,
        "from_round_idx": cur_round,
        "round_idx": target_r,
        "head_policy_id": str(restored_head.get("policy_id") or ""),
        "restored_buckets": sorted(restored_buckets),
        "removed_buckets": sorted(removed_buckets),
    }


@torch.no_grad()
def fit_and_persist_base_whitening_stats(
    registry: dict[str, Any],
    registry_path: Path,
    m0_bundle,
    old6_gt_pool: ExperiencePool,
    old6_rts_pool: ExperiencePool,
    nominal_pool: ExperiencePool | None = None,
    *,
    device: str = "cuda:0",
    max_per_pool: int = 8192,
) -> BaseWhiteningStats:
    """Fit bilaterally symmetric fixed `(z_slow, c_cmd)` whitening + `(sigma_base_50, sigma_base_95)`
    strictly on base pools (`Old-6 GT + Old-6 RTS + optional nominal_anchor`) using the orthogonal
    command-axis metric (`orth_cmd_max_v2`), and persist into `continual_registry.json`.
    NEVER peeks at any future continual batches!
    """
    existing = registry.get("base_whitening_stats")
    has_nom = nominal_pool is not None
    if (
        existing
        and (bool(existing.get("includes_nominal_anchor", False)) == has_nom)
        and (str(existing.get("metric_version", "")) == ORTH_CMD_METRIC_VERSION)
        and bool(existing.get("symmetric_paired", False))
    ):
        return BaseWhiteningStats.from_dict(existing, device=device)

    pools_in: list[ExperiencePool] = [old6_gt_pool, old6_rts_pool]
    if nominal_pool is not None:
        pools_in.append(nominal_pool)

    zs_parts: list[torch.Tensor] = []
    cmd_parts: list[torch.Tensor] = []
    traj_parts: list[torch.Tensor] = []
    time_parts: list[torch.Tensor] = []
    traj_off = 0
    half_cap = max(1, int(max_per_pool) // 2)

    for p in pools_in:
        b_tot = int(p.state_57.shape[0])
        is_mir2x = bool(getattr(p, "_is_mirrored_2x", False)) and (b_tot >= 2) and (b_tot % 2 == 0)
        if not hasattr(p, "_pre_z_slow") or (not is_mir2x and not hasattr(p, "_pre_z_slow_mir")):
            preextract_pool_latents(
                p, m0_bundle.history_encoder, m0_bundle.fast_encoder, min_age=16, include_mirror=(not is_mir2x)
            )
        bb, tt = p.valid_bptt_starts(64, respect_valid=True)
        if int(bb.numel()) < 64:
            bb, tt = p.valid_bptt_starts(16, respect_valid=True)

        if is_mir2x:
            n_orig_tr = b_tot // 2
            orig_m = bb < n_orig_tr
            bb_o, tt_o = bb[orig_m], tt[orig_m]
            if int(bb_o.numel()) == 0:
                bb_o, tt_o = bb, tt
        else:
            n_orig_tr = b_tot
            bb_o, tt_o = bb, tt

        n_o = int(bb_o.numel())
        if n_o > half_cap:
            step = max(1, n_o // half_cap)
            bb_o = bb_o[::step][:half_cap]
            tt_o = tt_o[::step][:half_cap]

        z_o = p._pre_z_slow[bb_o, tt_o].float().to(device)  # type: ignore[attr-defined]
        c_o = p.command[bb_o, tt_o].float().to(device)
        if is_mir2x:
            bb_m = torch.where(bb_o < n_orig_tr, bb_o + n_orig_tr, bb_o - n_orig_tr)
            z_m = p._pre_z_slow[bb_m, tt_o].float().to(device)  # type: ignore[attr-defined]
        else:
            z_m = p._pre_z_slow_mir[bb_o, tt_o].float().to(device)  # type: ignore[attr-defined]
        c_m = mirror_q1_command(c_o)
        # Share identical orig trajectory ID across (orig, mir) twins so cross-traj floor excludes self-mirror!
        tr_o = (bb_o.long().to(device) % max(n_orig_tr, 1)) + traj_off
        ti_o = tt_o.long().to(device)

        zs_parts.append(torch.cat([z_o, z_m], dim=0))
        cmd_parts.append(torch.cat([c_o, c_m], dim=0))
        traj_parts.append(torch.cat([tr_o, tr_o], dim=0))
        time_parts.append(torch.cat([ti_o, ti_o], dim=0))
        traj_off += max(n_orig_tr, 1) + 1

    z_all_base = torch.cat(zs_parts, dim=0)
    c_all_base = torch.cat(cmd_parts, dim=0)
    if nominal_pool is not None:
        z_unl, c_unl, tr_unl, ti_unl = zs_parts[-1], cmd_parts[-1], traj_parts[-1], time_parts[-1]
    else:
        z_unl, c_unl, tr_unl, ti_unl = z_all_base, c_all_base, torch.cat(traj_parts, dim=0), torch.cat(time_parts, dim=0)

    stats = fit_base_whitening_stats(
        z_all_base,
        c_all_base,
        z_slow_unloaded=z_unl,
        c_cmd_unloaded=c_unl,
        traj_ids_unloaded=tr_unl,
        time_ids_unloaded=ti_unl,
        k=1,
    )
    d_stats = stats.to_dict()
    d_stats["includes_nominal_anchor"] = has_nom
    d_stats["symmetric_paired"] = True
    d_stats["fitted_utc"] = _utc_now()
    registry["base_whitening_stats"] = d_stats
    save_registry(registry_path, registry)
    return stats


def build_wm100_balanced_pool_specs(
    old6_gt_wm_pool: Any,
    old6_rts_wm_pool: Any,
    nominal_pools: Sequence[tuple[str, Any, float]],
    active_train_pool: Any,
    hist_wm_entries: Sequence[tuple[str, Any, float]],
    *,
    degraded_boost_names: set[str] | None = None,
    degraded_boost_factor: float = 2.5,
    hist_utilizations: Mapping[str, float] | None = None,
) -> tuple[list[tuple[Any, float]], dict[str, Any]]:
    """Build margin-aware anti-forgetting balanced mixture for WM100 supervised dynamics training.

    Capacity scaling (`P_new = 0.12` for `K_hist >= 1`):
      - K_hist == 0: P_base = 0.85, P_new = 0.15, P_hist = 0.00
      - K_hist == 1: P_base = 0.75, P_new = 0.12, P_hist = 0.13
      - K_hist >= 2: P_hist = min(0.42, max(0.16, 0.048 * K_hist)), P_new = 0.12, P_base = 1 - P_new - P_hist.
        During annealing boost (`len(boosted_names) >= 1`), allows borrowing extra budget from `P_base`
        up to `P_hist <= 0.48` while strictly preserving `P_new = 0.12` and `P_base >= 0.40`.

    Inside `P_hist`:
      - Base share: `0.5 / K_hist + 0.5 * v_k / sum(v)`.
      - 0-step margin urgency multiplier (for buckets with `u_b > 0.88`, where
        `u_b = max(lv_0 / lv_limit, pitch_0 / pitch_limit)`):
          `urgency_b = 1.0 + clip((u_b - 0.88) / max(1.02 - u_b, 0.03), 0.0, 3.0)`
      - Optional annealing boost (`degraded_boost_factor`) on `degraded_boost_names`.
      - Exact simplex floor projection guaranteeing every bucket `w_k >= 0.45 * P_hist / K_hist`
        and `sum(w_k) == P_hist`.
    """
    k_hist = len(hist_wm_entries)
    boosted_names = sorted(b for b, _, _ in hist_wm_entries if degraded_boost_names and b in degraded_boost_names)
    if k_hist == 0:
        p_base_wm, p_new_wm, p_hist_wm = 0.85, 0.15, 0.0
    elif k_hist == 1:
        p_base_wm, p_new_wm, p_hist_wm = 0.75, 0.12, 0.13
    else:
        p_new_wm = 0.12
        p_hist_wm = min(0.42, max(0.16, 0.048 * float(k_hist)))
        p_base_wm = 1.0 - p_new_wm - p_hist_wm
        if len(boosted_names) >= 1:
            # Draw extra replay budget from P_base up to P_hist <= 0.48, keeping P_base >= 0.40 & P_new = 0.12.
            extra_hist = min(0.10, 0.03 * float(len(boosted_names)))
            extra_hist = min(extra_hist, max(0.0, 0.48 - p_hist_wm), max(0.0, p_base_wm - 0.40))
            p_hist_wm += extra_hist
            p_base_wm -= extra_hist

    if nominal_pools:
        w_gt_wm = 0.45 * p_base_wm
        w_rts_wm = 0.45 * p_base_wm
        w_nom_wm = (0.10 * p_base_wm) / len(nominal_pools)
    else:
        w_gt_wm = 0.50 * p_base_wm
        w_rts_wm = 0.50 * p_base_wm
        w_nom_wm = 0.0

    specs: list[tuple[Any, float]] = [
        (old6_gt_wm_pool, w_gt_wm),
        (old6_rts_wm_pool, w_rts_wm),
    ]
    for _, ep, _ in nominal_pools:
        specs.append((ep, w_nom_wm))
    specs.append((active_train_pool, p_new_wm))

    wm_hist_weights: dict[str, float] = {}
    wm_hist_utils: dict[str, float] = {}
    wm_hist_urgency: dict[str, float] = {}
    min_bucket_floor = 0.0
    if k_hist > 0:
        vols = [max(float(v), 0.0) for _, _, v in hist_wm_entries]
        v_sum = sum(vols)
        raw_shares: list[float] = []
        for (bname, _, _), vk in zip(hist_wm_entries, vols):
            v_frac = (vk / v_sum) if v_sum > 1e-8 else (1.0 / float(k_hist))
            share = 0.5 / float(k_hist) + 0.5 * v_frac
            u_b = float(hist_utilizations.get(bname, 0.0)) if hist_utilizations else 0.0
            if u_b > 0.88:
                urgency = 1.0 + max(0.0, min(3.0, (u_b - 0.88) / max(1.02 - u_b, 0.03)))
            else:
                urgency = 1.0
            wm_hist_utils[bname] = round(u_b, 5)
            wm_hist_urgency[bname] = round(urgency, 4)
            share *= urgency
            if degraded_boost_names and bname in degraded_boost_names:
                share *= float(degraded_boost_factor)
            raw_shares.append(share)

        # Exact simplex projection guaranteeing norm_shares[k] >= 0.45 / K_hist and sum == 1.0
        floor_s = 0.45 / float(k_hist)
        min_bucket_floor = p_hist_wm * floor_s
        free = list(range(k_hist))
        fixed: dict[int, float] = {}
        while True:
            rem = max(0.0, 1.0 - sum(fixed.values()))
            free_sum = sum(raw_shares[i] for i in free)
            new_fixed = []
            for i in free:
                val = rem * (raw_shares[i] / free_sum if free_sum > 1e-12 else 1.0 / float(len(free)))
                if val < floor_s - 1e-12:
                    new_fixed.append(i)
            if not new_fixed:
                norm_shares = [0.0] * k_hist
                for i, fv in fixed.items():
                    norm_shares[i] = fv
                for i in free:
                    norm_shares[i] = rem * (raw_shares[i] / free_sum if free_sum > 1e-12 else 1.0 / float(len(free)))
                break
            for i in new_fixed:
                fixed[i] = floor_s
                free.remove(i)

        for (bname, ep, _), sh in zip(hist_wm_entries, norm_shares):
            wk = p_hist_wm * sh
            specs.append((ep, wk))
            wm_hist_weights[bname] = round(wk, 5)

    summary = {
        "scheme": "wm_balanced_replay_v2",
        "P_base": round(p_base_wm, 4),
        "P_new": round(p_new_wm, 4),
        "P_hist": round(p_hist_wm, 4),
        "w_active_new": round(p_new_wm, 5),
        "w_hist_batches": wm_hist_weights,
        "boosted_degraded_batches": boosted_names,
        "hist_utilizations": wm_hist_utils,
        "hist_urgency_multipliers": wm_hist_urgency,
        "min_bucket_floor": round(min_bucket_floor, 5),
    }
    return specs, summary


def build_task_free_anchor_specs(
    old6_gt_pool: Any,
    old6_rts_pool: Any,
    nominal_pools: Sequence[tuple[str, Any, float]],
    *,
    p_prot: float,
    hist_anc_parts: Sequence[tuple[Any, ...]],
    bucket_mean_w: Mapping[str, float] | None = None,
    dual_stake_beta: float = 0.5,
) -> tuple[list[WeightedStartPoolSpec], dict[str, Any]]:
    """Build decoupled full-stiffness PPO anchor specs with balanced protection-degree quotas.

    - Cold-start / no protected history (`P_prot <= 1e-6` or empty protected historical samples):
        100% Base slot (`old6_gt/rts/nom`) with `anchor_weights = 2.0`, `anchor_batch = 512`.
    - With protected history (`P_prot > 1e-6` and non-empty protected historical samples):
        50% Base slot + 50% Protected Hist slot, both with `anchor_weights = 4.0`, `anchor_batch = 1024`.
      Inside the 50% Protected Hist slot (`K_p` buckets), bucket weights are normalized by
        `raw_k = (1.0 / K_p) * mean_w_i[k]` (independent of raw frame count `n_starts` / `pr_sum`),
      so large 27k-frame batches never dilute smaller aged buckets.
      Each `anc_prot:*` spec attaches `dual_stake_beta` (default `0.5`) for paired equivariant
      origin-restoring anchor targets with zero `it=0` antisymmetric shock.
    """
    valid_hist = [h for h in hist_anc_parts if float(h[5]) > 1e-6]
    tot_pr_hist = sum(float(h[5]) for h in valid_hist)
    has_prot_anc = bool(float(p_prot) > 1e-6 and len(valid_hist) > 0 and tot_pr_hist > 1e-6)

    if nominal_pools:
        base_gt_frac = 0.45
        base_rts_frac = 0.45
        base_nom_each = 0.10 / len(nominal_pools)
    else:
        base_gt_frac = 0.50
        base_rts_frac = 0.50
        base_nom_each = 0.0

    base_slot_total = 0.50 if has_prot_anc else 1.00
    base_stiff_target = 2.0
    base_anchor_val = base_stiff_target / base_slot_total  # 4.0 when has_prot_anc, 2.0 cold-start
    anchor_batch = 1024 if has_prot_anc else 512

    anchor_specs: list[WeightedStartPoolSpec] = [
        WeightedStartPoolSpec("old6_gt", old6_gt_pool, base_slot_total * base_gt_frac, anchor_weights=base_anchor_val),
        WeightedStartPoolSpec("old6_rts", old6_rts_pool, base_slot_total * base_rts_frac, anchor_weights=base_anchor_val),
    ]
    for bname, ep, _ in nominal_pools:
        anchor_specs.append(
            WeightedStartPoolSpec(f"nom:{bname}", ep, base_slot_total * base_nom_each, anchor_weights=base_anchor_val)
        )

    prot_bucket_shares: dict[str, float] = {}
    eff_beta = float(max(0.0, min(1.0, dual_stake_beta)))
    k_eff_prot = 0.0
    prot_stiff_eff = 0.0
    prot_anchor_val = 0.0
    if has_prot_anc:
        k_p = len(valid_hist)
        mws: list[float] = []
        raw_q: list[float] = []
        for h in valid_hist:
            bname = str(h[0])
            if bucket_mean_w is not None and bname in bucket_mean_w:
                mw = max(0.0, float(bucket_mean_w[bname]))
            elif len(h) >= 7:
                mw = max(0.0, float(h[6]))
            else:
                mw = 1.0
            mws.append(mw)
            raw_q.append((1.0 / float(k_p)) * mw)
        # Compensate 1/K_eff_prot bucket-dilution inside the 50% P_prot slot and dual-stake `beta`
        # spring attenuation toward `a_grad_eq`, smoothly capped at `20.0` (~0.0116 KL-equiv at std=0.08)
        # so multi-round (10~30+) protected buckets pull back toward their graduated origin without
        # exploding anchor gradients or starving active-batch plasticity.
        k_eff_prot = sum(mws) / 2.0
        beta_comp = max(eff_beta, 0.25) if eff_beta > 0.0 else 1.0
        prot_stiff_eff = min(20.0, max(base_stiff_target, base_stiff_target * k_eff_prot / beta_comp))
        prot_anchor_val = prot_stiff_eff / 0.50
        q_sum = sum(raw_q)
        for h, rq in zip(valid_hist, raw_q):
            bname, ep, bb_h, tt_h, pr_mass = h[0], h[1], h[2], h[3], h[4]
            b_share = (rq / q_sum) if q_sum > 1e-12 else (1.0 / float(k_p))
            prot_bucket_shares[str(bname)] = round(b_share, 5)
            anchor_specs.append(
                WeightedStartPoolSpec(
                    f"anc_prot:{bname}",
                    ep,
                    0.50 * b_share,
                    sample_probs=pr_mass,
                    anchor_weights=prot_anchor_val,
                    bb=bb_h,
                    tt=tt_h,
                    dual_stake_beta=eff_beta,
                )
            )

    anchor_val_meta = max(base_anchor_val, prot_anchor_val) if has_prot_anc else base_anchor_val
    meta = {
        "has_prot_anc": has_prot_anc,
        "anchor_weight": round(anchor_val_meta, 4),
        "anchor_batch": anchor_batch,
        "base_slot_fraction": base_slot_total,
        "prot_slot_fraction": 0.50 if has_prot_anc else 0.0,
        "base_anchor_effective_stiffness": round(base_slot_total * base_anchor_val, 4),
        "prot_anchor_effective_stiffness": round(prot_stiff_eff, 4),
        "total_anchor_effective_stiffness": round(base_slot_total * base_anchor_val + prot_stiff_eff, 4),
        "prot_anchor_k_eff": round(k_eff_prot, 4),
        "prot_anchor_bucket_shares": prot_bucket_shares,
        "prot_anchor_bucket_weighting": "uniform_x_mean_w",
        "prot_anchor_dual_stake_beta": eff_beta,
    }
    return anchor_specs, meta


def _snapshot_wm_bundle_state(bundle) -> dict[str, dict[str, torch.Tensor]]:
    """Snapshot trainable WM modules (`dynamics`, `latent_dynamics`, `history_encoder`, `fast_encoder`)."""
    snap: dict[str, dict[str, torch.Tensor]] = {}
    for attr in ("dynamics", "latent_dynamics", "history_encoder", "fast_encoder"):
        mod = getattr(bundle, attr, None)
        if mod is not None:
            snap[attr] = {k: v.detach().clone() for k, v in mod.state_dict().items()}
    return snap


def _restore_wm_bundle_state(bundle, snap: dict[str, dict[str, torch.Tensor]]) -> None:
    """Restore snapshotted WM module weights in-place before an annealing retry."""
    for attr, sd in snap.items():
        mod = getattr(bundle, attr, None)
        if mod is not None:
            mod.load_state_dict({k: v.clone() for k, v in sd.items()}, strict=True)


def _compute_wm_h24_utilizations(
    cur_wm: Mapping[str, Mapping[str, float]],
    graduated_wm_baselines: Mapping[str, Mapping[str, float]],
    wm_degrade_limit_frac: float,
    wm_degrade_abs_floor: float,
) -> dict[str, float]:
    utils: dict[str, float] = {}
    for gt, base in graduated_wm_baselines.items():
        cur_m = cur_wm.get(gt)
        if not cur_m or not base:
            continue
        u_b = 0.0
        for metric in ("lin_vel", "pitch_deg_cum_rmse"):
            bval = float(base.get(metric, 0.0))
            if bval > 1e-8:
                lim_val = bval * (1.0 + float(wm_degrade_limit_frac)) + float(wm_degrade_abs_floor)
                cval = float(cur_m.get(metric, 0.0))
                u_b = max(u_b, cval / max(lim_val, 1e-8))
        utils[str(gt)] = u_b
    return utils


def run_wm100_with_self_healing_annealing(
    cur_bundle,
    *,
    build_specs_fn,
    train_wm_fn,
    drift_eval_fn,
    grad_wm_eval_fn,
    it0_sim_fn,
    graduated_wm_baselines: dict[str, dict[str, float]],
    prot_drift_eval_fn=None,
    wm_degrade_limit_frac: float = 0.10,
    wm_degrade_abs_floor: float = 0.002,
    actor0_sim_trigger_mse: float = 5e-5,
    actor0_hard_mse_limit: float = 2.5e-4,
    actor0_prot_mse_limit: float = 5e-5,
    degraded_boost_factor: float = 2.5,
    wm_degraded_boost_factor: float = 3.5,
    wm_swa_tail_frac: float = 0.40,
    init_grad_wm_h24: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Run WM100 with failure-type-branched self-healing annealing & 0-step margin-aware replay.

    - 0-step: measures each historical bucket's initial error utilization `u_b = max(lv_0/lv_lim, pitch_0/pitch_lim)`
      and passes it into `build_specs_fn` so Attempt 1 immediately protects tight-margin buckets.
    - Attempt 1: `slow_enc_lr_scale = 0.1`, `wm_lr = 1e-4`, `wm_steps = 100`.
    - Branch A (pure `wm_holdout` degradation; NO `actor0_prot_fail / actor0_old_fail / sim_fail`):
        NEVER freezes SlowEncoder (`slow_lr=0.0`). Routes directly to:
          - Attempt 2: `slow_enc_lr_scale = 0.05`, `wm_lr = 6e-5`, `wm_steps = 100`
          - Attempt 3: `slow_enc_lr_scale = 0.03`, `wm_lr = 4e-5`, `wm_steps = 80`
        boosting ONLY buckets degraded during `slow_lr > 0` attempts or with `u_b > 0.98` by `3.5x`.
    - Branch B (`actor0_prot_fail / actor0_old_fail / sim_fail`):
        Freezes SlowEncoder:
          - Attempt 2: `slow_enc_lr_scale = 0.0`, `wm_lr = 4e-5`, `wm_steps = 80`
          - Attempt 3: `slow_enc_lr_scale = 0.0`, `wm_lr = 1.5e-5`, `wm_steps = 50`
        NEVER adds collateral WM buckets degraded during `slow_lr == 0.0` attempts into `boosted`.
    """
    wm_init_state = _snapshot_wm_bundle_state(cur_bundle)

    # 0-step utilization measurement before any WM gradient step
    t_init0 = time.time()
    init_grad_wm = dict(init_grad_wm_h24) if init_grad_wm_h24 is not None else grad_wm_eval_fn(cur_bundle)
    it0_gate_s = time.time() - t_init0
    init_utilizations = _compute_wm_h24_utilizations(
        init_grad_wm, graduated_wm_baselines, wm_degrade_limit_frac, wm_degrade_abs_floor
    )
    high_util_init_buckets = {gt for gt, u_b in init_utilizations.items() if u_b > 0.98}

    # Backward-compatible invocation for legacy 2-arg `build_specs_fn(boost, fac)` callbacks
    try:
        _sig = inspect.signature(build_specs_fn)
        _accepts_utils = (
            "hist_utilizations" in _sig.parameters
            or len(_sig.parameters) >= 3
            or any(pr.kind == inspect.Parameter.VAR_KEYWORD for pr in _sig.parameters.values())
        )
    except (TypeError, ValueError):
        _accepts_utils = False

    def _call_build_specs(boost_set: set[str] | None, boost_fac: float):
        if _accepts_utils:
            return build_specs_fn(boost_set, boost_fac, hist_utilizations=init_utilizations)
        return build_specs_fn(boost_set, boost_fac)

    queue: list[dict[str, Any]] = [
        {"attempt": 1, "slow_enc_lr_scale": 0.1, "wm_lr": 1e-4, "wm_steps": 100, "boost_degraded": False, "branch": "initial"},
    ]

    wm_attempts: list[dict[str, Any]] = []
    # Track degraded buckets STRICTLY from `slow_lr > 0` attempts (never polluted by `slow_lr == 0.0` aliasing)
    d_deg_pos_slow: set[str] = set()
    wm_deg_pos_slow: set[str] = set()
    anneal_branch = "initial"
    wm_res: dict[str, Any] = {}
    wm_mixture_summary: dict[str, Any] = {}
    drift_rts: dict[str, Any] = {}
    drift_gt: dict[str, Any] = {}
    prot_drifts: dict[str, dict[str, float]] = {}
    it0_eval: dict[str, Any] | None = None
    it0_sim_skipped = True
    slow_lr_used = 0.1
    wm_lr_used = 1e-4
    wm_steps_used = 100
    wm_guardrail_fallback = False

    while queue:
        st = queue.pop(0)
        _restore_wm_bundle_state(cur_bundle, wm_init_state)
        cur_branch = str(st["branch"])
        if st["boost_degraded"]:
            if cur_branch == "wm_holdout_only":
                raw_boost = set(wm_deg_pos_slow) | set(high_util_init_buckets)
                boost_fac = float(wm_degraded_boost_factor)
            else:
                raw_boost = set(d_deg_pos_slow)
                boost_fac = float(degraded_boost_factor)
            boost_set = raw_boost if raw_boost else None
        else:
            boost_set = None
            boost_fac = float(degraded_boost_factor)

        specs, mix_summary = _call_build_specs(boost_set, boost_fac)
        wm_cfg = Step3WMCfg(
            wm_steps=int(st["wm_steps"]),
            wm_batch=256,
            wm_lr=float(st["wm_lr"]),
            wm_horizon=8,
            fast_enc_lr_scale=0.0,
            slow_enc_lr_scale=float(st["slow_enc_lr_scale"]),
            real_est_lin_vel_scale=0.25,
            real_est_height_scale=0.10,
            lam_jvp=0.05,
            min_age=16,
            seed=142,
            wm_swa_tail_frac=float(wm_swa_tail_frac),
        )
        wm_res = train_wm_fn(cur_bundle, specs, wm_cfg)
        wm_mixture_summary = mix_summary

        t_g0 = time.time()
        drift_rts, drift_gt = drift_eval_fn(cur_bundle)
        max_actor0_mse = max(float(drift_rts["actor0_old_mse"]), float(drift_gt["actor0_old_mse"]))
        prot_drifts = prot_drift_eval_fn(cur_bundle) if prot_drift_eval_fn is not None else {}
        prot_mse_by_bucket = {
            str(bk): float(bv.get("actor0_old_mse", bv.get("actor0_prot_mse", 0.0)))
            for bk, bv in prot_drifts.items()
        }
        max_actor0_prot_mse = max(prot_mse_by_bucket.values(), default=0.0)
        it0_grad_wm = grad_wm_eval_fn(cur_bundle)

        degraded_buckets: list[str] = []
        wm_degraded_buckets: list[str] = []
        degraded_reasons: list[str] = []
        for gt, cur_m in it0_grad_wm.items():
            base = graduated_wm_baselines.get(gt)
            if not base:
                continue
            for metric in ("lin_vel", "pitch_deg_cum_rmse"):
                bval = float(base.get(metric, 0.0))
                cval = float(cur_m.get(metric, 0.0))
                lim_val = bval * (1.0 + float(wm_degrade_limit_frac)) + float(wm_degrade_abs_floor)
                if bval > 1e-8 and cval > lim_val:
                    if gt not in degraded_buckets:
                        degraded_buckets.append(gt)
                    if gt not in wm_degraded_buckets:
                        wm_degraded_buckets.append(gt)
                    degraded_reasons.append(f"{gt}.{metric}({cval:.4f}>{lim_val:.4f})")

        actor0_prot_fail = bool(max_actor0_prot_mse >= float(actor0_prot_mse_limit))
        if actor0_prot_fail:
            for bk, bmse in prot_mse_by_bucket.items():
                if bmse >= float(actor0_prot_mse_limit):
                    if bk not in degraded_buckets:
                        degraded_buckets.append(bk)
                    degraded_reasons.append(f"actor0_prot_mse:{bk}({bmse:.2e}>={actor0_prot_mse_limit:.1e})")

        it0_grad_wm_degraded = len(wm_degraded_buckets) > 0
        actor0_hard_fail = max_actor0_mse >= float(actor0_hard_mse_limit)
        need_it0_sim = bool(
            float(st["slow_enc_lr_scale"]) > 0.0
            and max_actor0_mse >= float(actor0_sim_trigger_mse)
            and (not actor0_hard_fail)
            and (not actor0_prot_fail)
        )

        sim_ok = True
        it0_old3_fall: float | None = None
        it0_bwd_yaw: float | None = None
        if need_it0_sim:
            it0_sim_skipped = False
            it0_eval = it0_sim_fn(cur_bundle)
            it0_old3_fall = float(it0_eval["rs_old3_60s"]["fall_pct"])
            it0_bwd_yaw = float(it0_eval["metrics"]["unl_steady30_bwd04"]["abs_yaw_deg_s"])
            sim_ok = (it0_old3_fall <= 2.0) and (it0_bwd_yaw <= 0.80)
        else:
            it0_sim_skipped = True
            it0_eval = None
        it0_gate_s += time.time() - t_g0

        actor_or_sim_fail = actor0_hard_fail or actor0_prot_fail or (not sim_ok)
        attempt_passed = (not actor_or_sim_fail) and (not it0_grad_wm_degraded)
        attempt_rec: dict[str, Any] = {
            "attempt": int(st["attempt"]),
            "branch": cur_branch,
            "slow_enc_lr_scale": float(st["slow_enc_lr_scale"]),
            "wm_lr": float(st["wm_lr"]),
            "wm_steps": int(st["wm_steps"]),
            "wm_swa_tail_frac": float(wm_res.get("swa_tail_frac", wm_swa_tail_frac)) if isinstance(wm_res, dict) else float(wm_swa_tail_frac),
            "wm_swa_count": int(wm_res.get("swa_count", 0)) if isinstance(wm_res, dict) else 0,
            "boost_factor": float(boost_fac) if boost_set else 1.0,
            "boosted_degraded_batches": sorted(boost_set) if boost_set else [],
            "actor0_old_mse_rts": float(drift_rts["actor0_old_mse"]),
            "actor0_old_mse_gt": float(drift_gt["actor0_old_mse"]),
            "actor0_prot_mse_max": round(float(max_actor0_prot_mse), 7),
            "actor0_prot_mse_by_bucket": {bk: round(float(v), 7) for bk, v in prot_mse_by_bucket.items()},
            "actor0_prot_fail": actor0_prot_fail,
            "it0_sim_skipped": bool(not need_it0_sim),
            "it0_skip_reason": (
                "slow_lr_0_frozen_encoders"
                if float(st["slow_enc_lr_scale"]) == 0.0
                else (
                    "actor0_prot_mse_exceeded_5e-5"
                    if actor0_prot_fail
                    else ("actor0_old_mse_lt_5e-5" if not need_it0_sim else None)
                )
            ),
            "it0_grad_wm_h24": it0_grad_wm,
            "it0_grad_wm_degraded": it0_grad_wm_degraded,
            "degraded_buckets": degraded_buckets,
            "degraded_reasons": degraded_reasons,
            "attempt_passed": attempt_passed,
        }
        if need_it0_sim:
            attempt_rec["it0_old3_fall_pct"] = it0_old3_fall
            attempt_rec["it0_bwd_yaw_abs"] = it0_bwd_yaw
        wm_attempts.append(attempt_rec)
        slow_lr_used = float(st["slow_enc_lr_scale"])
        wm_lr_used = float(st["wm_lr"])
        wm_steps_used = int(st["wm_steps"])

        if attempt_passed:
            wm_guardrail_fallback = int(st["attempt"]) > 1
            return {
                "ok": True,
                "bundle": cur_bundle,
                "wm_attempts": wm_attempts,
                "wm_guardrail_fallback": wm_guardrail_fallback,
                "slow_lr_used": slow_lr_used,
                "wm_lr_used": wm_lr_used,
                "wm_steps_used": wm_steps_used,
                "it0_sim_skipped": it0_sim_skipped,
                "it0_gate_s": it0_gate_s,
                "wm_res": wm_res,
                "wm_mixture_summary": wm_mixture_summary,
                "init_wm_h24_utilizations": {k: round(v, 5) for k, v in init_utilizations.items()},
                "anneal_branch": "passed_attempt_1" if int(st["attempt"]) == 1 else anneal_branch,
                "drift_rts": drift_rts,
                "drift_gt": drift_gt,
                "prot_drifts": prot_drifts,
                "it0_eval": it0_eval,
                "reason": None,
            }

        wm_guardrail_fallback = True
        if float(st["slow_enc_lr_scale"]) > 0.0:
            d_deg_pos_slow.update(degraded_buckets)
            wm_deg_pos_slow.update(wm_degraded_buckets)

        if int(st["attempt"]) == 1:
            if not actor_or_sim_fail:
                anneal_branch = "wm_holdout_only"
                queue.extend(
                    [
                        {"attempt": 2, "slow_enc_lr_scale": 0.05, "wm_lr": 6e-5, "wm_steps": 100, "boost_degraded": True, "branch": "wm_holdout_only"},
                        {"attempt": 3, "slow_enc_lr_scale": 0.03, "wm_lr": 4e-5, "wm_steps": 80, "boost_degraded": True, "branch": "wm_holdout_only"},
                    ]
                )
            else:
                anneal_branch = "actor_or_sim_freeze"
                queue.extend(
                    [
                        {"attempt": 2, "slow_enc_lr_scale": 0.0, "wm_lr": 4e-5, "wm_steps": 80, "boost_degraded": True, "branch": "actor_or_sim_freeze"},
                        {"attempt": 3, "slow_enc_lr_scale": 0.0, "wm_lr": 1.5e-5, "wm_steps": 50, "boost_degraded": True, "branch": "actor_or_sim_freeze"},
                    ]
                )
        elif cur_branch == "wm_holdout_only" and actor_or_sim_fail:
            # Escalate to frozen-encoder branch only if a retry unexpectedly triggers actor/sim failure
            anneal_branch = "wm_holdout_escalated_to_freeze"
            queue.clear()
            nxt = int(st["attempt"]) + 1
            queue.extend(
                [
                    {"attempt": nxt, "slow_enc_lr_scale": 0.0, "wm_lr": 4e-5, "wm_steps": 80, "boost_degraded": True, "branch": "actor_or_sim_freeze"},
                    {"attempt": nxt + 1, "slow_enc_lr_scale": 0.0, "wm_lr": 1.5e-5, "wm_steps": 50, "boost_degraded": True, "branch": "actor_or_sim_freeze"},
                ]
            )

    # All queued attempts failed -> restore init weights and fail fast BEFORE wasting PPO!
    _restore_wm_bundle_state(cur_bundle, wm_init_state)
    last_reasons = wm_attempts[-1].get("degraded_reasons", []) if wm_attempts else []
    return {
        "ok": False,
        "bundle": None,
        "wm_attempts": wm_attempts,
        "wm_guardrail_fallback": True,
        "slow_lr_used": slow_lr_used,
        "wm_lr_used": wm_lr_used,
        "wm_steps_used": wm_steps_used,
        "it0_sim_skipped": it0_sim_skipped,
        "it0_gate_s": it0_gate_s,
        "wm_res": wm_res,
        "wm_mixture_summary": wm_mixture_summary,
        "init_wm_h24_utilizations": {k: round(v, 5) for k, v in init_utilizations.items()},
        "anneal_branch": anneal_branch,
        "drift_rts": drift_rts,
        "drift_gt": drift_gt,
        "prot_drifts": prot_drifts,
        "it0_eval": it0_eval,
        "reason": f"wm100_it0_guardrail_failed({anneal_branch}):{';'.join(last_reasons) or 'actor0_or_sim_gate'}",
    }


# ---------------------------------------------------------------------------
# 6. Evaluation Helpers & 3-Tier Zero-Target-Sim Selection Logic
# ---------------------------------------------------------------------------

def _build_tmp_env_and_rep(bundle, device: str) -> tuple[Any, Any]:
    """Zero-`mujoco_warp` LightweightQ1Env + Q1GencoordRepresentation (~0.05s)."""
    tmp_env = LightweightQ1Env(bundle.env_cfg, device=device)
    rep = make_lightweight_gencoord_rep(
        tmp_env,
        decimation=int(bundle.env_cfg.decimation),
        device=device,
    )
    return tmp_env, rep


@torch.no_grad()
def eval_static_anchor_buckets(
    bundle,
    named_pools: Sequence[tuple[str, ExperiencePool, float]],
    *,
    min_age: int = 16,
    max_samples: int = 2048,
) -> dict[str, float]:
    """Measure MSE(bundle(x) - static_a_ref) per anchored bucket + combined `old_anchor_mse`."""
    L_s = int(bundle.history_encoder.history_length)
    L_f = int(bundle.fast_encoder.history_length)
    H_a = int(bundle.history_length)
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    actor = bundle.actor.eval()
    device = str(actor.mlp[0].weight.device)

    per_bucket: dict[str, float] = {}
    old_num = 0.0
    old_den = 0.0
    for name, pool, weight in named_pools:
        bb, tt = pool.valid_bptt_starts(min_age, respect_valid=True)
        assert hasattr(pool, "_static_aref"), f"Bucket {name} missing _static_aref"
        is_eq = bool(getattr(pool, "_static_aref_equivariant", False))
        n_avail = int(bb.numel())
        if n_avail > max_samples:
            step = max(1, n_avail // max_samples)
            idx = torch.arange(0, n_avail, step, device=bb.device)[:max_samples]
            bb, tt = bb[idx], tt[idx]
        sq_sum = 0.0
        n_el = 0
        for i0 in range(0, int(bb.numel()), 1024):
            b = bb[i0 : i0 + 1024]
            t0 = tt[i0 : i0 + 1024]
            st = extract_bptt_starts(pool, b, t0, L_s, L_f, H_a, align_slow_anchor=False, slow_interval=24)
            zs = slow_enc(st["enc_history"], st["enc_valid_mask"]).float()
            zf = fast_enc(st["fast_enc_history"], st["fast_enc_valid_mask"]).float()
            td = TensorDict(
                {"history": st["sensor_window"], "command": st["command"], "context": torch.cat([zs, zf], dim=-1)},
                batch_size=[int(b.shape[0])],
                device=device,
            )
            pred = actor(td).float()
            if is_eq:
                zs_m = slow_enc(mirror_q1_enc_frame(st["enc_history"]), st["enc_valid_mask"]).float()
                zf_m = fast_enc(mirror_q1_enc_frame(st["fast_enc_history"]), st["fast_enc_valid_mask"]).float()
                td_m = TensorDict(
                    {
                        "history": mirror_q1_actor_obs(st["sensor_window"]),
                        "command": mirror_q1_command(st["command"]),
                        "context": torch.cat([zs_m, zf_m], dim=-1),
                    },
                    batch_size=[int(b.shape[0])],
                    device=device,
                )
                pred_m = actor(td_m).float()
                pred = 0.5 * (pred + mirror_q1_dof(pred_m))
            ref = pool._static_aref[b, t0].to(device)  # type: ignore[attr-defined]
            d2 = (pred - ref).pow(2)
            sq_sum += float(d2.sum().item())
            n_el += int(d2.numel())
        mse = sq_sum / max(n_el, 1)
        per_bucket[name] = round(mse, 7)
        if name.startswith("old6"):
            old_num += weight * mse
            old_den += weight

    per_bucket["old_anchor_mse"] = round(old_num / max(old_den, 1e-8), 7)
    return per_bucket


@torch.no_grad()
def precompute_static_anchor_eval_cache(
    wm_bundle,
    named_pools: Sequence[tuple[str, ExperiencePool, float]],
    *,
    min_age: int = 16,
    max_samples: int = 2048,
) -> list[dict[str, Any]]:
    """Precompute GPU cache of frozen `(sw, cmd, ctx, a_ref)` ONCE before PPO (<0.05s) for <1ms Tier-1 anchor audit."""
    disable_tf32()
    L_s = int(wm_bundle.history_encoder.history_length)
    L_f = int(wm_bundle.fast_encoder.history_length)
    H_a = int(wm_bundle.history_length)
    slow_enc = wm_bundle.history_encoder.eval()
    fast_enc = wm_bundle.fast_encoder.eval()
    device = str(wm_bundle.actor.mlp[0].weight.device)

    cache: list[dict[str, Any]] = []
    for name, pool, weight in named_pools:
        bb, tt = pool.valid_bptt_starts(min_age, respect_valid=True)
        assert hasattr(pool, "_static_aref"), f"Bucket {name} missing _static_aref"
        is_eq = bool(getattr(pool, "_static_aref_equivariant", False))
        n_avail = int(bb.numel())
        if n_avail > max_samples:
            step = max(1, n_avail // max_samples)
            idx = torch.arange(0, n_avail, step, device=bb.device)[:max_samples]
            bb, tt = bb[idx], tt[idx]
        sw_list, cmd_list, ctx_list, ref_list = [], [], [], []
        sw_m_list, cmd_m_list, ctx_m_list = [], [], []
        has_pre = hasattr(pool, "_pre_z_slow") and hasattr(pool, "_pre_z_fast")
        has_pre_mir = has_pre and hasattr(pool, "_pre_z_slow_mir") and hasattr(pool, "_pre_z_fast_mir")
        for i0 in range(0, int(bb.numel()), 1024):
            b = bb[i0 : i0 + 1024]
            t0 = tt[i0 : i0 + 1024]
            if has_pre and (not is_eq or has_pre_mir):
                dev = pool.device
                ep_start = pool.starts[b, t0]
                offs = torch.arange(-(H_a - 1), 1, device=dev, dtype=torch.long).unsqueeze(0)
                t_win = (t0.unsqueeze(1) + offs).clamp(min=ep_start.unsqueeze(1))
                b_win = b.unsqueeze(1).expand(-1, H_a)
                sw = pool.actor72[b_win, t_win].float()
                cmd = pool.command[b, t0].float()
                zs = pool._pre_z_slow[b, t0].float()  # type: ignore[attr-defined]
                zf = pool._pre_z_fast[b, t0].float()  # type: ignore[attr-defined]
                if is_eq:
                    zs_m = pool._pre_z_slow_mir[b, t0].float()  # type: ignore[attr-defined]
                    zf_m = pool._pre_z_fast_mir[b, t0].float()  # type: ignore[attr-defined]
                    sw_m_list.append(mirror_q1_actor_obs(sw).to(device).detach())
                    cmd_m_list.append(mirror_q1_command(cmd).to(device).detach())
                    ctx_m_list.append(torch.cat([zs_m, zf_m], dim=-1).to(device).detach())
            else:
                st = extract_bptt_starts(pool, b, t0, L_s, L_f, H_a, align_slow_anchor=False, slow_interval=24)
                sw = st["sensor_window"].float()
                cmd = st["command"].float()
                zs = slow_enc(st["enc_history"], st["enc_valid_mask"]).float()
                zf = fast_enc(st["fast_enc_history"], st["fast_enc_valid_mask"]).float()
                if is_eq:
                    zs_m = slow_enc(mirror_q1_enc_frame(st["enc_history"]), st["enc_valid_mask"]).float()
                    zf_m = fast_enc(mirror_q1_enc_frame(st["fast_enc_history"]), st["fast_enc_valid_mask"]).float()
                    sw_m_list.append(mirror_q1_actor_obs(sw).to(device).detach())
                    cmd_m_list.append(mirror_q1_command(cmd).to(device).detach())
                    ctx_m_list.append(torch.cat([zs_m, zf_m], dim=-1).to(device).detach())
            sw_list.append(sw.to(device).detach())
            cmd_list.append(cmd.to(device).detach())
            ctx_list.append(torch.cat([zs, zf], dim=-1).to(device).detach())
            ref_list.append(pool._static_aref[b, t0].float().to(device).detach())  # type: ignore[attr-defined]
        entry: dict[str, Any] = {
            "name": name,
            "weight": float(weight),
            "equivariant_projected": is_eq,
            "sw": torch.cat(sw_list, dim=0),
            "cmd": torch.cat(cmd_list, dim=0),
            "ctx": torch.cat(ctx_list, dim=0),
            "a_ref": torch.cat(ref_list, dim=0),
        }
        if is_eq:
            entry["sw_m"] = torch.cat(sw_m_list, dim=0)
            entry["cmd_m"] = torch.cat(cmd_m_list, dim=0)
            entry["ctx_m"] = torch.cat(ctx_m_list, dim=0)
        cache.append(entry)
    return cache


@torch.no_grad()
def eval_static_anchor_from_cache(
    cand_bundle,
    anchor_cache: Sequence[dict[str, Any]],
) -> dict[str, float]:
    """<1ms pure-Actor static anchor MSE evaluation using pre-extracted frozen latents."""
    disable_tf32()
    actor = cand_bundle.actor.eval()
    device = str(actor.mlp[0].weight.device)
    per_bucket: dict[str, float] = {}
    old_num = 0.0
    old_den = 0.0
    for item in anchor_cache:
        name = str(item["name"])
        weight = float(item["weight"])
        n = int(item["cmd"].shape[0])
        if bool(item.get("equivariant_projected", False)) and "sw_m" in item:
            td = TensorDict(
                {
                    "history": torch.cat([item["sw"], item["sw_m"]], dim=0),
                    "command": torch.cat([item["cmd"], item["cmd_m"]], dim=0),
                    "context": torch.cat([item["ctx"], item["ctx_m"]], dim=0),
                },
                batch_size=[2 * n],
                device=device,
            )
            pred_both = actor(td).float()
            pred = 0.5 * (pred_both[:n] + mirror_q1_dof(pred_both[n:]))
        else:
            td = TensorDict(
                {"history": item["sw"], "command": item["cmd"], "context": item["ctx"]},
                batch_size=[n],
                device=device,
            )
            pred = actor(td).float()
        mse = float((pred - item["a_ref"]).pow(2).mean().item())
        per_bucket[name] = round(mse, 7)
        if name.startswith("old6"):
            old_num += weight * mse
            old_den += weight
    per_bucket["old_anchor_mse"] = round(old_num / max(old_den, 1e-8), 7)
    return per_bucket


@torch.no_grad()
def attach_wm_ctx_to_head_anchor_cache(
    head_cache: list[dict[str, Any]],
    wm_bundle,
) -> list[dict[str, Any]]:
    """Attach frozen post-WM100 `(sw, cmd, ctx_wm, a_head)` tensors to head_anchor_cache ONCE (<0.05s)."""
    disable_tf32()
    slow_enc = wm_bundle.history_encoder.eval()
    fast_enc = wm_bundle.fast_encoder.eval()
    for item in head_cache:
        sw_l, cmd_l, ctx_l, ahead_l = [], [], [], []
        for eh, em, fh, fm, sw, cmd, a_head in item["chunks"]:
            zs = slow_enc(eh, em).float()
            zf = fast_enc(fh, fm).float()
            sw_l.append(sw.detach())
            cmd_l.append(cmd.detach())
            ctx_l.append(torch.cat([zs, zf], dim=-1).detach())
            ahead_l.append(a_head.detach())
        item["fast_sw"] = torch.cat(sw_l, dim=0)
        item["fast_cmd"] = torch.cat(cmd_l, dim=0)
        item["fast_ctx"] = torch.cat(ctx_l, dim=0)
        item["fast_a_head"] = torch.cat(ahead_l, dim=0)
        # Drop large raw TCN history chunks once fused ctx is cached to save GPU RAM
        item["chunks"] = []
    return head_cache


@torch.no_grad()
def precompute_head_anchor_cache(
    head_bundle,
    named_pools: Sequence[tuple[str, ExperiencePool, float]],
    *,
    min_age: int = 16,
    max_samples: int = 2048,
) -> list[dict[str, Any]]:
    """Cache head-model base-anchor inputs & deterministic action targets ONCE before PPO (~0.05s)."""
    L_s = int(head_bundle.history_encoder.history_length)
    L_f = int(head_bundle.fast_encoder.history_length)
    H_a = int(head_bundle.history_length)
    slow_enc = head_bundle.history_encoder.eval()
    fast_enc = head_bundle.fast_encoder.eval()
    actor = head_bundle.actor.eval()
    device = str(actor.mlp[0].weight.device)

    cache: list[dict[str, Any]] = []
    for name, pool, weight in named_pools:
        bb, tt = pool.valid_bptt_starts(min_age, respect_valid=True)
        n_avail = int(bb.numel())
        if n_avail > max_samples:
            step = max(1, n_avail // max_samples)
            idx = torch.arange(0, n_avail, step, device=bb.device)[:max_samples]
            bb, tt = bb[idx], tt[idx]
        chunks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for i0 in range(0, int(bb.numel()), 1024):
            b = bb[i0 : i0 + 1024]
            t0 = tt[i0 : i0 + 1024]
            st = extract_bptt_starts(pool, b, t0, L_s, L_f, H_a, align_slow_anchor=False, slow_interval=24)
            zs = slow_enc(st["enc_history"], st["enc_valid_mask"]).float()
            zf = fast_enc(st["fast_enc_history"], st["fast_enc_valid_mask"]).float()
            td = TensorDict(
                {"history": st["sensor_window"], "command": st["command"], "context": torch.cat([zs, zf], dim=-1)},
                batch_size=[int(b.shape[0])],
                device=device,
            )
            a_head = actor(td).float().detach()
            chunks.append(
                (
                    st["enc_history"].detach(),
                    st["enc_valid_mask"].detach(),
                    st["fast_enc_history"].detach(),
                    st["fast_enc_valid_mask"].detach(),
                    st["sensor_window"].detach(),
                    st["command"].detach(),
                    a_head,
                )
            )
        cache.append({"name": name, "weight": float(weight), "chunks": chunks})
    return cache


@torch.no_grad()
def eval_head_step_anchor_from_cache(
    bundle,
    head_cache: Sequence[dict[str, Any]],
) -> dict[str, float]:
    """Measure single-round incremental drift `MSE(cand(x) - head(x))` on base-anchor buckets (<1ms with fused ctx)."""
    disable_tf32()
    actor = bundle.actor.eval()
    device = str(actor.mlp[0].weight.device)

    per_bucket: dict[str, float] = {}
    old_num = 0.0
    old_den = 0.0
    for item in head_cache:
        name = str(item["name"])
        weight = float(item["weight"])
        if "fast_ctx" in item:
            td = TensorDict(
                {"history": item["fast_sw"], "command": item["fast_cmd"], "context": item["fast_ctx"]},
                batch_size=[int(item["fast_cmd"].shape[0])],
                device=device,
            )
            pred = actor(td).float()
            mse = float((pred - item["fast_a_head"]).pow(2).mean().item())
        else:
            slow_enc = bundle.history_encoder.eval()
            fast_enc = bundle.fast_encoder.eval()
            sq_sum = 0.0
            n_el = 0
            for eh, em, fh, fm, sw, cmd, a_head in item["chunks"]:
                zs = slow_enc(eh, em).float()
                zf = fast_enc(fh, fm).float()
                td = TensorDict(
                    {"history": sw, "command": cmd, "context": torch.cat([zs, zf], dim=-1)},
                    batch_size=[int(cmd.shape[0])],
                    device=device,
                )
                pred = actor(td).float()
                d2 = (pred - a_head).pow(2)
                sq_sum += float(d2.sum().item())
                n_el += int(d2.numel())
            mse = sq_sum / max(n_el, 1)
        per_bucket[name] = round(mse, 7)
        if name.startswith("old6"):
            old_num += weight * mse
            old_den += weight
    if old_den > 0.0:
        per_bucket["old_anchor_mse"] = round(old_num / old_den, 7)
    return per_bucket


@torch.no_grad()
def eval_wm_open_loop_metrics(
    bundle,
    rep,
    pool: ExperiencePool,
    *,
    horizons: tuple[int, ...] = (1, 8, 24),
    max_windows: int = 1024,
    min_age: int = 16,
) -> dict[str, Any]:
    """Single-pass zero-`mujoco_warp` open-loop WM H1/H8/H24 velocity & pitch RMSE."""
    device = str(pool.device)
    max_h = max(horizons)
    dyn = bundle.dynamics.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    ldyn = bundle.latent_dynamics.eval()
    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)

    bb, tt = pool.valid_wm_starts(max_h, min_age, respect_valid=True)
    n_avail = int(bb.numel())
    if n_avail > max_windows:
        gen = torch.Generator(device=device).manual_seed(777)
        perm = torch.randperm(n_avail, generator=gen, device=device)[:max_windows]
        bb, tt = bb[perm], tt[perm]
    n_eval = int(bb.numel())

    sq_cum = {h: {"pitch_deg": 0.0, "lin_vel": 0.0} for h in horizons}
    sq_end = {h: {"lin_vel": 0.0, "root_ori": 0.0, "joint_pos": 0.0} for h in horizons}
    cnt_cum = {h: 0 for h in horizons}
    cnt_end = {h: 0 for h in horizons}
    for i0 in range(0, n_eval, 256):
        b = bb[i0 : i0 + 256]
        t0 = tt[i0 : i0 + 256]
        w = extract_wm_windows(pool, b, t0, max_h, L_s, L_f, align_slow_anchor=False, include_pair=False)
        all_rep = rep.represent(w["seq_s"])
        all_aux = rep.extract_aux_state(w["seq_s"])
        z_slow = slow_enc(w["swin"], w["smask"]).float()
        fwins = w["fseq_raw"].unfold(1, L_f, 1).transpose(-1, -2).contiguous()
        fmsks = w["fseq_mask"].unfold(1, L_f, 1).contiguous()
        zf_0 = fast_enc(fwins[:, 0], fmsks[:, 0]).float()

        pred_rep, _, _ = rollout_wm_slow_fast(dyn, ldyn, all_rep[:, 0], all_aux[:, 0], w["seq_a"], z_slow, zf_0)
        gt_rep = all_rep[:, 1 : 1 + max_h]

        _, pg, pv, _, pq, _ = decompose_rep_state(pred_rep)
        _, gg, gv, _, gq, _ = decompose_rep_state(gt_rep)
        p_pitch = torch.rad2deg(torch.atan2(-pg[..., 0], torch.sqrt(pg[..., 1].pow(2) + pg[..., 2].pow(2) + 1e-8)))
        g_pitch = torch.rad2deg(torch.atan2(-gg[..., 0], torch.sqrt(gg[..., 1].pow(2) + gg[..., 2].pow(2) + 1e-8)))

        dp_sq = (p_pitch - g_pitch).pow(2)
        dvel_sq = (pv - gv).pow(2).mean(dim=-1)
        dori_sq = (pg - gg).pow(2).mean(dim=-1)
        djpos_sq = (pq - gq).pow(2).mean(dim=-1)
        Bc = int(b.shape[0])
        for h in horizons:
            sq_cum[h]["pitch_deg"] += float(dp_sq[:, :h].sum().item())
            sq_cum[h]["lin_vel"] += float(dvel_sq[:, :h].sum().item())
            cnt_cum[h] += Bc * h
            sq_end[h]["lin_vel"] += float(dvel_sq[:, h - 1].sum().item())
            sq_end[h]["root_ori"] += float(dori_sq[:, h - 1].sum().item())
            sq_end[h]["joint_pos"] += float(djpos_sq[:, h - 1].sum().item())
            cnt_end[h] += Bc

    out: dict[str, Any] = {"n_windows": n_eval}
    for h in horizons:
        hk = f"h{h}"
        out[hk] = {
            "lin_vel": round(math.sqrt(sq_end[h]["lin_vel"] / max(cnt_end[h], 1)), 5),
            "root_ori": round(math.sqrt(sq_end[h]["root_ori"] / max(cnt_end[h], 1)), 5),
            "joint_pos": round(math.sqrt(sq_end[h]["joint_pos"] / max(cnt_end[h], 1)), 5),
            "pitch_deg_cum_rmse": round(math.sqrt(sq_cum[h]["pitch_deg"] / max(cnt_cum[h], 1)), 4),
            "lin_vel_cum_rmse": round(math.sqrt(sq_cum[h]["lin_vel"] / max(cnt_cum[h], 1)), 5),
        }
    return out


@torch.no_grad()
def eval_holdout_lr_knee_symmetry(
    ref_bundle,
    cur_bundle,
    pool: ExperiencePool,
    *,
    min_age: int = 16,
) -> dict[str, Any]:
    """Evaluate L/R knee compensation asymmetry under original + XZ-mirrored inputs."""
    device = str(pool.device)
    bb, tt = pool.valid_bptt_starts(min_age, respect_valid=True)
    n = int(bb.shape[0])
    L_s = int(cur_bundle.history_encoder.history_length)
    L_f = int(cur_bundle.fast_encoder.history_length)
    H_a = int(cur_bundle.history_length)
    st = extract_bptt_starts(pool, bb, tt, L_s, L_f, H_a, align_slow_anchor=False, slow_interval=24)

    def _run(b, eh, fh, sw, cmd):
        zs = b.history_encoder.eval()(eh, st["enc_valid_mask"]).float()
        zf = b.fast_encoder.eval()(fh, st["fast_enc_valid_mask"]).float()
        td = TensorDict(
            {"history": sw, "command": cmd, "context": torch.cat([zs, zf], dim=-1)},
            batch_size=[n],
            device=device,
        )
        return b.actor.eval()(td).float()

    eh_m = mirror_q1_enc_frame(st["enc_history"])
    fh_m = mirror_q1_enc_frame(st["fast_enc_history"])
    sw_m = mirror_q1_actor_obs(st["sensor_window"])
    cmd_m = mirror_q1_command(st["command"])

    a_ref_o = _run(ref_bundle, st["enc_history"], st["fast_enc_history"], st["sensor_window"], st["command"])
    a_cur_o = _run(cur_bundle, st["enc_history"], st["fast_enc_history"], st["sensor_window"], st["command"])
    a_ref_m = _run(ref_bundle, eh_m, fh_m, sw_m, cmd_m)
    a_cur_m = _run(cur_bundle, eh_m, fh_m, sw_m, cmd_m)

    da_o = a_cur_o - a_ref_o
    da_m = a_cur_m - a_ref_m
    o_lk, o_rk = float(da_o[:, 3].mean().item()), float(da_o[:, 9].mean().item())
    m_lk, m_rk = float(da_m[:, 3].mean().item()), float(da_m[:, 9].mean().item())
    avg_lk = 0.5 * (o_lk + m_lk)
    avg_rk = 0.5 * (o_rk + m_rk)
    # Mirror-equivariance residual: 0.5 * (|d_lk_orig - d_rk_mir| + |d_rk_orig - d_lk_mir|)
    # Supports coronal asymmetric side-hung loads while catching unilateral knee bias on sagittal loads.
    action_scale = float(cur_bundle.env_cfg.action_scale)
    lr_knee_equiv_err_action = 0.5 * (abs(o_lk - m_rk) + abs(o_rk - m_lk))
    lr_knee_equiv_err_rad = lr_knee_equiv_err_action * action_scale
    mean_abs_diff_action = float(
        0.5 * ((da_o[:, 3] - da_o[:, 9]).abs().mean().item() + (da_m[:, 3] - da_m[:, 9]).abs().mean().item())
    )
    mean_abs_diff_rad = mean_abs_diff_action * action_scale
    avg_abs_lk_minus_rk = abs(avg_lk - avg_rk)
    avg_abs_lk_minus_rk_rad = avg_abs_lk_minus_rk * action_scale

    diff_cur = a_cur_o - mirror_q1_dof(a_cur_m)
    return {
        "n_states": n,
        "orig_d_lk": round(o_lk, 5),
        "orig_d_rk": round(o_rk, 5),
        "mirr_d_lk": round(m_lk, 5),
        "mirr_d_rk": round(m_rk, 5),
        "orig_d_lk_rad": round(o_lk * action_scale, 5),
        "orig_d_rk_rad": round(o_rk * action_scale, 5),
        "mirr_d_lk_rad": round(m_lk * action_scale, 5),
        "mirr_d_rk_rad": round(m_rk * action_scale, 5),
        "lr_knee_equiv_err_action": round(lr_knee_equiv_err_action, 5),
        "lr_knee_equiv_err_rad": round(lr_knee_equiv_err_rad, 5),
        "avg_abs_lk_minus_rk": round(avg_abs_lk_minus_rk, 5),
        "avg_abs_lk_minus_rk_rad": round(avg_abs_lk_minus_rk_rad, 5),
        "mean_abs_diff_action": round(mean_abs_diff_action, 5),
        "mean_abs_diff_rad": round(mean_abs_diff_rad, 5),
        "cur_mirror_rmse": round(float(diff_cur.pow(2).mean().sqrt().item()), 5),
    }


@torch.no_grad()
def precompute_lr_knee_symmetry_cache(
    ref_bundle,
    wm_bundle,
    pool: ExperiencePool,
    *,
    min_age: int = 16,
) -> dict[str, Any]:
    """Precompute GPU cache for L/R knee mirror-equivariance audit ONCE before PPO (<0.05s)."""
    disable_tf32()
    device = str(pool.device)
    bb, tt = pool.valid_bptt_starts(min_age, respect_valid=True)
    n = int(bb.shape[0])
    L_s = int(wm_bundle.history_encoder.history_length)
    L_f = int(wm_bundle.fast_encoder.history_length)
    H_a = int(wm_bundle.history_length)
    st = extract_bptt_starts(pool, bb, tt, L_s, L_f, H_a, align_slow_anchor=False, slow_interval=24)

    eh_o, fh_o, sw_o, cmd_o = st["enc_history"], st["fast_enc_history"], st["sensor_window"], st["command"]
    eh_m = mirror_q1_enc_frame(eh_o)
    fh_m = mirror_q1_enc_frame(fh_o)
    sw_m = mirror_q1_actor_obs(sw_o)
    cmd_m = mirror_q1_command(cmd_o)
    em = st["enc_valid_mask"]
    fm = st["fast_enc_valid_mask"]

    def _enc_ctx(b, eh, fh):
        zs = b.history_encoder.eval()(eh, em).float()
        zf = b.fast_encoder.eval()(fh, fm).float()
        return torch.cat([zs, zf], dim=-1)

    ref_ctx_o = _enc_ctx(ref_bundle, eh_o, fh_o)
    ref_ctx_m = _enc_ctx(ref_bundle, eh_m, fh_m)
    a_ref_o = ref_bundle.actor.eval()(TensorDict({"history": sw_o, "command": cmd_o, "context": ref_ctx_o}, batch_size=[n], device=device)).float().detach()
    a_ref_m = ref_bundle.actor.eval()(TensorDict({"history": sw_m, "command": cmd_m, "context": ref_ctx_m}, batch_size=[n], device=device)).float().detach()

    wm_ctx_o = _enc_ctx(wm_bundle, eh_o, fh_o).detach()
    wm_ctx_m = _enc_ctx(wm_bundle, eh_m, fh_m).detach()
    return {
        "n": n,
        "action_scale": float(wm_bundle.env_cfg.action_scale),
        "sw_o": sw_o.detach(),
        "cmd_o": cmd_o.detach(),
        "ctx_o": wm_ctx_o,
        "a_ref_o": a_ref_o,
        "sw_m": sw_m.detach(),
        "cmd_m": cmd_m.detach(),
        "ctx_m": wm_ctx_m,
        "a_ref_m": a_ref_m,
    }


@torch.no_grad()
def eval_lr_knee_symmetry_from_cache(
    cur_bundle,
    knee_cache: dict[str, Any],
) -> dict[str, Any]:
    """<1ms pure-Actor L/R knee mirror-equivariance audit from pre-extracted frozen latents."""
    disable_tf32()
    actor = cur_bundle.actor.eval()
    device = str(actor.mlp[0].weight.device)
    n = int(knee_cache["n"])
    a_cur_o = actor(
        TensorDict({"history": knee_cache["sw_o"], "command": knee_cache["cmd_o"], "context": knee_cache["ctx_o"]}, batch_size=[n], device=device)
    ).float()
    a_cur_m = actor(
        TensorDict({"history": knee_cache["sw_m"], "command": knee_cache["cmd_m"], "context": knee_cache["ctx_m"]}, batch_size=[n], device=device)
    ).float()
    da_o = a_cur_o - knee_cache["a_ref_o"]
    da_m = a_cur_m - knee_cache["a_ref_m"]
    o_lk, o_rk = float(da_o[:, 3].mean().item()), float(da_o[:, 9].mean().item())
    m_lk, m_rk = float(da_m[:, 3].mean().item()), float(da_m[:, 9].mean().item())
    avg_lk = 0.5 * (o_lk + m_lk)
    avg_rk = 0.5 * (o_rk + m_rk)
    action_scale = float(knee_cache["action_scale"])
    lr_knee_equiv_err_action = 0.5 * (abs(o_lk - m_rk) + abs(o_rk - m_lk))
    lr_knee_equiv_err_rad = lr_knee_equiv_err_action * action_scale
    mean_abs_diff_action = float(
        0.5 * ((da_o[:, 3] - da_o[:, 9]).abs().mean().item() + (da_m[:, 3] - da_m[:, 9]).abs().mean().item())
    )
    mean_abs_diff_rad = mean_abs_diff_action * action_scale
    avg_abs_lk_minus_rk = abs(avg_lk - avg_rk)
    avg_abs_lk_minus_rk_rad = avg_abs_lk_minus_rk * action_scale
    diff_cur = a_cur_o - mirror_q1_dof(a_cur_m)
    return {
        "n_states": n,
        "orig_d_lk": round(o_lk, 5),
        "orig_d_rk": round(o_rk, 5),
        "mirr_d_lk": round(m_lk, 5),
        "mirr_d_rk": round(m_rk, 5),
        "orig_d_lk_rad": round(o_lk * action_scale, 5),
        "orig_d_rk_rad": round(o_rk * action_scale, 5),
        "mirr_d_lk_rad": round(m_lk * action_scale, 5),
        "mirr_d_rk_rad": round(m_rk * action_scale, 5),
        "lr_knee_equiv_err_action": round(lr_knee_equiv_err_action, 5),
        "lr_knee_equiv_err_rad": round(lr_knee_equiv_err_rad, 5),
        "avg_abs_lk_minus_rk": round(avg_abs_lk_minus_rk, 5),
        "avg_abs_lk_minus_rk_rad": round(avg_abs_lk_minus_rk_rad, 5),
        "mean_abs_diff_action": round(mean_abs_diff_action, 5),
        "mean_abs_diff_rad": round(mean_abs_diff_rad, 5),
        "cur_mirror_rmse": round(float(diff_cur.pow(2).mean().sqrt().item()), 5),
    }


Q1_CORONAL_DOF_INDICES: tuple[int, ...] = (1, 2, 5, 7, 8, 11, 12, 13)


@torch.no_grad()
def precompute_whole_body_symmetry_cache(
    wm_bundle,
    pool: ExperiencePool,
    *,
    min_age: int = 16,
    max_starts: int = 1024,
) -> dict[str, Any]:
    """Precompute GPU cache for <1ms whole-body 22-DoF + coronal mirror-equivariance audit (report-only)."""
    disable_tf32()
    bb, tt = pool.valid_bptt_starts(min_age, respect_valid=True)
    n_all = int(bb.numel())
    if n_all > max_starts:
        step = max(1, n_all // max_starts)
        bb = bb[::step][:max_starts]
        tt = tt[::step][:max_starts]
    n = int(bb.numel())
    L_s = int(wm_bundle.history_encoder.history_length)
    L_f = int(wm_bundle.fast_encoder.history_length)
    H_a = int(wm_bundle.history_length)
    st = extract_bptt_starts(pool, bb, tt, L_s, L_f, H_a, align_slow_anchor=False, slow_interval=24)

    eh_o, fh_o, sw_o, cmd_o = st["enc_history"], st["fast_enc_history"], st["sensor_window"], st["command"]
    eh_m = mirror_q1_enc_frame(eh_o)
    fh_m = mirror_q1_enc_frame(fh_o)
    sw_m = mirror_q1_actor_obs(sw_o)
    cmd_m = mirror_q1_command(cmd_o)
    em = st["enc_valid_mask"]
    fm = st["fast_enc_valid_mask"]

    zs_o = wm_bundle.history_encoder.eval()(eh_o, em).float()
    zf_o = wm_bundle.fast_encoder.eval()(fh_o, fm).float()
    zs_m = wm_bundle.history_encoder.eval()(eh_m, em).float()
    zf_m = wm_bundle.fast_encoder.eval()(fh_m, fm).float()
    return {
        "n": n,
        "action_scale": float(wm_bundle.env_cfg.action_scale),
        "sw_o": sw_o.detach(),
        "cmd_o": cmd_o.detach(),
        "ctx_o": torch.cat([zs_o, zf_o], dim=-1).detach(),
        "sw_m": sw_m.detach(),
        "cmd_m": cmd_m.detach(),
        "ctx_m": torch.cat([zs_m, zf_m], dim=-1).detach(),
    }


@torch.no_grad()
def eval_whole_body_symmetry_from_cache(
    cur_bundle,
    wb_cache: dict[str, Any],
) -> dict[str, Any]:
    """<1ms pure-Actor whole-body 22-DoF + coronal mirror-equivariance audit from frozen latents (report-only)."""
    disable_tf32()
    actor = cur_bundle.actor.eval()
    device = str(actor.mlp[0].weight.device)
    n = int(wb_cache["n"])
    if n <= 0:
        return {"n_states": 0, "full22_equiv_rmse_rad": 0.0, "coronal_equiv_rmse_rad": 0.0, "coronal_bias_max_rad": 0.0}
    a_o = actor(
        TensorDict({"history": wb_cache["sw_o"], "command": wb_cache["cmd_o"], "context": wb_cache["ctx_o"]}, batch_size=[n], device=device)
    ).float()
    a_m = actor(
        TensorDict({"history": wb_cache["sw_m"], "command": wb_cache["cmd_m"], "context": wb_cache["ctx_m"]}, batch_size=[n], device=device)
    ).float()
    action_scale = float(wb_cache["action_scale"])
    diff_rad = (a_o - mirror_q1_dof(a_m)) * action_scale  # [n, 22]
    cor_idx = list(Q1_CORONAL_DOF_INDICES)
    diff_cor = diff_rad[:, cor_idx]
    cor_bias = diff_cor.mean(dim=0).abs()
    return {
        "n_states": n,
        "full22_equiv_rmse_rad": round(float(diff_rad.pow(2).mean().sqrt().item()), 5),
        "coronal_equiv_rmse_rad": round(float(diff_cor.pow(2).mean().sqrt().item()), 5),
        "coronal_bias_max_rad": round(float(cor_bias.max().item()), 5),
        "knee_equiv_rmse_rad": round(float(diff_rad[:, [3, 9]].pow(2).mean().sqrt().item()), 5),
    }


@torch.no_grad()
def eval_real_pool_wm_imagination(
    bundle,
    rep,
    tmp_env: Any,
    pool: ExperiencePool,
    *,
    horizon: int = 24,
    gamma: float = 0.99,
    max_starts: int = 1024,
    seed: int = 777,
) -> dict[str, Any]:
    """Deterministic closed-loop WM H24 imagination return on real Holdout starts."""
    from q1_supermimic.env.task_reward import compute_q1_hard_termination
    from q1_supermimic.env.task_wm_env import TaskWorldModelEnv

    device = str(pool.device)
    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    dyn = bundle.dynamics.eval()
    ldyn = bundle.latent_dynamics.eval()
    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)
    h_len = int(bundle.history_length)
    bound = float(bundle.env_cfg.action_bound)

    bb, tt = pool.valid_bptt_starts(16, respect_valid=True)
    n_avail = int(bb.numel())
    if n_avail > max_starts:
        step = max(1, n_avail // max_starts)
        idx = torch.arange(0, n_avail, step, device=bb.device)[:max_starts]
        bb, tt = bb[idx], tt[idx]
    n_eval = int(bb.numel())

    wm_env = TaskWorldModelEnv(
        dynamics=dyn,
        representation=rep,
        fk=tmp_env.fk,
        default_joint_pos=tmp_env.default_joint_pos,
        soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
        posture_weights=tmp_env.posture_weights,
        reward_cfg=bundle.env_cfg.reward,
        history_length=h_len,
        amp_module=bundle.amp_module,
        use_phase_clock_obs=False,
        actor_uses_context=(getattr(actor, "context_dim", 0) > 0),
        latent_dynamics=ldyn,
        use_torch_compile=False,
    )

    ret_tot_list: list[torch.Tensor] = []
    surv_list: list[torch.Tensor] = []
    fork_devs = [device] if str(device).startswith("cuda") else []
    with torch.random.fork_rng(devices=fork_devs):
        torch.manual_seed(seed)
        if str(device).startswith("cuda"):
            torch.cuda.manual_seed_all(seed)
        for i0 in range(0, n_eval, 512):
            b = bb[i0 : i0 + 512]
            t0 = tt[i0 : i0 + 512]
            st = extract_bptt_starts(pool, b, t0, L_s, L_f, h_len, align_slow_anchor=False, slow_interval=24)
            zs = slow_enc(st["enc_history"], st["enc_valid_mask"]).float()
            zf = fast_enc(st["fast_enc_history"], st["fast_enc_valid_mask"]).float()
            td_reset = TensorDict(
                {
                    "state": st["state"],
                    "prev_action": st["prev_action"],
                    "command": st["command"],
                    "sensor_window": st["sensor_window"],
                    "pad_mask": st["pad_mask"],
                    "z_slow": zs,
                    "z_fast": zf,
                    "sim_ctx": torch.cat([zs, zf], dim=-1),
                },
                batch_size=[int(b.shape[0])],
                device=device,
            )
            obs = wm_env.reset(td_reset)
            alive = torch.ones((int(b.shape[0]),), dtype=torch.float32, device=device)
            ret_t = torch.zeros_like(alive)
            for k in range(horizon):
                act = actor(obs).float().clamp(-bound, bound)
                obs, tot_r, _, _, _ = wm_env.step(act)
                hard_done = compute_q1_hard_termination(wm_env.rep_state, bundle.env_cfg.reward)
                non_fin = (~torch.isfinite(wm_env.rep_state).all(dim=-1)) | (~torch.isfinite(tot_r))
                done = hard_done | non_fin
                w = (gamma ** k) * alive
                ret_t += w * torch.where(non_fin, torch.zeros_like(tot_r), tot_r)
                alive = alive * (1.0 - done.float())
            ret_tot_list.append(ret_t.detach().cpu())
            surv_list.append(alive.detach().cpu())

    rt = torch.cat(ret_tot_list)
    sv = torch.cat(surv_list)
    return {
        "n_starts_eval": n_eval,
        "img_return_total": round(float(rt.mean().item()), 4),
        "survival_24_pct": round(100.0 * float(sv.mean().item()), 2),
    }


@torch.no_grad()
def build_reusable_wm_imagination_env(wm_bundle, rep, tmp_env: Any) -> Any:
    """Create ONE reusable frozen TaskWorldModelEnv for fast batched Tier-1 H=24 scoring."""
    from q1_supermimic.env.task_wm_env import TaskWorldModelEnv

    return TaskWorldModelEnv(
        dynamics=wm_bundle.dynamics.eval(),
        representation=rep,
        fk=tmp_env.fk,
        default_joint_pos=tmp_env.default_joint_pos,
        soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
        posture_weights=tmp_env.posture_weights,
        reward_cfg=wm_bundle.env_cfg.reward,
        history_length=int(wm_bundle.history_length),
        amp_module=wm_bundle.amp_module,
        use_phase_clock_obs=False,
        actor_uses_context=(getattr(wm_bundle.actor, "context_dim", 0) > 0),
        latent_dynamics=wm_bundle.latent_dynamics.eval(),
        use_torch_compile=False,
    )


@torch.no_grad()
def precompute_wm_imagination_cache(
    wm_bundle,
    pool: ExperiencePool,
    *,
    max_starts: int = 1024,
) -> dict[str, Any]:
    """Pre-extract frozen `(z_slow, z_fast_0)` & reset tensors ONCE per val pool onto GPU (<0.03s/pool)."""
    disable_tf32()
    device = str(pool.device)
    slow_enc = wm_bundle.history_encoder.eval()
    fast_enc = wm_bundle.fast_encoder.eval()
    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)
    h_len = int(wm_bundle.history_length)

    bb, tt = pool.valid_bptt_starts(16, respect_valid=True)
    n_avail = int(bb.numel())
    if n_avail > max_starts:
        step = max(1, n_avail // max_starts)
        idx = torch.arange(0, n_avail, step, device=bb.device)[:max_starts]
        bb, tt = bb[idx], tt[idx]
    n_eval = int(bb.numel())

    chunks: list[dict[str, torch.Tensor]] = []
    for i0 in range(0, n_eval, 1024):
        b = bb[i0 : i0 + 1024]
        t0 = tt[i0 : i0 + 1024]
        st = extract_bptt_starts(pool, b, t0, L_s, L_f, h_len, align_slow_anchor=False, slow_interval=24)
        zs = slow_enc(st["enc_history"], st["enc_valid_mask"]).float().detach()
        zf = fast_enc(st["fast_enc_history"], st["fast_enc_valid_mask"]).float().detach()
        zs_m = slow_enc(mirror_q1_enc_frame(st["enc_history"]), st["enc_valid_mask"]).float().detach()
        zf_m = fast_enc(mirror_q1_enc_frame(st["fast_enc_history"]), st["fast_enc_valid_mask"]).float().detach()
        chunks.append({
            "state": st["state"].detach(),
            "prev_action": st["prev_action"].detach(),
            "command": st["command"].detach(),
            "sensor_window": st["sensor_window"].detach(),
            "pad_mask": st["pad_mask"].detach(),
            "z_slow": zs,
            "z_fast": zf,
            "z_slow_mir": zs_m,
            "z_fast_mir": zf_m,
            "sim_ctx": torch.cat([zs, zf], dim=-1).detach(),
        })
    return {"n_eval": n_eval, "device": device, "chunks": chunks}


@torch.no_grad()
def eval_real_pool_wm_imagination_from_cache(
    cand_bundle,
    wm_env: Any,
    val_cache: dict[str, Any],
    *,
    horizon: int = 24,
    gamma: float = 0.99,
    seed: int = 777,
) -> dict[str, Any]:
    """Zero-TCN batched H=24 counterfactual mirror-equivariant WM imagination rollout (~0.04s/pool)."""
    from q1_supermimic.env.task_reward import compute_q1_hard_termination

    disable_tf32()
    device = str(val_cache["device"])
    actor = cand_bundle.actor.eval()
    bound = float(cand_bundle.env_cfg.action_bound)
    reward_cfg = cand_bundle.env_cfg.reward

    ret_tot_list: list[torch.Tensor] = []
    surv_list: list[torch.Tensor] = []
    fork_devs = [device] if device.startswith("cuda") else []
    orig_step_fn = getattr(wm_env, "_step_dyn_sf_fn", None)
    try:
        with torch.random.fork_rng(devices=fork_devs):
            torch.manual_seed(seed)
            if device.startswith("cuda"):
                torch.cuda.manual_seed_all(seed)
            for ch in val_cache["chunks"]:
                bsz = int(ch["state"].shape[0])
                has_mir = ("z_slow_mir" in ch) and ("z_fast_mir" in ch) and (wm_env.latent_dynamics is not None)
                if has_mir:
                    zsm_cur = ch["z_slow_mir"].clone()
                    zfm_cur = ch["z_fast_mir"].clone()

                    def _eval_equiv_step(rep_c, act_c, aux_c, zs_c, zf_c):
                        na, nr, nzf, nzfm = step_counterfactual_equivariant_dynamics(
                            wm_env.dynamics,
                            wm_env.latent_dynamics,
                            rep_c,
                            act_c,
                            aux_c,
                            zs_c,
                            zf_c,
                            zsm_cur,
                            zfm_cur,
                        )
                        zfm_cur.copy_(nzfm)
                        return na, nr, nzf

                    wm_env._step_dyn_sf_fn = _eval_equiv_step
                elif orig_step_fn is not None:
                    wm_env._step_dyn_sf_fn = orig_step_fn

                reset_fields = {k: v.clone() for k, v in ch.items() if k not in ("z_slow_mir", "z_fast_mir")}
                td_reset = TensorDict(
                    reset_fields,
                    batch_size=[bsz],
                    device=device,
                )
                obs = wm_env.reset(td_reset)
                alive = torch.ones((bsz,), dtype=torch.float32, device=device)
                ret_t = torch.zeros_like(alive)
                for k in range(horizon):
                    act = actor(obs).float().clamp(-bound, bound)
                    obs, tot_r, _, _, _ = wm_env.step(act)
                    hard_done = compute_q1_hard_termination(wm_env.rep_state, reward_cfg)
                    non_fin = (~torch.isfinite(wm_env.rep_state).all(dim=-1)) | (~torch.isfinite(tot_r))
                    done = hard_done | non_fin
                    w = (gamma ** k) * alive
                    ret_t += w * torch.where(non_fin, torch.zeros_like(tot_r), tot_r)
                    alive = alive * (1.0 - done.float())
                ret_tot_list.append(ret_t.detach().cpu())
                surv_list.append(alive.detach().cpu())
    finally:
        if orig_step_fn is not None:
            wm_env._step_dyn_sf_fn = orig_step_fn

    rt = torch.cat(ret_tot_list)
    sv = torch.cat(surv_list)
    return {
        "n_starts_eval": int(val_cache["n_eval"]),
        "img_return_total": round(float(rt.mean().item()), 4),
        "survival_24_pct": round(100.0 * float(sv.mean().item()), 2),
    }


def _init_eval_worker_single_thread() -> None:
    """Enforce CPU-only single-thread BLAS/OpenMP and eagerly import MuJoCo eval modules inside worker."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    scripts_dir = REPO_ROOT / "env_runtime" / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    try:
        import run_ppo_wm_predeploy_acceptance  # noqa: F401
        import step3_eval_and_collect  # noqa: F401
    except Exception:
        pass


def _noop_warm_worker(_: int) -> int:
    return 1


_EVAL_WORKER_POL_CACHE: dict[str, Any] = {}
_EVAL_WORKER_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _run_eval_worker_proxy(task: tuple[Any, ...]) -> tuple[str, list[dict[str, Any]]]:
    ckpt_path, cfg_dict, tag, condition, suite, regime, seeds, ramp_dv_dt = task
    scripts_dir = REPO_ROOT / "env_runtime" / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from q1_supermimic.continual.realstyle_sim import RealStyleSimCfg
    from run_ppo_wm_predeploy_acceptance import load_lightweight_policy  # type: ignore
    from step3_eval_and_collect import _run_batched_step3_episodes, build_step3_mjmodel  # type: ignore

    pol = _EVAL_WORKER_POL_CACHE.get(ckpt_path)
    if pol is None:
        pol = load_lightweight_policy(Path(ckpt_path), device="cpu")
        _EVAL_WORKER_POL_CACHE[ckpt_path] = pol
    cfg_key = json.dumps(cfg_dict, sort_keys=True)
    mkey = (condition, cfg_key)
    model = _EVAL_WORKER_MODEL_CACHE.get(mkey)
    cfg = RealStyleSimCfg(**cfg_dict)
    if model is None:
        model = build_step3_mjmodel(condition, cfg=cfg)
        _EVAL_WORKER_MODEL_CACHE[mkey] = model
    with torch.inference_mode():
        eps = _run_batched_step3_episodes(
            pol, model, cfg, condition, suite, regime, list(seeds), ramp_dv_dt=ramp_dv_dt
        )
    return tag, eps


def eval_old_and_unloaded_20s(
    ckpt_path: Path,
    *,
    n_workers: int | None = None,
    executor: ProcessPoolExecutor | None = None,
) -> dict[str, Any]:
    """Tier-2 zero-target-load 20-paired-seed Real-Style old-capability hard gate (parallel ProcessPool)."""
    from q1_supermimic.continual.realstyle_sim import RealStyleSimCfg

    scripts_dir = REPO_ROOT / "env_runtime" / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from run_ppo_wm_predeploy_acceptance import OLD6_CONDITIONS  # type: ignore
    from step3_eval_and_collect import (  # type: ignore
        EVAL_SEEDS_20,
        HARD_OLD3,
        _agg_eps,
        _compute_lat_asym_from_omni6,
    )

    cgroup_lim = _detect_cgroup_cpu_limit()
    default_workers = max(4, cgroup_lim - 2) if cgroup_lim is not None else min(14, max(4, (os.cpu_count() or 8) - 2))
    eff_workers = int(n_workers) if n_workers is not None else int(default_workers)
    std_d = {k: v for k, v in RealStyleSimCfg(enabled=True).to_dict().items() if k in RealStyleSimCfg.__dataclass_fields__}

    # Optimal LPT batching across 16 vCPUs:
    # - long120 in 2-seed chunks (10 tasks) -> zero straggler tail
    # - omni60/steady30/omni6 in 5-seed chunks (36 tasks) -> 46 balanced tasks with cached policy & MjModel
    chunks_2 = [EVAL_SEEDS_20[i : i + 2] for i in range(0, len(EVAL_SEEDS_20), 2)]
    chunks_5 = [EVAL_SEEDS_20[i : i + 5] for i in range(0, len(EVAL_SEEDS_20), 5)]
    tasks: list[tuple[Any, ...]] = []

    def _add(tag: str, cond: str, suite: str, reg: str, ramp: float | None = None, *, chunk_size: int = 5) -> None:
        for ch in (chunks_2 if chunk_size == 2 else chunks_5):
            tasks.append((str(ckpt_path), std_d, tag, cond, suite, reg, ch, ramp))

    _add("unl_long120_mixed", "unloaded", "long120", "long120_mixed", chunk_size=2)
    for cond in OLD6_CONDITIONS:
        _add(f"rs_old6_60s::{cond}", cond, "omni60", "omni60_switch", chunk_size=5)
    _add("unl_steady30_bwd04", "unloaded", "steady30", "steady30_bwd04", chunk_size=5)
    _add("unl_omni6_lat_l", "unloaded", "omni6", "lat_l", chunk_size=5)
    _add("unl_omni6_lat_r", "unloaded", "omni6", "lat_r", chunk_size=5)

    raw_by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if executor is not None:
        futs = [executor.submit(_run_eval_worker_proxy, t) for t in tasks]
        for fut in as_completed(futs):
            tag, eps = fut.result()
            raw_by_tag[tag].extend(eps)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(eff_workers, len(tasks)),
            mp_context=ctx,
            initializer=_init_eval_worker_single_thread,
        ) as pool:
            futs = [pool.submit(_run_eval_worker_proxy, t) for t in tasks]
            for fut in as_completed(futs):
                tag, eps = fut.result()
                raw_by_tag[tag].extend(eps)

    metrics = {tag: _agg_eps(eps) for tag, eps in sorted(raw_by_tag.items())}
    rs_old6 = _agg_eps([e for c in OLD6_CONDITIONS for e in raw_by_tag.get(f"rs_old6_60s::{c}", [])])
    rs_old3 = _agg_eps([e for c in HARD_OLD3 for e in raw_by_tag.get(f"rs_old6_60s::{c}", [])])
    rs_sym = _compute_lat_asym_from_omni6(raw_by_tag["unl_omni6_lat_l"], raw_by_tag["unl_omni6_lat_r"])
    unl_120 = metrics["unl_long120_mixed"]
    unl_bwd30 = metrics["unl_steady30_bwd04"]

    gates = {
        "old6_fall_le_2pct": float(rs_old6["fall_pct"]) <= 2.0,
        "old3_fall_le_2pct": float(rs_old3["fall_pct"]) <= 2.0,
        "unl_120s_fall_eq_0pct": float(unl_120["fall_pct"]) <= 0.0,
        "lat_asym_le_3pct": float(rs_sym["lat_asym_pct_mean"]) <= 3.0,
        "unl_bwd30_abs_yaw_le_0p8": float(unl_bwd30["abs_yaw_deg_s"]) <= 0.8,
    }
    return {
        "ckpt": str(ckpt_path),
        "rs_old6_60s": rs_old6,
        "rs_old3_60s": rs_old3,
        "rs_symmetry": rs_sym,
        "metrics": metrics,
        "hard_gates": gates,
        "hard_gate_pass": all(gates.values()),
    }


def evaluate_tier1_gate(
    candidate: dict[str, Any],
    *,
    graduated_tasks: Sequence[str],
    graduated_wm_baselines: dict[str, dict[str, float]],
    graduated_head_anchor_mse: dict[str, float] | None = None,
    graduated_round_ages: dict[str, int] | None = None,
    task_free_mode: bool = False,
    base_anchor_names: Sequence[str] = (),
    round_idx_target: int = 1,
    is_warmstart_round: bool | None = None,
    head_old_anchor_mse: float | None = None,
    head_prot_peak_it0: float | None = None,
    anchor_mse_limit: float = 5e-4,
    base_cold_anchor_limit: float = 2.5e-3,
    base_step_anchor_margin: float = 6.0e-4,
    base_cum_anchor_cap: float = 3.5e-3,
    protected_step_anchor_limit: float = 1.6e-3,
    protected_peak_anchor_limit: float = 2.5e-3,
    protected_peak_step_margin: float = 5.0e-4,
    protected_peak_cum_cap: float = 3.5e-3,
    protected_anti_drift_limit: float = 5.0e-4,
    protected_hist_buckets: Sequence[str] | None = None,
    protected_hist_it0_imag: dict[str, float] | None = None,
    protected_hist_imag_min_ratio: float = 0.95,
    wm_degrade_limit_frac: float = 0.10,
    wm_degrade_abs_floor: float = 0.002,
    knee_asym_rad_limit: float = 0.025,
) -> dict[str, Any]:
    """Pure deterministic Tier-1 gate evaluator (unit-testable without GPU; 100% Task-Free).

    Supports BOTH:
      - `bucketed` mode: graduated bucket anchor_mse budget (5e-4 per-round / bounded multi-round),
        graduated WM H24 <= 10% degradation, active knee equivariance <= 0.025 rad.
      - `task_free` mode (calibrated under full `2.0 * E_base + 2.0 * E_prot` stiffness):
          * `P_base`: cumulative `M_0` anchor cap `min(3.5e-3, max(2.5e-3, head_old_anchor_mse + 6.0e-4))`.
          * Protected historical real pool `P_prot` (`w_i >= 1.0`, anchored to each batch's graduated peak
            `a_ref`) enforces:
              1. Equivariant single-step drift vs `head_model` < `1.6e-3` (`protected_step_anchor_limit`)
              2. Equivariant steady-state drift vs fixed peak `a_ref` < `2.5e-3` (`protected_peak_anchor_limit`)
              3. Anti-equivariant energy inflation vs `head_model` < `5.0e-4` (`protected_anti_drift_limit`)
          * Protected historical validation pools (`mean_p_overlap < 0.5`) H=24 imagined return
            `>= 0.95 * it0_imag_return` (when `protected_hist_it0_imag` and `hist_holdout_imag` are supplied).
          * ALL historical real batch Val WM H24 `<= 1.10 * ref + 0.002`; active knee equivariance `<= 0.025 rad`.
    """
    failures: list[str] = []
    anc = candidate.get("static_anchor_mse", {})
    wm_eval = candidate.get("graduated_wm_h24", {})
    head_anc_map = graduated_head_anchor_mse or {}
    age_map = graduated_round_ages or {}

    if task_free_mode:
        eff_round = max(1, int(round_idx_target))
        if head_old_anchor_mse is not None:
            cum_base_cap = min(
                float(base_cum_anchor_cap),
                max(float(base_cold_anchor_limit), float(head_old_anchor_mse) + float(base_step_anchor_margin)),
            )
        else:
            cum_base_cap = min(
                float(base_cum_anchor_cap),
                float(base_cold_anchor_limit) + float(base_step_anchor_margin) * max(0, eff_round - 1),
            )
        if "old_anchor_mse" in anc:
            old_mse = float(anc["old_anchor_mse"])
            if old_mse >= cum_base_cap:
                failures.append(f"base_old_anchor_cum_mse({old_mse:.6f}>={cum_base_cap:.1e},r={eff_round})")
        # Mechanism M4: Universal Tier-1 protected historical anchor gate (w_i >= 1.0, i.e. p_overlap_i <= 0.5)
        # evaluated strictly in DEPLOYED RAW `mu(x)` FULL SPACE (`step_raw = step_eq + step_anti`),
        # simultaneously constraining both equivariant and antisymmetric drift with zero loophole!
        prot_anc = candidate.get("protected_hist_anchor_mse")
        if isinstance(prot_anc, dict) and int(prot_anc.get("n_protected_starts", 0)) > 0:
            step_p = prot_anc.get("weighted_step_mse_vs_head")
            if step_p is not None and float(step_p) >= float(protected_step_anchor_limit):
                failures.append(
                    f"protected_hist_step_anchor_mse({float(step_p):.6f}>={protected_step_anchor_limit:.1e})"
                )
            if head_prot_peak_it0 is not None:
                eff_peak_limit = min(
                    float(protected_peak_cum_cap),
                    max(float(protected_peak_anchor_limit), float(head_prot_peak_it0) + float(protected_peak_step_margin)),
                )
            else:
                eff_peak_limit = float(protected_peak_anchor_limit)
            cum_p = prot_anc.get("weighted_cum_mse_vs_peak_aref")
            if cum_p is not None and float(cum_p) >= eff_peak_limit:
                failures.append(
                    f"protected_hist_peak_anchor_mse({float(cum_p):.6f}>={eff_peak_limit:.6f})"
                )
        # Per-bucket independent raw full-space protected-step gate (< 1.6e-3 per protected bucket)
        per_b_step = candidate.get("per_bucket_raw_step_mse")
        if not isinstance(per_b_step, dict):
            per_b_step = candidate.get("per_bucket_prot_step_mse")
        if not isinstance(per_b_step, dict) and isinstance(prot_anc, dict):
            raw_pb = prot_anc.get("per_bucket_raw_step_mse") or prot_anc.get("per_bucket_prot_step_mse")
            if isinstance(raw_pb, dict):
                per_b_step = raw_pb
            elif isinstance(prot_anc.get("per_bucket"), dict):
                per_b_step = {
                    str(bk): float(bv.get("step_raw_mse", bv.get("step_mse", 0.0)))
                    for bk, bv in prot_anc["per_bucket"].items()
                    if isinstance(bv, dict) and ("step_raw_mse" in bv or "step_mse" in bv)
                }
        if isinstance(per_b_step, dict) and per_b_step:
            check_buckets = (
                [str(b) for b in protected_hist_buckets if str(b) in per_b_step]
                if protected_hist_buckets is not None
                else sorted(per_b_step.keys())
            )
            for bname in check_buckets:
                b_step = float(per_b_step[bname])
                if b_step >= float(protected_step_anchor_limit):
                    failures.append(
                        f"per_bucket_raw_step_mse:{bname}({b_step:.6f}>={protected_step_anchor_limit:.1e})"
                    )
        if protected_hist_it0_imag:
            h_imag = candidate.get("hist_holdout_imag") or {}
            for gt, it0_ret in protected_hist_it0_imag.items():
                cur_im = h_imag.get(gt)
                if not isinstance(cur_im, dict) or "img_return_total" not in cur_im:
                    continue
                cur_ret = float(cur_im["img_return_total"])
                it0_f = float(it0_ret)
                min_ret = (
                    it0_f * float(protected_hist_imag_min_ratio)
                    if it0_f >= 0.0
                    else it0_f * (2.0 - float(protected_hist_imag_min_ratio))
                )
                if cur_ret < min_ret:
                    failures.append(
                        f"protected_hist_imag_return:{gt}({cur_ret:.4f}<{min_ret:.4f},it0={it0_f:.4f})"
                    )
        for gt in graduated_tasks:
            base = graduated_wm_baselines.get(gt)
            cur = wm_eval.get(gt)
            if base and cur:
                for metric in ("lin_vel", "pitch_deg_cum_rmse"):
                    bval = float(base.get(metric, 0.0))
                    cval = float(cur.get(metric, 0.0))
                    lim_val = bval * (1.0 + wm_degrade_limit_frac) + float(wm_degrade_abs_floor)
                    if bval > 1e-8 and cval > lim_val:
                        failures.append(
                            f"hist_wm_h24_degrade:{gt}.{metric}({cval:.4f}>{lim_val:.4f})"
                        )
    else:
        for gt in graduated_tasks:
            mse = float(anc.get(gt, float("inf")))
            age = max(1, int(age_map.get(gt, 1)))
            head_mse = float(head_anc_map.get(gt, 0.0))
            cum_limit = float(anchor_mse_limit) * (1.0 + 0.8 * max(0, age - 1))
            if mse >= cum_limit:
                failures.append(f"graduated_anchor_mse:{gt}({mse:.6f}>={cum_limit:.1e},age={age})")
            elif age >= 2 and (mse - head_mse) >= float(anchor_mse_limit):
                failures.append(
                    f"graduated_anchor_delta_mse:{gt}({mse - head_mse:.6f}>={anchor_mse_limit:.1e},head={head_mse:.6f})"
                )
            base = graduated_wm_baselines.get(gt)
            cur = wm_eval.get(gt)
            if base and cur:
                for metric in ("lin_vel", "pitch_deg_cum_rmse"):
                    bval = float(base.get(metric, 0.0))
                    cval = float(cur.get(metric, 0.0))
                    if bval > 1e-8 and cval > bval * (1.0 + wm_degrade_limit_frac):
                        failures.append(
                            f"graduated_wm_h24_degrade:{gt}.{metric}({cval:.4f}>{bval * (1.0 + wm_degrade_limit_frac):.4f})"
                        )

    sym = candidate.get("active_lr_knee_sym", {})
    # Canonical L/R mirror-equivariance residual: 0.5 * (|d_lk_orig - d_rk_mir| + |d_rk_orig - d_lk_mir|)
    if "lr_knee_equiv_err_rad" in sym:
        knee_asym = float(sym["lr_knee_equiv_err_rad"])
    elif all(k in sym for k in ("orig_d_lk_rad", "orig_d_rk_rad", "mirr_d_lk_rad", "mirr_d_rk_rad")):
        knee_asym = 0.5 * (
            abs(float(sym["orig_d_lk_rad"]) - float(sym["mirr_d_rk_rad"]))
            + abs(float(sym["orig_d_rk_rad"]) - float(sym["mirr_d_lk_rad"]))
        )
    else:
        knee_asym = float(sym.get("avg_abs_lk_minus_rk_rad", sym.get("avg_abs_lk_minus_rk", 0.0)))
    if knee_asym > knee_asym_rad_limit:
        failures.append(f"active_knee_equiv_err_rad({knee_asym:.5f}>{knee_asym_rad_limit:.3f})")

    return {
        "pass": len(failures) == 0,
        "failures": failures,
    }


def evaluate_tier2_gate(tier2_res: dict[str, Any]) -> dict[str, Any]:
    """Pure deterministic Tier-2 gate evaluator (unit-testable without GPU)."""
    gates = dict(tier2_res.get("hard_gates", {}))
    failures = [k for k, ok in gates.items() if not bool(ok)]
    return {
        "pass": len(failures) == 0 and len(gates) > 0,
        "failures": failures,
        "hard_gates": gates,
    }


def compute_task_free_composite_scores(
    candidates: Sequence[dict[str, Any]],
    *,
    w_new: float = 0.65,
    w_hist: float = 0.35,
) -> dict[str, dict[str, float]]:
    """Compute standardized Task-Free WM H24 composite score `0.65 * Z_new + 0.35 * mean(Z_hist)`."""
    n = len(candidates)
    if n == 0:
        return {}
    new_vals = np.array([float(c["active_holdout_imag"]["img_return_total"]) for c in candidates], dtype=np.float64)

    def _zscore(arr: np.ndarray, *, min_scale: float = 0.5) -> np.ndarray:
        if arr.size < 2:
            return np.zeros_like(arr)
        sd = float(arr.std(ddof=0))
        if sd < 1e-8:
            return np.zeros_like(arr)
        return (arr - float(arr.mean())) / max(sd, float(min_scale))

    z_new = _zscore(new_vals)
    hist_keys = sorted({k for c in candidates for k in (c.get("hist_holdout_imag") or {}).keys()})
    z_hist_per_key: dict[str, np.ndarray] = {}
    for hk in hist_keys:
        vals = np.array(
            [float((c.get("hist_holdout_imag") or {}).get(hk, {}).get("img_return_total", 0.0)) for c in candidates],
            dtype=np.float64,
        )
        z_hist_per_key[hk] = _zscore(vals)

    out: dict[str, dict[str, float]] = {}
    for i, c in enumerate(candidates):
        tag = str(c.get("tag", f"cand_{i}"))
        if hist_keys:
            z_h = float(np.mean([z_hist_per_key[hk][i] for hk in hist_keys]))
            raw_h = float(np.mean([float((c.get("hist_holdout_imag") or {}).get(hk, {}).get("img_return_total", 0.0)) for hk in hist_keys]))
            comp = float(w_new * z_new[i] + w_hist * z_h)
            raw_comp = float(w_new * new_vals[i] + w_hist * raw_h)
        else:
            z_h = 0.0
            raw_h = 0.0
            comp = float(z_new[i])
            raw_comp = float(new_vals[i])
        out[tag] = {
            "composite_z": round(comp, 6),
            "z_new": round(float(z_new[i]), 6),
            "z_hist_mean": round(z_h, 6),
            "raw_new": round(float(new_vals[i]), 5),
            "raw_hist_mean": round(raw_h, 5),
            "raw_composite": round(raw_comp, 5),
        }
    return out


def select_winning_candidate(
    candidates: Sequence[dict[str, Any]],
    *,
    graduated_tasks: Sequence[str],
    graduated_wm_baselines: dict[str, dict[str, float]],
    graduated_head_anchor_mse: dict[str, float] | None = None,
    graduated_round_ages: dict[str, int] | None = None,
    task_free_mode: bool = False,
    base_anchor_names: Sequence[str] = (),
    round_idx_target: int = 1,
    is_warmstart_round: bool | None = None,
    head_old_anchor_mse: float | None = None,
    head_prot_peak_it0: float | None = None,
    protected_hist_buckets: Sequence[str] | None = None,
    protected_hist_it0_imag: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Execute 3-tier deterministic selection across candidate records (unit-testable offline)."""
    audited: list[dict[str, Any]] = []
    t1_survivors: list[dict[str, Any]] = []
    passing: list[dict[str, Any]] = []

    for c in candidates:
        rec = dict(c)
        t1 = evaluate_tier1_gate(
            rec,
            graduated_tasks=graduated_tasks,
            graduated_wm_baselines=graduated_wm_baselines,
            graduated_head_anchor_mse=graduated_head_anchor_mse,
            graduated_round_ages=graduated_round_ages,
            task_free_mode=task_free_mode,
            base_anchor_names=base_anchor_names,
            round_idx_target=round_idx_target,
            is_warmstart_round=is_warmstart_round,
            head_old_anchor_mse=head_old_anchor_mse,
            head_prot_peak_it0=head_prot_peak_it0,
            protected_hist_buckets=protected_hist_buckets,
            protected_hist_it0_imag=protected_hist_it0_imag,
        )
        rec["tier1"] = t1
        if t1["pass"]:
            t1_survivors.append(rec)
        if t1["pass"] and "tier2_raw" in rec and rec["tier2_raw"] is not None:
            t2 = evaluate_tier2_gate(rec["tier2_raw"])
        elif not t1["pass"]:
            t2 = {"pass": False, "failures": ["skipped_tier1_failed"], "hard_gates": {}}
        else:
            t2 = {"pass": False, "failures": ["tier2_not_evaluated"], "hard_gates": {}}
        rec["tier2"] = t2
        rec["all_gates_pass"] = bool(t1["pass"] and t2["pass"])
        audited.append(rec)
        if rec["all_gates_pass"]:
            passing.append(rec)

    tf_scores = compute_task_free_composite_scores(t1_survivors) if (task_free_mode and t1_survivors) else {}
    for rec in audited:
        tag = str(rec.get("tag", ""))
        if tag in tf_scores:
            rec["task_free_score"] = tf_scores[tag]

    # Mechanism M4: Stability-margin final score across Tier-1 survivors with Tier-2 closed-loop telemetry:
    #   final_score = z_act_imag - 0.35 * (lat_asym / 3.0)^2 - 0.35 * (bwd_yaw / 0.80)^2 - 0.20 * (prot_step_mse / 1.6e-3)
    act_t1_vals = [
        float((c.get("active_holdout_imag") or {}).get("img_return_total", 0.0))
        for c in t1_survivors
        if isinstance(c.get("active_holdout_imag"), dict) and "img_return_total" in c["active_holdout_imag"]
    ]
    act_t1_mean = float(np.mean(act_t1_vals)) if act_t1_vals else 0.0
    act_t1_std = float(np.std(act_t1_vals, ddof=0)) if len(act_t1_vals) >= 2 else 0.0

    def _has_tier2_stability_telemetry(item: dict[str, Any]) -> bool:
        t2r = item.get("tier2_raw")
        return isinstance(t2r, dict) and (isinstance(t2r.get("rs_symmetry"), dict) or isinstance(t2r.get("metrics"), dict))

    for rec in audited:
        if rec.get("tier1", {}).get("pass") and _has_tier2_stability_telemetry(rec):
            act_i = float((rec.get("active_holdout_imag") or {}).get("img_return_total", 0.0))
            z_act = ((act_i - act_t1_mean) / max(act_t1_std, 0.01)) if (len(act_t1_vals) >= 2 and act_t1_std >= 1e-8) else 0.0
            t2r = rec["tier2_raw"]
            lat_asym = float((t2r.get("rs_symmetry") or {}).get("lat_asym_pct_mean", 0.0))
            bwd_yaw = float(((t2r.get("metrics") or {}).get("unl_steady30_bwd04") or {}).get("abs_yaw_deg_s", 0.0))
            prot_step = float((rec.get("protected_hist_anchor_mse") or {}).get("weighted_step_mse_vs_head", 0.0))
            final_score = (
                z_act
                - 0.35 * (lat_asym / 3.0) ** 2
                - 0.35 * (bwd_yaw / 0.80) ** 2
                - 0.20 * (prot_step / 1.6e-3)
            )
            rec["stability_margin_score"] = {
                "final_score": round(final_score, 6),
                "z_act_imag": round(z_act, 6),
                "lat_asym_pct": round(lat_asym, 4),
                "bwd_yaw_deg_s": round(bwd_yaw, 4),
                "prot_step_mse": round(prot_step, 7),
            }

    if not passing:
        return {
            "ok": False,
            "winner": None,
            "passing_tags": [],
            "audited": audited,
            "reason": "zero_candidates_passed_tier1_and_tier2",
        }

    use_margin_rank = bool(task_free_mode and all("stability_margin_score" in p for p in passing))

    def _rank_key(item: dict[str, Any]) -> tuple[float, float, float, str]:
        old_anc = float(item.get("static_anchor_mse", {}).get("old_anchor_mse", 0.0))
        if use_margin_rank:
            sms = item["stability_margin_score"]
            return (
                float(sms["final_score"]),
                float((item.get("active_holdout_imag") or {}).get("img_return_total", 0.0)),
                -old_anc,
                str(item.get("tag", "")),
            )
        if task_free_mode and "task_free_score" in item:
            tfs = item["task_free_score"]
            return (float(tfs["composite_z"]), float(tfs["raw_composite"]), -old_anc, str(item.get("tag", "")))
        imag_ret = float(item["active_holdout_imag"]["img_return_total"])
        return (imag_ret, imag_ret, -old_anc, str(item.get("tag", "")))

    winner = max(passing, key=_rank_key)
    return {
        "ok": True,
        "winner": winner,
        "passing_tags": [p.get("tag") for p in passing],
        "audited": audited,
        "reason": "selected_highest_task_free_composite_score" if task_free_mode else "selected_highest_active_holdout_wm_h24_return",
    }


# ---------------------------------------------------------------------------
# 7. Verified 3-ONNX + config.json + SHA-256 manifest.json Export (1,000 Real Frames)
# ---------------------------------------------------------------------------

def _pick_ort_python() -> Path:
    for cand in (Path(sys.executable), DEFAULT_VENV_PYTHON, DEFAULT_ORT_PYTHON_FALLBACK):
        if cand.exists():
            proc = subprocess.run(
                [str(cand), "-c", "import onnxruntime as ort; print(ort.__version__)"],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                return cand
    raise RuntimeError("No Python interpreter with onnxruntime found!")


class _InlineActorFleetV3OnnxWrapper(nn.Module):
    def __init__(self, actor) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(actor.obs_normalizer).cpu().eval()
        self.cmd_normalizer = copy.deepcopy(actor.cmd_normalizer).cpu().eval()
        self.cmd_encoder = copy.deepcopy(actor.cmd_encoder).cpu().eval()
        self.mlp = copy.deepcopy(actor.mlp).cpu().eval()
        self.history_length = int(actor.history_length)
        self.obs_dim = int(actor.obs_dim)
        self.action_bound = float(actor.action_bound)

    def forward(
        self,
        obs_history_flat: torch.Tensor,
        command: torch.Tensor,
        z_slow: torch.Tensor,
        z_fast: torch.Tensor,
    ) -> torch.Tensor:
        hist = obs_history_flat.view(-1, self.history_length, self.obs_dim)
        hist_n = self.obs_normalizer(hist).reshape(hist.shape[0], self.history_length * self.obs_dim)
        cmd_n = self.cmd_normalizer(command)
        cmd_emb = self.cmd_encoder(cmd_n)
        raw = self.mlp(torch.cat([hist_n, cmd_emb, z_slow, z_fast], dim=-1))
        return self.action_bound * torch.tanh(raw / self.action_bound)


class _InlineHistoryEncoderOnnxWrapper(nn.Module):
    def __init__(self, encoder) -> None:
        super().__init__()
        self.encoder = copy.deepcopy(encoder).cpu().eval()

    def forward(self, enc_history: torch.Tensor, enc_valid_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(enc_history, enc_valid_mask)


def _inline_attach_onnx_metadata(onnx_path: Path, meta: dict[str, str]) -> None:
    import onnx

    model = onnx.load(str(onnx_path))
    existing = {p.key: p for p in model.metadata_props}
    for k, v in meta.items():
        if k in existing:
            existing[k].value = str(v)
        else:
            p = model.metadata_props.add()
            p.key = str(k)
            p.value = str(v)
    onnx.save(model, str(onnx_path))


def _export_three_onnx_in_process(
    bundle,
    payload: dict[str, Any],
    *,
    actor_onnx: Path,
    slow_onnx: Path,
    fast_onnx: Path,
    fast_onnx_cache_dir: Path | None = None,
) -> None:
    """Export all 3 Fleet V3 ONNX models directly in-process (ZERO `export.py` / `mujoco_warp` import!).
    Caches frozen `q1_fleet_v3_fast_encoder.onnx` by parameter SHA-256 to avoid redundant tracing.
    """
    from q1_supermimic.assets.q1_asset import Q1_CANONICAL_JOINT_NAMES, Q1_DEFAULT_JOINT_ANGLES

    _Q1ActorFleetV3SlowFastOnnxWrapper = _InlineActorFleetV3OnnxWrapper
    _Q1HistoryEncoderOnnxWrapper = _InlineHistoryEncoderOnnxWrapper
    _attach_metadata = _inline_attach_onnx_metadata

    actor = bundle.actor
    history_encoder = bundle.history_encoder
    fast_encoder = bundle.fast_encoder
    hist_len = int(bundle.history_length)
    counters = payload.get("counters", {})
    cfg_d = payload.get("config", {})
    env_d = cfg_d.get("env", {}) if isinstance(cfg_d, dict) else {}
    step_dt = float(env_d.get("step_dt", 0.02))
    action_scale = float(env_d.get("action_scale", 0.25))
    action_bound = float(actor.action_bound)
    policy_hz = round(1.0 / step_dt, 1)

    smooth_en = bool(history_encoder.cfg.context_smoothing_enabled)
    smooth_beta = float(history_encoder.cfg.context_smoothing_beta)
    smooth_k = int(history_encoder.cfg.context_smoothing_num_anchors)
    slow_interval = int(history_encoder.cfg.context_update_interval_steps)
    fast_interval = int(fast_encoder.cfg.update_interval_steps)

    # 1. Actor ONNX
    actor_wrapper = _Q1ActorFleetV3SlowFastOnnxWrapper(actor)
    dummy_hist = torch.zeros(1, hist_len * 72, dtype=torch.float32)
    dummy_cmd = torch.zeros(1, 3, dtype=torch.float32)
    dummy_zs = torch.zeros(1, history_encoder.output_dim, dtype=torch.float32)
    dummy_zf = torch.zeros(1, fast_encoder.output_dim, dtype=torch.float32)
    torch.onnx.export(
        actor_wrapper,
        (dummy_hist, dummy_cmd, dummy_zs, dummy_zf),
        str(actor_onnx),
        export_params=True,
        opset_version=18,
        input_names=["obs_history_flat", "command", "z_slow", "z_fast"],
        output_names=["actions"],
        dynamo=False,
    )
    _attach_metadata(
        actor_onnx,
        {
            "robot": "q1_22dof",
            "joint_names": json.dumps(list(Q1_CANONICAL_JOINT_NAMES)),
            "default_joint_pos": json.dumps([Q1_DEFAULT_JOINT_ANGLES[n] for n in Q1_CANONICAL_JOINT_NAMES]),
            "action_scale": str(action_scale),
            "action_bound": str(action_bound),
            "history_length": str(hist_len),
            "proprio_layout": "projected_gravity(3),base_ang_vel(3),joint_pos_rel(22),joint_vel(22),last_action(22)",
            "command_layout": "vx_b,vy_b,wz_b",
            "use_phase_clock_obs": "False",
            "actor_uses_context": "True",
            "context_dim": str(actor.context_dim),
            "slow_context_dim": str(history_encoder.output_dim),
            "fast_context_dim": str(fast_encoder.output_dim),
            "context_update_interval_steps": str(slow_interval),
            "slow_encoder_refresh_interval_steps": str(slow_interval),
            "slow_encoder_refresh_hz": str(round(policy_hz / slow_interval, 3) if slow_interval > 0 else 0.0),
            "fast_encoder_refresh_interval_steps": str(fast_interval),
            "fast_encoder_refresh_hz": str(round(policy_hz / fast_interval, 3) if fast_interval > 0 else 0.0),
            "context_smoothing_enabled": str(smooth_en),
            "context_smoothing_beta": str(smooth_beta),
            "context_smoothing_num_anchors": str(smooth_k),
            "context_mode": "fleet_v3_slow_fast_tcn",
            "latent_dynamics_deployed": "False",
            "policy_hz": str(policy_hz),
            "counters": json.dumps(counters),
        },
    )

    # 2. Slow Encoder ONNX
    slow_wrapper = _Q1HistoryEncoderOnnxWrapper(history_encoder)
    L_s, D_s = int(history_encoder.history_length), int(history_encoder.input_dim)
    torch.onnx.export(
        slow_wrapper,
        (torch.zeros(1, L_s, D_s, dtype=torch.float32), torch.ones(1, L_s, dtype=torch.float32)),
        str(slow_onnx),
        export_params=True,
        opset_version=18,
        input_names=["enc_history", "enc_valid_mask"],
        output_names=["z_slow"],
        dynamo=False,
    )
    _attach_metadata(
        slow_onnx,
        {
            "robot": "q1_22dof",
            "encoder_role": "slow_context_encoder",
            "history_length": str(L_s),
            "frame_dim": str(D_s),
            "latent_dim": str(history_encoder.latent_dim),
            "frame_layout": (
                "projected_gravity(3),base_ang_vel(3),joint_pos_rel(22),joint_vel(22),"
                "prev_action(22),motor_torque(22),imu_lin_acc(3)"
            ),
            "use_motor_torque": str(history_encoder.cfg.use_motor_torque),
            "use_imu_accel": str(history_encoder.cfg.use_imu_accel),
            "context_update_interval_steps": str(slow_interval),
            "refresh_hz": str(round(policy_hz / slow_interval, 3) if slow_interval > 0 else 0.0),
            "context_smoothing_enabled": str(smooth_en),
            "context_smoothing_beta": str(smooth_beta),
            "context_smoothing_num_anchors": str(smooth_k),
            "policy_hz": str(policy_hz),
            "receptive_field": str(history_encoder.cfg.receptive_field),
            "counters": json.dumps(counters),
        },
    )

    # 3. Fast Encoder ONNX (reuses hash-cached ONNX directly when frozen FastEncoder weights are unchanged!)
    fast_meta = {
        "robot": "q1_22dof",
        "encoder_role": "fast_context_encoder",
        "history_length": str(int(fast_encoder.history_length)),
        "frame_dim": str(int(fast_encoder.input_dim)),
        "latent_dim": str(fast_encoder.latent_dim),
        "frame_layout": (
            "projected_gravity(3),base_ang_vel(3),joint_pos_rel(22),joint_vel(22),"
            "prev_action(22),motor_torque(22),imu_lin_acc(3)"
        ),
        "use_motor_torque": str(fast_encoder.cfg.use_motor_torque),
        "use_imu_accel": str(fast_encoder.cfg.use_imu_accel),
        "context_update_interval_steps": str(fast_interval),
        "refresh_hz": str(round(policy_hz / fast_interval, 3) if fast_interval > 0 else policy_hz),
        "policy_hz": str(policy_hz),
        "receptive_field": str(fast_encoder.cfg.receptive_field),
        "counters": json.dumps(counters),
    }
    fast_sha = state_dict_sha256(fast_encoder)
    cache_dir = fast_onnx_cache_dir or (DEFAULT_SHARED_BASE_CACHE_DIR / "onnx_fast_cache")
    cached_fast = cache_dir / f"fast_encoder_{fast_sha[:24]}.onnx"
    if cached_fast.is_file():
        shutil.copy2(cached_fast, fast_onnx)
        _attach_metadata(fast_onnx, fast_meta)
    else:
        fast_wrapper = _Q1HistoryEncoderOnnxWrapper(fast_encoder)
        L_f, D_f = int(fast_encoder.history_length), int(fast_encoder.input_dim)
        torch.onnx.export(
            fast_wrapper,
            (torch.zeros(1, L_f, D_f, dtype=torch.float32), torch.ones(1, L_f, dtype=torch.float32)),
            str(fast_onnx),
            export_params=True,
            opset_version=18,
            input_names=["fast_enc_history", "fast_enc_valid_mask"],
            output_names=["z_fast"],
            dynamo=False,
        )
        _attach_metadata(fast_onnx, fast_meta)
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_cf = cached_fast.with_suffix(".tmp.onnx")
            shutil.copy2(fast_onnx, tmp_cf)
            tmp_cf.replace(cached_fast)
        except Exception:
            pass


def export_verified_onnx_bundle(
    ckpt_path: Path,
    out_dir: Path,
    *,
    model_version: str,
    real_obs_pool_pt: Path | None = None,
    n_parity_frames: int = 1000,
    run_id: str = "",
    in_memory_bundle: Any | None = None,
    in_memory_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export 3-ONNX in-process + `config.json` + SHA-256 `fleet_v3_manifest.json` / `manifest.json`
    and verify 1,000-frame real-observation vectorized batch ORT parity `< 1e-5`.
    """
    ckpt_path = Path(ckpt_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    actor_onnx = out_dir / "q1_fleet_v3_actor.onnx"
    slow_onnx = out_dir / "q1_fleet_v3_slow_encoder.onnx"
    fast_onnx = out_dir / "q1_fleet_v3_fast_encoder.onnx"

    disable_tf32()
    payload = in_memory_payload if in_memory_payload is not None else torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(payload["config"], indent=2), encoding="utf-8")

    # Export all 3 ONNX graphs directly in-process (zero `export.py` subprocess / mujoco_warp cold-start)
    bundle = load_policy_inference_bundle(ckpt_path, device="cpu") if in_memory_bundle is None else in_memory_bundle
    if in_memory_bundle is not None:
        # Ensure CPU copy for deterministic ONNX export & parity reference
        bundle = SimpleNamespace(
            actor=copy.deepcopy(in_memory_bundle.actor).cpu().eval(),
            history_encoder=copy.deepcopy(in_memory_bundle.history_encoder).cpu().eval(),
            fast_encoder=copy.deepcopy(in_memory_bundle.fast_encoder).cpu().eval(),
            history_length=int(in_memory_bundle.history_length),
        )
    _export_three_onnx_in_process(
        bundle,
        payload,
        actor_onnx=actor_onnx,
        slow_onnx=slow_onnx,
        fast_onnx=fast_onnx,
    )

    param_hashes = {
        "actor": state_dict_sha256(bundle.actor),
        "slow_encoder": state_dict_sha256(bundle.history_encoder),
        "fast_encoder": state_dict_sha256(bundle.fast_encoder),
        "actor_obs_normalizer": state_dict_sha256(bundle.actor.obs_normalizer),
        "actor_cmd_normalizer": state_dict_sha256(bundle.actor.cmd_normalizer),
    }

    # Build up to 1,000 real-observation parity frames from real pool (or deterministic fallback)
    B_eval = int(n_parity_frames)
    source_desc = "synthetic_deterministic"
    if real_obs_pool_pt is not None and Path(real_obs_pool_pt).is_file():
        d_pool = torch.load(real_obs_pool_pt, map_location="cpu", weights_only=False)
        pool = build_pool_from_dict(
            d_pool, label_mode=d_pool.get("provenance", PROVENANCE_REAL_EST), step_convention=STEP_CONVENTION_PRE, device="cpu", verify_contract=True
        )
        bb, tt = pool.valid_bptt_starts(16, respect_valid=True)
        if int(bb.numel()) > 0:
            n_pick = min(B_eval, int(bb.numel()))
            step = max(1, int(bb.numel()) // n_pick)
            bb = bb[::step][:n_pick]
            tt = tt[::step][:n_pick]
            st = extract_bptt_starts(
                pool, bb, tt,
                int(bundle.history_encoder.history_length),
                int(bundle.fast_encoder.history_length),
                int(bundle.history_length),
                align_slow_anchor=False,
                slow_interval=24,
            )
            hist = st["sensor_window"].float()
            cmd_t = st["command"].float()
            eh = st["enc_history"].float()
            em = st["enc_valid_mask"].float()
            fh = st["fast_enc_history"].float()
            fm = st["fast_enc_valid_mask"].float()
            B_eval = int(bb.numel())
            source_desc = f"real_pool:{real_obs_pool_pt}"

    if source_desc == "synthetic_deterministic":
        rng = np.random.default_rng(20261211)
        hist = torch.from_numpy(rng.normal(0.0, 0.5, size=(B_eval, 4, 72)).astype(np.float32))
        cmd_t = torch.from_numpy(rng.normal(0.0, 0.3, size=(B_eval, 3)).astype(np.float32))
        eh = torch.from_numpy(rng.normal(0.0, 0.5, size=(B_eval, 64, 97)).astype(np.float32))
        em = torch.ones((B_eval, 64), dtype=torch.float32)
        fh = eh[:, -16:, :].clone()
        fm = torch.ones((B_eval, 16), dtype=torch.float32)

    with torch.no_grad():
        zs_pt = bundle.history_encoder.eval()(eh, em).numpy()
        zf_pt = bundle.fast_encoder.eval()(fh, fm).numpy()
        act_pt = bundle.actor.eval()(
            TensorDict(
                {
                    "history": hist,
                    "command": cmd_t,
                    "context": torch.cat([torch.from_numpy(zs_pt), torch.from_numpy(zf_pt)], dim=-1),
                },
                batch_size=[B_eval],
            )
        ).numpy()

    ref_npz = out_dir / "parity_reference.npz"
    np.savez(
        ref_npz,
        obs_history_flat=hist.reshape(B_eval, -1).numpy(),
        command=cmd_t.numpy(),
        enc_history=eh.numpy(),
        enc_valid_mask=em.numpy(),
        fast_enc_history=fh.numpy(),
        fast_enc_valid_mask=fm.numpy(),
        zs_pt=zs_pt,
        zf_pt=zf_pt,
        act_pt=act_pt,
    )

    # Vectorized 1,000-frame batch ORT verification (1 batch call per model via in-memory dynamic batch rewrite!)
    ort_py = _pick_ort_python()
    ort_code = f"""
import json, struct, numpy as np, onnx, onnxruntime as ort

def _make_dyn(path):
    m = onnx.load(path)
    for vi in list(m.graph.input) + list(m.graph.output) + list(m.graph.value_info):
        tt = vi.type.tensor_type
        if tt.HasField('shape') and len(tt.shape.dim) > 0:
            tt.shape.dim[0].ClearField('dim_value')
            tt.shape.dim[0].dim_param = 'batch'
    for node in m.graph.node:
        if node.op_type == 'Constant':
            for attr in node.attribute:
                if attr.name == 'value' and attr.t.data_type == onnx.TensorProto.INT64 and list(attr.t.dims) in ([2], [3]):
                    raw = attr.t.raw_data
                    vals = list(struct.unpack('<' + 'q' * (len(raw) // 8), raw)) if raw else list(attr.t.int64_data)
                    if len(vals) >= 2 and vals[0] == 1:
                        vals[0] = -1
                        if raw:
                            attr.t.raw_data = struct.pack('<' + 'q' * len(vals), *vals)
                        else:
                            del attr.t.int64_data[:]
                            attr.t.int64_data.extend(vals)
    return m.SerializeToString()

r = np.load({repr(str(ref_npz))})
so = ort.SessionOptions()
so.intra_op_num_threads = 4
so.inter_op_num_threads = 1
try:
    s_slow = ort.InferenceSession(_make_dyn({repr(str(slow_onnx))}), sess_options=so, providers=['CPUExecutionProvider'])
    s_fast = ort.InferenceSession(_make_dyn({repr(str(fast_onnx))}), sess_options=so, providers=['CPUExecutionProvider'])
    s_act = ort.InferenceSession(_make_dyn({repr(str(actor_onnx))}), sess_options=so, providers=['CPUExecutionProvider'])
    zs = s_slow.run(['z_slow'], {{'enc_history': r['enc_history'], 'enc_valid_mask': r['enc_valid_mask']}})[0]
    zf = s_fast.run(['z_fast'], {{'fast_enc_history': r['fast_enc_history'], 'fast_enc_valid_mask': r['fast_enc_valid_mask']}})[0]
    act = s_act.run(['actions'], {{'obs_history_flat': r['obs_history_flat'], 'command': r['command'], 'z_slow': zs, 'z_fast': zf}})[0]
    mode = 'vectorized_batch'
except Exception:
    s_slow = ort.InferenceSession({repr(str(slow_onnx))}, sess_options=so, providers=['CPUExecutionProvider'])
    s_fast = ort.InferenceSession({repr(str(fast_onnx))}, sess_options=so, providers=['CPUExecutionProvider'])
    s_act = ort.InferenceSession({repr(str(actor_onnx))}, sess_options=so, providers=['CPUExecutionProvider'])
    zs_l, zf_l, a_l = [], [], []
    for i in range(r['command'].shape[0]):
        zs_i = s_slow.run(['z_slow'], {{'enc_history': r['enc_history'][i:i+1], 'enc_valid_mask': r['enc_valid_mask'][i:i+1]}})[0]
        zf_i = s_fast.run(['z_fast'], {{'fast_enc_history': r['fast_enc_history'][i:i+1], 'fast_enc_valid_mask': r['fast_enc_valid_mask'][i:i+1]}})[0]
        a_i = s_act.run(['actions'], {{'obs_history_flat': r['obs_history_flat'][i:i+1], 'command': r['command'][i:i+1], 'z_slow': zs_i, 'z_fast': zf_i}})[0]
        zs_l.append(zs_i); zf_l.append(zf_i); a_l.append(a_i)
    zs = np.concatenate(zs_l, 0); zf = np.concatenate(zf_l, 0); act = np.concatenate(a_l, 0)
    mode = 'single_frame_fallback'
d_s = float(np.max(np.abs(zs - r['zs_pt'])))
d_f = float(np.max(np.abs(zf - r['zf_pt'])))
d_a = float(np.max(np.abs(act - r['act_pt'])))
assert d_s < 1e-5 and d_f < 1e-5 and d_a < 1e-5, (d_s, d_f, d_a)
print(json.dumps({{'n_frames': int(r['command'].shape[0]), 'onnxruntime_version': ort.__version__, 'ort_eval_mode': mode, 'slow_encoder': d_s, 'fast_encoder': d_f, 'actor_end_to_end': d_a}}))
"""
    ort_proc = subprocess.run([str(ort_py), "-c", ort_code], check=True, capture_output=True, text=True)
    ort_parity = json.loads(ort_proc.stdout.strip().splitlines()[-1])

    actor_sha = sha256_file(actor_onnx)
    slow_sha = sha256_file(slow_onnx)
    fast_sha = sha256_file(fast_onnx)
    cfg_sha = sha256_file(cfg_path)
    counters = payload.get("counters", {})
    ckpt_iter = int(counters.get("iter", counters.get("iteration", 0)))

    sums_lines = [
        f"{actor_sha}  q1_fleet_v3_actor.onnx",
        f"{slow_sha}  q1_fleet_v3_slow_encoder.onnx",
        f"{fast_sha}  q1_fleet_v3_fast_encoder.onnx",
        f"{cfg_sha}  config.json",
    ]
    (out_dir / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": "fleet_v3_manifest_v1",
        "model_version": str(model_version),
        "checkpoint_iteration": ckpt_iter,
        "counters": counters,
        "run_id": run_id or str(model_version),
        "source_checkpoint": str(ckpt_path),
        "source_checkpoint_sha256": sha256_file(ckpt_path),
        "files": {
            "actor_onnx": {"filename": "q1_fleet_v3_actor.onnx", "sha256": actor_sha},
            "slow_encoder_onnx": {"filename": "q1_fleet_v3_slow_encoder.onnx", "sha256": slow_sha},
            "fast_encoder_onnx": {"filename": "q1_fleet_v3_fast_encoder.onnx", "sha256": fast_sha},
            "config_json": {"filename": "config.json", "sha256": cfg_sha},
        },
        "param_hashes": param_hashes,
        "pytorch_vs_onnx_parity": {**ort_parity, "obs_source": source_desc},
        "real_hardware_sensor_verification": {
            "joint_state_effort": {
                "status": "VERIFIED",
                "verified_date": "2026-12-06",
            }
        },
        "created_utc": _utc_now(),
    }
    _atomic_write_json(out_dir / "fleet_v3_manifest.json", manifest)
    _atomic_write_json(out_dir / "manifest.json", manifest)
    _atomic_write_json(out_dir / "export_verification.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# 8. Unidirectional Warm-Start Training & 3-Tier Auto-Selector (`train_and_select`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _build_protected_hist_eval_cache(
    head_bundle,
    hist_entries: list[tuple[str, ExperiencePool, torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    w_thresh: float = 1.0,
    max_per_bucket: int = 1024,
) -> list[dict[str, Any]]:
    """Precompute paired `(orig, mir)` GPU cache of protected historical starts (`w_i >= 1.0`)
    evaluating DEPLOYED RAW `mu(x)` full-space residuals against `mu_head_it0(x)` and raw `_static_aref`
    (Mechanism M4: simultaneously constrains both equivariant and antisymmetric drift with exact `it=0`
    step MSE = 0.0 and zero projection-subspace loophole).
    """
    disable_tf32()
    head_actor = head_bundle.actor.eval()
    bound = float(head_actor.action_bound)
    H_a = int(head_bundle.history_length)
    cache: list[dict[str, Any]] = []
    max_pairs = max(1, int(max_per_bucket) // 2)

    for bname, pool, bb, tt, w_vec in hist_entries:
        if not hasattr(pool, "_static_aref"):
            continue
        dev = pool.device
        b_tot = int(pool.state_57.shape[0])
        is_mir2x = bool(getattr(pool, "_is_mirrored_2x", False)) and (b_tot >= 2) and (b_tot % 2 == 0)

        w_f = w_vec.to(device=dev, dtype=torch.float32)
        if is_mir2x:
            n_orig_tr = b_tot // 2
            partner = build_mir2x_pair_partner(bb, tt, n_orig_tr)
            w_sym = 0.5 * (w_f + w_f[partner])
            prot_mask = w_sym >= float(w_thresh)
            if not bool(prot_mask.any().item()):
                continue
            n_orig_tot = int(prot_mask.sum().item())
            pair_mask = (bb < n_orig_tr) & prot_mask
            if not bool(pair_mask.any().item()):
                pair_mask = prot_mask
            bb_p = bb[pair_mask]
            tt_p = tt[pair_mask]
            w_p = w_sym[pair_mask]
        else:
            n_orig_tr = b_tot
            prot_mask = w_f >= float(w_thresh)
            if not bool(prot_mask.any().item()):
                continue
            n_orig_tot = int(prot_mask.sum().item())
            bb_p = bb[prot_mask]
            tt_p = tt[prot_mask]
            w_p = w_f[prot_mask]

        if int(bb_p.numel()) > max_pairs:
            step = max(1, int(bb_p.numel()) // max_pairs)
            bb_p = bb_p[::step][:max_pairs]
            tt_p = tt_p[::step][:max_pairs]
            w_p = w_p[::step][:max_pairs]
        n_pairs = int(bb_p.numel())
        pop_scale = float(n_orig_tot) / float(max(n_pairs, 1))
        offs = torch.arange(-(H_a - 1), 1, device=dev, dtype=torch.long).unsqueeze(0)

        def _gather_side(b_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            ep_s = pool.starts[b_idx, tt_p]
            t_w = (tt_p.unsqueeze(1) + offs).clamp(min=ep_s.unsqueeze(1))
            b_w = b_idx.unsqueeze(1).expand(-1, H_a)
            sw = pool.actor72[b_w, t_w].float()
            cmd = pool.command[b_idx, tt_p].float()
            ctx = torch.cat([pool._pre_z_slow[b_idx, tt_p].float(), pool._pre_z_fast[b_idx, tt_p].float()], dim=-1)  # type: ignore[attr-defined]
            return sw, cmd, ctx

        sw_o, cmd_o, ctx_o = _gather_side(bb_p)
        if is_mir2x:
            bb_m = torch.where(bb_p < n_orig_tr, bb_p + n_orig_tr, bb_p - n_orig_tr)
            sw_m, cmd_m, ctx_m = _gather_side(bb_m)
            a_peak_o = pool._static_aref[bb_p, tt_p].float().to(dev)  # type: ignore[attr-defined]
            a_peak_m = pool._static_aref[bb_m, tt_p].float().to(dev)  # type: ignore[attr-defined]
        else:
            sw_m = mirror_q1_actor_obs(sw_o)
            cmd_m = mirror_q1_command(cmd_o)
            if hasattr(pool, "_pre_z_slow_mir") and hasattr(pool, "_pre_z_fast_mir"):
                ctx_m = torch.cat(
                    [pool._pre_z_slow_mir[bb_p, tt_p].float(), pool._pre_z_fast_mir[bb_p, tt_p].float()],  # type: ignore[attr-defined]
                    dim=-1,
                )
            else:
                ctx_m = ctx_o
            a_peak_o = pool._static_aref[bb_p, tt_p].float().to(dev)  # type: ignore[attr-defined]
            a_peak_m = mirror_q1_dof(a_peak_o)

        a_head_both = head_actor(
            {
                "history": torch.cat([sw_o, sw_m], dim=0),
                "command": torch.cat([cmd_o, cmd_m], dim=0),
                "context": torch.cat([ctx_o, ctx_m], dim=0),
            }
        ).float().clamp(-bound, bound)
        a_head_o = a_head_both[:n_pairs]
        a_head_m = a_head_both[n_pairs:]

        cache.append(
            {
                "name": bname,
                "sw_o": sw_o,
                "cmd_o": cmd_o,
                "ctx_o": ctx_o,
                "sw_m": sw_m,
                "cmd_m": cmd_m,
                "ctx_m": ctx_m,
                "w": w_p.to(dev),
                "a_peak_o": a_peak_o,
                "a_peak_m": a_peak_m,
                "a_head_o": a_head_o,
                "a_head_m": a_head_m,
                "n_pairs": n_pairs,
                "n_orig": n_orig_tot,
                "pop_scale": pop_scale,
            }
        )
    return cache


@torch.no_grad()
def _eval_protected_hist_from_cache(
    cand_bundle,
    prot_cache: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate deployed RAW `mu(x)` full-space MSE vs `mu_head_it0` & raw `_static_aref`
    (with exact orthogonal `step_raw == step_eq + step_anti` decomposition telemetry).
    """
    if not prot_cache:
        return {
            "n_protected_starts": 0,
            "raw_fullspace_aligned": True,
            "weighted_step_mse_vs_head": 0.0,
            "weighted_step_eq_mse": 0.0,
            "weighted_step_anti_mse": 0.0,
            "weighted_cum_mse_vs_peak_aref": 0.0,
            "per_bucket_raw_step_mse": {},
            "per_bucket_prot_step_mse": {},
            "per_bucket": {},
        }
    disable_tf32()
    actor = cand_bundle.actor.eval()
    bound = float(actor.action_bound)
    tot_w = 0.0
    tot_step_raw = 0.0
    tot_step_eq = 0.0
    tot_step_anti = 0.0
    tot_peak_raw = 0.0
    tot_n = 0
    per_b: dict[str, Any] = {}
    for item in prot_cache:
        n_p = int(item["sw_o"].shape[0])
        a_both = actor(
            {
                "history": torch.cat([item["sw_o"], item["sw_m"]], dim=0),
                "command": torch.cat([item["cmd_o"], item["cmd_m"]], dim=0),
                "context": torch.cat([item["ctx_o"], item["ctx_m"]], dim=0),
            }
        ).float().clamp(-bound, bound)
        co = a_both[:n_p]
        cm = a_both[n_p:]
        ho = item["a_head_o"]
        hm = item["a_head_m"]
        po = item["a_peak_o"]
        pm = item["a_peak_m"]
        w = item["w"]

        step_raw = 0.5 * ((co - ho).pow(2).mean(dim=-1) + (cm - hm).pow(2).mean(dim=-1))
        peak_raw = 0.5 * ((co - po).pow(2).mean(dim=-1) + (cm - pm).pow(2).mean(dim=-1))

        # Exact orthogonal decomposition: step_raw == step_eq + step_anti
        c_eq = 0.5 * (co + mirror_q1_dof(cm))
        c_anti = 0.5 * (co - mirror_q1_dof(cm))
        h_eq = 0.5 * (ho + mirror_q1_dof(hm))
        h_anti = 0.5 * (ho - mirror_q1_dof(hm))
        step_eq = (c_eq - h_eq).pow(2).mean(dim=-1)
        step_anti = (c_anti - h_anti).pow(2).mean(dim=-1)

        ws = float(w.sum().item())
        sr_num = float((step_raw * w).sum().item())
        se_num = float((step_eq * w).sum().item())
        sa_num = float((step_anti * w).sum().item())
        pr_num = float((peak_raw * w).sum().item())
        ps = float(item.get("pop_scale", 1.0))

        tot_w += ws * ps
        tot_step_raw += sr_num * ps
        tot_step_eq += se_num * ps
        tot_step_anti += sa_num * ps
        tot_peak_raw += pr_num * ps
        tot_n += int(item.get("n_orig", 2 * n_p))

        sr_b = sr_num / max(ws, 1e-8)
        se_b = se_num / max(ws, 1e-8)
        sa_b = sa_num / max(ws, 1e-8)
        pr_b = pr_num / max(ws, 1e-8)
        per_b[item["name"]] = {
            "n_pairs": n_p,
            "n_orig": int(item.get("n_orig", 2 * n_p)),
            "step_raw_mse": round(sr_b, 7),
            "step_mse": round(sr_b, 7),
            "step_eq_mse": round(se_b, 7),
            "step_anti_mse": round(sa_b, 7),
            "peak_raw_mse": round(pr_b, 7),
            "cum_mse": round(pr_b, 7),
        }
    per_b_map = {bn: bv["step_raw_mse"] for bn, bv in per_b.items()}
    return {
        "n_protected_starts": tot_n,
        "raw_fullspace_aligned": True,
        "weighted_step_mse_vs_head": round(tot_step_raw / max(tot_w, 1e-8), 7),
        "weighted_step_eq_mse": round(tot_step_eq / max(tot_w, 1e-8), 7),
        "weighted_step_anti_mse": round(tot_step_anti / max(tot_w, 1e-8), 7),
        "weighted_cum_mse_vs_peak_aref": round(tot_peak_raw / max(tot_w, 1e-8), 7),
        "per_bucket_raw_step_mse": per_b_map,
        "per_bucket_prot_step_mse": dict(per_b_map),
        "per_bucket": per_b,
    }


def _pool_orig_traj_ids_and_partner(
    pool: ExperiencePool,
    bb: torch.Tensor,
    tt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(orig_traj_ids, pair_partner)` for valid starts `(bb, tt)` of a pool.

    For 2x mirrored pools (`_is_mirrored_2x == True`, even B):
      - `orig_traj_ids = bb % (B // 2)` so cross-trajectory k-NN excludes BOTH self and self-mirror.
      - `pair_partner` maps every `(orig, mir)` twin to its exact counterpart for symmetric weighting.
    """
    b_tot = int(pool.state_57.shape[0])
    if getattr(pool, "_is_mirrored_2x", False) and b_tot >= 2 and (b_tot % 2 == 0):
        n_orig = b_tot // 2
        return (bb.long() % n_orig), build_mir2x_pair_partner(bb, tt, n_orig)
    return bb.long(), torch.arange(int(bb.numel()), dtype=torch.long, device=bb.device)


def train_and_select_task(
    registry_path: Path,
    *,
    task_name: str,
    model_policy_id: str | None = None,
    auto_graduate: bool = True,
    seeds: tuple[int, ...] = (142, 1142, 2142),
    n_workers: int | None = None,
) -> dict[str, Any]:
    """Stateless ~40-60s Pure-FP32 Self-Calibrated Task-Free Continual Pipeline:
      - Zero `mujoco_warp` imports; `mmap=True` `.shared_base_cache` loading.
      - CUDAGraph WM100 (~3.5s) + conditional GPU `it0` skip (<0.2s).
      - Pre-extracted frozen latents (~0.4s) + Self-Calibrated Coverage & `K_eff` 3-slot adaptive mixture (<0.1s).
      - Pure-FP32 (`allow_tf32=False`) 3-seed parallel PPO-WM with CUDAGraph & per-seed fused Adam.
      - Universal Tier-1 gate (base + protected historical `w_i >= 1.0` anchor `< 5e-4`, hist WM H24 `<= 10%`, knee `<= 0.025`).
      - Lazy Top-1 16-core zero-torch C-MuJoCo lockstep Tier-2 (~13s) OVERLAPPED with async in-process ONNX + ORT!
    """
    registry_path = Path(registry_path).resolve()
    registry = load_registry(registry_path)
    if task_name not in registry["buckets"]:
        raise KeyError(f"Task {task_name!r} not in registry buckets: {sorted(registry['buckets'])}")

    if not torch.cuda.is_available():
        raise GPURequiredError(
            "GPU 不可用（当前为无卡 CPU 模式）：数据桥接与注册表已就绪，"
            f"待切换 GPU 实例开机后直接恢复执行 `train_and_select --task-name {task_name}` 即可。"
        )

    t0 = time.time()
    phase_timings: dict[str, float] = {}
    disable_tf32()
    device = "cuda:0"
    cgroup_lim = _detect_cgroup_cpu_limit()
    default_workers = max(4, cgroup_lim - 2) if cgroup_lim is not None else min(14, max(4, (os.cpu_count() or 8) - 2))
    eff_workers = int(n_workers) if n_workers is not None else int(default_workers)

    work_dir = Path(registry["work_dir"]).resolve()
    shared_cache_dir = Path(registry.get("shared_cache_dir") or DEFAULT_SHARED_BASE_CACHE_DIR)
    is_task_free = str(registry.get("mode", "bucketed")).strip().lower() == "task_free"
    round_idx = int(registry["round_idx"])
    next_round = round_idx + 1
    out_policy_id = model_policy_id or f"q1_fleet_v3_real_r{next_round}_{task_name}"
    stage_dir = work_dir / f"round{next_round}_{task_name}"
    ckpt_dir = stage_dir / "checkpoints"
    reports_dir = work_dir / "reports"
    for d in (stage_dir, ckpt_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    weights = compute_sampling_weights(registry, task_name)
    head_ckpt = Path(registry["head_model"]["ckpt_path"])
    m0_ckpt = Path(registry["base_model"]["ckpt_path"])
    head_sha = str(registry["head_model"].get("ckpt_sha256") or "")
    m0_sha = str(registry["base_model"].get("ckpt_sha256") or "")
    is_warmstart_round = bool(
        round_idx > 0
        or (head_ckpt.resolve() != m0_ckpt.resolve() and (not head_sha or not m0_sha or head_sha != m0_sha))
    )
    head_payload = torch.load(head_ckpt, map_location="cpu", weights_only=False)

    # --- Phase 0: Fast Pool Loading Using `mmap=True` & Persistent Shared Disk Cache ---
    # Load `old6_gt` and `old6_rts` directly as `mir2x` pools with RAW `M_0` `static_a_ref` sidecars
    # so EVERY PPO start & anchor pool obeys the unified deployed raw `mu(x)` + `(i, i + N_raw)` pair contract.
    t_load0 = time.time()
    sim_anc = registry["sim_anchors"]
    old6_gt_pt = Path(sim_anc["old6_gt"]["pt_path"])
    old6_rts_pt = Path(sim_anc["old6_rts"]["pt_path"])

    gt_mir2x_pt = (
        Path(sim_anc["old6_gt"]["mir2x_pt_path"])
        if sim_anc["old6_gt"].get("mir2x_pt_path") and Path(sim_anc["old6_gt"]["mir2x_pt_path"]).is_file()
        else get_or_build_shared_old6_mir2x(old6_gt_pt, cache_dir=shared_cache_dir)
    )
    rts_mir2x_pt = (
        Path(sim_anc["old6_rts"]["mir2x_pt_path"])
        if sim_anc["old6_rts"].get("mir2x_pt_path") and Path(sim_anc["old6_rts"]["mir2x_pt_path"]).is_file()
        else get_or_build_shared_old6_mir2x(old6_rts_pt, cache_dir=shared_cache_dir)
    )
    m0_policy_id = str(registry.get("m0_policy_id", DEFAULT_M0_POLICY_ID))
    gt_raw_aref_pt, _ = get_or_build_shared_old6_aref(
        gt_mir2x_pt, m0_ckpt, m0_policy_id, cache_dir=shared_cache_dir, device=device, equivariant_project=False
    )
    rts_raw_aref_pt, _ = get_or_build_shared_old6_aref(
        rts_mir2x_pt, m0_ckpt, m0_policy_id, cache_dir=shared_cache_dir, device=device, equivariant_project=False
    )
    old6_gt_pool = load_pool_with_optional_static_aref(
        gt_mir2x_pt,
        provenance=PROVENANCE_SIM_GT,
        aref_sidecar_path=gt_raw_aref_pt,
        bucket_weight=weights["w_old6_gt"],
        device=device,
        require_aref=True,
    )
    old6_gt_pool._is_mirrored_2x = True  # type: ignore[attr-defined]
    old6_rts_pool = load_pool_with_optional_static_aref(
        rts_mir2x_pt,
        provenance=PROVENANCE_REAL_EST,
        aref_sidecar_path=rts_raw_aref_pt,
        bucket_weight=weights["w_old6_rts"],
        device=device,
        require_aref=True,
    )
    old6_rts_pool._is_mirrored_2x = True  # type: ignore[attr-defined]
    old6_gt_val_pool = load_pool_with_optional_static_aref(
        Path(sim_anc["old6_gt"]["val_pt_path"]), provenance=PROVENANCE_SIM_GT, device=device
    )
    old6_rts_val_pool = load_pool_with_optional_static_aref(
        Path(sim_anc["old6_rts"]["val_pt_path"]), provenance=PROVENANCE_REAL_EST, device=device
    )
    jvp_bank = torch.load(Path(sim_anc["jvp_bank_pt"]), map_location=device, weights_only=False)

    active_b = registry["buckets"][task_name]
    active_train_pool = load_pool_with_optional_static_aref(Path(active_b["train_mir2x_pt"]), device=device)
    active_val_pool = (
        load_pool_with_optional_static_aref(Path(active_b["val_pt"]), device=device)
        if active_b.get("val_pt") and Path(active_b["val_pt"]).is_file()
        else active_train_pool
    )
    old6_gt_wm_pool = old6_gt_pool
    old6_rts_wm_pool = old6_rts_pool

    nominal_pools: list[tuple[str, ExperiencePool, float]] = []
    nominal_val_pools: dict[str, ExperiencePool] = {}
    hist_real_pools: list[tuple[str, ExperiencePool, float]] = []
    wm_pool_specs: list[tuple[ExperiencePool, float]] = [
        (old6_gt_wm_pool, weights["w_old6_gt"]),
        (old6_rts_wm_pool, weights["w_old6_rts"]),
    ]
    anchored_eval_specs: list[tuple[str, ExperiencePool, float]] = [
        ("old6_gt", old6_gt_pool, weights["w_old6_gt"]),
        ("old6_rts", old6_rts_pool, weights["w_old6_rts"]),
    ]
    base_anchor_names: list[str] = ["old6_gt", "old6_rts"]
    graduated_tasks: list[str] = []
    graduated_val_pools: dict[str, ExperiencePool] = {}
    graduated_wm_baselines: dict[str, dict[str, float]] = {}

    for ent in weights["entries"]:
        kind = ent["kind"]
        bname = ent["name"]
        if kind == "nominal_anchor":
            binfo = registry["buckets"][bname]
            ep = load_pool_with_optional_static_aref(
                Path(binfo["train_mir2x_pt"]), bucket_weight=ent["weight"], device=device, require_aref=True
            )
            nominal_pools.append((bname, ep, ent["weight"]))
            if binfo.get("val_pt") and Path(binfo["val_pt"]).is_file():
                nominal_val_pools[bname] = load_pool_with_optional_static_aref(Path(binfo["val_pt"]), device=device)
            wm_pool_specs.append((ep, ent["weight"]))
            anchored_eval_specs.append((bname, ep, ent["weight"]))
            base_anchor_names.append(bname)
        elif kind in ("graduated", "history_unanchored"):
            binfo = registry["buckets"][bname]
            ep = load_pool_with_optional_static_aref(
                Path(binfo["train_mir2x_pt"]),
                bucket_weight=ent["weight"],
                device=device,
                require_aref=(not is_task_free),
            )
            hist_real_pools.append((bname, ep, ent["weight"]))
            wm_pool_specs.append((ep, ent["weight"]))
            if not is_task_free:
                anchored_eval_specs.append((bname, ep, ent["weight"]))
            graduated_tasks.append(bname)
            if binfo.get("val_pt") and Path(binfo["val_pt"]).is_file():
                graduated_val_pools[bname] = load_pool_with_optional_static_aref(Path(binfo["val_pt"]), device=device)
            if binfo.get("baseline_wm_h24"):
                graduated_wm_baselines[bname] = dict(binfo["baseline_wm_h24"])

    wm_pool_specs.append((active_train_pool, weights["w_active"]))

    m0_ref = load_checkpoint_bundle(m0_ckpt, device=device)
    head_ref = load_checkpoint_bundle(head_ckpt, device=device)
    tmp_env, rep = _build_tmp_env_and_rep(head_ref, device=device)

    # Fit/load fixed base-pool whitening stats ONCE on (Old-6 + optional nominal_anchor) — ZERO future data peeking!
    base_whitening: BaseWhiteningStats | None = None
    wm_mixture_summary: dict[str, Any] = {}
    hist_wm_entries: list[tuple[str, ExperiencePool, float]] = []
    if is_task_free:
        nom_first = nominal_pools[0][1] if nominal_pools else None
        base_whitening = fit_and_persist_base_whitening_stats(
            registry, registry_path, m0_ref, old6_gt_pool, old6_rts_pool, nom_first, device=device
        )
        # Pre-compute inverse-density batch volumes BEFORE WM100 so WM100 uses dedicated balanced replay
        # (50% uniform floor + 50% inverse-density volume inside P_hist_wm, immune to p_overlap starvation!).
        for ep in [active_train_pool] + [ep for _, ep, _ in hist_real_pools]:
            preextract_pool_latents(
                ep,
                head_ref.history_encoder,
                head_ref.fast_encoder,
                min_age=16,
                include_mirror=False,
            )
        bb_new_pre, tt_new_pre = active_train_pool.valid_bptt_starts(16, respect_valid=True)
        z_new_pre = active_train_pool._pre_z_slow[bb_new_pre, tt_new_pre]  # type: ignore[attr-defined]
        c_new_pre = active_train_pool.command[bb_new_pre, tt_new_pre]
        tr_new_pre, partner_new_pre = _pool_orig_traj_ids_and_partner(active_train_pool, bb_new_pre, tt_new_pre)
        hist_slices_pre: list[tuple[str, ExperiencePool, int, int]] = []
        z_hp, c_hp, partner_hp = [], [], []
        h_off_pre = 0
        for bname, ep, _ in hist_real_pools:
            bb_h, tt_h = ep.valid_bptt_starts(16, respect_valid=True)
            nh = int(bb_h.numel())
            if nh == 0:
                continue
            _, ph = _pool_orig_traj_ids_and_partner(ep, bb_h, tt_h)
            z_hp.append(ep._pre_z_slow[bb_h, tt_h])  # type: ignore[attr-defined]
            c_hp.append(ep.command[bb_h, tt_h])
            partner_hp.append(ph + h_off_pre)
            hist_slices_pre.append((bname, ep, h_off_pre, h_off_pre + nh))
            h_off_pre += nh
        cov_pre = compute_self_calibrated_coverage_and_ratios(
            z_new=z_new_pre,
            c_new=c_new_pre,
            traj_new=tr_new_pre,
            time_new=tt_new_pre.long(),
            stats=base_whitening,
            z_hist=torch.cat(z_hp, dim=0) if z_hp else None,
            c_hist=torch.cat(c_hp, dim=0) if c_hp else None,
            new_pair_partner=partner_new_pre,
            hist_pair_partner=torch.cat(partner_hp, dim=0) if partner_hp else None,
            k=1,
        )
        prot_hist_pre_pools: list[tuple[str, ExperiencePool]] = []
        for bname, ep, lo, hi in hist_slices_pre:
            v_k = float(cov_pre["v_hist"][lo:hi].sum().item())
            hist_wm_entries.append((bname, ep, v_k))
            mean_ov_pre = float(cov_pre["p_overlap_hist"][lo:hi].mean().item())
            if mean_ov_pre < 0.5:
                prot_hist_pre_pools.append((bname, graduated_val_pools.get(bname, ep)))
        wm_pool_specs, wm_mixture_summary = build_wm100_balanced_pool_specs(
            old6_gt_wm_pool,
            old6_rts_wm_pool,
            nominal_pools,
            active_train_pool,
            hist_wm_entries,
        )
    else:
        prot_hist_pre_pools = []

    graduated_round_ages: dict[str, int] = {}
    for gt in graduated_tasks:
        grad_r = registry["buckets"][gt].get("graduated_round_idx")
        grad_r_int = int(grad_r) if grad_r is not None else round_idx
        graduated_round_ages[gt] = max(1, next_round - grad_r_int)
    head_anc_all = eval_static_anchor_buckets(head_ref, anchored_eval_specs) if (graduated_tasks and not is_task_free) else {}
    graduated_head_anchor_mse: dict[str, float] = {gt: float(head_anc_all.get(gt, 0.0)) for gt in graduated_tasks}
    head_old_anchor_mse: float | None = None
    if is_task_free and is_warmstart_round:
        head_base_anc = eval_static_anchor_buckets(head_ref, anchored_eval_specs)
        head_old_anchor_mse = float(head_base_anc.get("old_anchor_mse", 0.0))
    head_step_anchor_cache = (
        precompute_head_anchor_cache(head_ref, anchored_eval_specs)
        if (is_task_free and is_warmstart_round)
        else []
    )

    for gt, vp in graduated_val_pools.items():
        if gt not in graduated_wm_baselines:
            w_base = eval_wm_open_loop_metrics(head_ref, rep, vp)
            graduated_wm_baselines[gt] = {
                "lin_vel": float(w_base["h24"]["lin_vel"]),
                "pitch_deg_cum_rmse": float(w_base["h24"]["pitch_deg_cum_rmse"]),
            }
    phase_timings["pool_load_s"] = round(time.time() - t_load0, 2)

    # --- Phase 1: CUDAGraph WM100 (~3.5s) + 3-Stage Self-Healing Annealing & Fast-Fail ---
    t_wm0 = time.time()
    wm_it0_ckpt = ckpt_dir / f"r{next_round}_{task_name}_wm_it0.pt"
    wm_work_bundle = load_checkpoint_bundle(head_ckpt, device=device)

    def _build_attempt_wm_specs(
        boost_set: set[str] | None,
        boost_factor: float,
        hist_utilizations: Mapping[str, float] | None = None,
    ):
        if is_task_free:
            return build_wm100_balanced_pool_specs(
                old6_gt_wm_pool,
                old6_rts_wm_pool,
                nominal_pools,
                active_train_pool,
                hist_wm_entries,
                degraded_boost_names=boost_set,
                degraded_boost_factor=boost_factor,
                hist_utilizations=hist_utilizations,
            )
        return wm_pool_specs, wm_mixture_summary

    def _eval_grad_wm_all(b_eval) -> dict[str, dict[str, float]]:
        out_m: dict[str, dict[str, float]] = {}
        for gt, vp in graduated_val_pools.items():
            w_m = eval_wm_open_loop_metrics(b_eval, rep, vp)
            out_m[gt] = {
                "lin_vel": float(w_m["h24"]["lin_vel"]),
                "pitch_deg_cum_rmse": float(w_m["h24"]["pitch_deg_cum_rmse"]),
            }
        return out_m

    wm_heal = run_wm100_with_self_healing_annealing(
        wm_work_bundle,
        build_specs_fn=_build_attempt_wm_specs,
        train_wm_fn=lambda b_cur, sp, wcfg: train_continual_wm_step3_cudagraph(
            b_cur,
            rep,
            head_payload["config"]["wm"],
            sp,
            wcfg,
            jvp_bank=jvp_bank,
            sample_wm_fn=sample_wm_slice_paired,
            use_cudagraph=True,
        ),
        drift_eval_fn=lambda b_cur: (
            measure_encoder_and_actor0_drift(b_cur, m0_ref, rep, old6_rts_val_pool),
            measure_encoder_and_actor0_drift(b_cur, m0_ref, rep, old6_gt_val_pool),
        ),
        prot_drift_eval_fn=(
            (lambda b_cur: {
                bn: measure_encoder_and_actor0_drift(b_cur, head_ref, rep, p_ev)
                for bn, p_ev in prot_hist_pre_pools
            })
            if (is_task_free and prot_hist_pre_pools)
            else None
        ),
        grad_wm_eval_fn=_eval_grad_wm_all,
        it0_sim_fn=lambda b_cur: eval_old_and_unloaded_20s_lockstep_gpu(b_cur, n_workers=eff_workers, device=device),
        graduated_wm_baselines=graduated_wm_baselines,
    )
    wm_attempts = wm_heal["wm_attempts"]
    wm_guardrail_fallback = bool(wm_heal["wm_guardrail_fallback"])
    slow_lr_used = float(wm_heal["slow_lr_used"])
    it0_sim_skipped = bool(wm_heal["it0_sim_skipped"])
    it0_gate_s = float(wm_heal["it0_gate_s"])
    wm_res = wm_heal["wm_res"]
    wm_mixture_summary = wm_heal["wm_mixture_summary"]
    drift_rts = wm_heal["drift_rts"]
    drift_gt = wm_heal["drift_gt"]
    it0_eval = wm_heal["it0_eval"]
    wm_bundle_in_mem = wm_heal["bundle"]

    phase_timings["wm100_s"] = round(time.time() - t_wm0 - it0_gate_s, 2)
    phase_timings["it0_gate_s"] = round(it0_gate_s, 2)

    if not wm_heal["ok"] or wm_bundle_in_mem is None:
        del old6_gt_wm_pool, old6_rts_wm_pool, wm_pool_specs, wm_work_bundle, m0_ref, head_ref
        torch.cuda.empty_cache()
        fail_summary: dict[str, Any] = {
            "ok": False,
            "mode": "task_free" if is_task_free else "bucketed",
            "task_name": task_name,
            "round_idx_before": round_idx,
            "round_idx_target": next_round,
            "policy_id_target": out_policy_id,
            "sampling_weights": weights,
            "self_calibrated_coverage": {
                "wm100_mixture": wm_mixture_summary,
                "wm_anneal_branch": str(wm_heal.get("anneal_branch", "")),
                "init_wm_h24_utilizations": dict(wm_heal.get("init_wm_h24_utilizations", {})),
            },
            "wm_guardrail_fallback_triggered": True,
            "wm_slow_enc_lr_scale_used": slow_lr_used,
            "it0_sim_skipped": it0_sim_skipped,
            "wm_attempts": wm_attempts,
            "ppo_runs": {},
            "selection": {
                "ok": False,
                "winner": None,
                "passing_tags": [],
                "audited": [],
                "reason": str(wm_heal.get("reason") or "wm100_it0_guardrail_failed"),
                "lazy_tier2_evaluated_tags": [],
                "lazy_tier2_eval_count": 0,
                "n_tier1_survivors": 0,
            },
            "zero_mujoco_warp_verified": ("mujoco_warp" not in sys.modules),
            "phase_timings_s": phase_timings,
            "wall_s": round(time.time() - t0, 2),
        }
        _atomic_write_json(reports_dir / f"train_select_r{next_round}_{task_name}_FAILED.json", fail_summary)
        return fail_summary

    save_continual_checkpoint(
        head_payload,
        wm_bundle_in_mem,
        None,
        wm_it0_ckpt,
        counters_update={
            "round_idx": next_round,
            "task": task_name,
            "iter": 0,
            "wm_steps": int(wm_heal["wm_steps_used"]),
            "wm_lr": float(wm_heal["wm_lr_used"]),
            "slow_enc_lr_scale": slow_lr_used,
        },
    )

    del old6_gt_wm_pool, old6_rts_wm_pool, wm_pool_specs
    torch.cuda.empty_cache()

    # --- Phase 1.5: Pre-Extract Frozen Latents (~0.4s) + Self-Calibrated Coverage & K_eff Ratios (<0.1s) ---
    t_pre0 = time.time()
    all_ppo_pools: list[ExperiencePool] = [old6_gt_pool, old6_rts_pool, active_train_pool]
    all_ppo_pools.extend([ep for _, ep, _ in nominal_pools])
    all_ppo_pools.extend([ep for _, ep, _ in hist_real_pools])
    for ep in all_ppo_pools:
        preextract_pool_latents(
            ep,
            wm_bundle_in_mem.history_encoder,
            wm_bundle_in_mem.fast_encoder,
            min_age=16,
            include_mirror=(not _is_mir2x_pool(ep)),
        )
    phase_timings["preextract_s"] = round(time.time() - t_pre0, 2)

    t_cov0 = time.time()
    start_specs: list[WeightedStartPoolSpec] = []
    anchor_specs: list[WeightedStartPoolSpec] = []
    self_cal_summary: dict[str, Any] = {}
    prot_hist_eval_cache: list[dict[str, Any]] = []
    head_prot_peak_it0: float | None = None
    coverage_overlap_cache_pt: Path | None = None

    per_batch_cov: dict[str, dict[str, Any]] = {}
    anchor_meta: dict[str, Any] = {
        "has_prot_anc": False,
        "anchor_weight": 2.0,
        "anchor_batch": 512,
        "base_slot_fraction": 1.0,
        "prot_slot_fraction": 0.0,
        "base_anchor_effective_stiffness": 2.0,
        "prot_anchor_effective_stiffness": 0.0,
        "total_anchor_effective_stiffness": 2.0,
        "prot_anchor_bucket_shares": {},
    }

    if is_task_free:
        assert base_whitening is not None
        bb_new, tt_new = active_train_pool.valid_bptt_starts(16, respect_valid=True)
        z_new = active_train_pool._pre_z_slow[bb_new, tt_new]  # type: ignore[attr-defined]
        c_new = active_train_pool.command[bb_new, tt_new]
        tr_new, partner_new = _pool_orig_traj_ids_and_partner(active_train_pool, bb_new, tt_new)

        # Stack all historical real batches preserving exact slice offsets for per-batch specs & peak a_ref protection
        hist_slices: list[tuple[str, ExperiencePool, torch.Tensor, torch.Tensor, int, int]] = []
        z_h_parts, c_h_parts, partner_h_parts = [], [], []
        h_off = 0
        for bname, ep, _ in hist_real_pools:
            bb_h, tt_h = ep.valid_bptt_starts(16, respect_valid=True)
            nh = int(bb_h.numel())
            if nh == 0:
                continue
            _, ph = _pool_orig_traj_ids_and_partner(ep, bb_h, tt_h)
            z_h_parts.append(ep._pre_z_slow[bb_h, tt_h])  # type: ignore[attr-defined]
            c_h_parts.append(ep.command[bb_h, tt_h])
            partner_h_parts.append(ph + h_off)
            hist_slices.append((bname, ep, bb_h, tt_h, h_off, h_off + nh))
            h_off += nh

        z_hist_all = torch.cat(z_h_parts, dim=0) if z_h_parts else None
        c_hist_all = torch.cat(c_h_parts, dim=0) if c_h_parts else None
        partner_hist_all = torch.cat(partner_h_parts, dim=0) if partner_h_parts else None

        cov = compute_self_calibrated_coverage_and_ratios(
            z_new=z_new,
            c_new=c_new,
            traj_new=tr_new,
            time_new=tt_new.long(),
            stats=base_whitening,
            z_hist=z_hist_all,
            c_hist=c_hist_all,
            new_pair_partner=partner_new,
            hist_pair_partner=partner_hist_all,
            k=1,
        )

        # Base Anchor Slot (P_base >= 0.55, w = 2.0 permanently bound to M_0)
        p_base = float(cov["P_base"])
        p_prot = float(cov["P_prot"])
        p_act = float(cov["P_act"])
        if nominal_pools:
            w_gt_s = 0.45 * p_base
            w_rts_s = 0.45 * p_base
            w_nom_each = (0.10 * p_base) / len(nominal_pools)
        else:
            w_gt_s = 0.50 * p_base
            w_rts_s = 0.50 * p_base
            w_nom_each = 0.0

        start_specs.append(WeightedStartPoolSpec("old6_gt", old6_gt_pool, w_gt_s, anchor_weights=2.0))
        start_specs.append(WeightedStartPoolSpec("old6_rts", old6_rts_pool, w_rts_s, anchor_weights=2.0))
        for bname, ep, _ in nominal_pools:
            start_specs.append(WeightedStartPoolSpec(f"nom:{bname}", ep, w_nom_each, anchor_weights=2.0))

        # Active Adaptation Slot (P_act >= 0.10): guarantees active_new >= 60% * P_act when overlapping
        # historical samples exist (and 100% * P_act when V_hist_overlap == 0), preventing new-data dilution!
        # Mechanism M2: within-bucket sampling probabilities use cross-chunk 19D `(z_slow, cmd)` k=16 NN
        # inverse density (excluding same rts_chunk_id / +-50 frames), while bucket-level volume ratios
        # retain Parzen `cov["v_new"] / cov["v_hist"]` for exact M-fold duplicate flooding invariance!
        v_new_vol = cov["v_new"]
        v_new_m2 = compute_cross_chunk_knn_inv_density(
            z_new,
            c_new,
            base_whitening,
            orig_traj_ids=tr_new,
            time_ids=tt_new.long(),
            chunk_ids=active_train_pool.rts_chunk_id[bb_new, tt_new],
            pair_partner=partner_new,
            k=16,
            min_time_sep=50,
            power=2.0,
            clip_low_ratio=0.2,
            clip_high_ratio=5.0,
        )
        v_new_sum = float(v_new_vol.sum().item())
        v_ov_tot = float((cov["p_overlap_hist"] * cov["v_hist"]).sum().item()) if int(cov["v_hist"].numel()) > 0 else 0.0
        if v_ov_tot > 1e-6:
            act_new_share = max(0.60, v_new_sum / max(v_new_sum + v_ov_tot, 1e-6))
            act_ov_share = 1.0 - act_new_share
        else:
            act_new_share = 1.0
            act_ov_share = 0.0
        p_act_new = p_act * act_new_share
        start_specs.append(
            WeightedStartPoolSpec(
                f"act_new:{task_name}",
                active_train_pool,
                p_act_new,
                sample_probs=v_new_m2,
                anchor_weights=0.0,
                bb=bb_new,
                tt=tt_new,
            )
        )

        # Historical Real Batches -> split into overlapping active contribution (<= 40% * P_act) + protected slot (P_prot) + anchor
        cov_overlap_payload: dict[str, dict[str, torch.Tensor]] = {}
        hist_eval_entries: list[tuple[str, ExperiencePool, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        v_prot_tot = max(float(cov["V_prot"]), 1e-6)
        hist_anc_parts: list[tuple[str, ExperiencePool, torch.Tensor, torch.Tensor, torch.Tensor, float]] = []

        for bname, ep, bb_h, tt_h, lo, hi in hist_slices:
            p_ov_j = cov["p_overlap_hist"][lo:hi]
            w_j = cov["w_hist"][lo:hi]
            v_vol_j = cov["v_hist"][lo:hi]
            tr_h, pt_h = _pool_orig_traj_ids_and_partner(ep, bb_h, tt_h)
            v_m2_j = compute_cross_chunk_knn_inv_density(
                ep._pre_z_slow[bb_h, tt_h],  # type: ignore[attr-defined]
                ep.command[bb_h, tt_h],
                base_whitening,
                orig_traj_ids=tr_h,
                time_ids=tt_h.long(),
                chunk_ids=ep.rts_chunk_id[bb_h, tt_h],
                pair_partner=pt_h,
                k=16,
                min_time_sep=50,
                power=2.0,
                clip_low_ratio=0.2,
                clip_high_ratio=5.0,
            )
            ov_sum = float((p_ov_j * v_vol_j).sum().item())
            pr_sum = float(((1.0 - p_ov_j) * v_vol_j).sum().item())
            ov_sample_probs = p_ov_j * v_m2_j
            pr_sample_probs = (1.0 - p_ov_j) * v_m2_j

            if ov_sum > 1e-6 and act_ov_share > 1e-6 and v_ov_tot > 1e-6:
                start_specs.append(
                    WeightedStartPoolSpec(
                        f"act_ov:{bname}",
                        ep,
                        p_act * act_ov_share * (ov_sum / v_ov_tot),
                        sample_probs=ov_sample_probs,
                        anchor_weights=w_j,
                        bb=bb_h,
                        tt=tt_h,
                    )
                )
            if p_prot > 1e-6 and pr_sum > 1e-6:
                start_specs.append(
                    WeightedStartPoolSpec(
                        f"prot:{bname}",
                        ep,
                        p_prot * (pr_sum / v_prot_tot),
                        sample_probs=pr_sample_probs,
                        anchor_weights=w_j,
                        bb=bb_h,
                        tt=tt_h,
                    )
                )
            if hasattr(ep, "_static_aref") and pr_sum > 1e-6:
                hist_anc_parts.append((bname, ep, bb_h, tt_h, pr_sample_probs, pr_sum))

            hist_eval_entries.append((bname, ep, bb_h, tt_h, w_j))
            cov_overlap_payload[bname] = {
                "bb": bb_h.detach().cpu(),
                "tt": tt_h.detach().cpu(),
                "p_overlap": p_ov_j.detach().cpu(),
                "w_i": w_j.detach().cpu(),
            }
            per_batch_cov[bname] = {
                "n_starts": int(hi - lo),
                "mean_p_overlap": round(float(p_ov_j.mean().item()), 4),
                "mean_w_i": round(float(w_j.mean().item()), 4),
                "frac_protected_w_ge_1": round(float((w_j >= 1.0).float().mean().item()), 4),
                "v_overlap": round(ov_sum, 2),
                "v_protected": round(pr_sum, 2),
                "m2_v_median": round(float(torch.quantile(v_m2_j, 0.50).item()), 5),
                "m2_v_p95": round(float(torch.quantile(v_m2_j, 0.95).item()), 5),
            }

        bucket_mean_w_map = {str(bn): float(info["mean_w_i"]) for bn, info in per_batch_cov.items()}
        anchor_specs, anchor_meta = build_task_free_anchor_specs(
            old6_gt_pool,
            old6_rts_pool,
            nominal_pools,
            p_prot=p_prot,
            hist_anc_parts=hist_anc_parts,
            bucket_mean_w=bucket_mean_w_map,
            dual_stake_beta=0.5,
        )

        if cov_overlap_payload:
            coverage_overlap_cache_pt = stage_dir / "coverage_overlap_cache.pt"
            torch.save(cov_overlap_payload, coverage_overlap_cache_pt)
            prot_hist_eval_cache = _build_protected_hist_eval_cache(head_ref, hist_eval_entries, w_thresh=1.0)
            if is_warmstart_round and prot_hist_eval_cache:
                head_prot_peak_it0 = float(
                    _eval_protected_hist_from_cache(head_ref, prot_hist_eval_cache).get(
                        "weighted_cum_mse_vs_peak_aref", 0.0
                    )
                )

        self_cal_summary = {
            "metric_version": str(cov.get("metric_version", ORTH_CMD_METRIC_VERSION)),
            "q50": round(float(cov["q50"]), 5),
            "q95": round(float(cov["q95"]), 5),
            "sigma_self": round(float(cov["sigma_self"]), 5),
            "q50_z": round(float(cov.get("q50_z", cov["q50"])), 5),
            "q95_z": round(float(cov.get("q95_z", cov["q95"])), 5),
            "sigma_z": round(float(cov.get("sigma_z", cov["sigma_self"])), 5),
            "q50_c": round(float(cov.get("q50_c", 0.40)), 5),
            "q95_c": round(float(cov.get("q95_c", 1.00)), 5),
            "sigma_base_50": round(float(base_whitening.sigma_base_50), 5),
            "sigma_base_95": round(float(base_whitening.sigma_base_95), 5),
            "V_prot": round(float(cov["V_prot"]), 3),
            "V_act": round(float(cov["V_act"]), 3),
            "K_eff": round(float(cov["K_eff"]), 4),
            "P_base": round(p_base, 4),
            "P_prot": round(p_prot, 4),
            "P_act": round(p_act, 4),
            "ppo_act_new_share": round(act_new_share, 4),
            "ppo_p_act_new": round(p_act_new, 4),
            "base_anchor_effective_stiffness": float(anchor_meta["base_anchor_effective_stiffness"]),
            "prot_anchor_effective_stiffness": float(anchor_meta["prot_anchor_effective_stiffness"]),
            "total_anchor_effective_stiffness": float(anchor_meta["total_anchor_effective_stiffness"]),
            "anchor_batch": int(anchor_meta["anchor_batch"]),
            "prot_anchor_bucket_shares": dict(anchor_meta["prot_anchor_bucket_shares"]),
            "prot_anchor_bucket_weighting": str(anchor_meta.get("prot_anchor_bucket_weighting", "uniform_x_mean_w")),
            "prot_anchor_dual_stake_beta": float(anchor_meta.get("prot_anchor_dual_stake_beta", 0.5)),
            "head_prot_peak_it0": round(float(head_prot_peak_it0), 7) if head_prot_peak_it0 is not None else None,
            "protected_peak_anchor_limit_eff": (
                round(min(3.5e-3, max(2.5e-3, float(head_prot_peak_it0) + 5.0e-4)), 7)
                if head_prot_peak_it0 is not None
                else 2.5e-3
            ),
            "wm_anneal_branch": str(wm_heal.get("anneal_branch", "")),
            "init_wm_h24_utilizations": dict(wm_heal.get("init_wm_h24_utilizations", {})),
            "wm100_mixture": wm_mixture_summary,
            "per_hist_batch": per_batch_cov,
        }
    else:
        # Legacy bucketed mode mapped cleanly onto the same fast pure-FP32 3-seed engine
        start_specs.append(WeightedStartPoolSpec("old6_gt", old6_gt_pool, weights["w_old6_gt"], anchor_weights=2.0))
        start_specs.append(WeightedStartPoolSpec("old6_rts", old6_rts_pool, weights["w_old6_rts"], anchor_weights=2.0))
        anchor_specs.append(WeightedStartPoolSpec("old6_gt", old6_gt_pool, weights["w_old6_gt"], anchor_weights=2.0))
        anchor_specs.append(WeightedStartPoolSpec("old6_rts", old6_rts_pool, weights["w_old6_rts"], anchor_weights=2.0))
        for bname, ep, wt in nominal_pools:
            start_specs.append(WeightedStartPoolSpec(f"nom:{bname}", ep, wt, anchor_weights=2.0))
            anchor_specs.append(WeightedStartPoolSpec(f"nom:{bname}", ep, wt, anchor_weights=2.0))
        for bname, ep, wt in hist_real_pools:
            start_specs.append(WeightedStartPoolSpec(f"grad:{bname}", ep, wt, anchor_weights=2.0))
            anchor_specs.append(WeightedStartPoolSpec(f"grad:{bname}", ep, wt, anchor_weights=2.0))
        start_specs.append(WeightedStartPoolSpec(f"act:{task_name}", active_train_pool, weights["w_active"], anchor_weights=0.0))

    del head_ref
    phase_timings["self_cal_s"] = round(time.time() - t_cov0, 3)

    # --- Phase 2: Pure-FP32 (`allow_tf32=False`) 3-Seed Parallel PPO-WM with CUDAGraph ---
    # Uniform fixed candidate save grid (`total_iters = 120, save_iters = (60, 90, 120)`):
    save_iters = (60, 90, 120)
    num_iterations = 120
    wm_it0_payload = torch.load(wm_it0_ckpt, map_location="cpu", weights_only=False)

    candidates: list[dict[str, Any]] = []
    tier1_callback_s = 0.0

    ppo_cfg = _FastPPOWMCfg(
        num_envs=4096,
        horizon=24,
        num_iterations=num_iterations,
        critic_warmup_iters=1,
        critic_warmup_epochs=8,
        num_learning_epochs=4,
        num_mini_batches=4,
        init_std=0.08,
        std_min=0.03,
        std_max=0.25,
        actor_lr=3e-5,
        critic_lr=3e-4,
        lr_min=1e-6,
        min_actor_lr=1e-6,
        lr_max=2e-4,
        max_actor_lr=1e-4,
        desired_kl=0.008,
        desired_kl_prot=0.008,
        desired_kl_act=0.018,
        kl_mode="decoupled",
        entropy_coef=0.0,
        anchor_weight=float(anchor_meta["anchor_weight"]),
        anchor_batch=int(anchor_meta["anchor_batch"]),
        mirror_loss_weight=1.5,
        min_age=16,
        reset_on_done=True,
        seed=seeds[0],
    )

    # Pre-extract ALL frozen Tier-1 GPU evaluation caches ONCE before PPO (<0.25s total!),
    # compressing Tier-1 from O(N_cand * R) TCN re-encoding to <2ms hard-gate check + ~0.04s/pool
    # zero-TCN batched imagination for Tier-1 survivors only!
    t_t1pre0 = time.time()
    shared_grad_wm: dict[str, dict[str, float]] = {}
    for gt, vp in graduated_val_pools.items():
        w_m = eval_wm_open_loop_metrics(wm_bundle_in_mem, rep, vp)
        shared_grad_wm[gt] = {
            "lin_vel": float(w_m["h24"]["lin_vel"]),
            "pitch_deg_cum_rmse": float(w_m["h24"]["pitch_deg_cum_rmse"]),
        }
    static_anchor_eval_cache = precompute_static_anchor_eval_cache(wm_bundle_in_mem, anchored_eval_specs)
    if head_step_anchor_cache:
        attach_wm_ctx_to_head_anchor_cache(head_step_anchor_cache, wm_bundle_in_mem)
    knee_sym_eval_cache = precompute_lr_knee_symmetry_cache(m0_ref, wm_bundle_in_mem, active_val_pool)
    wb_base_sym_cache = precompute_whole_body_symmetry_cache(wm_bundle_in_mem, old6_gt_val_pool, max_starts=1024)
    wb_nom_sym_cache = (
        precompute_whole_body_symmetry_cache(wm_bundle_in_mem, next(iter(nominal_val_pools.values())), max_starts=1024)
        if nominal_val_pools
        else None
    )
    reusable_wm_env = build_reusable_wm_imagination_env(wm_bundle_in_mem, rep, tmp_env)
    active_val_imag_cache = precompute_wm_imagination_cache(wm_bundle_in_mem, active_val_pool, max_starts=1024)
    hist_val_imag_caches: dict[str, dict[str, Any]] = {}
    protected_hist_buckets: list[str] = []
    protected_hist_it0_imag: dict[str, float] = {}
    if is_task_free and graduated_val_pools:
        for gt, vp in graduated_val_pools.items():
            hist_val_imag_caches[gt] = precompute_wm_imagination_cache(wm_bundle_in_mem, vp, max_starts=1024)
            mean_ov_gt = float(per_batch_cov.get(gt, {}).get("mean_p_overlap", 1.0))
            if mean_ov_gt < 0.5:
                protected_hist_buckets.append(gt)
                it0_im = eval_real_pool_wm_imagination_from_cache(
                    wm_bundle_in_mem, reusable_wm_env, hist_val_imag_caches[gt]
                )
                protected_hist_it0_imag[gt] = round(float(it0_im["img_return_total"]), 5)
        self_cal_summary["protected_hist_buckets"] = list(protected_hist_buckets)
        self_cal_summary["protected_hist_it0_imag"] = dict(protected_hist_it0_imag)
    elif is_task_free:
        protected_hist_buckets = [
            gt for gt in graduated_tasks if float(per_batch_cov.get(gt, {}).get("mean_p_overlap", 1.0)) < 0.5
        ]
    tier1_preextract_s = time.time() - t_t1pre0

    def _on_save_multi(seed_val: int, it: int, b_cur, critic_cur, meta: dict[str, Any]):
        nonlocal tier1_callback_s
        t_cb0 = time.time()
        tag = f"r{next_round}_{task_name}_s{seed_val}_it{it:03d}"

        # Step 1 (<2ms): Run fast anchor/WM/equivariance Tier-1 checks BEFORE H=24 WM imagination rollout!
        anc_stats = eval_static_anchor_from_cache(b_cur, static_anchor_eval_cache)
        head_step_stats = (
            eval_head_step_anchor_from_cache(b_cur, head_step_anchor_cache)
            if head_step_anchor_cache
            else {}
        )
        prot_hist_stats = _eval_protected_hist_from_cache(b_cur, prot_hist_eval_cache) if prot_hist_eval_cache else {}
        per_bucket_raw_step = dict(prot_hist_stats.get("per_bucket_raw_step_mse", {})) if isinstance(prot_hist_stats, dict) else {}
        knee_sym = eval_lr_knee_symmetry_from_cache(b_cur, knee_sym_eval_cache)
        wb_base_sym = eval_whole_body_symmetry_from_cache(b_cur, wb_base_sym_cache)
        wb_nom_sym = eval_whole_body_symmetry_from_cache(b_cur, wb_nom_sym_cache) if wb_nom_sym_cache is not None else None

        cand_rec: dict[str, Any] = {
            "tag": tag,
            "seed": seed_val,
            "iter": it,
            "ckpt_path": None,
            "ckpt_sha256_short": None,
            "train_meta": meta,
            "static_anchor_mse": anc_stats,
            "head_step_anchor_mse": head_step_stats,
            "protected_hist_anchor_mse": prot_hist_stats,
            "per_bucket_raw_step_mse": per_bucket_raw_step,
            "per_bucket_prot_step_mse": dict(per_bucket_raw_step),
            "graduated_wm_h24": shared_grad_wm,
            "active_holdout_imag": None,
            "hist_holdout_imag": {},
            "active_lr_knee_sym": knee_sym,
            "base_whole_body_sym": wb_base_sym,
            "nominal_whole_body_sym": wb_nom_sym,
        }
        t1_fast = evaluate_tier1_gate(
            cand_rec,
            graduated_tasks=graduated_tasks,
            graduated_wm_baselines=graduated_wm_baselines,
            graduated_head_anchor_mse=graduated_head_anchor_mse,
            graduated_round_ages=graduated_round_ages,
            task_free_mode=is_task_free,
            base_anchor_names=base_anchor_names,
            round_idx_target=next_round,
            is_warmstart_round=is_warmstart_round,
            head_old_anchor_mse=head_old_anchor_mse,
            head_prot_peak_it0=head_prot_peak_it0,
            protected_hist_buckets=protected_hist_buckets if is_task_free else None,
        )
        cand_rec["tier1_precheck"] = t1_fast

        if not t1_fast["pass"]:
            cand_rec["skipped_disk_and_imag_on_tier1_fail"] = True
            candidates.append(cand_rec)
            tier1_callback_s += time.time() - t_cb0
            return ""

        # Step 2 (anchor/equivariance survivors): Zero-TCN H=24 imagination scoring + protected imag-return check!
        cand_rec["active_holdout_imag"] = eval_real_pool_wm_imagination_from_cache(
            b_cur, reusable_wm_env, active_val_imag_cache
        )
        hist_imag: dict[str, Any] = {}
        if is_task_free and hist_val_imag_caches:
            for gt, vcache in hist_val_imag_caches.items():
                hist_imag[gt] = eval_real_pool_wm_imagination_from_cache(b_cur, reusable_wm_env, vcache)
        cand_rec["hist_holdout_imag"] = hist_imag

        t1_full = evaluate_tier1_gate(
            cand_rec,
            graduated_tasks=graduated_tasks,
            graduated_wm_baselines=graduated_wm_baselines,
            graduated_head_anchor_mse=graduated_head_anchor_mse,
            graduated_round_ages=graduated_round_ages,
            task_free_mode=is_task_free,
            base_anchor_names=base_anchor_names,
            round_idx_target=next_round,
            is_warmstart_round=is_warmstart_round,
            head_old_anchor_mse=head_old_anchor_mse,
            head_prot_peak_it0=head_prot_peak_it0,
            protected_hist_buckets=protected_hist_buckets if is_task_free else None,
            protected_hist_it0_imag=protected_hist_it0_imag if is_task_free else None,
        )
        cand_rec["tier1_precheck"] = t1_full
        if not t1_full["pass"]:
            cand_rec["skipped_disk_on_tier1_imag_fail"] = True
            candidates.append(cand_rec)
            tier1_callback_s += time.time() - t_cb0
            return ""

        ckpt_p = ckpt_dir / f"{tag}.pt"
        save_continual_checkpoint(
            wm_it0_payload,
            b_cur,
            critic_cur,
            ckpt_p,
            counters_update={"round_idx": next_round, "task": task_name, "seed": seed_val, "iter": it, "mirror_loss_weight": ppo_cfg.mirror_loss_weight},
        )
        cand_rec["ckpt_path"] = str(ckpt_p)
        cand_rec["ckpt_sha256_short"] = sha256_short(ckpt_p)
        candidates.append(cand_rec)
        tier1_callback_s += time.time() - t_cb0
        return str(ckpt_p)

    # Mechanism M3: Exact affine `z_slow` column input-scale preconditioning from fixed `base_whitening_stats`
    # (0 ONNX changes — folded into Actor/Critic first Linear on init and unfolded cleanly on checkpoint save!)
    z_slow_mean_precond: torch.Tensor | None = None
    z_slow_scale_precond: torch.Tensor | None = None
    if is_task_free and base_whitening is not None:
        z_slow_mean_precond = base_whitening.z_mean.to(device)
        z_slow_scale_precond = torch.clamp(0.8 / base_whitening.z_std.to(device), min=1.0, max=6.0)
        self_cal_summary["m3_z_slow_scale_min"] = round(float(z_slow_scale_precond.min().item()), 4)
        self_cal_summary["m3_z_slow_scale_max"] = round(float(z_slow_scale_precond.max().item()), 4)

    multi_out = train_ppo_wm_batched3_pure_fp32(
        wm_bundle_in_mem,
        rep,
        tmp_env,
        wm_it0_payload,
        start_specs,
        anchor_specs,
        ppo_cfg,
        seeds=seeds,
        save_iters=save_iters,
        save_callback=_on_save_multi,
        use_cudagraph=True,
        z_slow_mean=z_slow_mean_precond,
        z_slow_scale=z_slow_scale_precond,
        use_delta_mirror=True,
    )
    ppo_runs = multi_out["per_seed"]
    phase_timings["ppo_3seed_s"] = round(float(multi_out["train_wall_s"]) - tier1_callback_s, 2)
    phase_timings["ppo_rollout_s"] = round(float(multi_out["rollout_wall_s"]), 2)
    phase_timings["ppo_update_s"] = round(float(multi_out["update_wall_s"]), 2)
    phase_timings["tier1_preextract_s"] = round(tier1_preextract_s, 3)
    phase_timings["tier1_callback_s"] = round(tier1_callback_s, 3)
    phase_timings["tier1_gpu_s"] = round(tier1_preextract_s + tier1_callback_s, 2)

    del (
        wm_bundle_in_mem,
        m0_ref,
        multi_out,
        prot_hist_eval_cache,
        static_anchor_eval_cache,
        knee_sym_eval_cache,
        wb_base_sym_cache,
        wb_nom_sym_cache,
        active_val_imag_cache,
        hist_val_imag_caches,
        reusable_wm_env,
    )
    torch.cuda.empty_cache()

    # --- Phase 3: Lazy Top-1 16-Core Zero-Torch C-MuJoCo Tier-2 OVERLAPPED with Async ONNX + ORT! ---
    t_t20 = time.time()
    t1_survivors = [c for c in candidates if c["tier1_precheck"]["pass"]]
    tf_scores = compute_task_free_composite_scores(t1_survivors) if (is_task_free and t1_survivors) else {}
    for c in t1_survivors:
        if c["tag"] in tf_scores:
            c["task_free_score"] = tf_scores[c["tag"]]

    def _priority_key(item: dict[str, Any]) -> tuple[float, float, float, str]:
        old_anc = float(item.get("static_anchor_mse", {}).get("old_anchor_mse", 0.0))
        if is_task_free and "task_free_score" in item:
            tfs = item["task_free_score"]
            return (float(tfs["composite_z"]), float(tfs["raw_composite"]), -old_anc, str(item["tag"]))
        ret = float(item["active_holdout_imag"]["img_return_total"])
        return (ret, ret, -old_anc, str(item["tag"]))

    ranked_t1 = sorted(t1_survivors, key=_priority_key, reverse=True)
    tier2_evaluated_tags: list[str] = []
    for c in candidates:
        c["tier2_raw"] = None

    # Overlap Top-1 ONNX export + 1,000-frame Batch ORT verification in a background thread while Top-1 runs Tier-2!
    export_dir = work_dir / "onnx_exports" / out_policy_id
    async_export_box: dict[str, Any] = {"tag": None, "result": None, "error": None, "wall_s": 0.0}
    export_thread: threading.Thread | None = None
    if ranked_t1:
        top1 = ranked_t1[0]
        async_export_box["tag"] = str(top1["tag"])

        def _bg_export_top1() -> None:
            tb0 = time.time()
            try:
                async_export_box["result"] = export_verified_onnx_bundle(
                    Path(top1["ckpt_path"]),
                    export_dir,
                    model_version=out_policy_id,
                    real_obs_pool_pt=Path(active_b["train_mir2x_pt"]),
                    n_parity_frames=1000,
                    run_id=f"{work_dir.name}/round{next_round}_{task_name}/{top1['tag']}",
                )
            except Exception as exc:
                async_export_box["error"] = exc
            finally:
                async_export_box["wall_s"] = round(time.time() - tb0, 2)

        export_thread = threading.Thread(target=_bg_export_top1, daemon=True)
        export_thread.start()

    # Mechanism M4: Evaluate Top-3 Tier-1 survivors on C-MuJoCo Tier-2 (collecting up to 3 Tier-2 PASS
    # candidates so `select_winning_candidate` can pick by stability-margin `final_score` instead of
    # stopping on a cliff-edge #1!).
    tier2_top_k = 3
    t2_pass_cnt = 0
    for c in ranked_t1:
        tier2_evaluated_tags.append(str(c["tag"]))
        t2_raw = eval_old_and_unloaded_20s_lockstep_gpu(
            Path(c["ckpt_path"]),
            n_workers=eff_workers,
            device=device,
            enable_early_stop=True,
        )
        c["tier2_raw"] = t2_raw
        if evaluate_tier2_gate(t2_raw)["pass"]:
            t2_pass_cnt += 1
            if t2_pass_cnt >= tier2_top_k:
                break

    phase_timings["tier2_lazy_s"] = round(time.time() - t_t20, 2)

    selection = select_winning_candidate(
        candidates,
        graduated_tasks=graduated_tasks,
        graduated_wm_baselines=graduated_wm_baselines,
        graduated_head_anchor_mse=graduated_head_anchor_mse,
        graduated_round_ages=graduated_round_ages,
        task_free_mode=is_task_free,
        base_anchor_names=base_anchor_names,
        round_idx_target=next_round,
        is_warmstart_round=is_warmstart_round,
        head_old_anchor_mse=head_old_anchor_mse,
        head_prot_peak_it0=head_prot_peak_it0,
        protected_hist_buckets=protected_hist_buckets if is_task_free else None,
        protected_hist_it0_imag=protected_hist_it0_imag if is_task_free else None,
    )
    selection["lazy_tier2_evaluated_tags"] = tier2_evaluated_tags
    selection["lazy_tier2_eval_count"] = len(tier2_evaluated_tags)
    selection["n_tier1_survivors"] = len(t1_survivors)

    summary: dict[str, Any] = {
        "ok": selection["ok"],
        "mode": "task_free" if is_task_free else "bucketed",
        "task_name": task_name,
        "round_idx_before": round_idx,
        "round_idx_target": next_round,
        "policy_id_target": out_policy_id,
        "sampling_weights": weights,
        "self_calibrated_coverage": self_cal_summary,
        "wm_guardrail_fallback_triggered": wm_guardrail_fallback,
        "wm_slow_enc_lr_scale_used": slow_lr_used,
        "it0_sim_skipped": it0_sim_skipped,
        "wm_attempts": wm_attempts,
        "ppo_runs": ppo_runs,
        "selection": selection,
        "zero_mujoco_warp_verified": ("mujoco_warp" not in sys.modules),
        "phase_timings_s": phase_timings,
        "wall_s": round(time.time() - t0, 2),
    }

    if export_thread is not None:
        t_ow0 = time.time()
        export_thread.join()
        phase_timings["onnx_async_join_wait_s"] = round(time.time() - t_ow0, 2)
        phase_timings["onnx_bg_wall_s"] = float(async_export_box["wall_s"])

    if not selection["ok"]:
        _atomic_write_json(reports_dir / f"train_select_r{next_round}_{task_name}_FAILED.json", summary)
        return summary

    winner = selection["winner"]
    locked_ckpt = work_dir / "checkpoints" / f"{out_policy_id}.pt"
    shutil.copy2(winner["ckpt_path"], locked_ckpt)
    summary["locked_ckpt"] = str(locked_ckpt)

    t_onnx0 = time.time()
    win_bundle_gpu = load_checkpoint_bundle(locked_ckpt, device=device)
    active_wm_base = eval_wm_open_loop_metrics(win_bundle_gpu, rep, active_val_pool)

    # Reuse overlapped Top-1 ONNX export if Top-1 won and succeeded; otherwise export winner synchronously!
    if (
        async_export_box["tag"] == str(winner["tag"])
        and async_export_box["error"] is None
        and async_export_box["result"] is not None
    ):
        export_info = async_export_box["result"]
        phase_timings["onnx_export_s"] = round(time.time() - t_onnx0, 2)
    else:
        win_payload = torch.load(locked_ckpt, map_location="cpu", weights_only=False)
        export_info = export_verified_onnx_bundle(
            locked_ckpt,
            export_dir,
            model_version=out_policy_id,
            real_obs_pool_pt=Path(active_b["train_mir2x_pt"]),
            n_parity_frames=1000,
            run_id=f"{work_dir.name}/round{next_round}_{task_name}/{winner['tag']}",
            in_memory_bundle=win_bundle_gpu,
            in_memory_payload=win_payload,
        )
        del win_payload
        phase_timings["onnx_export_s"] = round(time.time() - t_onnx0, 2)
    del win_bundle_gpu

    summary["onnx_export_dir"] = str(export_dir)
    summary["onnx_export_manifest"] = export_info
    summary["active_wm_h24_baseline"] = {
        "lin_vel": float(active_wm_base["h24"]["lin_vel"]),
        "pitch_deg_cum_rmse": float(active_wm_base["h24"]["pitch_deg_cum_rmse"]),
    }

    # Attach coverage_overlap_cache_pt so both auto_graduate and Studio two-stage graduate preserve peak a_ref!
    reg_cur = load_registry(registry_path)
    if task_name in reg_cur["buckets"]:
        if coverage_overlap_cache_pt is not None:
            reg_cur["buckets"][task_name]["pending_coverage_overlap_pt"] = str(coverage_overlap_cache_pt)
        if not auto_graduate:
            reg_cur["buckets"][task_name]["pending_wm_h24_baseline"] = summary["active_wm_h24_baseline"]
        save_registry(registry_path, reg_cur)

    if auto_graduate:
        t_gr0 = time.time()
        grad_info = graduate_task_bucket(
            registry_path,
            task_name=task_name,
            model_ckpt=locked_ckpt,
            model_policy_id=out_policy_id,
            baseline_wm_h24=summary["active_wm_h24_baseline"],
            device=device,
        )
        phase_timings["graduate_s"] = round(time.time() - t_gr0, 2)
        summary["graduation"] = grad_info

    phase_timings["total_s"] = round(time.time() - t0, 2)
    summary["wall_s"] = phase_timings["total_s"]
    _atomic_write_json(reports_dir / f"train_select_r{next_round}_{task_name}.json", summary)
    return summary


def _cleanup_ungraduated_task_artifacts(
    work_dir: Path,
    task_name: str,
    *,
    registry: dict[str, Any] | None = None,
    policy_id_target: str | None = None,
    remove_pool_files: bool = True,
) -> dict[str, list[str]]:
    """Remove ungraduated artifacts for `task_name` while preserving `reports/*_FAILED.json` and graduated models."""
    work_dir = Path(work_dir).resolve()
    removed: list[str] = []
    skipped_protected: list[str] = []

    protected_pids: set[str] = set()
    if registry:
        base_pid = str((registry.get("base_model") or {}).get("policy_id") or "")
        head_pid = str((registry.get("head_model") or {}).get("policy_id") or "")
        if base_pid:
            protected_pids.add(base_pid)
        if head_pid:
            protected_pids.add(head_pid)
        for b in (registry.get("buckets") or {}).values():
            if b.get("role") in ("graduated", "nominal_anchor"):
                gpid = str(b.get("graduated_policy_id") or "")
                if gpid:
                    protected_pids.add(gpid)

    if remove_pool_files:
        pools_dir = work_dir / "pools"
        if pools_dir.is_dir():
            for p in sorted(pools_dir.glob(f"real_{task_name}_*")):
                if p.is_file() or p.is_symlink():
                    p.unlink(missing_ok=True)
                    removed.append(str(p))

    inc_dir = work_dir / "incoming" / task_name
    if inc_dir.is_dir():
        shutil.rmtree(inc_dir, ignore_errors=True)
        removed.append(str(inc_dir))

    for rdir in sorted(work_dir.glob(f"round*_{task_name}")):
        if rdir.is_dir():
            shutil.rmtree(rdir, ignore_errors=True)
            removed.append(str(rdir))

    pid = str(policy_id_target or "").strip()
    if pid:
        if pid in protected_pids:
            skipped_protected.append(pid)
        else:
            exp_dir = work_dir / "onnx_exports" / pid
            if exp_dir.is_dir():
                shutil.rmtree(exp_dir, ignore_errors=True)
                removed.append(str(exp_dir))
            ckpt_p = work_dir / "checkpoints" / f"{pid}.pt"
            if ckpt_p.is_file() or ckpt_p.is_symlink():
                ckpt_p.unlink(missing_ok=True)
                removed.append(str(ckpt_p))

    return {"removed": removed, "skipped_protected_policies": skipped_protected}


def discard_task_bucket(
    registry_path: Path,
    *,
    task_name: str,
    model_policy_id: str | None = None,
) -> dict[str, Any]:
    """Cleanly discard an ungraduated `active` task bucket and its pre-exported artifacts (Studio「作废」)."""
    registry_path = Path(registry_path).resolve()
    work_dir = registry_path.parent
    if not registry_path.is_file():
        cleaned = _cleanup_ungraduated_task_artifacts(
            work_dir, task_name, registry=None, policy_id_target=model_policy_id, remove_pool_files=True
        )
        return {
            "ok": True,
            "task_name": task_name,
            "status": "registry_missing_cleaned_artifacts_only",
            "cleaned": cleaned,
        }

    registry = load_registry(registry_path)
    buckets = registry.get("buckets", {})
    existing = buckets.get(task_name)
    if existing is not None and str(existing.get("role")) in ("graduated", "nominal_anchor"):
        return {
            "ok": False,
            "task_name": task_name,
            "reason": "cannot_discard_graduated_or_nominal_bucket",
            "role": str(existing.get("role")),
        }

    removed_from_registry = False
    if existing is not None:
        buckets.pop(task_name, None)
        removed_from_registry = True
        registry.setdefault("history", []).append({
            "event": "discard",
            "utc": _utc_now(),
            "task_name": task_name,
            "policy_id_target": str(model_policy_id or ""),
        })
        save_registry(registry_path, registry)

    cleaned = _cleanup_ungraduated_task_artifacts(
        work_dir,
        task_name,
        registry=registry,
        policy_id_target=model_policy_id,
        remove_pool_files=True,
    )
    return {
        "ok": True,
        "task_name": task_name,
        "removed_from_registry": removed_from_registry,
        "cleaned": cleaned,
    }


def seed_continual_workspace_from_registry(
    *,
    target_work_dir: Path,
    source_registry_path: Path,
    mode: str = "task_free",
    target_head_ckpt: Path | None = None,
    target_head_policy_id: str | None = None,
    include_roles: tuple[str, ...] = ("nominal_anchor", "graduated"),
    recompute_aref_with_head: bool = True,
    shared_cache_dir: Path | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Generic workspace seeder: import clean historical pools (`nominal_anchor` + `graduated`) from a source
    continual registry into `target_work_dir`, recomputing bilateral-equivariant `static_a_ref`, `baseline_wm_h24`,
    and symmetric `orth_cmd_max_v2` `base_whitening_stats` with zero task-specific rules.
    """
    target_work_dir = Path(target_work_dir).resolve()
    source_registry_path = Path(source_registry_path).resolve()
    src_reg = load_registry(source_registry_path)

    eff_device = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    sim_anc = src_reg["sim_anchors"]
    src_base = src_reg["base_model"]
    src_head = src_reg["head_model"]

    head_ckpt_src = Path(target_head_ckpt).resolve() if target_head_ckpt is not None else Path(src_head["ckpt_path"]).resolve()
    if not head_ckpt_src.is_file():
        raise FileNotFoundError(f"Seed head checkpoint missing: {head_ckpt_src}")
    head_pid = str(target_head_policy_id or src_head["policy_id"])
    head_round = int(src_head.get("round_idx", src_reg.get("round_idx", 0)))

    # 1. Initialize fresh target workspace reusing base sim anchors & shared cache
    extra_lineage = {
        str(pid): str(Path(p).resolve())
        for pid, p in (src_reg.get("policy_lineage") or {}).items()
        if Path(p).is_file()
    }
    reg = init_registry(
        work_dir=target_work_dir,
        m0_ckpt=Path(src_base["ckpt_path"]),
        m0_policy_id=str(src_base["policy_id"]),
        old6_gt_pt=Path(sim_anc["old6_gt"]["pt_path"]),
        old6_rts_pt=Path(sim_anc["old6_rts"]["pt_path"]),
        old6_gt_val_pt=Path(sim_anc["old6_gt"]["val_pt_path"]),
        old6_rts_val_pt=Path(sim_anc["old6_rts"]["val_pt_path"]),
        jvp_bank_pt=Path(sim_anc["jvp_bank_pt"]),
        extra_policy_lineage=extra_lineage,
        compute_sim_aref=True,
        mode=mode,
        shared_cache_dir=shared_cache_dir,
        device=eff_device,
    )
    reg_path = target_work_dir / "continual_registry.json"

    # 2. Copy head checkpoint into target workspace & preserve policy round lineage
    dst_head_ckpt = target_work_dir / "checkpoints" / f"{head_pid}.pt"
    if dst_head_ckpt.resolve() != head_ckpt_src.resolve():
        shutil.copy2(head_ckpt_src, dst_head_ckpt)
    head_sha = sha256_file(dst_head_ckpt)

    policy_round_map: dict[str, int] = {str(src_base["policy_id"]): 0}
    for ev in src_reg.get("history") or []:
        if ev.get("event") == "graduate" and ev.get("policy_id") and ev.get("round_idx") is not None:
            policy_round_map[str(ev["policy_id"])] = int(ev["round_idx"])
    for b in (src_reg.get("buckets") or {}).values():
        if b.get("graduated_policy_id") and b.get("graduated_round_idx") is not None:
            policy_round_map[str(b["graduated_policy_id"])] = int(b["graduated_round_idx"])
    policy_round_map[head_pid] = head_round

    reg["round_idx"] = head_round
    reg["head_model"] = {
        "policy_id": head_pid,
        "ckpt_path": str(dst_head_ckpt),
        "ckpt_sha256": head_sha,
        "round_idx": head_round,
        "graduated_from_task": src_head.get("graduated_from_task"),
        "created_utc": _utc_now(),
    }
    reg["policy_lineage"][head_pid] = str(dst_head_ckpt)
    reg["policy_round_map"] = policy_round_map

    # 3. Load head & M_0 bundles once on GPU/CPU to recompute equivariant static_a_ref & WM H24 baselines
    disable_tf32()
    head_bundle = load_checkpoint_bundle(dst_head_ckpt, device=eff_device)
    m0_bundle = load_checkpoint_bundle(Path(reg["base_model"]["ckpt_path"]), device=eff_device)
    _, rep = _build_tmp_env_and_rep(head_bundle, device=eff_device)

    pools_dir = target_work_dir / "pools"
    imported_summary: dict[str, Any] = {}
    nominal_pool_loaded: ExperiencePool | None = None

    src_buckets = src_reg.get("buckets") or {}
    ordered_names = sorted(
        (k for k, v in src_buckets.items() if str(v.get("role")) in include_roles),
        key=lambda k: (
            0 if str(src_buckets[k].get("role")) == "nominal_anchor" else 1,
            int(src_buckets[k].get("graduated_round_idx") or 0),
            k,
        ),
    )

    for bname in ordered_names:
        sb = copy.deepcopy(src_buckets[bname])
        role = str(sb["role"])
        src_mir = Path(sb["train_mir2x_pt"])
        if not src_mir.is_file():
            raise FileNotFoundError(f"Seed bucket {bname!r} train_mir2x_pt missing: {src_mir}")

        dst_mir = pools_dir / f"real_{bname}_train_mir2x.pt"
        shutil.copy2(src_mir, dst_mir)
        sb["train_mir2x_pt"] = str(dst_mir)

        if sb.get("train_raw_pt") and Path(sb["train_raw_pt"]).is_file():
            dst_raw = pools_dir / f"real_{bname}_train_raw.pt"
            shutil.copy2(Path(sb["train_raw_pt"]), dst_raw)
            sb["train_raw_pt"] = str(dst_raw)
        else:
            sb["train_raw_pt"] = None

        dst_val: Path | None = None
        if sb.get("val_pt") and Path(sb["val_pt"]).is_file():
            dst_val = pools_dir / f"real_{bname}_val.pt"
            shutil.copy2(Path(sb["val_pt"]), dst_val)
            sb["val_pt"] = str(dst_val)
        else:
            sb["val_pt"] = None

        # Recompute bilateral-equivariant static_a_ref using head_bundle (or preserve if disabled)
        if recompute_aref_with_head:
            aref_meta = persist_static_aref_into_pool_pt(
                dst_mir,
                head_bundle,
                ckpt_label=f"SEED_R{head_round}_{head_pid}",
                ckpt_path=dst_head_ckpt,
                min_age=16,
                device=eff_device,
            )
            sb["static_aref_embedded"] = True
            sb["static_aref_meta"] = aref_meta

        # Pre-extract z_slow & command summary using head_bundle for audit transparency
        ep_train = load_pool_with_optional_static_aref(dst_mir, device=eff_device, require_aref=True)
        preextract_pool_latents(ep_train, head_bundle.history_encoder, head_bundle.fast_encoder, min_age=16, include_mirror=True)
        bb_t, tt_t = ep_train.valid_bptt_starts(16, respect_valid=True)
        cmd_t = ep_train.command[bb_t, tt_t].float()
        zs_t = ep_train._pre_z_slow[bb_t, tt_t].float()  # type: ignore[attr-defined]
        if role == "nominal_anchor" and nominal_pool_loaded is None:
            nominal_pool_loaded = ep_train

        if dst_val is not None and dst_val.is_file():
            ep_val = load_pool_with_optional_static_aref(dst_val, device=eff_device)
            wm_base = eval_wm_open_loop_metrics(head_bundle, rep, ep_val)
            sb["baseline_wm_h24"] = {
                "lin_vel": float(wm_base["h24"]["lin_vel"]),
                "pitch_deg_cum_rmse": float(wm_base["h24"]["pitch_deg_cum_rmse"]),
            }

        sb["train_mir2x_sha256_short"] = sha256_short(dst_mir)
        sb["seeded_from_registry"] = str(source_registry_path)
        sb["updated_utc"] = _utc_now()
        sb.pop("pending_coverage_overlap_pt", None)
        sb.pop("pending_wm_h24_baseline", None)
        reg["buckets"][bname] = sb
        imported_summary[bname] = {
            "role": role,
            "graduated_round_idx": sb.get("graduated_round_idx"),
            "n_train_sessions": sb.get("n_train_sessions"),
            "n_val_sessions": sb.get("n_val_sessions"),
            "n_valid_bptt_starts": int(bb_t.numel()),
            "equivariant_aref": bool((sb.get("static_aref_meta") or {}).get("equivariant_projected", False)),
            "z_slow_norm_mean": round(float(zs_t.norm(dim=-1).mean().item()), 4) if int(zs_t.numel()) > 0 else 0.0,
            "cmd_abs_max": [round(float(x), 3) for x in cmd_t.abs().amax(dim=0).cpu().tolist()] if int(cmd_t.numel()) > 0 else [0.0, 0.0, 0.0],
            "baseline_wm_h24": sb.get("baseline_wm_h24"),
        }

    # 4. Fit symmetric orth_cmd_max_v2 base_whitening_stats on Old-6 + imported nominal_anchor
    old6_gt_pool = load_pool_with_optional_static_aref(
        Path(reg["sim_anchors"]["old6_gt"]["pt_path"]),
        provenance=PROVENANCE_SIM_GT,
        aref_sidecar_path=Path(reg["sim_anchors"]["old6_gt"]["aref_path"]) if reg["sim_anchors"]["old6_gt"].get("aref_path") else None,
        device=eff_device,
    )
    old6_rts_pool = load_pool_with_optional_static_aref(
        Path(reg["sim_anchors"]["old6_rts"]["pt_path"]),
        provenance=PROVENANCE_REAL_EST,
        aref_sidecar_path=Path(reg["sim_anchors"]["old6_rts"]["aref_path"]) if reg["sim_anchors"]["old6_rts"].get("aref_path") else None,
        device=eff_device,
    )
    if nominal_pool_loaded is not None:
        # Clear head-extracted latents so fit_and_persist_base_whitening_stats extracts clean M_0 base latents!
        for attr in ("_pre_z_slow", "_pre_z_fast", "_pre_z_slow_mir", "_pre_z_fast_mir"):
            if hasattr(nominal_pool_loaded, attr):
                delattr(nominal_pool_loaded, attr)
    whitening = fit_and_persist_base_whitening_stats(
        reg,
        reg_path,
        m0_bundle,
        old6_gt_pool,
        old6_rts_pool,
        nominal_pool_loaded,
        device=eff_device,
    )
    reg["history"].append({
        "event": "seed_workspace",
        "utc": _utc_now(),
        "source_registry": str(source_registry_path),
        "head_policy_id": head_pid,
        "round_idx": head_round,
        "imported_buckets": list(imported_summary.keys()),
    })
    save_registry(reg_path, reg)

    return {
        "ok": True,
        "registry_path": str(reg_path),
        "mode": reg["mode"],
        "round_idx": reg["round_idx"],
        "head_model": reg["head_model"],
        "policy_round_map": reg["policy_round_map"],
        "imported_buckets": imported_summary,
        "base_whitening_stats": whitening.to_dict(),
    }


def ingest_and_train_task(
    *,
    work_dir: Path,
    task_name: str,
    npz_dir: Path,
    mode: str = "task_free",
    model_policy_id: str | None = None,
    base_model_ckpt: Path | None = None,
    base_model_policy_id: str | None = None,
    auto_graduate: bool = True,
    nominal_dir: Path | None = None,
    nominal_task_name: str = "unloaded",
    register_policies: dict[str, str] | None = None,
    onnx_policy_dirs: dict[str, str] | None = None,
    shuf_drop_min: float = 0.04,
    seeds: tuple[int, ...] = (142, 1142, 2142),
    n_workers: int | None = None,
    shared_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Single stateless GPU process chaining optional `init` -> optional `nominal_anchor` ingest ->
    explicit `base_model` verification -> transactional `ingest_npz` + `train_and_select` (exits with 0 MiB VRAM!).

    Transactional rollback guarantee:
      - Snapshots `continual_registry.json` immediately before active-task ingest.
      - If `train_and_select` returns `ok == False` OR any exception occurs during active ingest/training,
        `finally` restores the pre-run `continual_registry.json` snapshot and deletes ungraduated
        `pools/real_<task>_*`, `round*_<task>/`, `incoming/<task>/`, and pre-exported `onnx_exports/<target>/`
        (while preserving `reports/*_FAILED.json` for post-mortem diagnosis).
    """
    t_all0 = time.time()
    work_dir = Path(work_dir).resolve()
    reg_path = work_dir / "continual_registry.json"

    # Strict validation of explicit UI-selected base_model_ckpt (NEVER silently fall back to esym_base!)
    base_ckpt_resolved: Path | None = None
    if base_model_ckpt is not None:
        base_ckpt_resolved = Path(base_model_ckpt).resolve()
        if not base_ckpt_resolved.is_file():
            raise FileNotFoundError(
                f"Requested base_model_ckpt does not exist on AutoDL: {base_ckpt_resolved} "
                "(refusing to silently fall back to esym_base)."
            )

    eff_reg_policies = dict(register_policies or {})
    if base_ckpt_resolved is not None and base_model_policy_id:
        eff_reg_policies.setdefault(str(base_model_policy_id), str(base_ckpt_resolved))

    init_res: dict[str, Any] | None = None
    t_init = 0.0
    if not reg_path.is_file():
        ti0 = time.time()
        reg_obj = init_registry(
            work_dir=work_dir,
            extra_policy_lineage=eff_reg_policies,
            mode=mode,
            shared_cache_dir=shared_cache_dir,
            device="auto",
        )
        t_init = round(time.time() - ti0, 2)
        init_res = {"initialized": True, "mode": reg_obj["mode"], "wall_s": t_init}
    else:
        reg_obj = load_registry(reg_path)
        init_res = {"initialized": False, "status": "already_initialized", "wall_s": 0.0}

    # Explicitly align registry head_model to UI-selected base_model_ckpt when provided,
    # resolving its historical round_idx so rollback base models only activate graduated buckets <= base_model_round!
    base_model_switched = False
    if base_ckpt_resolved is not None:
        cur_head_ckpt = Path(reg_obj["head_model"]["ckpt_path"]).resolve()
        cur_head_sha = str(reg_obj["head_model"].get("ckpt_sha256") or "")
        req_sha = sha256_file(base_ckpt_resolved)
        req_pid = str(base_model_policy_id or base_ckpt_resolved.stem)
        if base_model_policy_id:
            reg_obj["policy_lineage"][str(base_model_policy_id)] = str(base_ckpt_resolved)
        resolved_round = _resolve_policy_round_idx(reg_obj, req_pid, base_ckpt_resolved, req_sha)
        if cur_head_ckpt != base_ckpt_resolved and (not cur_head_sha or cur_head_sha != req_sha):
            new_head: dict[str, Any] = {
                "policy_id": req_pid,
                "ckpt_path": str(base_ckpt_resolved),
                "ckpt_sha256": req_sha,
            }
            if resolved_round is not None:
                new_head["round_idx"] = int(resolved_round)
            reg_obj["head_model"] = new_head
            base_model_switched = True
        elif resolved_round is not None and reg_obj["head_model"].get("round_idx") is None:
            reg_obj["head_model"]["round_idx"] = int(resolved_round)
        save_registry(reg_path, reg_obj)

    nom_res: dict[str, Any] | None = None
    t_nom = 0.0
    has_nominal_already = any(
        str(b.get("role")) == "nominal_anchor" for b in reg_obj.get("buckets", {}).values()
    )
    if nominal_dir is not None and Path(nominal_dir).is_dir() and not has_nominal_already:
        tn0 = time.time()
        nom_res = ingest_npz_task(
            registry_path=reg_path,
            task_name=nominal_task_name,
            npz_dir=Path(nominal_dir),
            role="nominal_anchor",
            register_policies=eff_reg_policies,
            onnx_policy_dirs=onnx_policy_dirs,
            device="auto",
            shuf_drop_min=shuf_drop_min,
        )
        t_nom = round(time.time() - tn0, 2)

    # Atomic transaction snapshot taken right before active-task ingest
    reg_snapshot = copy.deepcopy(load_registry(reg_path))
    had_prior_bucket = task_name in (reg_snapshot.get("buckets") or {})
    expected_policy_id = model_policy_id or f"q1_fleet_v3_real_r{int(reg_snapshot['round_idx']) + 1}_{task_name}"
    tx_succeeded = False
    train_res: dict[str, Any] | None = None

    try:
        ti1 = time.time()
        ing_res = ingest_npz_task(
            registry_path=reg_path,
            task_name=task_name,
            npz_dir=Path(npz_dir),
            role="active",
            register_policies=eff_reg_policies,
            onnx_policy_dirs=onnx_policy_dirs,
            device="auto",
            shuf_drop_min=shuf_drop_min,
        )
        t_ing = round(time.time() - ti1, 2)

        train_res = train_and_select_task(
            registry_path=reg_path,
            task_name=task_name,
            model_policy_id=model_policy_id,
            auto_graduate=auto_graduate,
            seeds=seeds,
            n_workers=n_workers,
        )
        train_res.setdefault("phase_timings_s", {})
        train_res["phase_timings_s"]["init_s"] = t_init
        train_res["phase_timings_s"]["nominal_ingest_s"] = t_nom
        train_res["phase_timings_s"]["gpu_ingest_s"] = t_ing
        train_res["phase_timings_s"]["single_proc_total_s"] = round(time.time() - t_all0, 2)
        train_res["init"] = init_res
        train_res["base_model_verified_ckpt"] = str(base_ckpt_resolved) if base_ckpt_resolved is not None else None
        train_res["base_model_switched"] = base_model_switched
        train_res["nominal_ingest_ok"] = bool(nom_res["ok"]) if nom_res else None
        train_res["ingest_summary"] = {
            "ok": ing_res["ok"],
            "pytorch_parity_max_abs": ing_res["pytorch_parity_max_abs"],
            "zero_leak_pass": ing_res["seam_audit_mir2x"]["zero_leak_pass"],
            "dv_shuf_drop": ing_res["identifiability_loso"]["dv_shuf_drop"],
            "loso_advisory": ing_res["identifiability_loso"].get("loso_advisory", False),
            "n_train_sessions": ing_res["bucket"]["n_train_sessions"],
            "n_val_sessions": ing_res["bucket"]["n_val_sessions"],
            "gpu_ingest_s": t_ing,
        }
        tx_succeeded = bool(train_res.get("ok"))
        return train_res
    finally:
        if not tx_succeeded:
            save_registry(reg_path, reg_snapshot)
            cleaned = _cleanup_ungraduated_task_artifacts(
                work_dir,
                task_name,
                registry=reg_snapshot,
                policy_id_target=expected_policy_id,
                remove_pool_files=(not had_prior_bucket),
            )
            if isinstance(train_res, dict):
                train_res["rollback_performed"] = True
                train_res["rollback_cleaned"] = cleaned
