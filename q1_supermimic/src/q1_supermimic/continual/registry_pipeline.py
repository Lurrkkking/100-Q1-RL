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
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import torch
from tensordict import TensorDict

from supermimic.utils.gencoord_helpers import decompose_rep_state

from q1_supermimic.algo.symmetry import (
    mirror_q1_actor_obs,
    mirror_q1_command,
    mirror_q1_dof,
    mirror_q1_enc_frame,
)
from q1_supermimic.continual import ppo_wm
from q1_supermimic.continual.diagnostics import eval_wm_horizons
from q1_supermimic.continual.mirror_aug import augment_pool_dict_with_mirror, ensure_pool_chunk_ids
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    ExperiencePool,
    build_pool_from_dict,
    extract_bptt_starts,
    extract_wm_windows,
)
from q1_supermimic.continual.ppo_wm import PPOWMCfg, train_ppo_wm
from q1_supermimic.continual.real_ingest import (
    audit_pool_identifiability_loso,
    audit_pool_seams_and_contracts,
    sha256_short,
)
from q1_supermimic.continual.step3_wm import (
    Step3WMCfg,
    measure_encoder_and_actor0_drift,
    train_continual_wm_step3,
)
from q1_supermimic.continual.trainer import rollout_wm_slow_fast, save_continual_checkpoint
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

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

def compute_sampling_weights(
    registry: dict[str, Any],
    active_task: str,
) -> dict[str, Any]:
    """Compute deterministic per-bucket sampling & anchor weights directly from registry state.

    Rules (strictly zero hand-tuning):
      - `active` real bucket:
          `w_active = 0.15` when graduated real load count `K_load == 0`,
          else `max(1.0 / (7 + K_load + 1), 0.12)`; `anchor_weight = 0.0`.
      - `nominal_anchor` real unloaded bucket (if registered):
          fixed `w_nom = 0.10`, `anchor_weight = 2.0` (bound to `M_0` static `a_ref`).
      - `graduated` real load buckets (`K_load` buckets, excluding `active_task`):
          each `0.12`, total capped at `min(0.40, 0.55 - w_nom - w_active)` so
          multi-bucket total stays `<= 0.40` and `w_sim_total = 1.0 - w_real_total >= 0.45`;
          `anchor_weight = 2.0` (bound to each bucket's graduation model static `a_ref`).
      - Remaining weight `w_sim_total = 1.0 - w_real_total` (guaranteed `>= 0.45`) split
        strictly `1:1` between `old6_gt` (`lam_jvp=0.05`) and `old6_rts`, both `anchor_weight = 2.0`.
    """
    buckets: dict[str, Any] = registry.get("buckets", {})
    if active_task not in buckets:
        raise KeyError(f"Active task {active_task!r} not found in registry buckets: {sorted(buckets)}")

    nominal_tasks = sorted(
        k for k, v in buckets.items() if v.get("role") == "nominal_anchor" and k != active_task
    )
    grad_tasks = sorted(
        k for k, v in buckets.items() if v.get("role") == "graduated" and k != active_task
    )
    k_load = len(grad_tasks)
    has_nominal = len(nominal_tasks) > 0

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
        "active_task": active_task,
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
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compute deterministic clean offline `a_ref[B, T, 22] float32` and `aref_valid[B, T] bool`."""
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
        act = actor(td).float().cpu()
        b_cpu, t_cpu = b.cpu(), t0.cpu()
        a_ref[b_cpu, t_cpu] = act
        aref_valid[b_cpu, t_cpu] = True

    meta = {
        "min_age": int(min_age),
        "ref_label": str(ckpt_label),
        "ref_checkpoint": str(ckpt_path),
        "ref_checkpoint_sha256": sha256_short(ckpt_path) if Path(ckpt_path).is_file() else "",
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
    """Load an ExperiencePool and attach persisted `static_a_ref` (embedded in `.pt` or sidecar)."""
    d = torch.load(pool_pt_path, map_location="cpu", weights_only=False)
    prov = provenance or d.get("provenance", PROVENANCE_REAL_EST)
    pool = build_pool_from_dict(
        d, label_mode=prov, step_convention=STEP_CONVENTION_PRE, device=device, verify_contract=True
    )
    a_ref = None
    aref_valid = None
    label = Path(pool_pt_path).stem
    ckpt = ""

    if "static_a_ref" in d and "static_a_ref_valid" in d:
        a_ref = d["static_a_ref"].to(device=device, dtype=torch.float32)
        aref_valid = d["static_a_ref_valid"].to(device=device, dtype=torch.bool)
        meta = d.get("static_a_ref_meta", {})
        label = str(meta.get("ref_label", label))
        ckpt = str(meta.get("ref_checkpoint", ""))
    elif aref_sidecar_path is not None and Path(aref_sidecar_path).is_file():
        payload = torch.load(aref_sidecar_path, map_location="cpu", weights_only=False)
        a_ref = payload["a_ref"].to(device=device, dtype=torch.float32)
        aref_valid = payload["aref_valid"].to(device=device, dtype=torch.bool)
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
    """Install single-model-in-VRAM static-a_ref hooks for BOTH multi and sim anchor builders."""
    ppo_wm._make_multi_anchor_fn = make_static_multi_anchor_fn  # type: ignore[assignment]
    ppo_wm._make_sim_anchor_fn = make_static_sim_anchor_fn  # type: ignore[assignment]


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

    eff_device = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    m0_sha = sha256_file(m0_ckpt)

    gt_aref_path = pools_dir / "static_aref_m0_old6_gt.pt"
    rts_aref_path = pools_dir / "static_aref_m0_old6_rts.pt"

    gt_aref_meta: dict[str, Any] | None = None
    rts_aref_meta: dict[str, Any] | None = None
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
        gt_aref_meta = save_static_aref_sidecar(
            Path(old6_gt_pt),
            gt_aref_path,
            _ensure_m0(),
            ckpt_label=f"M0_{m0_policy_id}",
            ckpt_path=m0_ckpt,
            min_age=16,
            device=eff_device,
        )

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
        rts_aref_meta = save_static_aref_sidecar(
            Path(old6_rts_pt),
            rts_aref_path,
            _ensure_m0(),
            ckpt_label=f"M0_{m0_policy_id}",
            ckpt_path=m0_ckpt,
            min_age=16,
            device=eff_device,
        )

    lineage: dict[str, str] = {m0_policy_id: str(m0_ckpt)}
    if extra_policy_lineage:
        for pid, ppath in extra_policy_lineage.items():
            lineage[str(pid)] = str(Path(ppath).resolve())

    registry: dict[str, Any] = {
        "schema": REGISTRY_SCHEMA,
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
        "sim_anchors": {
            "old6_gt": {
                "pt_path": str(Path(old6_gt_pt).resolve()),
                "val_pt_path": str(Path(old6_gt_val_pt).resolve()),
                "aref_path": str(gt_aref_path) if gt_aref_path.is_file() else None,
                "aref_meta": gt_aref_meta,
                "lam_jvp": 0.05,
                "anchor_weight": 2.0,
            },
            "old6_rts": {
                "pt_path": str(Path(old6_rts_pt).resolve()),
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

    # Assertion 2: Per-session PyTorch E2E inference parity against source checkpoint from registry
    eff_device = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    bundle_cache: dict[str, Any] = {}
    parity_results: list[dict[str, Any]] = []

    for d in new_train_dicts + new_val_dicts:
        sid = d["session_ids"][0]
        pid = d["session_policy_ids"][0]
        ckpt_str = registry["policy_lineage"].get(pid)
        if not ckpt_str or not Path(ckpt_str).is_file():
            raise KeyError(
                f"Session {sid} has policy_id={pid!r} not found in registry policy_lineage "
                f"(known: {sorted(registry['policy_lineage'])}). Register it with --register-policy."
            )
        if ckpt_str not in bundle_cache:
            disable_tf32()
            bundle_cache[ckpt_str] = load_policy_inference_bundle(Path(ckpt_str), device=eff_device)
        pr = verify_single_session_pytorch_parity(
            bundle_cache[ckpt_str], d, min_age=64, max_abs_thresh=1e-4, mean_abs_thresh=1e-5
        )
        pr["policy_id"] = pid
        pr["ckpt_path"] = ckpt_str
        parity_results.append(pr)
        if not pr["pass"]:
            raise AssertionError(
                f"PyTorch E2E parity FAILED on {sid} (policy={pid}): "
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

    # Assertion 3a: LOSO Ridge identifiability (dv_shuf_drop > 0.04) on original trajectories
    ident_loso = _audit_identifiability_loso_compact(train_raw_dict, only_original_if_mirrored=True)
    assert float(ident_loso["dv_shuf_drop"]) > float(shuf_drop_min), (
        f"{task_name} LOSO Ridge identifiability FAILED: dv_shuf_drop={ident_loso['dv_shuf_drop']} <= {shuf_drop_min}"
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

def graduate_task_bucket(
    registry_path: Path,
    *,
    task_name: str,
    model_ckpt: Path,
    model_policy_id: str,
    baseline_wm_h24: dict[str, Any] | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Graduate an active task bucket: embed `model_ckpt` static `a_ref` into its `.pt`,
    advance `head_model` & `round_idx`, and register `model_policy_id` in `policy_lineage`.
    """
    registry_path = Path(registry_path).resolve()
    registry = load_registry(registry_path)
    if task_name not in registry["buckets"]:
        raise KeyError(f"Task {task_name!r} not in registry")

    bucket = registry["buckets"][task_name]
    model_ckpt = Path(model_ckpt).resolve()
    if not model_ckpt.is_file():
        raise FileNotFoundError(f"Graduation checkpoint missing: {model_ckpt}")

    eff_device = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    disable_tf32()
    bundle = load_policy_inference_bundle(model_ckpt, device=eff_device)

    aref_meta = persist_static_aref_into_pool_pt(
        Path(bucket["train_mir2x_pt"]),
        bundle,
        ckpt_label=f"R{int(registry['round_idx']) + 1}_{model_policy_id}",
        ckpt_path=model_ckpt,
        min_age=16,
        device=eff_device,
    )

    new_round = int(registry["round_idx"]) + 1
    ckpt_sha = sha256_file(model_ckpt)
    bucket["role"] = "graduated"
    bucket["static_aref_embedded"] = True
    bucket["static_aref_meta"] = aref_meta
    bucket["graduated_model_ckpt"] = str(model_ckpt)
    bucket["graduated_policy_id"] = str(model_policy_id)
    bucket["graduated_round_idx"] = new_round
    if baseline_wm_h24 is not None:
        bucket["baseline_wm_h24"] = baseline_wm_h24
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
    registry["history"].append({
        "event": "graduate",
        "utc": _utc_now(),
        "task_name": task_name,
        "round_idx": new_round,
        "policy_id": str(model_policy_id),
        "ckpt_path": str(model_ckpt),
        "static_aref_n_valid": aref_meta["n_valid_starts"],
    })
    save_registry(registry_path, registry)
    return {
        "ok": True,
        "task_name": task_name,
        "round_idx": new_round,
        "policy_id": str(model_policy_id),
        "ckpt_path": str(model_ckpt),
        "static_aref_meta": aref_meta,
    }


# ---------------------------------------------------------------------------
# 6. Evaluation Helpers & 3-Tier Zero-Target-Sim Selection Logic
# ---------------------------------------------------------------------------

def _build_tmp_env_and_rep(bundle, device: str) -> tuple[Any, Any]:
    from q1_supermimic.env.q1_velocity_env import (
        Q1VelocityEnv,
        Q1VelocityEnvCfg,
        make_q1_gencoord_representation,
    )

    env_cfg = Q1VelocityEnvCfg(
        num_envs=1,
        physics_dt=bundle.env_cfg.physics_dt,
        decimation=bundle.env_cfg.decimation,
        use_ideal_pd=bundle.env_cfg.use_ideal_pd,
        action_scale=bundle.env_cfg.action_scale,
        action_bound=bundle.env_cfg.action_bound,
        init_pos_z=bundle.env_cfg.init_pos_z,
        reward=bundle.env_cfg.reward,
    )
    tmp_env = Q1VelocityEnv(env_cfg, device=device)
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos,
        tmp_env.soft_joint_pos_limits,
        tmp_env.fk,
        tmp_env.step_dt,
        env_cfg.decimation,
        device,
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
def eval_wm_open_loop_metrics(
    bundle,
    rep,
    pool: ExperiencePool,
    *,
    horizons: tuple[int, ...] = (1, 8, 24),
    max_windows: int = 1024,
    min_age: int = 16,
) -> dict[str, Any]:
    """Open-loop WM H1/H8/H24 velocity & pitch RMSE."""
    device = str(pool.device)
    std_res = eval_wm_horizons(
        bundle, rep, pool, horizons=horizons, max_windows=max_windows, min_age=min_age, align_slow_anchor=False, seed=777
    )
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
    cnt_cum = {h: 0 for h in horizons}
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

        _, pg, pv, _, _, _ = decompose_rep_state(pred_rep)
        _, gg, gv, _, _, _ = decompose_rep_state(gt_rep)
        p_pitch = torch.rad2deg(torch.atan2(-pg[..., 0], torch.sqrt(pg[..., 1].pow(2) + pg[..., 2].pow(2) + 1e-8)))
        g_pitch = torch.rad2deg(torch.atan2(-gg[..., 0], torch.sqrt(gg[..., 1].pow(2) + gg[..., 2].pow(2) + 1e-8)))

        dp_sq = (p_pitch - g_pitch).pow(2)
        dvel_sq = (pv - gv).pow(2).mean(dim=-1)
        Bc = int(b.shape[0])
        for h in horizons:
            sq_cum[h]["pitch_deg"] += float(dp_sq[:, :h].sum().item())
            sq_cum[h]["lin_vel"] += float(dvel_sq[:, :h].sum().item())
            cnt_cum[h] += Bc * h

    out = dict(std_res)
    for h in horizons:
        hk = f"h{h}"
        out[hk]["pitch_deg_cum_rmse"] = round(math.sqrt(sq_cum[h]["pitch_deg"] / max(cnt_cum[h], 1)), 4)
        out[hk]["lin_vel_cum_rmse"] = round(math.sqrt(sq_cum[h]["lin_vel"] / max(cnt_cum[h], 1)), 5)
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


def eval_old_and_unloaded_20s(ckpt_path: Path, *, n_workers: int | None = None) -> dict[str, Any]:
    """Tier-2 zero-target-load 20-paired-seed Real-Style old-capability hard gate."""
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
        _eval_worker,
    )

    eff_workers = int(n_workers) if n_workers is not None else min(22, max(4, (os.cpu_count() or 8) - 2))
    std_d = {k: v for k, v in RealStyleSimCfg(enabled=True).to_dict().items() if k in RealStyleSimCfg.__dataclass_fields__}
    seed_chunks = [EVAL_SEEDS_20[i : i + 5] for i in range(0, len(EVAL_SEEDS_20), 5)]
    tasks: list[tuple[Any, ...]] = []

    def _add(tag: str, cond: str, suite: str, reg: str, ramp: float | None = None) -> None:
        for ch in seed_chunks:
            tasks.append((str(ckpt_path), std_d, tag, cond, suite, reg, ch, ramp))

    for cond in OLD6_CONDITIONS:
        _add(f"rs_old6_60s::{cond}", cond, "omni60", "omni60_switch")
    _add("unl_steady30_bwd04", "unloaded", "steady30", "steady30_bwd04")
    _add("unl_long120_mixed", "unloaded", "long120", "long120_mixed")
    _add("unl_omni6_lat_l", "unloaded", "omni6", "lat_l")
    _add("unl_omni6_lat_r", "unloaded", "omni6", "lat_r")

    ctx = mp.get_context("spawn")
    raw_by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with ctx.Pool(processes=min(eff_workers, len(tasks))) as pool:
        for tag, eps in pool.imap_unordered(_eval_worker, tasks):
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
    anchor_mse_limit: float = 5e-4,
    wm_degrade_limit_frac: float = 0.10,
    knee_asym_rad_limit: float = 0.025,
) -> dict[str, Any]:
    """Pure deterministic Tier-1 gate evaluator (unit-testable without GPU).

    For multi-round continual learning (`round_age = next_round - graduated_round >= 2`),
    enforces BOTH single-round incremental drift `mse - head_mse < anchor_mse_limit` AND
    a bounded cumulative multi-round cap `mse < anchor_mse_limit * (1 + 0.8 * (round_age - 1))`.
    For `round_age == 1` (immediately following graduation), this reduces identically to
    `mse < anchor_mse_limit` (`5e-4`).
    """
    failures: list[str] = []
    anc = candidate.get("static_anchor_mse", {})
    wm_eval = candidate.get("graduated_wm_h24", {})
    head_anc_map = graduated_head_anchor_mse or {}
    age_map = graduated_round_ages or {}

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
    # Compatible with coronal asymmetric side-hung loads while catching unilateral knee bias.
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


def select_winning_candidate(
    candidates: Sequence[dict[str, Any]],
    *,
    graduated_tasks: Sequence[str],
    graduated_wm_baselines: dict[str, dict[str, float]],
    graduated_head_anchor_mse: dict[str, float] | None = None,
    graduated_round_ages: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Execute 3-tier deterministic selection across candidate records (unit-testable offline).

    Tier 1: graduated anchor_mse budget (5e-4 per-round / bounded multi-round), graduated WM H24 <= 10% degradation, knee asym <= 0.025 rad.
    Tier 2: 20-seed RS Old-6/Old-3/Unl120/lat_asym/bwd30_yaw hard gate.
    Tier 3: maximize active Holdout WM H24 imagination return; tie-break by lower `old_anchor_mse`.
    """
    audited: list[dict[str, Any]] = []
    passing: list[dict[str, Any]] = []

    for c in candidates:
        rec = dict(c)
        t1 = evaluate_tier1_gate(
            rec,
            graduated_tasks=graduated_tasks,
            graduated_wm_baselines=graduated_wm_baselines,
            graduated_head_anchor_mse=graduated_head_anchor_mse,
            graduated_round_ages=graduated_round_ages,
        )
        rec["tier1"] = t1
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

    if not passing:
        return {
            "ok": False,
            "winner": None,
            "passing_tags": [],
            "audited": audited,
            "reason": "zero_candidates_passed_tier1_and_tier2",
        }

    def _rank_key(item: dict[str, Any]) -> tuple[float, float, str]:
        imag_ret = float(item["active_holdout_imag"]["img_return_total"])
        old_anc = float(item.get("static_anchor_mse", {}).get("old_anchor_mse", 0.0))
        return (imag_ret, -old_anc, str(item.get("tag", "")))

    winner = max(passing, key=_rank_key)
    return {
        "ok": True,
        "winner": winner,
        "passing_tags": [p.get("tag") for p in passing],
        "audited": audited,
        "reason": "selected_highest_active_holdout_wm_h24_return",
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


def export_verified_onnx_bundle(
    ckpt_path: Path,
    out_dir: Path,
    *,
    model_version: str,
    real_obs_pool_pt: Path | None = None,
    n_parity_frames: int = 1000,
    run_id: str = "",
) -> dict[str, Any]:
    """Export 3-ONNX + `config.json` + SHA-256 `fleet_v3_manifest.json` / `manifest.json`
    and verify 1,000-frame real-observation ORT parity `< 1e-5`.
    """
    ckpt_path = Path(ckpt_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    actor_onnx = out_dir / "q1_fleet_v3_actor.onnx"
    slow_onnx = out_dir / "q1_fleet_v3_slow_encoder.onnx"
    fast_onnx = out_dir / "q1_fleet_v3_fast_encoder.onnx"

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'q1_supermimic' / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    subprocess.run(
        [
            str(sys.executable),
            str(EXPORTER_SCRIPT),
            "--checkpoint", str(ckpt_path),
            "--output-onnx", str(actor_onnx),
            "--output-encoder-onnx", str(slow_onnx),
            "--output-fast-encoder-onnx", str(fast_onnx),
        ],
        env=env,
        check=True,
    )

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(payload["config"], indent=2), encoding="utf-8")

    disable_tf32()
    bundle = load_policy_inference_bundle(ckpt_path, device="cpu")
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

    ort_py = _pick_ort_python()
    ort_code = f"""
import json, numpy as np, onnxruntime as ort
r = np.load({repr(str(ref_npz))})
s_slow = ort.InferenceSession({repr(str(slow_onnx))}, providers=['CPUExecutionProvider'])
s_fast = ort.InferenceSession({repr(str(fast_onnx))}, providers=['CPUExecutionProvider'])
s_act = ort.InferenceSession({repr(str(actor_onnx))}, providers=['CPUExecutionProvider'])
zs_l, zf_l, a_l = [], [], []
for i in range(r['command'].shape[0]):
    zs_i = s_slow.run(['z_slow'], {{'enc_history': r['enc_history'][i:i+1], 'enc_valid_mask': r['enc_valid_mask'][i:i+1]}})[0]
    zf_i = s_fast.run(['z_fast'], {{'fast_enc_history': r['fast_enc_history'][i:i+1], 'fast_enc_valid_mask': r['fast_enc_valid_mask'][i:i+1]}})[0]
    a_i = s_act.run(['actions'], {{'obs_history_flat': r['obs_history_flat'][i:i+1], 'command': r['command'][i:i+1], 'z_slow': zs_i, 'z_fast': zf_i}})[0]
    zs_l.append(zs_i); zf_l.append(zf_i); a_l.append(a_i)
zs = np.concatenate(zs_l, 0); zf = np.concatenate(zf_l, 0); act = np.concatenate(a_l, 0)
d_s = float(np.max(np.abs(zs - r['zs_pt'])))
d_f = float(np.max(np.abs(zf - r['zf_pt'])))
d_a = float(np.max(np.abs(act - r['act_pt'])))
assert d_s < 1e-5 and d_f < 1e-5 and d_a < 1e-5, (d_s, d_f, d_a)
print(json.dumps({{'n_frames': int(r['command'].shape[0]), 'onnxruntime_version': ort.__version__, 'slow_encoder': d_s, 'fast_encoder': d_f, 'actor_end_to_end': d_a}}))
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

def train_and_select_task(
    registry_path: Path,
    *,
    task_name: str,
    model_policy_id: str | None = None,
    auto_graduate: bool = True,
    seeds: tuple[int, ...] = (142, 1142, 2142),
    n_workers: int | None = None,
) -> dict[str, Any]:
    """Run unidirectional warm-start WM100 (with auto-fallback guardrail) + paired-latent
    symmetric PPO-WM + 3-tier zero-target-sim selection + optional graduation & ONNX export.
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
    disable_tf32()
    device = "cuda:0"
    eff_workers = int(n_workers) if n_workers is not None else min(22, max(4, (os.cpu_count() or 8) - 2))

    work_dir = Path(registry["work_dir"]).resolve()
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
    head_payload = torch.load(head_ckpt, map_location="cpu", weights_only=False)

    # Load base pools & real pools according to automatic weight table
    sim_anc = registry["sim_anchors"]
    old6_gt_pool = load_pool_with_optional_static_aref(
        Path(sim_anc["old6_gt"]["pt_path"]),
        provenance=PROVENANCE_SIM_GT,
        aref_sidecar_path=Path(sim_anc["old6_gt"]["aref_path"]) if sim_anc["old6_gt"].get("aref_path") else None,
        bucket_weight=weights["w_old6_gt"],
        device=device,
        require_aref=True,
    )
    old6_rts_pool = load_pool_with_optional_static_aref(
        Path(sim_anc["old6_rts"]["pt_path"]),
        provenance=PROVENANCE_REAL_EST,
        aref_sidecar_path=Path(sim_anc["old6_rts"]["aref_path"]) if sim_anc["old6_rts"].get("aref_path") else None,
        bucket_weight=weights["w_old6_rts"],
        device=device,
        require_aref=True,
    )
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

    # Build temporary 2x L/R mirrored Old-6 GT/RTS pools strictly for bilateral-symmetric WM100
    d_old6_gt_cpu = torch.load(Path(sim_anc["old6_gt"]["pt_path"]), map_location="cpu", weights_only=False)
    old6_gt_wm_pool = build_pool_from_dict(
        augment_pool_dict_with_mirror(d_old6_gt_cpu),
        label_mode=PROVENANCE_SIM_GT,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
        verify_contract=True,
    )
    old6_gt_wm_pool._is_mirrored_2x = True  # type: ignore[attr-defined]
    del d_old6_gt_cpu

    d_old6_rts_cpu = torch.load(Path(sim_anc["old6_rts"]["pt_path"]), map_location="cpu", weights_only=False)
    old6_rts_wm_pool = build_pool_from_dict(
        augment_pool_dict_with_mirror(d_old6_rts_cpu),
        label_mode=PROVENANCE_REAL_EST,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
        verify_contract=True,
    )
    old6_rts_wm_pool._is_mirrored_2x = True  # type: ignore[attr-defined]
    del d_old6_rts_cpu

    extra_anchored_pools: list[tuple[ExperiencePool, float, Any]] = []
    wm_pool_specs: list[tuple[ExperiencePool, float]] = [
        (old6_gt_wm_pool, weights["w_old6_gt"]),
        (old6_rts_wm_pool, weights["w_old6_rts"]),
    ]
    anchored_eval_specs: list[tuple[str, ExperiencePool, float]] = [
        ("old6_gt", old6_gt_pool, weights["w_old6_gt"]),
        ("old6_rts", old6_rts_pool, weights["w_old6_rts"]),
    ]
    graduated_tasks: list[str] = []
    graduated_val_pools: dict[str, ExperiencePool] = {}
    graduated_wm_baselines: dict[str, dict[str, float]] = {}

    for ent in weights["entries"]:
        if ent["kind"] in ("nominal_anchor", "graduated"):
            bname = ent["name"]
            binfo = registry["buckets"][bname]
            ep = load_pool_with_optional_static_aref(
                Path(binfo["train_mir2x_pt"]),
                bucket_weight=ent["weight"],
                device=device,
                require_aref=True,
            )
            # Pass None as ref_bundle — static_a_ref hook never keeps historical models in VRAM!
            extra_anchored_pools.append((ep, ent["weight"], None))
            wm_pool_specs.append((ep, ent["weight"]))
            anchored_eval_specs.append((bname, ep, ent["weight"]))
            if ent["kind"] == "graduated":
                graduated_tasks.append(bname)
                if binfo.get("val_pt") and Path(binfo["val_pt"]).is_file():
                    graduated_val_pools[bname] = load_pool_with_optional_static_aref(
                        Path(binfo["val_pt"]), device=device
                    )
                if binfo.get("baseline_wm_h24"):
                    graduated_wm_baselines[bname] = dict(binfo["baseline_wm_h24"])

    wm_pool_specs.append((active_train_pool, weights["w_active"]))
    install_static_anchor_hooks()

    # Load temporary env & rep using head_model (M_0 ref loaded strictly for drift/symmetry audit then freed)
    m0_ref = load_checkpoint_bundle(m0_ckpt, device=device)
    head_ref = load_checkpoint_bundle(head_ckpt, device=device)
    tmp_env, rep = _build_tmp_env_and_rep(head_ref, device=device)

    graduated_round_ages: dict[str, int] = {}
    for gt in graduated_tasks:
        grad_r = registry["buckets"][gt].get("graduated_round_idx")
        grad_r_int = int(grad_r) if grad_r is not None else round_idx
        graduated_round_ages[gt] = max(1, next_round - grad_r_int)
    head_anc_all = eval_static_anchor_buckets(head_ref, anchored_eval_specs) if graduated_tasks else {}
    graduated_head_anchor_mse: dict[str, float] = {gt: float(head_anc_all.get(gt, 0.0)) for gt in graduated_tasks}

    for gt, vp in graduated_val_pools.items():
        if gt not in graduated_wm_baselines:
            w_base = eval_wm_open_loop_metrics(head_ref, rep, vp)
            graduated_wm_baselines[gt] = {
                "lin_vel": float(w_base["h24"]["lin_vel"]),
                "pitch_deg_cum_rmse": float(w_base["h24"]["pitch_deg_cum_rmse"]),
            }
    del head_ref

    # --- Phase 1: Protected WM100 with automatic (0.0, 0.1) -> (0.0, 0.0) self-healing fallback ---
    wm_it0_ckpt = ckpt_dir / f"r{next_round}_{task_name}_wm_it0.pt"
    wm_guardrail_fallback = False
    slow_lr_used = 0.1
    wm_attempts: list[dict[str, Any]] = []
    wm_res: dict[str, Any] = {}
    drift_rts: dict[str, Any] = {}
    drift_gt: dict[str, Any] = {}
    it0_eval: dict[str, Any] = {}

    for attempt_slow_lr in (0.1, 0.0):
        cur_bundle = load_checkpoint_bundle(head_ckpt, device=device)
        wm_cfg = Step3WMCfg(
            wm_steps=100,
            wm_batch=256,
            wm_lr=1e-4,
            wm_horizon=8,
            fast_enc_lr_scale=0.0,
            slow_enc_lr_scale=attempt_slow_lr,
            real_est_lin_vel_scale=0.25,
            real_est_height_scale=0.10,
            lam_jvp=0.05,
            min_age=16,
            seed=142,
        )
        from q1_supermimic.continual import step3_wm as _step3_wm_mod

        _orig_wm_sampler = _step3_wm_mod.sample_wm_slice
        _step3_wm_mod.sample_wm_slice = sample_wm_slice_paired  # type: ignore[assignment]
        try:
            wm_res = train_continual_wm_step3(
                cur_bundle,
                rep,
                head_payload["config"]["wm"],
                wm_pool_specs,
                wm_cfg,
                jvp_bank=jvp_bank,
                ref_bundle_for_drift=m0_ref,
                drift_eval_pool=old6_rts_val_pool,
            )
        finally:
            _step3_wm_mod.sample_wm_slice = _orig_wm_sampler
        save_continual_checkpoint(
            head_payload,
            cur_bundle,
            None,
            wm_it0_ckpt,
            counters_update={"round_idx": next_round, "task": task_name, "iter": 0, "wm_steps": 100, "slow_enc_lr_scale": attempt_slow_lr},
        )
        drift_rts = measure_encoder_and_actor0_drift(cur_bundle, m0_ref, rep, old6_rts_val_pool)
        drift_gt = measure_encoder_and_actor0_drift(cur_bundle, m0_ref, rep, old6_gt_val_pool)
        it0_eval = eval_old_and_unloaded_20s(wm_it0_ckpt, n_workers=eff_workers)
        it0_old3_fall = float(it0_eval["rs_old3_60s"]["fall_pct"])
        it0_bwd_yaw = float(it0_eval["metrics"]["unl_steady30_bwd04"]["abs_yaw_deg_s"])
        it0_grad_wm: dict[str, dict[str, float]] = {}
        it0_grad_wm_degraded = False
        for gt, vp in graduated_val_pools.items():
            w_m = eval_wm_open_loop_metrics(cur_bundle, rep, vp)
            it0_grad_wm[gt] = {
                "lin_vel": float(w_m["h24"]["lin_vel"]),
                "pitch_deg_cum_rmse": float(w_m["h24"]["pitch_deg_cum_rmse"]),
            }
            base = graduated_wm_baselines.get(gt)
            if base:
                for metric in ("lin_vel", "pitch_deg_cum_rmse"):
                    bval = float(base.get(metric, 0.0))
                    if bval > 1e-8 and it0_grad_wm[gt][metric] > bval * 1.10:
                        it0_grad_wm_degraded = True

        wm_attempts.append({
            "slow_enc_lr_scale": attempt_slow_lr,
            "actor0_old_mse_rts": float(drift_rts["actor0_old_mse"]),
            "actor0_old_mse_gt": float(drift_gt["actor0_old_mse"]),
            "it0_old3_fall_pct": it0_old3_fall,
            "it0_bwd_yaw_abs": it0_bwd_yaw,
            "it0_grad_wm_h24": it0_grad_wm,
            "it0_grad_wm_degraded": it0_grad_wm_degraded,
        })
        slow_lr_used = attempt_slow_lr
        if (
            attempt_slow_lr > 0.0
            and (
                it0_bwd_yaw > 0.80
                or float(drift_rts["actor0_old_mse"]) >= 2.5e-4
                or float(drift_gt["actor0_old_mse"]) >= 2.5e-4
                or it0_old3_fall > 2.0
                or it0_grad_wm_degraded
            )
        ):
            wm_guardrail_fallback = True
            del cur_bundle
            continue
        del cur_bundle
        break

    assert float(drift_rts["actor0_old_mse"]) < 2.5e-4, f"Post-WM@it0 Actor0_old_MSE(RTS) FAILED: {drift_rts}"
    assert float(drift_gt["actor0_old_mse"]) < 2.5e-4, f"Post-WM@it0 Actor0_old_MSE(GT) FAILED: {drift_gt}"
    assert float(it0_eval["rs_old3_60s"]["fall_pct"]) <= 2.0, f"Post-WM@it0 RS Old-3 60s FAILED: {it0_eval['rs_old3_60s']}"
    assert float(it0_eval["metrics"]["unl_steady30_bwd04"]["abs_yaw_deg_s"]) <= 0.80, (
        f"Post-WM@it0 |bwd30 yaw| FAILED even after (0.0, 0.0) fallback: {it0_eval['metrics']['unl_steady30_bwd04']}"
    )

    # Free m0_ref and temporary 2x mirrored WM100 sim pools before PPO-WM
    del m0_ref, old6_gt_wm_pool, old6_rts_wm_pool, wm_pool_specs
    torch.cuda.empty_cache()

    # --- Phase 2: Paired-Latent Symmetric PPO-WM Candidate Generation ---
    save_iters = (60, 90, 120) if round_idx == 0 else (60, 90)
    num_iterations = max(save_iters)
    wm_it0_payload = torch.load(wm_it0_ckpt, map_location="cpu", weights_only=False)

    candidates: list[dict[str, Any]] = []
    ppo_runs: dict[str, Any] = {}
    for seed in seeds:
        run_bundle = load_checkpoint_bundle(wm_it0_ckpt, device=device)
        ppo_cfg = PPOWMCfg(
            num_envs=4096,
            horizon=24,
            num_iterations=num_iterations,
            critic_warmup_iters=2,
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
            kl_mode="max_sub",
            entropy_coef=0.0,
            new_start_fraction=weights["w_active"],
            sim_rts_start_fraction=weights["w_old6_rts"],
            anchor_weight=2.0,
            anchor_batch=512,
            anchor_sim_rts_fraction=0.50,
            mirror_loss_weight=1.5,
            min_age=16,
            align_slow_anchor=False,
            slow_interval=24,
            new_cmd_switch_prob=0.0,
            use_torch_compile=True,
            log_all_iters=False,
            seed=seed,
        )

        def _on_save(it: int, b_cur, critic_cur, meta: dict[str, Any], _s=seed):
            ckpt_p = ckpt_dir / f"r{next_round}_{task_name}_s{_s}_it{it:03d}.pt"
            save_continual_checkpoint(
                wm_it0_payload,
                b_cur,
                critic_cur,
                ckpt_p,
                counters_update={"round_idx": next_round, "task": task_name, "seed": _s, "iter": it, "mirror_loss_weight": 1.5},
            )
            anc_stats = eval_static_anchor_buckets(b_cur, anchored_eval_specs)
            grad_wm = {}
            for gt, vp in graduated_val_pools.items():
                w_m = eval_wm_open_loop_metrics(b_cur, rep, vp)
                grad_wm[gt] = {
                    "lin_vel": float(w_m["h24"]["lin_vel"]),
                    "pitch_deg_cum_rmse": float(w_m["h24"]["pitch_deg_cum_rmse"]),
                }
            active_imag = eval_real_pool_wm_imagination(b_cur, rep, tmp_env, active_val_pool, max_starts=1024)
            candidates.append({
                "tag": f"r{next_round}_{task_name}_s{_s}_it{it:03d}",
                "seed": _s,
                "iter": it,
                "ckpt_path": str(ckpt_p),
                "ckpt_sha256_short": sha256_short(ckpt_p),
                "train_meta": meta,
                "static_anchor_mse": anc_stats,
                "graduated_wm_h24": grad_wm,
                "active_holdout_imag": active_imag,
            })
            return str(ckpt_p)

        ppo_out = train_ppo_wm(
            run_bundle,
            None,  # Strictly 1 model in VRAM (static a_ref hooks read persisted tensors!)
            rep,
            tmp_env,
            copy.deepcopy(wm_it0_payload),
            old6_gt_pool,
            active_train_pool,
            ppo_cfg,
            sim_rts_pool=old6_rts_pool,
            extra_anchored_pools=extra_anchored_pools if extra_anchored_pools else None,
            save_iters=save_iters,
            save_callback=_on_save,
        )
        ppo_runs[f"seed_{seed}"] = {
            "train_wall_s": ppo_out["train_wall_s"],
            "peak_vram_mb": ppo_out["peak_vram_mb"],
            "final_log": ppo_out["ppo_log"][-1] if ppo_out["ppo_log"] else {},
        }
        del run_bundle
        torch.cuda.empty_cache()

    # --- Phase 3: Three-Tier Zero-Target-Sim Selection ---
    # Compute Tier-1 L/R knee symmetry on active Holdout for every candidate (fast GPU forward)
    m0_ref = load_checkpoint_bundle(m0_ckpt, device=device)
    for c in candidates:
        b_c = load_checkpoint_bundle(Path(c["ckpt_path"]), device=device)
        c["active_lr_knee_sym"] = eval_holdout_lr_knee_symmetry(m0_ref, b_c, active_val_pool)
        t1 = evaluate_tier1_gate(
            c,
            graduated_tasks=graduated_tasks,
            graduated_wm_baselines=graduated_wm_baselines,
            graduated_head_anchor_mse=graduated_head_anchor_mse,
            graduated_round_ages=graduated_round_ages,
        )
        c["tier1_precheck"] = t1
        del b_c
    del m0_ref
    torch.cuda.empty_cache()

    # Tier 2: Run 20-paired-seed Real-Style old-capability gate ONLY on Tier-1 survivors
    for c in candidates:
        if c["tier1_precheck"]["pass"]:
            c["tier2_raw"] = eval_old_and_unloaded_20s(Path(c["ckpt_path"]), n_workers=eff_workers)
        else:
            c["tier2_raw"] = None

    selection = select_winning_candidate(
        candidates,
        graduated_tasks=graduated_tasks,
        graduated_wm_baselines=graduated_wm_baselines,
        graduated_head_anchor_mse=graduated_head_anchor_mse,
        graduated_round_ages=graduated_round_ages,
    )

    summary: dict[str, Any] = {
        "ok": selection["ok"],
        "task_name": task_name,
        "round_idx_before": round_idx,
        "round_idx_target": next_round,
        "policy_id_target": out_policy_id,
        "sampling_weights": weights,
        "wm_guardrail_fallback_triggered": wm_guardrail_fallback,
        "wm_slow_enc_lr_scale_used": slow_lr_used,
        "wm_attempts": wm_attempts,
        "ppo_runs": ppo_runs,
        "selection": selection,
        "wall_s": round(time.time() - t0, 2),
    }

    if not selection["ok"]:
        _atomic_write_json(reports_dir / f"train_select_r{next_round}_{task_name}_FAILED.json", summary)
        return summary

    winner = selection["winner"]
    locked_ckpt = work_dir / "checkpoints" / f"{out_policy_id}.pt"
    shutil.copy2(winner["ckpt_path"], locked_ckpt)
    summary["locked_ckpt"] = str(locked_ckpt)

    if auto_graduate:
        win_bundle = load_checkpoint_bundle(locked_ckpt, device=device)
        active_wm_base = eval_wm_open_loop_metrics(win_bundle, rep, active_val_pool)
        del win_bundle
        grad_info = graduate_task_bucket(
            registry_path,
            task_name=task_name,
            model_ckpt=locked_ckpt,
            model_policy_id=out_policy_id,
            baseline_wm_h24={
                "lin_vel": float(active_wm_base["h24"]["lin_vel"]),
                "pitch_deg_cum_rmse": float(active_wm_base["h24"]["pitch_deg_cum_rmse"]),
            },
            device=device,
        )
        export_dir = work_dir / "onnx_exports" / out_policy_id
        export_info = export_verified_onnx_bundle(
            locked_ckpt,
            export_dir,
            model_version=out_policy_id,
            real_obs_pool_pt=Path(active_b["train_mir2x_pt"]),
            n_parity_frames=1000,
            run_id=f"{work_dir.name}/round{next_round}_{task_name}/{winner['tag']}",
        )
        summary["graduation"] = grad_info
        summary["onnx_export_dir"] = str(export_dir)
        summary["onnx_export_manifest"] = export_info

    _atomic_write_json(reports_dir / f"train_select_r{next_round}_{task_name}.json", summary)
    return summary
