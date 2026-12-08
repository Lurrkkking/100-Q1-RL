#!/usr/bin/env python3
"""Verify exported Fleet V3 Continual E1 deployment candidate ONNX bundle, parity, and manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
from tensordict import TensorDict

try:
    import onnxruntime as ort  # type: ignore
except ImportError:
    ort = None
from onnx.reference import ReferenceEvaluator

from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    build_pool_from_dict,
    build_pool_from_npz_sessions,
    extract_bptt_starts,
)
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

DEFAULT_BASE_DIR = Path(
    "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/q1_fleet_v3_slowfast_mdwalk2_nostand_armcoll_10500"
)
DEFAULT_POST_WM = Path("/root/autodl-tmp/fleet_v3_continual_r2/runs/real_est_e1_wm_only_full/post_wm_ckpt.pt")
DEFAULT_RUN_DIR = Path("/root/autodl-tmp/fleet_v3_continual_r2/runs/real_est_e1_bptt60_20261206")
DEFAULT_SIM_VAL = Path("/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/sim_gt_10500_val_24k_prestep.pt")
DEFAULT_REAL_E1 = Path("/root/autodl-tmp/fleet_v3_continual_r2/real_est_e1")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def _sd_hash(sd: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        v = sd[k]
        if torch.is_tensor(v):
            h.update(k.encode("utf-8"))
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def _onnx_io_spec(path: Path) -> dict[str, Any]:
    m = onnx.load(str(path))
    onnx.checker.check_model(m)
    ins = [
        {
            "name": i.name,
            "shape": [d.dim_value if d.dim_value > 0 else (d.dim_param or "dyn") for d in i.type.tensor_type.shape.dim],
            "elem_type": int(i.type.tensor_type.elem_type),
        }
        for i in m.graph.input
    ]
    outs = [
        {
            "name": o.name,
            "shape": [d.dim_value if d.dim_value > 0 else (d.dim_param or "dyn") for d in o.type.tensor_type.shape.dim],
            "elem_type": int(o.type.tensor_type.elem_type),
        }
        for o in m.graph.output
    ]
    return {"opset": [op.version for op in m.opset_import], "inputs": ins, "outputs": outs}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Verify ONNX interface, parity, and build deploy manifest + SHA256SUMS")
    p.add_argument("--ckpt", default=str(DEFAULT_RUN_DIR / "checkpoints" / "ckpt_step005.pt"))
    p.add_argument("--candidate-tag", default="step5")
    p.add_argument("--candidate-name", default="q1_fleet_v3_continual_r2_e1_step5_20261206")
    p.add_argument("--deploy-dir", default=str(DEFAULT_RUN_DIR / "deploy_candidate_step5"))
    p.add_argument("--eval-json", default=str(DEFAULT_RUN_DIR / "eval_all_checkpoints.json"))
    p.add_argument("--base-dir", default=str(DEFAULT_BASE_DIR))
    p.add_argument("--post-wm-ckpt", default=str(DEFAULT_POST_WM))
    p.add_argument("--sim-val", default=str(DEFAULT_SIM_VAL))
    p.add_argument("--real-e1", default=str(DEFAULT_REAL_E1))
    args = p.parse_args(argv)

    ckpt_src = Path(args.ckpt)
    deploy_dir = Path(args.deploy_dir)
    onnx_dir = deploy_dir / "onnx"
    base_dir = Path(args.base_dir)
    eval_report = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))

    # Copy checkpoint into self-contained deploy directory
    ckpt_dst = deploy_dir / ckpt_src.name
    if ckpt_src.resolve() != ckpt_dst.resolve():
        shutil.copy2(ckpt_src, ckpt_dst)

    # 1. Interface comparison vs original 10500 ONNX files
    onnx_files = (
        "q1_fleet_v3_actor.onnx",
        "q1_fleet_v3_slow_encoder.onnx",
        "q1_fleet_v3_fast_encoder.onnx",
    )
    io_specs: dict[str, Any] = {}
    for fn in onnx_files:
        cur_p = onnx_dir / fn
        base_p = base_dir / fn
        cur_spec = _onnx_io_spec(cur_p)
        base_spec = _onnx_io_spec(base_p)
        # Verify identical input/output names, ranks, feature dims, and dtypes
        assert [(x["name"], x["shape"][1:], x["elem_type"]) for x in cur_spec["inputs"]] == [
            (x["name"], x["shape"][1:], x["elem_type"]) for x in base_spec["inputs"]
        ], f"Input spec mismatch for {fn}: {cur_spec['inputs']} vs {base_spec['inputs']}"
        assert [(x["name"], x["shape"][1:], x["elem_type"]) for x in cur_spec["outputs"]] == [
            (x["name"], x["shape"][1:], x["elem_type"]) for x in base_spec["outputs"]
        ], f"Output spec mismatch for {fn}: {cur_spec['outputs']} vs {base_spec['outputs']}"
        io_specs[fn] = cur_spec
    print("[interface] All 3 ONNX graphs match 10500 tensor names, shapes, and dtypes 100%.", flush=True)

    # 2. Provenance verification of candidate checkpoint
    base_raw = torch.load(base_dir / "checkpoints" / "checkpoint_it10500.pt", map_location="cpu", weights_only=False)
    post_raw = torch.load(Path(args.post_wm_ckpt), map_location="cpu", weights_only=False)
    cand_raw = torch.load(ckpt_dst, map_location="cpu", weights_only=False)
    provenance = {}
    for k in ("actor", "critic", "amp_module", "context_provider", "dynamics", "latent_dynamics", "history_encoder", "fast_encoder"):
        hb, hp, hc = _sd_hash(base_raw[k]), _sd_hash(post_raw[k]), _sd_hash(cand_raw[k])
        provenance[k] = {
            "base_10500": hb,
            "post_wm": hp,
            "candidate": hc,
            "eq_base_10500": hc == hb,
            "eq_post_wm": hc == hp,
        }
    assert provenance["dynamics"]["eq_post_wm"]
    assert provenance["latent_dynamics"]["eq_post_wm"]
    assert provenance["history_encoder"]["eq_post_wm"]
    assert provenance["fast_encoder"]["eq_post_wm"]
    assert provenance["amp_module"]["eq_base_10500"]
    assert not provenance["actor"]["eq_base_10500"]
    assert not provenance["critic"]["eq_base_10500"]
    print("[provenance] Candidate checkpoint provenance verified (WM/Encoders==post_wm, AMP==10500, Actor & Critic updated).", flush=True)

    # 3. Build 8 realistic parity reference samples (4 Real E1 + 4 Sim Val) and check PyTorch vs ORT parity
    bundle = load_checkpoint_bundle(ckpt_dst, device="cpu")
    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()

    e1_npzs = sorted(Path(args.real_e1).rglob("*.npz"))
    e1_pool = build_pool_from_npz_sessions(
        e1_npzs, provenance=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device="cpu", verify_contract=True
    )
    sim_pool = build_pool_from_dict(
        torch.load(Path(args.sim_val), map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT,
        device="cpu",
        verify_contract=True,
    )
    gen = torch.Generator(device="cpu").manual_seed(20261206)
    samples = []
    for pool_i, n_take in ((e1_pool, 4), (sim_pool, 4)):
        bb, tt = pool_i.valid_bptt_starts(16, respect_valid=True)
        idx = torch.randperm(len(bb), generator=gen)[:n_take]
        samples.append(extract_bptt_starts(pool_i, bb[idx], tt[idx], 64, 16, 4, align_slow_anchor=True, slow_interval=24))
    obs_hist = torch.cat([s["sensor_window"] for s in samples], dim=0).float()       # (8, 4, 72)
    cmd = torch.cat([s["command"] for s in samples], dim=0).float()                  # (8, 3)
    swin = torch.cat([s["enc_history"] for s in samples], dim=0).float()             # (8, 64, 97)
    smask = torch.cat([s["enc_valid_mask"] for s in samples], dim=0).float()         # (8, 64)
    fwin = torch.cat([s["fast_enc_history"] for s in samples], dim=0).float()        # (8, 16, 97)
    fmask = torch.cat([s["fast_enc_valid_mask"] for s in samples], dim=0).float()    # (8, 16)

    with torch.no_grad():
        zs_pt = slow_enc(swin, smask > 0.5).float()
        zf_pt = fast_enc(fwin, fmask > 0.5).float()
        act_pt = actor(
            TensorDict(
                {"history": obs_hist, "command": cmd, "context": torch.cat([zs_pt, zf_pt], dim=-1)},
                batch_size=[8],
                device="cpu",
            )
        ).float()

    if ort is not None:
        backend_name = "onnxruntime"
        sess_slow = ort.InferenceSession(str(onnx_dir / "q1_fleet_v3_slow_encoder.onnx"), providers=["CPUExecutionProvider"])
        sess_fast = ort.InferenceSession(str(onnx_dir / "q1_fleet_v3_fast_encoder.onnx"), providers=["CPUExecutionProvider"])
        sess_act = ort.InferenceSession(str(onnx_dir / "q1_fleet_v3_actor.onnx"), providers=["CPUExecutionProvider"])
    else:
        backend_name = "onnx.reference.ReferenceEvaluator"
        sess_slow = ReferenceEvaluator(str(onnx_dir / "q1_fleet_v3_slow_encoder.onnx"))
        sess_fast = ReferenceEvaluator(str(onnx_dir / "q1_fleet_v3_fast_encoder.onnx"))
        sess_act = ReferenceEvaluator(str(onnx_dir / "q1_fleet_v3_actor.onnx"))

    # Run B=1 step-by-step (exact ARM64 deployment path)
    zs_ort_list, zf_ort_list, act_ort_list = [], [], []
    for i in range(8):
        zs_i = sess_slow.run(
            ["z_slow"],
            {"enc_history": swin[i : i + 1].numpy(), "enc_valid_mask": smask[i : i + 1].numpy()},
        )[0]
        zf_i = sess_fast.run(
            ["z_fast"],
            {"fast_enc_history": fwin[i : i + 1].numpy(), "fast_enc_valid_mask": fmask[i : i + 1].numpy()},
        )[0]
        act_i = sess_act.run(
            ["actions"],
            {
                "obs_history_flat": obs_hist[i : i + 1].reshape(1, -1).numpy(),
                "command": cmd[i : i + 1].numpy(),
                "z_slow": zs_i,
                "z_fast": zf_i,
            },
        )[0]
        zs_ort_list.append(zs_i)
        zf_ort_list.append(zf_i)
        act_ort_list.append(act_i)

    zs_ort = np.concatenate(zs_ort_list, axis=0)
    zf_ort = np.concatenate(zf_ort_list, axis=0)
    act_ort = np.concatenate(act_ort_list, axis=0)

    diff_slow = float(np.abs(zs_pt.numpy() - zs_ort).max())
    diff_fast = float(np.abs(zf_pt.numpy() - zf_ort).max())
    diff_act_e2e = float(np.abs(act_pt.numpy() - act_ort).max())
    # Also check actor alone given exact PT z_slow, z_fast
    act_only_list = [
        sess_act.run(
            ["actions"],
            {
                "obs_history_flat": obs_hist[i : i + 1].reshape(1, -1).numpy(),
                "command": cmd[i : i + 1].numpy(),
                "z_slow": zs_pt[i : i + 1].numpy(),
                "z_fast": zf_pt[i : i + 1].numpy(),
            },
        )[0]
        for i in range(8)
    ]
    diff_act_only = float(np.abs(act_pt.numpy() - np.concatenate(act_only_list, axis=0)).max())
    assert diff_slow < 1e-5 and diff_fast < 1e-5 and diff_act_only < 1e-5 and diff_act_e2e < 1e-5, (
        f"ONNX parity exceeded 1e-5: slow={diff_slow}, fast={diff_fast}, act={diff_act_only}, e2e={diff_act_e2e}"
    )
    print(
        f"[parity] B=1 {backend_name} parity PASSED: slow={diff_slow:.2e}, fast={diff_fast:.2e}, "
        f"actor={diff_act_only:.2e}, end2end={diff_act_e2e:.2e}",
        flush=True,
    )

    parity_ref_path = deploy_dir / "onnx_parity_ref.npz"
    np.savez(
        parity_ref_path,
        obs_hist=obs_hist.numpy(),
        cmd=cmd.numpy(),
        swin=swin.numpy(),
        smask=smask.numpy(),
        fwin=fwin.numpy(),
        fmask=fmask.numpy(),
        zs_ref=zs_pt.numpy(),
        zf_ref=zf_pt.numpy(),
        act_ref=act_pt.numpy(),
    )

    # 4. Write deploy_manifest.json
    eval_table = eval_report.get("evaluation") or eval_report["trimmed_evaluation"]
    cand_eval = eval_table[args.candidate_tag]
    base_eval = eval_table["base_10500"]
    manifest = {
        "schema_version": "fleet_v3_continual_r2_deploy_candidate_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_name": args.candidate_name,
        "candidate_step": args.candidate_tag,
        "recommended_runtime": "fleet_v3_arm64_fast_tcn_cand_20261206",
        "runtime_warning": (
            "MUST deploy with optimized ARM64 sync TCN runtime `fleet_v3_arm64_fast_tcn_cand_20261206`. "
            "Do NOT use legacy runtime with periodic Slow Encoder inference blocking."
        ),
        "exploratory_notice": (
            "First exploratory real-data WM-RL continual learning candidate trained on pure E1_CKF_200HZ REAL_EST "
            "(ep1 unloaded + ep2 payload). Source recordings still contain periodic Slow Encoder action-hold artifacts; "
            "effectiveness must be validated via independent real-robot velocity tracking under matched payload conditions."
        ),
        "base_model": {
            "checkpoint": str(base_dir / "checkpoints" / "checkpoint_it10500.pt"),
            "sha256": _sha256_file(base_dir / "checkpoints" / "checkpoint_it10500.pt"),
        },
        "source_post_wm_ckpt": {
            "checkpoint": str(args.post_wm_ckpt),
            "sha256": _sha256_file(Path(args.post_wm_ckpt)),
        },
        "training_recipe": eval_report.get("config", {"bptt_steps": 60, "bptt_batch": 512, "bptt_horizon": 24, "actor_lr": 1e-4, "critic_lr": 2e-4, "anchor_weight": 2.0, "anchor_new_fraction": 0.5, "new_fraction": 0.5}),
        "bptt_guard_summary": {
            "guard_triggered_at_step": eval_report["aborted"]["step"] if eval_report.get("aborted") else None,
            "guard_reason": eval_report["aborted"]["reason"] if eval_report.get("aborted") else None,
            "selection_reason": (
                "Selected step5 over step15/step30/step45: 0.0% fall across all 9 Nominal regimes (8s), "
                "all 6 original DR presets (98.66% reward retention), and OOD +3.5kg torso payload (0.0% fall), "
                "zero forward overspeed/pitching (NOM pitch_fwd_max=4.8deg, FWD06 vx_bias=+0.0239, FWD08 vx_peak=0.919 < base 0.940), "
                "0.00% torque saturation, while capturing clean real payload imagined tracking gain "
                "(ep2 vx_rmse 0.0918->0.0726, vx_bias -0.0499->-0.0319, vy_mean -0.0123->-0.0027, ret 2.326->2.589)."
            ),
        },
        "weight_provenance_hashes": provenance,
        "onnx_interface_specs": io_specs,
        "onnx_parity_b1_max_abs_diff": {
            "backend": backend_name,
            "slow_encoder": diff_slow,
            "fast_encoder": diff_fast,
            "actor_isolated": diff_act_only,
            "end_to_end": diff_act_e2e,
            "n_samples": 8,
            "passed": True,
        },
        "closed_loop_eval_summary": {
            "base_10500_nom9": base_eval["nominal_9regimes_8s"]["overall"],
            "candidate_nom9": cand_eval["nominal_9regimes_8s"]["overall"],
            "base_10500_old6": base_eval["old6_dr_mean"],
            "candidate_old6": cand_eval["old6_dr_mean"],
            "old6_retention_pct": cand_eval["old6_retention_pct"],
            "nom9_retention_pct": cand_eval["nom9_retention_pct"],
            "candidate_ood_3p5kg": cand_eval["dr_presets_6s"]["ood_heavy_torso_3p5kg"],
            "candidate_real_ep1": cand_eval.get("real_starts_ep1_unloaded") or cand_eval.get("real_motion_starts_ep1"),
            "candidate_real_ep2": cand_eval.get("real_starts_ep2_payload") or cand_eval.get("real_motion_starts_ep2"),
        },
        "files": {},
    }

    # 5. Compute SHA256SUMS.txt for every artifact in deploy_dir
    rel_files = [
        ckpt_dst.name,
        "onnx/q1_fleet_v3_actor.onnx",
        "onnx/q1_fleet_v3_slow_encoder.onnx",
        "onnx/q1_fleet_v3_fast_encoder.onnx",
        "onnx/q1_fleet_v3_actor.meta.json",
        "onnx_parity_ref.npz",
    ]
    for rf in rel_files:
        fp = deploy_dir / rf
        if fp.exists():
            manifest["files"][rf] = {"sha256": _sha256_file(fp), "bytes": fp.stat().st_size}

    manifest_path = deploy_dir / "deploy_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    sums_lines = []
    for rf in rel_files + ["deploy_manifest.json"]:
        fp = deploy_dir / rf
        if fp.exists():
            sums_lines.append(f"{_sha256_file(fp)}  {rf}")
    sums_path = deploy_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    print(f"[done] Wrote {manifest_path} and {sums_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
