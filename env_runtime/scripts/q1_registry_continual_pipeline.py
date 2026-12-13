#!/usr/bin/env python3
"""AutoDL CLI for Registry-Driven Unidirectional Continual Learning & Zero-Target-Sim Selection (Module 2).

Subcommands:
  - init             : Initialize `continual_registry.json` (M_0 head_model, base 72k GT/RTS + JVP, policy lineage).
  - ingest_npz       : Bridge Ubuntu `auto-prepare-real` output dir (`train/`, `val/`) -> PRE_STEP `.pt` pools
                       with world-frame check, PyTorch E2E parity (<1e-4 / <1e-5), 2x mirror & LOSO Ridge gate.
                       Supports same-task DAgger append merging (auto-unanchoring graduated buckets).
  - show_weights     : Print deterministic zero-hand-tuning bucket sampling & anchor weights for a task.
  - graduate         : Graduate a task bucket with a checkpoint, persisting static `a_ref` inside its `.pt`.
  - train_and_select : Warm-start WM100 (auto-fallback guardrail) + 3-seed paired-latent symmetric PPO-WM
                       + 3-tier zero-target-sim selection + optional graduation & verified 3-ONNX export.
                       Gracefully exits with code 3 when running in CPU-only (no-GPU) mode.
  - export_onnx      : Standalone verified 3-ONNX + config.json + SHA-256 manifest.json export (1,000 real frames).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "q1_supermimic" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from q1_supermimic.continual.registry_pipeline import (  # noqa: E402
    DEFAULT_JVP_BANK_PT,
    DEFAULT_M0_CKPT,
    DEFAULT_M0_POLICY_ID,
    DEFAULT_OLD6_GT_PT,
    DEFAULT_OLD6_GT_VAL_PT,
    DEFAULT_OLD6_RTS_PT,
    DEFAULT_OLD6_RTS_VAL_PT,
    GPU_REQUIRED_EXIT_CODE,
    GPURequiredError,
    compute_sampling_weights,
    discard_task_bucket,
    export_verified_onnx_bundle,
    graduate_task_bucket,
    ingest_and_train_task,
    ingest_npz_task,
    init_registry,
    load_registry,
    seed_continual_workspace_from_registry,
    train_and_select_task,
)


def _parse_kv_pairs(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not items:
        return out
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Expected KEY=VALUE format, got {raw!r}")
        k, v = raw.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def cmd_init(args: argparse.Namespace) -> int:
    reg = init_registry(
        work_dir=Path(args.work_dir),
        m0_ckpt=Path(args.m0_ckpt),
        m0_policy_id=args.m0_policy_id,
        old6_gt_pt=Path(args.old6_gt_pt),
        old6_rts_pt=Path(args.old6_rts_pt),
        old6_gt_val_pt=Path(args.old6_gt_val_pt),
        old6_rts_val_pt=Path(args.old6_rts_val_pt),
        jvp_bank_pt=Path(args.jvp_bank_pt),
        existing_old6_gt_aref=Path(args.existing_old6_gt_aref) if args.existing_old6_gt_aref else None,
        existing_old6_rts_aref=Path(args.existing_old6_rts_aref) if args.existing_old6_rts_aref else None,
        extra_policy_lineage=_parse_kv_pairs(args.register_policy),
        compute_sim_aref=not bool(args.skip_sim_aref),
        mode=args.mode,
        shared_cache_dir=Path(args.shared_cache_dir) if args.shared_cache_dir else None,
        device=args.device,
    )
    print(json.dumps({
        "ok": True,
        "mode": reg.get("mode", "bucketed"),
        "registry_path": str(Path(args.work_dir).resolve() / "continual_registry.json"),
        "round_idx": reg["round_idx"],
        "head_model": reg["head_model"],
        "policy_lineage": reg["policy_lineage"],
        "sim_anchors": {
            "old6_gt_aref": reg["sim_anchors"]["old6_gt"]["aref_path"],
            "old6_rts_aref": reg["sim_anchors"]["old6_rts"]["aref_path"],
            "old6_gt_mir2x": reg["sim_anchors"]["old6_gt"].get("mir2x_pt_path"),
            "old6_rts_mir2x": reg["sim_anchors"]["old6_rts"].get("mir2x_pt_path"),
        },
    }, indent=2, ensure_ascii=False))
    return 0


def cmd_ingest_npz(args: argparse.Namespace) -> int:
    rep = ingest_npz_task(
        registry_path=Path(args.registry),
        task_name=args.task_name,
        npz_dir=Path(args.npz_dir),
        role=args.role,
        register_policies=_parse_kv_pairs(args.register_policy),
        onnx_policy_dirs=_parse_kv_pairs(args.onnx_policy_dir),
        device=args.device,
        shuf_drop_min=float(args.shuf_drop_min),
    )
    print(json.dumps({
        "ok": rep["ok"],
        "task_name": rep["task_name"],
        "role": rep["role"],
        "is_dagger_append": rep["is_dagger_append"],
        "unanchored_from_graduated": rep["unanchored_from_graduated"],
        "pytorch_parity_max_abs": rep["pytorch_parity_max_abs"],
        "pytorch_parity_mean_abs": rep["pytorch_parity_mean_abs"],
        "zero_leak_pass": rep["seam_audit_mir2x"]["zero_leak_pass"],
        "dv_shuf_drop": rep["identifiability_loso"]["dv_shuf_drop"],
        "n_train_sessions": rep["bucket"]["n_train_sessions"],
        "n_val_sessions": rep["bucket"]["n_val_sessions"],
        "n_train_valid_ticks_mir2x": rep["bucket"]["n_train_valid_ticks_mir2x"],
        "static_aref_embedded": rep["bucket"]["static_aref_embedded"],
        "sampling_weights_preview": rep["sampling_weights_preview"],
    }, indent=2, ensure_ascii=False))
    return 0


def cmd_show_weights(args: argparse.Namespace) -> int:
    reg = load_registry(Path(args.registry))
    w = compute_sampling_weights(reg, args.task_name)
    print(json.dumps(w, indent=2, ensure_ascii=False))
    return 0


def cmd_graduate(args: argparse.Namespace) -> int:
    res = graduate_task_bucket(
        registry_path=Path(args.registry),
        task_name=args.task_name,
        model_ckpt=Path(args.model_ckpt),
        model_policy_id=args.model_policy_id,
        device=args.device,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_discard(args: argparse.Namespace) -> int:
    res = discard_task_bucket(
        registry_path=Path(args.registry),
        task_name=args.task_name,
        model_policy_id=args.model_policy_id,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("ok") else 1


def cmd_seed_workspace(args: argparse.Namespace) -> int:
    res = seed_continual_workspace_from_registry(
        target_work_dir=Path(args.target_work_dir),
        source_registry_path=Path(args.source_registry),
        mode=args.mode,
        target_head_ckpt=Path(args.head_ckpt) if args.head_ckpt else None,
        target_head_policy_id=args.head_policy_id,
        recompute_aref_with_head=not bool(args.keep_source_aref),
        shared_cache_dir=Path(args.shared_cache_dir) if args.shared_cache_dir else None,
        device=args.device,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_train_and_select(args: argparse.Namespace) -> int:
    try:
        res = train_and_select_task(
            registry_path=Path(args.registry),
            task_name=args.task_name,
            model_policy_id=args.model_policy_id,
            auto_graduate=bool(args.auto_graduate),
            seeds=tuple(int(s) for s in args.seeds),
            n_workers=args.workers,
        )
    except GPURequiredError as exc:
        print(json.dumps({
            "ok": False,
            "status": "gpu_required_not_available",
            "task_name": args.task_name,
            "message": str(exc),
        }, indent=2, ensure_ascii=False))
        return GPU_REQUIRED_EXIT_CODE

    print(json.dumps({
        "ok": res["ok"],
        "mode": res.get("mode", "bucketed"),
        "task_name": res["task_name"],
        "round_idx_target": res["round_idx_target"],
        "policy_id_target": res["policy_id_target"],
        "wm_guardrail_fallback_triggered": res["wm_guardrail_fallback_triggered"],
        "wm_slow_enc_lr_scale_used": res["wm_slow_enc_lr_scale_used"],
        "it0_sim_skipped": res.get("it0_sim_skipped", False),
        "lazy_tier2_eval_count": res["selection"].get("lazy_tier2_eval_count"),
        "passing_tags": res["selection"]["passing_tags"],
        "winner_tag": res["selection"]["winner"]["tag"] if res["selection"]["winner"] else None,
        "locked_ckpt": res.get("locked_ckpt"),
        "onnx_export_dir": res.get("onnx_export_dir"),
        "self_calibrated_coverage": res.get("self_calibrated_coverage", {}),
        "zero_mujoco_warp_verified": res.get("zero_mujoco_warp_verified"),
        "phase_timings_s": res.get("phase_timings_s", {}),
        "wall_s": res["wall_s"],
    }, indent=2, ensure_ascii=False))
    return 0 if res["ok"] else 1


def cmd_ingest_and_train(args: argparse.Namespace) -> int:
    try:
        res = ingest_and_train_task(
            work_dir=Path(args.work_dir),
            task_name=args.task_name,
            npz_dir=Path(args.npz_dir),
            mode=args.mode,
            model_policy_id=args.model_policy_id,
            base_model_ckpt=Path(args.base_model_ckpt) if args.base_model_ckpt else None,
            base_model_policy_id=args.base_model_policy_id,
            auto_graduate=bool(args.auto_graduate),
            nominal_dir=Path(args.nominal_dir) if args.nominal_dir else None,
            nominal_task_name=args.nominal_task_name,
            register_policies=_parse_kv_pairs(args.register_policy),
            onnx_policy_dirs=_parse_kv_pairs(args.onnx_policy_dir),
            shuf_drop_min=float(args.shuf_drop_min),
            seeds=tuple(int(s) for s in args.seeds),
            n_workers=args.workers,
            shared_cache_dir=Path(args.shared_cache_dir) if args.shared_cache_dir else None,
        )
    except GPURequiredError as exc:
        print(json.dumps({
            "ok": False,
            "status": "gpu_required_not_available",
            "task_name": args.task_name,
            "message": str(exc),
        }, indent=2, ensure_ascii=False))
        return GPU_REQUIRED_EXIT_CODE

    print(json.dumps({
        "ok": res["ok"],
        "mode": res.get("mode", "task_free"),
        "task_name": res["task_name"],
        "round_idx_target": res["round_idx_target"],
        "policy_id_target": res["policy_id_target"],
        "ingest_summary": res.get("ingest_summary"),
        "self_calibrated_coverage": res.get("self_calibrated_coverage", {}),
        "wm_guardrail_fallback_triggered": res["wm_guardrail_fallback_triggered"],
        "wm_slow_enc_lr_scale_used": res["wm_slow_enc_lr_scale_used"],
        "it0_sim_skipped": res.get("it0_sim_skipped", False),
        "lazy_tier2_eval_count": res["selection"].get("lazy_tier2_eval_count"),
        "passing_tags": res["selection"]["passing_tags"],
        "winner_tag": res["selection"]["winner"]["tag"] if res["selection"]["winner"] else None,
        "locked_ckpt": res.get("locked_ckpt"),
        "onnx_export_dir": res.get("onnx_export_dir"),
        "rollback_performed": bool(res.get("rollback_performed", False)),
        "rollback_cleaned": res.get("rollback_cleaned"),
        "zero_mujoco_warp_verified": res.get("zero_mujoco_warp_verified"),
        "phase_timings_s": res.get("phase_timings_s", {}),
        "wall_s": res["wall_s"],
    }, indent=2, ensure_ascii=False))
    return 0 if res["ok"] else 1


def cmd_export_onnx(args: argparse.Namespace) -> int:
    man = export_verified_onnx_bundle(
        ckpt_path=Path(args.ckpt),
        out_dir=Path(args.out_dir),
        model_version=args.model_version,
        real_obs_pool_pt=Path(args.real_obs_pool_pt) if args.real_obs_pool_pt else None,
        n_parity_frames=int(args.n_parity_frames),
        run_id=args.run_id or args.model_version,
    )
    print(json.dumps({
        "ok": True,
        "model_version": man["model_version"],
        "out_dir": str(Path(args.out_dir).resolve()),
        "pytorch_vs_onnx_parity": man["pytorch_vs_onnx_parity"],
    }, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Q1 Registry-Driven Continual Learning & Zero-Target-Sim Selector CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pi = sub.add_parser("init", help="Initialize continual_registry.json workspace")
    pi.add_argument("--work-dir", required=True)
    pi.add_argument("--m0-ckpt", default=str(DEFAULT_M0_CKPT))
    pi.add_argument("--m0-policy-id", default=DEFAULT_M0_POLICY_ID)
    pi.add_argument("--old6-gt-pt", default=str(DEFAULT_OLD6_GT_PT))
    pi.add_argument("--old6-rts-pt", default=str(DEFAULT_OLD6_RTS_PT))
    pi.add_argument("--old6-gt-val-pt", default=str(DEFAULT_OLD6_GT_VAL_PT))
    pi.add_argument("--old6-rts-val-pt", default=str(DEFAULT_OLD6_RTS_VAL_PT))
    pi.add_argument("--jvp-bank-pt", default=str(DEFAULT_JVP_BANK_PT))
    pi.add_argument("--existing-old6-gt-aref", default=None)
    pi.add_argument("--existing-old6-rts-aref", default=None)
    pi.add_argument("--register-policy", action="append", default=None, help="Extra POLICY_ID=CKPT_PATH mapping")
    pi.add_argument("--skip-sim-aref", action="store_true", help="Skip computing base 72k M_0 static a_ref on init")
    pi.add_argument("--mode", default="bucketed", choices=["bucketed", "task_free"], help="Registry mode")
    pi.add_argument("--shared-cache-dir", default=None, help="Shared disk cache dir for 72k mirrored pools & a_ref")
    pi.add_argument("--device", default="auto")
    pi.set_defaults(func=cmd_init)

    ping = sub.add_parser("ingest_npz", help="Bridge Ubuntu auto-prepare-real .npz dir into registry pools")
    ping.add_argument("--registry", required=True)
    ping.add_argument("--task-name", required=True)
    ping.add_argument("--npz-dir", required=True)
    ping.add_argument("--role", default="active", choices=["active", "nominal_anchor"])
    ping.add_argument("--register-policy", action="append", default=None, help="Extra POLICY_ID=CKPT_PATH mapping")
    ping.add_argument("--onnx-policy-dir", action="append", default=None, help="Optional POLICY_ID=ONNX_DIR fallback for parity")
    ping.add_argument("--shuf-drop-min", type=float, default=0.04)
    ping.add_argument("--device", default="auto")
    ping.set_defaults(func=cmd_ingest_npz)

    pw = sub.add_parser("show_weights", help="Show deterministic automatic bucket weights for active task")
    pw.add_argument("--registry", required=True)
    pw.add_argument("--task-name", required=True)
    pw.set_defaults(func=cmd_show_weights)

    pg = sub.add_parser("graduate", help="Graduate a task bucket and embed static a_ref into its .pt")
    pg.add_argument("--registry", required=True)
    pg.add_argument("--task-name", required=True)
    pg.add_argument("--model-ckpt", required=True)
    pg.add_argument("--model-policy-id", required=True)
    pg.add_argument("--device", default="auto")
    pg.set_defaults(func=cmd_graduate)

    pd = sub.add_parser("discard", help="Discard an ungraduated active task bucket and clean its artifacts")
    pd.add_argument("--registry", required=True)
    pd.add_argument("--task-name", required=True)
    pd.add_argument("--model-policy-id", default=None)
    pd.set_defaults(func=cmd_discard)

    ps = sub.add_parser("seed_workspace", help="Seed a continual workspace from clean pools of a source registry")
    ps.add_argument("--target-work-dir", required=True)
    ps.add_argument("--source-registry", required=True)
    ps.add_argument("--mode", default="task_free", choices=["bucketed", "task_free"])
    ps.add_argument("--head-ckpt", default=None)
    ps.add_argument("--head-policy-id", default=None)
    ps.add_argument("--keep-source-aref", action="store_true")
    ps.add_argument("--shared-cache-dir", default=None)
    ps.add_argument("--device", default="auto")
    ps.set_defaults(func=cmd_seed_workspace)

    pt = sub.add_parser("train_and_select", help="Run unidirectional warm-start WM100 + PPO-WM + 3-tier selection")
    pt.add_argument("--registry", required=True)
    pt.add_argument("--task-name", required=True)
    pt.add_argument("--model-policy-id", default=None)
    pt.add_argument("--auto-graduate", action="store_true")
    pt.add_argument("--seeds", type=int, nargs="+", default=[142, 1142, 2142])
    pt.add_argument("--workers", type=int, default=None)
    pt.set_defaults(func=cmd_train_and_select)

    pit = sub.add_parser("ingest_and_train", help="Single stateless GPU process: init(if needed)+ingest_npz+train_and_select")
    pit.add_argument("--work-dir", required=True)
    pit.add_argument("--task-name", required=True)
    pit.add_argument("--npz-dir", required=True)
    pit.add_argument("--mode", default="task_free", choices=["bucketed", "task_free"])
    pit.add_argument("--model-policy-id", default=None)
    pit.add_argument("--base-model-ckpt", default=None, help="Explicit remote .pt base checkpoint to start/verify from")
    pit.add_argument("--base-model-policy-id", default=None, help="Policy ID corresponding to --base-model-ckpt")
    pit.add_argument("--auto-graduate", action="store_true")
    pit.add_argument("--nominal-dir", default=None)
    pit.add_argument("--nominal-task-name", default="unloaded")
    pit.add_argument("--register-policy", action="append", default=None)
    pit.add_argument("--onnx-policy-dir", action="append", default=None, help="Optional POLICY_ID=ONNX_DIR fallback for parity")
    pit.add_argument("--shuf-drop-min", type=float, default=0.04)
    pit.add_argument("--seeds", type=int, nargs="+", default=[142, 1142, 2142])
    pit.add_argument("--workers", type=int, default=None)
    pit.add_argument("--shared-cache-dir", default=None)
    pit.set_defaults(func=cmd_ingest_and_train)

    pe = sub.add_parser("export_onnx", help="Export verified 3-ONNX + config.json + manifest.json (1,000 real frames)")
    pe.add_argument("--ckpt", required=True)
    pe.add_argument("--out-dir", required=True)
    pe.add_argument("--model-version", required=True)
    pe.add_argument("--real-obs-pool-pt", default=None)
    pe.add_argument("--n-parity-frames", type=int, default=1000)
    pe.add_argument("--run-id", default=None)
    pe.set_defaults(func=cmd_export_onnx)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
