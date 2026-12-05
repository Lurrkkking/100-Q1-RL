"""Export trained Q1 SuperMimic Actor (+ optional Fleet V1 TCN History Context Encoder) to ONNX.

Includes exact deployment metadata (joint order, default pose, action contract, sample-and-hold
context refresh spec) and strict PyTorch-vs-ONNX numerical parity verification.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import onnx
import torch
import torch.nn as nn
import tyro
from tensordict import TensorDict

from q1_supermimic.assets.q1_asset import Q1_CANONICAL_JOINT_NAMES, Q1_DEFAULT_JOINT_ANGLES
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle


class _Q1ActorLegacyClockOnnxWrapper(nn.Module):
    def __init__(self, actor) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(actor.obs_normalizer).cpu().eval()
        self.cmd_normalizer = copy.deepcopy(actor.cmd_normalizer).cpu().eval()
        self.cmd_encoder = copy.deepcopy(actor.cmd_encoder).cpu().eval()
        self.mlp = copy.deepcopy(actor.mlp).cpu().eval()
        self.history_length = int(actor.history_length)
        self.obs_dim = int(actor.obs_dim)
        self.action_bound = float(actor.action_bound)

    def forward(self, obs_history_flat: torch.Tensor, command: torch.Tensor, phase_clock: torch.Tensor) -> torch.Tensor:
        hist = obs_history_flat.view(-1, self.history_length, self.obs_dim)
        hist_n = self.obs_normalizer(hist).reshape(hist.shape[0], self.history_length * self.obs_dim)
        cmd_n = self.cmd_normalizer(command)
        cmd_emb = self.cmd_encoder(torch.cat([cmd_n, phase_clock], dim=-1))
        raw = self.mlp(torch.cat([hist_n, cmd_emb], dim=-1))
        return self.action_bound * torch.tanh(raw / self.action_bound)


class _Q1ActorNoContextOnnxWrapper(nn.Module):
    """2-input ONNX graph: ``(obs_history_flat [B, 288], command [B, 3]) -> actions [B, 22]``."""

    def __init__(self, actor) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(actor.obs_normalizer).cpu().eval()
        self.cmd_normalizer = copy.deepcopy(actor.cmd_normalizer).cpu().eval()
        self.cmd_encoder = copy.deepcopy(actor.cmd_encoder).cpu().eval()
        self.mlp = copy.deepcopy(actor.mlp).cpu().eval()
        self.history_length = int(actor.history_length)
        self.obs_dim = int(actor.obs_dim)
        self.action_bound = float(actor.action_bound)

    def forward(self, obs_history_flat: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        hist = obs_history_flat.view(-1, self.history_length, self.obs_dim)
        hist_n = self.obs_normalizer(hist).reshape(hist.shape[0], self.history_length * self.obs_dim)
        cmd_n = self.cmd_normalizer(command)
        cmd_emb = self.cmd_encoder(cmd_n)
        raw = self.mlp(torch.cat([hist_n, cmd_emb], dim=-1))
        return self.action_bound * torch.tanh(raw / self.action_bound)


class _Q1ActorFleetContextOnnxWrapper(nn.Module):
    """3-input Fleet V1 ONNX graph: ``(obs_history_flat [B, 288], command [B, 3], z_dyn [B, 16]) -> actions [B, 22]``."""

    def __init__(self, actor) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(actor.obs_normalizer).cpu().eval()
        self.cmd_normalizer = copy.deepcopy(actor.cmd_normalizer).cpu().eval()
        self.cmd_encoder = copy.deepcopy(actor.cmd_encoder).cpu().eval()
        self.mlp = copy.deepcopy(actor.mlp).cpu().eval()
        self.history_length = int(actor.history_length)
        self.obs_dim = int(actor.obs_dim)
        self.action_bound = float(actor.action_bound)

    def forward(self, obs_history_flat: torch.Tensor, command: torch.Tensor, z_dyn: torch.Tensor) -> torch.Tensor:
        hist = obs_history_flat.view(-1, self.history_length, self.obs_dim)
        hist_n = self.obs_normalizer(hist).reshape(hist.shape[0], self.history_length * self.obs_dim)
        cmd_n = self.cmd_normalizer(command)
        cmd_emb = self.cmd_encoder(cmd_n)
        raw = self.mlp(torch.cat([hist_n, cmd_emb, z_dyn], dim=-1))
        return self.action_bound * torch.tanh(raw / self.action_bound)


class _Q1ActorFleetV3SlowFastOnnxWrapper(nn.Module):
    """4-input Fleet V3 ONNX graph: ``(obs_history_flat [B, 288], command [B, 3], z_slow [B, 16], z_fast [B, 8]) -> actions [B, 22]``."""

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


class _Q1HistoryEncoderOnnxWrapper(nn.Module):
    """Causal TCN Encoder ONNX graph: ``(enc_history [B, T, 97], enc_valid_mask [B, T]) -> z [B, D]``."""

    def __init__(self, encoder) -> None:
        super().__init__()
        self.encoder = copy.deepcopy(encoder).cpu().eval()

    def forward(self, enc_history: torch.Tensor, enc_valid_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(enc_history, enc_valid_mask)


@dataclass
class ExportCliCfg:
    checkpoint: str
    output_onnx: str
    output_encoder_onnx: str | None = None
    output_fast_encoder_onnx: str | None = None
    device: str = "cpu"


def _verify_onnx_parity(
    onnx_path: Path,
    feed: dict[str, "torch.Tensor"],
    out_name: str,
    y_pt: torch.Tensor,
    label: str,
) -> str:
    """Verify numerical parity of the exported ONNX graph against PyTorch (ORT or onnx.reference)."""
    np_feed = {k: v.detach().cpu().numpy() for k, v in feed.items()}
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        y_onnx = torch.from_numpy(sess.run([out_name], np_feed)[0])
        diff = (y_pt - y_onnx).abs().max().item()
        assert diff < 1e-5, f"{label} ORT parity failed: {diff}"
        return f", ort_max_diff={diff:.2e}"
    except ImportError:
        from onnx.reference import ReferenceEvaluator

        ref = ReferenceEvaluator(str(onnx_path))
        y_ref = torch.from_numpy(ref.run([out_name], np_feed)[0])
        diff = (y_pt - y_ref).abs().max().item()
        assert diff < 1e-5, f"{label} ONNX ReferenceEvaluator parity failed: {diff}"
        return f", onnx_ref_max_diff={diff:.2e}"


def _attach_metadata(onnx_path: Path, meta: dict[str, str]) -> None:
    model = onnx.load(str(onnx_path))
    for k, v in meta.items():
        p = model.metadata_props.add()
        p.key = k
        p.value = v
    onnx.save(model, str(onnx_path))


def main() -> None:
    cli = tyro.cli(ExportCliCfg)
    ckpt = Path(cli.checkpoint)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    b = load_checkpoint_bundle(ckpt, device=dev)
    actor = b.actor
    env_cfg = b.env_cfg
    hist_len = b.history_length
    counters = b.counters
    history_encoder = b.history_encoder
    fast_encoder = b.fast_encoder

    use_clock = actor.phase_dim > 0
    use_ctx = actor.context_dim > 0
    use_v3_slow_fast = bool(use_ctx and history_encoder is not None and fast_encoder is not None)
    if use_clock:
        wrapper: nn.Module = _Q1ActorLegacyClockOnnxWrapper(actor)
    elif use_v3_slow_fast:
        wrapper = _Q1ActorFleetV3SlowFastOnnxWrapper(actor)
    elif use_ctx:
        wrapper = _Q1ActorFleetContextOnnxWrapper(actor)
    else:
        wrapper = _Q1ActorNoContextOnnxWrapper(actor)

    out_path = Path(cli.output_onnx)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_hist = torch.zeros(1, hist_len * 72, dtype=torch.float32)
    dummy_cmd = torch.zeros(1, 3, dtype=torch.float32)
    if use_clock:
        dummy_phase = torch.zeros(1, 2, dtype=torch.float32)
        export_args: tuple[torch.Tensor, ...] = (dummy_hist, dummy_cmd, dummy_phase)
        in_names = ["obs_history_flat", "command", "phase_clock"]
    elif use_v3_slow_fast:
        assert history_encoder is not None and fast_encoder is not None
        dummy_zs = torch.zeros(1, history_encoder.output_dim, dtype=torch.float32)
        dummy_zf = torch.zeros(1, fast_encoder.output_dim, dtype=torch.float32)
        export_args = (dummy_hist, dummy_cmd, dummy_zs, dummy_zf)
        in_names = ["obs_history_flat", "command", "z_slow", "z_fast"]
    elif use_ctx:
        dummy_z = torch.zeros(1, actor.context_dim, dtype=torch.float32)
        export_args = (dummy_hist, dummy_cmd, dummy_z)
        in_names = ["obs_history_flat", "command", "z_dyn"]
    else:
        export_args = (dummy_hist, dummy_cmd)
        in_names = ["obs_history_flat", "command"]

    torch.onnx.export(
        wrapper,
        export_args,
        str(out_path),
        export_params=True,
        opset_version=18,
        input_names=in_names,
        output_names=["actions"],
        dynamo=False,
    )

    smooth_en = bool(history_encoder is not None and history_encoder.cfg.context_smoothing_enabled)
    smooth_beta = float(history_encoder.cfg.context_smoothing_beta) if history_encoder is not None else 1.0
    smooth_k = int(history_encoder.cfg.context_smoothing_num_anchors) if history_encoder is not None else 1
    policy_hz = round(1.0 / env_cfg.step_dt, 1)
    slow_interval = int(history_encoder.cfg.context_update_interval_steps) if history_encoder is not None else 0
    fast_interval = int(fast_encoder.cfg.update_interval_steps) if fast_encoder is not None else 0
    if use_v3_slow_fast:
        ctx_mode_str = "fleet_v3_slow_fast_tcn"
    elif use_ctx:
        ctx_mode_str = f"smoothed_tcn_k{smooth_k}_b{smooth_beta}" if smooth_en else "sample_and_hold_tcn"
    elif history_encoder is not None:
        ctx_mode_str = "scheme_b_wm_only_encoder"
    else:
        ctx_mode_str = "none"
    meta = {
        "robot": "q1_22dof",
        "joint_names": json.dumps(list(Q1_CANONICAL_JOINT_NAMES)),
        "default_joint_pos": json.dumps([Q1_DEFAULT_JOINT_ANGLES[n] for n in Q1_CANONICAL_JOINT_NAMES]),
        "action_scale": str(env_cfg.action_scale),
        "action_bound": str(env_cfg.action_bound),
        "history_length": str(hist_len),
        "proprio_layout": "projected_gravity(3),base_ang_vel(3),joint_pos_rel(22),joint_vel(22),last_action(22)",
        "command_layout": "vx_b,vy_b,wz_b",
        "use_phase_clock_obs": str(use_clock),
        "actor_uses_context": str(use_ctx),
        "context_dim": str(actor.context_dim),
        "slow_context_dim": str(history_encoder.output_dim if history_encoder is not None else 0),
        "fast_context_dim": str(fast_encoder.output_dim if fast_encoder is not None else 0),
        "context_update_interval_steps": str(slow_interval),
        "slow_encoder_refresh_interval_steps": str(slow_interval),
        "slow_encoder_refresh_hz": str(round(policy_hz / slow_interval, 3) if slow_interval > 0 else 0.0),
        "fast_encoder_refresh_interval_steps": str(fast_interval),
        "fast_encoder_refresh_hz": str(round(policy_hz / fast_interval, 3) if fast_interval > 0 else 0.0),
        "context_smoothing_enabled": str(smooth_en),
        "context_smoothing_beta": str(smooth_beta),
        "context_smoothing_num_anchors": str(smooth_k),
        "context_mode": ctx_mode_str,
        "latent_dynamics_deployed": "False",
        "policy_hz": str(policy_hz),
        "counters": json.dumps(counters),
    }
    _attach_metadata(out_path, meta)

    # Strict PyTorch vs ONNX wrapper (+ onnxruntime if installed) parity check
    actor_cpu = copy.deepcopy(actor).cpu().eval()
    with torch.no_grad():
        th = torch.randn(1, hist_len, 72)
        tc = torch.tensor([[0.5, 0.1, -0.2]])
        if use_clock:
            tp = torch.tensor([[0.707, -0.707]])
            y_pt = actor_cpu(TensorDict({"history": th, "command": tc, "phase_clock": tp}, batch_size=[1]))
            y_wrap = wrapper(th.reshape(1, -1), tc, tp)
        elif use_v3_slow_fast:
            assert history_encoder is not None and fast_encoder is not None
            tzs = torch.randn(1, history_encoder.output_dim)
            tzf = torch.randn(1, fast_encoder.output_dim)
            y_pt = actor_cpu(
                TensorDict({"history": th, "command": tc, "context": torch.cat([tzs, tzf], dim=-1)}, batch_size=[1])
            )
            y_wrap = wrapper(th.reshape(1, -1), tc, tzs, tzf)
        elif use_ctx:
            tz = torch.randn(1, actor.context_dim)
            y_pt = actor_cpu(TensorDict({"history": th, "command": tc, "context": tz}, batch_size=[1]))
            y_wrap = wrapper(th.reshape(1, -1), tc, tz)
        else:
            y_pt = actor_cpu(TensorDict({"history": th, "command": tc}, batch_size=[1]))
            y_wrap = wrapper(th.reshape(1, -1), tc)
        diff = (y_pt - y_wrap).abs().max().item()
    assert diff < 1e-6, f"Actor wrapper parity failed: {diff}"

    feed: dict[str, torch.Tensor] = {"obs_history_flat": th.reshape(1, -1), "command": tc}
    if use_clock:
        feed["phase_clock"] = tp
    elif use_v3_slow_fast:
        feed["z_slow"] = tzs
        feed["z_fast"] = tzf
    elif use_ctx:
        feed["z_dyn"] = tz
    ort_msg = _verify_onnx_parity(out_path, feed, "actions", y_pt, "Actor")

    print(
        f"[OK] Exported Actor ONNX {out_path} ({out_path.stat().st_size / 1024:.1f} KiB), "
        f"mode={ctx_mode_str}, context_dim={actor.context_dim}, wrapper_max_diff={diff:.2e}{ort_msg}"
    )

    # Export Slow History Context Encoder ONNX when present
    if history_encoder is not None:
        default_enc_name = (
            out_path.stem.replace("actor", "slow_encoder") + ".onnx"
            if use_v3_slow_fast
            else out_path.stem.replace("actor", "encoder") + ".onnx"
        )
        enc_out_path = (
            Path(cli.output_encoder_onnx)
            if cli.output_encoder_onnx is not None
            else out_path.with_name(default_enc_name)
        )
        if enc_out_path == out_path:
            enc_out_path = out_path.with_name(out_path.stem + ("_slow_encoder.onnx" if use_v3_slow_fast else "_encoder.onnx"))
        enc_wrapper = _Q1HistoryEncoderOnnxWrapper(history_encoder)
        L = history_encoder.history_length
        D = history_encoder.input_dim
        dummy_eh = torch.zeros(1, L, D, dtype=torch.float32)
        dummy_em = torch.ones(1, L, dtype=torch.float32)
        out_z_name = "z_slow" if use_v3_slow_fast else "z_dyn"
        torch.onnx.export(
            enc_wrapper,
            (dummy_eh, dummy_em),
            str(enc_out_path),
            export_params=True,
            opset_version=18,
            input_names=["enc_history", "enc_valid_mask"],
            output_names=[out_z_name],
            dynamo=False,
        )
        enc_meta = {
            "robot": "q1_22dof",
            "encoder_role": "slow_context_encoder" if use_v3_slow_fast else "history_context_encoder",
            "history_length": str(L),
            "frame_dim": str(D),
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
        }
        _attach_metadata(enc_out_path, enc_meta)

        enc_cpu = copy.deepcopy(history_encoder).cpu().eval()
        with torch.no_grad():
            te = torch.randn(1, L, D)
            tm = torch.ones(1, L)
            tm[:, :15] = 0.0
            z_pt = enc_cpu(te, tm)
            z_wrap = enc_wrapper(te, tm)
            ediff = (z_pt - z_wrap).abs().max().item()
        assert ediff < 1e-6, f"Slow Encoder wrapper parity failed: {ediff}"
        e_ort_msg = _verify_onnx_parity(
            enc_out_path,
            {"enc_history": te, "enc_valid_mask": tm},
            out_z_name,
            z_pt,
            "Slow Encoder",
        )
        print(
            f"[OK] Exported Slow Encoder ONNX {enc_out_path} ({enc_out_path.stat().st_size / 1024:.1f} KiB), "
            f"shape=[1,{L},{D}]->[1,{history_encoder.latent_dim}], interval={slow_interval} steps, "
            f"wrapper_max_diff={ediff:.2e}{e_ort_msg}"
        )

    # Export Fleet V3 Fast Context Encoder ONNX when present (50 Hz, 1-step refresh)
    if fast_encoder is not None:
        fenc_out_path = (
            Path(cli.output_fast_encoder_onnx)
            if cli.output_fast_encoder_onnx is not None
            else out_path.with_name(out_path.stem.replace("actor", "fast_encoder") + ".onnx")
        )
        if fenc_out_path == out_path:
            fenc_out_path = out_path.with_name(out_path.stem + "_fast_encoder.onnx")
        fenc_wrapper = _Q1HistoryEncoderOnnxWrapper(fast_encoder)
        Lf = fast_encoder.history_length
        Df = fast_encoder.input_dim
        dummy_fh = torch.zeros(1, Lf, Df, dtype=torch.float32)
        dummy_fm = torch.ones(1, Lf, dtype=torch.float32)
        torch.onnx.export(
            fenc_wrapper,
            (dummy_fh, dummy_fm),
            str(fenc_out_path),
            export_params=True,
            opset_version=18,
            input_names=["fast_enc_history", "fast_enc_valid_mask"],
            output_names=["z_fast"],
            dynamo=False,
        )
        fenc_meta = {
            "robot": "q1_22dof",
            "encoder_role": "fast_context_encoder",
            "history_length": str(Lf),
            "frame_dim": str(Df),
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
        _attach_metadata(fenc_out_path, fenc_meta)

        fenc_cpu = copy.deepcopy(fast_encoder).cpu().eval()
        with torch.no_grad():
            tfe = torch.randn(1, Lf, Df)
            tfm = torch.ones(1, Lf)
            tfm[:, :5] = 0.0  # test partial cold-start validity mask
            zf_pt = fenc_cpu(tfe, tfm)
            zf_wrap = fenc_wrapper(tfe, tfm)
            fdiff = (zf_pt - zf_wrap).abs().max().item()
        assert fdiff < 1e-6, f"Fast Encoder wrapper parity failed: {fdiff}"
        f_ort_msg = _verify_onnx_parity(
            fenc_out_path,
            {"fast_enc_history": tfe, "fast_enc_valid_mask": tfm},
            "z_fast",
            zf_pt,
            "Fast Encoder",
        )
        print(
            f"[OK] Exported Fast Encoder ONNX {fenc_out_path} ({fenc_out_path.stat().st_size / 1024:.1f} KiB), "
            f"shape=[1,{Lf},{Df}]->[1,{fast_encoder.latent_dim}], interval={fast_interval} step (50 Hz), "
            f"wrapper_max_diff={fdiff:.2e}{f_ort_msg}"
        )


if __name__ == "__main__":
    main()
