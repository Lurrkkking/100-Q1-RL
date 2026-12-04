"""Export trained Q1 SuperMimic Actor to deployable ONNX with exact Q1 metadata."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import onnx
import torch
import torch.nn as nn
import tyro

from q1_supermimic.assets.q1_asset import Q1_CANONICAL_JOINT_NAMES, Q1_DEFAULT_JOINT_ANGLES
from q1_supermimic.scripts.evaluate import load_models_for_eval


class _Q1ActorOnnxWrapper(nn.Module):
    """Closed ONNX graph with optional 2-D gait phase clock input."""

    def __init__(self, actor) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(actor.obs_normalizer).cpu().eval()
        self.cmd_normalizer = copy.deepcopy(actor.cmd_normalizer).cpu().eval()
        self.cmd_encoder = copy.deepcopy(actor.cmd_encoder).cpu().eval()
        self.mlp = copy.deepcopy(actor.mlp).cpu().eval()
        self.history_length = int(actor.history_length)
        self.obs_dim = int(actor.obs_dim)
        self.phase_dim = int(actor.phase_dim)
        self.action_bound = float(actor.action_bound)

    def forward(
        self, obs_history_flat: torch.Tensor, command: torch.Tensor, phase_clock: torch.Tensor
    ) -> torch.Tensor:
        hist = obs_history_flat.view(-1, self.history_length, self.obs_dim)
        hist_n = self.obs_normalizer(hist).reshape(hist.shape[0], self.history_length * self.obs_dim)
        cmd_n = self.cmd_normalizer(command)
        cmd_emb = self.cmd_encoder(torch.cat([cmd_n, phase_clock], dim=-1))
        raw = self.mlp(torch.cat([hist_n, cmd_emb], dim=-1))
        return self.action_bound * torch.tanh(raw / self.action_bound)


class _Q1ActorNoClockOnnxWrapper(nn.Module):
    """Closed 2-input ONNX graph (no gait clock): ``(obs_history_flat, command) -> action``."""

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


@dataclass
class ExportCliCfg:
    checkpoint: str
    output_onnx: str
    device: str = "cpu"


def main() -> None:
    cli = tyro.cli(ExportCliCfg)
    ckpt = Path(cli.checkpoint)
    actor, _, _, env_cfg, hist_len, _, counters = load_models_for_eval(ckpt, device="cuda:0" if torch.cuda.is_available() else "cpu")
    use_clock = actor.phase_dim > 0
    wrapper: nn.Module = _Q1ActorOnnxWrapper(actor) if use_clock else _Q1ActorNoClockOnnxWrapper(actor)
    out_path = Path(cli.output_onnx)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_hist = torch.zeros(1, hist_len * 72, dtype=torch.float32)
    dummy_cmd = torch.zeros(1, 3, dtype=torch.float32)
    if use_clock:
        dummy_phase = torch.zeros(1, 2, dtype=torch.float32)
        export_args = (dummy_hist, dummy_cmd, dummy_phase)
        in_names = ["obs_history_flat", "command", "phase_clock"]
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

    # Attach exact Q1 deployment metadata
    model = onnx.load(str(out_path))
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
        "phase_clock_layout": "is_moving*sin(2*pi*phi),is_moving*cos(2*pi*phi)" if use_clock else "none",
        "gait_freq_hz": str(env_cfg.reward.gait_freq) if use_clock else "0.0",
        "policy_hz": str(round(1.0 / env_cfg.step_dt, 1)),
        "counters": json.dumps(counters),
    }
    for k, v in meta.items():
        p = model.metadata_props.add()
        p.key = k
        p.value = v
    onnx.save(model, str(out_path))

    # Numerical sanity parity check vs PyTorch actor
    actor_cpu = copy.deepcopy(actor).cpu().eval()
    with torch.no_grad():
        th = torch.randn(1, hist_len, 72)
        tc = torch.tensor([[0.5, 0.1, -0.2]])
        from tensordict import TensorDict
        if use_clock:
            tp = torch.tensor([[0.707, -0.707]])
            y_pt = actor_cpu(TensorDict({"history": th, "command": tc, "phase_clock": tp}, batch_size=[1]))
            y_wrap = wrapper(th.reshape(1, -1), tc, tp)
        else:
            y_pt = actor_cpu(TensorDict({"history": th, "command": tc}, batch_size=[1]))
            y_wrap = wrapper(th.reshape(1, -1), tc)
        diff = (y_pt - y_wrap).abs().max().item()
    print(f"[OK] Exported {out_path} ({out_path.stat().st_size / 1024:.1f} KiB), use_clock={use_clock}, wrapper_max_diff={diff:.2e}")
    assert diff < 1e-6


if __name__ == "__main__":
    main()
