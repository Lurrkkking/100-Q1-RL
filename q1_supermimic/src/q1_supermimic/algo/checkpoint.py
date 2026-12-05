"""Full resumable checkpointing for Q1 SuperMimic.

Persists:
- Models & normalizers: Dynamics (+ state/action normalizers), ContextProvider,
  Actor (+ obs/cmd normalizers), Critic, and optional AMPModule (+ normalizer).
- Optimizer states: WM (Adam+Muon), Actor (Adam+Muon), Critic (Adam+Muon), AMP (Adam).
- Training counters: iteration, total_env_steps, wm_updates, policy_updates, amp_updates.
- Optional ReplayBuffer persistence (``replay_buffer.pt``) for seamless continual resume.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from supermimic.replay_buffer import ReplayBuffer


def save_full_checkpoint(
    ckpt_dir: Path,
    *,
    dynamics: torch.nn.Module,
    context_provider: torch.nn.Module,
    actor: torch.nn.Module,
    critic: torch.nn.Module,
    wm_optimizers: list[torch.optim.Optimizer],
    actor_optimizers: list[torch.optim.Optimizer],
    critic_optimizers: list[torch.optim.Optimizer],
    history_encoder: torch.nn.Module | None = None,
    fast_encoder: torch.nn.Module | None = None,
    latent_dynamics: torch.nn.Module | None = None,
    amp_module: torch.nn.Module | None = None,
    amp_optimizer: torch.optim.Optimizer | None = None,
    counters: dict[str, Any] | None = None,
    config: Any | None = None,
    replay_buffer: ReplayBuffer | None = None,
    save_replay: bool = False,
    tag: str = "latest",
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "dynamics": dynamics.state_dict(),
        "context_provider": context_provider.state_dict(),
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
        "wm_optimizers": [opt.state_dict() for opt in wm_optimizers],
        "actor_optimizers": [opt.state_dict() for opt in actor_optimizers],
        "critic_optimizers": [opt.state_dict() for opt in critic_optimizers],
        "counters": counters or {},
        "config": asdict(config) if (config is not None and hasattr(config, "__dataclass_fields__")) else config,
    }
    if history_encoder is not None:
        payload["history_encoder"] = history_encoder.state_dict()
    if fast_encoder is not None:
        payload["fast_encoder"] = fast_encoder.state_dict()
    if latent_dynamics is not None:
        payload["latent_dynamics"] = latent_dynamics.state_dict()
    if amp_module is not None:
        payload["amp_module"] = amp_module.state_dict()
    if amp_optimizer is not None:
        payload["amp_optimizer"] = amp_optimizer.state_dict()

    ckpt_path = ckpt_dir / f"checkpoint_{tag}.pt"
    tmp_path = ckpt_dir / f".checkpoint_{tag}.pt.tmp"
    torch.save(payload, tmp_path)
    tmp_path.replace(ckpt_path)

    # Also write modular component files for convenient standalone inference/export
    wm_bundle: dict[str, Any] = {
        "dynamics": payload["dynamics"],
        "context_provider": payload["context_provider"],
    }
    if history_encoder is not None:
        wm_bundle["history_encoder"] = payload["history_encoder"]
        torch.save(payload["history_encoder"], ckpt_dir / f"encoder_{tag}.pt")
    if fast_encoder is not None:
        wm_bundle["fast_encoder"] = payload["fast_encoder"]
        torch.save(payload["fast_encoder"], ckpt_dir / f"fast_encoder_{tag}.pt")
    if latent_dynamics is not None:
        wm_bundle["latent_dynamics"] = payload["latent_dynamics"]
        torch.save(payload["latent_dynamics"], ckpt_dir / f"latent_dynamics_{tag}.pt")
    torch.save(wm_bundle, ckpt_dir / f"world_model_{tag}.pt")
    torch.save(payload["actor"], ckpt_dir / f"actor_{tag}.pt")
    torch.save(payload["critic"], ckpt_dir / f"critic_{tag}.pt")
    if amp_module is not None:
        torch.save(payload["amp_module"], ckpt_dir / f"amp_{tag}.pt")

    if save_replay and replay_buffer is not None:
        replay_path = ckpt_dir / f"replay_{tag}.pt"
        tmp_rep = ckpt_dir / f".replay_{tag}.pt.tmp"
        torch.save(
            {
                "num_transitions": replay_buffer.num_transitions,
                "step": replay_buffer._step,
                "num_envs": replay_buffer.num_envs,
                "buffer_size": replay_buffer.buffer_size,
                "storage": {k: v.cpu() for k, v in replay_buffer._storage.items()},
            },
            tmp_rep,
        )
        tmp_rep.replace(replay_path)

    return ckpt_path


def load_full_checkpoint(
    ckpt_path: Path,
    *,
    dynamics: torch.nn.Module,
    context_provider: torch.nn.Module,
    actor: torch.nn.Module,
    critic: torch.nn.Module,
    wm_optimizers: list[torch.optim.Optimizer] | None = None,
    actor_optimizers: list[torch.optim.Optimizer] | None = None,
    critic_optimizers: list[torch.optim.Optimizer] | None = None,
    history_encoder: torch.nn.Module | None = None,
    fast_encoder: torch.nn.Module | None = None,
    latent_dynamics: torch.nn.Module | None = None,
    amp_module: torch.nn.Module | None = None,
    amp_optimizer: torch.optim.Optimizer | None = None,
    replay_buffer: ReplayBuffer | None = None,
    replay_path: Path | None = None,
    reinit_actor: bool = False,
    device: str = "cuda:0",
) -> dict[str, Any]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    dynamics.load_state_dict(payload["dynamics"])
    context_provider.load_state_dict(payload["context_provider"])
    if reinit_actor:
        # Fair paired A/B re-init: keep freshly initialized Actor weights & optimizers,
        # but copy matched input normalizers (obs_normalizer, cmd_normalizer) from checkpoint.
        src_actor = payload["actor"]
        dst_actor = actor.state_dict()
        for k, v in src_actor.items():
            if (k.startswith("obs_normalizer.") or k.startswith("cmd_normalizer.")) and k in dst_actor and dst_actor[k].shape == v.shape:
                dst_actor[k].copy_(v)
    else:
        actor.load_state_dict(payload["actor"])
    critic.load_state_dict(payload["critic"])
    if history_encoder is not None:
        if "history_encoder" not in payload:
            raise KeyError(f"Checkpoint {ckpt_path} is missing required 'history_encoder' weights")
        history_encoder.load_state_dict(payload["history_encoder"])
    if fast_encoder is not None:
        if "fast_encoder" not in payload:
            raise KeyError(f"Checkpoint {ckpt_path} is missing required 'fast_encoder' weights (V3 fail-fast)")
        fast_encoder.load_state_dict(payload["fast_encoder"])
    if latent_dynamics is not None:
        if "latent_dynamics" not in payload:
            raise KeyError(f"Checkpoint {ckpt_path} is missing required 'latent_dynamics' weights (V3 fail-fast)")
        latent_dynamics.load_state_dict(payload["latent_dynamics"])

    if wm_optimizers is not None and "wm_optimizers" in payload:
        for opt, sd in zip(wm_optimizers, payload["wm_optimizers"], strict=True):
            opt.load_state_dict(sd)
    if (not reinit_actor) and actor_optimizers is not None and "actor_optimizers" in payload:
        for opt, sd in zip(actor_optimizers, payload["actor_optimizers"], strict=True):
            opt.load_state_dict(sd)
    if critic_optimizers is not None and "critic_optimizers" in payload:
        for opt, sd in zip(critic_optimizers, payload["critic_optimizers"], strict=True):
            opt.load_state_dict(sd)

    if amp_module is not None and "amp_module" in payload:
        amp_module.load_state_dict(payload["amp_module"])
    if amp_optimizer is not None and "amp_optimizer" in payload:
        amp_optimizer.load_state_dict(payload["amp_optimizer"])

    if replay_buffer is not None and replay_path is not None and replay_path.exists():
        rp = torch.load(replay_path, map_location="cpu", weights_only=False)
        if rp["num_envs"] == replay_buffer.num_envs and rp["buffer_size"] == replay_buffer.buffer_size:
            for k, v in rp["storage"].items():
                if k in replay_buffer._storage.keys():
                    replay_buffer._storage[k].copy_(v.to(device))
            replay_buffer.num_transitions = int(rp["num_transitions"])
            replay_buffer._step = int(rp["step"])
            if replay_buffer.num_transitions > 0:
                # Close the previous episode boundary so newly collected resumed trajectories
                # never bridge across a save/resume discontinuity in multi-step WM sampling.
                last_slot = (replay_buffer._step - 1) % replay_buffer.buffer_size
                replay_buffer._storage["truncated"][:, last_slot] = True
            if hasattr(replay_buffer, "invalidate_cache"):
                replay_buffer.invalidate_cache()

    return payload.get("counters", {})
