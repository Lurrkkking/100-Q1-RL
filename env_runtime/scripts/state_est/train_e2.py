"""Train E2 causal TCN velocity estimator on the TRAIN split (ID presets only), select on VAL."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import tyro

from q1_supermimic.state_estimation.data import ID_PRESETS, ctrl_index, load_run
from q1_supermimic.state_estimation.e2_learned import (E2Cfg, E2VelocityTCN, build_e2_frames,
                                                        episode_start_index, gather_windows)


@dataclass
class Cli:
    data_dir: str = "env_runtime/runs/state_estimation/dataset_v1"
    out: str = "env_runtime/runs/state_estimation/e2/e2_tcn_w32.pt"
    window: int = 32
    use_torque: bool = True
    steps: int = 8000
    batch: int = 2048
    lr: float = 1e-3
    device: str = "cuda:0"
    seed: int = 0


def load_split(data_dir: Path, splits: set[str], noises=("clean", "nominal", "heavy"), use_torque: bool = True):
    F, V, C, S, info = [], [], [], [], []
    for p in ID_PRESETS:
        for var in ("clean", "noisy"):
            for ni, nz in enumerate(noises):
                inp, gt, ma, meta = load_run(data_dir / f"{p}__{var}.pt", nz, seed=ni)
                idx = torch.tensor([i for i, s in enumerate(ma["split"]) if s in splits])
                if len(idx) == 0:
                    continue
                inp = {k: v[idx] for k, v in inp.items()}
                T = inp["q"].shape[1] // 4
                ci = ctrl_index(T)
                F.append(build_e2_frames(inp, torch.tensor(meta["default_joint_pos"]), use_torque=use_torque))
                V.append(gt["v_b"][idx][:, ci].float())
                C.append(gt["foot_contact"][idx][:, ci].float())
                S.append(episode_start_index(inp["reset_ctrl"]))
                info.append((p, var, nz, len(idx)))
    return torch.cat(F), torch.cat(V), torch.cat(C), torch.cat(S), info


def main(cli: Cli):
    torch.manual_seed(cli.seed)
    dd = Path(cli.data_dir)
    t0 = time.time()
    Ftr, Vtr, Ctr, Str, info_tr = load_split(dd, {"train"}, use_torque=cli.use_torque)
    Fva, Vva, Cva, Sva, info_va = load_split(dd, {"val"}, noises=("nominal",), use_torque=cli.use_torque)
    print(f"loaded train {tuple(Ftr.shape)} val {tuple(Fva.shape)} in {time.time()-t0:.0f}s", flush=True)
    dev = cli.device
    Ftr, Vtr, Ctr, Str = Ftr.to(dev), Vtr.to(dev), Ctr.to(dev), Str.to(dev)
    Fva, Vva, Cva, Sva = Fva.to(dev), Vva.to(dev), Cva.to(dev), Sva.to(dev)
    in_dim = Ftr.shape[-1]
    model = E2VelocityTCN(E2Cfg(window=cli.window, in_dim=in_dim)).to(dev)
    flat = Ftr.reshape(-1, Ftr.shape[-1])
    model.mu.copy_(flat.mean(0)); model.sd.copy_(flat.std(0).clamp(min=1e-3))
    opt = torch.optim.AdamW(model.parameters(), lr=cli.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cli.steps)
    B, T = Ftr.shape[:2]
    bva = torch.arange(Fva.shape[0], device=dev).repeat_interleave(T)
    tva = torch.arange(T, device=dev).repeat(Fva.shape[0])
    best, best_state, hist = 1e9, None, []
    for step in range(cli.steps + 1):
        b = torch.randint(0, B, (cli.batch,), device=dev)
        t = torch.randint(0, T, (cli.batch,), device=dev)
        win = gather_windows(Ftr, Str, b, t, cli.window)
        v, logvar, cl = model(win)
        err2 = (v - Vtr[b, t]) ** 2
        nll = 0.5 * (err2.detach() / logvar.exp() + logvar).mean()   # variance head (does not drive mean)
        loss = err2.mean() + 0.1 * nll + 0.05 * torch.nn.functional.binary_cross_entropy_with_logits(cl, Ctr[b, t])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 500 == 0:
            model.eval()
            with torch.no_grad():
                errs = []
                for i in range(0, len(bva), 65536):
                    vv, _, _ = model(gather_windows(Fva, Sva, bva[i:i+65536], tva[i:i+65536], cli.window))
                    errs.append((vv - Vva[bva[i:i+65536], tva[i:i+65536]]) ** 2)
                vr = torch.cat(errs).mean(0).sqrt().tolist()
            model.train()
            m = (vr[0] ** 2 + vr[1] ** 2) ** 0.5
            hist.append({"step": step, "loss": float(loss), "val_rmse_xyz": vr})
            print(f"step {step} loss {float(loss):.4f} val RMSE {[round(x,4) for x in vr]}", flush=True)
            if m < best:
                best, best_state = m, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    Path(cli.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "cfg": vars(E2Cfg(window=cli.window, in_dim=in_dim)),
                "use_torque": cli.use_torque, "best_val_xy_rmse": best,
                "history": hist, "train_info": info_tr, "version": E2VelocityTCN.version,
                "n_params": sum(p.numel() for p in model.parameters())}, cli.out)
    json.dump({"best_val_xy_rmse": best, "history": hist}, open(Path(cli.out).with_suffix(".json"), "w"), indent=1)
    print("saved", cli.out, "best", best)


if __name__ == "__main__":
    main(tyro.cli(Cli))
