# Fleet V3 Phase A Sync Notice & Persistent Learner Handoff

**Date**: 2026-12-05  
**Merged `main` HEAD**: `f500415` (first-parent traceable baseline: `f4c2981`; Phase A tip: `310a22a`)  
**Retained Experimental Branch (NOT merged)**: `exp/fleet-v3-fast-rf16` @ `774aa99`

---

## 1. Sync Notice for State Estimation / Continual RL Worktree

- Independent worktree `/root/autodl-tmp/worktrees/supermimic_state_est` (`fleet/state-estimation` @ `b43db9c`) was **not modified or touched**.
- File-level diff check between `f4c2981..main` (Phase A, 7 files) and `f4c2981..fleet/state-estimation` (28 files) confirms **0 overlapping files (zero merge conflicts)**:
  - Phase A touched: `algo/checkpoint.py`, `algo/fleet_replay.py`, `algo/q1_learners.py`, `algo/q1_runner.py`, `amp/amp_module.py`, `env/task_wm_env.py`, `docs/FLEET_V3_THROUGHPUT_OPTIMIZATION_REPORT.md`.
  - State Estimation touched: `state_estimation/*`, `docs/state_estimation/*`, `env_runtime/scripts/state_est/*`, audit/eval scripts.
- **Recommended Sync Procedure** (when State Estimation / Continual RL is ready):
  1. Ensure all local work in `/root/autodl-tmp/worktrees/supermimic_state_est` is committed on `fleet/state-estimation`.
  2. Run `git merge --no-ff f500415` inside that worktree to pull Phase A cleanly without overwriting any State Estimation files.
  3. Keep `use_torch_compile` and `use_collection_cuda_graph` toggles available (set `use_torch_compile=False` for quick unit tests/small batch sizes if desired).

---

## 2. Next-Phase Performance Focus: Persistent Learner & Few-Shot Continual RL

Pure 10k-scratch throughput optimization is closed. Performance engineering now shifts to **Few-Shot Continual RL** under a **Persistent Learner** runtime:

1. **Resident GPU State (Zero Cold-Start Per Adaptation Round)**:
   - Keep models (`dynamics`, `latent_dynamics`, `history_encoder`, `fast_encoder`, `actor`, `critic`, `amp_module`), optimizers (Muon + fused capturable Adam + AMP AdamW), `FleetReplayBuffer` (mixed base + new-data strata), and captured CUDA Graphs (`WM`, `Policy`, `Collection`) resident across adaptation rounds.
   - Support direct ingestion of small newly collected batches (e.g., **3,000 new transitions**, ~60 s @ 50 Hz) followed immediately by:
     - **WM-only update** (fixed-step adaptation of `Dynamics + Slow/Fast Encoders + LatentDynamics`), and
     - **Conservative Actor update** (short-horizon / trust-region / anchor-regularized BPTT update without full scratch cold-start).
2. **Mandatory Adaptation Latency Benchmark Contract (3,000 New Transitions)**:
   Future continual-RL benchmarks must report **both** steady-state simulation `transitions/s` **and** per-stage wall-clock / CUDA latency for a 3,000-transition adaptation cycle:
   - `replay_ingestion_ms`: ingesting 3,000 transitions + provenance/metadata + continuity cache invalidation
   - `wm_only_update_ms`: N steps of WM-only adaptation (amortized + total)
   - `conservative_actor_update_ms`: M steps of conservative Actor-Critic update
   - `validation_ms`: held-out WM rollout / safety / fall-rate validation gate
   - `checkpoint_and_onnx_export_ms`: atomic checkpoint save + 3-model ONNX export & parity check
   - `end_to_end_adaptation_s`: total wall-clock from new-data arrival to deployable updated policy.
