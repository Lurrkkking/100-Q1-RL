"""Repaired Fleet V3 Continual Learning package (unified on main/10500 codebase).

Provides:
  - Canonical PRE-step ExperiencePool (`state[t], action[t] -> state[t+1]`) with
    explicit `step_convention` tracking and an explicit compatibility adapter for
    legacy POST-step archives.
  - Provenance-aware WM trainer (`SIM_GT` 0.01 m, `REAL_MOCAP` 0.05 m, `REAL_EST` 0.05 m)
    with full confidence/validity weighting across all loss terms.
  - Anchored BPTT trainer with optional dual-pool (SIM + REAL) action anchoring,
    intermediate Actor checkpoints, and proper Critic write-back.
  - Single-source transition builders and WM->BPTT admission gate diagnostics.
"""
from q1_supermimic.continual.pool import (
    PROVENANCE_IDS,
    PROVENANCE_REAL_EST,
    PROVENANCE_REAL_MOCAP,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_POST,
    STEP_CONVENTION_PRE,
    ExperiencePool,
    adapt_post_step_dict,
    build_pool_from_dict,
    build_pool_from_npz_sessions,
    extract_bptt_starts,
    extract_wm_windows,
    sample_bptt_starts,
    sample_wm_slice,
)
from q1_supermimic.continual.trainer import (
    ContinualBPTTCfg,
    ContinualWMCfg,
    rollout_wm_slow_fast,
    train_anchored_bptt,
    train_continual_wm,
)

__all__ = [
    "STEP_CONVENTION_PRE",
    "STEP_CONVENTION_POST",
    "PROVENANCE_SIM_GT",
    "PROVENANCE_REAL_MOCAP",
    "PROVENANCE_REAL_EST",
    "PROVENANCE_IDS",
    "ExperiencePool",
    "adapt_post_step_dict",
    "build_pool_from_dict",
    "build_pool_from_npz_sessions",
    "extract_wm_windows",
    "extract_bptt_starts",
    "sample_wm_slice",
    "sample_bptt_starts",
    "ContinualWMCfg",
    "ContinualBPTTCfg",
    "rollout_wm_slow_fast",
    "train_continual_wm",
    "train_anchored_bptt",
]
