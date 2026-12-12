from __future__ import annotations
import importlib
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

_TRAINER_NAMES = {
    'ContinualBPTTCfg', 'ContinualWMCfg', 'compute_provenance_weights',
    'eval_wm_horizons', 'rollout_wm_slow_fast', 'save_continual_checkpoint',
    'train_anchored_bptt', 'train_continual_wm',
}

def __getattr__(name: str):
    if name in _TRAINER_NAMES:
        _tr = importlib.import_module('q1_supermimic.continual.trainer')
        return getattr(_tr, name)
    raise AttributeError(f'module q1_supermimic.continual has no attribute {name!r}')
