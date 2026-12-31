"""PureJaxRL-faithful PPO-RNN training, sweep, and physics-exploit hunting for XLandEnv."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ACTION_HEAD_NAMES": ("agents.networks", "ACTION_HEAD_NAMES"),
    "ActorCriticRNN": ("agents.networks", "ActorCriticRNN"),
    "MultiCategorical": ("agents.networks", "MultiCategorical"),
    "ScannedRNN": ("agents.networks", "ScannedRNN"),
    "PPOConfig": ("agents.ppo_rnn", "PPOConfig"),
    "RunnerState": ("agents.ppo_rnn", "RunnerState"),
    "Transition": ("agents.ppo_rnn", "Transition"),
    "build_wrapper_and_network": ("agents.ppo_rnn", "build_wrapper_and_network"),
    "make_train": ("agents.ppo_rnn", "make_train"),
    "make_train_chunked": ("agents.ppo_rnn", "make_train_chunked"),
    "make_train_step": ("agents.ppo_rnn", "make_train_step"),
    "record_eval_gif": ("agents.ppo_rnn", "record_eval_gif"),
    "run_training": ("agents.ppo_rnn", "run_training"),
    "SingleTrialWrapperState": ("agents.wrappers", "SingleTrialWrapperState"),
    "SingleTrialXLandWrapper": ("agents.wrappers", "SingleTrialXLandWrapper"),
    "make_fast_env_config": ("agents.wrappers", "make_fast_env_config"),
    "make_fixed_task": ("agents.wrappers", "make_fixed_task"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module 'agents' has no attribute {name!r}")


__all__ = sorted(_EXPORTS.keys())
