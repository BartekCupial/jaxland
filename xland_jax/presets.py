"""Canonical procedural difficulty presets (XLand-Easy through XLand-Extreme) for JaxLand (`xland-jax`).

DeepMind's AdA (arXiv:2301.07608) documented the XLand 2.0 world-generation
primitives rather than a fixed static training distribution (as AdA relied on
dynamic PLR curricula). These version-pinned presets provide a clean, unified
difficulty ladder using the exact same ``generate_task`` procedural engine and
physics/termination contract across every tier.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from xland_jax.config import EnvConfig
from xland_jax.tasks import generate_task
from xland_jax.types import TaskSpec

TIER_PRESETS: dict[str, dict[str, Any]] = {
    "d1_light": {
        "meta_suite": "procedural_full",
        "num_trials": 6,
        "num_trials_min": 1,
        "num_trials_max": 6,
        "trial_steps": 100,
        "min_chain_len": 0,
        "max_chain_len": 3,
        "branch_prob": 0.15,
        "hiding_mode": "uniform",
        "max_distractors": 2,
        "max_dead_ends": 1,
        "obj_obj_rule_prob": 0.35,
        "goal_profile": "ada_v2",
        "spawn_spread_mode": "full",
        "filter_de_hazards": True,
    },
    "d2_medium": {
        "meta_suite": "procedural_full",
        "num_trials": 6,
        "num_trials_min": 1,
        "num_trials_max": 6,
        "trial_steps": 100,
        "min_chain_len": 0,
        "max_chain_len": 3,
        "branch_prob": 0.30,
        "hiding_mode": "uniform",
        "max_distractors": 5,
        "max_dead_ends": 2,
        "obj_obj_rule_prob": 0.45,
        "goal_profile": "ada_v2",
        "spawn_spread_mode": "full",
        "filter_de_hazards": True,
    },
    "d3_hard": {
        "meta_suite": "procedural_full",
        "num_trials": 6,
        "num_trials_min": 1,
        "num_trials_max": 6,
        "trial_steps": 100,
        "min_chain_len": 0,
        "max_chain_len": 3,
        "branch_prob": 0.40,
        "hiding_mode": "uniform",
        "max_distractors": 7,
        "max_dead_ends": 3,
        "obj_obj_rule_prob": 0.60,
        "goal_profile": "ada_v2",
        "spawn_spread_mode": "full",
        "filter_de_hazards": True,
    },
    "d4_full": {
        "meta_suite": "procedural_full",
        "num_trials": 6,
        "num_trials_min": 1,
        "num_trials_max": 6,
        "trial_steps": 150,
        "min_chain_len": 0,
        "max_chain_len": 4,
        "branch_prob": 0.50,
        "hiding_mode": "uniform",
        "max_distractors": 10,
        "max_dead_ends": 4,
        "obj_obj_rule_prob": 0.50,
        "goal_profile": "ada_v2",
        "spawn_spread_mode": "full",
        "filter_de_hazards": True,
    },
}


TIER_ALIASES: dict[str, str] = {
    "xland-easy": "d1_light",
    "xland_easy": "d1_light",
    "easy": "d1_light",
    "xland-medium": "d2_medium",
    "xland_medium": "d2_medium",
    "medium": "d2_medium",
    "xland-hard": "d3_hard",
    "xland_hard": "d3_hard",
    "hard": "d3_hard",
    "xland-extreme": "d4_full",
    "xland_extreme": "d4_full",
    "extreme": "d4_full",
}


def resolve_tier_name(tier: str) -> str:
    """Resolve canonical or public alias (e.g. ``XLand-Easy`` -> ``d1_light``)."""
    key = str(tier).strip().lower()
    canonical = TIER_ALIASES.get(key, key)
    if canonical not in TIER_PRESETS:
        valid = tuple(TIER_PRESETS.keys()) + ("XLand-Easy", "XLand-Medium", "XLand-Hard", "XLand-Extreme")
        raise ValueError(f"Unknown tier {tier!r}. Choose from {valid}.")
    return canonical


def generate_preset_task(
    key: jax.Array,
    tier: str = "d3_hard",
    *,
    split: str = "train",
    cfg: EnvConfig | None = None,
    sample_num_trials: bool = False,
) -> TaskSpec:
    """Generate a single procedural XLand 2.0 task from a canonical preset."""
    canonical = resolve_tier_name(tier)
    p = TIER_PRESETS[canonical]
    k_task, k_nt = jax.random.split(key)
    task = generate_task(
        k_task,
        split=split,
        cfg=cfg,
        min_chain_len=int(p["min_chain_len"]),
        max_chain_len=int(p["max_chain_len"]),
        branch_prob=float(p["branch_prob"]),
        hiding_mode=str(p["hiding_mode"]),
        max_distractors=int(p["max_distractors"]),
        max_dead_ends=int(p["max_dead_ends"]),
        goal_profile=str(p["goal_profile"]),
        spawn_spread_mode=str(p["spawn_spread_mode"]),
        obj_obj_rule_prob=float(p["obj_obj_rule_prob"]),
    )
    if sample_num_trials and int(p["num_trials_max"]) > int(p["num_trials_min"]):
        nt = jax.random.randint(
            k_nt, (), int(p["num_trials_min"]), int(p["num_trials_max"]) + 1, dtype=jnp.int32
        )
    else:
        nt = jnp.int32(p["num_trials"])
    return task.replace(num_trials=nt, trial_steps=jnp.int32(p["trial_steps"]))
