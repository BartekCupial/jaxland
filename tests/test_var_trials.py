"""Unit tests for variable per-episode trial counts K in [num_trials_min, num_trials_max]."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from agents.meta_rl import MetaRLXLandWrapper, generate_task_pool
from agents.wrappers import make_fast_env_config


def test_generate_task_pool_variable_num_trials() -> None:
    cfg = make_fast_env_config(shadows=False)
    pool = generate_task_pool(
        jax.random.PRNGKey(0),
        pool_size=64,
        meta_suite="procedural_full",
        split="train",
        cfg=cfg,
        num_trials=6,
        num_trials_min=1,
        num_trials_max=6,
        trial_steps=50,
        min_chain_len=0,
        max_chain_len=3,
        max_distractors=2,
        max_dead_ends=1,
    )
    ks = np.asarray(pool.num_trials)
    assert ks.shape == (64,)
    assert int(ks.min()) >= 1 and int(ks.max()) <= 6
    assert len(set(ks.tolist())) >= 4  # spans multiple trial counts in 1..6


def test_wrapper_variable_num_trials_termination_and_mask() -> None:
    cfg = make_fast_env_config(shadows=False)
    base_pool = generate_task_pool(
        jax.random.PRNGKey(1),
        pool_size=4,
        meta_suite="procedural_full",
        split="train",
        cfg=cfg,
        num_trials=6,
        trial_steps=3,
        min_chain_len=0,
        max_chain_len=1,
        max_distractors=1,
        max_dead_ends=0,
    )
    ks = jnp.array([1, 2, 4, 6], dtype=jnp.int32)
    pool = base_pool.replace(num_trials=ks)
    wrapper = MetaRLXLandWrapper(pool, cfg=cfg, num_trials=6, backend="jax")

    ws, _ = wrapper.reset_exact_tasks(pool, jax.random.split(jax.random.PRNGKey(2), 4))
    noop = jnp.tile(jnp.array([0, 0, 2, 1, 0, 0], dtype=jnp.int32), (4, 1))

    ep_done_steps = [-1, -1, -1, -1]
    seen_masks = [None, None, None, None]
    rng = jax.random.PRNGKey(3)
    for step_idx in range(1, 19):
        rng, k_step = jax.random.split(rng)
        ws, _, _, rl_d, info = wrapper.step_vec(ws, noop, jax.random.split(k_step, 4))
        ep_d = np.asarray(info["returned_episode"])
        t_mask = np.asarray(info["returned_trial_mask"])
        for b in range(4):
            if ep_d[b] and ep_done_steps[b] == -1:
                ep_done_steps[b] = step_idx
                seen_masks[b] = t_mask[b].copy()
                assert bool(np.asarray(rl_d)[b]) is True

    # Each task terminates at exact K_b * trial_steps (3, 6, 12, 18) with exact active trial mask
    assert ep_done_steps == [3, 6, 12, 18]
    for b, k_val in enumerate([1, 2, 4, 6]):
        expected = np.arange(6) < k_val
        np.testing.assert_array_equal(seen_masks[b], expected)
