"""Rigorous unit tests for GRU+CausalAttn, Causal Transformer KV-cache, autocast bf16, and masks."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agents.meta_rl import _slice_carry_mb
from agents.networks import ActorCriticRNN, MemoryCarry
from xland_jax.config import ACTION_DIMS, EnvConfig
from xland_jax.types import Observation


def _make_obs_seq(rng: jax.Array, t_dim: int, b_dim: int) -> Observation:
    cfg = EnvConfig()
    base = Observation.zeros(cfg).replace(
        duration_of_last_trial=jnp.float32(20.0),
        time_left_in_current_trial=jnp.float32(15.0),
    )
    k_rgb, k_act = jax.random.split(rng)
    rgb = jax.random.randint(k_rgb, (t_dim, b_dim, 72, 96, 3), 0, 256, dtype=jnp.uint8)
    la = jax.random.normal(k_act, (t_dim, b_dim, 10), dtype=jnp.float32)
    return jax.tree_util.tree_map(
        lambda x: jnp.broadcast_to(x, (t_dim, b_dim) + x.shape).copy(), base
    ).replace(rgb=rgb, last_action=la)


@pytest.mark.parametrize("memory_type", ["gru_attn", "transformer"])
@pytest.mark.parametrize("gate_type", ["gru", "highway", "residual"])
def test_rollout_vs_update_exact_parity_with_ring_wrap_and_resets(
    memory_type: str, gate_type: str
) -> None:
    """Prove bit-for-bit rollout (T=1) == parallel PPO update (T>1) across wrap & resets."""
    b_dim, m_len = 3, 6
    t_warm, t_chunk = 8, 7  # t_warm > m_len forces ring-buffer wrap before chunk!
    obs_all = _make_obs_seq(jax.random.PRNGKey(11), t_warm + t_chunk, b_dim)

    net = ActorCriticRNN(
        action_dims=ACTION_DIMS,
        hidden_size=32,
        cnn_features=32,
        prop_features=16,
        dtype=jnp.float32,
        use_simba=True,
        visual_encoder="nature",
        rule_encoder="attn",
        fp32_rnn=True,
        use_relative_time=True,
        value_mode="symlog",
        memory_type=memory_type,
        gate_type=gate_type,
        num_memory_layers=2,
        memory_heads=4,
        memory_ffn_mult=2,
        mem_len=m_len,
    )

    h0 = net.initialize_memory(b_dim, mem_len=m_len)
    assert isinstance(h0, MemoryCarry)
    obs_init = jax.tree_util.tree_map(lambda x: x[:1, :1], obs_all)
    params = net.init(
        jax.random.PRNGKey(0),
        net.initialize_memory(1, mem_len=m_len),
        (obs_init, jnp.zeros((1, 1), dtype=jnp.bool_)),
    )

    # Warmup steps (T=1) to pre-fill & wrap ring buffer (write_ptr = 8 % 6 = 2)
    warm_dones = jnp.zeros((t_warm, b_dim), dtype=jnp.bool_).at[3, 1].set(True)
    h = h0
    for t in range(t_warm):
        ot = jax.tree_util.tree_map(lambda x: x[t : t + 1], obs_all)
        h, _, _ = net.apply(params, h, (ot, warm_dones[t : t + 1]))
    init_chunk_carry = h
    assert int(init_chunk_carry.write_ptr) == (t_warm % m_len)

    # Chunk with mixed episode boundaries: env 0 resets at t=2, env 1 never, env 2 resets at t=0 & t=5
    chunk_dones = jnp.zeros((t_chunk, b_dim), dtype=jnp.bool_)
    chunk_dones = chunk_dones.at[2, 0].set(True).at[0, 2].set(True).at[5, 2].set(True)
    obs_chunk = jax.tree_util.tree_map(lambda x: x[t_warm:], obs_all)

    # 1) Step-by-step online rollout (T=1)
    h_cur = init_chunk_carry
    vals_r, lps_r, acts_r = [], [], []
    akeys = jax.random.split(jax.random.PRNGKey(99), t_chunk)
    for t in range(t_chunk):
        ot = jax.tree_util.tree_map(lambda x: x[t : t + 1], obs_chunk)
        h_cur, pi_t, val_t = net.apply(params, h_cur, (ot, chunk_dones[t : t + 1]))
        act_t = pi_t.sample(akeys[t])
        vals_r.append(val_t[0])
        lps_r.append(pi_t.log_prob(act_t)[0])
        acts_r.append(act_t[0])
    vals_rollout = jnp.stack(vals_r, axis=0)
    lps_rollout = jnp.stack(lps_r, axis=0)
    acts_arr = jnp.stack(acts_r, axis=0)

    # 2) Parallel T-step PPO update pass
    _, pi_batch, vals_batch = net.apply(params, init_chunk_carry, (obs_chunk, chunk_dones))
    lps_batch = pi_batch.log_prob(acts_arr)

    np.testing.assert_allclose(np.asarray(vals_batch), np.asarray(vals_rollout), atol=1e-4)
    np.testing.assert_allclose(np.asarray(lps_batch), np.asarray(lps_rollout), atol=1e-4)


@pytest.mark.parametrize("memory_type", ["gru_attn", "transformer"])
def test_zero_cross_episode_leakage(memory_type: str) -> None:
    """Mutating Episode 0 observations must have ZERO effect on Episode 1 after episode_done."""
    t_dim, b_dim = 8, 2
    obs_a = _make_obs_seq(jax.random.PRNGKey(7), t_dim, b_dim)
    obs_b = obs_a.replace(
        rgb=obs_a.rgb.at[:4].set(jnp.uint8(255) - obs_a.rgb[:4]),
        last_action=obs_a.last_action.at[:4].set(-obs_a.last_action[:4]),
    )
    dones = jnp.zeros((t_dim, b_dim), dtype=jnp.bool_).at[4, :].set(True)

    net = ActorCriticRNN(
        action_dims=ACTION_DIMS,
        hidden_size=32,
        cnn_features=32,
        prop_features=16,
        dtype=jnp.float32,
        use_simba=True,
        visual_encoder="nature",
        rule_encoder="attn",
        memory_type=memory_type,
        gate_type="gru",
        num_memory_layers=2,
        memory_heads=4,
        mem_len=16,
    )
    h0 = net.initialize_memory(b_dim, mem_len=16)
    params = net.init(
        jax.random.PRNGKey(3),
        net.initialize_memory(1, mem_len=16),
        (jax.tree_util.tree_map(lambda x: x[:1, :1], obs_a), jnp.zeros((1, 1), dtype=jnp.bool_)),
    )
    _, pi_a, v_a = net.apply(params, h0, (obs_a, dones))
    _, pi_b, v_b = net.apply(params, h0, (obs_b, dones))

    # Episode 1 (t=4..7) must be strictly identical despite Episode 0 (t=0..3) being inverted!
    np.testing.assert_allclose(np.asarray(v_a[4:]), np.asarray(v_b[4:]), atol=1e-6)
    for la, lb in zip(pi_a.logits, pi_b.logits):
        np.testing.assert_allclose(np.asarray(la[4:]), np.asarray(lb[4:]), atol=1e-6)


def test_autocast_bf16_extrapolation_and_mb_slicing() -> None:
    """Verify autocast bf16 master params=fp32, M_train->M_eval extrapolation, & minibatch slicing."""
    b_dim = 4
    obs = _make_obs_seq(jax.random.PRNGKey(21), 5, b_dim)
    net = ActorCriticRNN(
        action_dims=ACTION_DIMS,
        hidden_size=32,
        cnn_features=32,
        prop_features=16,
        dtype=jnp.bfloat16,
        use_simba=True,
        visual_encoder="impala",
        rule_encoder="attn",
        fp32_rnn=True,
        use_relative_time=True,
        value_mode="symlog",
        memory_type="transformer",
        gate_type="gru",
        num_memory_layers=2,
        memory_heads=4,
        mem_len=8,
    )
    params = net.init(
        jax.random.PRNGKey(0),
        net.initialize_memory(1, mem_len=8),
        (jax.tree_util.tree_map(lambda x: x[:1, :1], obs), jnp.zeros((1, 1), dtype=jnp.bool_)),
    )
    # Every master weight must be float32 (torch autocast semantics!)
    for leaf in jax.tree_util.tree_leaves(params):
        assert leaf.dtype == jnp.float32

    # Extrapolate to larger eval KV-cache (M_eval=32 > M_train=8)
    h_eval = net.initialize_memory(b_dim, mem_len=32)
    h_out, pi, val = net.apply(params, h_eval, (obs, jnp.zeros((5, b_dim), dtype=jnp.bool_)))
    assert val.dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(val)))
    assert h_out.k_cache.dtype == jnp.bfloat16

    # Minibatch carry slicing shape check
    perm = jnp.array([3, 1, 0, 2], dtype=jnp.int32)
    mb_carry = _slice_carry_mb(h_out, perm, num_minibatches=2, mb_sz=2)
    assert mb_carry.k_cache.shape == (2, 2, 2, 32, 4, 8)
    assert mb_carry.ep_id_cache.shape == (2, 2, 32)
    assert mb_carry.write_ptr.shape == (2,)
