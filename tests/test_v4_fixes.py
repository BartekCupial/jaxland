"""Unit tests for v4 critical fixes (A2 touching, A4 trial-reset, B1 RuleTransformer, B2 IMPALA, B4 fp32/symlog)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agents.networks import (
    ActorCriticRNN,
    ScannedRNN,
    _ImpalaVisualEncoder,
    _RuleTransformerEncoder,
    symexp,
    symlog,
)
from xland_jax.config import ACTION_DIMS, EnvConfig
from xland_jax.env import XLandEnv
from xland_jax.types import (
    COLOR_PURPLE,
    COLOR_YELLOW,
    Observation,
    RuleSet,
    TaskSpec,
    WorldTopology,
)


def test_symlog_symexp_roundtrip_and_monotonicity() -> None:
    vals = jnp.array([-80.0, -13.33, -1.0, 0.0, 0.5, 13.33, 53.33, 80.0], dtype=jnp.float32)
    rt = symexp(symlog(vals))
    np.testing.assert_allclose(np.asarray(rt), np.asarray(vals), atol=1e-4)
    diffs = np.diff(np.asarray(symlog(vals)))
    assert np.all(diffs > 0.0)


def test_rule_transformer_permutation_invariance_and_zero_rules() -> None:
    enc = _RuleTransformerEncoder(output_dim=256, dtype=jnp.float32)
    goal0 = jnp.array([[[0, 3, 5, 0, 4, 3]]], dtype=jnp.int32)
    rules = jnp.zeros((1, 1, 16, 26), dtype=jnp.int32)
    rules = rules.at[0, 0, 0, :6].set(jnp.array([0, 1, 2, 1, 3, 2]))
    rules = rules.at[0, 0, 0, 18:20].set(jnp.array([4, 3]))
    rules = rules.at[0, 0, 1, :6].set(jnp.array([0, 2, 3, 1, 2, 3]))
    rules = rules.at[0, 0, 1, 18:20].set(jnp.array([2, 1]))
    rules_perm = rules.at[0, 0, 0].set(rules[0, 0, 1]).at[0, 0, 1].set(rules[0, 0, 0])
    rules_zero = jnp.zeros_like(rules)

    params = enc.init(jax.random.PRNGKey(0), goal0, rules)
    y1 = enc.apply(params, goal0, rules)
    y2 = enc.apply(params, goal0, rules_perm)
    y0 = enc.apply(params, goal0, rules_zero)
    assert y1.shape == (1, 1, 256)
    np.testing.assert_allclose(np.asarray(y1), np.asarray(y2), atol=1e-5)
    assert np.all(np.isfinite(np.asarray(y0)))


def test_v4_actor_critic_impala_attn_fp32_rnn_relative_time() -> None:
    cfg = EnvConfig()
    obs0 = Observation.zeros(cfg).replace(
        duration_of_last_trial=jnp.float32(20.0),
        time_left_in_current_trial=jnp.float32(20.0),
    )
    obs_tb = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (3, 2) + x.shape).copy(), obs0)
    dones = jnp.zeros((3, 2), dtype=jnp.bool_)
    h0 = ScannedRNN.initialize_carry(2, 64)

    net = ActorCriticRNN(
        action_dims=ACTION_DIMS,
        hidden_size=64,
        cnn_features=64,
        prop_features=32,
        dtype=jnp.float32,
        use_simba=True,
        visual_encoder="impala",
        rule_encoder="attn",
        fp32_rnn=True,
        use_relative_time=True,
        value_mode="symlog",
    )
    params = net.init(jax.random.PRNGKey(42), h0, (obs_tb, dones))
    h1, pi, val = net.apply(params, h0, (obs_tb, dones))
    assert h1.shape == (2, 64)
    assert val.shape == (3, 2)
    assert np.all(np.isfinite(np.asarray(val)))
    assert pi.sample(jax.random.PRNGKey(1)).shape == (3, 2, 6)


def test_reset_trial_preserves_last_reward_and_action() -> None:
    cfg = EnvConfig()
    env = XLandEnv(cfg)
    st0, _ = env.reset_episode(jax.random.PRNGKey(0))
    st_end = st0.replace(
        last_reward=jnp.float32(4.0 / 30.0),
        last_action=jnp.arange(cfg.last_action_dim, dtype=jnp.float32),
    )
    st_next = env.reset_trial_state(st_end, jax.random.PRNGKey(1))
    assert float(st_next.last_reward) == pytest.approx(4.0 / 30.0, rel=1e-6)
    np.testing.assert_allclose(np.asarray(st_next.last_action), np.asarray(st_end.last_action))
    assert int(st_next.trial_idx) == 1
    assert int(st_next.trial_step) == 0


def test_intraloop_touching_fires_on_glancing_sphere_impact() -> None:
    cfg = EnvConfig()
    env = XLandEnv(cfg)
    topo = WorldTopology.zeros(cfg)
    ax, ay = cfg.arena_size_xy
    bp = np.zeros((cfg.max_terrain_boxes, 3), dtype=np.float32)
    bs = np.zeros((cfg.max_terrain_boxes, 3), dtype=np.float32)
    ba = np.zeros((cfg.max_terrain_boxes,), dtype=bool)
    bp[0] = [ax * 0.5, ay * 0.5, -0.5]
    bs[0] = [ax * 0.5, ay * 0.5, 0.5]
    ba[0] = True
    topo = topo.replace(
        box_pos=jnp.asarray(bp),
        box_size=jnp.asarray(bs),
        box_active=jnp.asarray(ba),
        spawn_pos=jnp.array([5.0, 8.0, 0.6], dtype=jnp.float32),
    )
    s0 = cfg.pool.sphere_slice.start
    init_pos = np.zeros((cfg.max_objects, 3), dtype=np.float32)
    init_col = np.zeros((cfg.max_objects,), dtype=np.int32)
    init_act = np.zeros((cfg.max_objects,), dtype=bool)
    init_pos[s0] = [6.3, 8.0, 0.30]
    init_col[s0] = COLOR_YELLOW
    init_act[s0] = True
    init_pos[s0 + 1] = [8.2, 8.15, 0.30]
    init_col[s0 + 1] = COLOR_PURPLE
    init_act[s0 + 1] = True
    task = TaskSpec(
        topology=topo,
        rules=RuleSet.zeros(cfg),
        init_obj_pos=jnp.asarray(init_pos),
        init_obj_shape=jnp.asarray(cfg.pool.slot_shapes(), dtype=jnp.int32),
        init_obj_color=jnp.asarray(init_col),
        init_obj_frozen=jnp.zeros((cfg.max_objects,), dtype=bool),
        init_obj_active=jnp.asarray(init_act),
        trial_steps=jnp.int32(100),
        num_trials=jnp.int32(1),
    )
    st = env.reset_episode_state(jax.random.PRNGKey(0), task=task).replace(
        player_yaw=jnp.float32(0.0), player_pitch=jnp.float32(-0.42)
    )
    p_cur, h_cur, _, _, _ = env.backend.step_physics(
        st.physics_state, task, st.obj_active, st.obj_frozen,
        st.player_yaw, st.player_pitch, jnp.array([0, 0, 2, 1, 0, 1], dtype=jnp.int32),
        st.held_obj_idx, cfg,
    )
    assert int(h_cur) == s0
    touched = False
    for s in range(4):
        act = jnp.array([0, 0, 2, 1, 0, 3 if s == 0 else 0], dtype=jnp.int32)
        p_cur, h_cur, _, _, sd = env.backend.step_physics(
            p_cur, task, st.obj_active, st.obj_frozen,
            jnp.float32(0.0), jnp.float32(-0.22), act, h_cur, cfg,
        )
        if float(sd[s0, s0 + 1]) <= cfg.touching_threshold:
            touched = True
            break
    assert touched, "Glancing sphere-sphere impact failed to trigger intra-step touching <= 1mm"
