"""Unit and JAX transform tests for M1 foundation contracts (types, config, physics protocol)."""

from __future__ import annotations

import dataclasses
from dataclasses import FrozenInstanceError
from functools import partial
import math

import jax
import jax.numpy as jnp
import pytest

import xland_jax
from xland_jax import config, types
from xland_jax.config import (
    ACTION_DIMS,
    AGENT_HZ,
    DT_AGENT,
    DT_PHYSICS,
    GRID_SIZE,
    HEIGHT_STEP,
    LAST_ACTION_DIM,
    MAX_GRIP_FORCE,
    MAX_HEIGHT_LEVEL,
    MAX_OBJECTS,
    MAX_RAMPS,
    MAX_REACH,
    MAX_RULES,
    MAX_SPAWNS_PER_RULE,
    MAX_TERRAIN_BOXES,
    NEAR_THRESHOLD,
    PHYSICS_HZ,
    PHYSICS_SUBSTEPS,
    TILE_SIZE,
    TOUCHING_THRESHOLD,
    EnvConfig,
    PoolConfig,
    RenderConfig,
)
from xland_jax.physics import PhysicsBackend
from xland_jax.types import (
    COLOR_BLACK,
    COLOR_HIDDEN,
    COLOR_NAMES,
    COLOR_NONE,
    COLOR_PURPLE,
    COLOR_YELLOW,
    HIDDEN_OBJ_1,
    HIDDEN_OBJ_2,
    HIDDEN_OBJ_3,
    HIDDEN_OBJ_4,
    HIDDEN_OBJ_5,
    HIDDEN_OBJ_6,
    HIDDEN_OBJ_7,
    HIDDEN_OBJ_8,
    HIDDEN_OBJ_9,
    HIDDEN_OBJ_10,
    HIDDEN_OBJ_11,
    HIDDEN_OBJ_12,
    HIDDEN_OBJ_13,
    HIDDEN_OBJ_14,
    HIDDEN_OBJ_15,
    HIDDEN_OBJ_16,
    HIDDEN_OBJ_TOKENS,
    HIDDEN_PRED_1,
    HIDDEN_PRED_2,
    HIDDEN_PRED_3,
    HIDDEN_PRED_4,
    HIDDEN_PRED_5,
    HIDDEN_PRED_6,
    HIDDEN_PRED_7,
    HIDDEN_PRED_8,
    HIDDEN_PRED_9,
    HIDDEN_PRED_10,
    HIDDEN_PRED_11,
    HIDDEN_PRED_12,
    HIDDEN_PRED_13,
    HIDDEN_PRED_14,
    HIDDEN_PRED_15,
    HIDDEN_PRED_16,
    HIDDEN_PRED_TOKENS,
    NUM_COLOR_TOKENS,
    NUM_PRED_TOKENS,
    NUM_SHAPE_TOKENS,
    PHYSICAL_COLORS,
    PHYSICAL_SHAPES,
    PRED_HIDDEN_PRED_BASE,
    PRED_HIDDEN_RULE,
    PRED_HOLD,
    PRED_NAMES,
    PRED_NEAR,
    PRED_NONE,
    PRED_SEE,
    PRED_TOUCHING,
    SHAPE_CUBE,
    SHAPE_HIDDEN_OBJ_BASE,
    SHAPE_HIDDEN_RULE,
    SHAPE_NAMES,
    SHAPE_NONE,
    SHAPE_PLAYER,
    SHAPE_PLAYER_1,
    SHAPE_PLAYER_2,
    SHAPE_PYRAMID,
    SHAPE_SPHERE,
    SHAPE_WALL,
    EnvState,
    Observation,
    PhysicsState,
    RuleSet,
    TaskSpec,
    WorldTopology,
    hidden_obj_token,
    hidden_pred_token,
)


# =============================================================================
# Helper Builders for Heterogeneous Batch Testing
# =============================================================================
def _make_world_topology(idx: int) -> WorldTopology:
    grid_heights = (jnp.arange(11 * 11, dtype=jnp.int32).reshape(11, 11) + idx) % 4
    box_pos = jnp.full((48, 3), float(idx) + 0.5, dtype=jnp.float32)
    box_size = jnp.full((48, 3), 0.75 + 0.1 * idx, dtype=jnp.float32)
    box_color = jnp.full((48, 3), 0.1 * (idx + 1), dtype=jnp.float32)
    box_active = jnp.arange(48) < (idx % 5 + 1)

    ramp_pos = jnp.full((16, 3), float(idx) + 1.0, dtype=jnp.float32)
    ramp_yaw = jnp.full((16,), 0.25 * idx, dtype=jnp.float32)
    ramp_size = jnp.full((16, 3), 0.5 + 0.05 * idx, dtype=jnp.float32)
    ramp_color = jnp.full((16, 3), 0.05 * (idx + 1), dtype=jnp.float32)
    ramp_active = jnp.arange(16) < (idx % 3 + 1)

    spawn_pos = jnp.array([1.5 + idx * 0.2, 2.5 + idx * 0.1, 0.6], dtype=jnp.float32)
    return WorldTopology(
        grid_heights=grid_heights,
        box_pos=box_pos,
        box_size=box_size,
        box_color=box_color,
        box_active=box_active,
        ramp_pos=ramp_pos,
        ramp_yaw=ramp_yaw,
        ramp_size=ramp_size,
        ramp_color=ramp_color,
        ramp_active=ramp_active,
        spawn_pos=spawn_pos,
    )


def _make_rule_set(idx: int) -> RuleSet:
    goal = jnp.array([idx % 2, 1 + (idx % 4), 2, 1, 3, 2], dtype=jnp.int32)
    rule_cond = (jnp.arange(16 * 6, dtype=jnp.int32).reshape(16, 6) + idx) % 5
    rule_spawns = (jnp.arange(16 * 4 * 2, dtype=jnp.int32).reshape(16, 4, 2) + idx) % 4
    rule_active = jnp.arange(16) < (idx % 6 + 1)
    rule_consume_frozen = (jnp.arange(16) + idx) % 4 == 0
    obs_rules_masked = (jnp.arange(16 * 26, dtype=jnp.int32).reshape(16, 26) + idx) % 24
    return RuleSet(
        goal=goal,
        rule_cond=rule_cond,
        rule_spawns=rule_spawns,
        rule_active=rule_active,
        rule_consume_frozen=rule_consume_frozen,
        obs_rules_masked=obs_rules_masked,
    )


def _make_task_spec(idx: int) -> TaskSpec:
    cfg = EnvConfig()
    slot_shapes = jnp.array(cfg.pool.slot_shapes(), dtype=jnp.int32)
    init_obj_pos = (
        jnp.arange(24 * 3, dtype=jnp.float32).reshape(24, 3) * 0.1 + float(idx)
    )
    init_obj_color = ((jnp.arange(24, dtype=jnp.int32) + idx) % 3) + 1
    init_obj_frozen = (jnp.arange(24) + idx) % 5 == 0
    init_obj_active = jnp.arange(24) < (4 + (idx % 8))
    return TaskSpec(
        topology=_make_world_topology(idx),
        rules=_make_rule_set(idx),
        init_obj_pos=init_obj_pos,
        init_obj_shape=slot_shapes,
        init_obj_color=init_obj_color,
        init_obj_frozen=init_obj_frozen,
        init_obj_active=init_obj_active,
        trial_steps=jnp.int32(75 + idx * 25),
        num_trials=jnp.int32(1 + (idx % 6)),
    )


def _make_physics_state(idx: int, with_nested_backend: bool = False) -> PhysicsState:
    backend_state = (
        {
            "qpos": jnp.full((32,), float(idx), dtype=jnp.float32),
            "nested": (jnp.arange(4, dtype=jnp.int32) + idx,),
        }
        if with_nested_backend
        else None
    )
    obj_quat = jnp.broadcast_to(
        jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (24, 4)
    ).copy()
    return PhysicsState(
        player_pos=jnp.array([[1.0 + idx, 2.0 + idx, 0.6]], dtype=jnp.float32),
        player_vel=jnp.full((1, 3), 0.1 * idx, dtype=jnp.float32),
        obj_pos=jnp.full((24, 3), float(idx) + 0.25, dtype=jnp.float32),
        obj_quat=obj_quat,
        obj_vel=jnp.full((24, 3), 0.05 * idx, dtype=jnp.float32),
        obj_angvel=jnp.full((24, 3), -0.02 * idx, dtype=jnp.float32),
        backend_state=backend_state,
    )


def _make_env_state(idx: int, with_nested_backend: bool = False) -> EnvState:
    task = _make_task_spec(idx)
    phys = _make_physics_state(idx, with_nested_backend=with_nested_backend)
    return EnvState(
        task=task,
        physics_state=phys,
        obj_shape=task.init_obj_shape,
        obj_active=task.init_obj_active,
        obj_color=task.init_obj_color,
        obj_frozen=task.init_obj_frozen,
        player_yaw=jnp.float32(0.3 * idx),
        player_pitch=jnp.float32(-0.1 * idx),
        held_obj_idx=jnp.int32(idx % 3 - 1),
        hand_distance=jnp.float32(0.1 * idx),
        hand_force=jnp.float32(0.05 * idx),
        last_action=jnp.full((10,), 0.1 * idx, dtype=jnp.float32),
        last_reward=jnp.float32(idx / 30.0),
        trial_step=jnp.int32(idx),
        trial_idx=jnp.int32(idx % 3),
        episode_step=jnp.int32(idx * 2),
        trial_score=jnp.float32(0.5 * idx),
        episode_score=jnp.float32(1.5 * idx),
        rng=jax.random.PRNGKey(idx),
    )


def _make_observation(idx: int) -> Observation:
    return Observation(
        rgb=jnp.full((72, 96, 3), (idx * 17 + 5) % 255, dtype=jnp.uint8),
        is_holding=jnp.int32(idx % 2),
        hand_distance=jnp.float32(0.2 * idx),
        hand_force=jnp.float32(0.1 * idx),
        last_action=jnp.full((10,), 0.05 * idx, dtype=jnp.float32),
        goal_atoms=jnp.full((6, 6), idx % 5, dtype=jnp.int32),
        goal_sop_matrix=jnp.zeros((6, 6), dtype=jnp.int32),
        atom_rewards=jnp.full((6,), 0.1 * idx, dtype=jnp.float32),
        option_rewards=jnp.full((6,), 0.2 * idx, dtype=jnp.float32),
        production_rules=jnp.full((16, 26), idx % 22, dtype=jnp.int32),
        reward=jnp.float32(idx / 30.0),
        trials_remaining=jnp.eye(5, dtype=jnp.float32)[idx % 5],
        more_than_5_trials=jnp.int32(idx % 2),
        time_until_last_trial=jnp.float32(10.0 + idx),
        time_left_in_current_trial=jnp.float32(5.0 + idx),
        duration_of_last_trial=jnp.float32(20.0 + idx),
        duration_of_next_trial=jnp.float32(20.0 if idx % 2 == 0 else 0.0),
    )


def _assert_pytree_equal(a, b) -> None:
    leaves_a, treedef_a = jax.tree_util.tree_flatten(a)
    leaves_b, treedef_b = jax.tree_util.tree_flatten(b)
    assert treedef_a == treedef_b
    assert len(leaves_a) == len(leaves_b)
    for la, lb in zip(leaves_a, leaves_b):
        assert la.shape == lb.shape
        assert la.dtype == lb.dtype
        assert bool(jnp.array_equal(la, lb))


# =============================================================================
# Group 1: Top-level Package Exports, Enum Uniqueness & Exact IDs
# =============================================================================
def test_package_exports() -> None:
    assert xland_jax.__version__ == "0.1.0"
    assert xland_jax.config is config
    assert xland_jax.types is types
    assert xland_jax.PhysicsBackend is PhysicsBackend


def test_enum_ids_and_uniqueness() -> None:
    # Shapes (0..23)
    assert SHAPE_NONE == 0
    assert SHAPE_WALL == 1
    assert SHAPE_CUBE == 2
    assert SHAPE_SPHERE == 3
    assert SHAPE_PYRAMID == 4
    assert SHAPE_PLAYER == 5
    assert SHAPE_PLAYER_1 == 5
    assert SHAPE_PLAYER_2 == 6
    assert SHAPE_PLAYER_1 != SHAPE_PLAYER_2
    assert SHAPE_HIDDEN_RULE == 7
    assert SHAPE_HIDDEN_OBJ_BASE == 8
    assert NUM_SHAPE_TOKENS == 24
    assert PHYSICAL_SHAPES == (SHAPE_WALL, SHAPE_CUBE, SHAPE_SPHERE, SHAPE_PYRAMID)

    hidden_objs = [
        HIDDEN_OBJ_1,
        HIDDEN_OBJ_2,
        HIDDEN_OBJ_3,
        HIDDEN_OBJ_4,
        HIDDEN_OBJ_5,
        HIDDEN_OBJ_6,
        HIDDEN_OBJ_7,
        HIDDEN_OBJ_8,
        HIDDEN_OBJ_9,
        HIDDEN_OBJ_10,
        HIDDEN_OBJ_11,
        HIDDEN_OBJ_12,
        HIDDEN_OBJ_13,
        HIDDEN_OBJ_14,
        HIDDEN_OBJ_15,
        HIDDEN_OBJ_16,
    ]
    assert hidden_objs == list(range(8, 24))
    assert list(HIDDEN_OBJ_TOKENS) == hidden_objs
    for k in range(1, 17):
        assert hidden_obj_token(k) == 7 + k
    with pytest.raises(ValueError):
        hidden_obj_token(0)
    with pytest.raises(ValueError):
        hidden_obj_token(17)

    all_shape_ids = [
        SHAPE_NONE,
        SHAPE_WALL,
        SHAPE_CUBE,
        SHAPE_SPHERE,
        SHAPE_PYRAMID,
        SHAPE_PLAYER_1,
        SHAPE_PLAYER_2,
        SHAPE_HIDDEN_RULE,
        *hidden_objs,
    ]
    assert len(set(all_shape_ids)) == 24
    assert set(all_shape_ids) == set(range(24))
    assert set(SHAPE_NAMES.keys()) == set(range(24))

    # Colors (0..4)
    assert COLOR_NONE == 0
    assert COLOR_BLACK == 1
    assert COLOR_PURPLE == 2
    assert COLOR_YELLOW == 3
    assert COLOR_HIDDEN == 4
    assert NUM_COLOR_TOKENS == 5
    assert PHYSICAL_COLORS == (COLOR_BLACK, COLOR_PURPLE, COLOR_YELLOW)
    color_ids = [COLOR_NONE, COLOR_BLACK, COLOR_PURPLE, COLOR_YELLOW, COLOR_HIDDEN]
    assert len(set(color_ids)) == 5
    assert set(COLOR_NAMES.keys()) == set(range(5))

    # Predicates (0..21)
    assert PRED_NONE == 0
    assert PRED_TOUCHING == 1
    assert PRED_NEAR == 2
    assert PRED_HOLD == 3
    assert PRED_SEE == 4
    assert PRED_HIDDEN_RULE == 5
    assert PRED_HIDDEN_PRED_BASE == 6
    assert NUM_PRED_TOKENS == 22

    hidden_preds = [
        HIDDEN_PRED_1,
        HIDDEN_PRED_2,
        HIDDEN_PRED_3,
        HIDDEN_PRED_4,
        HIDDEN_PRED_5,
        HIDDEN_PRED_6,
        HIDDEN_PRED_7,
        HIDDEN_PRED_8,
        HIDDEN_PRED_9,
        HIDDEN_PRED_10,
        HIDDEN_PRED_11,
        HIDDEN_PRED_12,
        HIDDEN_PRED_13,
        HIDDEN_PRED_14,
        HIDDEN_PRED_15,
        HIDDEN_PRED_16,
    ]
    assert hidden_preds == list(range(6, 22))
    assert list(HIDDEN_PRED_TOKENS) == hidden_preds
    for k in range(1, 17):
        assert hidden_pred_token(k) == 5 + k
    with pytest.raises(ValueError):
        hidden_pred_token(0)
    with pytest.raises(ValueError):
        hidden_pred_token(17)

    all_pred_ids = [
        PRED_NONE,
        PRED_TOUCHING,
        PRED_NEAR,
        PRED_HOLD,
        PRED_SEE,
        PRED_HIDDEN_RULE,
        *hidden_preds,
    ]
    assert len(set(all_pred_ids)) == 22
    assert set(all_pred_ids) == set(range(22))
    assert set(PRED_NAMES.keys()) == set(range(22))

    # Verify jnp.int32 compatibility
    shape_arr = jnp.asarray(all_shape_ids, dtype=jnp.int32)
    color_arr = jnp.asarray(color_ids, dtype=jnp.int32)
    pred_arr = jnp.asarray(all_pred_ids, dtype=jnp.int32)
    assert shape_arr.dtype == jnp.int32
    assert color_arr.dtype == jnp.int32
    assert pred_arr.dtype == jnp.int32


# =============================================================================
# Group 2: Config Defaults, Immutability, Hashability & Invariants
# =============================================================================
def test_config_defaults_and_invariants() -> None:
    assert GRID_SIZE == (11, 11)
    assert TILE_SIZE == 1.5
    assert HEIGHT_STEP == 1.0
    assert MAX_HEIGHT_LEVEL == 3
    assert MAX_TERRAIN_BOXES == 48
    assert MAX_RAMPS == 16
    assert MAX_OBJECTS == 24
    assert MAX_RULES == 16
    assert MAX_SPAWNS_PER_RULE == 4
    assert PHYSICS_HZ == 30.0
    assert PHYSICS_SUBSTEPS == 4
    assert AGENT_HZ == 7.5
    assert math.isclose(DT_PHYSICS, 1.0 / 30.0)
    assert math.isclose(DT_AGENT, 4.0 / 30.0)
    assert TOUCHING_THRESHOLD == 0.001
    assert NEAR_THRESHOLD == 1.0
    assert MAX_REACH == 2.5
    assert MAX_GRIP_FORCE == 200.0
    assert ACTION_DIMS == (3, 3, 5, 3, 2, 4)
    assert LAST_ACTION_DIM == 10

    pool = PoolConfig()
    assert pool.num_cubes == 7
    assert pool.num_spheres == 7
    assert pool.num_pyramids == 5
    assert pool.num_walls == 5
    assert pool.num_cubes + pool.num_spheres + pool.num_pyramids + pool.num_walls == 24
    assert pool.max_objects == 24 == MAX_OBJECTS
    assert pool.cube_slice == slice(0, 7)
    assert pool.sphere_slice == slice(7, 14)
    assert pool.pyramid_slice == slice(14, 19)
    assert pool.wall_slice == slice(19, 24)
    slot_shapes = pool.slot_shapes()
    assert len(slot_shapes) == 24
    assert slot_shapes[pool.cube_slice] == (SHAPE_CUBE,) * 7
    assert slot_shapes[pool.sphere_slice] == (SHAPE_SPHERE,) * 7
    assert slot_shapes[pool.pyramid_slice] == (SHAPE_PYRAMID,) * 5
    assert slot_shapes[pool.wall_slice] == (SHAPE_WALL,) * 5

    render = RenderConfig()
    assert render.obs_height == 72
    assert render.obs_width == 96
    assert render.obs_height * 4 == render.obs_width * 3
    assert render.human_height == 600
    assert render.human_width == 800
    assert render.human_height * 4 == render.human_width * 3
    assert render.topdown_height == 256
    assert render.topdown_width == 256
    assert render.fov_y_deg == 60.0
    assert render.shadows is True
    assert render.sun_dir == (0.4, 0.5, 0.768)
    assert render.max_ray_distance == 60.0
    assert render.eye_height_offset == 0.35

    cfg = EnvConfig()
    assert cfg.grid_size == (11, 11)
    assert cfg.tile_size == 1.5
    assert cfg.arena_size_xy == (16.5, 16.5)
    assert cfg.height_step == 1.0
    assert cfg.max_height_level == 3
    assert cfg.max_terrain_boxes == 48
    assert cfg.max_ramps == 16
    assert cfg.max_objects == 24
    assert cfg.max_rules == 16
    assert cfg.max_spawns_per_rule == 4
    assert cfg.num_players == 1
    assert cfg.physics_hz == 30.0
    assert cfg.physics_substeps == 4
    assert cfg.agent_hz == 7.5
    assert math.isclose(4.0 * cfg.dt_physics, cfg.dt_agent)
    assert math.isclose(cfg.physics_hz / cfg.physics_substeps, cfg.agent_hz)
    assert math.isclose(cfg.dt_physics * cfg.physics_hz, 1.0)
    assert math.isclose(cfg.dt_agent * cfg.agent_hz, 1.0)
    assert cfg.touching_threshold == 0.001
    assert cfg.near_threshold == 1.0
    assert cfg.max_reach == 2.5
    assert cfg.max_grip_force == 200.0
    assert cfg.player_radius == 0.35
    assert cfg.player_height == 1.2
    assert cfg.action_dims == (3, 3, 5, 3, 2, 4)
    assert len(cfg.action_dims) == 6
    assert math.prod(cfg.action_dims) == 1080
    assert cfg.last_action_dim == 10

    # Validation checks
    with pytest.raises(ValueError):
        PoolConfig(num_cubes=-1)
    with pytest.raises(ValueError):
        PoolConfig(num_cubes=0, num_spheres=0, num_pyramids=0, num_walls=0)
    with pytest.raises(ValueError):
        RenderConfig(fov_y_deg=0.0)
    with pytest.raises(ValueError):
        RenderConfig(sun_dir=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        EnvConfig(agent_hz=10.0)
    with pytest.raises(ValueError):
        EnvConfig(min_trial_steps=200, default_trial_steps=100)


def test_config_frozen_immutability() -> None:
    cfg = EnvConfig()
    pool = PoolConfig()
    render = RenderConfig()

    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        cfg.tile_size = 2.0  # type: ignore[misc]
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        pool.num_cubes = 8  # type: ignore[misc]
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        render.obs_height = 64  # type: ignore[misc]


def test_config_hashable_and_jit_static_argnums() -> None:
    cfg1 = EnvConfig()
    cfg2 = EnvConfig()
    cfg_alt = EnvConfig(pool=PoolConfig(max_rules=8))

    assert hash(cfg1) == hash(cfg2)
    assert hash(PoolConfig()) == hash(PoolConfig())
    assert hash(RenderConfig()) == hash(RenderConfig())
    assert len({cfg1, cfg2, cfg_alt}) == 2

    @partial(jax.jit, static_argnums=(1,))
    def compute(x: jax.Array, cfg: EnvConfig) -> jax.Array:
        scale = cfg.max_objects + cfg.pool.num_cubes + cfg.render.obs_height + sum(cfg.action_dims)
        return x * jnp.float32(cfg.dt_agent) + jnp.float32(scale)

    x = jnp.array([1.0, 2.0], dtype=jnp.float32)
    out1 = compute(x, cfg1)
    out2 = compute(x, cfg2)
    assert bool(jnp.allclose(out1, out2))

    cfg_diff = EnvConfig(render=RenderConfig(obs_height=64, obs_width=96))
    out_diff = compute(x, cfg_diff)
    assert not bool(jnp.allclose(out1, out_diff))


# =============================================================================
# Group 3: PyTree Round-Trips & .zeros() / .replace()
# =============================================================================
@pytest.mark.parametrize(
    "builder",
    [
        lambda: _make_world_topology(0),
        lambda: _make_rule_set(1),
        lambda: _make_task_spec(2),
        lambda: _make_physics_state(3, with_nested_backend=False),
        lambda: _make_physics_state(4, with_nested_backend=True),
        lambda: _make_env_state(5, with_nested_backend=False),
        lambda: _make_env_state(6, with_nested_backend=True),
        lambda: _make_observation(7),
    ],
)
def test_pytree_round_trips(builder) -> None:
    obj = builder()
    leaves, treedef = jax.tree_util.tree_flatten(obj)
    assert len(leaves) > 0
    assert all(isinstance(leaf, jax.Array) for leaf in leaves)

    reconstructed = jax.tree_util.tree_unflatten(treedef, leaves)
    assert type(reconstructed) is type(obj)
    _assert_pytree_equal(obj, reconstructed)

    # Also confirm tree_flatten_with_path works cleanly
    paths_and_leaves, _ = jax.tree_util.tree_flatten_with_path(obj)
    assert len(paths_and_leaves) == len(leaves)


def test_zeros_and_replace() -> None:
    cfg = EnvConfig()
    topo = WorldTopology.zeros(cfg)
    rules = RuleSet.zeros(cfg)
    task = TaskSpec.zeros(cfg)
    phys = PhysicsState.zeros(cfg)
    env_state = EnvState.zeros(cfg)
    obs = Observation.zeros(cfg)

    assert topo.grid_heights.shape == (11, 11)
    assert rules.rule_consume_frozen.shape == (16,)
    assert task.init_obj_pos.shape == (24, 3)
    assert phys.backend_state is None
    assert bool(
        jnp.allclose(
            phys.obj_quat,
            jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (24, 4)),
        )
    )
    assert int(env_state.held_obj_idx) == -1
    assert obs.rgb.shape == (72, 96, 3)

    env_state2 = env_state.replace(trial_step=jnp.int32(5))
    assert int(env_state2.trial_step) == 5
    assert int(env_state.trial_step) == 0


# =============================================================================
# Group 4: jax.jit, jax.vmap & jax.lax.scan Compatibility (B = 8)
# =============================================================================
def test_pytree_jit_transforms() -> None:
    @jax.jit
    def transform_topology(t: WorldTopology):
        new_pos = t.box_pos + 1.0
        return t.replace(box_pos=new_pos), jnp.sum(new_pos)

    @jax.jit
    def transform_rules(r: RuleSet):
        new_active = ~r.rule_active
        return r.replace(rule_active=new_active), jnp.sum(new_active.astype(jnp.int32))

    @jax.jit
    def transform_task(ts: TaskSpec):
        new_steps = ts.trial_steps + jnp.int32(1)
        return ts.replace(trial_steps=new_steps), new_steps

    @jax.jit
    def transform_physics(p: PhysicsState):
        new_pos = p.player_pos + 0.5
        return p.replace(player_pos=new_pos), jnp.sum(new_pos)

    @jax.jit
    def transform_env(s: EnvState):
        new_step = s.trial_step + jnp.int32(1)
        return s.replace(trial_step=new_step), s.last_reward + 1.0

    @jax.jit
    def transform_obs(o: Observation):
        new_rgb = (o.rgb + jnp.uint8(1)).astype(jnp.uint8)
        new_rew = o.reward + jnp.float32(0.5)
        return o.replace(rgb=new_rgb, reward=new_rew), new_rew

    pairs = [
        (transform_topology, _make_world_topology(1)),
        (transform_rules, _make_rule_set(1)),
        (transform_task, _make_task_spec(1)),
        (transform_physics, _make_physics_state(1, with_nested_backend=False)),
        (transform_physics, _make_physics_state(1, with_nested_backend=True)),
        (transform_env, _make_env_state(1, with_nested_backend=False)),
        (transform_env, _make_env_state(1, with_nested_backend=True)),
        (transform_obs, _make_observation(1)),
    ]
    for fn, arg in pairs:
        eager_out, eager_scalar = fn.__wrapped__(arg)
        jit_out, jit_scalar = fn(arg)
        _assert_pytree_equal(eager_out, jit_out)
        assert bool(jnp.array_equal(eager_scalar, jit_scalar))


def test_pytree_vmap_and_scan_heterogeneous_batch() -> None:
    B = 8

    def step_topo(t: WorldTopology, offset: jax.Array) -> WorldTopology:
        return t.replace(spawn_pos=t.spawn_pos + offset)

    def step_rules(r: RuleSet, offset: jax.Array) -> RuleSet:
        return r.replace(goal=r.goal + offset.astype(jnp.int32))

    def step_task(ts: TaskSpec, offset: jax.Array) -> TaskSpec:
        return ts.replace(trial_steps=ts.trial_steps + offset.astype(jnp.int32))

    def step_phys(p: PhysicsState, offset: jax.Array) -> PhysicsState:
        return p.replace(player_pos=p.player_pos + offset)

    def step_env(s: EnvState, offset: jax.Array) -> EnvState:
        return s.replace(
            trial_step=s.trial_step + jnp.int32(1),
            episode_score=s.episode_score + offset,
        )

    def step_obs(o: Observation, offset: jax.Array) -> Observation:
        return o.replace(
            rgb=(o.rgb + jnp.uint8(1)).astype(jnp.uint8),
            reward=o.reward + offset,
        )

    builders_and_fns = [
        (_make_world_topology, step_topo),
        (_make_rule_set, step_rules),
        (_make_task_spec, step_task),
        (lambda i: _make_physics_state(i, with_nested_backend=False), step_phys),
        (lambda i: _make_physics_state(i, with_nested_backend=True), step_phys),
        (lambda i: _make_env_state(i, with_nested_backend=False), step_env),
        (lambda i: _make_env_state(i, with_nested_backend=True), step_env),
        (_make_observation, step_obs),
    ]

    offset = jnp.float32(2.0)
    for builder, fn in builders_and_fns:
        instances = [builder(i) for i in range(B)]
        batched = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *instances)

        for leaf in jax.tree_util.tree_leaves(batched):
            assert leaf.shape[0] == B

        vmapped_fn = jax.jit(jax.vmap(fn, in_axes=(0, None)))
        batched_out = vmapped_fn(batched, offset)

        eager_outs = [fn(inst, offset) for inst in instances]
        for b in range(B):
            slice_b = jax.tree_util.tree_map(lambda arr: arr[b], batched_out)
            _assert_pytree_equal(slice_b, eager_outs[b])
            for leaf in jax.tree_util.tree_leaves(slice_b):
                if jnp.issubdtype(leaf.dtype, jnp.floating):
                    assert not bool(jnp.isnan(leaf).any())

    # Verify jax.lax.scan on EnvState with nested backend_state
    init_state = _make_env_state(0, with_nested_backend=True)

    def scan_body(state: EnvState, _x):
        next_phys = state.physics_state.replace(
            backend_state={
                "qpos": state.physics_state.backend_state["qpos"] + 1.0,
                "nested": (state.physics_state.backend_state["nested"][0] + 1,),
            }
        )
        next_state = state.replace(
            physics_state=next_phys,
            trial_step=state.trial_step + jnp.int32(1),
        )
        return next_state, next_state.trial_step

    final_state, steps = jax.lax.scan(scan_body, init_state, None, length=4)
    assert int(final_state.trial_step) == 4
    assert list(steps) == [1, 2, 3, 4]
    assert bool(jnp.allclose(final_state.physics_state.backend_state["qpos"], 4.0))


# =============================================================================
# Group 5: Table C.1 Observation Contract & RuleSet/EnvState Shapes
# =============================================================================
def test_observation_table_c1_contract() -> None:
    expected_fields = {
        "rgb": ((72, 96, 3), jnp.uint8),
        "is_holding": ((), jnp.int32),
        "hand_distance": ((), jnp.float32),
        "hand_force": ((), jnp.float32),
        "last_action": ((10,), jnp.float32),
        "goal_atoms": ((6, 6), jnp.int32),
        "goal_sop_matrix": ((6, 6), jnp.int32),
        "atom_rewards": ((6,), jnp.float32),
        "option_rewards": ((6,), jnp.float32),
        "production_rules": ((16, 26), jnp.int32),
        "reward": ((), jnp.float32),
        "trials_remaining": ((5,), jnp.float32),
        "more_than_5_trials": ((), jnp.int32),
        "time_until_last_trial": ((), jnp.float32),
        "time_left_in_current_trial": ((), jnp.float32),
        "duration_of_last_trial": ((), jnp.float32),
        "duration_of_next_trial": ((), jnp.float32),
    }
    obs_fields = dataclasses.fields(Observation)
    assert len(obs_fields) == 17
    assert {f.name for f in obs_fields} == set(expected_fields.keys())

    obs = Observation.zeros()
    for name, (shape, dtype) in expected_fields.items():
        val = getattr(obs, name)
        assert val.shape == shape, f"Field {name}: expected {shape}, got {val.shape}"
        assert val.dtype == dtype, f"Field {name}: expected {dtype}, got {val.dtype}"

    rules = RuleSet.zeros()
    assert rules.goal.shape == (6,) and rules.goal.dtype == jnp.int32
    assert rules.rule_cond.shape == (16, 6) and rules.rule_cond.dtype == jnp.int32
    assert rules.rule_spawns.shape == (16, 4, 2) and rules.rule_spawns.dtype == jnp.int32
    assert rules.rule_active.shape == (16,) and rules.rule_active.dtype == jnp.bool_
    assert rules.rule_consume_frozen.shape == (16,) and rules.rule_consume_frozen.dtype == jnp.bool_
    assert rules.obs_rules_masked.shape == (16, 26) and rules.obs_rules_masked.dtype == jnp.int32

    state = EnvState.zeros()
    assert len(dataclasses.fields(EnvState)) == 19
    assert state.obj_shape.shape == (24,) and state.obj_shape.dtype == jnp.int32
    assert state.obj_active.shape == (24,) and state.obj_active.dtype == jnp.bool_
    assert state.obj_color.shape == (24,) and state.obj_color.dtype == jnp.int32
    assert state.obj_frozen.shape == (24,) and state.obj_frozen.dtype == jnp.bool_
    assert state.held_obj_idx.shape == () and state.held_obj_idx.dtype == jnp.int32
    assert state.last_action.shape == (10,) and state.last_action.dtype == jnp.float32
    assert state.trial_score.shape == () and state.trial_score.dtype == jnp.float32
    assert state.episode_score.shape == () and state.episode_score.dtype == jnp.float32


# =============================================================================
# Group 6: PhysicsBackend Protocol Compliance & JAX Composition
# =============================================================================
class _DummyPhysicsBackend:
    """Minimal compliant PhysicsBackend mock for M1 protocol verification."""

    def init_physics(self, task: TaskSpec, cfg: EnvConfig) -> PhysicsState:
        n = cfg.max_objects
        p = cfg.num_players
        parked = jnp.broadcast_to(
            jnp.array([0.0, 0.0, -50.0], dtype=jnp.float32), (n, 3)
        )
        obj_pos = jnp.where(task.init_obj_active[:, None], task.init_obj_pos, parked)
        obj_quat = jnp.broadcast_to(
            jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (n, 4)
        ).copy()
        return PhysicsState(
            player_pos=jnp.broadcast_to(task.topology.spawn_pos[None, :], (p, 3)).copy(),
            player_vel=jnp.zeros((p, 3), dtype=jnp.float32),
            obj_pos=obj_pos,
            obj_quat=obj_quat,
            obj_vel=jnp.zeros((n, 3), dtype=jnp.float32),
            obj_angvel=jnp.zeros((n, 3), dtype=jnp.float32),
            backend_state={"step_count": jnp.int32(0)},
        )

    def step_physics(
        self,
        physics_state: PhysicsState,
        task: TaskSpec,
        obj_active: jax.Array,
        obj_frozen: jax.Array,
        player_yaw: jax.Array,
        player_pitch: jax.Array,
        action: jax.Array,
        held_obj_idx: jax.Array,
        cfg: EnvConfig,
    ) -> tuple[PhysicsState, jax.Array, jax.Array, jax.Array, jax.Array]:
        move = jnp.array([jnp.cos(player_yaw), jnp.sin(player_yaw), 0.0], dtype=jnp.float32)
        fwd_dir = jnp.where(action[0] == 1, 1.0, jnp.where(action[0] == 2, -1.0, 0.0))
        new_player_pos = physics_state.player_pos + move[None, :] * fwd_dir * 0.1
        new_backend = {"step_count": physics_state.backend_state["step_count"] + jnp.int32(1)}
        new_state = physics_state.replace(player_pos=new_player_pos, backend_state=new_backend)
        surface_dist, _ = self.get_object_distances(new_state, obj_active)
        is_holding = held_obj_idx >= 0
        hand_dist = jnp.where(is_holding, jnp.float32(0.5), jnp.float32(0.0))
        hand_force = jnp.where(is_holding, jnp.float32(0.1), jnp.float32(0.0))
        return new_state, held_obj_idx, hand_dist, hand_force, surface_dist

    def spawn_despawn_objects(
        self,
        physics_state: PhysicsState,
        despawn_mask: jax.Array,
        spawn_mask: jax.Array,
        spawn_pos: jax.Array,
        spawn_quat: jax.Array,
    ) -> PhysicsState:
        n = physics_state.obj_pos.shape[0]
        parked = jnp.broadcast_to(
            jnp.array([0.0, 0.0, -50.0], dtype=jnp.float32), (n, 3)
        )
        id_quat = jnp.broadcast_to(
            jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (n, 4)
        )
        # Apply despawn first, then spawn takes precedence
        pos = jnp.where(despawn_mask[:, None], parked, physics_state.obj_pos)
        pos = jnp.where(spawn_mask[:, None], spawn_pos, pos)
        quat = jnp.where(despawn_mask[:, None], id_quat, physics_state.obj_quat)
        quat = jnp.where(spawn_mask[:, None], spawn_quat, quat)
        clear = despawn_mask | spawn_mask
        vel = jnp.where(clear[:, None], 0.0, physics_state.obj_vel)
        angvel = jnp.where(clear[:, None], 0.0, physics_state.obj_angvel)
        return physics_state.replace(obj_pos=pos, obj_quat=quat, obj_vel=vel, obj_angvel=angvel)

    def get_object_distances(
        self,
        physics_state: PhysicsState,
        obj_active: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        entities = jnp.concatenate([physics_state.obj_pos, physics_state.player_pos], axis=0)
        diffs = entities[:, None, :] - entities[None, :, :]
        center_dist = jnp.linalg.norm(diffs, axis=-1)
        active_25 = jnp.concatenate([obj_active, jnp.ones((1,), dtype=jnp.bool_)], axis=0)
        valid_pair = active_25[:, None] & active_25[None, :]
        not_diag = ~jnp.eye(25, dtype=jnp.bool_)
        mask = valid_pair & not_diag
        sentinel = jnp.float32(1e6)
        center_dist = jnp.where(mask, center_dist, sentinel)
        surface_dist = jnp.where(mask, jnp.maximum(center_dist - 0.5, 0.0), sentinel)
        return surface_dist, center_dist


class _MissingMethodBackend:
    """Incomplete mock missing get_object_distances."""

    def init_physics(self, task: TaskSpec, cfg: EnvConfig) -> PhysicsState:
        return PhysicsState.zeros(cfg)

    def step_physics(self, *args, **kwargs):
        return None

    def spawn_despawn_objects(self, *args, **kwargs):
        return None


def test_physics_backend_protocol() -> None:
    backend = _DummyPhysicsBackend()
    incomplete = _MissingMethodBackend()

    assert isinstance(backend, PhysicsBackend)
    assert not isinstance(incomplete, PhysicsBackend)

    cfg = EnvConfig()
    B = 8
    tasks = [_make_task_spec(i) for i in range(B)]
    batched_tasks = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *tasks)

    @partial(jax.jit, static_argnums=(1,))
    def batched_rollout(batch_tasks: TaskSpec, env_cfg: EnvConfig):
        def single_fn(task: TaskSpec):
            ps0 = backend.init_physics(task, env_cfg)
            action = jnp.array([1, 0, 2, 1, 0, 0], dtype=jnp.int32)
            ps1, held, h_dist, h_force, c_dist = backend.step_physics(
                ps0,
                task,
                task.init_obj_active,
                task.init_obj_frozen,
                jnp.float32(0.0),
                jnp.float32(0.0),
                action,
                jnp.int32(-1),
                env_cfg,
            )
            despawn = jnp.zeros((24,), dtype=jnp.bool_).at[0].set(True)
            spawn = jnp.zeros((24,), dtype=jnp.bool_).at[1].set(True)
            spawn_pos = jnp.zeros((24, 3), dtype=jnp.float32).at[1].set(
                jnp.array([5.0, 5.0, 0.5], dtype=jnp.float32)
            )
            spawn_quat = jnp.broadcast_to(
                jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (24, 4)
            )
            ps2 = backend.spawn_despawn_objects(ps1, despawn, spawn, spawn_pos, spawn_quat)
            surf_d, cent_d = backend.get_object_distances(ps2, task.init_obj_active)
            return ps2, held, h_dist, h_force, c_dist, surf_d, cent_d

        return jax.vmap(single_fn)(batch_tasks)

    ps2, held, h_dist, h_force, c_dist, surf_d, cent_d = batched_rollout(batched_tasks, cfg)
    assert ps2.player_pos.shape == (B, 1, 3) and ps2.player_pos.dtype == jnp.float32
    assert ps2.obj_pos.shape == (B, 24, 3) and ps2.obj_pos.dtype == jnp.float32
    assert ps2.obj_quat.shape == (B, 24, 4) and ps2.obj_quat.dtype == jnp.float32
    assert held.shape == (B,) and held.dtype == jnp.int32
    assert h_dist.shape == (B,) and h_dist.dtype == jnp.float32
    assert h_force.shape == (B,) and h_force.dtype == jnp.float32
    assert c_dist.shape == (B, 25, 25) and c_dist.dtype == jnp.float32
    assert surf_d.shape == (B, 25, 25) and surf_d.dtype == jnp.float32
    assert cent_d.shape == (B, 25, 25) and cent_d.dtype == jnp.float32
    # Check diagonal sentinel invariant (finite 1e6, not 0 or NaN)
    diag = jnp.diagonal(surf_d, axis1=1, axis2=2)
    assert bool(jnp.all(diag == jnp.float32(1e6)))
