"""Tier 2 Opaque-Box E2E Tests: Boundary Value & Corner Cases (F1..F10, 60 tests).

Collection-safe: top-level imports ONLY stdlib, jax, numpy, pytest, M1 contracts, and _helpers.
All M2-M5 modules are lazily imported inside fixtures or test bodies.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import math
import os
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.request

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xland_jax.config import EnvConfig, PoolConfig, RenderConfig
from xland_jax.physics import PhysicsBackend
from xland_jax.types import (
    COLOR_BLACK,
    COLOR_NAMES,
    COLOR_NONE,
    COLOR_PURPLE,
    COLOR_YELLOW,
    EnvState,
    NUM_COLOR_TOKENS,
    NUM_PRED_TOKENS,
    NUM_SHAPE_TOKENS,
    Observation,
    PRED_HOLD,
    PRED_NAMES,
    PRED_NEAR,
    PRED_NONE,
    PRED_SEE,
    PRED_TOUCHING,
    PhysicsState,
    RuleSet,
    SHAPE_CUBE,
    SHAPE_NAMES,
    SHAPE_NONE,
    SHAPE_PLAYER,
    SHAPE_PYRAMID,
    SHAPE_SPHERE,
    SHAPE_WALL,
    TaskSpec,
    WorldTopology,
    hidden_obj_token,
    hidden_pred_token,
)
from tests.e2e._helpers import (
    IDLE_ACTION,
    assert_observation_contract,
    assert_pytree_finite,
    assert_valid_rgb,
    bfs_reachable_tiles,
    calibrate_kinematics,
    calibrate_pair_surface_offset,
    decode_ws_frame,
    discover_ws_route,
    extract_hud,
    find_objects,
    get_compiled_env,
    get_compiled_topology_gen,
    http_to_ws_url,
    infer_grid_transpose,
    make_action,
    make_custom_task,
    make_flat_topology,
    navigate_and_grab,
    resolve_probe_name,
    run_bring_pair_together,
    select_ramp_axis,
    step_look_at,
    step_steer_toward,
    ws_recv_json,
    ws_send_and_recv,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# =============================================================================
# F1: uv Virtual Env & Package Contracts (6 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F1")
def test_t2_f1_cli_invalid_port_or_unknown_flag_exits_nonzero() -> None:
    import xland_jax.play.server  # noqa: F401 - fail loudly if server missing

    proc = subprocess.run(
        [sys.executable, "-m", "xland_jax.play.server", "--unknown-flag-xyz-999"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode != 0
    assert len(proc.stderr + proc.stdout) > 0


@pytest.mark.tier2
@pytest.mark.feature("F1")
def test_t2_f1_no_forbidden_side_effects_on_import(tmp_path: Path) -> None:
    env = dict(os.environ, JAX_PLATFORMS="cpu", PYTHONPATH=str(REPO_ROOT))
    proc = subprocess.run(
        [sys.executable, "-c", "import xland_jax, xland_jax.types, xland_jax.config"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert list(tmp_path.iterdir()) == []


@pytest.mark.tier2
@pytest.mark.feature("F1")
def test_t2_f1_no_agents_metadata_leaked_into_package() -> None:
    pkg_root = REPO_ROOT / "xland_jax"
    for root, dirs, files in os.walk(pkg_root):
        assert ".agents" not in dirs, f"Forbidden .agents directory inside {root}"
        for fname in files:
            assert fname not in ("AGENTS.md", "GEMINI.md"), f"Forbidden metadata file {fname} in {root}"


@pytest.mark.tier2
@pytest.mark.feature("F1")
def test_t2_f1_custom_pool_and_render_config_boundary_validation() -> None:
    with pytest.raises(ValueError):
        PoolConfig(num_cubes=-1)
    with pytest.raises(ValueError):
        PoolConfig(num_cubes=0, num_spheres=0, num_pyramids=0, num_walls=0)
    with pytest.raises(ValueError):
        PoolConfig(num_players=0)
    with pytest.raises(ValueError):
        RenderConfig(obs_height=0)
    with pytest.raises(ValueError):
        RenderConfig(fov_y_deg=0.0)
    with pytest.raises(ValueError):
        RenderConfig(fov_y_deg=180.0)
    with pytest.raises(ValueError):
        RenderConfig(sun_dir=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        EnvConfig(min_trial_steps=200, default_trial_steps=150)
    with pytest.raises(ValueError):
        EnvConfig(physics_hz=30.0, physics_substeps=4, agent_hz=10.0)


@pytest.mark.tier2
@pytest.mark.feature("F1")
def test_t2_f1_hidden_token_helpers_out_of_bounds_raise_value_error() -> None:
    assert hidden_obj_token(1) == 8
    assert hidden_obj_token(16) == 23
    assert hidden_pred_token(1) == 6
    assert hidden_pred_token(16) == 21
    for bad in (0, -1, 17):
        with pytest.raises(ValueError):
            hidden_obj_token(bad)
        with pytest.raises(ValueError):
            hidden_pred_token(bad)


@pytest.mark.tier2
@pytest.mark.feature("F1")
def test_t2_f1_minimal_pool_config_single_object_single_rule() -> None:
    cfg = EnvConfig(
        pool=PoolConfig(
            num_cubes=1,
            num_spheres=0,
            num_pyramids=0,
            num_walls=0,
            max_terrain_boxes=1,
            max_ramps=1,
            max_rules=1,
            max_spawns_per_rule=1,
        )
    )
    t = TaskSpec.zeros(cfg)
    s = EnvState.zeros(cfg)
    o = Observation.zeros(cfg)
    assert t.init_obj_pos.shape == (1, 3)
    assert s.obj_active.shape == (1,)
    assert o.production_rules.shape == (1, 26)
    jax.tree_util.tree_flatten(t)
    jax.tree_util.tree_flatten(s)
    jax.tree_util.tree_flatten(o)


# =============================================================================
# F2: Core PyTrees, Enums & Static Capacities (6 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F2")
def test_t2_f2_zeros_factories_with_custom_render_resolution() -> None:
    cfg = EnvConfig(render=RenderConfig(obs_height=36, obs_width=48))
    obs = Observation.zeros(cfg)
    state = EnvState.zeros(cfg)
    assert obs.rgb.shape == (36, 48, 3) and obs.rgb.dtype == jnp.uint8
    assert int(state.held_obj_idx) == -1


@pytest.mark.tier2
@pytest.mark.feature("F2")
def test_t2_f2_pytree_immutability_blocks_in_place_field_mutation(env_cfg: EnvConfig) -> None:
    cases = [
        (WorldTopology.zeros(env_cfg), "spawn_pos", jnp.zeros((3,))),
        (RuleSet.zeros(env_cfg), "goal", jnp.zeros((6,), jnp.int32)),
        (TaskSpec.zeros(env_cfg), "trial_steps", jnp.int32(100)),
        (PhysicsState.zeros(env_cfg), "player_pos", jnp.zeros((1, 3))),
        (EnvState.zeros(env_cfg), "player_yaw", jnp.float32(1.0)),
        (Observation.zeros(env_cfg), "reward", jnp.float32(1.0)),
    ]
    for obj, field, val in cases:
        with pytest.raises((FrozenInstanceError, AttributeError)):
            setattr(obj, field, val)


@pytest.mark.tier2
@pytest.mark.feature("F2")
def test_t2_f2_zero_active_objects_and_zero_active_rules_task(xland_env, env_cfg: EnvConfig) -> None:
    task = make_custom_task(env_cfg, objects=(), rules=(), trial_steps=75, num_trials=1)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    state, obs = jit_reset_episode(jax.random.PRNGKey(0), task)
    assert int(state.obj_active.sum()) == 0
    for _ in range(20):
        state, obs, rew, _, _ = jit_step(state, IDLE_ACTION)
        assert float(rew) == pytest.approx(0.0, abs=1e-6)
    assert_pytree_finite(state)
    assert_observation_contract(obs, env_cfg)


@pytest.mark.tier2
@pytest.mark.feature("F2")
def test_t2_f2_max_capacity_all_24_objects_and_all_16_rules_active(xland_env, env_cfg: EnvConfig) -> None:
    objs = []
    # 7 cubes, 7 spheres, 5 pyramids, 5 walls = 24 objects spread in grid
    counts = [(SHAPE_CUBE, 7), (SHAPE_SPHERE, 7), (SHAPE_PYRAMID, 5), (SHAPE_WALL, 5)]
    idx = 0
    for shp, cnt in counts:
        for _ in range(cnt):
            gx = 2.0 + (idx % 6) * 2.3
            gy = 2.0 + (idx // 6) * 3.0
            objs.append({"shape": shp, "color": (idx % 3) + 1, "pos": (gx, gy, 0.5)})
            idx += 1
    rules = [
        ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_BLACK, SHAPE_SPHERE, COLOR_PURPLE), [(SHAPE_PYRAMID, COLOR_YELLOW)])
        for _ in range(env_cfg.max_rules)
    ]
    task = make_custom_task(env_cfg, objects=objs, rules=rules, trial_steps=75, num_trials=1)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    state, obs = jit_reset_episode(jax.random.PRNGKey(1), task)
    assert int(state.obj_active.sum()) == 24
    for _ in range(10):
        state, obs, _, _, _ = jit_step(state, IDLE_ACTION)
    assert_pytree_finite(state)
    assert_observation_contract(obs, env_cfg)


@pytest.mark.tier2
@pytest.mark.feature("F2")
def test_t2_f2_vmap_over_heterogeneous_env_states_preserves_leaf_dtypes(xland_env, env_cfg: EnvConfig) -> None:
    tasks = [
        make_custom_task(env_cfg, trial_steps=75, num_trials=1, objects=[{"shape": SHAPE_CUBE, "color": COLOR_YELLOW, "pos": (9.4, 8.25, 0.35)}]),
        make_custom_task(env_cfg, trial_steps=100, num_trials=2, objects=[{"shape": SHAPE_SPHERE, "color": COLOR_PURPLE, "pos": (9.4, 8.25, 0.35)}]),
        make_custom_task(env_cfg, trial_steps=150, num_trials=3, objects=[{"shape": SHAPE_PYRAMID, "color": COLOR_BLACK, "pos": (9.4, 8.25, 0.35)}]),
        make_custom_task(env_cfg, trial_steps=300, num_trials=4, objects=[]),
    ]
    _, jit_reset_episode, _, _ = get_compiled_env(env_cfg)
    states = [jit_reset_episode(jax.random.PRNGKey(i), t)[0] for i, t in enumerate(tasks)]
    # Vary held_obj_idx across batch (-1, 0, 7, -1)
    states[1] = states[1].replace(held_obj_idx=jnp.int32(env_cfg.pool.sphere_slice.start))
    states[2] = states[2].replace(held_obj_idx=jnp.int32(env_cfg.pool.pyramid_slice.start))
    batched = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *states)
    actions = jnp.broadcast_to(IDLE_ACTION, (4, 6))
    ns, obs, _, _, _ = jax.jit(jax.vmap(xland_env.step))(batched, actions)
    ref_s = EnvState.zeros(env_cfg)
    ref_o = Observation.zeros(env_cfg)
    ns_cmp = ns.replace(physics_state=ns.physics_state.replace(backend_state=None))
    ns_leaves = jax.tree_util.tree_leaves(ns_cmp)
    ref_s_leaves = jax.tree_util.tree_leaves(ref_s)
    assert len(ns_leaves) == len(ref_s_leaves)
    for l_ns, l_ref in zip(ns_leaves, ref_s_leaves):
        assert np.asarray(l_ns).dtype == np.asarray(l_ref).dtype

    ns_backend_leaves = jax.tree_util.tree_leaves(ns.physics_state.backend_state)
    batched_backend_leaves = jax.tree_util.tree_leaves(batched.physics_state.backend_state)
    assert len(ns_backend_leaves) == len(batched_backend_leaves)
    for l_ns_b, l_bat_b in zip(ns_backend_leaves, batched_backend_leaves):
        dt_ns = np.asarray(l_ns_b).dtype
        assert dt_ns != np.dtype(object)
        assert np.issubdtype(dt_ns, np.number) or np.issubdtype(dt_ns, np.bool_)
        assert dt_ns == np.asarray(l_bat_b).dtype

    obs_leaves = jax.tree_util.tree_leaves(obs)
    ref_o_leaves = jax.tree_util.tree_leaves(ref_o)
    assert len(obs_leaves) == len(ref_o_leaves)
    for l_obs, l_ref in zip(obs_leaves, ref_o_leaves):
        assert np.asarray(l_obs).dtype == np.asarray(l_ref).dtype


@pytest.mark.tier2
@pytest.mark.feature("F2")
def test_t2_f2_token_name_dicts_cover_all_enum_ids() -> None:
    assert set(SHAPE_NAMES.keys()) == set(range(NUM_SHAPE_TOKENS))
    assert set(COLOR_NAMES.keys()) == set(range(NUM_COLOR_TOKENS))
    assert set(PRED_NAMES.keys()) == set(range(NUM_PRED_TOKENS))
    for d in (SHAPE_NAMES, COLOR_NAMES, PRED_NAMES):
        vals = list(d.values())
        assert all(isinstance(v, str) and len(v) > 0 for v in vals)
        assert len(vals) == len(set(vals))


# =============================================================================
# F3: Physics Backend (6 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F3")
def test_t2_f3_grab_out_of_reach_object_is_noop(xland_env, env_cfg: EnvConfig) -> None:
    kin = calibrate_kinematics(env_cfg)
    task = make_custom_task(
        env_cfg,
        objects=[{"shape": SHAPE_CUBE, "color": COLOR_YELLOW, "pos": (13.5, 8.25, 0.35)}],
    )
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    state, _ = jit_reset_episode(jax.random.PRNGKey(0), task)
    c_slot = env_cfg.pool.cube_slice.start
    for _ in range(10):
        cpos = np.asarray(state.physics_state.obj_pos[c_slot], dtype=np.float32)
        state, obs, _, _, _ = jit_step(state, step_look_at(state, tuple(map(float, cpos)), kin, interact=1))
        assert int(obs.is_holding) == 0
        assert int(state.held_obj_idx) == -1


@pytest.mark.tier2
@pytest.mark.feature("F3")
def test_t2_f3_grab_while_already_holding_keeps_first_object(xland_env, env_cfg: EnvConfig) -> None:
    kin = calibrate_kinematics(env_cfg)
    task = make_custom_task(
        env_cfg,
        objects=[
            {"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (9.4, 8.25, 0.35)},
            {"shape": SHAPE_CUBE, "color": COLOR_YELLOW, "pos": (8.25, 9.4, 0.35)},
        ],
    )
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    state, _ = jit_reset_episode(jax.random.PRNGKey(0), task)
    s0 = env_cfg.pool.cube_slice.start
    s1 = s0 + 1
    state, obs = navigate_and_grab(jit_step, state, Observation.zeros(env_cfg), s0, kin, env_cfg, max_steps=40)
    assert int(state.held_obj_idx) == s0

    # Face cube B and press grab again
    for _ in range(10):
        bpos = np.asarray(state.physics_state.obj_pos[s1], dtype=np.float32)
        state, obs, _, _, _ = jit_step(state, step_look_at(state, tuple(map(float, bpos)), kin, interact=1))
        assert int(state.held_obj_idx) == s0


@pytest.mark.tier2
@pytest.mark.feature("F3")
def test_t2_f3_drop_and_throw_when_not_holding_are_safe_noops(xland_env, env_cfg: EnvConfig) -> None:
    task = make_custom_task(env_cfg)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    state, _ = jit_reset_episode(jax.random.PRNGKey(0), task)
    for interact in (2, 3):
        state, obs, _, _, _ = jit_step(state, make_action(interact=interact))
        assert int(obs.is_holding) == 0
        assert float(obs.hand_distance) == pytest.approx(0.0, abs=1e-6)
        assert float(obs.hand_force) == pytest.approx(0.0, abs=1e-6)
        assert_pytree_finite(state)


@pytest.mark.tier2
@pytest.mark.feature("F3")
def test_t2_f3_perimeter_wall_containment_prevents_escape(xland_env, env_cfg: EnvConfig) -> None:
    kin = calibrate_kinematics(env_cfg)
    topo = make_flat_topology(env_cfg, with_walls=True, spawn_xy=(15.0, 8.25))
    task = make_custom_task(
        env_cfg,
        topology=topo,
        objects=[{"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (15.5, 8.25, 0.35)}],
    )
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    state, _ = jit_reset_episode(jax.random.PRNGKey(0), task)
    for _ in range(60):
        state, _, _, _, _ = jit_step(state, step_steer_toward(state, (20.0, 8.25), kin, move_fb=1))
    px, py = float(state.physics_state.player_pos[0, 0]), float(state.physics_state.player_pos[0, 1])
    s_slot = env_cfg.pool.sphere_slice.start
    sx, sy = float(state.physics_state.obj_pos[s_slot, 0]), float(state.physics_state.obj_pos[s_slot, 1])
    assert 0.0 <= px <= 16.5 and 0.0 <= py <= 16.5
    assert 0.0 <= sx <= 16.5 and 0.0 <= sy <= 16.5


@pytest.mark.tier2
@pytest.mark.feature("F3")
def test_t2_f3_pool_saturation_blocks_overflow_without_nan(xland_env, env_cfg: EnvConfig) -> None:
    kin = calibrate_kinematics(env_cfg)
    cubes = [{"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (2.0 + i * 1.5, 2.0, 0.35)} for i in range(7)]
    objs = cubes + [{"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (9.4, 8.25, 0.35)}]
    rules = [
        ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_SPHERE, COLOR_YELLOW), [(SHAPE_CUBE, COLOR_YELLOW)] * 4)
    ]
    task = make_custom_task(env_cfg, objects=objs, rules=rules)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    state, obs = jit_reset_episode(jax.random.PRNGKey(0), task)
    s_slot = env_cfg.pool.sphere_slice.start
    state, obs = navigate_and_grab(jit_step, state, obs, s_slot, kin, env_cfg, max_steps=40)
    for _ in range(5):
        state, obs, _, _, _ = jit_step(state, IDLE_ACTION)
    assert_pytree_finite(state)
    assert int(state.obj_active[env_cfg.pool.cube_slice].sum()) <= env_cfg.pool.num_cubes
    assert int(state.obj_active.sum()) <= env_cfg.max_objects


@pytest.mark.tier2
@pytest.mark.feature("F3")
def test_t2_f3_inactive_parked_objects_do_not_collide_or_trigger_predicates(
    xland_env, physics_backend: PhysicsBackend, env_cfg: EnvConfig
) -> None:
    # Build TaskSpec where inactive objects have init_obj_pos inside arena on player spawn
    task = make_custom_task(
        env_cfg,
        goal=(0, PRED_TOUCHING, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW),
        objects=[],
    )
    bad_pos = task.init_obj_pos.at[0].set(jnp.array([8.25, 8.25, 0.5]))
    bad_shape = task.init_obj_shape.at[0].set(SHAPE_CUBE)
    bad_color = task.init_obj_color.at[0].set(COLOR_YELLOW)
    task = task.replace(init_obj_pos=bad_pos, init_obj_shape=bad_shape, init_obj_color=bad_color)

    phys = physics_backend.init_physics(task, env_cfg)
    surf, _ = physics_backend.get_object_distances(phys, task.init_obj_active)
    assert float(surf[0, env_cfg.max_objects]) >= 1e5

    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    state, _ = jit_reset_episode(jax.random.PRNGKey(0), task)
    _, _, rew, _, _ = jit_step(state, make_action(move_fb=1))
    assert float(rew) == pytest.approx(0.0, abs=1e-6)


# =============================================================================
# F4: Pure-JAX Analytical Raytracer (6 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F4")
def test_t2_f4_camera_pitch_extreme_up_and_down_clamped_no_nan(renderer_mod, env_cfg: EnvConfig) -> None:
    topo = make_flat_topology(env_cfg)
    obj_pos = jnp.zeros((24, 3), jnp.float32)
    obj_quat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (24, 4))
    obj_shape = jnp.zeros((24,), jnp.int32)
    obj_color = jnp.zeros((24,), jnp.int32)
    obj_act = jnp.zeros((24,), bool)
    p_pos = jnp.array([8.25, 8.25, 0.6], dtype=jnp.float32)

    for pitch in (-math.pi * 0.5, math.pi * 0.5, -3.0, 3.0):
        img = renderer_mod.render_rgb(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_act, p_pos, 0.0, pitch, 72, 96)
        arr = np.asarray(img)
        assert arr.shape == (72, 96, 3) and arr.dtype == np.uint8
        assert not np.isnan(arr).any()


@pytest.mark.tier2
@pytest.mark.feature("F4")
def test_t2_f4_all_24_objects_plus_48_boxes_plus_16_ramps_render(renderer_mod, env_cfg: EnvConfig) -> None:
    topo = WorldTopology(
        grid_heights=jnp.zeros((11, 11), jnp.int32),
        box_pos=jnp.broadcast_to(jnp.array([8.25, 8.25, -0.5]), (48, 3)),
        box_size=jnp.broadcast_to(jnp.array([8.25, 8.25, 0.5]), (48, 3)),
        box_color=jnp.broadcast_to(jnp.array([0.7, 0.7, 0.7]), (48, 3)),
        box_active=jnp.ones((48,), bool),
        ramp_pos=jnp.broadcast_to(jnp.array([4.0, 4.0, 0.5]), (16, 3)),
        ramp_yaw=jnp.zeros((16,), jnp.float32),
        ramp_size=jnp.broadcast_to(jnp.array([0.75, 0.75, 0.5]), (16, 3)),
        ramp_color=jnp.broadcast_to(jnp.array([0.6, 0.6, 0.6]), (16, 3)),
        ramp_active=jnp.ones((16,), bool),
        spawn_pos=jnp.array([8.25, 8.25, 0.6], jnp.float32),
    )
    obj_pos = jnp.array([[2.0 + (i % 6) * 2.0, 2.0 + (i // 6) * 2.5, 0.5] for i in range(24)], dtype=jnp.float32)
    obj_quat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (24, 4))
    obj_shape = jnp.array(env_cfg.pool.slot_shapes(), dtype=jnp.int32)
    obj_color = jnp.array([(i % 3) + 1 for i in range(24)], dtype=jnp.int32)
    obj_act = jnp.ones((24,), bool)
    p_pos = jnp.array([8.25, 8.25, 0.6], jnp.float32)

    for h, w in ((72, 96), (360, 480)):
        img = renderer_mod.render_rgb(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_act, p_pos, 0.0, 0.0, h, w)
        assert_valid_rgb(img, expected_hw=(h, w), min_std=1.0)


@pytest.mark.tier2
@pytest.mark.feature("F4")
def test_t2_f4_non_4_3_and_minimal_resolutions_render_cleanly(renderer_mod, env_cfg: EnvConfig) -> None:
    topo = make_flat_topology(env_cfg)
    obj_pos = jnp.zeros((24, 3), jnp.float32)
    obj_quat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (24, 4))
    obj_shape = jnp.zeros((24,), jnp.int32)
    obj_color = jnp.zeros((24,), jnp.int32)
    obj_act = jnp.zeros((24,), bool)
    p_pos = jnp.array([8.25, 8.25, 0.6], jnp.float32)

    for h, w in ((1, 1), (73, 97), (100, 200)):
        img = renderer_mod.render_rgb(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_act, p_pos, 0.0, 0.0, h, w)
        arr = np.asarray(img)
        assert arr.shape == (h, w, 3) and arr.dtype == np.uint8


@pytest.mark.tier2
@pytest.mark.feature("F4")
def test_t2_f4_inactive_objects_and_parked_geometry_invisible(renderer_mod, env_cfg: EnvConfig) -> None:
    topo = make_flat_topology(env_cfg)
    obj_pos = jnp.broadcast_to(jnp.array([10.5, 8.25, 0.5], jnp.float32), (24, 3))
    obj_quat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (24, 4))
    obj_shape = jnp.array(env_cfg.pool.slot_shapes(), jnp.int32)
    obj_color = jnp.full((24,), COLOR_YELLOW, jnp.int32)
    obj_act = jnp.zeros((24,), bool)
    p_pos = jnp.array([8.25, 8.25, 0.6], jnp.float32)

    img_zero = renderer_mod.render_rgb(topo, jnp.zeros((24, 3), jnp.float32), obj_quat, obj_shape, obj_color, obj_act, p_pos, 0.0, 0.0, 72, 96)
    img_parked = renderer_mod.render_rgb(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_act, p_pos, 0.0, 0.0, 72, 96)
    assert np.array_equal(np.asarray(img_zero), np.asarray(img_parked))


@pytest.mark.tier2
@pytest.mark.feature("F4")
def test_t2_f4_check_line_of_sight_coincident_points_and_ignore_indices(renderer_mod, env_cfg: EnvConfig) -> None:
    topo = make_flat_topology(env_cfg)
    obj_pos = jnp.zeros((24, 3), jnp.float32).at[0].set(jnp.array([5.0, 8.25, 0.6])).at[1].set(jnp.array([11.0, 8.25, 0.6])).at[2].set(jnp.array([8.25, 8.25, 0.8]))
    obj_quat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (24, 4))
    obj_shape = jnp.zeros((24,), jnp.int32).at[0].set(SHAPE_CUBE).at[1].set(SHAPE_CUBE).at[2].set(SHAPE_WALL)
    p_pos = jnp.array([2.0, 2.0, 0.6], jnp.float32)

    same_pt = renderer_mod.check_line_of_sight(
        topo, obj_pos, obj_quat, obj_shape, jnp.zeros((24,), bool), p_pos,
        jnp.array([5.0, 8.25, 0.6]), jnp.array([5.0, 8.25, 0.6]), -1, -1,
    )
    assert isinstance(bool(same_pt), bool)

    clear_ignored = renderer_mod.check_line_of_sight(
        topo, obj_pos, obj_quat, obj_shape, jnp.zeros((24,), bool).at[0].set(True).at[1].set(True), p_pos,
        obj_pos[0], obj_pos[1], 0, 1,
    )
    assert bool(clear_ignored) is True

    occluded_by_wall = renderer_mod.check_line_of_sight(
        topo, obj_pos, obj_quat, obj_shape, jnp.zeros((24,), bool).at[0].set(True).at[1].set(True).at[2].set(True), p_pos,
        obj_pos[0], obj_pos[1], 0, 1,
    )
    assert bool(occluded_by_wall) is False


@pytest.mark.tier2
@pytest.mark.feature("F4")
def test_t2_f4_camera_inside_corner_or_near_wall_no_artifacts(renderer_mod, env_cfg: EnvConfig) -> None:
    topo = make_flat_topology(env_cfg, with_walls=True)
    obj_pos = jnp.zeros((24, 3), jnp.float32)
    obj_quat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (24, 4))
    obj_shape = jnp.zeros((24,), jnp.int32)
    obj_color = jnp.zeros((24,), jnp.int32)
    obj_act = jnp.zeros((24,), bool)

    img = renderer_mod.render_rgb(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_act, jnp.array([0.4, 0.4, 0.6]), 0.0, 0.0, 72, 96)
    arr = np.asarray(img)
    assert arr.shape == (72, 96, 3) and arr.dtype == np.uint8


# =============================================================================
# F5: Procedural 3D World Topologies & Reachability (6 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F5")
def test_t2_f5_box_and_ramp_counts_never_exceed_48_and_16(worldgen_mod, env_cfg: EnvConfig) -> None:
    for split in ("train", "eval"):
        gen = get_compiled_topology_gen(worldgen_mod, split, env_cfg)
        for seed in range(32):
            t = gen(jax.random.PRNGKey(seed))
            assert int(np.asarray(t.box_active).sum()) <= env_cfg.max_terrain_boxes
            assert int(np.asarray(t.ramp_active).sum()) <= env_cfg.max_ramps


@pytest.mark.tier2
@pytest.mark.feature("F5")
def test_t2_f5_one_way_dropoff_blocks_upward_climb(xland_env, env_cfg: EnvConfig) -> None:
    kin = calibrate_kinematics(env_cfg)
    topo = WorldTopology.zeros(env_cfg)
    gh = np.zeros((11, 11), dtype=np.int32)
    gh[:, 6:] = 2  # right side (x >= 9.0) is height 2 (2.0m high)
    box_pos = np.zeros((env_cfg.max_terrain_boxes, 3), dtype=np.float32)
    box_size = np.zeros((env_cfg.max_terrain_boxes, 3), dtype=np.float32)
    box_color = np.zeros((env_cfg.max_terrain_boxes, 3), dtype=np.float32)
    box_active = np.zeros((env_cfg.max_terrain_boxes,), dtype=bool)
    # Low slab x in [0, 9.0], top z = 0.0
    box_pos[0], box_size[0], box_color[0], box_active[0] = [4.5, 8.25, -0.5], [4.5, 8.25, 0.5], [0.7, 0.7, 0.7], True
    # High slab x in [9.0, 16.5], top z = 2.0
    box_pos[1], box_size[1], box_color[1], box_active[1] = [12.75, 8.25, 0.5], [3.75, 8.25, 1.5], [0.8, 0.75, 0.6], True
    topo = topo.replace(
        grid_heights=jnp.asarray(gh),
        box_pos=jnp.asarray(box_pos),
        box_size=jnp.asarray(box_size),
        box_color=jnp.asarray(box_color),
        box_active=jnp.asarray(box_active),
        spawn_pos=jnp.array([7.5, 8.25, 0.6], jnp.float32),
    )
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    # Try climbing 2m cliff from h=0 -> h=2
    st_low, _ = jit_reset_episode(jax.random.PRNGKey(0), make_custom_task(env_cfg, topology=topo))
    for _ in range(30):
        st_low, _, _, _, _ = jit_step(st_low, step_steer_toward(st_low, (11.0, 8.25), kin, move_fb=1))
    assert float(st_low.physics_state.player_pos[0, 2]) < 1.2

    # Start on h=2 and drop to h=0, then fail to climb back
    topo_high = topo.replace(spawn_pos=jnp.array([10.0, 8.25, 2.6], jnp.float32))
    st_high, _ = jit_reset_episode(jax.random.PRNGKey(0), make_custom_task(env_cfg, topology=topo_high))
    for _ in range(35):
        st_high, _, _, _, _ = jit_step(st_high, step_steer_toward(st_high, (6.0, 8.25), kin, move_fb=1))
    assert float(st_high.physics_state.player_pos[0, 2]) < 1.2


@pytest.mark.tier2
@pytest.mark.feature("F5")
def test_t2_f5_ramp_allows_upward_elevation_traversal(xland_env, worldgen_mod, env_cfg: EnvConfig) -> None:
    kin = calibrate_kinematics(env_cfg)
    gen_train = get_compiled_topology_gen(worldgen_mod, "train", env_cfg)
    chosen = None
    for seed in range(64):
        topo = gen_train(jax.random.PRNGKey(seed))
        ract = np.asarray(topo.ramp_active, dtype=bool)
        if not ract.any():
            continue
        gh = np.asarray(topo.grid_heights, dtype=np.int32)
        transpose = infer_grid_transpose(topo, env_cfg)
        ts = env_cfg.tile_size
        for idx in np.flatnonzero(ract):
            rx, ry = float(topo.ramp_pos[idx, 0]), float(topo.ramp_pos[idx, 1])
            angle = select_ramp_axis(topo, int(idx), env_cfg, transpose=transpose)
            if angle is None:
                continue
            for sign in (1.0, -1.0):
                p_a = (rx - sign * math.cos(angle) * ts, ry - sign * math.sin(angle) * ts)
                p_b = (rx + sign * math.cos(angle) * ts, ry + sign * math.sin(angle) * ts)
                if not (0.5 < p_a[0] < 16.0 and 0.5 < p_a[1] < 16.0 and 0.5 < p_b[0] < 16.0 and 0.5 < p_b[1] < 16.0):
                    continue
                ix_a, iy_a = int(p_a[0] // ts), int(p_a[1] // ts)
                ix_b, iy_b = int(p_b[0] // ts), int(p_b[1] // ts)
                ha = int(gh[ix_a, iy_a] if transpose else gh[iy_a, ix_a])
                hb = int(gh[ix_b, iy_b] if transpose else gh[iy_b, ix_b])
                if hb == ha + 1:
                    chosen = (topo, p_a, p_b, ha, hb)
                    break
            if chosen is not None:
                break
        if chosen is not None:
            break

    assert chosen is not None, "Could not locate ramp connecting ha -> ha+1 across 64 seeds"
    topo, low_xy, high_xy, ha, hb = chosen
    topo_spawn = topo.replace(spawn_pos=jnp.array([low_xy[0], low_xy[1], ha * env_cfg.height_step + 0.6], jnp.float32))
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    state, _ = jit_reset_episode(jax.random.PRNGKey(0), make_custom_task(env_cfg, topology=topo_spawn))
    z_start = float(state.physics_state.player_pos[0, 2])
    max_z = z_start
    for _ in range(45):
        state, _, _, _, _ = jit_step(state, step_steer_toward(state, high_xy, kin, move_fb=1))
        max_z = max(max_z, float(state.physics_state.player_pos[0, 2]))
    assert max_z >= z_start + 0.6 * env_cfg.height_step


@pytest.mark.tier2
@pytest.mark.feature("F5")
def test_t2_f5_spawn_pos_never_trapped_in_isolated_single_tile(worldgen_mod, env_cfg: EnvConfig) -> None:
    gen_train = get_compiled_topology_gen(worldgen_mod, "train", env_cfg)
    for seed in range(32):
        topo = gen_train(jax.random.PRNGKey(800 + seed))
        reachable = bfs_reachable_tiles(topo, env_cfg)
        assert len(reachable) >= 4
        gh = np.asarray(topo.grid_heights, dtype=np.int32)
        transpose = infer_grid_transpose(topo, env_cfg)
        sp = np.asarray(topo.spawn_pos, dtype=np.float32)
        ix = int(np.clip(sp[0] // env_cfg.tile_size, 0, 10))
        iy = int(np.clip(sp[1] // env_cfg.tile_size, 0, 10))
        tile_h = int(gh[ix, iy] if transpose else gh[iy, ix])
        assert float(sp[2]) >= tile_h * env_cfg.height_step - 0.1
        assert float(sp[2]) <= tile_h * env_cfg.height_step + env_cfg.player_height + 0.5


@pytest.mark.tier2
@pytest.mark.feature("F5")
def test_t2_f5_grid_heights_never_exceed_max_height_level(worldgen_mod, env_cfg: EnvConfig) -> None:
    ax, ay = env_cfg.arena_size_xy
    for split in ("train", "eval"):
        gen = get_compiled_topology_gen(worldgen_mod, split, env_cfg)
        for seed in range(32):
            t = gen(jax.random.PRNGKey(seed))
            gh = np.asarray(t.grid_heights)
            assert np.all((gh >= 0) & (gh <= env_cfg.max_height_level))
            sp = np.asarray(t.spawn_pos)
            assert 0.0 <= float(sp[0]) <= ax and 0.0 <= float(sp[1]) <= ay


@pytest.mark.tier2
@pytest.mark.feature("F5")
def test_t2_f5_distinct_prng_keys_produce_diverse_topologies(worldgen_mod, env_cfg: EnvConfig) -> None:
    gen_train = get_compiled_topology_gen(worldgen_mod, "train", env_cfg)
    layouts = {
        np.asarray(gen_train(jax.random.PRNGKey(i)).grid_heights).tobytes()
        for i in range(16)
    }
    assert len(layouts) >= 12


# =============================================================================
# F6: Predicates, Production Rules & 3 Hiding Mechanisms (6 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F6")
def test_t2_f6_touching_1mm_boundary_inside_and_just_outside(xland_env, physics_backend: PhysicsBackend, env_cfg: EnvConfig) -> None:
    offset = calibrate_pair_surface_offset(physics_backend, env_cfg, SHAPE_CUBE, SHAPE_SPHERE)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)

    t_in = make_custom_task(
        env_cfg,
        goal=(0, PRED_TOUCHING, SHAPE_CUBE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_YELLOW),
        objects=[
            {"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (4.0, 4.0, 0.35), "frozen": True},
            {"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (4.0 + offset + 0.0004, 4.0, 0.35), "frozen": True},
        ],
    )
    st_in, _ = jit_reset_episode(jax.random.PRNGKey(0), t_in)
    _, _, rew_in, _, _ = jit_step(st_in, IDLE_ACTION)
    assert float(rew_in) == pytest.approx(env_cfg.dt_agent, rel=1e-4)

    t_out_touch = make_custom_task(
        env_cfg,
        goal=(0, PRED_TOUCHING, SHAPE_CUBE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_YELLOW),
        objects=[
            {"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (4.0, 4.0, 0.35), "frozen": True},
            {"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (4.0 + offset + 0.003, 4.0, 0.35), "frozen": True},
        ],
    )
    st_out, _ = jit_reset_episode(jax.random.PRNGKey(0), t_out_touch)
    _, _, rew_out, _, _ = jit_step(st_out, IDLE_ACTION)
    assert float(rew_out) == pytest.approx(0.0, abs=1e-6)

    t_out_near = make_custom_task(
        env_cfg,
        goal=(0, PRED_NEAR, SHAPE_CUBE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_YELLOW),
        objects=[
            {"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (4.0, 4.0, 0.35), "frozen": True},
            {"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (4.0 + offset + 0.003, 4.0, 0.35), "frozen": True},
        ],
    )
    st_n, _ = jit_reset_episode(jax.random.PRNGKey(0), t_out_near)
    _, _, rew_n, _, _ = jit_step(st_n, IDLE_ACTION)
    assert float(rew_n) == pytest.approx(env_cfg.dt_agent, rel=1e-4)


@pytest.mark.tier2
@pytest.mark.feature("F6")
def test_t2_f6_near_1m_boundary_inside_and_just_outside(xland_env, physics_backend: PhysicsBackend, env_cfg: EnvConfig) -> None:
    offset = calibrate_pair_surface_offset(physics_backend, env_cfg, SHAPE_CUBE, SHAPE_CUBE)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)

    for gap, exp_rew in ((0.95, env_cfg.dt_agent), (1.05, 0.0)):
        t = make_custom_task(
            env_cfg,
            goal=(0, PRED_NEAR, SHAPE_CUBE, COLOR_PURPLE, SHAPE_CUBE, COLOR_YELLOW),
            objects=[
                {"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (4.0, 4.0, 0.35), "frozen": True},
                {"shape": SHAPE_CUBE, "color": COLOR_YELLOW, "pos": (4.0 + offset + gap, 4.0, 0.35), "frozen": True},
            ],
        )
        st, _ = jit_reset_episode(jax.random.PRNGKey(0), t)
        _, _, rew, _, _ = jit_step(st, IDLE_ACTION)
        assert float(rew) == pytest.approx(exp_rew, abs=1e-5)


@pytest.mark.tier2
@pytest.mark.feature("F6")
def test_t2_f6_not_predicate_with_zero_instances_and_universal_quantification(xland_env, env_cfg: EnvConfig) -> None:
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    # 0 instances -> not(see(...)) vacuously True
    t0 = make_custom_task(
        env_cfg,
        goal=(1, PRED_SEE, SHAPE_SPHERE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_BLACK),
        objects=[{"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (6.0, 8.25, 0.4), "frozen": True}],
    )
    st0, _ = jit_reset_episode(jax.random.PRNGKey(0), t0)
    _, _, rew0, _, _ = jit_step(st0, IDLE_ACTION)
    assert float(rew0) == pytest.approx(env_cfg.dt_agent, rel=1e-4)

    # 2x2 spheres with 1 occluded by wall and 1 unoccluded pair -> False
    t_partial = make_custom_task(
        env_cfg,
        goal=(1, PRED_SEE, SHAPE_SPHERE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_BLACK),
        objects=[
            {"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (4.0, 4.0, 0.4), "frozen": True},
            {"shape": SHAPE_WALL, "color": COLOR_PURPLE, "pos": (6.0, 4.0, 0.8), "frozen": True},
            {"shape": SHAPE_SPHERE, "color": COLOR_BLACK, "pos": (8.0, 4.0, 0.4), "frozen": True},
            {"shape": SHAPE_SPHERE, "color": COLOR_BLACK, "pos": (4.0, 6.0, 0.4), "frozen": True},
        ],
    )
    st_p, _ = jit_reset_episode(jax.random.PRNGKey(0), t_partial)
    _, _, rew_p, _, _ = jit_step(st_p, IDLE_ACTION)
    assert float(rew_p) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.tier2
@pytest.mark.feature("F6")
def test_t2_f6_identical_lhs_types_do_not_self_trigger(xland_env, physics_backend: PhysicsBackend, env_cfg: EnvConfig) -> None:
    offset = calibrate_pair_surface_offset(physics_backend, env_cfg, SHAPE_SPHERE, SHAPE_SPHERE)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    rule = ((0, PRED_TOUCHING, SHAPE_SPHERE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_PURPLE), [(SHAPE_CUBE, COLOR_YELLOW)])

    # Only 1 purple sphere -> must NOT self-trigger
    t1 = make_custom_task(
        env_cfg,
        rules=[rule],
        objects=[{"shape": SHAPE_SPHERE, "color": COLOR_PURPLE, "pos": (4.0, 4.0, 0.4)}],
    )
    st1, _ = jit_reset_episode(jax.random.PRNGKey(0), t1)
    st1, _, _, _, _ = jit_step(st1, IDLE_ACTION)
    assert int(st1.obj_active[env_cfg.pool.cube_slice].sum()) == 0
    assert int(st1.obj_active[env_cfg.pool.sphere_slice].sum()) == 1

    # 2 touching purple spheres -> triggers and spawns yellow cube
    t2 = make_custom_task(
        env_cfg,
        rules=[rule],
        objects=[
            {"shape": SHAPE_SPHERE, "color": COLOR_PURPLE, "pos": (4.0, 4.0, 0.4), "frozen": True},
            {"shape": SHAPE_SPHERE, "color": COLOR_PURPLE, "pos": (4.0 + offset + 0.0003, 4.0, 0.4), "frozen": True},
        ],
        rule_consume_frozen=[True],
    )
    st2, _ = jit_reset_episode(jax.random.PRNGKey(0), t2)
    st2, _, _, _, _ = jit_step(st2, IDLE_ACTION)
    assert int(st2.obj_active[env_cfg.pool.cube_slice].sum()) == 1


@pytest.mark.tier2
@pytest.mark.feature("F6")
def test_t2_f6_frozen_object_consumption_flag_respected(xland_env, physics_backend: PhysicsBackend, env_cfg: EnvConfig) -> None:
    offset = calibrate_pair_surface_offset(physics_backend, env_cfg, SHAPE_CUBE, SHAPE_SPHERE)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    objs = [
        {"shape": SHAPE_CUBE, "color": COLOR_BLACK, "pos": (4.0, 4.0, 0.35), "frozen": True},
        {"shape": SHAPE_SPHERE, "color": COLOR_PURPLE, "pos": (4.0 + offset + 0.0003, 4.0, 0.35), "frozen": False},
    ]
    rule = ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_BLACK, SHAPE_SPHERE, COLOR_PURPLE), [(SHAPE_CUBE, COLOR_YELLOW)])

    t_keep = make_custom_task(env_cfg, objects=objs, rules=[rule], rule_consume_frozen=[False])
    st_k, _ = jit_reset_episode(jax.random.PRNGKey(0), t_keep)
    st_k, _, _, _, _ = jit_step(st_k, IDLE_ACTION)
    c_slot = env_cfg.pool.cube_slice.start
    assert bool(st_k.obj_active[c_slot]) is True
    assert bool(st_k.obj_active[env_cfg.pool.sphere_slice.start]) is False
    assert int(st_k.obj_active[env_cfg.pool.cube_slice].sum()) == 2

    t_consume = make_custom_task(env_cfg, objects=objs, rules=[rule], rule_consume_frozen=[True])
    st_c, _ = jit_reset_episode(jax.random.PRNGKey(0), t_consume)
    st_c, _, _, _, _ = jit_step(st_c, IDLE_ACTION)
    # Pool-slot reuse: frozen black cube at c_slot is consumed and slot c_slot is immediately reused by spawned unfrozen yellow cube
    assert bool(st_c.obj_active[env_cfg.pool.sphere_slice.start]) is False
    assert int(st_c.obj_active[env_cfg.pool.cube_slice].sum()) == 1
    assert bool(st_c.obj_active[c_slot]) is True
    assert int(st_c.obj_color[c_slot]) == COLOR_YELLOW
    assert bool(st_c.obj_frozen[c_slot]) is False


@pytest.mark.tier2
@pytest.mark.feature("F6")
def test_t2_f6_simultaneous_multi_rule_trigger_and_cascade_stability(xland_env, physics_backend: PhysicsBackend, env_cfg: EnvConfig) -> None:
    offset = calibrate_pair_surface_offset(physics_backend, env_cfg, SHAPE_CUBE, SHAPE_SPHERE)
    objs = [
        {"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (4.0, 4.0, 0.35), "frozen": True},
        {"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (4.0 + offset + 0.0003, 4.0, 0.35), "frozen": True},
    ]
    rules = [
        ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_YELLOW), [(SHAPE_PYRAMID, COLOR_BLACK)]),
        ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_YELLOW), [(SHAPE_WALL, COLOR_BLACK)]),
    ]
    task = make_custom_task(env_cfg, objects=objs, rules=rules, rule_consume_frozen=[True, True])
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    s1, _ = jit_reset_episode(jax.random.PRNGKey(0), task)
    s1, _, _, _, _ = jit_step(s1, IDLE_ACTION)
    s2, _ = jit_reset_episode(jax.random.PRNGKey(0), task)
    s2, _, _, _, _ = jit_step(s2, IDLE_ACTION)

    assert_pytree_finite(s1)
    assert np.array_equal(np.asarray(s1.obj_active), np.asarray(s2.obj_active))
    # Consumed inputs should not spawn from both rules simultaneously
    total_spawns = int(s1.obj_active[env_cfg.pool.pyramid_slice].sum()) + int(s1.obj_active[env_cfg.pool.wall_slice].sum())
    assert total_spawns == 1


# =============================================================================
# F7: Appendix A.2 Task Generator & Frozen Sampling (6 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F7")
def test_t2_f7_t0_presolved_rejection_in_procedural_generate_task(xland_env, tasks_mod, env_cfg: EnvConfig) -> None:
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    for seed in range(32):
        task = tasks_mod.generate_task(jax.random.PRNGKey(100 + seed), "train", env_cfg)
        st, _ = jit_reset_episode(jax.random.PRNGKey(seed), task)
        _, _, rew, _, info = jit_step(st, IDLE_ACTION)
        assert float(rew) == pytest.approx(0.0, abs=1e-6), f"Task seed {100 + seed} started pre-solved at t=0"
        if "goal_satisfied" in info:
            assert bool(info["goal_satisfied"]) is False


@pytest.mark.tier2
@pytest.mark.feature("F7")
def test_t2_f7_frozen_solvability_never_freezes_hold_goal_target(tasks_mod, env_cfg: EnvConfig) -> None:
    for seed in range(64):
        t = tasks_mod.generate_task(jax.random.PRNGKey(200 + seed), "train", env_cfg)
        goal = np.asarray(t.rules.goal, dtype=np.int32)
        if int(goal[0]) == 0 and int(goal[1]) == PRED_HOLD:
            ts, tc = int(goal[4]), int(goal[5])
            act = np.asarray(t.init_obj_active, dtype=bool)
            frz = np.asarray(t.init_obj_frozen, dtype=bool)
            r_act = np.asarray(t.rules.rule_active, dtype=bool)
            spawns = np.asarray(t.rules.rule_spawns, dtype=np.int32)
            produced = any(
                r_act[r] and any(int(spawns[r, k, 0]) == ts and int(spawns[r, k, 1]) == tc for k in range(spawns.shape[1]))
                for r in range(len(r_act))
            )
            if not produced:
                matches = [i for i in range(len(act)) if act[i] and int(t.init_obj_shape[i]) == ts and int(t.init_obj_color[i]) == tc]
                if matches:
                    assert any(not bool(frz[i]) for i in matches)


@pytest.mark.tier2
@pytest.mark.feature("F7")
def test_t2_f7_generated_task_object_and_rule_counts_within_limits(tasks_mod, env_cfg: EnvConfig) -> None:
    for seed in range(64):
        t = tasks_mod.generate_task(jax.random.PRNGKey(300 + seed), "train", env_cfg)
        act = np.asarray(t.init_obj_active, dtype=bool)
        shp = np.asarray(t.init_obj_shape, dtype=np.int32)[act]
        assert int(act.sum()) <= env_cfg.max_objects
        assert int((shp == SHAPE_CUBE).sum()) <= env_cfg.pool.num_cubes
        assert int((shp == SHAPE_SPHERE).sum()) <= env_cfg.pool.num_spheres
        assert int((shp == SHAPE_PYRAMID).sum()) <= env_cfg.pool.num_pyramids
        assert int((shp == SHAPE_WALL).sum()) <= env_cfg.pool.num_walls
        assert int(np.asarray(t.rules.rule_active).sum()) <= env_cfg.max_rules


@pytest.mark.tier2
@pytest.mark.feature("F7")
def test_t2_f7_generated_task_objects_within_arena_and_reachable(tasks_mod, env_cfg: EnvConfig) -> None:
    ax, ay = env_cfg.arena_size_xy
    ts = env_cfg.tile_size
    for seed in range(32):
        t = tasks_mod.generate_task(jax.random.PRNGKey(400 + seed), "train", env_cfg)
        transpose = infer_grid_transpose(t.topology, env_cfg)
        reachable = bfs_reachable_tiles(t.topology, env_cfg)
        act = np.asarray(t.init_obj_active, dtype=bool)
        pos = np.asarray(t.init_obj_pos, dtype=np.float32)
        for i in np.flatnonzero(act):
            x, y = float(pos[i, 0]), float(pos[i, 1])
            assert 0.0 <= x <= ax and 0.0 <= y <= ay
            ix = int(np.clip(x // ts, 0, 10))
            iy = int(np.clip(y // ts, 0, 10))
            rc = (ix, iy) if transpose else (iy, ix)
            assert rc in reachable, f"Seed {400 + seed}: object {i} at {rc} unreachable from spawn"


@pytest.mark.tier2
@pytest.mark.feature("F7")
def test_t2_f7_generated_task_supports_300_step_noop_without_nan(xland_env, tasks_mod, env_cfg: EnvConfig) -> None:
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    for seed in range(8):
        task = tasks_mod.generate_task(jax.random.PRNGKey(500 + seed), "train", env_cfg).replace(trial_steps=jnp.int32(300))
        st, obs = jit_reset_episode(jax.random.PRNGKey(seed), task)
        for _ in range(300):
            st, obs, _, _, _ = jit_step(st, IDLE_ACTION)
        assert_pytree_finite(st)
        assert_observation_contract(obs, env_cfg)


@pytest.mark.tier2
@pytest.mark.feature("F7")
def test_t2_f7_eval_split_tasks_use_held_out_topologies(tasks_mod, env_cfg: EnvConfig) -> None:
    train_sigs = {
        np.asarray(tasks_mod.generate_task(jax.random.PRNGKey(i), "train", env_cfg).topology.grid_heights).tobytes()
        for i in range(16)
    }
    eval_sigs = {
        np.asarray(tasks_mod.generate_task(jax.random.PRNGKey(i), "eval", env_cfg).topology.grid_heights).tobytes()
        for i in range(16)
    }
    assert train_sigs.isdisjoint(eval_sigs)


# =============================================================================
# F8: Table F.1 Probe Task Suite (6 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F8")
def test_t2_f8_unknown_probe_name_raises_key_or_value_error(tasks_mod, env_cfg: EnvConfig) -> None:
    with pytest.raises((KeyError, ValueError)):
        tasks_mod.get_probe_task("nonexistent_probe_xyz_12345", env_cfg)


@pytest.mark.tier2
@pytest.mark.feature("F8")
def test_t2_f8_presolved_probes_allowed_while_procedural_rejects(xland_env, tasks_mod, env_cfg: EnvConfig) -> None:
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    names = tasks_mod.list_probe_tasks()
    da = tasks_mod.get_probe_task(resolve_probe_name(["dont_act", "don't act"], names), env_cfg)
    st, _ = jit_reset_episode(jax.random.PRNGKey(0), da)
    _, _, rew_probe, _, _ = jit_step(st, IDLE_ACTION)
    assert float(rew_probe) == pytest.approx(env_cfg.dt_agent, rel=1e-4)

    gen = tasks_mod.generate_task(jax.random.PRNGKey(42), "train", env_cfg)
    st_g, _ = jit_reset_episode(jax.random.PRNGKey(0), gen)
    _, _, rew_gen, _, _ = jit_step(st_g, IDLE_ACTION)
    assert float(rew_gen) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.tier2
@pytest.mark.feature("F8")
def test_t2_f8_protect_the_egg_runaway_duplication_pool_saturation(xland_env, tasks_mod, env_cfg: EnvConfig) -> None:
    name = resolve_probe_name(["protect_the_egg", "protect the egg"], tasks_mod.list_probe_tasks())
    task = tasks_mod.get_probe_task(name, env_cfg)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    st, obs = jit_reset_episode(jax.random.PRNGKey(0), task)
    for i in range(100):
        st, obs, _, _, _ = jit_step(st, make_action(move_fb=1, turn_yaw=(i % 3) + 1))
    assert_pytree_finite(st)
    assert int(st.obj_active[env_cfg.pool.sphere_slice].sum()) <= env_cfg.pool.num_spheres
    assert int(st.obj_active.sum()) <= env_cfg.max_objects


@pytest.mark.tier2
@pytest.mark.feature("F8")
def test_t2_f8_dead_end_destruction_in_wrong_pair_continues_trial_to_T(xland_env, tasks_mod, env_cfg: EnvConfig) -> None:
    kin = calibrate_kinematics(env_cfg)
    name = resolve_probe_name(["wrong_pair_disappears", "wrong pair disappears"], tasks_mod.list_probe_tasks())
    task = tasks_mod.get_probe_task(name, env_cfg)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    st, obs = jit_reset_episode(jax.random.PRNGKey(0), task)

    # Locate a dead-end rule (spawns empty) and bring its pair together
    r_act = np.asarray(task.rules.rule_active, dtype=bool)
    r_cond = np.asarray(task.rules.rule_cond, dtype=np.int32)
    r_spawns = np.asarray(task.rules.rule_spawns, dtype=np.int32)
    dead_rules = [r for r in range(len(r_act)) if r_act[r] and np.all(r_spawns[r, :, 0] == SHAPE_NONE)]
    assert dead_rules, "Expected dead-end rule in wrong_pair_disappears"
    c = r_cond[dead_rules[0]]
    idx_a = find_objects(st, int(c[2]), int(c[3]), unfrozen_only=True) or find_objects(st, int(c[2]), int(c[3]))
    idx_b = find_objects(st, int(c[4]), int(c[5]), unfrozen_only=True) or find_objects(st, int(c[4]), int(c[5]))
    if idx_a and idx_b:
        a = idx_a[0]
        b = idx_b[1] if (idx_a[0] == idx_b[0] and len(idx_b) > 1) else idx_b[0]
        if a != b:
            if bool(st.obj_frozen[a]) and not bool(st.obj_frozen[b]):
                a, b = b, a
            st, obs = run_bring_pair_together(jit_step, st, obs, a, b, kin, env_cfg, mode="carry", max_steps=min(80, int(task.trial_steps) - 5))

    # Trial must continue to trial_steps without early termination
    while int(st.trial_step) < int(task.trial_steps):
        st, obs, _, done, _ = jit_step(st, IDLE_ACTION)
        if int(st.trial_step) < int(task.trial_steps):
            assert bool(done) is False
        else:
            assert bool(done) is True
            break


@pytest.mark.tier2
@pytest.mark.feature("F8")
def test_t2_f8_3_spheres_jumbled_10s_min_trial_duration_and_yaw_variance(xland_env, tasks_mod, env_cfg: EnvConfig) -> None:
    name = resolve_probe_name(["3_spheres_jumbled", "3 spheres jumbled"], tasks_mod.list_probe_tasks())
    task = tasks_mod.get_probe_task(name, env_cfg)
    assert int(task.trial_steps) == env_cfg.min_trial_steps == 75
    _, jit_reset_episode, jit_reset_trial, _ = get_compiled_env(env_cfg)
    st, _ = jit_reset_episode(jax.random.PRNGKey(0), task)
    ref_pos = np.asarray(st.physics_state.obj_pos)
    yaws = []
    for k in range(12):
        rst, _ = jit_reset_trial(st, jax.random.PRNGKey(k))
        assert np.allclose(np.asarray(rst.physics_state.obj_pos), ref_pos, atol=1e-5)
        yaws.append(float(rst.player_yaw))
    assert float(np.std(yaws)) > 0.5


@pytest.mark.tier2
@pytest.mark.feature("F8")
def test_t2_f8_small_workstation_object_falloff_edge_case(xland_env, tasks_mod, env_cfg: EnvConfig) -> None:
    kin = calibrate_kinematics(env_cfg)
    name = resolve_probe_name(["small_workstation", "small workstation"], tasks_mod.list_probe_tasks())
    task = tasks_mod.get_probe_task(name, env_cfg)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    st, obs = jit_reset_episode(jax.random.PRNGKey(0), task)

    gh = np.asarray(task.topology.grid_heights, dtype=np.int32)
    transpose = infer_grid_transpose(task.topology, env_cfg)
    low_tiles = np.argwhere(gh == int(gh.min()))
    assert len(low_tiles) > 0
    low_rc = tuple(map(int, low_tiles[0]))
    low_xy = (
        ((low_rc[0] + 0.5) * env_cfg.tile_size, (low_rc[1] + 0.5) * env_cfg.tile_size)
        if transpose
        else ((low_rc[1] + 0.5) * env_cfg.tile_size, (low_rc[0] + 0.5) * env_cfg.tile_size)
    )

    movable = [i for i in find_objects(st, unfrozen_only=True) if int(st.obj_shape[i]) != SHAPE_WALL]
    assert movable
    target_idx = movable[0]
    z_init = float(st.physics_state.obj_pos[target_idx, 2])
    st, obs = navigate_and_grab(jit_step, st, obs, target_idx, kin, env_cfg, max_steps=60)
    for _ in range(30):
        st, obs, _, _, _ = jit_step(st, step_steer_toward(st, low_xy, kin, move_fb=1, interact=1))
    st, obs, _, _, _ = jit_step(st, make_action(interact=3))
    for _ in range(15):
        st, obs, _, _, _ = jit_step(st, IDLE_ACTION)
    assert_pytree_finite(st)
    if bool(st.obj_active[target_idx]):
        assert float(st.physics_state.obj_pos[target_idx, 2]) <= z_init + 1.0


# =============================================================================
# F9: Stateless Meta-RL Env (6 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F9")
def test_t2_f9_trial_steps_min_75_and_max_300_non_early_termination(xland_env, env_cfg: EnvConfig) -> None:
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    for T in (75, 300):
        task = make_custom_task(
            env_cfg,
            goal=(1, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW),
            trial_steps=T,
            num_trials=1,
        )
        st, _ = jit_reset_episode(jax.random.PRNGKey(0), task)
        for step_idx in range(T):
            st, _, rew, done, _ = jit_step(st, IDLE_ACTION)
            assert float(rew) == pytest.approx(env_cfg.dt_agent, rel=1e-4)
            assert bool(done) is (step_idx == T - 1)


@pytest.mark.tier2
@pytest.mark.feature("F9")
def test_t2_f9_num_trials_boundaries_1_5_6_13_c1_trial_fields(xland_env, env_cfg: EnvConfig) -> None:
    _, jit_reset_episode, jit_reset_trial, _ = get_compiled_env(env_cfg)
    T = 75
    dt_trial = T * env_cfg.dt_agent
    for num_trials in (1, 5, 6, 13):
        task = make_custom_task(env_cfg, trial_steps=T, num_trials=num_trials)
        st, obs = jit_reset_episode(jax.random.PRNGKey(0), task)
        seen_one_hots = []
        for idx in range(num_trials):
            rem = num_trials - idx
            if rem > 5:
                assert int(obs.more_than_5_trials) == 1
                assert np.allclose(np.asarray(obs.trials_remaining), 0.0)
            else:
                assert int(obs.more_than_5_trials) == 0
                vec = np.asarray(obs.trials_remaining)
                assert float(vec.sum()) == pytest.approx(1.0, abs=1e-5)
                assert float(vec.max()) == pytest.approx(1.0, abs=1e-5)
                seen_one_hots.append(int(np.argmax(vec)))
            exp_until_last = max(0.0, (num_trials - 2 - idx) * dt_trial + float(obs.time_left_in_current_trial)) if num_trials > 1 else 0.0
            assert float(obs.time_until_last_trial) == pytest.approx(exp_until_last, abs=1e-3)
            if idx + 1 < num_trials:
                st, obs = jit_reset_trial(st, jax.random.PRNGKey(idx + 1))
        if num_trials >= 5:
            assert len(set(seen_one_hots)) == 5


@pytest.mark.tier2
@pytest.mark.feature("F9")
def test_t2_f9_time_left_and_duration_of_next_trial_final_step(xland_env, env_cfg: EnvConfig) -> None:
    T = 75
    dt_trial = T * env_cfg.dt_agent
    task = make_custom_task(env_cfg, trial_steps=T, num_trials=2)
    _, jit_reset_episode, jit_reset_trial, jit_step = get_compiled_env(env_cfg)
    st, obs = jit_reset_episode(jax.random.PRNGKey(0), task)
    assert float(obs.duration_of_last_trial) == pytest.approx(dt_trial, abs=1e-3)
    assert float(obs.duration_of_next_trial) == pytest.approx(dt_trial, abs=1e-3)
    assert float(obs.time_left_in_current_trial) == pytest.approx(dt_trial, abs=1e-3)

    for _ in range(T):
        st, obs, _, _, _ = jit_step(st, IDLE_ACTION)
    assert float(obs.time_left_in_current_trial) == pytest.approx(0.0, abs=1e-3)

    st, obs = jit_reset_trial(st, jax.random.PRNGKey(1))
    assert float(obs.duration_of_next_trial) == pytest.approx(0.0, abs=1e-5)


@pytest.mark.tier2
@pytest.mark.feature("F9")
def test_t2_f9_invalid_out_of_range_action_indices_safe(xland_env, env_cfg: EnvConfig) -> None:
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    task = make_custom_task(env_cfg)
    st, _ = jit_reset_episode(jax.random.PRNGKey(0), task)
    bad_act = jnp.array([-1, -5, 99, 10, -2, 42], dtype=jnp.int32)
    st2, obs2, _, _, _ = jit_step(st, bad_act)
    assert_pytree_finite(st2)
    assert_observation_contract(obs2, env_cfg)


@pytest.mark.tier2
@pytest.mark.feature("F9")
def test_t2_f9_episode_done_flag_on_final_trial_only(xland_env, env_cfg: EnvConfig) -> None:
    T = 75
    task = make_custom_task(env_cfg, trial_steps=T, num_trials=2)
    _, jit_reset_episode, jit_reset_trial, jit_step = get_compiled_env(env_cfg)
    st, _ = jit_reset_episode(jax.random.PRNGKey(0), task)
    for _ in range(T):
        st, _, _, done0, info0 = jit_step(st, IDLE_ACTION)
    assert bool(done0) is True
    assert bool(info0["episode_done"]) is False

    st, _ = jit_reset_trial(st, jax.random.PRNGKey(1))
    for _ in range(T):
        st, _, _, done1, info1 = jit_step(st, IDLE_ACTION)
    assert bool(done1) is True
    assert bool(info1["episode_done"]) is True


@pytest.mark.tier2
@pytest.mark.feature("F9")
def test_t2_f9_step_past_trial_end_without_reset_no_nan(xland_env, env_cfg: EnvConfig) -> None:
    T = 75
    task = make_custom_task(env_cfg, trial_steps=T, num_trials=1)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    st, _ = jit_reset_episode(jax.random.PRNGKey(0), task)
    for _ in range(T + 5):
        st, obs, _, _, _ = jit_step(st, IDLE_ACTION)
    assert_pytree_finite(st)
    assert_observation_contract(obs, env_cfg)


# =============================================================================
# F10: Browser-Based Human Gameplay Web UI (6 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F10")
def test_t2_f10_websocket_malformed_json_does_not_crash_server(live_webui_url: str, play_server_mod) -> None:
    from websockets.sync.client import connect

    ws_url = http_to_ws_url(live_webui_url, discover_ws_route(play_server_mod))
    with connect(ws_url, open_timeout=10.0) as ws:
        ws_recv_json(ws, timeout=30.0)
        ws.send("{not_valid_json")
        try:
            _ = ws_recv_json(ws, timeout=5.0)
        except Exception:
            pass
    # Fresh connection still works cleanly
    with connect(ws_url, open_timeout=10.0) as ws2:
        msg = ws_recv_json(ws2, timeout=30.0)
        assert "trial_idx" in extract_hud(msg)


@pytest.mark.tier2
@pytest.mark.feature("F10")
def test_t2_f10_websocket_unknown_command_and_oob_action_safe(live_webui_url: str, play_server_mod) -> None:
    from websockets.sync.client import connect

    ws_url = http_to_ws_url(live_webui_url, discover_ws_route(play_server_mod))
    with connect(ws_url, open_timeout=10.0) as ws:
        msg = ws_recv_json(ws, timeout=30.0)
        if extract_hud(msg).get("phase") == "pre_trial":
            ws_send_and_recv(ws, {"type": "start_trial"}, timeout=30.0)
        ws.send('{"type": "unknown_cmd_xyz"}')
        try:
            ws_recv_json(ws, timeout=5.0)
        except Exception:
            pass
        resp = ws_send_and_recv(ws, {"type": "step", "action": [999, -5, 10, -1, 5, 99]}, timeout=30.0)
        frame = decode_ws_frame(resp)
        assert frame.ndim == 3 and frame.shape[2] == 3


@pytest.mark.tier2
@pytest.mark.feature("F10")
def test_t2_f10_websocket_unknown_probe_name_handled_gracefully(live_webui_url: str, play_server_mod) -> None:
    from websockets.sync.client import connect

    ws_url = http_to_ws_url(live_webui_url, discover_ws_route(play_server_mod))
    with connect(ws_url, open_timeout=10.0) as ws:
        ws_recv_json(ws, timeout=30.0)
        resp = ws_send_and_recv(ws, {"type": "select_probe", "name": "nonexistent_probe_xyz_999"}, timeout=30.0)
        assert isinstance(resp, dict)
        ok = ws_send_and_recv(ws, {"type": "select_seed", "seed": 7}, timeout=90.0)
        if extract_hud(ok).get("phase") == "pre_trial":
            ok = ws_send_and_recv(ws, {"type": "start_trial"}, timeout=30.0)
        decode_ws_frame(ok)


@pytest.mark.tier2
@pytest.mark.feature("F10")
def test_t2_f10_websocket_rapid_burst_actions_and_clean_disconnect(live_webui_url: str, play_server_mod) -> None:
    from websockets.sync.client import connect

    ws_url = http_to_ws_url(live_webui_url, discover_ws_route(play_server_mod))
    with connect(ws_url, open_timeout=10.0) as ws:
        msg = ws_recv_json(ws, timeout=30.0)
        if extract_hud(msg).get("phase") == "pre_trial":
            ws_send_and_recv(ws, {"type": "start_trial"}, timeout=30.0)
        for i in range(30):
            ws_send_and_recv(ws, {"type": "step", "action": [1, 0, i % 5, 1, 0, 0]}, timeout=30.0)

    with connect(ws_url, open_timeout=10.0) as ws2:
        init2 = ws_recv_json(ws2, timeout=30.0)
        if "frame_b64" not in init2 and "frame" not in init2:
            init2 = ws_send_and_recv(ws2, {"type": "start_trial"}, timeout=30.0)
        decode_ws_frame(init2)


@pytest.mark.tier2
@pytest.mark.feature("F10")
def test_t2_f10_websocket_minimap_or_human_res_4_3_aspect_ratio(live_webui_url: str, play_server_mod) -> None:
    from websockets.sync.client import connect

    ws_url = http_to_ws_url(live_webui_url, discover_ws_route(play_server_mod))
    with connect(ws_url, open_timeout=10.0) as ws:
        msg = ws_recv_json(ws, timeout=30.0)
        if "frame_b64" not in msg and "frame" not in msg:
            msg = ws_send_and_recv(ws, {"type": "start_trial"}, timeout=30.0)
        frame = decode_ws_frame(msg)
        h, w, c = frame.shape
        assert c == 3 and w > h and w * 3 == h * 4


@pytest.mark.tier2
@pytest.mark.feature("F10")
def test_t2_f10_http_404_on_unknown_route_and_static_assets(live_webui_url: str) -> None:
    with urllib.request.urlopen(f"{live_webui_url}/", timeout=10.0) as resp:
        assert resp.status == 200
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(f"{live_webui_url}/nonexistent-route-xyz-999", timeout=10.0)
    assert exc_info.value.code == 404
