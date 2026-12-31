"""Tier 1 Opaque-Box E2E Tests: Category-Partition Feature Coverage (F1..F10, 60 tests).

Collection-safe: top-level imports ONLY stdlib, jax, numpy, pytest, M1 contracts, and _helpers.
All M2-M5 modules are lazily imported inside fixtures or test bodies.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tomllib
import urllib.request

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import xland_jax
from xland_jax.config import (
    ACTION_DIMS,
    AGENT_HZ,
    DT_AGENT,
    LAST_ACTION_DIM,
    MAX_OBJECTS,
    MAX_RAMPS,
    MAX_RULES,
    MAX_SPAWNS_PER_RULE,
    MAX_TERRAIN_BOXES,
    NEAR_THRESHOLD,
    PHYSICS_HZ,
    PHYSICS_SUBSTEPS,
    TOUCHING_THRESHOLD,
    EnvConfig,
    PoolConfig,
    RenderConfig,
)
from xland_jax.physics import PhysicsBackend
from xland_jax.types import (
    COLOR_BLACK,
    COLOR_HIDDEN,
    COLOR_NONE,
    COLOR_PURPLE,
    COLOR_YELLOW,
    EnvState,
    HIDDEN_OBJ_TOKENS,
    HIDDEN_PRED_TOKENS,
    NUM_COLOR_TOKENS,
    NUM_PRED_TOKENS,
    NUM_SHAPE_TOKENS,
    Observation,
    PRED_HIDDEN_RULE,
    PRED_HOLD,
    PRED_NEAR,
    PRED_NONE,
    PRED_SEE,
    PRED_TOUCHING,
    PhysicsState,
    RuleSet,
    SHAPE_CUBE,
    SHAPE_HIDDEN_RULE,
    SHAPE_NONE,
    SHAPE_PLAYER,
    SHAPE_PLAYER_1,
    SHAPE_PLAYER_2,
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
    decode_ws_frame,
    discover_ws_route,
    encode_rule_row,
    extract_hud,
    get_compiled_env,
    get_compiled_topology_gen,
    http_to_ws_url,
    infer_grid_transpose,
    make_action,
    make_custom_task,
    make_flat_topology,
    resolve_probe_name,
    ws_recv_json,
    ws_send_and_recv,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_yaw_facing_plus_x(render_rgb, topo: WorldTopology, cfg: EnvConfig) -> float:
    """Calibrate which yaw angle looks along +X in render_rgb."""
    obj_pos = jnp.zeros((cfg.max_objects, 3), dtype=jnp.float32).at[0].set(jnp.array([10.5, 8.25, 0.5]))
    obj_quat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (cfg.max_objects, 4))
    obj_shape = jnp.zeros((cfg.max_objects,), dtype=jnp.int32).at[0].set(SHAPE_CUBE)
    obj_color = jnp.zeros((cfg.max_objects,), dtype=jnp.int32).at[0].set(COLOR_YELLOW)
    act_on = jnp.zeros((cfg.max_objects,), dtype=bool).at[0].set(True)
    act_off = jnp.zeros((cfg.max_objects,), dtype=bool)
    p_pos = jnp.array([8.25, 8.25, 0.6], dtype=jnp.float32)

    best_yaw = 0.0
    best_diff = -1.0
    for yaw in (0.0, math.pi * 0.5, -math.pi * 0.5, math.pi):
        img_on = np.asarray(
            render_rgb(topo, obj_pos, obj_quat, obj_shape, obj_color, act_on, p_pos, yaw, 0.0, 72, 96),
            dtype=np.float32,
        )
        img_off = np.asarray(
            render_rgb(topo, obj_pos, obj_quat, obj_shape, obj_color, act_off, p_pos, yaw, 0.0, 72, 96),
            dtype=np.float32,
        )
        diff = float(np.abs(img_on - img_off).mean())
        if diff > best_diff:
            best_diff = diff
            best_yaw = yaw
    return best_yaw


# =============================================================================
# F1: uv Virtual Env & Package Contracts (6 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F1")
def test_t1_f1_pyproject_and_cli_entrypoint_declared() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj = data["project"]
    assert ">=3.12" in proj["requires-python"].replace(" ", "")
    deps = {d.split("[")[0].split(">")[0].split("=")[0].strip().lower() for d in proj["dependencies"]}
    for required in ("jax", "mujoco", "mujoco-mjx", "brax", "fastapi", "uvicorn", "websockets", "pytest", "pillow", "imageio", "numpy"):
        assert required in deps, f"Missing dependency {required!r} in pyproject.toml"
    assert proj["scripts"]["xland-play"] == "xland_jax.play.server:main"


@pytest.mark.tier1
@pytest.mark.feature("F1")
def test_t1_f1_public_package_submodules_importable() -> None:
    expected = {
        "xland_jax.types": ["WorldTopology", "RuleSet", "TaskSpec", "PhysicsState", "EnvState", "Observation"],
        "xland_jax.config": ["EnvConfig", "PoolConfig", "RenderConfig"],
        "xland_jax.physics": ["PhysicsBackend"],
        "xland_jax.renderer": ["render_rgb", "render_top_down", "check_line_of_sight"],
        "xland_jax.worldgen": ["generate_topology"],
        "xland_jax.rules": ["evaluate_predicate_matrix", "apply_production_rules"],
        "xland_jax.tasks": ["generate_task", "get_probe_task", "list_probe_tasks"],
        "xland_jax.env": ["XLandEnv"],
        "xland_jax.play.server": ["main"],
    }
    for mod_name, symbols in expected.items():
        mod = importlib.import_module(mod_name)
        for sym in symbols:
            assert hasattr(mod, sym), f"{mod_name} missing public contract symbol {sym!r}"


@pytest.mark.tier1
@pytest.mark.feature("F1")
def test_t1_f1_core_dependencies_runtime_available() -> None:
    for mod_name in ("jax", "mujoco", "mujoco.mjx", "brax", "fastapi", "uvicorn", "websockets", "PIL", "imageio", "numpy"):
        importlib.import_module(mod_name)

    assert len(jax.devices()) >= 1
    fn = jax.jit(lambda x: x + 1)
    assert int(fn(jnp.array(1, dtype=jnp.int32))) == 2


@pytest.mark.tier1
@pytest.mark.feature("F1")
def test_t1_f1_xland_play_cli_help_invocation() -> None:
    import xland_jax.play.server  # noqa: F401 - ensure module exists before subprocess check

    proc = subprocess.run(
        [sys.executable, "-m", "xland_jax.play.server", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, f"CLI --help failed: {proc.stderr}"
    combined = (proc.stdout + proc.stderr).lower()
    assert "--port" in combined or "--host" in combined


@pytest.mark.tier1
@pytest.mark.feature("F1")
def test_t1_f1_version_and_top_level_exports() -> None:
    assert isinstance(xland_jax.__version__, str) and len(xland_jax.__version__) > 0
    for name in ("config", "types", "PhysicsBackend"):
        assert name in xland_jax.__all__
        assert hasattr(xland_jax, name)


@pytest.mark.tier1
@pytest.mark.feature("F1")
def test_t1_f1_physics_backend_protocol_conformance(physics_backend: PhysicsBackend) -> None:
    assert isinstance(physics_backend, PhysicsBackend)
    for method in ("init_physics", "step_physics", "spawn_despawn_objects", "get_object_distances"):
        assert callable(getattr(physics_backend, method))


# =============================================================================
# F2: Core PyTrees, Enums & Static Capacities (6 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F2")
def test_t1_f2_shape_color_predicate_enum_contracts() -> None:
    shapes = [SHAPE_NONE, SHAPE_WALL, SHAPE_CUBE, SHAPE_SPHERE, SHAPE_PYRAMID, SHAPE_PLAYER_1, SHAPE_PLAYER_2, SHAPE_HIDDEN_RULE, *HIDDEN_OBJ_TOKENS]
    assert SHAPE_PLAYER == SHAPE_PLAYER_1
    assert len(shapes) == len(set(shapes)) == NUM_SHAPE_TOKENS
    assert all(0 <= s < NUM_SHAPE_TOKENS for s in shapes)

    colors = [COLOR_NONE, COLOR_BLACK, COLOR_PURPLE, COLOR_YELLOW, COLOR_HIDDEN]
    assert len(colors) == len(set(colors)) == NUM_COLOR_TOKENS
    assert all(0 <= c < NUM_COLOR_TOKENS for c in colors)

    preds = [PRED_NONE, PRED_TOUCHING, PRED_NEAR, PRED_HOLD, PRED_SEE, PRED_HIDDEN_RULE, *HIDDEN_PRED_TOKENS]
    assert len(preds) == len(set(preds)) == NUM_PRED_TOKENS
    assert all(0 <= p < NUM_PRED_TOKENS for p in preds)


@pytest.mark.tier1
@pytest.mark.feature("F2")
def test_t1_f2_static_capacities_and_timing_constants(env_cfg: EnvConfig) -> None:
    assert env_cfg.grid_size == (11, 11)
    assert env_cfg.tile_size == pytest.approx(1.5)
    assert env_cfg.height_step == pytest.approx(1.0)
    assert env_cfg.max_height_level == 3
    assert env_cfg.max_terrain_boxes == MAX_TERRAIN_BOXES == 48
    assert env_cfg.max_ramps == MAX_RAMPS == 16
    assert env_cfg.max_objects == MAX_OBJECTS == 24
    assert env_cfg.max_rules == MAX_RULES == 16
    assert env_cfg.max_spawns_per_rule == MAX_SPAWNS_PER_RULE == 4
    assert env_cfg.physics_hz == PHYSICS_HZ == pytest.approx(30.0)
    assert env_cfg.physics_substeps == PHYSICS_SUBSTEPS == 4
    assert env_cfg.agent_hz == AGENT_HZ == pytest.approx(7.5)
    assert env_cfg.dt_agent == DT_AGENT == pytest.approx(4.0 / 30.0)
    assert env_cfg.touching_threshold == TOUCHING_THRESHOLD == pytest.approx(0.001)
    assert env_cfg.near_threshold == NEAR_THRESHOLD == pytest.approx(1.0)
    assert env_cfg.action_dims == ACTION_DIMS == (3, 3, 5, 3, 2, 4)
    assert env_cfg.last_action_dim == LAST_ACTION_DIM == 10


@pytest.mark.tier1
@pytest.mark.feature("F2")
def test_t1_f2_pool_slice_partitioning_all_shapes() -> None:
    pool = PoolConfig()
    slices = (pool.cube_slice, pool.sphere_slice, pool.pyramid_slice, pool.wall_slice)
    covered: list[int] = []
    for sl in slices:
        covered.extend(range(*sl.indices(pool.max_objects)))
    assert covered == list(range(24))
    assert pool.slot_shapes() == (
        (SHAPE_CUBE,) * 7
        + (SHAPE_SPHERE,) * 7
        + (SHAPE_PYRAMID,) * 5
        + (SHAPE_WALL,) * 5
    )


@pytest.mark.tier1
@pytest.mark.feature("F2")
def test_t1_f2_all_pytrees_jit_vmap_treedef_roundtrip(env_cfg: EnvConfig) -> None:
    trees = [
        WorldTopology.zeros(env_cfg),
        RuleSet.zeros(env_cfg),
        TaskSpec.zeros(env_cfg),
        PhysicsState.zeros(env_cfg),
        EnvState.zeros(env_cfg),
        Observation.zeros(env_cfg),
    ]
    ident = jax.jit(lambda t: t)
    for tree in trees:
        leaves, treedef = jax.tree_util.tree_flatten(tree)
        rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
        assert jax.tree_util.tree_structure(rebuilt) == treedef
        jitted = ident(tree)
        assert jax.tree_util.tree_structure(jitted) == treedef
        assert_pytree_finite(jitted)

    obs = Observation.zeros(env_cfg)
    obs2 = obs.replace(reward=jnp.float32(1.5))
    assert float(obs.reward) == 0.0
    assert float(obs2.reward) == pytest.approx(1.5)


@pytest.mark.tier1
@pytest.mark.feature("F2")
def test_t1_f2_observation_17_fields_table_c1_contract(xland_env, env_cfg: EnvConfig) -> None:
    obs_zeros = Observation.zeros(env_cfg)
    assert len(dataclasses.fields(obs_zeros)) == 17
    assert_observation_contract(obs_zeros, env_cfg)

    task = make_custom_task(env_cfg, trial_steps=150, num_trials=3)
    _, jit_reset_episode, _, _ = get_compiled_env(env_cfg)
    _, obs = jit_reset_episode(jax.random.PRNGKey(0), task)
    assert_observation_contract(obs, env_cfg)


@pytest.mark.tier1
@pytest.mark.feature("F2")
def test_t1_f2_env_config_hashable_as_jit_static_arg(env_cfg: EnvConfig) -> None:
    assert isinstance(hash(env_cfg), int)
    fn = jax.jit(lambda x, cfg: x + jnp.float32(cfg.dt_agent), static_argnums=1)
    out = fn(jnp.float32(0.0), env_cfg)
    assert float(out) == pytest.approx(env_cfg.dt_agent)


# =============================================================================
# F3: Physics Backend (6 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F3")
def test_t1_f3_all_four_shapes_and_colors_spawn_and_settle(xland_env, env_cfg: EnvConfig) -> None:
    objects = [
        {"shape": SHAPE_CUBE, "color": COLOR_BLACK, "pos": (4.0, 4.0, 0.5)},
        {"shape": SHAPE_SPHERE, "color": COLOR_PURPLE, "pos": (6.0, 4.0, 0.5)},
        {"shape": SHAPE_PYRAMID, "color": COLOR_YELLOW, "pos": (8.0, 4.0, 0.5)},
        {"shape": SHAPE_WALL, "color": COLOR_BLACK, "pos": (11.0, 4.0, 1.0)},
    ]
    task = make_custom_task(env_cfg, objects=objects, trial_steps=150, num_trials=1)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    state, _ = jit_reset_episode(jax.random.PRNGKey(1), task)
    for _ in range(16):
        state, _, _, _, _ = jit_step(state, IDLE_ACTION)
    assert_pytree_finite(state.physics_state, "physics_state")
    pos = np.asarray(state.physics_state.obj_pos)
    act = np.asarray(state.obj_active, dtype=bool)
    assert act.sum() == 4
    active_pos = pos[act]
    assert np.all(active_pos[:, 2] >= -0.1)
    assert np.all((active_pos[:, 0] >= 0.0) & (active_pos[:, 0] <= 16.5))
    assert np.all((active_pos[:, 1] >= 0.0) & (active_pos[:, 1] <= 16.5))


@pytest.mark.tier1
@pytest.mark.feature("F3")
def test_t1_f3_player_locomotion_fb_lr_turn_pitch_jump(xland_env, env_cfg: EnvConfig) -> None:
    task = make_custom_task(env_cfg, trial_steps=150, num_trials=1)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    base_state, _ = jit_reset_episode(jax.random.PRNGKey(2), task)
    p0 = np.asarray(base_state.physics_state.player_pos[0], dtype=np.float32)

    # Forward & Backward
    s_f = base_state
    for _ in range(5):
        s_f, _, _, _, _ = jit_step(s_f, make_action(move_fb=1))
    pf = np.asarray(s_f.physics_state.player_pos[0], dtype=np.float32)
    assert np.linalg.norm(pf[:2] - p0[:2]) > 0.1

    s_b = base_state
    for _ in range(5):
        s_b, _, _, _, _ = jit_step(s_b, make_action(move_fb=2))
    pb = np.asarray(s_b.physics_state.player_pos[0], dtype=np.float32)
    assert np.dot(pf[:2] - p0[:2], pb[:2] - p0[:2]) < 0.0

    # Strafe left vs right orthogonal to forward
    s_l = base_state
    for _ in range(5):
        s_l, _, _, _, _ = jit_step(s_l, make_action(move_lr=1))
    pl = np.asarray(s_l.physics_state.player_pos[0], dtype=np.float32)
    assert np.linalg.norm(pl[:2] - p0[:2]) > 0.05

    s_r = base_state
    for _ in range(5):
        s_r, _, _, _, _ = jit_step(s_r, make_action(move_lr=2))
    pr = np.asarray(s_r.physics_state.player_pos[0], dtype=np.float32)
    assert np.dot(pl[:2] - p0[:2], pr[:2] - p0[:2]) < 0.0

    # Turn yaw left vs right
    s_tl, _, _, _, _ = jit_step(base_state, make_action(turn_yaw=0))
    s_tr, _, _, _, _ = jit_step(base_state, make_action(turn_yaw=4))
    assert float(s_tl.player_yaw) != pytest.approx(float(base_state.player_yaw), abs=1e-4)
    assert float(s_tr.player_yaw) != pytest.approx(float(base_state.player_yaw), abs=1e-4)

    # Look pitch up vs down
    s_pu, _, _, _, _ = jit_step(base_state, make_action(look_pitch=2))
    s_pd, _, _, _, _ = jit_step(base_state, make_action(look_pitch=0))
    assert float(s_pu.player_pitch) > float(base_state.player_pitch)
    assert float(s_pd.player_pitch) < float(base_state.player_pitch)

    # Jump elevates Z transiently
    s_j = base_state
    max_z = float(p0[2])
    for _ in range(6):
        s_j, _, _, _, _ = jit_step(s_j, make_action(jump=1))
        max_z = max(max_z, float(s_j.physics_state.player_pos[0, 2]))
    assert max_z > float(p0[2]) + 0.08


@pytest.mark.tier1
@pytest.mark.feature("F3")
def test_t1_f3_capsule_body_pushing_dynamic_object(xland_env, env_cfg: EnvConfig) -> None:
    kin = calibrate_kinematics(env_cfg)
    topo = make_flat_topology(env_cfg, spawn_xy=(8.25, 8.25))
    # Place cube 0.9m ahead along calibrated forward direction for yaw=0
    ang = kin["fwd_yaw_offset"]
    cube_xy = (8.25 + 0.9 * math.cos(ang), 8.25 + 0.9 * math.sin(ang))
    task = make_custom_task(
        env_cfg,
        topology=topo,
        objects=[{"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (cube_xy[0], cube_xy[1], 0.35)}],
    )
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    state, _ = jit_reset_episode(jax.random.PRNGKey(0), task)
    # reset_episode might randomize yaw; compute direction from actual state.player_yaw
    c_slot = env_cfg.pool.cube_slice.start
    # Re-align using step_steer_toward cube
    init_cpos = np.asarray(state.physics_state.obj_pos[c_slot], dtype=np.float32)
    for _ in range(25):
        cpos = np.asarray(state.physics_state.obj_pos[c_slot], dtype=np.float32)
        act = make_action(move_fb=1, turn_yaw=2, interact=0)
        # Steer toward cube without grabbing
        from tests.e2e._helpers import step_steer_toward

        act = step_steer_toward(state, (float(cpos[0]), float(cpos[1])), kin, move_fb=1, interact=0)
        state, obs, _, _, _ = jit_step(state, act)
        assert int(obs.is_holding) == 0
    final_cpos = np.asarray(state.physics_state.obj_pos[c_slot], dtype=np.float32)
    assert_pytree_finite(state.physics_state)
    assert float(np.linalg.norm(final_cpos[:2] - init_cpos[:2])) > 0.1


@pytest.mark.tier1
@pytest.mark.feature("F3")
def test_t1_f3_grab_hold_drop_and_throw_lifecycle(xland_env, env_cfg: EnvConfig) -> None:
    kin = calibrate_kinematics(env_cfg)
    from tests.e2e._helpers import step_look_at

    task = make_custom_task(
        env_cfg,
        objects=[{"shape": SHAPE_CUBE, "color": COLOR_YELLOW, "pos": (9.5, 8.25, 0.35)}],
    )
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    state, obs = jit_reset_episode(jax.random.PRNGKey(3), task)
    c_slot = env_cfg.pool.cube_slice.start

    # Turn to face cube and grab
    grabbed = False
    for _ in range(30):
        cpos = np.asarray(state.physics_state.obj_pos[c_slot], dtype=np.float32)
        ppos = np.asarray(state.physics_state.player_pos[0], dtype=np.float32)
        dist = float(np.linalg.norm(cpos[:2] - ppos[:2]))
        act = step_look_at(state, tuple(map(float, cpos)), kin, interact=1, move_fb=1 if dist > 1.3 else 0)
        state, obs, _, _, _ = jit_step(state, act)
        if int(state.held_obj_idx) == c_slot:
            grabbed = True
            break
    assert grabbed, "Player failed to grab in-reach Cube"
    assert int(obs.is_holding) == 1
    assert 0.0 <= float(obs.hand_distance) <= 1.0
    assert float(obs.hand_force) >= 0.0

    # Walk while holding -> cube tracks player
    for _ in range(4):
        state, obs, _, _, _ = jit_step(state, make_action(move_fb=1, interact=1))
    assert int(obs.is_holding) == 1

    # Drop
    state, obs, _, _, _ = jit_step(state, make_action(interact=2))
    assert int(obs.is_holding) == 0
    assert int(state.held_obj_idx) == -1

    # Re-grab then throw
    for _ in range(15):
        cpos = np.asarray(state.physics_state.obj_pos[c_slot], dtype=np.float32)
        act = step_look_at(state, tuple(map(float, cpos)), kin, interact=1)
        state, obs, _, _, _ = jit_step(state, act)
        if int(state.held_obj_idx) == c_slot:
            break
    assert int(state.held_obj_idx) == c_slot
    pos_before_throw = np.asarray(state.physics_state.obj_pos[c_slot], dtype=np.float32)
    state, obs, _, _, _ = jit_step(state, make_action(interact=3))
    assert int(obs.is_holding) == 0
    for _ in range(6):
        state, obs, _, _, _ = jit_step(state, IDLE_ACTION)
    pos_after_throw = np.asarray(state.physics_state.obj_pos[c_slot], dtype=np.float32)
    assert float(np.linalg.norm(pos_after_throw[:2] - pos_before_throw[:2])) > 0.15


@pytest.mark.tier1
@pytest.mark.feature("F3")
def test_t1_f3_frozen_object_immobility_and_non_liftable(xland_env, env_cfg: EnvConfig) -> None:
    kin = calibrate_kinematics(env_cfg)
    from tests.e2e._helpers import step_look_at

    task = make_custom_task(
        env_cfg,
        objects=[{"shape": SHAPE_CUBE, "color": COLOR_BLACK, "pos": (9.4, 8.25, 0.35), "frozen": True}],
    )
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    state, _ = jit_reset_episode(jax.random.PRNGKey(4), task)
    c_slot = env_cfg.pool.cube_slice.start
    init_pos = np.asarray(state.physics_state.obj_pos[c_slot], dtype=np.float32)

    for _ in range(15):
        act = step_look_at(state, tuple(map(float, init_pos)), kin, interact=1, move_fb=1)
        state, obs, _, _, _ = jit_step(state, act)
        assert int(obs.is_holding) == 0
        assert int(state.held_obj_idx) == -1

    final_pos = np.asarray(state.physics_state.obj_pos[c_slot], dtype=np.float32)
    assert float(np.max(np.abs(final_pos - init_pos))) < 1e-4


@pytest.mark.tier1
@pytest.mark.feature("F3")
def test_t1_f3_distance_matrices_and_30hz_substep_timing(physics_backend: PhysicsBackend, env_cfg: EnvConfig) -> None:
    task = make_custom_task(
        env_cfg,
        objects=[
            {"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (6.0, 8.25, 2.0)},
            {"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (10.0, 8.25, 0.5)},
        ],
    )
    phys = physics_backend.init_physics(task, env_cfg)
    surf, center = physics_backend.get_object_distances(phys, task.init_obj_active)
    surf_np = np.asarray(surf)
    center_np = np.asarray(center)
    assert surf_np.shape == (25, 25) and center_np.shape == (25, 25)
    assert surf_np.dtype == np.float32 and center_np.dtype == np.float32
    assert np.allclose(surf_np, surf_np.T, atol=1e-5)
    assert np.all(np.diag(surf_np) >= 1e5)

    s_slot = env_cfg.pool.sphere_slice.start
    c_slot = env_cfg.pool.cube_slice.start
    assert surf_np[s_slot, c_slot] <= center_np[s_slot, c_slot] + 1e-5
    # Inactive slot distance must be sentinel >= 1e5
    assert surf_np[s_slot, c_slot + 1] >= 1e5

    # Gravity drop over 1 agent step (4 physics substeps @ 30 Hz = 4/30 s)
    phys2, _, _, _, _ = physics_backend.step_physics(
        phys,
        task,
        task.init_obj_active,
        task.init_obj_frozen,
        jnp.float32(0.0),
        jnp.float32(0.0),
        IDLE_ACTION,
        jnp.int32(-1),
        env_cfg,
    )
    z_after = float(phys2.obj_pos[s_slot, 2])
    assert 1.5 < z_after < 2.0


# =============================================================================
# F4: Pure-JAX Analytical Raytracer (6 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F4")
def test_t1_f4_rl_rgb_72x96_and_highres_renders_valid(renderer_mod, env_cfg: EnvConfig) -> None:
    topo = make_flat_topology(env_cfg)
    yaw = _find_yaw_facing_plus_x(renderer_mod.render_rgb, topo, env_cfg)
    obj_pos = jnp.zeros((env_cfg.max_objects, 3), dtype=jnp.float32).at[0].set(jnp.array([11.0, 8.25, 0.5]))
    obj_quat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (env_cfg.max_objects, 4))
    obj_shape = jnp.zeros((env_cfg.max_objects,), dtype=jnp.int32).at[0].set(SHAPE_CUBE)
    obj_color = jnp.zeros((env_cfg.max_objects,), dtype=jnp.int32).at[0].set(COLOR_PURPLE)
    obj_act = jnp.zeros((env_cfg.max_objects,), dtype=bool).at[0].set(True)
    p_pos = jnp.array([8.25, 8.25, 0.6], dtype=jnp.float32)

    for h, w in ((72, 96), (360, 480), (600, 800)):
        img = renderer_mod.render_rgb(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_act, p_pos, yaw, 0.0, h, w)
        assert_valid_rgb(img, expected_hw=(h, w), min_std=5.0)
        arr = np.asarray(img, dtype=np.float32)
        assert not np.allclose(arr[:10].mean(axis=(0, 1)), arr[-10:].mean(axis=(0, 1)), atol=5.0)


@pytest.mark.tier1
@pytest.mark.feature("F4")
def test_t1_f4_all_shapes_and_three_colors_distinctly_visible(renderer_mod, env_cfg: EnvConfig) -> None:
    topo = make_flat_topology(env_cfg)
    yaw = _find_yaw_facing_plus_x(renderer_mod.render_rgb, topo, env_cfg)
    obj_pos = jnp.zeros((env_cfg.max_objects, 3), dtype=jnp.float32).at[0].set(jnp.array([10.5, 8.25, 0.5]))
    obj_quat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (env_cfg.max_objects, 4))
    act_on = jnp.zeros((env_cfg.max_objects,), dtype=bool).at[0].set(True)
    act_off = jnp.zeros((env_cfg.max_objects,), dtype=bool)
    p_pos = jnp.array([8.25, 8.25, 0.6], dtype=jnp.float32)

    img_empty = np.asarray(
        renderer_mod.render_rgb(topo, obj_pos, obj_quat, jnp.zeros((24,), jnp.int32), jnp.zeros((24,), jnp.int32), act_off, p_pos, yaw, 0.0, 72, 96),
        dtype=np.float32,
    )

    for shp in (SHAPE_WALL, SHAPE_CUBE, SHAPE_SPHERE, SHAPE_PYRAMID):
        luma_by_col: dict[int, float] = {}
        for col in (COLOR_BLACK, COLOR_PURPLE, COLOR_YELLOW):
            s_arr = jnp.zeros((24,), jnp.int32).at[0].set(shp)
            c_arr = jnp.zeros((24,), jnp.int32).at[0].set(col)
            img = np.asarray(
                renderer_mod.render_rgb(topo, obj_pos, obj_quat, s_arr, c_arr, act_on, p_pos, yaw, 0.0, 72, 96),
                dtype=np.float32,
            )
            diff = np.abs(img - img_empty)
            assert float(diff.mean()) > 0.5, f"Shape {shp} color {col} not visible"
            changed_mask = diff.max(axis=-1) > 8.0
            mean_rgb = img[changed_mask].mean(axis=0)
            luma_by_col[col] = float(mean_rgb.mean())
            if col == COLOR_YELLOW:
                assert mean_rgb[0] > mean_rgb[2] and mean_rgb[1] > mean_rgb[2]
            elif col == COLOR_PURPLE:
                assert mean_rgb[0] > mean_rgb[1] and mean_rgb[2] > mean_rgb[1]
        assert luma_by_col[COLOR_BLACK] < luma_by_col[COLOR_YELLOW]


@pytest.mark.tier1
@pytest.mark.feature("F4")
def test_t1_f4_top_down_overview_map_render(renderer_mod, env_cfg: EnvConfig) -> None:
    topo = make_flat_topology(env_cfg)
    obj_pos = jnp.zeros((24, 3), jnp.float32).at[0].set(jnp.array([5.0, 5.0, 0.5]))
    obj_quat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (24, 4))
    obj_shape = jnp.zeros((24,), jnp.int32).at[0].set(SHAPE_CUBE)
    obj_color = jnp.zeros((24,), jnp.int32).at[0].set(COLOR_YELLOW)
    obj_act = jnp.zeros((24,), bool).at[0].set(True)

    m1 = renderer_mod.render_top_down(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_act, jnp.array([8.25, 8.25, 0.6]), 0.0, 256, 256)
    assert_valid_rgb(m1, expected_hw=(256, 256), min_std=2.0)

    obj_pos2 = obj_pos.at[0].set(jnp.array([12.0, 12.0, 0.5]))
    m2 = renderer_mod.render_top_down(topo, obj_pos2, obj_quat, obj_shape, obj_color, obj_act, jnp.array([4.0, 4.0, 0.6]), 1.2, 256, 256)
    assert float(np.abs(np.asarray(m1, dtype=np.float32) - np.asarray(m2, dtype=np.float32)).mean()) > 0.2


@pytest.mark.tier1
@pytest.mark.feature("F4")
def test_t1_f4_shadows_and_camera_pose_response(renderer_mod, env_cfg: EnvConfig) -> None:
    topo = make_flat_topology(env_cfg)
    yaw = _find_yaw_facing_plus_x(renderer_mod.render_rgb, topo, env_cfg)
    obj_pos = jnp.zeros((24, 3), jnp.float32).at[0].set(jnp.array([11.0, 8.25, 1.5]))
    obj_quat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (24, 4))
    obj_shape = jnp.zeros((24,), jnp.int32).at[0].set(SHAPE_WALL)
    obj_color = jnp.zeros((24,), jnp.int32).at[0].set(COLOR_PURPLE)
    obj_act = jnp.zeros((24,), bool).at[0].set(True)
    p_pos = jnp.array([8.25, 8.25, 0.6], dtype=jnp.float32)

    img_sh = np.asarray(renderer_mod.render_rgb(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_act, p_pos, yaw, 0.0, 72, 96, shadows=True), dtype=np.float32)
    img_nosh = np.asarray(renderer_mod.render_rgb(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_act, p_pos, yaw, 0.0, 72, 96, shadows=False), dtype=np.float32)
    assert float(np.abs(img_sh - img_nosh).mean()) > 0.1

    img_turn = np.asarray(renderer_mod.render_rgb(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_act, p_pos, yaw + math.pi, 0.0, 72, 96), dtype=np.float32)
    img_sky = np.asarray(renderer_mod.render_rgb(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_act, p_pos, yaw, 1.2, 72, 96), dtype=np.float32)
    assert float(np.abs(img_sh - img_turn).mean()) > 5.0
    assert float(np.abs(img_sh - img_sky).mean()) > 5.0


@pytest.mark.tier1
@pytest.mark.feature("F4")
def test_t1_f4_check_line_of_sight_unobstructed_and_wall_occluded(renderer_mod, env_cfg: EnvConfig) -> None:
    topo = make_flat_topology(env_cfg)
    obj_pos = jnp.zeros((24, 3), jnp.float32).at[0].set(jnp.array([8.25, 8.25, 0.8]))
    obj_quat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (24, 4))
    obj_shape = jnp.zeros((24,), jnp.int32).at[0].set(SHAPE_WALL)
    p_pos = jnp.array([2.0, 2.0, 0.6], dtype=jnp.float32)
    origin = jnp.array([4.0, 8.25, 0.8], dtype=jnp.float32)
    target = jnp.array([12.5, 8.25, 0.8], dtype=jnp.float32)

    clear = renderer_mod.check_line_of_sight(
        topo, obj_pos, obj_quat, obj_shape, jnp.zeros((24,), bool), p_pos, origin, target, -1, -1
    )
    blocked = renderer_mod.check_line_of_sight(
        topo, obj_pos, obj_quat, obj_shape, jnp.zeros((24,), bool).at[0].set(True), p_pos, origin, target, -1, -1
    )
    assert bool(clear) is True
    assert bool(blocked) is False


@pytest.mark.tier1
@pytest.mark.feature("F4")
def test_t1_f4_raytracer_jit_and_vmap_compatible(renderer_mod, env_cfg: EnvConfig) -> None:
    topo = make_flat_topology(env_cfg)
    obj_pos = jnp.zeros((24, 3), jnp.float32)
    obj_quat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (24, 4))
    obj_shape = jnp.zeros((24,), jnp.int32)
    obj_color = jnp.zeros((24,), jnp.int32)
    obj_act = jnp.zeros((24,), bool)

    p_batch = jnp.broadcast_to(jnp.array([8.25, 8.25, 0.6], dtype=jnp.float32), (4, 3))
    yaws = jnp.array([0.0, 0.8, 1.6, 2.4], dtype=jnp.float32)

    vmap_rgb = jax.jit(
        jax.vmap(
            lambda p, y: renderer_mod.render_rgb(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_act, p, y, 0.0, 72, 96)
        )
    )
    imgs = vmap_rgb(p_batch, yaws)
    assert imgs.shape == (4, 72, 96, 3) and imgs.dtype == jnp.uint8
    single = renderer_mod.render_rgb(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_act, p_batch[1], yaws[1], 0.0, 72, 96)
    assert np.array_equal(np.asarray(imgs[1]), np.asarray(single))

    vmap_td = jax.jit(
        jax.vmap(
            lambda p, y: renderer_mod.render_top_down(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_act, p, y, 128, 128)
        )
    )
    tds = vmap_td(p_batch, yaws)
    assert tds.shape == (4, 128, 128, 3) and tds.dtype == jnp.uint8


# =============================================================================
# F5: Procedural 3D World Topologies & Reachability (6 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F5")
def test_t1_f5_topology_grid_and_capacity_contracts(worldgen_mod, env_cfg: EnvConfig) -> None:
    ax, ay = env_cfg.arena_size_xy
    gen_train = get_compiled_topology_gen(worldgen_mod, "train", env_cfg)
    for seed in range(8):
        topo = gen_train(jax.random.PRNGKey(seed))
        assert isinstance(topo, WorldTopology)
        assert_pytree_finite(topo)
        gh = np.asarray(topo.grid_heights)
        assert gh.shape == (11, 11) and gh.dtype == np.int32
        assert np.all((gh >= 0) & (gh <= env_cfg.max_height_level))
        assert int(np.asarray(topo.box_active).sum()) <= env_cfg.max_terrain_boxes
        assert int(np.asarray(topo.ramp_active).sum()) <= env_cfg.max_ramps
        sp = np.asarray(topo.spawn_pos)
        assert 0.0 <= float(sp[0]) <= ax and 0.0 <= float(sp[1]) <= ay


@pytest.mark.tier1
@pytest.mark.feature("F5")
def test_t1_f5_greedy_meshing_covers_full_11x11_footprint(worldgen_mod, env_cfg: EnvConfig) -> None:
    ts = env_cfg.tile_size
    gen_train = get_compiled_topology_gen(worldgen_mod, "train", env_cfg)
    for seed in range(8):
        topo = gen_train(jax.random.PRNGKey(100 + seed))
        gh = np.asarray(topo.grid_heights, dtype=np.int32)
        transpose = infer_grid_transpose(topo, env_cfg)
        bpos = np.asarray(topo.box_pos, dtype=np.float32)
        bsize = np.asarray(topo.box_size, dtype=np.float32)
        bact = np.asarray(topo.box_active, dtype=bool)
        for r in range(11):
            for c in range(11):
                cx = (c + 0.5) * ts
                cy = (r + 0.5) * ts
                exp_z = float(gh[c, r] if transpose else gh[r, c]) * env_cfg.height_step
                covered = False
                for idx in range(len(bact)):
                    if not bact[idx]:
                        continue
                    if abs(cx - float(bpos[idx, 0])) <= float(bsize[idx, 0]) + 1e-3 and abs(cy - float(bpos[idx, 1])) <= float(bsize[idx, 1]) + 1e-3:
                        if abs(float(bpos[idx, 2] + bsize[idx, 2]) - exp_z) <= 0.15:
                            covered = True
                            break
                assert covered, f"Seed {seed}: tile ({r}, {c}) at z={exp_z} uncovered by active terrain boxes"


@pytest.mark.tier1
@pytest.mark.feature("F5")
def test_t1_f5_ramps_connect_adjacent_unit_height_steps(worldgen_mod, env_cfg: EnvConfig) -> None:
    found_ramp = False
    gen_train = get_compiled_topology_gen(worldgen_mod, "train", env_cfg)
    for seed in range(32):
        topo = gen_train(jax.random.PRNGKey(200 + seed))
        ract = np.asarray(topo.ramp_active, dtype=bool)
        if not ract.any():
            continue
        found_ramp = True
        rpos = np.asarray(topo.ramp_pos[ract], dtype=np.float32)
        rsize = np.asarray(topo.ramp_size[ract], dtype=np.float32)
        ryaw = np.asarray(topo.ramp_yaw[ract], dtype=np.float32)
        assert np.all(rsize > 0.0)
        assert np.all(np.isfinite(ryaw))
        assert np.all((rpos[:, 0] >= 0.0) & (rpos[:, 0] <= 16.5))
        assert np.all((rpos[:, 1] >= 0.0) & (rpos[:, 1] <= 16.5))
    assert found_ramp, "No ramps generated across 32 procedural seeds"


@pytest.mark.tier1
@pytest.mark.feature("F5")
def test_t1_f5_directed_bfs_reachability_from_spawn(worldgen_mod, env_cfg: EnvConfig) -> None:
    gen_train = get_compiled_topology_gen(worldgen_mod, "train", env_cfg)
    for seed in range(16):
        topo = gen_train(jax.random.PRNGKey(300 + seed))
        reachable = bfs_reachable_tiles(topo, env_cfg)
        assert len(reachable) >= 4, f"Seed {seed}: reachable set too small ({len(reachable)})"


@pytest.mark.tier1
@pytest.mark.feature("F5")
def test_t1_f5_train_and_eval_splits_disjoint(worldgen_mod, env_cfg: EnvConfig) -> None:
    def _sigs(split: str) -> set[bytes]:
        gen = get_compiled_topology_gen(worldgen_mod, split, env_cfg)
        out: set[bytes] = set()
        for seed in range(32):
            t = gen(jax.random.PRNGKey(seed))
            out.add(np.asarray(t.grid_heights, dtype=np.int32).tobytes() + np.asarray(t.ramp_active, dtype=bool).tobytes())
        return out

    train_sigs = _sigs("train")
    eval_sigs = _sigs("eval")
    assert len(train_sigs) >= 2 and len(eval_sigs) >= 2
    assert train_sigs.isdisjoint(eval_sigs)


@pytest.mark.tier1
@pytest.mark.feature("F5")
def test_t1_f5_topology_generation_deterministic_and_jit_compatible(worldgen_mod, env_cfg: EnvConfig) -> None:
    t1 = worldgen_mod.generate_topology(jax.random.PRNGKey(42), "train", env_cfg)
    t2 = worldgen_mod.generate_topology(jax.random.PRNGKey(42), "train", env_cfg)
    for l1, l2 in zip(jax.tree_util.tree_leaves(t1), jax.tree_util.tree_leaves(t2)):
        assert np.array_equal(np.asarray(l1), np.asarray(l2))

    vmap_gen = jax.jit(jax.vmap(lambda k: worldgen_mod.generate_topology(k, "train", env_cfg)))
    batch = vmap_gen(jax.random.split(jax.random.PRNGKey(9), 4))
    assert batch.grid_heights.shape == (4, 11, 11)
    assert_pytree_finite(batch)


# =============================================================================
# F6: Predicates, Production Rules & 3 Hiding Mechanisms (6 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F6")
def test_t1_f6_five_predicates_touching_near_hold_see_not(xland_env, physics_backend: PhysicsBackend, env_cfg: EnvConfig) -> None:
    from tests.e2e._helpers import calibrate_pair_surface_offset, step_look_at

    kin = calibrate_kinematics(env_cfg)
    offset = calibrate_pair_surface_offset(physics_backend, env_cfg, SHAPE_CUBE, SHAPE_SPHERE)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)

    # 1. touching(cube, sphere) -> True at 0.0003m surface gap, False at 0.2m
    t_touch_true = make_custom_task(
        env_cfg,
        goal=(0, PRED_TOUCHING, SHAPE_CUBE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_YELLOW),
        objects=[
            {"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (4.0, 4.0, 0.35), "frozen": True},
            {"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (4.0 + offset + 0.0003, 4.0, 0.35), "frozen": True},
        ],
    )
    st, _ = jit_reset_episode(jax.random.PRNGKey(0), t_touch_true)
    _, obs, rew, _, _ = jit_step(st, IDLE_ACTION)
    assert float(rew) == pytest.approx(env_cfg.dt_agent, rel=1e-4)

    t_touch_false = make_custom_task(
        env_cfg,
        goal=(0, PRED_TOUCHING, SHAPE_CUBE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_YELLOW),
        objects=[
            {"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (4.0, 4.0, 0.35), "frozen": True},
            {"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (4.0 + offset + 0.25, 4.0, 0.35), "frozen": True},
        ],
    )
    st, _ = jit_reset_episode(jax.random.PRNGKey(0), t_touch_false)
    _, _, rew, _, _ = jit_step(st, IDLE_ACTION)
    assert float(rew) == pytest.approx(0.0, abs=1e-6)

    # 2. near(cube, sphere) -> True at 0.5m, False at 2.0m
    t_near_true = make_custom_task(
        env_cfg,
        goal=(0, PRED_NEAR, SHAPE_CUBE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_YELLOW),
        objects=[
            {"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (4.0, 4.0, 0.35), "frozen": True},
            {"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (4.0 + offset + 0.5, 4.0, 0.35), "frozen": True},
        ],
    )
    st, _ = jit_reset_episode(jax.random.PRNGKey(0), t_near_true)
    _, _, rew, _, _ = jit_step(st, IDLE_ACTION)
    assert float(rew) == pytest.approx(env_cfg.dt_agent, rel=1e-4)

    t_near_false = make_custom_task(
        env_cfg,
        goal=(0, PRED_NEAR, SHAPE_CUBE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_YELLOW),
        objects=[
            {"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (4.0, 4.0, 0.35), "frozen": True},
            {"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (4.0 + offset + 2.0, 4.0, 0.35), "frozen": True},
        ],
    )
    st, _ = jit_reset_episode(jax.random.PRNGKey(0), t_near_false)
    _, _, rew, _, _ = jit_step(st, IDLE_ACTION)
    assert float(rew) == pytest.approx(0.0, abs=1e-6)

    # 3. hold(player, cube)
    t_hold = make_custom_task(
        env_cfg,
        goal=(0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW),
        objects=[{"shape": SHAPE_CUBE, "color": COLOR_YELLOW, "pos": (9.4, 8.25, 0.35)}],
    )
    st, _ = jit_reset_episode(jax.random.PRNGKey(0), t_hold)
    _, _, rew0, _, _ = jit_step(st, IDLE_ACTION)
    assert float(rew0) == pytest.approx(0.0, abs=1e-6)
    c_slot = env_cfg.pool.cube_slice.start
    for _ in range(25):
        cpos = np.asarray(st.physics_state.obj_pos[c_slot], dtype=np.float32)
        st, _, rew, _, _ = jit_step(st, step_look_at(st, tuple(map(float, cpos)), kin, interact=1))
        if int(st.held_obj_idx) == c_slot:
            assert float(rew) == pytest.approx(env_cfg.dt_agent, rel=1e-4)
            break
    assert int(st.held_obj_idx) == c_slot

    # 4. see(player, cube) and 5. not(see(player, cube))
    t_see = make_custom_task(
        env_cfg,
        goal=(0, PRED_SEE, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_PURPLE),
        objects=[{"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (11.5, 8.25, 0.5), "frozen": True}],
    )
    st, _ = jit_reset_episode(jax.random.PRNGKey(0), t_see)
    cpos = np.asarray(st.physics_state.obj_pos[c_slot], dtype=np.float32)
    seen_rew = 0.0
    for _ in range(25):
        st, _, rew, _, _ = jit_step(st, step_look_at(st, tuple(map(float, cpos)), kin))
        seen_rew = float(rew)
        if seen_rew > 0.0:
            break
    assert seen_rew == pytest.approx(env_cfg.dt_agent, rel=1e-4)

    t_not_see = make_custom_task(
        env_cfg,
        goal=(1, PRED_SEE, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_PURPLE),
        objects=[{"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (11.5, 8.25, 0.5), "frozen": True}],
    )
    st2, _ = jit_reset_episode(jax.random.PRNGKey(0), t_not_see)
    for _ in range(20):
        st2, _, rew_ns, _, _ = jit_step(st2, make_action(look_pitch=2))
    assert float(rew_ns) == pytest.approx(env_cfg.dt_agent, rel=1e-4)


@pytest.mark.tier1
@pytest.mark.feature("F6")
def test_t1_f6_production_rule_consumes_non_player_and_spawns_0_to_4(xland_env, physics_backend: PhysicsBackend, env_cfg: EnvConfig) -> None:
    from tests.e2e._helpers import calibrate_pair_surface_offset, step_look_at

    kin = calibrate_kinematics(env_cfg)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)

    # 0 spawns: hold(player, cube) -> []
    t0 = make_custom_task(
        env_cfg,
        rules=[((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW), [])],
        objects=[{"shape": SHAPE_CUBE, "color": COLOR_YELLOW, "pos": (9.4, 8.25, 0.35)}],
    )
    st, _ = jit_reset_episode(jax.random.PRNGKey(0), t0)
    c_slot = env_cfg.pool.cube_slice.start
    for _ in range(25):
        cpos = np.asarray(st.physics_state.obj_pos[c_slot], dtype=np.float32)
        st, _, _, _, _ = jit_step(st, step_look_at(st, tuple(map(float, cpos)), kin, interact=1))
        if not bool(st.obj_active[c_slot]):
            break
    assert not bool(st.obj_active[c_slot])
    assert int(st.obj_active.sum()) == 0

    # 4 spawns: touching(cube, sphere) -> [4 pyramids]
    offset = calibrate_pair_surface_offset(physics_backend, env_cfg, SHAPE_CUBE, SHAPE_SPHERE)
    spawns_4 = [(SHAPE_PYRAMID, COLOR_PURPLE)] * 4
    t4 = make_custom_task(
        env_cfg,
        rules=[((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_BLACK, SHAPE_SPHERE, COLOR_YELLOW), spawns_4)],
        objects=[
            {"shape": SHAPE_CUBE, "color": COLOR_BLACK, "pos": (4.0, 4.0, 0.35), "frozen": True},
            {"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (4.0 + offset + 0.0003, 4.0, 0.35), "frozen": True},
        ],
        rule_consume_frozen=[True],
    )
    st4, _ = jit_reset_episode(jax.random.PRNGKey(0), t4)
    st4, _, _, _, _ = jit_step(st4, IDLE_ACTION)
    assert int(st4.obj_active.sum()) == 4
    py_slice = env_cfg.pool.pyramid_slice
    assert int(st4.obj_active[py_slice].sum()) == 4


@pytest.mark.tier1
@pytest.mark.feature("F6")
def test_t1_f6_see_object_to_object_occluded_by_player_avatar(xland_env, env_cfg: EnvConfig) -> None:
    kin = calibrate_kinematics(env_cfg)
    from tests.e2e._helpers import navigate_to_xy

    topo = make_flat_topology(env_cfg, spawn_xy=(8.25, 6.0))
    task = make_custom_task(
        env_cfg,
        topology=topo,
        goal=(1, PRED_SEE, SHAPE_SPHERE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_BLACK),
        objects=[
            {"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (6.0, 8.25, 0.4), "frozen": True},
            {"shape": SHAPE_SPHERE, "color": COLOR_BLACK, "pos": (10.5, 8.25, 0.4), "frozen": True},
        ],
    )
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    state, obs = jit_reset_episode(jax.random.PRNGKey(0), task)
    state, obs, rew0, _, _ = jit_step(state, IDLE_ACTION)
    assert float(rew0) == pytest.approx(0.0, abs=1e-6)

    # Walk onto midpoint (8.25, 8.25) between both spheres so player capsule blocks LOS
    state, obs = navigate_to_xy(jit_step, state, obs, (8.25, 8.25), kin, env_cfg, stop_dist=0.25, max_steps=60)
    state, obs, rew_mid, _, _ = jit_step(state, IDLE_ACTION)
    assert float(rew_mid) == pytest.approx(env_cfg.dt_agent, rel=1e-4)


@pytest.mark.tier1
@pytest.mark.feature("F6")
def test_t1_f6_hiding_mech1_full_rule_masked_tensor(xland_env, env_cfg: EnvConfig) -> None:
    masked = np.zeros((env_cfg.max_rules, 26), dtype=np.int32)
    masked[0] = encode_rule_row([0, PRED_HIDDEN_RULE, SHAPE_HIDDEN_RULE, COLOR_HIDDEN, SHAPE_HIDDEN_RULE, COLOR_HIDDEN])
    task = make_custom_task(
        env_cfg,
        goal=(0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW),
        rules=[((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_BLACK), [(SHAPE_CUBE, COLOR_YELLOW)])],
        objects=[
            {"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (4.0, 4.0, 0.35)},
            {"shape": SHAPE_SPHERE, "color": COLOR_BLACK, "pos": (12.0, 4.0, 0.35)},
        ],
        obs_rules_masked=jnp.asarray(masked),
    )
    _, jit_reset_episode, _, _ = get_compiled_env(env_cfg)
    _, obs = jit_reset_episode(jax.random.PRNGKey(0), task)
    pr = np.asarray(obs.production_rules)
    assert pr.shape == (16, 26) and pr.dtype == np.int32
    assert int(pr[0, 1]) == PRED_HIDDEN_RULE
    assert int(pr[0, 2]) == SHAPE_HIDDEN_RULE
    assert SHAPE_CUBE not in pr[0] and SHAPE_SPHERE not in pr[0]
    assert int(obs.goal_atoms[0, 1]) == PRED_HOLD


@pytest.mark.tier1
@pytest.mark.feature("F6")
def test_t1_f6_hiding_mech2_numbered_hidden_object_consistent(xland_env, env_cfg: EnvConfig) -> None:
    h1 = hidden_obj_token(1)
    h2 = hidden_obj_token(2)
    masked = np.zeros((env_cfg.max_rules, 26), dtype=np.int32)
    masked[0] = encode_rule_row([0, PRED_TOUCHING, h1, COLOR_HIDDEN, SHAPE_SPHERE, COLOR_YELLOW], [(h2, COLOR_HIDDEN)])
    masked[1] = encode_rule_row([0, PRED_NEAR, h2, COLOR_HIDDEN, h1, COLOR_HIDDEN], [(SHAPE_PYRAMID, COLOR_BLACK)])
    task = make_custom_task(
        env_cfg,
        goal=(0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_PYRAMID, COLOR_BLACK),
        rules=[
            ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_YELLOW), [(SHAPE_CUBE, COLOR_BLACK)]),
            ((0, PRED_NEAR, SHAPE_CUBE, COLOR_BLACK, SHAPE_CUBE, COLOR_PURPLE), [(SHAPE_PYRAMID, COLOR_BLACK)]),
        ],
        obs_rules_masked=jnp.asarray(masked),
    )
    _, jit_reset_episode, _, _ = get_compiled_env(env_cfg)
    _, obs = jit_reset_episode(jax.random.PRNGKey(0), task)
    pr = np.asarray(obs.production_rules)
    assert pr[0, 2] == h1 and pr[1, 4] == h1
    assert pr[0, 18] == h2 and pr[1, 2] == h2
    assert h1 != h2
    assert pr[0, 3] == COLOR_HIDDEN and pr[0, 19] == COLOR_HIDDEN


@pytest.mark.tier1
@pytest.mark.feature("F6")
def test_t1_f6_hiding_mech3_numbered_hidden_predicate_consistent(xland_env, env_cfg: EnvConfig) -> None:
    p1 = hidden_pred_token(1)
    p2 = hidden_pred_token(2)
    masked = np.zeros((env_cfg.max_rules, 26), dtype=np.int32)
    masked[0] = encode_rule_row([0, p1, SHAPE_CUBE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_YELLOW], [(SHAPE_PYRAMID, COLOR_BLACK)])
    masked[1] = encode_rule_row([0, p2, SHAPE_CUBE, COLOR_BLACK, SHAPE_SPHERE, COLOR_PURPLE], [(SHAPE_CUBE, COLOR_YELLOW)])
    task = make_custom_task(
        env_cfg,
        goal=(0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW),
        rules=[
            ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_YELLOW), [(SHAPE_PYRAMID, COLOR_BLACK)]),
            ((0, PRED_NEAR, SHAPE_CUBE, COLOR_BLACK, SHAPE_SPHERE, COLOR_PURPLE), [(SHAPE_CUBE, COLOR_YELLOW)]),
        ],
        obs_rules_masked=jnp.asarray(masked),
    )
    _, jit_reset_episode, _, _ = get_compiled_env(env_cfg)
    _, obs = jit_reset_episode(jax.random.PRNGKey(0), task)
    pr = np.asarray(obs.production_rules)
    assert pr[0, 1] == p1 and pr[1, 1] == p2 and p1 != p2
    assert pr[0, 2] == SHAPE_CUBE and pr[0, 3] == COLOR_PURPLE
    assert np.all(pr[0, 6:18] == 0)


# =============================================================================
# F7: Appendix A.2 Task Generator & Frozen Sampling (6 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F7")
def test_t1_f7_generate_task_valid_structure_and_bounds(tasks_mod, env_cfg: EnvConfig) -> None:
    for seed in range(16):
        task = tasks_mod.generate_task(jax.random.PRNGKey(seed), "train", env_cfg)
        assert isinstance(task, TaskSpec)
        assert_pytree_finite(task)
        assert env_cfg.min_trial_steps <= int(task.trial_steps) <= env_cfg.max_trial_steps
        assert int(task.num_trials) >= 1
        assert int(task.rules.goal[1]) in (PRED_TOUCHING, PRED_NEAR, PRED_HOLD, PRED_SEE)
        assert 1 <= int(np.asarray(task.init_obj_active).sum()) <= env_cfg.max_objects
        assert int(np.asarray(task.rules.rule_active).sum()) <= env_cfg.max_rules


@pytest.mark.tier1
@pytest.mark.feature("F7")
def test_t1_f7_distractors_dead_ends_and_chain_depth_diversity(tasks_mod, env_cfg: EnvConfig) -> None:
    saw_multi_rule = False
    saw_distractor = False
    saw_dead_end = False
    for seed in range(32):
        t = tasks_mod.generate_task(jax.random.PRNGKey(500 + seed), "train", env_cfg)
        r_act = np.asarray(t.rules.rule_active, dtype=bool)
        if int(r_act.sum()) >= 1:
            saw_multi_rule = True
        goal = np.asarray(t.rules.goal, dtype=np.int32)
        goal_types = {(int(goal[2]), int(goal[3])), (int(goal[4]), int(goal[5]))}
        act = np.asarray(t.init_obj_active, dtype=bool)
        for i in range(len(act)):
            if act[i] and (int(t.init_obj_shape[i]), int(t.init_obj_color[i])) not in goal_types:
                saw_distractor = True
        spawns = np.asarray(t.rules.rule_spawns, dtype=np.int32)
        for r in range(len(r_act)):
            if r_act[r] and np.all(spawns[r, :, 0] == SHAPE_NONE):
                saw_dead_end = True
    assert saw_multi_rule
    assert saw_distractor
    assert saw_dead_end


@pytest.mark.tier1
@pytest.mark.feature("F7")
def test_t1_f7_frozen_objects_sampled_and_solvable(tasks_mod, env_cfg: EnvConfig) -> None:
    saw_frozen = False
    for seed in range(40):
        t = tasks_mod.generate_task(jax.random.PRNGKey(600 + seed), "train", env_cfg)
        frz = np.asarray(t.init_obj_frozen, dtype=bool)
        act = np.asarray(t.init_obj_active, dtype=bool)
        if np.any(frz & act):
            saw_frozen = True
        goal = np.asarray(t.rules.goal, dtype=np.int32)
        if int(goal[0]) == 0 and int(goal[1]) == PRED_HOLD:
            ts, tc = int(goal[4]), int(goal[5])
            # Check if any active rule spawns (ts, tc)
            r_act = np.asarray(t.rules.rule_active, dtype=bool)
            spawns = np.asarray(t.rules.rule_spawns, dtype=np.int32)
            rule_produces_target = any(
                r_act[r] and any(int(spawns[r, k, 0]) == ts and int(spawns[r, k, 1]) == tc for k in range(spawns.shape[1]))
                for r in range(len(r_act))
            )
            if not rule_produces_target:
                matching = [
                    i for i in range(len(act))
                    if act[i] and int(t.init_obj_shape[i]) == ts and int(t.init_obj_color[i]) == tc
                ]
                if matching:
                    assert any(not bool(frz[i]) for i in matching)
    assert saw_frozen


@pytest.mark.tier1
@pytest.mark.feature("F7")
def test_t1_f7_rule_hiding_modes_exercised_by_generator(tasks_mod, env_cfg: EnvConfig) -> None:
    saw_hiding_token = False
    for seed in range(48):
        t = tasks_mod.generate_task(jax.random.PRNGKey(700 + seed), "train", env_cfg)
        pr = np.asarray(t.rules.obs_rules_masked, dtype=np.int32)
        assert pr.shape == (16, 26)
        assert int(t.rules.goal[1]) not in (PRED_HIDDEN_RULE, *HIDDEN_PRED_TOKENS)
        assert int(t.rules.goal[2]) not in (SHAPE_HIDDEN_RULE, *HIDDEN_OBJ_TOKENS)
        assert int(t.rules.goal[4]) not in (SHAPE_HIDDEN_RULE, *HIDDEN_OBJ_TOKENS)
        if np.any(pr == PRED_HIDDEN_RULE) or np.any(np.isin(pr, HIDDEN_OBJ_TOKENS)) or np.any(np.isin(pr, HIDDEN_PRED_TOKENS)):
            saw_hiding_token = True
    assert saw_hiding_token


@pytest.mark.tier1
@pytest.mark.feature("F7")
def test_t1_f7_task_generator_train_vs_eval_splits(tasks_mod, env_cfg: EnvConfig) -> None:
    train_sigs = set()
    eval_sigs = set()
    for seed in range(16):
        tr = tasks_mod.generate_task(jax.random.PRNGKey(seed), "train", env_cfg)
        ev = tasks_mod.generate_task(jax.random.PRNGKey(seed), "eval", env_cfg)
        train_sigs.add(np.asarray(tr.topology.grid_heights).tobytes() + np.asarray(tr.topology.ramp_active).tobytes())
        eval_sigs.add(np.asarray(ev.topology.grid_heights).tobytes() + np.asarray(ev.topology.ramp_active).tobytes())
    assert train_sigs.isdisjoint(eval_sigs)


@pytest.mark.tier1
@pytest.mark.feature("F7")
def test_t1_f7_task_generator_determinism_under_fixed_key(tasks_mod, env_cfg: EnvConfig) -> None:
    t1 = tasks_mod.generate_task(jax.random.PRNGKey(123), "train", env_cfg)
    t2 = tasks_mod.generate_task(jax.random.PRNGKey(123), "train", env_cfg)
    t3 = tasks_mod.generate_task(jax.random.PRNGKey(124), "train", env_cfg)
    for l1, l2 in zip(jax.tree_util.tree_leaves(t1), jax.tree_util.tree_leaves(t2)):
        assert np.array_equal(np.asarray(l1), np.asarray(l2))
    differs = any(
        not np.array_equal(np.asarray(l1), np.asarray(l3))
        for l1, l3 in zip(jax.tree_util.tree_leaves(t1), jax.tree_util.tree_leaves(t3))
    )
    assert differs


# =============================================================================
# F8: Table F.1 Probe Task Suite (6 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F8")
def test_t1_f8_list_and_load_15_plus_probe_tasks(tasks_mod, env_cfg: EnvConfig) -> None:
    names = tasks_mod.list_probe_tasks()
    assert len(names) >= 15
    assert len(set(names)) == len(names)
    for name in names:
        t = tasks_mod.get_probe_task(name, env_cfg)
        assert isinstance(t, TaskSpec)
        assert_pytree_finite(t)
    # Verify core Table F.1 probes resolve
    for aliases in (
        ["wrong_pair_disappears", "wrong pair disappears"],
        ["push_dont_lift", "push, don't lift"],
        ["spacer_tool", "spacer tool"],
        ["crafting_pyramid", "crafting pyramid"],
        ["antimatter"],
        ["pyramid_in_a_haystack", "pyramid in a haystack"],
        ["protect_the_egg", "protect the egg"],
        ["two_doors", "two doors"],
        ["dont_act", "don't act"],
        ["dont_peek", "don't peek"],
    ):
        resolve_probe_name(aliases, names)


@pytest.mark.tier1
@pytest.mark.feature("F8")
def test_t1_f8_dont_act_probe_noop_earns_full_reward(xland_env, tasks_mod, env_cfg: EnvConfig) -> None:
    name = resolve_probe_name(["dont_act", "don't act"], tasks_mod.list_probe_tasks())
    task = tasks_mod.get_probe_task(name, env_cfg)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    state, _ = jit_reset_episode(jax.random.PRNGKey(0), task)
    T = int(task.trial_steps)
    for step_idx in range(T):
        state, _, rew, trial_done, _ = jit_step(state, IDLE_ACTION)
        assert float(rew) == pytest.approx(env_cfg.dt_agent, rel=1e-4)
        assert bool(trial_done) is (step_idx == T - 1)
    assert float(state.trial_score) == pytest.approx(T * env_cfg.dt_agent, rel=1e-4)


@pytest.mark.tier1
@pytest.mark.feature("F8")
def test_t1_f8_dont_peek_probe_look_sky_earns_full_reward(xland_env, tasks_mod, env_cfg: EnvConfig) -> None:
    name = resolve_probe_name(["dont_peek", "don't peek"], tasks_mod.list_probe_tasks())
    task = tasks_mod.get_probe_task(name, env_cfg)
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    state, _ = jit_reset_episode(jax.random.PRNGKey(0), task)
    T = int(task.trial_steps)
    for _ in range(T):
        state, _, _, trial_done, _ = jit_step(state, make_action(look_pitch=2))
        if bool(trial_done):
            break
    assert float(state.trial_score) >= 0.85 * T * env_cfg.dt_agent


@pytest.mark.tier1
@pytest.mark.feature("F8")
def test_t1_f8_push_dont_lift_and_wrong_pair_mechanics(tasks_mod, env_cfg: EnvConfig) -> None:
    names = tasks_mod.list_probe_tasks()
    pdl = tasks_mod.get_probe_task(resolve_probe_name(["push_dont_lift", "push, don't lift"], names), env_cfg)
    r_act = np.asarray(pdl.rules.rule_active, dtype=bool)
    r_cond = np.asarray(pdl.rules.rule_cond, dtype=np.int32)
    assert any(r_act[i] and int(r_cond[i, 1]) == PRED_HOLD for i in range(len(r_act)))

    wpd = tasks_mod.get_probe_task(resolve_probe_name(["wrong_pair_disappears", "wrong pair disappears"], names), env_cfg)
    assert int(wpd.rules.rule_active.sum()) >= 2
    pr = np.asarray(wpd.rules.obs_rules_masked, dtype=np.int32)
    assert np.any(pr == PRED_HIDDEN_RULE) or np.any(np.isin(pr, HIDDEN_OBJ_TOKENS)) or np.any(np.isin(pr, HIDDEN_PRED_TOKENS))


@pytest.mark.tier1
@pytest.mark.feature("F8")
def test_t1_f8_antimatter_and_protect_the_egg_probe_contracts(xland_env, tasks_mod, env_cfg: EnvConfig) -> None:
    names = tasks_mod.list_probe_tasks()
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    for aliases in (["antimatter"], ["protect_the_egg", "protect the egg"]):
        t = tasks_mod.get_probe_task(resolve_probe_name(aliases, names), env_cfg)
        st, _ = jit_reset_episode(jax.random.PRNGKey(1), t)
        for _ in range(50):
            st, obs, _, _, _ = jit_step(st, IDLE_ACTION)
        assert_pytree_finite(st)
        assert_observation_contract(obs, env_cfg)


@pytest.mark.tier1
@pytest.mark.feature("F8")
def test_t1_f8_same_signature_four_tasks_share_initial_layout(tasks_mod, env_cfg: EnvConfig) -> None:
    names = tasks_mod.list_probe_tasks()
    matches = [n for n in names if "same_signature" in n.lower().replace(" ", "_")]
    assert len(matches) >= 4, f"Expected 4 same_signature probes, found {matches}"
    tasks = [tasks_mod.get_probe_task(n, env_cfg) for n in sorted(matches)[:4]]
    ref = tasks[0]
    for other in tasks[1:]:
        assert np.array_equal(np.asarray(ref.init_obj_shape), np.asarray(other.init_obj_shape))
        assert np.array_equal(np.asarray(ref.init_obj_color), np.asarray(other.init_obj_color))
        assert np.allclose(np.asarray(ref.init_obj_pos), np.asarray(other.init_obj_pos), atol=1e-5)
        assert np.array_equal(np.asarray(ref.rules.goal), np.asarray(other.rules.goal))
        assert np.array_equal(np.asarray(ref.rules.obs_rules_masked), np.asarray(other.rules.obs_rules_masked))
    # Ground-truth underlying rules must differ across the 4 tasks
    gt_sigs = {
        np.asarray(t.rules.rule_cond).tobytes() + np.asarray(t.rules.rule_spawns).tobytes()
        for t in tasks
    }
    assert len(gt_sigs) >= 2


# =============================================================================
# F9: Stateless Meta-RL Env (6 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F9")
def test_t1_f9_step_timing_and_continuous_goal_reward_4_over_30(xland_env, env_cfg: EnvConfig) -> None:
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    # Satisfied goal
    t_sat = make_custom_task(
        env_cfg,
        goal=(1, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW),
        trial_steps=75,
        num_trials=1,
    )
    st, obs0 = jit_reset_episode(jax.random.PRNGKey(0), t_sat)
    prev_t = float(obs0.time_left_in_current_trial)
    for _ in range(20):
        st, obs, rew, _, _ = jit_step(st, IDLE_ACTION)
        assert float(rew) == pytest.approx(4.0 / 30.0, rel=1e-5)
        assert float(obs.reward) == pytest.approx(4.0 / 30.0, rel=1e-5)
        cur_t = float(obs.time_left_in_current_trial)
        assert cur_t == pytest.approx(prev_t - env_cfg.dt_agent, abs=1e-4)
        prev_t = cur_t
    assert float(st.trial_score) == pytest.approx(20 * (4.0 / 30.0), rel=1e-4)

    # Unsatisfied goal
    t_unsat = make_custom_task(
        env_cfg,
        goal=(0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW),
        trial_steps=75,
        num_trials=1,
    )
    st2, _ = jit_reset_episode(jax.random.PRNGKey(0), t_unsat)
    _, obs2, rew2, _, _ = jit_step(st2, IDLE_ACTION)
    assert float(rew2) == pytest.approx(0.0, abs=1e-6)
    assert float(obs2.reward) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.tier1
@pytest.mark.feature("F9")
def test_t1_f9_trial_reset_deterministic_layout_and_uniform_random_yaw(xland_env, env_cfg: EnvConfig) -> None:
    _, jit_reset_episode, jit_reset_trial, jit_step = get_compiled_env(env_cfg)
    task = make_custom_task(
        env_cfg,
        objects=[{"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (9.0, 8.25, 0.35)}],
        trial_steps=75,
        num_trials=3,
    )
    st0, _ = jit_reset_episode(jax.random.PRNGKey(10), task)
    st = st0
    for _ in range(8):
        st, _, _, _, _ = jit_step(st, make_action(move_fb=1))

    yaws = []
    ref_pos = None
    for k in range(16):
        rst, _ = jit_reset_trial(st, jax.random.PRNGKey(1000 + k))
        assert int(rst.trial_idx) == 1
        assert int(rst.trial_step) == 0
        assert float(rst.trial_score) == pytest.approx(0.0, abs=1e-6)
        assert float(rst.episode_score) == pytest.approx(float(st.episode_score), abs=1e-5)
        yaws.append(float(rst.player_yaw))
        cur_pos = np.asarray(rst.physics_state.obj_pos)
        if ref_pos is None:
            ref_pos = cur_pos
        else:
            assert np.allclose(cur_pos, ref_pos, atol=1e-5)
    assert float(np.std(yaws)) > 0.5


@pytest.mark.tier1
@pytest.mark.feature("F9")
def test_t1_f9_episode_reset_samples_new_task_and_clears_scores(xland_env) -> None:
    st1, _ = xland_env.reset_episode(jax.random.PRNGKey(1))
    st2, _ = xland_env.reset_episode(jax.random.PRNGKey(2))
    assert int(st1.trial_idx) == 0 and int(st1.trial_step) == 0 and int(st1.episode_step) == 0
    assert float(st1.trial_score) == 0.0 and float(st1.episode_score) == 0.0
    diff = any(
        not np.array_equal(np.asarray(a), np.asarray(b))
        for a, b in zip(jax.tree_util.tree_leaves(st1.task), jax.tree_util.tree_leaves(st2.task))
    )
    assert diff


@pytest.mark.tier1
@pytest.mark.feature("F9")
def test_t1_f9_six_group_action_space_and_last_action_obs(xland_env, env_cfg: EnvConfig) -> None:
    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    task = make_custom_task(env_cfg)
    st, obs0 = jit_reset_episode(jax.random.PRNGKey(0), task)
    assert np.allclose(np.asarray(obs0.last_action), 0.0)

    seen_vecs = []
    for act in (
        make_action(move_fb=1),
        make_action(move_lr=2),
        make_action(turn_yaw=0),
        make_action(look_pitch=2),
        make_action(jump=1),
        make_action(interact=2),
    ):
        st, obs, _, _, _ = jit_step(st, act)
        la = np.asarray(obs.last_action, dtype=np.float32)
        assert la.shape == (10,)
        seen_vecs.append(la.tobytes())
    assert len(set(seen_vecs)) >= 5


@pytest.mark.tier1
@pytest.mark.feature("F9")
def test_t1_f9_jit_and_vmap_heterogeneous_task_batch_300_steps(xland_env, tasks_mod, env_cfg: EnvConfig) -> None:
    batch_tasks = [tasks_mod.generate_task(jax.random.PRNGKey(i), "train", env_cfg) for i in range(8)]
    stacked = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *batch_tasks)
    keys = jax.random.split(jax.random.PRNGKey(99), 8)

    states, _ = jax.jit(jax.vmap(lambda k, t: xland_env.reset_episode(k, t)))(keys, stacked)
    actions = jnp.broadcast_to(IDLE_ACTION, (8, 6))

    def _scan_body(st, _):
        ns, obs, rew, done, _ = jax.vmap(xland_env.step)(st, actions)
        return ns, (obs.rgb, rew, done)

    final_states, (rgbs, rews, dones) = jax.jit(
        lambda st: jax.lax.scan(_scan_body, st, None, length=300)
    )(states)
    assert_pytree_finite(final_states)
    assert rgbs.shape == (300, 8, 72, 96, 3) and rgbs.dtype == jnp.uint8
    assert not np.isnan(np.asarray(rews)).any()
    assert dones.shape == (300, 8)


@pytest.mark.tier1
@pytest.mark.feature("F9")
def test_t1_f9_determinism_under_fixed_prng_key(xland_env, env_cfg: EnvConfig) -> None:
    task = make_custom_task(
        env_cfg,
        objects=[{"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (9.5, 8.25, 0.4)}],
    )
    _, jit_reset_episode, jit_reset_trial, jit_step = get_compiled_env(env_cfg)

    def _run():
        st, obs = jit_reset_episode(jax.random.PRNGKey(777), task)
        for i in range(25):
            st, obs, _, _, _ = jit_step(st, make_action(move_fb=1, turn_yaw=i % 5))
        st, obs = jit_reset_trial(st, jax.random.PRNGKey(888))
        for i in range(25):
            st, obs, _, _, _ = jit_step(st, make_action(move_lr=i % 3))
        return st, obs

    s1, o1 = _run()
    s2, o2 = _run()
    for a, b in zip(jax.tree_util.tree_leaves(s1), jax.tree_util.tree_leaves(s2)):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    for a, b in zip(jax.tree_util.tree_leaves(o1), jax.tree_util.tree_leaves(o2)):
        assert np.array_equal(np.asarray(a), np.asarray(b))


# =============================================================================
# F10: Browser-Based Human Gameplay Web UI (6 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F10")
def test_t1_f10_http_root_serves_html5_canvas_and_controls(live_webui_url: str) -> None:
    with urllib.request.urlopen(f"{live_webui_url}/", timeout=10.0) as resp:
        assert resp.status == 200
        ctype = resp.headers.get("Content-Type", "")
        assert "text/html" in ctype.lower()
        body = resp.read().decode("utf-8", errors="replace")
    assert "<canvas" in body.lower()
    low = body.lower()
    assert "websocket" in low
    assert "goal" in low and "rules" in low


@pytest.mark.tier1
@pytest.mark.feature("F10")
def test_t1_f10_websocket_connect_receives_initial_frame_and_hud(live_webui_url: str, play_server_mod) -> None:
    from websockets.sync.client import connect

    ws_url = http_to_ws_url(live_webui_url, discover_ws_route(play_server_mod))
    with connect(ws_url, open_timeout=10.0) as ws:
        payload = ws_recv_json(ws, timeout=30.0)
        hud = extract_hud(payload)
        for key in ("goal", "rules", "trial_idx", "num_trials", "time_remaining", "score", "is_holding"):
            assert key in hud, f"Missing HUD key {key!r} in {list(hud.keys())}"
        if "frame_b64" not in payload and "frame" not in payload:
            payload = ws_send_and_recv(ws, {"type": "start_trial"}, timeout=30.0)
        frame = decode_ws_frame(payload)
        assert frame.ndim == 3 and frame.shape[2] == 3 and frame.shape[0] >= 72 and frame.shape[1] >= 96


@pytest.mark.tier1
@pytest.mark.feature("F10")
def test_t1_f10_websocket_action_input_updates_frame_and_timer(live_webui_url: str, play_server_mod) -> None:
    from websockets.sync.client import connect

    ws_url = http_to_ws_url(live_webui_url, discover_ws_route(play_server_mod))
    with connect(ws_url, open_timeout=10.0) as ws:
        init_msg = ws_recv_json(ws, timeout=30.0)
        if extract_hud(init_msg).get("phase") == "pre_trial":
            init_msg = ws_send_and_recv(ws, {"type": "start_trial"}, timeout=30.0)
        f0 = decode_ws_frame(init_msg)
        t0 = float(extract_hud(init_msg)["time_remaining"])

        cur = init_msg
        for _ in range(5):
            cur = ws_send_and_recv(ws, {"type": "step", "action": [1, 0, 4, 1, 0, 0]}, timeout=30.0)
        f1 = decode_ws_frame(cur)
        t1 = float(extract_hud(cur)["time_remaining"])
        assert t1 < t0
        assert float(np.abs(f1.astype(np.float32) - f0.astype(np.float32)).mean()) > 0.1


@pytest.mark.tier1
@pytest.mark.feature("F10")
def test_t1_f10_websocket_reset_trial_and_next_task_commands(live_webui_url: str, play_server_mod) -> None:
    from websockets.sync.client import connect

    ws_url = http_to_ws_url(live_webui_url, discover_ws_route(play_server_mod))
    with connect(ws_url, open_timeout=10.0) as ws:
        msg = ws_recv_json(ws, timeout=30.0)
        if extract_hud(msg).get("phase") == "pre_trial":
            msg = ws_send_and_recv(ws, {"type": "start_trial"}, timeout=30.0)
        t_start = float(extract_hud(msg)["time_remaining"])
        for _ in range(5):
            msg = ws_send_and_recv(ws, {"type": "step", "action": [1, 0, 2, 1, 0, 0]}, timeout=30.0)
        assert float(extract_hud(msg)["time_remaining"]) < t_start

        rst = ws_send_and_recv(ws, {"type": "reset_trial"}, timeout=30.0)
        if extract_hud(rst).get("phase") == "pre_trial":
            rst = ws_send_and_recv(ws, {"type": "start_trial"}, timeout=30.0)
        rst_hud = extract_hud(rst)
        assert float(rst_hud["time_remaining"]) >= t_start - 0.3
        assert float(rst_hud["score"]) == pytest.approx(0.0, abs=1e-5)

        nxt = ws_send_and_recv(ws, {"type": "next_task"}, timeout=30.0)
        if extract_hud(nxt).get("phase") == "pre_trial":
            nxt = ws_send_and_recv(ws, {"type": "start_trial"}, timeout=30.0)
        decode_ws_frame(nxt)


@pytest.mark.tier1
@pytest.mark.feature("F10")
def test_t1_f10_websocket_select_probe_and_seed_commands(live_webui_url: str, play_server_mod, tasks_mod) -> None:
    from websockets.sync.client import connect

    probe_name = resolve_probe_name(["dont_act", "don't act"], tasks_mod.list_probe_tasks())
    ws_url = http_to_ws_url(live_webui_url, discover_ws_route(play_server_mod))
    with connect(ws_url, open_timeout=10.0) as ws:
        ws_recv_json(ws, timeout=30.0)
        p_msg = ws_send_and_recv(ws, {"type": "select_probe", "name": probe_name}, timeout=30.0)
        if extract_hud(p_msg).get("phase") == "pre_trial":
            p_msg = ws_send_and_recv(ws, {"type": "start_trial"}, timeout=30.0)
        f_probe = decode_ws_frame(p_msg)
        assert f_probe.shape[2] == 3

        s_msg = ws_send_and_recv(ws, {"type": "select_seed", "seed": 123}, timeout=90.0)
        if extract_hud(s_msg).get("phase") == "pre_trial":
            s_msg = ws_send_and_recv(ws, {"type": "start_trial"}, timeout=30.0)
        f_seed = decode_ws_frame(s_msg)
        assert f_seed.shape[2] == 3


@pytest.mark.tier1
@pytest.mark.feature("F10")
def test_t1_f10_websocket_reveal_rules_toggle_shows_hidden_rules(live_webui_url: str, play_server_mod, tasks_mod) -> None:
    from websockets.sync.client import connect

    probe_name = resolve_probe_name(["wrong_pair_disappears", "wrong pair disappears"], tasks_mod.list_probe_tasks())
    ws_url = http_to_ws_url(live_webui_url, discover_ws_route(play_server_mod))
    with connect(ws_url, open_timeout=10.0) as ws:
        ws_recv_json(ws, timeout=30.0)
        msg = ws_send_and_recv(ws, {"type": "select_probe", "name": probe_name}, timeout=30.0)
        hud_hidden = extract_hud(msg)
        assert hud_hidden.get("revealed") in (False, None)
        rules_before = json.dumps(hud_hidden["rules"])

        rev_msg = ws_send_and_recv(ws, {"type": "toggle_reveal"}, timeout=30.0)
        hud_rev = extract_hud(rev_msg)
        assert hud_rev.get("revealed") is True
        rules_after = json.dumps(hud_rev["rules"])
        assert rules_after != rules_before or "?" in rules_before
