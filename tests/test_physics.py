"""Comprehensive unit and integration tests (T1-T11) for XLand 2.0 physics."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest

from xland_jax.config import EnvConfig, PoolConfig
from xland_jax.physics import (
    JAXPhysicsBackend,
    MJXPhysicsBackend,
    PhysicsBackend,
    create_physics_backend,
)
from xland_jax.physics.geometry import (
    CUBE_HALF_EXTENTS,
    PARKING_POS_Z,
    PYRAMID_HALF_BASE,
    PYRAMID_HALF_HEIGHT,
    SENTINEL_DISTANCE,
    SPHERE_RADIUS,
    WALL_HALF_EXTENTS,
    compute_entity_distances,
    safe_quat_to_mat,
    yaw_to_quat,
)
from xland_jax.types import PhysicsState, TaskSpec


def _idle_action() -> jax.Array:
    return jnp.array([0, 0, 2, 1, 0, 0], dtype=jnp.int32)


def _walk_fwd_action(jump: int = 0, interact: int = 0) -> jax.Array:
    return jnp.array([1, 0, 2, 1, jump, interact], dtype=jnp.int32)


def _empty_task(cfg: EnvConfig, spawn_pos=(4.0, 4.0, 0.6)) -> TaskSpec:
    t = TaskSpec.zeros(cfg)
    return t.replace(
        topology=t.topology.replace(
            spawn_pos=jnp.array(spawn_pos, dtype=jnp.float32),
        ),
        init_obj_shape=jnp.array(cfg.pool.slot_shapes(), dtype=jnp.int32),
        trial_steps=jnp.int32(150),
        num_trials=jnp.int32(3),
    )


def _make_step_jit(backend: PhysicsBackend, cfg: EnvConfig):
    return jax.jit(
        lambda s, task, active, frozen, yaw, pitch, act, h: backend.step_physics(
            s, task, active, frozen, yaw, pitch, act, h, cfg
        )
    )


_STEP_JIT_CACHE: dict[int, object] = {}


def _step_n(backend: PhysicsBackend, ps, task: TaskSpec, active, frozen, yaw, pitch, action, held, n_steps: int, cfg: EnvConfig):
    key = id(backend)
    if key not in _STEP_JIT_CACHE:
        _STEP_JIT_CACHE[key] = _make_step_jit(backend, cfg)
    step_jit = _STEP_JIT_CACHE[key]
    h = jnp.int32(held)
    y_f = jnp.float32(yaw)
    p_f = jnp.float32(pitch)
    hd = jnp.float32(0.0)
    hf = jnp.float32(0.0)
    surf = None
    for _ in range(n_steps):
        ps, h, hd, hf, surf = step_jit(ps, task, active, frozen, y_f, p_f, action, h)
    return ps, h, hd, hf, surf


# =============================================================================
# T1: Protocol Compliance, Shapes/Dtypes, Parking & Sentinel Invariants
# =============================================================================
def test_t1_protocol_compliance_and_sentinels() -> None:
    cfg = EnvConfig()
    jax_b = create_physics_backend("jax")
    mjx_b = create_physics_backend("mjx")
    assert isinstance(jax_b, PhysicsBackend)
    assert isinstance(mjx_b, PhysicsBackend)
    assert isinstance(jax_b, JAXPhysicsBackend)
    assert isinstance(mjx_b, MJXPhysicsBackend)

    with pytest.raises(ValueError):
        create_physics_backend("unknown")

    task = _empty_task(cfg)
    task = task.replace(
        init_obj_pos=task.init_obj_pos
        .at[0].set(jnp.array([5.0, 5.0, 0.30], dtype=jnp.float32))
        .at[7].set(jnp.array([7.0, 5.0, 0.30], dtype=jnp.float32)),
        init_obj_active=task.init_obj_active.at[0].set(True).at[7].set(True),
    )

    for b in (jax_b, mjx_b):
        ps = b.init_physics(task, cfg)
        assert ps.player_pos.shape == (1, 3) and ps.player_pos.dtype == jnp.float32
        assert ps.player_vel.shape == (1, 3) and ps.player_vel.dtype == jnp.float32
        assert ps.obj_pos.shape == (24, 3) and ps.obj_pos.dtype == jnp.float32
        assert ps.obj_quat.shape == (24, 4) and ps.obj_quat.dtype == jnp.float32
        assert ps.obj_vel.shape == (24, 3) and ps.obj_vel.dtype == jnp.float32
        assert ps.obj_angvel.shape == (24, 3) and ps.obj_angvel.dtype == jnp.float32

        # Active slots placed; inactive slots parked at z=-50.0 with identity quat
        assert jnp.allclose(ps.obj_pos[0], jnp.array([5.0, 5.0, 0.30], dtype=jnp.float32))
        assert float(ps.obj_pos[1, 2]) == pytest.approx(PARKING_POS_Z)
        assert jnp.allclose(ps.obj_quat[1], jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32))

        surf, cent = b.get_object_distances(ps, task.init_obj_active)
        assert surf.shape == (25, 25) and surf.dtype == jnp.float32
        assert cent.shape == (25, 25) and cent.dtype == jnp.float32
        assert bool(jnp.all(jnp.diagonal(surf) == SENTINEL_DISTANCE))
        assert bool(jnp.all(jnp.diagonal(cent) == SENTINEL_DISTANCE))
        # Inactive row 1 must be 1e6 everywhere
        assert bool(jnp.all(surf[1, :] == SENTINEL_DISTANCE))
        assert bool(jnp.all(cent[:, 1] == SENTINEL_DISTANCE))
        # Active pair (0, 7) center distance == 2.0m, surface == 2.0 - 0.3 - 0.3 == 1.4m
        assert float(cent[0, 7]) == pytest.approx(2.0, abs=1e-4)
        assert float(surf[0, 7]) == pytest.approx(1.4, abs=1e-4)


# =============================================================================
# T2: Gravity Settling (z=0 & z=1 plateau) and Stacked Touching (<= 1mm)
# =============================================================================
def test_t2_gravity_settling_and_stacking() -> None:
    cfg = EnvConfig()
    b = JAXPhysicsBackend()
    t0 = _empty_task(cfg, spawn_pos=(2.0, 2.0, 0.85))
    # Add z=1.0 terrain plateau box covering [8, 12] x [4, 8] x [0, 1.0]
    topo = t0.topology.replace(
        box_pos=t0.topology.box_pos.at[0].set(jnp.array([10.0, 6.0, 0.5], dtype=jnp.float32)),
        box_size=t0.topology.box_size.at[0].set(jnp.array([2.0, 2.0, 0.5], dtype=jnp.float32)),
        box_active=t0.topology.box_active.at[0].set(True),
    )
    # Drop Cube0, Sphere7, Pyramid14, Wall19 onto z=0; Cube1 onto Cube0; Cube2 onto z=1 plateau
    task = t0.replace(
        topology=topo,
        init_obj_pos=t0.init_obj_pos
        .at[0].set(jnp.array([5.0, 5.0, 0.45], dtype=jnp.float32))
        .at[1].set(jnp.array([5.0, 5.0, 1.15], dtype=jnp.float32))
        .at[2].set(jnp.array([10.0, 6.0, 1.45], dtype=jnp.float32))
        .at[7].set(jnp.array([6.5, 5.0, 0.45], dtype=jnp.float32))
        .at[14].set(jnp.array([7.5, 5.0, 0.45], dtype=jnp.float32))
        .at[19].set(jnp.array([5.0, 7.5, 0.90], dtype=jnp.float32)),
        init_obj_active=t0.init_obj_active
        .at[0].set(True).at[1].set(True).at[2].set(True)
        .at[7].set(True).at[14].set(True).at[19].set(True),
    )
    ps = b.init_physics(task, cfg)
    ps, _, _, _, surf = _step_n(
        b, ps, task, task.init_obj_active, task.init_obj_frozen,
        0.0, 0.0, _idle_action(), -1, 30, cfg
    )
    assert float(ps.player_pos[0, 2]) == pytest.approx(0.60, abs=0.002)
    assert float(ps.obj_pos[0, 2]) == pytest.approx(CUBE_HALF_EXTENTS[2], abs=0.002)
    assert float(ps.obj_pos[7, 2]) == pytest.approx(SPHERE_RADIUS, abs=0.002)
    assert float(ps.obj_pos[14, 2]) == pytest.approx(PYRAMID_HALF_HEIGHT, abs=0.002)
    assert float(ps.obj_pos[19, 2]) == pytest.approx(WALL_HALF_EXTENTS[2], abs=0.002)
    # Plateau cube at z = 1.0 + 0.30 = 1.30
    assert float(ps.obj_pos[2, 2]) == pytest.approx(1.0 + CUBE_HALF_EXTENTS[2], abs=0.002)
    # Stacked Cube1 on Cube0 must register touching (<= 1mm)
    assert float(surf[0, 1]) <= cfg.touching_threshold


# =============================================================================
# T3: All 4 Perimeter Walls, Interior Terrain Wall & Thrown Sphere Containment
# =============================================================================
def test_t3_perimeter_and_interior_wall_collisions() -> None:
    cfg = EnvConfig()
    b = JAXPhysicsBackend()
    wx, wy = cfg.arena_size_xy
    r_p = cfg.player_radius

    # Test all 4 perimeter walls: East (yaw=0), North (yaw=pi/2), West (yaw=pi), South (yaw=-pi/2)
    wall_cases = [
        ((wx - 1.0, 8.0, 0.6), 0.0, 0, wx - r_p),
        ((8.0, wy - 1.0, 0.6), 0.5 * math.pi, 1, wy - r_p),
        ((1.0, 8.0, 0.6), math.pi, 0, r_p),
        ((8.0, 1.0, 0.6), -0.5 * math.pi, 1, r_p),
    ]
    for spawn, yaw, axis, limit in wall_cases:
        task = _empty_task(cfg, spawn_pos=spawn)
        ps = b.init_physics(task, cfg)
        ps, _, _, _, _ = _step_n(
            b, ps, task, task.init_obj_active, task.init_obj_frozen,
            yaw, 0.0, _walk_fwd_action(), -1, 15, cfg
        )
        pos_val = float(ps.player_pos[0, axis])
        if limit > 5.0:
            assert pos_val <= limit + 0.01 and pos_val >= limit - 0.05
        else:
            assert pos_val >= limit - 0.01 and pos_val <= limit + 0.05

    # Interior terrain box wall blocks player at x = 6.0 - 0.5 - 0.35 = 5.15
    t0 = _empty_task(cfg, spawn_pos=(4.0, 8.0, 0.6))
    topo = t0.topology.replace(
        box_pos=t0.topology.box_pos.at[0].set(jnp.array([6.0, 8.0, 1.0], dtype=jnp.float32)),
        box_size=t0.topology.box_size.at[0].set(jnp.array([0.5, 2.0, 1.0], dtype=jnp.float32)),
        box_active=t0.topology.box_active.at[0].set(True),
    )
    task = t0.replace(topology=topo)
    ps = b.init_physics(task, cfg)
    ps, _, _, _, _ = _step_n(
        b, ps, task, task.init_obj_active, task.init_obj_frozen,
        0.0, 0.0, _walk_fwd_action(), -1, 15, cfg
    )
    assert float(ps.player_pos[0, 0]) <= 5.16


# =============================================================================
# T4: Ramp Climbing Across All 4 Cardinal ramp_yaw Orientations Without Snagging
# =============================================================================
@pytest.mark.parametrize("yaw", [0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi])
def test_t4_ramp_climbing_all_cardinal_yaws(yaw: float) -> None:
    cfg = EnvConfig()
    b = JAXPhysicsBackend()
    # Center ramp at (8.25, 8.25, 0.5) with half-size (1.5, 0.75, 0.5) -> 3.0m run, 1.0m rise
    # Plateau starts right after high edge (+hx along dir)
    dx, dy = math.cos(yaw), math.sin(yaw)
    ramp_pos = jnp.array([8.25, 8.25, 0.5], dtype=jnp.float32)
    ramp_size = jnp.array([1.5, 0.75, 0.5], dtype=jnp.float32)
    # Plateau box starts at high edge (+1.5m) with half-extent 2.5m (5.0m long) so player stays on top
    plat_pos = jnp.array([8.25 + 4.0 * dx, 8.25 + 4.0 * dy, 0.5], dtype=jnp.float32)
    plat_size = jnp.array([2.5, 2.5, 0.5], dtype=jnp.float32)
    spawn = (8.25 - 2.3 * dx, 8.25 - 2.3 * dy, 0.6)

    t0 = _empty_task(cfg, spawn_pos=spawn)
    topo = t0.topology.replace(
        box_pos=t0.topology.box_pos.at[0].set(plat_pos),
        box_size=t0.topology.box_size.at[0].set(plat_size),
        box_active=t0.topology.box_active.at[0].set(True),
        ramp_pos=t0.topology.ramp_pos.at[0].set(ramp_pos),
        ramp_yaw=t0.topology.ramp_yaw.at[0].set(jnp.float32(yaw)),
        ramp_size=t0.topology.ramp_size.at[0].set(ramp_size),
        ramp_active=t0.topology.ramp_active.at[0].set(True),
    )
    task = t0.replace(topology=topo)
    ps = b.init_physics(task, cfg)
    ps, _, _, _, _ = _step_n(
        b, ps, task, task.init_obj_active, task.init_obj_frozen,
        yaw, 0.0, _walk_fwd_action(), -1, 13, cfg
    )
    # Player must have climbed cleanly onto the z=1.0 plateau (center z ~ 1.60)
    assert float(ps.player_pos[0, 2]) == pytest.approx(1.60, abs=0.02)


# =============================================================================
# T5: Jump Lift on Box & Floor, One-Way 1.0m Drop-Off & Cliff Jump Rejection
# =============================================================================
def test_t5_one_way_dropoff_and_jump_rejection() -> None:
    cfg = EnvConfig()
    b = JAXPhysicsBackend()
    # Plateau [2, 6] x [4, 8] x [0, 1.0]
    t0 = _empty_task(cfg, spawn_pos=(5.0, 6.0, 1.6))
    topo = t0.topology.replace(
        box_pos=t0.topology.box_pos.at[0].set(jnp.array([4.0, 6.0, 0.5], dtype=jnp.float32)),
        box_size=t0.topology.box_size.at[0].set(jnp.array([2.0, 2.0, 0.5], dtype=jnp.float32)),
        box_active=t0.topology.box_active.at[0].set(True),
    )
    task = t0.replace(topology=topo)
    ps = b.init_physics(task, cfg)

    step_jit = jax.jit(
        lambda s, yaw, act: b.step_physics(
            s, task, task.init_obj_active, task.init_obj_frozen,
            yaw, jnp.float32(0.0), act, jnp.int32(-1), cfg
        )
    )
    idle_jump = jnp.array([0, 0, 2, 1, 1, 0], dtype=jnp.int32)

    # 1. Verify positive jump lift on z=1.0 terrain box (z=1.60 -> > 1.90, < 2.60)
    for _ in range(5):
        ps, _, _, _, _ = step_jit(ps, jnp.float32(0.0), _idle_action())
    peak_z_box = float(ps.player_pos[0, 2])
    for _ in range(10):
        ps, _, _, _, _ = step_jit(ps, jnp.float32(0.0), idle_jump)
        peak_z_box = max(peak_z_box, float(ps.player_pos[0, 2]))
    assert peak_z_box > 1.90, f"Jump on z=1.0 box failed: peak_z_box={peak_z_box}"
    assert peak_z_box < 2.60, f"Jump on z=1.0 box exceeded 1.0m HEIGHT_STEP: peak_z_box={peak_z_box}"

    # Settle back on box and walk off the +X cliff onto z=0 floor
    for _ in range(6):
        ps, _, _, _, _ = step_jit(ps, jnp.float32(0.0), _idle_action())
    for _ in range(12):
        ps, _, _, _, _ = step_jit(ps, jnp.float32(0.0), _walk_fwd_action())
    assert float(ps.player_pos[0, 0]) > 6.4
    assert float(ps.player_pos[0, 2]) == pytest.approx(0.60, abs=0.02)

    # 2. Verify positive jump lift on z=0 floor (z=0.60 -> > 0.90, < 1.35)
    for _ in range(5):
        ps, _, _, _, _ = step_jit(ps, jnp.float32(math.pi), _idle_action())
    peak_z_floor = float(ps.player_pos[0, 2])
    for _ in range(10):
        ps, _, _, _, _ = step_jit(ps, jnp.float32(math.pi), idle_jump)
        peak_z_floor = max(peak_z_floor, float(ps.player_pos[0, 2]))
    assert peak_z_floor > 0.90, f"Jump on z=0 floor failed: peak_z_floor={peak_z_floor}"
    assert peak_z_floor < 1.35, f"Jump on z=0 floor exceeded 1.0m cliff limit: peak_z_floor={peak_z_floor}"

    # 3. Turn around (yaw=pi) and walk + jump repeatedly toward cliff at x=6.0: CANNOT climb 1.0m
    for _ in range(5):
        ps, _, _, _, _ = step_jit(ps, jnp.float32(math.pi), _idle_action())
    peak_z = 0.0
    for _ in range(25):
        ps, _, _, _, _ = step_jit(ps, jnp.float32(math.pi), _walk_fwd_action(jump=1))
        peak_z = max(peak_z, float(ps.player_pos[0, 2]))
    assert peak_z < 1.35  # bottom z = peak_z - 0.60 < 0.75m < 1.0m HEIGHT_STEP
    assert float(ps.player_pos[0, 0]) > 6.2  # blocked by 1.0m vertical cliff


# =============================================================================
# T6: Player Body-Pushing Dynamic Objects
# =============================================================================
def test_t6_body_pushing_dynamic_objects() -> None:
    cfg = EnvConfig()
    b = JAXPhysicsBackend()
    t0 = _empty_task(cfg, spawn_pos=(4.0, 6.0, 0.6))
    task = t0.replace(
        init_obj_pos=t0.init_obj_pos
        .at[0].set(jnp.array([5.0, 6.0, 0.30], dtype=jnp.float32))
        .at[7].set(jnp.array([6.0, 6.0, 0.30], dtype=jnp.float32)),
        init_obj_active=t0.init_obj_active.at[0].set(True).at[7].set(True),
    )
    ps = b.init_physics(task, cfg)
    ps, _, _, _, _ = _step_n(
        b, ps, task, task.init_obj_active, task.init_obj_frozen,
        0.0, 0.0, _walk_fwd_action(), -1, 12, cfg
    )
    assert float(ps.obj_pos[0, 0]) > 6.0
    assert float(ps.obj_pos[7, 0]) > 6.5


# =============================================================================
# T7: Grab / Hold / Drop / Throw, Telemetry, Reach Limit & Occlusion
# =============================================================================
def test_t7_grab_hold_drop_throw_and_occlusion() -> None:
    cfg = EnvConfig()
    b = JAXPhysicsBackend()
    t0 = _empty_task(cfg, spawn_pos=(4.0, 6.0, 0.6))

    # Cube 0 in reach (1.5m ahead along +X at eye z=0.95 -> x=5.5, z=0.30, pitch=-0.40)
    # Cube 1 too far (> 2.5m: x=7.5)
    # Cube 2 behind interior terrain box wall (wall at x=5.2, cube at x=6.0)
    # Cube 3 behind frozen Wall 19 (frozen wall at x=5.2, cube at x=6.0)
    task = t0.replace(
        init_obj_pos=t0.init_obj_pos.at[0].set(jnp.array([5.5, 6.0, 0.30], dtype=jnp.float32)),
        init_obj_active=t0.init_obj_active.at[0].set(True),
    )
    ps = b.init_physics(task, cfg)
    pitch_down = -0.40

    # 1. Grab Cube 0
    ps, held, hd, hf, _ = _step_n(
        b, ps, task, task.init_obj_active, task.init_obj_frozen,
        0.0, pitch_down, jnp.array([0, 0, 2, 1, 0, 1], dtype=jnp.int32), -1, 5, cfg
    )
    assert int(held) == 0
    assert 0.0 < float(hd) <= 1.0
    assert 0.0 < float(hf) <= 1.0
    # Lifted off ground while looking level
    ps, held, hd, hf, _ = _step_n(
        b, ps, task, task.init_obj_active, task.init_obj_frozen,
        0.0, 0.0, _idle_action(), int(held), 8, cfg
    )
    assert int(held) == 0
    assert float(ps.obj_pos[0, 2]) > 0.55

    # 2. Drop
    ps, held, hd, hf, _ = _step_n(
        b, ps, task, task.init_obj_active, task.init_obj_frozen,
        0.0, 0.0, jnp.array([0, 0, 2, 1, 0, 2], dtype=jnp.int32), int(held), 1, cfg
    )
    assert int(held) == -1
    assert float(hd) == 0.0 and float(hf) == 0.0

    # Settle, re-grab, and throw
    ps, _, _, _, _ = _step_n(
        b, ps, task, task.init_obj_active, task.init_obj_frozen,
        0.0, 0.0, _idle_action(), -1, 10, cfg
    )
    ps, held, _, _, _ = _step_n(
        b, ps, task, task.init_obj_active, task.init_obj_frozen,
        0.0, -0.45, jnp.array([0, 0, 2, 1, 0, 1], dtype=jnp.int32), -1, 5, cfg
    )
    assert int(held) == 0
    x_before_throw = float(ps.obj_pos[0, 0])
    ps, held, hd, hf, _ = _step_n(
        b, ps, task, task.init_obj_active, task.init_obj_frozen,
        0.0, 0.1, jnp.array([0, 0, 2, 1, 0, 3], dtype=jnp.int32), int(held), 1, cfg
    )
    assert int(held) == -1
    ps, _, _, _, _ = _step_n(
        b, ps, task, task.init_obj_active, task.init_obj_frozen,
        0.0, 0.0, _idle_action(), -1, 6, cfg
    )
    assert float(ps.obj_pos[0, 0]) > x_before_throw + 1.5

    # 3. Out-of-reach (> 2.5m) grab rejection
    t_far = _empty_task(cfg, spawn_pos=(4.0, 6.0, 0.6))
    t_far = t_far.replace(
        init_obj_pos=t_far.init_obj_pos.at[0].set(jnp.array([7.5, 6.0, 0.95], dtype=jnp.float32)),
        init_obj_active=t_far.init_obj_active.at[0].set(True),
    )
    ps_f = b.init_physics(t_far, cfg)
    _, held_f, _, _, _ = _step_n(
        b, ps_f, t_far, t_far.init_obj_active, t_far.init_obj_frozen,
        0.0, 0.0, jnp.array([0, 0, 2, 1, 0, 1], dtype=jnp.int32), -1, 1, cfg
    )
    assert int(held_f) == -1

    # 4. Occlusion by terrain wall
    t_occ = _empty_task(cfg, spawn_pos=(4.0, 6.0, 0.6))
    t_occ = t_occ.replace(
        topology=t_occ.topology.replace(
            box_pos=t_occ.topology.box_pos.at[0].set(jnp.array([5.0, 6.0, 1.0], dtype=jnp.float32)),
            box_size=t_occ.topology.box_size.at[0].set(jnp.array([0.2, 1.5, 1.0], dtype=jnp.float32)),
            box_active=t_occ.topology.box_active.at[0].set(True),
        ),
        init_obj_pos=t_occ.init_obj_pos.at[0].set(jnp.array([5.8, 6.0, 0.95], dtype=jnp.float32)),
        init_obj_active=t_occ.init_obj_active.at[0].set(True),
    )
    ps_o = b.init_physics(t_occ, cfg)
    _, held_o, _, _, _ = _step_n(
        b, ps_o, t_occ, t_occ.init_obj_active, t_occ.init_obj_frozen,
        0.0, 0.0, jnp.array([0, 0, 2, 1, 0, 1], dtype=jnp.int32), -1, 1, cfg
    )
    assert int(held_o) == -1

    # 5. Occlusion by frozen object & auto-release when held object becomes inactive
    t_frz = _empty_task(cfg, spawn_pos=(4.0, 6.0, 0.6))
    t_frz = t_frz.replace(
        init_obj_pos=t_frz.init_obj_pos
        .at[19].set(jnp.array([5.0, 6.0, 0.75], dtype=jnp.float32))
        .at[0].set(jnp.array([5.8, 6.0, 0.95], dtype=jnp.float32)),
        init_obj_active=t_frz.init_obj_active.at[19].set(True).at[0].set(True),
        init_obj_frozen=t_frz.init_obj_frozen.at[19].set(True),
    )
    ps_fz = b.init_physics(t_frz, cfg)
    _, held_fz, _, _, _ = _step_n(
        b, ps_fz, t_frz, t_frz.init_obj_active, t_frz.init_obj_frozen,
        0.0, 0.0, jnp.array([0, 0, 2, 1, 0, 1], dtype=jnp.int32), -1, 1, cfg
    )
    assert int(held_fz) == -1

    # Auto-release if held_obj_idx becomes inactive mid-step
    _, held_rel, hd_rel, hf_rel, _ = b.step_physics(
        ps_fz, t_frz, jnp.zeros((24,), dtype=jnp.bool_), t_frz.init_obj_frozen,
        jnp.float32(0.0), jnp.float32(0.0), _idle_action(), jnp.int32(0), cfg
    )
    assert int(held_rel) == -1 and float(hd_rel) == 0.0 and float(hf_rel) == 0.0


# =============================================================================
# T8: Frozen Objects Immobility Under Grab, Push & Throw
# =============================================================================
def test_t8_frozen_immobility() -> None:
    cfg = EnvConfig()
    b = JAXPhysicsBackend()
    t0 = _empty_task(cfg, spawn_pos=(4.0, 6.0, 0.6))
    frozen_pos = jnp.array([5.5, 6.0, 0.30], dtype=jnp.float32)
    task = t0.replace(
        init_obj_pos=t0.init_obj_pos
        .at[0].set(frozen_pos)
        .at[7].set(jnp.array([4.8, 6.0, 0.30], dtype=jnp.float32)),
        init_obj_active=t0.init_obj_active.at[0].set(True).at[7].set(True),
        init_obj_frozen=t0.init_obj_frozen.at[0].set(True),
    )
    ps = b.init_physics(task, cfg)
    # Try grabbing frozen Cube 0 directly: pitch=-0.30 passes well over Sphere 7 (z_ray(4.8)=0.70 > 0.60)
    # and hits Cube 0's front face at x=5.2 (z_ray(5.2) = 0.95 - 1.2*tan(0.30) = 0.578 < 0.60).
    ps, held, _, _, _ = _step_n(
        b, ps, task, task.init_obj_active, task.init_obj_frozen,
        0.0, -0.30, jnp.array([0, 0, 2, 1, 0, 1], dtype=jnp.int32), -1, 3, cfg
    )
    assert int(held) == -1
    # Walk directly into frozen Cube 0 while pushing Sphere 7 into it
    ps, _, _, _, _ = _step_n(
        b, ps, task, task.init_obj_active, task.init_obj_frozen,
        0.0, 0.0, _walk_fwd_action(), -1, 15, cfg
    )
    assert jnp.allclose(ps.obj_pos[0], frozen_pos, atol=1e-6)
    assert jnp.allclose(ps.obj_vel[0], jnp.zeros((3,), dtype=jnp.float32), atol=1e-6)
    assert jnp.allclose(ps.obj_angvel[0], jnp.zeros((3,), dtype=jnp.float32), atol=1e-6)
    assert float(ps.player_pos[0, 0]) < 5.0  # stopped by frozen cube


# =============================================================================
# T9: spawn_despawn_objects Recycling & Precedence
# =============================================================================
def test_t9_spawn_despawn_precedence() -> None:
    cfg = EnvConfig()
    b = JAXPhysicsBackend()
    t0 = _empty_task(cfg)
    task = t0.replace(
        init_obj_pos=t0.init_obj_pos
        .at[0].set(jnp.array([3.0, 3.0, 0.30], dtype=jnp.float32))
        .at[1].set(jnp.array([4.0, 3.0, 0.30], dtype=jnp.float32))
        .at[2].set(jnp.array([5.0, 3.0, 0.30], dtype=jnp.float32)),
        init_obj_active=t0.init_obj_active.at[0].set(True).at[1].set(True).at[2].set(True),
    )
    ps = b.init_physics(task, cfg)
    ps = ps.replace(
        obj_vel=ps.obj_vel
        .at[0].set(jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32))
        .at[1].set(jnp.array([4.0, 5.0, 6.0], dtype=jnp.float32))
    )
    despawn = jnp.zeros((24,), dtype=jnp.bool_).at[0].set(True).at[1].set(True)
    # Slot 1 has BOTH despawn=True and spawn=True -> spawn must win! Slot 2 untouched.
    spawn = jnp.zeros((24,), dtype=jnp.bool_).at[1].set(True)
    sp_pos = jnp.zeros((24, 3), dtype=jnp.float32).at[1].set(
        jnp.array([9.0, 9.0, 0.50], dtype=jnp.float32)
    )
    q_90 = yaw_to_quat(jnp.float32(0.5 * math.pi))
    sp_quat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (24, 4)).at[1].set(q_90)

    ps2 = b.spawn_despawn_objects(ps, despawn, spawn, sp_pos, sp_quat)
    assert float(ps2.obj_pos[0, 2]) == pytest.approx(PARKING_POS_Z)
    assert jnp.allclose(ps2.obj_vel[0], jnp.float32(0.0))
    assert jnp.allclose(ps2.obj_pos[1], jnp.array([9.0, 9.0, 0.50], dtype=jnp.float32))
    assert jnp.allclose(ps2.obj_quat[1], q_90, atol=1e-5)
    assert jnp.allclose(ps2.obj_vel[1], jnp.float32(0.0))
    assert jnp.allclose(ps2.obj_pos[2], jnp.array([5.0, 3.0, 0.30], dtype=jnp.float32))


# =============================================================================
# T10: Exact 1mm Surface Distance Precision Across Shapes & Rotations
# =============================================================================
def test_t10_surface_distance_1mm_precision() -> None:
    cfg = EnvConfig()
    p_pos = jnp.array([[2.0, 2.0, 0.6]], dtype=jnp.float32)
    obj_pos = jnp.zeros((24, 3), dtype=jnp.float32)
    obj_quat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (24, 4)).copy()
    obj_active = jnp.zeros((24,), dtype=jnp.bool_)

    # Cube 0 & Cube 1: 0.0005m gap (touching) vs Cube 2: 0.005m gap (not touching)
    # Rotated Cube 3 (yaw=45 deg, corner extends sqrt(2)*0.3 = 0.424264m) vs Sphere 7 (r=0.30)
    rot45 = yaw_to_quat(jnp.float32(0.25 * math.pi))
    corner_x = 8.0 + math.sqrt(2.0) * 0.30
    obj_pos = (
        obj_pos.at[0].set(jnp.array([5.0, 5.0, 0.30], dtype=jnp.float32))
        .at[1].set(jnp.array([5.6005, 5.0, 0.30], dtype=jnp.float32))
        .at[2].set(jnp.array([5.0, 5.605, 0.30], dtype=jnp.float32))
        .at[3].set(jnp.array([8.0, 5.0, 0.30], dtype=jnp.float32))
        .at[7].set(jnp.array([corner_x + 0.30 + 0.0005, 5.0, 0.30], dtype=jnp.float32))
        .at[14].set(jnp.array([11.0, 5.0, 0.30], dtype=jnp.float32))
        .at[4].set(jnp.array([11.0, 5.0, 0.9005], dtype=jnp.float32))  # Cube 4 0.5mm above Pyramid 14 apex
        .at[19].set(jnp.array([2.0, 3.005, 0.75], dtype=jnp.float32))  # Wall 19 5mm from Player 24
    )
    obj_quat = obj_quat.at[3].set(rot45)
    obj_active = (
        obj_active.at[0].set(True).at[1].set(True).at[2].set(True)
        .at[3].set(True).at[7].set(True).at[14].set(True).at[4].set(True).at[19].set(True)
    )

    surf, _ = jax.jit(lambda pp, op, oq, oa: compute_entity_distances(pp, op, oq, oa, cfg))(
        p_pos, obj_pos, obj_quat, obj_active
    )
    assert float(surf[0, 1]) == pytest.approx(0.0005, abs=5e-5)
    assert float(surf[0, 1]) <= cfg.touching_threshold
    assert float(surf[0, 2]) == pytest.approx(0.005, abs=5e-5)
    assert float(surf[0, 2]) > cfg.touching_threshold
    assert float(surf[3, 7]) == pytest.approx(0.0005, abs=1e-4)
    assert float(surf[14, 4]) == pytest.approx(0.0005, abs=5e-5)
    assert float(surf[24, 19]) == pytest.approx(0.005, abs=5e-5)


def _slsqp_polytope_distance(verts_a, verts_b) -> float:
    """Independent float64 SLSQP convex-hull distance oracle."""
    import numpy as np
    from scipy.optimize import minimize

    va = np.asarray(verts_a, dtype=np.float64)
    vb = np.asarray(verts_b, dtype=np.float64)
    na, nb = len(va), len(vb)

    def obj(x):
        diff = va.T @ x[:na] - vb.T @ x[na:]
        return float(np.dot(diff, diff))

    def grad(x):
        diff = va.T @ x[:na] - vb.T @ x[na:]
        return 2.0 * np.concatenate([va @ diff, -vb @ diff])

    cons = (
        {"type": "eq", "fun": lambda x: np.sum(x[:na]) - 1.0},
        {"type": "eq", "fun": lambda x: np.sum(x[na:]) - 1.0},
    )
    bounds = [(0.0, 1.0)] * (na + nb)
    x0 = np.concatenate([np.full(na, 1.0 / na), np.full(nb, 1.0 / nb)])
    res = minimize(obj, x0, jac=grad, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-14, "maxiter": 500})
    return float(np.sqrt(max(res.fun, 0.0)))


def test_t10b_rotated_polyhedra_gjk_accuracy_vs_slsqp() -> None:
    """Verify 20-iter GJK matches float64 SLSQP (<1e-4m) across rotated Cube/Wall/Pyramid pairs."""
    import numpy as np

    cfg = EnvConfig()
    jax_b = JAXPhysicsBackend(cfg=cfg)
    mjx_b = MJXPhysicsBackend(cfg=cfg)
    jit_dist = jax.jit(lambda pp, op, oq, oa: compute_entity_distances(pp, op, oq, oa, cfg))

    cube_lv = np.array(
        [
            [sx * CUBE_HALF_EXTENTS[0], sy * CUBE_HALF_EXTENTS[1], sz * CUBE_HALF_EXTENTS[2]]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=np.float64,
    )
    wall_lv = np.array(
        [
            [sx * WALL_HALF_EXTENTS[0], sy * WALL_HALF_EXTENTS[1], sz * WALL_HALF_EXTENTS[2]]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=np.float64,
    )
    pyr_lv = np.array(
        [
            [-PYRAMID_HALF_BASE, -PYRAMID_HALF_BASE, -PYRAMID_HALF_HEIGHT],
            [PYRAMID_HALF_BASE, -PYRAMID_HALF_BASE, -PYRAMID_HALF_HEIGHT],
            [PYRAMID_HALF_BASE, PYRAMID_HALF_BASE, -PYRAMID_HALF_HEIGHT],
            [-PYRAMID_HALF_BASE, PYRAMID_HALF_BASE, -PYRAMID_HALF_HEIGHT],
            [0.0, 0.0, PYRAMID_HALF_HEIGHT],
        ],
        dtype=np.float64,
    )

    def _local_verts(slot: int) -> np.ndarray:
        if slot <= 6:
            return cube_lv
        if slot <= 13:
            return np.zeros((1, 3), dtype=np.float64)
        if slot <= 18:
            return pyr_lv
        return wall_lv

    # Exercise close rotated polyhedra across Cube (0..2), Pyramid (14..18), Wall (19..23)
    # including seed=7 and seed=123 cluster configurations where 7-iter GJK failed.
    poly_slots = [0, 1, 2, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
    poly_slots_arr = jnp.array(poly_slots, dtype=jnp.int32)
    key = jax.random.PRNGKey(7)
    max_err = 0.0
    touch_disagree = 0
    near_disagree = 0

    for seed_idx in range(3):
        key, k1, k2, k3 = jax.random.split(key, 4)
        p_pos = jax.random.uniform(k1, (1, 3), minval=2.0, maxval=3.5, dtype=jnp.float32)
        o_pos = jax.random.uniform(k2, (24, 3), minval=1.5, maxval=3.8, dtype=jnp.float32)
        o_quat = jax.random.normal(k3, (24, 4), dtype=jnp.float32)
        o_quat = o_quat / jnp.linalg.norm(o_quat, axis=-1, keepdims=True)
        o_act = jnp.zeros((24,), dtype=jnp.bool_).at[poly_slots_arr].set(True)

        surf, _ = jit_dist(p_pos, o_pos, o_quat, o_act)
        assert bool(jnp.all(surf >= 0.0))

        # Check backend wrappers match compute_entity_distances identically
        ps = PhysicsState(
            player_pos=p_pos,
            player_vel=jnp.zeros((1, 3), dtype=jnp.float32),
            obj_pos=o_pos,
            obj_quat=o_quat,
            obj_vel=jnp.zeros((24, 3), dtype=jnp.float32),
            obj_angvel=jnp.zeros((24, 3), dtype=jnp.float32),
            backend_state=None,
        )
        surf_jax, _ = jax_b.get_object_distances(ps, o_act)
        surf_mjx, _ = mjx_b.get_object_distances(ps, o_act)
        assert jnp.allclose(surf, surf_jax, atol=1e-6)
        assert jnp.allclose(surf, surf_mjx, atol=1e-6)

        o_pos_np = np.array(o_pos, dtype=np.float64)
        o_rot_np = np.array(jax.vmap(safe_quat_to_mat)(o_quat), dtype=np.float64)
        surf_np = np.array(surf, dtype=np.float64)

        # Verify ~45 rotated polyhedra pairs per seed (>130 total across Cube/Pyramid/Wall)
        for a_idx in range(len(poly_slots)):
            for b_idx in range(a_idx + 1, len(poly_slots)):
                if (a_idx + b_idx + seed_idx) % 2 != 0:
                    continue
                i, j = poly_slots[a_idx], poly_slots[b_idx]
                va = o_pos_np[i][None, :] + _local_verts(i) @ o_rot_np[i].T
                vb = o_pos_np[j][None, :] + _local_verts(j) @ o_rot_np[j].T
                d_oracle = _slsqp_polytope_distance(va, vb)
                d_gjk = surf_np[i, j]
                max_err = max(max_err, abs(d_gjk - d_oracle))
                if (d_gjk <= cfg.touching_threshold) != (d_oracle <= cfg.touching_threshold):
                    touch_disagree += 1
                if (d_gjk <= cfg.near_threshold) != (d_oracle <= cfg.near_threshold):
                    near_disagree += 1

    assert max_err < 1e-4, f"GJK max error {max_err} >= 1e-4 m"
    assert touch_disagree == 0, f"touching threshold disagreements: {touch_disagree}"
    assert near_disagree == 0, f"near threshold disagreements: {near_disagree}"

    # Verify MJXPhysicsBackend honors custom self.cfg in get_object_distances
    custom_cfg = EnvConfig(player_radius=0.50)
    mjx_custom = MJXPhysicsBackend(cfg=custom_cfg)
    p_c = jnp.array([[2.0, 2.0, 0.6]], dtype=jnp.float32)
    op_c = jnp.zeros((24, 3), dtype=jnp.float32).at[0].set(
        jnp.array([3.5, 2.0, 0.6], dtype=jnp.float32)
    )
    oq_c = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (24, 4))
    oa_c = jnp.zeros((24,), dtype=jnp.bool_).at[0].set(True)
    ps_c = PhysicsState(
        player_pos=p_c,
        player_vel=jnp.zeros((1, 3), dtype=jnp.float32),
        obj_pos=op_c,
        obj_quat=oq_c,
        obj_vel=jnp.zeros((24, 3), dtype=jnp.float32),
        obj_angvel=jnp.zeros((24, 3), dtype=jnp.float32),
        backend_state=None,
    )
    surf_c, _ = mjx_custom.get_object_distances(ps_c, oa_c)
    # Distance = 1.5 - 0.30 (cube) - 0.50 (custom player_radius) = 0.70m
    assert float(surf_c[24, 0]) == pytest.approx(0.70, abs=1e-4)


# =============================================================================
# T11: jit + vmap + lax.scan Over B=16 Heterogeneous Tasks for 300+ Steps
# =============================================================================
def test_t11_heterogeneous_vmap_300_steps_deterministic_no_nan() -> None:
    cfg = EnvConfig()
    b = JAXPhysicsBackend()
    B = 16

    tasks = []
    for i in range(B):
        t0 = _empty_task(cfg, spawn_pos=(3.0 + 0.2 * (i % 4), 4.0 + 0.3 * (i // 4), 0.6))
        yaw = (i % 4) * (0.5 * math.pi)
        topo = t0.topology.replace(
            box_pos=t0.topology.box_pos.at[0].set(jnp.array([10.0, 10.0, 0.5], dtype=jnp.float32)),
            box_size=t0.topology.box_size.at[0].set(jnp.array([2.0, 2.0, 0.5], dtype=jnp.float32)),
            box_active=t0.topology.box_active.at[0].set(True),
            ramp_pos=t0.topology.ramp_pos.at[0].set(jnp.array([7.0, 7.0, 0.5], dtype=jnp.float32)),
            ramp_yaw=t0.topology.ramp_yaw.at[0].set(jnp.float32(yaw)),
            ramp_size=t0.topology.ramp_size.at[0].set(jnp.array([1.5, 0.75, 0.5], dtype=jnp.float32)),
            ramp_active=t0.topology.ramp_active.at[0].set(i % 2 == 0),
        )
        t_i = t0.replace(
            topology=topo,
            init_obj_pos=t0.init_obj_pos
            .at[0].set(jnp.array([5.0, 5.0, 0.40], dtype=jnp.float32))
            .at[7].set(jnp.array([5.5, 5.0, 0.40], dtype=jnp.float32))
            .at[14].set(jnp.array([6.0, 5.0, 0.40], dtype=jnp.float32))
            .at[19].set(jnp.array([6.5, 6.5, 0.85], dtype=jnp.float32)),
            init_obj_active=t0.init_obj_active
            .at[0].set(True).at[7].set(True).at[14].set(True).at[19].set(True),
            init_obj_frozen=t0.init_obj_frozen.at[19].set(i % 3 == 0),
        )
        tasks.append(t_i)

    batch_tasks = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *tasks)

    @jax.jit
    def rollout_300(bt: TaskSpec):
        ps0 = jax.vmap(lambda t: b.init_physics(t, cfg))(bt)
        held0 = jnp.full((B,), -1, dtype=jnp.int32)

        def scan_body(carry, step_idx):
            ps, held = carry
            yaws = jnp.full((B,), 0.08 * step_idx, dtype=jnp.float32)
            pitches = jnp.full((B,), -0.2, dtype=jnp.float32)
            acts = jnp.broadcast_to(
                jnp.array([1, 0, 2, 1, 0, 0], dtype=jnp.int32), (B, 6)
            )
            acts = acts.at[:, 4].set((step_idx % 20 == 0).astype(jnp.int32))
            acts = acts.at[:, 5].set(
                jnp.where(
                    step_idx % 15 == 1,
                    jnp.int32(1),
                    jnp.where(step_idx % 15 == 10, jnp.int32(3), jnp.int32(0)),
                )
            )
            ps_n, held_n, hd, hf, surf = jax.vmap(
                lambda s, t, oa, of, y, p, a, h: b.step_physics(s, t, oa, of, y, p, a, h, cfg)
            )(ps, bt, bt.init_obj_active, bt.init_obj_frozen, yaws, pitches, acts, held)
            return (ps_n, held_n), (hd, hf, surf)

        (ps_f, held_f), (hds, hfs, _) = jax.lax.scan(
            scan_body, (ps0, held0), jnp.arange(300, dtype=jnp.int32)
        )
        return ps_f, held_f, hds, hfs

    ps_a, held_a, hds_a, hfs_a = rollout_300(batch_tasks)
    ps_b, held_b, _, _ = rollout_300(batch_tasks)

    assert not bool(jnp.any(jnp.isnan(ps_a.player_pos)) | jnp.any(jnp.isinf(ps_a.player_pos)))
    assert not bool(jnp.any(jnp.isnan(ps_a.obj_pos)) | jnp.any(jnp.isinf(ps_a.obj_pos)))
    assert not bool(jnp.any(jnp.isnan(hds_a)) | jnp.any(jnp.isnan(hfs_a)))
    assert jnp.allclose(ps_a.player_pos, ps_b.player_pos)
    assert jnp.allclose(ps_a.obj_pos, ps_b.obj_pos)
    assert jnp.array_equal(held_a, held_b)


# =============================================================================
# T12: Crossed Wall-on-Wall Stacking, High Perimeter Containment & cfg Contract
# =============================================================================
def test_t12_crossed_wall_stacking_and_high_perimeter_containment() -> None:
    cfg = EnvConfig()
    b = JAXPhysicsBackend()
    step_j = jax.jit(
        lambda ps, t, oa, of, y, p, a, h: b.step_physics(ps, t, oa, of, y, p, a, h, cfg)
    )

    # 1. Orthogonal crossed Wall 20 (yaw=pi/2) landing on Wall 19 (yaw=0)
    t = _empty_task(cfg, spawn_pos=(2.0, 2.0, 0.6))
    t = t.replace(
        init_obj_pos=t.init_obj_pos
        .at[19].set(jnp.array([5.0, 5.0, 0.75], dtype=jnp.float32))
        .at[20].set(jnp.array([5.0, 5.0, 2.26], dtype=jnp.float32)),
        init_obj_active=t.init_obj_active.at[19].set(True).at[20].set(True),
    )
    ps = b.init_physics(t, cfg)
    ps = ps.replace(obj_quat=ps.obj_quat.at[20].set(yaw_to_quat(jnp.float32(0.5 * math.pi))))
    surf = None
    for _ in range(40):
        ps, _, _, _, surf = step_j(
            ps, t, t.init_obj_active, t.init_obj_frozen,
            jnp.float32(0.0), jnp.float32(0.0), _idle_action(), jnp.int32(-1),
        )
    assert float(ps.obj_pos[19, 2]) == pytest.approx(WALL_HALF_EXTENTS[2], abs=0.01)
    assert float(ps.obj_pos[20, 2]) == pytest.approx(3.0 * WALL_HALF_EXTENTS[2], abs=0.02)
    assert float(surf[19, 20]) <= cfg.touching_threshold

    # 2. High z=3.0m plateau throw without greedy_mesh outer boxes stays inside [0, 16.5]
    t2 = _empty_task(cfg, spawn_pos=(15.5, 8.25, 3.6))
    t2 = t2.replace(
        topology=t2.topology.replace(
            box_pos=t2.topology.box_pos.at[0].set(jnp.array([15.0, 8.25, 1.5], dtype=jnp.float32)),
            box_size=t2.topology.box_size.at[0].set(jnp.array([1.5, 2.0, 1.5], dtype=jnp.float32)),
            box_active=t2.topology.box_active.at[0].set(True),
        ),
        init_obj_pos=t2.init_obj_pos.at[0].set(jnp.array([16.0, 8.25, 3.3], dtype=jnp.float32)),
        init_obj_active=t2.init_obj_active.at[0].set(True),
    )
    ps2 = b.init_physics(t2, cfg)
    ps2, h2, _, _, _ = step_j(
        ps2, t2, t2.init_obj_active, t2.init_obj_frozen,
        jnp.float32(0.0), jnp.float32(-0.5), jnp.array([0, 0, 2, 1, 0, 1], dtype=jnp.int32), jnp.int32(-1),
    )
    ps2, h2, _, _, _ = step_j(
        ps2, t2, t2.init_obj_active, t2.init_obj_frozen,
        jnp.float32(0.0), jnp.float32(0.45), jnp.array([0, 0, 2, 1, 0, 3], dtype=jnp.int32), h2,
    )
    max_x = float(ps2.obj_pos[0, 0])
    for _ in range(30):
        ps2, h2, _, _, _ = step_j(
            ps2, t2, t2.init_obj_active, t2.init_obj_frozen,
            jnp.float32(0.0), jnp.float32(0.45), _idle_action(), h2,
        )
        max_x = max(max_x, float(ps2.obj_pos[0, 0]))
    assert max_x <= cfg.arena_size_xy[0]

    # 3. step_physics honors passed cfg in contact_dist_matrix even when backend has default self.cfg
    custom_cfg = EnvConfig(player_radius=0.50)
    t3 = _empty_task(custom_cfg, spawn_pos=(2.0, 2.0, 0.6))
    t3 = t3.replace(
        init_obj_pos=t3.init_obj_pos.at[0].set(jnp.array([3.5, 2.0, 0.6], dtype=jnp.float32)),
        init_obj_active=t3.init_obj_active.at[0].set(True),
    )
    ps3 = b.init_physics(t3, custom_cfg)
    _, _, _, _, surf3 = b.step_physics(
        ps3, t3, t3.init_obj_active, t3.init_obj_frozen,
        jnp.float32(0.0), jnp.float32(0.0), _idle_action(), jnp.int32(-1), custom_cfg,
    )
    assert float(surf3[24, 0]) < 0.72  # 1.5 - 0.30 - 0.50 = 0.70 (vs 0.85 for default r=0.35)


# =============================================================================
# T13: Dense 24-Object Overlapping Cluster Clean Separation
# =============================================================================
def test_t13_dense_24_object_cluster_separation() -> None:
    cfg = EnvConfig()
    b = JAXPhysicsBackend()
    key = jax.random.PRNGKey(42)
    offs = jax.random.uniform(key, (24, 3), minval=-0.15, maxval=0.15, dtype=jnp.float32)
    t = _empty_task(cfg, spawn_pos=(2.0, 2.0, 0.6))
    t = t.replace(
        init_obj_pos=jnp.array([8.25, 8.25, 1.2], dtype=jnp.float32)[None, :] + offs,
        init_obj_active=jnp.ones((24,), dtype=jnp.bool_),
    )
    ps = b.init_physics(t, cfg)
    ps, _, _, _, _ = _step_n(
        b, ps, t, t.init_obj_active, t.init_obj_frozen,
        0.0, 0.0, _idle_action(), -1, 200, cfg,
    )
    assert not bool(jnp.any(jnp.isnan(ps.obj_pos)) | jnp.any(jnp.isinf(ps.obj_pos)))
    assert bool(jnp.all((ps.obj_pos[:, 0] >= 0.0) & (ps.obj_pos[:, 0] <= cfg.arena_size_xy[0])))
    assert bool(jnp.all((ps.obj_pos[:, 1] >= 0.0) & (ps.obj_pos[:, 1] <= cfg.arena_size_xy[1])))
    surf, cent = b.get_object_distances(ps, t.init_obj_active)
    iu, ju = jnp.triu_indices(24, k=1)
    cd = cent[iu, ju]
    assert float(jnp.median(cd)) > 1.0
    assert int(jnp.sum(cd < 0.20)) <= 1
    assert int(jnp.sum(cd < 0.30)) <= 5
    assert int(jnp.sum(surf[iu, ju] <= 0.001)) <= 25
    assert float(jnp.min(cd)) > 0.10


# =============================================================================
# T14: JAX_ENABLE_X64=1 Float32 Contract Invariance (Both Backends)
# =============================================================================
def test_t14_x64_float32_invariance() -> None:
    import os
    import subprocess
    import sys

    code = (
        "import jax\n"
        "import jax.numpy as jnp\n"
        "from xland_jax.config import EnvConfig\n"
        "from xland_jax.physics import create_physics_backend\n"
        "from xland_jax.types import TaskSpec\n"
        "cfg = EnvConfig()\n"
        "t = TaskSpec.zeros(cfg)\n"
        "t = t.replace(\n"
        "    init_obj_shape=jnp.array(cfg.pool.slot_shapes(), dtype=jnp.int32),\n"
        "    init_obj_pos=t.init_obj_pos.at[0].set(jnp.array([5.0, 5.0, 0.3], dtype=jnp.float32)),\n"
        "    init_obj_active=t.init_obj_active.at[0].set(True),\n"
        ")\n"
        "act = jnp.array([1, 0, 2, 1, 0, 0], dtype=jnp.int32)\n"
        "def make_dense(seed, nr, frozen_mod, spawn):\n"
        "    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)\n"
        "    dt = TaskSpec.zeros(cfg)\n"
        "    bp = jnp.zeros((48, 3), jnp.float32).at[:, :2].set(jax.random.uniform(k1, (48, 2), minval=2.0, maxval=14.0, dtype=jnp.float32)).at[:, 2].set(jnp.float32(0.5))\n"
        "    bs = jnp.broadcast_to(jnp.array([0.75, 0.75, 0.5], jnp.float32), (48, 3))\n"
        "    ba = jnp.ones((48,), jnp.bool_)\n"
        "    rp = jnp.zeros((16, 3), jnp.float32)\n"
        "    ry = jnp.zeros((16,), jnp.float32)\n"
        "    rs = jnp.zeros((16, 3), jnp.float32)\n"
        "    ra = jnp.zeros((16,), jnp.bool_)\n"
        "    if nr > 0:\n"
        "        rp = rp.at[:nr, :2].set(jax.random.uniform(k2, (nr, 2), minval=2.0, maxval=14.0, dtype=jnp.float32)).at[:nr, 2].set(jnp.float32(0.5))\n"
        "        ry = ry.at[:nr].set(jnp.linspace(0.0, 4.5, nr, dtype=jnp.float32))\n"
        "        rs = rs.at[:nr].set(jnp.array([1.5, 0.75, 0.5], jnp.float32))\n"
        "        ra = ra.at[:nr].set(True)\n"
        "    op = jnp.zeros((24, 3), jnp.float32).at[:, :2].set(jax.random.uniform(k3, (24, 2), minval=2.0, maxval=14.0, dtype=jnp.float32)).at[:, 2].set(jnp.float32(0.8))\n"
        "    oa = jnp.ones((24,), jnp.bool_)\n"
        "    of = (jnp.arange(24, dtype=jnp.int32) % frozen_mod == 0) & oa\n"
        "    return dt.replace(\n"
        "        topology=dt.topology.replace(box_pos=bp, box_size=bs, box_active=ba, ramp_pos=rp, ramp_yaw=ry, ramp_size=rs, ramp_active=ra, spawn_pos=jnp.array(spawn, jnp.float32)),\n"
        "        init_obj_pos=op, init_obj_shape=jnp.array(cfg.pool.slot_shapes(), jnp.int32), init_obj_active=oa, init_obj_frozen=of,\n"
        "    )\n"
        "d3 = make_dense(3, 16, 4, [3.0, 3.0, 0.6])\n"
        "d212 = make_dense(212, 0, 5, [2.5, 4.3, 0.6])\n"
        "desp = jnp.zeros((24,), jnp.bool_).at[0].set(True)\n"
        "spw = jnp.zeros((24,), jnp.bool_).at[1].set(True)\n"
        "sp_pos = jnp.zeros((24, 3), jnp.float32).at[1].set(jnp.array([6.0, 6.0, 0.5], jnp.float32))\n"
        "sp_quat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], jnp.float32), (24, 4))\n"
        "for name in ('jax', 'mjx'):\n"
        "    b = create_physics_backend(name, cfg=cfg)\n"
        "    step_j = jax.jit(lambda s, tk, oa, of, y, p, a, hi: b.step_physics(s, tk, oa, of, y, p, a, hi, cfg))\n"
        "    ps = b.init_physics(t, cfg)\n"
        "    ps1, h, hd, hf, surf = step_j(ps, t, t.init_obj_active, t.init_obj_frozen, jnp.float32(0.0), jnp.float32(0.0), act, jnp.int32(-1))\n"
        "    assert ps1.player_pos.dtype == jnp.float32, (name, ps1.player_pos.dtype)\n"
        "    assert ps1.obj_pos.dtype == jnp.float32, (name, ps1.obj_pos.dtype)\n"
        "    assert surf.dtype == jnp.float32, (name, surf.dtype)\n"
        "    assert h.dtype == jnp.int32 and hd.dtype == jnp.float32 and hf.dtype == jnp.float32\n"
        "    ps_sd = b.spawn_despawn_objects(ps1, desp, spw, sp_pos, sp_quat)\n"
        "    assert ps_sd.obj_pos.dtype == jnp.float32 and ps_sd.obj_quat.dtype == jnp.float32\n"
        "    for td in (d3, d212):\n"
        "        psd = b.init_physics(td, cfg)\n"
        "        hd_i = jnp.int32(-1)\n"
        "        for i in range(15):\n"
        "            psd, hd_i, hd_v, hf_v, surf_d = step_j(psd, td, td.init_obj_active, td.init_obj_frozen, jnp.float32(0.1 * i), jnp.float32(-0.15), act, hd_i)\n"
        "        assert psd.player_pos.dtype == jnp.float32 and psd.obj_pos.dtype == jnp.float32 and surf_d.dtype == jnp.float32\n"
        "        assert hd_i.dtype == jnp.int32 and hd_v.dtype == jnp.float32 and hf_v.dtype == jnp.float32\n"
        "        assert bool(jnp.all(jnp.isfinite(psd.player_pos)) & jnp.all(jnp.isfinite(psd.obj_pos)))\n"
    )
    env = os.environ.copy()
    env["JAX_ENABLE_X64"] = "1"
    env["JAX_PLATFORMS"] = "cpu"
    res = subprocess.run(
        [sys.executable, "-W", "error::FutureWarning", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"JAX_ENABLE_X64=1 check failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"


# =============================================================================
# T15: MJXPhysicsBackend PGS Rejection & 60-Step B=16 Float32 Stability + Bounds
# =============================================================================
def test_t15_mjx_step_physics_zero_nan_and_pgs_guard() -> None:
    cfg = EnvConfig()
    with pytest.raises(ValueError, match="pgs"):
        create_physics_backend("mjx", solver="pgs")

    b = MJXPhysicsBackend(cfg=cfg)
    B = 16
    tasks = []
    # 8 t11-style non-overlapping envs (lanes 0..7; lanes 0,1 also place slot 23 near spawn for OOB held check)
    for i in range(8):
        spawn = (3.0, 4.0, 0.6) if i < 2 else (3.0 + 0.2 * (i % 4), 4.0 + 0.3 * (i // 4), 0.6)
        t = _empty_task(cfg, spawn_pos=spawn)
        op = (
            t.init_obj_pos
            .at[0].set(jnp.array([5.0, 5.0, 0.40], dtype=jnp.float32))
            .at[7].set(jnp.array([5.6, 5.0, 0.40], dtype=jnp.float32))
            .at[14].set(jnp.array([6.2, 5.0, 0.40], dtype=jnp.float32))
            .at[19].set(jnp.array([6.8, 6.8, 0.85], dtype=jnp.float32))
        )
        oa = t.init_obj_active.at[0].set(True).at[7].set(True).at[14].set(True).at[19].set(True)
        if i < 2:
            op = op.at[23].set(jnp.array([3.9, 4.0, 0.75], dtype=jnp.float32))
            oa = oa.at[23].set(True)
        t = t.replace(
            topology=t.topology.replace(
                box_pos=t.topology.box_pos.at[0].set(jnp.array([10.0, 10.0, 0.5], dtype=jnp.float32)),
                box_size=t.topology.box_size.at[0].set(jnp.array([2.0, 2.0, 0.5], dtype=jnp.float32)),
                box_active=t.topology.box_active.at[0].set(True),
                ramp_pos=t.topology.ramp_pos.at[0].set(jnp.array([7.0, 7.0, 0.5], dtype=jnp.float32)),
                ramp_yaw=t.topology.ramp_yaw.at[0].set(jnp.float32(0.5 * math.pi * (i % 4))),
                ramp_size=t.topology.ramp_size.at[0].set(jnp.array([1.5, 0.75, 0.5], dtype=jnp.float32)),
                ramp_active=t.topology.ramp_active.at[0].set(i % 2 == 0),
            ),
            init_obj_pos=op,
            init_obj_active=oa,
            init_obj_frozen=t.init_obj_frozen.at[19].set(i % 3 == 0),
        )
        tasks.append(t)

    # Lanes 8..11: heterogeneous (0..48 boxes, 0..16 ramps, 0..24 objects) PRNGKey(100..103)
    # Lanes 12..15: dense overlapping frozen scenes (PRNGKey(3, 212, 206, 207))
    dense_specs = [
        (100, 0, 0, 0, 0, (3.0, 3.0, 0.6)),
        (101, 5, 2, 8, 4, (3.0, 3.0, 0.6)),
        (102, 20, 8, 16, 0, (3.0, 3.0, 0.6)),
        (103, 48, 16, 24, 4, (3.0, 3.0, 0.6)),
        (3, 48, 16, 24, 4, (3.0, 3.0, 0.6)),
        (212, 48, 0, 24, 5, (2.5, 4.3, 0.6)),
        (206, 48, 16, 24, 2, (3.0, 3.0, 0.6)),
        (207, 48, 16, 24, 4, (3.0, 3.0, 0.6)),
    ]
    for seed, nb, nr, no, frozen_mod, spawn_xyz in dense_specs:
        k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
        t = _empty_task(cfg, spawn_pos=spawn_xyz)
        bp, bs, ba = t.topology.box_pos, t.topology.box_size, t.topology.box_active
        if nb:
            bp = bp.at[:nb, :2].set(
                jax.random.uniform(k1, (nb, 2), minval=2.0, maxval=14.0, dtype=jnp.float32)
            ).at[:nb, 2].set(jnp.float32(0.5))
            bs = bs.at[:nb].set(jnp.array([0.75, 0.75, 0.5], dtype=jnp.float32))
            ba = ba.at[:nb].set(True)
        rp, ry, rs, ra = t.topology.ramp_pos, t.topology.ramp_yaw, t.topology.ramp_size, t.topology.ramp_active
        if nr:
            rp = rp.at[:nr, :2].set(
                jax.random.uniform(k2, (nr, 2), minval=2.0, maxval=14.0, dtype=jnp.float32)
            ).at[:nr, 2].set(jnp.float32(0.5))
            ry = ry.at[:nr].set(jnp.linspace(0.0, 4.5, nr, dtype=jnp.float32))
            rs = rs.at[:nr].set(jnp.array([1.5, 0.75, 0.5], dtype=jnp.float32))
            ra = ra.at[:nr].set(True)
        op, oa = t.init_obj_pos, t.init_obj_active
        if no:
            op = op.at[:no, :2].set(
                jax.random.uniform(k3, (no, 2), minval=2.0, maxval=14.0, dtype=jnp.float32)
            ).at[:no, 2].set(jnp.float32(0.8))
            oa = oa.at[:no].set(True)
        of = (jnp.arange(24, dtype=jnp.int32) % frozen_mod == 0) & oa if frozen_mod > 0 else t.init_obj_frozen
        tasks.append(
            t.replace(
                topology=t.topology.replace(
                    box_pos=bp, box_size=bs, box_active=ba,
                    ramp_pos=rp, ramp_yaw=ry, ramp_size=rs, ramp_active=ra,
                ),
                init_obj_pos=op,
                init_obj_active=oa,
                init_obj_frozen=of,
            )
        )

    bt = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *tasks)

    @jax.jit
    def mjx_rollout(batch_t: TaskSpec):
        ps0 = jax.vmap(lambda t: b.init_physics(t, cfg))(batch_t)
        held0 = jnp.full((B,), -1, dtype=jnp.int32).at[0].set(jnp.int32(24)).at[1].set(jnp.int32(99))
        lane_ids = jnp.arange(B, dtype=jnp.int32)

        def body(carry, step_idx):
            ps, held = carry
            s_f = step_idx.astype(jnp.float32)
            yaws = jnp.where(
                lane_ids == 13,
                jnp.float32(0.09) * s_f + jnp.float32(4.8),
                jnp.float32(0.08) * s_f + jnp.float32(0.05) * lane_ids.astype(jnp.float32),
            )
            pitches = jnp.full((B,), -0.2, dtype=jnp.float32)
            acts = jnp.broadcast_to(_walk_fwd_action(), (B, 6))
            move_lr = jnp.where(lane_ids == 13, (step_idx + 12) % 3, jnp.int32(0))
            jump = jnp.where(
                lane_ids == 13,
                ((step_idx + 12) % 6 == 0).astype(jnp.int32),
                (step_idx % 8 == 0).astype(jnp.int32),
            )
            interact = jnp.where(
                lane_ids == 13,
                jnp.where(step_idx % 10 == 1, jnp.int32(1), jnp.int32(0)),
                jnp.where(
                    step_idx % 15 == 1,
                    jnp.int32(1),
                    jnp.where(step_idx % 15 == 10, jnp.int32(3), jnp.int32(0)),
                ),
            )
            acts = acts.at[:, 1].set(move_lr).at[:, 4].set(jump).at[:, 5].set(interact)
            ps_n, held_n, hd, hf, surf = jax.vmap(
                lambda s, t, oa, of, y, p, a, h: b.step_physics(s, t, oa, of, y, p, a, h, cfg)
            )(ps, batch_t, batch_t.init_obj_active, batch_t.init_obj_frozen, yaws, pitches, acts, held)
            return (ps_n, held_n), (held_n, hd, hf, surf)

        return jax.lax.scan(body, (ps0, held0), jnp.arange(60, dtype=jnp.int32))

    (ps_f, _), (helds, hds, hfs, surfs) = mjx_rollout(bt)
    assert int(helds[0, 0]) == -1 and float(hds[0, 0]) == 0.0 and float(hfs[0, 0]) == 0.0
    assert int(helds[0, 1]) == -1 and float(hds[0, 1]) == 0.0 and float(hfs[0, 1]) == 0.0
    assert ps_f.player_pos.dtype == jnp.float32
    assert ps_f.obj_pos.dtype == jnp.float32
    assert not bool(jnp.any(jnp.isnan(ps_f.player_pos)) | jnp.any(jnp.isinf(ps_f.player_pos)))
    assert not bool(jnp.any(jnp.isnan(ps_f.obj_pos)) | jnp.any(jnp.isinf(ps_f.obj_pos)))
    assert not bool(jnp.any(jnp.isnan(hds)) | jnp.any(jnp.isnan(hfs)) | jnp.any(jnp.isnan(surfs)))


# =============================================================================
# T16: held_obj_idx Bounds Safety & Small Custom PoolConfig Capacities
# =============================================================================
def test_t16_held_obj_idx_bounds_and_small_pool() -> None:
    cfg = EnvConfig()
    b = JAXPhysicsBackend(cfg=cfg)
    t = _empty_task(cfg, spawn_pos=(3.5, 4.0, 0.6))
    t = t.replace(
        init_obj_pos=t.init_obj_pos.at[23].set(jnp.array([4.5, 4.0, 0.75], dtype=jnp.float32)),
        init_obj_active=t.init_obj_active.at[23].set(True),
    )
    ps = b.init_physics(t, cfg)
    step_j = jax.jit(
        lambda s, h: b.step_physics(
            s, t, t.init_obj_active, t.init_obj_frozen,
            jnp.float32(0.0), jnp.float32(0.0), _idle_action(), h, cfg
        )
    )
    # Valid last slot stays held
    _, held_ok, hd_ok, _, _ = step_j(ps, jnp.int32(23))
    assert int(held_ok) == 23 and float(hd_ok) > 0.0
    # Out-of-bounds held indices reset cleanly to -1 with zero hand telemetry
    for bad_idx in (-2, 24, 99):
        _, held_bad, hd_bad, hf_bad, _ = step_j(ps, jnp.int32(bad_idx))
        assert int(held_bad) == -1
        assert float(hd_bad) == 0.0
        assert float(hf_bad) == 0.0

    # Small custom PoolConfig capacities (< top_k defaults)
    small_cfgs = [
        EnvConfig(pool=PoolConfig(num_cubes=1, num_spheres=0, num_pyramids=0, num_walls=0, max_terrain_boxes=1, max_ramps=1)),
        EnvConfig(pool=PoolConfig(num_cubes=2, num_spheres=2, num_pyramids=1, num_walls=1, max_terrain_boxes=2, max_ramps=1)),
    ]
    for scfg in small_cfgs:
        sb = JAXPhysicsBackend(cfg=scfg)
        st = _empty_task(scfg, spawn_pos=(4.0, 4.0, 0.6))
        st = st.replace(
            topology=st.topology.replace(
                box_pos=st.topology.box_pos.at[0].set(jnp.array([8.0, 8.0, 0.5], dtype=jnp.float32)),
                box_size=st.topology.box_size.at[0].set(jnp.array([1.0, 1.0, 0.5], dtype=jnp.float32)),
                box_active=st.topology.box_active.at[0].set(True),
                ramp_pos=st.topology.ramp_pos.at[0].set(jnp.array([6.0, 6.0, 0.5], dtype=jnp.float32)),
                ramp_size=st.topology.ramp_size.at[0].set(jnp.array([1.0, 0.5, 0.5], dtype=jnp.float32)),
                ramp_active=st.topology.ramp_active.at[0].set(True),
            ),
            init_obj_pos=st.init_obj_pos.at[0].set(jnp.array([5.0, 4.0, 0.35], dtype=jnp.float32)),
            init_obj_active=st.init_obj_active.at[0].set(True),
        )
        sps = sb.init_physics(st, scfg)
        s_step = jax.jit(
            lambda s, h: sb.step_physics(
                s, st, st.init_obj_active, st.init_obj_frozen,
                jnp.float32(0.0), jnp.float32(0.0), _walk_fwd_action(), h, scfg
            )
        )
        sps1, h1, hd1, hf1, surf1 = s_step(sps, jnp.int32(-1))
        n = scfg.max_objects
        assert sps1.obj_pos.shape == (n, 3) and sps1.obj_pos.dtype == jnp.float32
        assert surf1.shape == (n + 1, n + 1) and surf1.dtype == jnp.float32
        assert int(h1) == -1 and float(hd1) == 0.0 and float(hf1) == 0.0
        assert not bool(jnp.any(jnp.isnan(sps1.player_pos)) | jnp.any(jnp.isnan(sps1.obj_pos)) | jnp.any(jnp.isnan(surf1)))
        _, h_oob, hd_oob, hf_oob, _ = s_step(sps, jnp.int32(n))
        assert int(h_oob) == -1 and float(hd_oob) == 0.0 and float(hf_oob) == 0.0


# =============================================================================
# T17: High Throw Containment, Grazing Wall-Slide & Frozen Blocking (Both Backends)
# =============================================================================
def test_t17_throw_containment_and_grazing_wall_slide() -> None:
    cfg = EnvConfig()
    wx, wy = cfg.arena_size_xy
    for b in (JAXPhysicsBackend(cfg=cfg), MJXPhysicsBackend(cfg=cfg)):
        step_j = jax.jit(
            lambda ps, t, oa, of, y, p, a, h: b.step_physics(
                ps, t, oa, of, y, p, a, h, cfg
            )
        )

        # 1. z=3.0m plateau throw from x=13.5m (pitch=0.45) stays inside [0, 16.5] x [0, 16.5]
        t_throw = _empty_task(cfg, spawn_pos=(13.5, 8.25, 3.6))
        t_throw = t_throw.replace(
            topology=t_throw.topology.replace(
                box_pos=t_throw.topology.box_pos.at[0].set(
                    jnp.array([14.0, 8.25, 1.5], dtype=jnp.float32)
                ),
                box_size=t_throw.topology.box_size.at[0].set(
                    jnp.array([2.5, 2.5, 1.5], dtype=jnp.float32)
                ),
                box_active=t_throw.topology.box_active.at[0].set(True),
            ),
            init_obj_pos=t_throw.init_obj_pos.at[0].set(
                jnp.array([14.5, 8.25, 3.3], dtype=jnp.float32)
            ),
            init_obj_active=t_throw.init_obj_active.at[0].set(True),
        )
        ps_t = b.init_physics(t_throw, cfg)
        ps_t, h_t, _, _, _ = step_j(
            ps_t, t_throw, t_throw.init_obj_active, t_throw.init_obj_frozen,
            jnp.float32(0.0), jnp.float32(-0.45),
            jnp.array([0, 0, 2, 1, 0, 1], dtype=jnp.int32), jnp.int32(-1),
        )
        assert int(h_t) == 0
        ps_t, h_t, _, _, _ = step_j(
            ps_t, t_throw, t_throw.init_obj_active, t_throw.init_obj_frozen,
            jnp.float32(0.0), jnp.float32(0.45),
            jnp.array([0, 0, 2, 1, 0, 3], dtype=jnp.int32), h_t,
        )
        assert int(h_t) == -1
        for _ in range(40):
            ps_t, h_t, _, _, _ = step_j(
                ps_t, t_throw, t_throw.init_obj_active, t_throw.init_obj_frozen,
                jnp.float32(0.0), jnp.float32(0.45), _idle_action(), h_t,
            )
            ox, oy, oz = (
                float(ps_t.obj_pos[0, 0]),
                float(ps_t.obj_pos[0, 1]),
                float(ps_t.obj_pos[0, 2]),
            )
            assert 0.0 <= ox <= wx and 0.0 <= oy <= wy and oz >= -0.05

        # 2. Point-blank x=15.5 Pyramid (slot 14) throw stays inside [0, 16.5]
        t_pb = _empty_task(cfg, spawn_pos=(15.5, 8.25, 3.6))
        t_pb = t_pb.replace(
            topology=t_pb.topology.replace(
                box_pos=t_pb.topology.box_pos.at[0].set(
                    jnp.array([15.0, 8.25, 1.5], dtype=jnp.float32)
                ),
                box_size=t_pb.topology.box_size.at[0].set(
                    jnp.array([1.5, 2.0, 1.5], dtype=jnp.float32)
                ),
                box_active=t_pb.topology.box_active.at[0].set(True),
            ),
            init_obj_pos=t_pb.init_obj_pos.at[14].set(
                jnp.array([16.0, 8.25, 3.3], dtype=jnp.float32)
            ),
            init_obj_active=t_pb.init_obj_active.at[14].set(True),
        )
        ps_pb = b.init_physics(t_pb, cfg)
        ps_pb, h_pb, _, _, _ = step_j(
            ps_pb, t_pb, t_pb.init_obj_active, t_pb.init_obj_frozen,
            jnp.float32(0.0), jnp.float32(-0.90),
            jnp.array([0, 0, 2, 1, 0, 1], dtype=jnp.int32), jnp.int32(-1),
        )
        assert int(h_pb) == 14
        ps_pb, h_pb, _, _, _ = step_j(
            ps_pb, t_pb, t_pb.init_obj_active, t_pb.init_obj_frozen,
            jnp.float32(0.0), jnp.float32(0.15),
            jnp.array([0, 0, 2, 1, 0, 3], dtype=jnp.int32), h_pb,
        )
        assert int(h_pb) == -1
        for _ in range(15):
            ps_pb, h_pb, _, _, _ = step_j(
                ps_pb, t_pb, t_pb.init_obj_active, t_pb.init_obj_frozen,
                jnp.float32(0.0), jnp.float32(0.15), _idle_action(), h_pb,
            )
            px, py, pz = (
                float(ps_pb.obj_pos[14, 0]),
                float(ps_pb.obj_pos[14, 1]),
                float(ps_pb.obj_pos[14, 2]),
            )
            assert 0.0 <= px <= wx and 0.0 <= py <= wy and pz >= -0.05

        # 3. Flat-floor walk speed (~4.0 m/s target)
        t_walk = _empty_task(cfg, spawn_pos=(8.0, 2.0, 0.6))
        ps_w = b.init_physics(t_walk, cfg)
        for _ in range(15):
            ps_w, _, _, _, _ = step_j(
                ps_w, t_walk, t_walk.init_obj_active, t_walk.init_obj_frozen,
                jnp.float32(0.5 * math.pi), jnp.float32(0.0),
                _walk_fwd_action(), jnp.int32(-1),
            )
        assert 3.80 <= float(ps_w.player_vel[0, 1]) <= 4.15

        # 4. Grazing East-wall slide (yaw=0.1, vy ~ 4.0*sin(0.1)=0.399 m/s)
        t_graze = _empty_task(cfg, spawn_pos=(16.10, 2.0, 0.6))
        ps_g = b.init_physics(t_graze, cfg)
        for _ in range(15):
            ps_g, _, _, _, _ = step_j(
                ps_g, t_graze, t_graze.init_obj_active, t_graze.init_obj_frozen,
                jnp.float32(0.1), jnp.float32(0.0),
                _walk_fwd_action(), jnp.int32(-1),
            )
        assert float(ps_g.player_vel[0, 1]) >= 0.34
        assert float(ps_g.player_pos[0, 1]) - 2.0 >= 0.65
        assert float(ps_g.player_pos[0, 0]) <= wx - cfg.player_radius + 0.02

        # 5. Frozen cube blocks thrown dynamic sphere and remains strictly immobile
        frozen_cube_pos = jnp.array([5.0, 3.0, 0.30], dtype=jnp.float32)
        t_blk = _empty_task(cfg, spawn_pos=(2.0, 3.0, 0.6))
        t_blk = t_blk.replace(
            init_obj_pos=t_blk.init_obj_pos
            .at[0].set(frozen_cube_pos)
            .at[7].set(jnp.array([3.2, 3.0, 0.30], dtype=jnp.float32)),
            init_obj_active=t_blk.init_obj_active.at[0].set(True).at[7].set(True),
            init_obj_frozen=t_blk.init_obj_frozen.at[0].set(True),
        )
        ps_b = b.init_physics(t_blk, cfg)
        ps_b, h_b, _, _, _ = step_j(
            ps_b, t_blk, t_blk.init_obj_active, t_blk.init_obj_frozen,
            jnp.float32(0.0), jnp.float32(-0.50),
            jnp.array([0, 0, 2, 1, 0, 1], dtype=jnp.int32), jnp.int32(-1),
        )
        assert int(h_b) == 7
        ps_b, h_b, _, _, _ = step_j(
            ps_b, t_blk, t_blk.init_obj_active, t_blk.init_obj_frozen,
            jnp.float32(0.0), jnp.float32(0.05),
            jnp.array([0, 0, 2, 1, 0, 3], dtype=jnp.int32), h_b,
        )
        assert int(h_b) == -1
        max_sph_x = float(ps_b.obj_pos[7, 0])
        for _ in range(20):
            ps_b, h_b, _, _, _ = step_j(
                ps_b, t_blk, t_blk.init_obj_active, t_blk.init_obj_frozen,
                jnp.float32(0.0), jnp.float32(0.0), _idle_action(), h_b,
            )
            max_sph_x = max(max_sph_x, float(ps_b.obj_pos[7, 0]))
        assert max_sph_x < 4.70
        assert jnp.allclose(ps_b.obj_pos[0], frozen_cube_pos, atol=1e-6)
        assert jnp.allclose(ps_b.obj_vel[0], jnp.zeros((3,), dtype=jnp.float32), atol=1e-6)
        assert jnp.allclose(ps_b.obj_angvel[0], jnp.zeros((3,), dtype=jnp.float32), atol=1e-6)


# =============================================================================
# T18: Fused CUDA FFI Physics & GJK Zero-Eager-Init & GPU Parity
# =============================================================================
def test_t18_cuda_physics_zero_eager_init() -> None:
    """Importing xland_jax.physics and cuda_physics_ffi must NOT initialize JAX backends."""
    import os
    import subprocess
    import sys

    code = (
        "import jax._src.xla_bridge as xb\n"
        "import xland_jax.physics\n"
        "import xland_jax.physics.cuda_physics_ffi\n"
        "assert xb._backends == {}, f'Eager JAX init: {xb._backends}'\n"
    )
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Zero-eager-init failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"


def test_t18b_cuda_gjk_and_step_physics_gpu_parity() -> None:
    """Verify CUDA FFI GJK (<1e-4) and step_physics match pure-JAX reference on GPU."""
    import os

    if jax.default_backend() != "gpu":
        pytest.skip("GPU-only CUDA physics parity test")

    from xland_jax.physics.cuda_physics_ffi import (
        compute_entity_distances_cuda,
        is_cuda_physics_enabled,
        step_physics_cuda,
    )
    from xland_jax.tasks.probes import PROBE_NAMES, get_probe_task

    prev_flag = os.environ.get("XLAND_USE_CUDA_PHYSICS")
    try:
        os.environ["XLAND_USE_CUDA_PHYSICS"] = "1"
        assert is_cuda_physics_enabled(), "CUDA physics FFI should be enabled on GPU"

        cfg = EnvConfig()
        b = JAXPhysicsBackend(cfg=cfg)

        # 1. GJK parity: pure-JAX vs CUDA FFI across random rotated scenes + probes
        os.environ["XLAND_USE_CUDA_PHYSICS"] = "0"
        gjk_jax = jax.jit(lambda pp, op, oq, oa: compute_entity_distances(pp, op, oq, oa, cfg))
        gjk_cu = jax.jit(lambda pp, op, oq, oa: compute_entity_distances_cuda(pp, op, oq, oa, cfg))

        max_surf_diff = 0.0
        max_cent_diff = 0.0
        key = jax.random.PRNGKey(123)
        for s in range(10):
            key, k1, k2, k3, k4 = jax.random.split(key, 5)
            pp = jax.random.uniform(k1, (1, 3), minval=1.5, maxval=5.5, dtype=jnp.float32)
            op = jax.random.uniform(k2, (24, 3), minval=1.5, maxval=5.5, dtype=jnp.float32)
            oq = jax.random.normal(k3, (24, 4), dtype=jnp.float32)
            oq = oq / jnp.linalg.norm(oq, axis=-1, keepdims=True)
            oa = jax.random.uniform(k4, (24,), dtype=jnp.float32) > (0.2 if s < 7 else 0.0)
            s_j, c_j = gjk_jax(pp, op, oq, oa)
            s_c, c_c = gjk_cu(pp, op, oq, oa)
            max_surf_diff = max(max_surf_diff, float(jnp.max(jnp.abs(s_j - s_c))))
            max_cent_diff = max(max_cent_diff, float(jnp.max(jnp.abs(c_j - c_c))))

        for pname in list(PROBE_NAMES)[:6]:
            t = get_probe_task(pname, cfg=cfg)
            ps = b.init_physics(t, cfg)
            s_j, c_j = gjk_jax(ps.player_pos, ps.obj_pos, ps.obj_quat, t.init_obj_active)
            s_c, c_c = gjk_cu(ps.player_pos, ps.obj_pos, ps.obj_quat, t.init_obj_active)
            max_surf_diff = max(max_surf_diff, float(jnp.max(jnp.abs(s_j - s_c))))
            max_cent_diff = max(max_cent_diff, float(jnp.max(jnp.abs(c_j - c_c))))

        assert max_surf_diff < 1e-4, f"GJK surface distance max diff {max_surf_diff} >= 1e-4"
        assert max_cent_diff < 1e-4, f"GJK center distance max diff {max_cent_diff} >= 1e-4"

        # 2. Physics step parity across settling, ramps, grab/hold/throw, frozen, push
        os.environ["XLAND_USE_CUDA_PHYSICS"] = "0"
        step_jax = jax.jit(
            lambda ps, t, oa, of, y, p, a, h: b.step_physics(ps, t, oa, of, y, p, a, h, cfg)
        )
        step_cu = jax.jit(
            lambda ps, t, oa, of, y, p, a, h: step_physics_cuda(
                ps, t, oa, of, y, p, a, h, cfg,
                micro_substeps=b.micro_substeps,
                pgs_iters=b.pgs_iters,
            )
        )

        # 2a. Free-fall settling + stacking + plateau (20 steps)
        t_set = _empty_task(cfg, spawn_pos=(2.0, 2.0, 0.85))
        t_set = t_set.replace(
            topology=t_set.topology.replace(
                box_pos=t_set.topology.box_pos.at[0].set(jnp.array([10.0, 6.0, 0.5], jnp.float32)),
                box_size=t_set.topology.box_size.at[0].set(jnp.array([2.0, 2.0, 0.5], jnp.float32)),
                box_active=t_set.topology.box_active.at[0].set(True),
            ),
            init_obj_pos=t_set.init_obj_pos
            .at[0].set(jnp.array([5.0, 5.0, 0.45], jnp.float32))
            .at[1].set(jnp.array([5.0, 5.0, 1.15], jnp.float32))
            .at[7].set(jnp.array([6.5, 5.0, 0.45], jnp.float32))
            .at[14].set(jnp.array([7.5, 5.0, 0.45], jnp.float32))
            .at[19].set(jnp.array([5.0, 7.5, 0.90], jnp.float32)),
            init_obj_active=t_set.init_obj_active
            .at[0].set(True).at[1].set(True).at[7].set(True).at[14].set(True).at[19].set(True),
        )
        ps_j = b.init_physics(t_set, cfg)
        ps_c = b.init_physics(t_set, cfg)
        hj = hc = jnp.int32(-1)
        for _ in range(20):
            ps_j, hj, hdj, hfj, sj = step_jax(
                ps_j, t_set, t_set.init_obj_active, t_set.init_obj_frozen,
                jnp.float32(0.0), jnp.float32(0.0), _idle_action(), hj,
            )
            ps_c, hc, hdc, hfc, sc = step_cu(
                ps_c, t_set, t_set.init_obj_active, t_set.init_obj_frozen,
                jnp.float32(0.0), jnp.float32(0.0), _idle_action(), hc,
            )
        assert float(jnp.max(jnp.abs(ps_j.player_pos - ps_c.player_pos))) < 1e-4
        assert float(jnp.max(jnp.abs(ps_j.obj_pos - ps_c.obj_pos))) < 1e-4
        assert float(jnp.max(jnp.abs(sj - sc))) < 1e-4

        # 2b. Ramp climb + jump + grab/carry/throw/frozen (20 steps)
        t_g = _empty_task(cfg, spawn_pos=(4.0, 6.0, 0.6))
        t_g = t_g.replace(
            topology=t_g.topology.replace(
                ramp_pos=t_g.topology.ramp_pos.at[0].set(jnp.array([9.0, 6.0, 0.5], jnp.float32)),
                ramp_size=t_g.topology.ramp_size.at[0].set(jnp.array([1.5, 0.75, 0.5], jnp.float32)),
                ramp_active=t_g.topology.ramp_active.at[0].set(True),
            ),
            init_obj_pos=t_g.init_obj_pos
            .at[0].set(jnp.array([5.5, 6.0, 0.30], jnp.float32))
            .at[7].set(jnp.array([7.0, 6.0, 0.30], jnp.float32))
            .at[14].set(jnp.array([7.8, 6.0, 0.30], jnp.float32)),
            init_obj_active=t_g.init_obj_active.at[0].set(True).at[7].set(True).at[14].set(True),
            init_obj_frozen=t_g.init_obj_frozen.at[14].set(True),
        )
        ps_j = b.init_physics(t_g, cfg)
        ps_c = b.init_physics(t_g, cfg)
        hj = hc = jnp.int32(-1)
        pitches = [-0.40] * 4 + [0.0] * 6 + [0.10] + [0.0] * 9
        acts = (
            [jnp.array([0, 0, 2, 1, 0, 1], jnp.int32)] * 4
            + [_walk_fwd_action()] * 6
            + [jnp.array([0, 0, 2, 1, 0, 3], jnp.int32)]
            + [_walk_fwd_action(jump=1)]
            + [_walk_fwd_action()] * 8
        )
        for pitch_i, act_i in zip(pitches, acts):
            ps_j, hj, hdj, hfj, sj = step_jax(
                ps_j, t_g, t_g.init_obj_active, t_g.init_obj_frozen,
                jnp.float32(0.0), jnp.float32(pitch_i), act_i, hj,
            )
            ps_c, hc, hdc, hfc, sc = step_cu(
                ps_c, t_g, t_g.init_obj_active, t_g.init_obj_frozen,
                jnp.float32(0.0), jnp.float32(pitch_i), act_i, hc,
            )
            assert int(hj) == int(hc)
            assert abs(float(hdj) - float(hdc)) < 1e-4
            assert abs(float(hfj) - float(hfc)) < 1e-4
        assert float(jnp.max(jnp.abs(ps_j.player_pos - ps_c.player_pos))) < 1e-3
        assert float(jnp.max(jnp.abs(ps_j.obj_pos - ps_c.obj_pos))) < 1e-3
        assert float(jnp.max(jnp.abs(sj - sc))) < 1e-3

        # 2c. Batched vmap parity over B=16 scenes
        B = 16
        bt = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x[None, ...], (B,) + x.shape).copy(), t_set)
        bps = jax.vmap(lambda tk: b.init_physics(tk, cfg))(bt)
        yaws_b = jnp.linspace(-1.0, 1.0, B, dtype=jnp.float32)
        pitches_b = jnp.zeros((B,), dtype=jnp.float32)
        acts_b = jnp.broadcast_to(_walk_fwd_action()[None, :], (B, 6))
        held_b = jnp.full((B,), -1, dtype=jnp.int32)
        os.environ["XLAND_USE_CUDA_PHYSICS"] = "0"
        res_j = jax.jit(jax.vmap(lambda ps, tk, oa, of, y, p, a, h: b.step_physics(ps, tk, oa, of, y, p, a, h, cfg)))(
            bps, bt, bt.init_obj_active, bt.init_obj_frozen, yaws_b, pitches_b, acts_b, held_b
        )
        os.environ["XLAND_USE_CUDA_PHYSICS"] = "1"
        res_c = jax.jit(jax.vmap(lambda ps, tk, oa, of, y, p, a, h: b.step_physics(ps, tk, oa, of, y, p, a, h, cfg)))(
            bps, bt, bt.init_obj_active, bt.init_obj_frozen, yaws_b, pitches_b, acts_b, held_b
        )
        assert float(jnp.max(jnp.abs(res_j[0].player_pos - res_c[0].player_pos))) < 1e-4
        assert float(jnp.max(jnp.abs(res_j[0].obj_pos - res_c[0].obj_pos))) < 1e-4
        assert float(jnp.max(jnp.abs(res_j[4] - res_c[4]))) < 1e-4
    finally:
        if prev_flag is None:
            os.environ.pop("XLAND_USE_CUDA_PHYSICS", None)
        else:
            os.environ["XLAND_USE_CUDA_PHYSICS"] = prev_flag


def test_t18_no_prop_flying_on_held_object() -> None:
    """Holding an object, pitching straight down (-1.4 rad), and spamming jump must NOT prop-fly."""
    import os

    cfg = EnvConfig()
    b = JAXPhysicsBackend(cfg=cfg)
    t = _empty_task(cfg, spawn_pos=(5.0, 5.0, 0.6))
    t = t.replace(
        init_obj_pos=t.init_obj_pos.at[7].set(jnp.array([5.8, 5.0, 0.30], dtype=jnp.float32)),
        init_obj_active=t.init_obj_active.at[7].set(True),
    )

    def _run_attempt(use_cuda: bool) -> tuple[float, int]:
        prev = os.environ.get("XLAND_USE_CUDA_PHYSICS")
        try:
            os.environ["XLAND_USE_CUDA_PHYSICS"] = "1" if use_cuda else "0"
            step_fn = jax.jit(
                lambda ps, oa, of, y, p, a, h: b.step_physics(ps, t, oa, of, y, p, a, h, cfg)
            )
            ps = b.init_physics(t, cfg)
            held = jnp.int32(-1)
            # First grab sphere 7 while pitching down toward it
            grab_act = jnp.array([0, 0, 2, 1, 0, 1], dtype=jnp.int32)
            for _ in range(3):
                ps, held, _, _, _ = step_fn(
                    ps, t.init_obj_active, t.init_obj_frozen,
                    jnp.float32(0.0), jnp.float32(-0.45), grab_act, held,
                )
            assert int(held) == 7, f"Expected to grab sphere 7, got held={int(held)}"

            # Now pitch straight down (-1.4 rad) and spam jump+hold for 40 agent steps
            fly_act = jnp.array([0, 0, 2, 1, 1, 1], dtype=jnp.int32)
            max_z = float(ps.player_pos[0, 2])
            for _ in range(40):
                ps, held, _, _, _ = step_fn(
                    ps, t.init_obj_active, t.init_obj_frozen,
                    jnp.float32(0.0), jnp.float32(-1.4), fly_act, held,
                )
                max_z = max(max_z, float(ps.player_pos[0, 2]))
            return max_z, int(held)
        finally:
            if prev is None:
                os.environ.pop("XLAND_USE_CUDA_PHYSICS", None)
            else:
                os.environ["XLAND_USE_CUDA_PHYSICS"] = prev

    max_z_jax, held_jax = _run_attempt(use_cuda=False)
    assert held_jax == 7, f"Should remain holding sphere 7, got {held_jax}"
    assert max_z_jax <= 1.35, f"Prop-flying detected in JAX physics! max_z={max_z_jax:.3f}m > 1.35m"

    if any(d.platform == "gpu" for d in jax.devices()):
        max_z_cu, held_cu = _run_attempt(use_cuda=True)
        assert held_cu == 7, f"Should remain holding sphere 7 on CUDA, got {held_cu}"
        assert max_z_cu <= 1.35, f"Prop-flying detected in CUDA physics! max_z={max_z_cu:.3f}m > 1.35m"
        assert abs(max_z_jax - max_z_cu) < 1e-3, f"JAX vs CUDA prop-fly max_z mismatch: {max_z_jax} vs {max_z_cu}"


def test_t19_no_jitter_or_spin_after_drop_and_throw() -> None:
    """Dropped or thrown tilted Cube/Sphere/Pyramid/Wall must settle cleanly without perpetual spin/jitter."""
    import numpy as np

    cfg = EnvConfig()
    b = JAXPhysicsBackend(cfg=cfg)
    t = _empty_task(cfg, spawn_pos=(2.0, 2.0, 0.6))
    # Active slots: Cube=0, Sphere=7, Pyramid=14, Wall=19
    slots = (0, 7, 14, 19)
    t = t.replace(
        init_obj_pos=t.init_obj_pos
        .at[0].set(jnp.array([5.0, 8.0, 0.90], dtype=jnp.float32))
        .at[7].set(jnp.array([7.5, 8.0, 0.90], dtype=jnp.float32))
        .at[14].set(jnp.array([10.0, 8.0, 0.90], dtype=jnp.float32))
        .at[19].set(jnp.array([12.5, 8.0, 1.35], dtype=jnp.float32)),
        init_obj_active=t.init_obj_active
        .at[0].set(True).at[7].set(True).at[14].set(True).at[19].set(True),
    )
    step_fn = jax.jit(
        lambda ps, act: b.step_physics(
            ps, t, t.init_obj_active, t.init_obj_frozen,
            jnp.float32(0.0), jnp.float32(0.0), act, jnp.int32(-1), cfg,
        )
    )

    q_tilt = np.array([0.95, 0.2, 0.2, 0.1], dtype=np.float32)
    q_tilt /= np.linalg.norm(q_tilt)
    for label, v_init, w_init in [
        ("drop_tilted", [0.5, 0.0, 0.0], [0.5, 0.3, 0.2]),
        ("throw_tilted", [6.0, 0.0, 1.5], [1.0, 0.5, 0.5]),
    ]:
        ps = b.init_physics(t, cfg)
        ov = np.zeros((24, 3), dtype=np.float32)
        ow = np.zeros((24, 3), dtype=np.float32)
        oq = np.asarray(ps.obj_quat, dtype=np.float32).copy()
        for idx in slots:
            ov[idx] = v_init
            ow[idx] = w_init
            oq[idx] = q_tilt
        ps = ps.replace(
            obj_vel=jnp.asarray(ov),
            obj_angvel=jnp.asarray(ow),
            obj_quat=jnp.asarray(oq),
        )
        zs = []
        qs = []
        for _ in range(50):  # ~6.7s at 7.5 Hz
            ps, _, _, _, _ = step_fn(ps, _idle_action())
            zs.append([float(ps.obj_pos[idx, 2]) for idx in slots])
            qs.append([np.asarray(ps.obj_quat[idx], dtype=np.float32) for idx in slots])
        zs_arr = np.asarray(zs, dtype=np.float32)
        qs_arr = np.asarray(qs, dtype=np.float64)
        for k, idx in enumerate(slots):
            v_end = float(jnp.linalg.norm(ps.obj_vel[idx]))
            w_end = float(jnp.linalg.norm(ps.obj_angvel[idx]))
            z_std = float(np.std(zs_arr[30:, k]))
            # Verify ZERO silent quaternion drift using exact float64 arctan2 angle
            dq_diff = np.linalg.norm(qs_arr[31:, k] - qs_arr[30:-1, k], axis=-1)
            dq_sum = np.linalg.norm(qs_arr[31:, k] + qs_arr[30:-1, k], axis=-1)
            max_dtheta = float(np.max(2.0 * np.arctan2(np.minimum(dq_diff, dq_sum), np.maximum(dq_diff, dq_sum))))
            assert v_end < 0.05, f"{label} slot {idx} still moving: v={v_end:.4f}"
            assert w_end < 0.10, f"{label} slot {idx} still spinning: w={w_end:.4f}"
            assert z_std < 1e-3, f"{label} slot {idx} still jittering in Z: std={z_std:.5f}"
            assert max_dtheta < 1e-4, f"{label} slot {idx} silently rotating: max_dtheta={max_dtheta:.5f} rad/step"



