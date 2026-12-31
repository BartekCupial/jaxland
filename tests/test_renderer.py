"""Unit, JAX-transform, LOS, and visual sample tests for Milestone M3 (`renderer`)."""

from __future__ import annotations

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from xland_jax.config import EnvConfig
from xland_jax.renderer import (
    CUBE_HALF_EXTENTS,
    DEFAULT_PLAYER_HEIGHT,
    DEFAULT_PLAYER_RADIUS,
    PYRAMID_HALF_BASE,
    PYRAMID_HALF_HEIGHT,
    SPHERE_RADIUS,
    T_MISS,
    WALL_HALF_EXTENTS,
    check_line_of_sight,
    intersect_aabb,
    intersect_aabb_hit,
    intersect_capsule,
    intersect_capsule_hit,
    intersect_convex_5planes,
    intersect_convex_5planes_hit,
    intersect_obb,
    intersect_obb_hit,
    intersect_sphere,
    intersect_sphere_hit,
    pyramid_planes_world,
    ramp_planes_world,
    render_rgb,
    render_top_down,
    safe_quat_to_mat,
)
from xland_jax.types import (
    COLOR_BLACK,
    COLOR_NONE,
    COLOR_PURPLE,
    COLOR_YELLOW,
    SHAPE_CUBE,
    SHAPE_HIDDEN_RULE,
    SHAPE_NONE,
    SHAPE_PYRAMID,
    SHAPE_SPHERE,
    SHAPE_WALL,
    WorldTopology,
)


def _empty_scene(cfg: EnvConfig | None = None):
    if cfg is None:
        cfg = EnvConfig()
    topo = WorldTopology.zeros(cfg)
    n = cfg.max_objects
    obj_pos = jnp.full((n, 3), -50.0, dtype=jnp.float32)
    obj_quat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (n, 4)).copy()
    obj_shape = jnp.zeros((n,), dtype=jnp.int32)
    obj_color = jnp.zeros((n,), dtype=jnp.int32)
    obj_active = jnp.zeros((n,), dtype=jnp.bool_)
    return topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active


def _build_rich_arena(cfg: EnvConfig | None = None):
    """Build a multi-elevation 11x11 arena with perimeter walls, ramps, and all shapes/colors."""
    if cfg is None:
        cfg = EnvConfig()
    topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active = _empty_scene(cfg)

    box_pos = np.full((cfg.max_terrain_boxes, 3), -100.0, dtype=np.float32)
    box_size = np.zeros((cfg.max_terrain_boxes, 3), dtype=np.float32)
    box_active = np.zeros((cfg.max_terrain_boxes,), dtype=bool)

    def add_box(idx: int, cx: float, cy: float, cz: float, hx: float, hy: float, hz: float):
        box_pos[idx] = [cx, cy, cz]
        box_size[idx] = [hx, hy, hz]
        box_active[idx] = True

    # Base Level 0 floor covering [0, 16.5] x [0, 16.5] (top at z = 0.0)
    add_box(0, 8.25, 8.25, -0.25, 8.25, 8.25, 0.25)
    # Level 1 platform (top at z = 1.0) on far +X side
    add_box(1, 13.5, 5.25, 0.5, 3.0, 5.25, 0.5)
    # Level 2 platform (top at z = 2.0) in +X/+Y corner
    add_box(2, 13.5, 13.5, 1.0, 3.0, 3.0, 1.0)
    # Level 3 high plateau (top at z = 3.0) in -X/+Y corner
    add_box(3, 3.75, 13.5, 1.5, 3.75, 3.0, 1.5)
    # Interior divider wall on floor
    add_box(4, 7.5, 11.5, 0.75, 0.25, 2.25, 0.75)

    # Dark charcoal outer perimeter walls (wall_height = 3.5m)
    wh = cfg.wall_height * 0.5
    add_box(5, 8.25, -0.25, wh, 8.75, 0.25, wh)   # South
    add_box(6, 8.25, 16.75, wh, 8.75, 0.25, wh)   # North
    add_box(7, -0.25, 8.25, wh, 0.25, 8.25, wh)   # West
    add_box(8, 16.75, 8.25, wh, 0.25, 8.25, wh)   # East

    # Ramps connecting levels (ramp_yaw=0 slopes from -hx,-hz to +hx,+hz)
    ramp_pos = np.full((cfg.max_ramps, 3), -100.0, dtype=np.float32)
    ramp_yaw = np.zeros((cfg.max_ramps,), dtype=np.float32)
    ramp_size = np.zeros((cfg.max_ramps, 3), dtype=np.float32)
    ramp_active = np.zeros((cfg.max_ramps,), dtype=bool)

    # Ramp 0: Level 0 -> Level 1 along +X (center x=9.75, y=4.5, z=0.5, half=(0.75, 0.75, 0.5))
    ramp_pos[0] = [9.75, 4.5, 0.5]
    ramp_yaw[0] = 0.0
    ramp_size[0] = [0.75, 0.75, 0.5]
    ramp_active[0] = True

    # Ramp 1: Level 1 -> Level 2 along +Y (yaw=+pi/2)
    ramp_pos[1] = [12.0, 9.75, 1.5]
    ramp_yaw[1] = math.pi * 0.5
    ramp_size[1] = [0.75, 0.75, 0.5]
    ramp_active[1] = True

    topo = topo.replace(
        box_pos=jnp.asarray(box_pos),
        box_size=jnp.asarray(box_size),
        box_active=jnp.asarray(box_active),
        ramp_pos=jnp.asarray(ramp_pos),
        ramp_yaw=jnp.asarray(ramp_yaw),
        ramp_size=jnp.asarray(ramp_size),
        ramp_active=jnp.asarray(ramp_active),
        spawn_pos=jnp.array([2.5, 5.25, 0.6], dtype=jnp.float32),
    )

    o_pos = np.array(obj_pos)
    o_quat = np.array(obj_quat)
    o_shape = np.array(obj_shape)
    o_color = np.array(obj_color)
    o_active = np.array(obj_active)

    def set_obj(idx: int, shape: int, color: int, pos: list[float], yaw: float = 0.0):
        o_pos[idx] = pos
        o_quat[idx] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
        o_shape[idx] = shape
        o_color[idx] = color
        o_active[idx] = True

    # Visible objects in front of player at (2.5, 5.25, 0.6) facing +X (yaw=0)
    set_obj(0, SHAPE_CUBE, COLOR_PURPLE, [5.8, 5.25, 0.30], yaw=0.45)
    set_obj(1, SHAPE_SPHERE, COLOR_YELLOW, [6.2, 6.5, 0.30])
    set_obj(2, SHAPE_PYRAMID, COLOR_BLACK, [5.6, 3.9, 0.30], yaw=0.35)
    set_obj(3, SHAPE_CUBE, COLOR_BLACK, [7.2, 4.3, 0.30], yaw=-0.4)
    set_obj(4, SHAPE_PYRAMID, COLOR_PURPLE, [7.5, 6.4, 0.30], yaw=0.2)
    set_obj(5, SHAPE_SPHERE, COLOR_BLACK, [8.4, 5.4, 0.30])
    set_obj(6, SHAPE_WALL, COLOR_YELLOW, [8.8, 7.2, 0.75], yaw=0.25)
    # Object atop Level 1 & Level 2 plateaus
    set_obj(7, SHAPE_CUBE, COLOR_YELLOW, [13.0, 5.0, 1.30], yaw=0.3)
    set_obj(8, SHAPE_PYRAMID, COLOR_YELLOW, [13.5, 13.5, 2.30], yaw=0.0)

    return (
        topo,
        jnp.asarray(o_pos),
        jnp.asarray(o_quat),
        jnp.asarray(o_shape),
        jnp.asarray(o_color),
        jnp.asarray(o_active),
    )


# =============================================================================
# 1. Analytical Primitive Intersection Tests
# =============================================================================
def test_safe_quat_to_mat_and_zero_fallback():
    mat_id = safe_quat_to_mat(jnp.array([0.0, 0.0, 0.0, 0.0], dtype=jnp.float32))
    assert np.allclose(np.asarray(mat_id), np.eye(3), atol=1e-6)

    # 90-degree rotation around +Z: [cos(45), 0, 0, sin(45)]
    q_z90 = jnp.array([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)], dtype=jnp.float32)
    mat_z90 = safe_quat_to_mat(q_z90)
    v_rot = mat_z90 @ jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
    assert np.allclose(np.asarray(v_rot), [0.0, 1.0, 0.0], atol=1e-5)

    # Finite gradient at zero quaternion
    grad_fn = jax.grad(lambda q: jnp.sum(safe_quat_to_mat(q) ** 2))
    g = grad_fn(jnp.array([0.0, 0.0, 0.0, 0.0], dtype=jnp.float32))
    assert np.all(np.isfinite(np.asarray(g)))


def test_intersect_aabb_and_obb_axis_aligned_and_zero_dirs():
    pos = jnp.array([5.0, 0.0, 0.0], dtype=jnp.float32)
    half = jnp.array([0.5, 1.0, 1.5], dtype=jnp.float32)

    # Zero ray-dir components along Y and Z
    o = jnp.array([0.0, 0.0, 0.0], dtype=jnp.float32)
    d = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
    t, n, hit = intersect_aabb(o, d, pos, half)
    assert bool(hit)
    assert np.isclose(float(t), 4.5, atol=1e-5)
    assert np.allclose(np.asarray(n), [-1.0, 0.0, 0.0], atol=1e-5)
    assert bool(intersect_aabb_hit(o, d, pos, half))

    # Parallel ray outside slab along Y -> miss, finite T_MISS
    o_miss = jnp.array([0.0, 1.5, 0.0], dtype=jnp.float32)
    t_m, n_m, hit_m = intersect_aabb(o_miss, d, pos, half)
    assert not bool(hit_m)
    assert float(t_m) == T_MISS
    assert np.all(np.isfinite(np.asarray(n_m)))

    # OBB rotated 90 deg around +Z swaps local X (0.5) and Y (1.0) extents
    q_z90 = jnp.array([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)], dtype=jnp.float32)
    t_obb, n_obb, hit_obb = intersect_obb(o, d, pos, q_z90, half)
    assert bool(hit_obb)
    assert np.isclose(float(t_obb), 4.0, atol=1e-5)
    assert np.allclose(np.asarray(n_obb), [-1.0, 0.0, 0.0], atol=1e-5)
    assert bool(intersect_obb_hit(o, d, pos, q_z90, half))


def test_intersect_sphere_grazing_inside_and_grad():
    center = jnp.array([4.0, 0.0, 0.0], dtype=jnp.float32)
    radius = 0.5

    # Head-on hit
    o = jnp.array([0.0, 0.0, 0.0], dtype=jnp.float32)
    d = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
    t, n, hit = intersect_sphere(o, d, center, radius)
    assert bool(hit)
    assert np.isclose(float(t), 3.5, atol=1e-5)
    assert np.allclose(np.asarray(n), [-1.0, 0.0, 0.0], atol=1e-5)

    # Exact grazing tangent (disc == 0)
    o_graze = jnp.array([0.0, 0.5, 0.0], dtype=jnp.float32)
    t_g, n_g, hit_g = intersect_sphere(o_graze, d, center, radius)
    assert bool(hit_g)
    assert np.isclose(float(t_g), 4.0, atol=1e-5)
    assert np.allclose(np.asarray(n_g), [0.0, 1.0, 0.0], atol=1e-5)
    assert bool(intersect_sphere_hit(o_graze, d, center, radius))

    # Finite grad right at grazing tangent
    grad_t = jax.grad(lambda y: intersect_sphere(jnp.array([0.0, y, 0.0]), d, center, radius)[0])
    assert np.isfinite(float(grad_t(0.5)))

    # Ray starting inside sphere exits forward
    t_in, n_in, hit_in = intersect_sphere(center, d, center, radius)
    assert bool(hit_in)
    assert np.isclose(float(t_in), 0.5, atol=1e-5)
    assert np.allclose(np.asarray(n_in), [1.0, 0.0, 0.0], atol=1e-5)


def test_intersect_ramp_5planes_and_yaw():
    ramp_pos = jnp.array([5.0, 0.0, 0.5], dtype=jnp.float32)
    ramp_size = jnp.array([1.0, 1.0, 0.5], dtype=jnp.float32)

    # At yaw=0, shooting straight down at center (5.0, 0.0) hits slope at z=0.5
    normals, dists = ramp_planes_world(ramp_pos, jnp.float32(0.0), ramp_size)
    o_down = jnp.array([5.0, 0.0, 5.0], dtype=jnp.float32)
    d_down = jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32)
    t, n, hit = intersect_convex_5planes(o_down, d_down, normals, dists)
    assert bool(hit)
    assert np.isclose(float(t), 4.5, atol=1e-5)
    expected_n = np.array([-0.5, 0.0, 1.0]) / math.sqrt(1.25)
    assert np.allclose(np.asarray(n), expected_n, atol=1e-5)
    assert bool(intersect_convex_5planes_hit(o_down, d_down, normals, dists))

    # Shooting down at low-side half (x=4.5) hits slope at z=0.25; high-side (x=5.5) at z=0.75
    t_low, _, hit_low = intersect_convex_5planes(
        jnp.array([4.5, 0.0, 5.0], dtype=jnp.float32), d_down, normals, dists
    )
    t_high, _, hit_high = intersect_convex_5planes(
        jnp.array([5.5, 0.0, 5.0], dtype=jnp.float32), d_down, normals, dists
    )
    assert bool(hit_low) and bool(hit_high)
    assert np.isclose(float(t_low), 4.75, atol=1e-5)
    assert np.isclose(float(t_high), 4.25, atol=1e-5)

    # Back face (+X at x=6.0)
    t_back, n_back, hit_back = intersect_convex_5planes(
        jnp.array([8.0, 0.0, 0.5], dtype=jnp.float32),
        jnp.array([-1.0, 0.0, 0.0], dtype=jnp.float32),
        normals,
        dists,
    )
    assert bool(hit_back)
    assert np.isclose(float(t_back), 2.0, atol=1e-5)
    assert np.allclose(np.asarray(n_back), [1.0, 0.0, 0.0], atol=1e-5)

    # Rotated yaw = pi/2: high end shifts to +Y (5.0, +0.5)
    normals_y, dists_y = ramp_planes_world(ramp_pos, jnp.float32(math.pi * 0.5), ramp_size)
    t_rot, _, hit_rot = intersect_convex_5planes(
        jnp.array([5.0, 0.5, 5.0], dtype=jnp.float32), d_down, normals_y, dists_y
    )
    assert bool(hit_rot)
    assert np.isclose(float(t_rot), 4.25, atol=1e-5)


def test_intersect_pyramid_5planes_and_quat():
    pos = jnp.array([3.0, 0.0, 0.3], dtype=jnp.float32)
    q_id = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    normals, dists = pyramid_planes_world(pos, q_id, PYRAMID_HALF_BASE, PYRAMID_HALF_HEIGHT)

    # Ray straight down onto apex (3.0, 0.0) hits at z = 0.6 -> t = 4.4 from z=5.0
    t_apex, _, hit_apex = intersect_convex_5planes(
        jnp.array([3.0, 0.0, 5.0], dtype=jnp.float32),
        jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32),
        normals,
        dists,
    )
    assert bool(hit_apex)
    assert np.isclose(float(t_apex), 4.4, atol=1e-4)

    # Ray from -X hitting slanted -X face at center height z=0.3 (halfway up -> x = 3.0 - 0.15 = 2.85)
    t_side, n_side, hit_side = intersect_convex_5planes(
        jnp.array([0.0, 0.0, 0.3], dtype=jnp.float32),
        jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32),
        normals,
        dists,
    )
    assert bool(hit_side)
    assert np.isclose(float(t_side), 2.85, atol=1e-4)
    assert float(n_side[0]) < -0.5 and float(n_side[2]) > 0.2

    # Base (-Z) from underneath
    t_base, n_base, hit_base = intersect_convex_5planes(
        jnp.array([3.0, 0.0, -2.0], dtype=jnp.float32),
        jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32),
        normals,
        dists,
    )
    assert bool(hit_base)
    assert np.isclose(float(t_base), 2.0, atol=1e-5)
    assert np.allclose(np.asarray(n_base), [0.0, 0.0, -1.0], atol=1e-5)


def test_intersect_capsule_outside_vertical_and_inside_eye():
    center = jnp.array([2.0, 2.0, 0.6], dtype=jnp.float32)

    # Outside horizontal hit onto cylinder wall
    t_cyl, n_cyl, hit_cyl = intersect_capsule(
        jnp.array([0.0, 2.0, 0.6], dtype=jnp.float32),
        jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32),
        center,
        DEFAULT_PLAYER_RADIUS,
        DEFAULT_PLAYER_HEIGHT,
    )
    assert bool(hit_cyl)
    assert np.isclose(float(t_cyl), 2.0 - 0.35, atol=1e-5)
    assert np.allclose(np.asarray(n_cyl), [-1.0, 0.0, 0.0], atol=1e-5)

    # Vertical ray straight down onto top cap (z = 1.2) from z = 5.0
    t_top, n_top, hit_top = intersect_capsule(
        jnp.array([2.0, 2.0, 5.0], dtype=jnp.float32),
        jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32),
        center,
        DEFAULT_PLAYER_RADIUS,
        DEFAULT_PLAYER_HEIGHT,
    )
    assert bool(hit_top)
    assert np.isclose(float(t_top), 3.8, atol=1e-5)
    assert np.allclose(np.asarray(n_top), [0.0, 0.0, 1.0], atol=1e-5)

    # Ray starting inside top hemisphere (eye_pos at z=0.95) shooting straight down exits at bottom z=0.0 (t=0.95)
    eye = jnp.array([2.0, 2.0, 0.95], dtype=jnp.float32)
    t_exit, n_exit, hit_exit = intersect_capsule(
        eye,
        jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32),
        center,
        DEFAULT_PLAYER_RADIUS,
        DEFAULT_PLAYER_HEIGHT,
    )
    assert bool(hit_exit)
    assert np.isclose(float(t_exit), 0.95, atol=1e-5)
    assert np.allclose(np.asarray(n_exit), [0.0, 0.0, -1.0], atol=1e-5)
    assert bool(intersect_capsule_hit(eye, jnp.array([0.0, 0.0, -1.0]), center))


# =============================================================================
# 2. Inactive / Sentinel Filtering & render_rgb Tests
# =============================================================================
def test_inactive_and_sentinel_filtering():
    cfg = EnvConfig()
    topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active = _empty_scene(cfg)

    # Place an inactive cube, an active SHAPE_NONE, an active SHAPE_HIDDEN_RULE, and a parked z=-50 cube
    # right in front of the camera -> ALL must be ignored (only sky gradient rendered)!
    p_pos = jnp.array([4.0, 4.0, 0.6], dtype=jnp.float32)
    o_pos = np.array(obj_pos)
    o_shape = np.array(obj_shape)
    o_color = np.array(obj_color)
    o_active = np.array(obj_active)

    o_pos[0] = [6.0, 4.0, 0.95]
    o_shape[0] = SHAPE_CUBE
    o_color[0] = COLOR_PURPLE
    o_active[0] = False  # inactive

    o_pos[1] = [6.0, 4.0, 0.95]
    o_shape[1] = SHAPE_NONE
    o_color[1] = COLOR_YELLOW
    o_active[1] = True  # SHAPE_NONE

    o_pos[2] = [6.0, 4.0, 0.95]
    o_shape[2] = SHAPE_HIDDEN_RULE
    o_color[2] = COLOR_PURPLE
    o_active[2] = True  # non-physical token

    o_pos[3] = [6.0, 4.0, -50.0]
    o_shape[3] = SHAPE_CUBE
    o_color[3] = COLOR_YELLOW
    o_active[3] = True  # parked below -20m

    # Also inactive box & inactive ramp right in front
    b_pos = np.array(topo.box_pos)
    b_size = np.array(topo.box_size)
    b_pos[0] = [6.0, 4.0, 0.95]
    b_size[0] = [1.0, 1.0, 1.0]
    topo = topo.replace(box_pos=jnp.asarray(b_pos), box_size=jnp.asarray(b_size))

    img_filtered = render_rgb(
        topo,
        jnp.asarray(o_pos),
        obj_quat,
        jnp.asarray(o_shape),
        jnp.asarray(o_color),
        jnp.asarray(o_active),
        p_pos,
        0.0,
        0.0,
    )
    img_empty = render_rgb(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active, p_pos, 0.0, 0.0)
    assert np.array_equal(np.asarray(img_filtered), np.asarray(img_empty))


def test_render_rgb_camera_orientation_and_player_pos_shapes():
    cfg = EnvConfig()
    topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active = _empty_scene(cfg)

    # Yellow cube on +X, Purple cube on +Y
    o_pos = np.array(obj_pos)
    o_shape = np.array(obj_shape)
    o_color = np.array(obj_color)
    o_active = np.array(obj_active)

    o_pos[0] = [7.0, 4.0, 0.95]
    o_shape[0] = SHAPE_CUBE
    o_color[0] = COLOR_YELLOW
    o_active[0] = True

    o_pos[1] = [4.0, 7.0, 0.95]
    o_shape[1] = SHAPE_CUBE
    o_color[1] = COLOR_PURPLE
    o_active[1] = True

    p_pos_3 = jnp.array([4.0, 4.0, 0.6], dtype=jnp.float32)
    p_pos_13 = p_pos_3[None, :]

    img_x = render_rgb(
        topo, jnp.asarray(o_pos), obj_quat, jnp.asarray(o_shape), jnp.asarray(o_color), jnp.asarray(o_active),
        p_pos_3, 0.0, 0.0,
    )
    img_x_13 = render_rgb(
        topo, jnp.asarray(o_pos), obj_quat, jnp.asarray(o_shape), jnp.asarray(o_color), jnp.asarray(o_active),
        p_pos_13, 0.0, 0.0,
    )
    assert img_x.dtype == jnp.uint8
    assert img_x.shape == (72, 96, 3)
    assert np.array_equal(np.asarray(img_x), np.asarray(img_x_13))

    # Center pixel at yaw=0 sees Yellow (+X): R > B, G > B
    c_x = np.asarray(img_x[36, 48], dtype=np.int32)
    assert c_x[0] > c_x[2] + 50 and c_x[1] > c_x[2] + 50

    # Center pixel at yaw=pi/2 sees Purple (+Y): B > G, R > G
    img_y = render_rgb(
        topo, jnp.asarray(o_pos), obj_quat, jnp.asarray(o_shape), jnp.asarray(o_color), jnp.asarray(o_active),
        p_pos_3, math.pi * 0.5, 0.0,
    )
    c_y = np.asarray(img_y[36, 48], dtype=np.int32)
    assert c_y[2] > c_y[1] + 40 and c_y[0] > c_y[1] + 20

    # Pitch up toward +Z sky (+1.15 rad): sky-blue gradient (B > R) and darker/bluer near zenith (row 0)
    img_sky = render_rgb(
        topo, jnp.asarray(o_pos), obj_quat, jnp.asarray(o_shape), jnp.asarray(o_color), jnp.asarray(o_active),
        p_pos_3, 0.0, 1.15,
    )
    sky_np = np.asarray(img_sky, dtype=np.int32)
    assert np.all(sky_np[:, :, 2] > sky_np[:, :, 0])
    assert int(sky_np[0, 48, 0]) < int(sky_np[71, 48, 0])


def test_render_rgb_black_facets_shadows_crosshair_and_resolutions():
    topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active = _build_rich_arena()
    p_pos = jnp.array([2.5, 5.25, 0.6], dtype=jnp.float32)

    # Check Black pyramid/cube has visible facet contrast (not flat #000000)
    img_black_only = render_rgb(
        topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active,
        jnp.array([4.0, 3.9, 0.6], dtype=jnp.float32), 0.0, -0.1,
        height=72, width=96, shadows=True,
    )
    center_crop = np.asarray(img_black_only[20:55, 30:66], dtype=np.float32)
    assert np.std(center_crop) > 5.0
    assert np.min(center_crop) > 10.0  # crisp dark charcoal, not pure 0

    # Shadows on vs shadows off produces darker shadow pixels on the floor
    img_sh_on = render_rgb(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active, p_pos, 0.0, -0.08, shadows=True)
    img_sh_off = render_rgb(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active, p_pos, 0.0, -0.08, shadows=False)
    diff_sh = np.asarray(img_sh_off, dtype=np.int32) - np.asarray(img_sh_on, dtype=np.int32)
    assert np.max(diff_sh) > 25
    assert np.min(diff_sh) >= -1

    # Crosshair & held_obj_idx alter center/tether/rim pixels
    img_plain = render_rgb(
        topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active, p_pos, 0.0, -0.05,
        height=120, width=160, show_crosshair=False, held_obj_idx=-1,
    )
    img_hud = render_rgb(
        topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active, p_pos, 0.0, -0.05,
        height=120, width=160, show_crosshair=True, held_obj_idx=0,
    )
    assert not np.array_equal(np.asarray(img_plain), np.asarray(img_hud))

    # Multi-resolution checks: 360x480
    img_med = render_rgb(
        topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active, p_pos, 0.0, -0.05,
        height=360, width=480, shadows=True,
    )
    assert img_med.shape == (360, 480, 3) and img_med.dtype == jnp.uint8
    assert np.std(np.asarray(img_med, dtype=np.float32)) > 20.0


def test_render_rgb_jit_and_vmap_batch():
    topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active = _build_rich_arena()
    batch_size = 8

    jitted_render = jax.jit(render_rgb, static_argnames=("height", "width"))
    vmapped_render = jax.jit(
        jax.vmap(
            lambda yaw, pitch, p_pos, shadows, show_ch: render_rgb(
                topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active,
                p_pos, yaw, pitch, height=72, width=96, shadows=shadows,
                held_obj_idx=-1, show_crosshair=show_ch,
            ),
            in_axes=(0, 0, 0, 0, 0),
        )
    )

    # Single jitted call (with traced bool args shadows/show_crosshair!)
    single = jitted_render(
        topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active,
        jnp.array([[2.5, 5.25, 0.6]], dtype=jnp.float32),
        jnp.float32(0.0),
        jnp.float32(0.0),
        height=72,
        width=96,
        shadows=jnp.bool_(True),
        held_obj_idx=jnp.int32(-1),
        show_crosshair=jnp.bool_(False),
    )
    assert single.shape == (72, 96, 3)

    yaws = jnp.linspace(0.0, math.pi, batch_size, dtype=jnp.float32)
    pitches = jnp.linspace(-0.2, 0.4, batch_size, dtype=jnp.float32)
    p_positions = jnp.tile(jnp.array([[2.5, 5.25, 0.6]], dtype=jnp.float32), (batch_size, 1))
    shadows_arr = jnp.array([True, False] * 4, dtype=jnp.bool_)
    ch_arr = jnp.array([False, True] * 4, dtype=jnp.bool_)

    batch_imgs = vmapped_render(yaws, pitches, p_positions, shadows_arr, ch_arr)
    assert batch_imgs.shape == (batch_size, 72, 96, 3)
    assert batch_imgs.dtype == jnp.uint8
    assert not np.array_equal(np.asarray(batch_imgs[0]), np.asarray(batch_imgs[4]))


# =============================================================================
# 3. Top-Down Overview Renderer Tests
# =============================================================================
def test_render_top_down_and_yaw_arrow():
    topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active = _build_rich_arena()
    p_pos = jnp.array([2.5, 5.25, 0.6], dtype=jnp.float32)

    td_0 = jax.jit(render_top_down, static_argnames=("height", "width"))(
        topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active, p_pos, jnp.float32(0.0),
        height=256, width=256,
    )
    td_90 = jax.jit(render_top_down, static_argnames=("height", "width"))(
        topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active, p_pos, jnp.float32(math.pi * 0.5),
        height=256, width=256,
    )
    assert td_0.shape == (256, 256, 3) and td_0.dtype == jnp.uint8
    assert np.std(np.asarray(td_0, dtype=np.float32)) > 20.0

    # Rotating player yaw changes the directional arrow pixels
    diff = np.abs(np.asarray(td_0, dtype=np.int32) - np.asarray(td_90, dtype=np.int32))
    assert np.sum(diff > 30) > 10

    # Blue player marker exists (B >> R on blue core pixels)
    arr0 = np.asarray(td_0, dtype=np.int32)
    blue_pixels = (arr0[:, :, 2] > 180) & (arr0[:, :, 0] < 80)
    assert np.sum(blue_pixels) > 20

    # Empty topology falls back cleanly to [0, 16.5] without NaNs
    empty_topo, e_pos, e_quat, e_shape, e_color, e_active = _empty_scene()
    td_empty = render_top_down(empty_topo, e_pos, e_quat, e_shape, e_color, e_active, p_pos, 0.0)
    assert td_empty.shape == (256, 256, 3) and td_empty.dtype == jnp.uint8


# =============================================================================
# 4. Line-of-Sight (check_line_of_sight) Tests
# =============================================================================
def test_check_line_of_sight_all_occluders_and_ignores():
    cfg = EnvConfig()
    topo, obj_pos, obj_quat, obj_shape, _, obj_active = _empty_scene(cfg)

    # Box at (5, 5, 0.75) half-size (0.5, 1.0, 0.75)
    b_pos = np.array(topo.box_pos)
    b_size = np.array(topo.box_size)
    b_act = np.array(topo.box_active)
    b_pos[0] = [5.0, 5.0, 0.75]
    b_size[0] = [0.5, 1.0, 0.75]
    b_act[0] = True

    # Ramp at (10, 5, 0.5)
    r_pos = np.array(topo.ramp_pos)
    r_size = np.array(topo.ramp_size)
    r_act = np.array(topo.ramp_active)
    r_pos[0] = [10.0, 5.0, 0.5]
    r_size[0] = [0.75, 0.75, 0.5]
    r_act[0] = True

    topo = topo.replace(
        box_pos=jnp.asarray(b_pos),
        box_size=jnp.asarray(b_size),
        box_active=jnp.asarray(b_act),
        ramp_pos=jnp.asarray(r_pos),
        ramp_size=jnp.asarray(r_size),
        ramp_active=jnp.asarray(r_act),
    )

    o_pos = np.array(obj_pos)
    o_shape = np.array(obj_shape)
    o_active = np.array(obj_active)
    # Dynamic wall at (2, 10, 0.75), cube at (5, 10, 0.3), target sphere at (8, 10, 0.3)
    o_pos[0] = [3.5, 10.0, 0.75]
    o_shape[0] = SHAPE_WALL
    o_active[0] = True
    o_pos[1] = [5.5, 10.0, 0.3]
    o_shape[1] = SHAPE_CUBE
    o_active[1] = True
    o_pos[2] = [8.0, 10.0, 0.3]
    o_shape[2] = SHAPE_SPHERE
    o_active[2] = True
    # Extra cube at (13, 13, 0.3) & pyramid at (15, 13, 0.3) with player standing between at (14, 13, 0.6)
    o_pos[3] = [13.0, 13.0, 0.3]
    o_shape[3] = SHAPE_CUBE
    o_active[3] = True
    o_pos[4] = [15.0, 13.0, 0.3]
    o_shape[4] = SHAPE_PYRAMID
    o_active[4] = True

    o_pos_j = jnp.asarray(o_pos)
    o_shape_j = jnp.asarray(o_shape)
    o_active_j = jnp.asarray(o_active)
    player_pos = jnp.array([14.0, 13.0, 0.6], dtype=jnp.float32)

    los_jit = jax.jit(check_line_of_sight)

    # 1. Origin == target -> True
    assert bool(los_jit(topo, o_pos_j, obj_quat, o_shape_j, o_active_j, player_pos,
                        jnp.array([1.0, 1.0, 0.5]), jnp.array([1.0, 1.0, 0.5]), -1, -1))

    # 2. Terrain box blocks ray (3,5,0.5) -> (7,5,0.5)
    assert not bool(los_jit(topo, o_pos_j, obj_quat, o_shape_j, o_active_j, player_pos,
                            jnp.array([3.0, 5.0, 0.5]), jnp.array([7.0, 5.0, 0.5]), -1, -1))
    # Above box (z=2.0) -> True
    assert bool(los_jit(topo, o_pos_j, obj_quat, o_shape_j, o_active_j, player_pos,
                        jnp.array([3.0, 5.0, 2.0]), jnp.array([7.0, 5.0, 2.0]), -1, -1))

    # 3. Ramp blocks ray passing through wedge body (8.5, 5, 0.3) -> (11.5, 5, 0.3)
    assert not bool(los_jit(topo, o_pos_j, obj_quat, o_shape_j, o_active_j, player_pos,
                            jnp.array([8.5, 5.0, 0.3]), jnp.array([11.5, 5.0, 0.3]), -1, -1))

    # 4. Dynamic wall (0) and cube (1) block (2,10,0.3) -> (8,10,0.3), unless ignored
    assert not bool(los_jit(topo, o_pos_j, obj_quat, o_shape_j, o_active_j, player_pos,
                            jnp.array([2.0, 10.0, 0.3]), o_pos_j[2], -1, 2))
    # Ignoring only wall (0): cube (1) still blocks
    assert not bool(los_jit(topo, o_pos_j, obj_quat, o_shape_j, o_active_j, player_pos,
                            jnp.array([4.5, 10.0, 0.3]), o_pos_j[2], 0, 2))
    # Ignoring cube (1) & sphere (2) from (4.5, 10, 0.3) -> clear
    assert bool(los_jit(topo, o_pos_j, obj_quat, o_shape_j, o_active_j, player_pos,
                        jnp.array([4.5, 10.0, 0.3]), o_pos_j[2], 1, 2))

    # 5. Player capsule (idx=24): blocks see(obj3, obj4), ignored for see(player, obj4)
    assert not bool(los_jit(topo, o_pos_j, obj_quat, o_shape_j, o_active_j, player_pos,
                            o_pos_j[3], o_pos_j[4], 3, 4))
    eye_pos = player_pos + jnp.array([0.0, 0.0, 0.35], dtype=jnp.float32)
    assert bool(los_jit(topo, o_pos_j, obj_quat, o_shape_j, o_active_j, player_pos,
                        eye_pos, o_pos_j[4], 24, 4))

    # 6. vmap over multiple query pairs
    origins = jnp.stack([jnp.array([3.0, 5.0, 0.5]), jnp.array([3.0, 5.0, 2.0]), eye_pos])
    targets = jnp.stack([jnp.array([7.0, 5.0, 0.5]), jnp.array([7.0, 5.0, 2.0]), o_pos_j[4]])
    ig_a = jnp.array([-1, -1, 24], dtype=jnp.int32)
    ig_b = jnp.array([-1, -1, 4], dtype=jnp.int32)
    res = jax.vmap(
        lambda o, t, a, b: check_line_of_sight(
            topo, o_pos_j, obj_quat, o_shape_j, o_active_j, player_pos, o, t, a, b
        )
    )(origins, targets, ig_a, ig_b)
    assert np.array_equal(np.asarray(res), np.array([False, True, True]))


# =============================================================================
# 5. Sample Visual PNGs Generation & Verification
# =============================================================================
def test_generate_and_verify_sample_pngs():
    out_dir = Path(__file__).resolve().parent.parent / "outputs" / "renderer_samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active = _build_rich_arena()
    p_pos = jnp.array([2.5, 5.25, 0.6], dtype=jnp.float32)

    def save_png(name: str, arr: jax.Array) -> Path:
        path = out_dir / name
        Image.fromarray(np.asarray(arr), mode="RGB").save(path)
        return path

    # 1. 600x800 first-person all shapes & colors
    img_01 = render_rgb(
        topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active,
        p_pos, 0.0, -0.06, height=600, width=800, shadows=True,
    )
    p1 = save_png("01_first_person_shapes_palette.png", img_01)

    # 2. 72x96 RL observation resolution
    img_02 = render_rgb(
        topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active,
        p_pos, 0.0, -0.06, height=72, width=96, shadows=True,
    )
    p2 = save_png("02_first_person_rl_72x96.png", img_02)

    # 3. 600x800 human HUD cues (crosshair + held object rim + tether)
    o_pos_held = np.array(obj_pos)
    o_pos_held[0] = [4.1, 5.05, 0.72]  # held in front-right of player
    img_03 = render_rgb(
        topo, jnp.asarray(o_pos_held), obj_quat, obj_shape, obj_color, obj_active,
        p_pos, 0.0, -0.05, height=600, width=800, shadows=True,
        held_obj_idx=0, show_crosshair=True,
    )
    p3 = save_png("03_first_person_human_hud_cues.png", img_03)

    # 4. 256x256 top-down overview map
    img_04 = render_top_down(
        topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active,
        p_pos, 0.35, height=256, width=256,
    )
    p4 = save_png("04_top_down_multi_level_arena.png", img_04)

    # 5. 600x800 Don't-peek sky gaze
    img_05 = render_rgb(
        topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active,
        p_pos, 0.0, 1.15, height=600, width=800, shadows=True,
    )
    p5 = save_png("05_dont_peek_sky_gaze.png", img_05)

    # 6. Shadows on vs off side-by-side at 360x480 each (360x960)
    img_on = render_rgb(
        topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active,
        p_pos, 0.0, -0.08, height=360, width=480, shadows=True,
    )
    img_off = render_rgb(
        topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active,
        p_pos, 0.0, -0.08, height=360, width=480, shadows=False,
    )
    img_06 = jnp.concatenate([img_on, img_off], axis=1)
    p6 = save_png("06_shadows_on_vs_off.png", img_06)

    expected = [
        (p1, (800, 600)),
        (p2, (96, 72)),
        (p3, (800, 600)),
        (p4, (256, 256)),
        (p5, (800, 600)),
        (p6, (960, 360)),
    ]
    for path, (w, h) in expected:
        assert path.exists() and path.stat().st_size > 200
        with Image.open(path) as im:
            assert im.mode == "RGB"
            assert im.size == (w, h)
            arr = np.asarray(im, dtype=np.float32)
            assert np.std(arr) > 5.0


def test_cuda_ffi_raytracer_pixel_parity_on_gpu(monkeypatch):
    """Verify fused SMEM CUDA FFI raytracer matches pure-JAX render_rgb within <=1 LSB."""
    import pytest

    if jax.default_backend() != "gpu":
        pytest.skip("CUDA FFI raytracer parity test requires a GPU backend.")

    topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active = _build_rich_arena()
    p_pos = jnp.array([2.5, 5.25, 0.6], dtype=jnp.float32)

    for shadows in (False, True):
        for held in (-1, 0):
            monkeypatch.setenv("XLAND_USE_CUDA_RENDERER", "0")
            ref = np.asarray(
                jax.jit(
                    lambda: render_rgb(
                        topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active,
                        p_pos, 0.0, -0.06, height=72, width=96, shadows=shadows, held_obj_idx=held,
                    )
                )(),
                dtype=np.int16,
            )
            monkeypatch.setenv("XLAND_USE_CUDA_RENDERER", "1")
            got = np.asarray(
                jax.jit(
                    lambda: render_rgb(
                        topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active,
                        p_pos, 0.0, -0.06, height=72, width=96, shadows=shadows, held_obj_idx=held,
                    )
                )(),
                dtype=np.int16,
            )
            diff = np.abs(ref - got)
            assert int(diff.max()) <= 1, f"shadows={shadows} held={held} max_diff={diff.max()}"

    # Also verify batched jax.vmap dispatch
    monkeypatch.setenv("XLAND_USE_CUDA_RENDERER", "1")
    yaws = jnp.array([0.0, 0.5, -0.5, 1.0], dtype=jnp.float32)
    batched = jax.jit(
        jax.vmap(
            lambda y: render_rgb(
                topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active,
                p_pos, y, -0.05, height=72, width=96, shadows=False,
            )
        )
    )(yaws)
    assert batched.shape == (4, 72, 96, 3)
    assert batched.dtype == jnp.uint8
