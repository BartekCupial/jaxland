"""Pure-JAX predicate evaluation and analytical line-of-sight for XLand 2.0.

Zero dependency on ``xland_jax.renderer``, ``xland_jax.physics.mjx_backend``, or
``xland_jax.worldgen``. All functions are pure, branchless, and compatible with
``jax.jit``, ``jax.vmap``, and ``jax.lax.scan``.
"""

from __future__ import annotations

from functools import partial
import math
from typing import Callable

import jax
import jax.numpy as jnp

from xland_jax.config import EnvConfig
from xland_jax.types import (
    COLOR_NONE,
    PRED_HOLD,
    PRED_NEAR,
    PRED_NONE,
    PRED_SEE,
    PRED_TOUCHING,
    SHAPE_CUBE,
    SHAPE_NONE,
    SHAPE_PLAYER,
    SHAPE_PYRAMID,
    SHAPE_SPHERE,
    SHAPE_WALL,
    PhysicsState,
    RuleSet,
    WorldTopology,
)

# =============================================================================
# Canonical Shape Geometry Constants (meters, +Z up)
# Synchronized with xland_jax/physics/geometry.py and xland_jax/renderer/intersect.py
# =============================================================================
CUBE_HALF_EXTENT: float = 0.30
SPHERE_RADIUS: float = 0.30
PYRAMID_HALF_EXTENT: float = 0.30
WALL_HALF_EXTENTS: tuple[float, float, float] = (0.15, 0.65, 0.75)

_DISTANCE_SENTINEL: float = 1e6
_LOS_EPS: float = 1e-4

# Precomputed pyramid convex half-spaces: n_k . p <= c_k (local frame, base at -h, apex at +h)
_PYR_B: float = PYRAMID_HALF_EXTENT
_PYR_H: float = PYRAMID_HALF_EXTENT
_PYRAMID_PLANES_N = (
    (2.0 * _PYR_H, 0.0, _PYR_B),
    (-2.0 * _PYR_H, 0.0, _PYR_B),
    (0.0, 2.0 * _PYR_H, _PYR_B),
    (0.0, -2.0 * _PYR_H, _PYR_B),
    (0.0, 0.0, -1.0),
)
_PYRAMID_PLANES_C = (
    _PYR_B * _PYR_H,
    _PYR_B * _PYR_H,
    _PYR_B * _PYR_H,
    _PYR_B * _PYR_H,
    _PYR_H,
)

# Padded 8-vertex local core polytopes for GJK surface distance
_CUBE_LOCAL_VERTS = (
    (-CUBE_HALF_EXTENT, -CUBE_HALF_EXTENT, -CUBE_HALF_EXTENT),
    (CUBE_HALF_EXTENT, -CUBE_HALF_EXTENT, -CUBE_HALF_EXTENT),
    (CUBE_HALF_EXTENT, CUBE_HALF_EXTENT, -CUBE_HALF_EXTENT),
    (-CUBE_HALF_EXTENT, CUBE_HALF_EXTENT, -CUBE_HALF_EXTENT),
    (-CUBE_HALF_EXTENT, -CUBE_HALF_EXTENT, CUBE_HALF_EXTENT),
    (CUBE_HALF_EXTENT, -CUBE_HALF_EXTENT, CUBE_HALF_EXTENT),
    (CUBE_HALF_EXTENT, CUBE_HALF_EXTENT, CUBE_HALF_EXTENT),
    (-CUBE_HALF_EXTENT, CUBE_HALF_EXTENT, CUBE_HALF_EXTENT),
)
_WX, _WY, _WZ = WALL_HALF_EXTENTS
_WALL_LOCAL_VERTS = (
    (-_WX, -_WY, -_WZ),
    (_WX, -_WY, -_WZ),
    (_WX, _WY, -_WZ),
    (-_WX, _WY, -_WZ),
    (-_WX, -_WY, _WZ),
    (_WX, -_WY, _WZ),
    (_WX, _WY, _WZ),
    (-_WX, _WY, _WZ),
)
_PYRAMID_LOCAL_VERTS = (
    (-_PYR_B, -_PYR_B, -_PYR_H),
    (_PYR_B, -_PYR_B, -_PYR_H),
    (_PYR_B, _PYR_B, -_PYR_H),
    (-_PYR_B, _PYR_B, -_PYR_H),
    (0.0, 0.0, _PYR_H),
    (0.0, 0.0, _PYR_H),
    (0.0, 0.0, _PYR_H),
    (0.0, 0.0, _PYR_H),
)


def get_shape_half_extents(shape: int | jax.Array) -> jax.Array:
    """Return canonical bounding half-extents ``float32 (3,)`` for a shape token."""
    s = jnp.asarray(shape, dtype=jnp.int32)
    cube_he = jnp.array(
        [CUBE_HALF_EXTENT, CUBE_HALF_EXTENT, CUBE_HALF_EXTENT], dtype=jnp.float32
    )
    sphere_he = jnp.array(
        [SPHERE_RADIUS, SPHERE_RADIUS, SPHERE_RADIUS], dtype=jnp.float32
    )
    pyr_he = jnp.array(
        [PYRAMID_HALF_EXTENT, PYRAMID_HALF_EXTENT, PYRAMID_HALF_EXTENT],
        dtype=jnp.float32,
    )
    wall_he = jnp.array(WALL_HALF_EXTENTS, dtype=jnp.float32)
    zero_he = jnp.zeros((3,), dtype=jnp.float32)

    he = jnp.where(s == SHAPE_CUBE, cube_he, zero_he)
    he = jnp.where(s == SHAPE_SPHERE, sphere_he, he)
    he = jnp.where(s == SHAPE_PYRAMID, pyr_he, he)
    he = jnp.where(s == SHAPE_WALL, wall_he, he)
    return he


def _quat_to_mat(q: jax.Array) -> jax.Array:
    """Convert scalar-first quaternion ``(w, x, y, z)`` to ``(3, 3)`` rotation matrix."""
    norm = jnp.linalg.norm(q)
    q_safe = jnp.where(
        norm >= 1e-8,
        q / jnp.maximum(norm, 1e-8),
        jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
    )
    w, x, y, z = q_safe[0], q_safe[1], q_safe[2], q_safe[3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return jnp.array(
        [
            [r00, r01, r02],
            [r10, r11, r12],
            [r20, r21, r22],
        ],
        dtype=jnp.float32,
    )


def _closest_on_segment_to_origin(
    a: jax.Array, b: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Closest point to origin on segment ``[a, b]``.

    Returns ``(v, simplex_pts (4, 3), n_verts)``.
    """
    ab = b - a
    denom = jnp.sum(ab * ab)
    t = jnp.where(
        denom > 1e-12,
        jnp.clip(-jnp.sum(a * ab) / jnp.maximum(denom, 1e-12), 0.0, 1.0),
        0.0,
    )
    v = a + t * ab
    keep_both = (t > 1e-6) & (t < 1.0 - 1e-6)
    p0 = jnp.where(t >= 1.0 - 1e-6, b, a)
    pts = jnp.zeros((4, 3), dtype=jnp.float32).at[0].set(p0).at[1].set(b)
    n_v = jnp.where(keep_both, jnp.int32(2), jnp.int32(1))
    return v, pts, n_v


def _closest_on_triangle_to_origin(
    a: jax.Array, b: jax.Array, c: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Degenerate-safe closest point to origin on triangle ``(a, b, c)``."""
    v_ab, p_ab, n_ab = _closest_on_segment_to_origin(a, b)
    v_ac, p_ac, n_ac = _closest_on_segment_to_origin(a, c)
    v_bc, p_bc, n_bc = _closest_on_segment_to_origin(b, c)
    d2_ab = jnp.sum(v_ab * v_ab)
    d2_ac = jnp.sum(v_ac * v_ac)
    d2_bc = jnp.sum(v_bc * v_bc)

    ab = b - a
    ac = c - a
    n = jnp.cross(ab, ac)
    n_sq = jnp.sum(n * n)
    area_scale = jnp.sum(ab * ab) * jnp.sum(ac * ac)
    non_deg = n_sq > 1e-12 * jnp.maximum(area_scale, 1e-12)

    p_plane = jnp.where(
        non_deg, (jnp.sum(a * n) / jnp.maximum(n_sq, 1e-12)) * n, a
    )
    ap = p_plane - a
    w_c = jnp.sum(jnp.cross(ab, ap) * n) / jnp.maximum(n_sq, 1e-12)
    w_b = jnp.sum(jnp.cross(ap, ac) * n) / jnp.maximum(n_sq, 1e-12)
    w_a = 1.0 - w_b - w_c
    in_face = non_deg & (w_a >= 0.0) & (w_b >= 0.0) & (w_c >= 0.0)
    d2_face = jnp.where(in_face, jnp.sum(p_plane * p_plane), 1e12)

    d2s = jnp.stack([d2_ab, d2_ac, d2_bc, d2_face])
    best = jnp.argmin(d2s)
    z4 = jnp.zeros((4, 3), dtype=jnp.float32)
    p_face_pts = z4.at[0].set(a).at[1].set(b).at[2].set(c)
    vs = jnp.stack([v_ab, v_ac, v_bc, p_plane])
    ps = jnp.stack([p_ab, p_ac, p_bc, p_face_pts])
    ns = jnp.stack([n_ab, n_ac, n_bc, jnp.int32(3)])
    return vs[best], ps[best], ns[best]


def _closest_on_tetrahedron_to_origin(
    a: jax.Array, b: jax.Array, c: jax.Array, d: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Closest point to origin on tetrahedron ``(a, b, c, d)``.

    Returns ``(v, pts (4, 3), n_verts, origin_inside)``.
    """

    def _face_outside(p0: jax.Array, p1: jax.Array, p2: jax.Array, opp: jax.Array) -> jax.Array:
        n = jnp.cross(p1 - p0, p2 - p0)
        sign_opp = jnp.sum(n * (opp - p0))
        n = jnp.where(sign_opp > 0.0, -n, n)
        return jnp.sum(n * (-p0)) > 1e-12

    vol = jnp.abs(jnp.sum((d - a) * jnp.cross(b - a, c - a)))
    degenerate = vol <= 1e-12
    out_abc = _face_outside(a, b, c, d)
    out_acd = _face_outside(a, c, d, b)
    out_adb = _face_outside(a, d, b, c)
    out_bcd = _face_outside(b, c, d, a)
    origin_inside = (~degenerate) & (~(out_abc | out_acd | out_adb | out_bcd))

    v_abc, pts_abc, n_abc = _closest_on_triangle_to_origin(a, b, c)
    v_acd, pts_acd, n_acd = _closest_on_triangle_to_origin(a, c, d)
    v_adb, pts_adb, n_adb = _closest_on_triangle_to_origin(a, d, b)
    v_bcd, pts_bcd, n_bcd = _closest_on_triangle_to_origin(b, c, d)

    d2_abc = jnp.where(out_abc | degenerate, jnp.sum(v_abc * v_abc), 1e12)
    d2_acd = jnp.where(out_acd | degenerate, jnp.sum(v_acd * v_acd), 1e12)
    d2_adb = jnp.where(out_adb | degenerate, jnp.sum(v_adb * v_adb), 1e12)
    d2_bcd = jnp.where(out_bcd | degenerate, jnp.sum(v_bcd * v_bcd), 1e12)

    vs = jnp.stack([v_abc, v_acd, v_adb, v_bcd], axis=0)
    ptss = jnp.stack([pts_abc, pts_acd, pts_adb, pts_bcd], axis=0)
    nvs = jnp.stack([n_abc, n_acd, n_adb, n_bcd], axis=0)
    d2s = jnp.stack([d2_abc, d2_acd, d2_adb, d2_bcd], axis=0)

    best = jnp.argmin(d2s)
    z4 = jnp.zeros((4, 3), dtype=jnp.float32)
    v = jnp.where(origin_inside, jnp.zeros((3,), dtype=jnp.float32), vs[best])
    pts = jnp.where(
        origin_inside, z4.at[0].set(a).at[1].set(b).at[2].set(c).at[3].set(d), ptss[best]
    )
    n_v = jnp.where(origin_inside, jnp.int32(4), nvs[best])
    return v, pts, n_v, origin_inside


def _gjk_polytope_distance(verts_a: jax.Array, verts_b: jax.Array) -> jax.Array:
    """Exact Euclidean distance between two 8-vertex convex polytopes via robust GJK.

    Returns ``0.0`` when touching/overlapping and ``> 0.0`` when separated.
    """
    c_a = jnp.mean(verts_a, axis=0)
    c_b = jnp.mean(verts_b, axis=0)
    d0 = c_a - c_b
    d0_sq = jnp.sum(d0 * d0)
    d0 = jnp.where(d0_sq > 1e-10, d0, jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32))

    def _support(dir_vec: jax.Array) -> jax.Array:
        idx_a = jnp.argmax(verts_a @ dir_vec)
        idx_b = jnp.argmin(verts_b @ dir_vec)
        return verts_a[idx_a] - verts_b[idx_b]

    w0 = _support(-d0)
    simplex0 = jnp.zeros((4, 3), dtype=jnp.float32).at[0].set(w0)
    init_carry = (w0, simplex0, jnp.int32(1), jnp.bool_(False), jnp.bool_(False))

    def _step(carry, _):
        v, simplex, n_v, done, inside = carry
        v_sq = jnp.sum(v * v)
        w = _support(-v)
        vw_diff = v_sq - jnp.sum(v * w)
        w_norm = jnp.linalg.norm(w)
        v_norm = jnp.sqrt(jnp.maximum(v_sq, 0.0))
        tol = 1e-6 * v_norm * w_norm + 1e-12
        converged = done | (v_sq <= 1e-12) | (vw_diff <= tol)

        s_with_w = simplex.at[jnp.minimum(n_v, 3)].set(w)
        a, b, c, d = s_with_w[0], s_with_w[1], s_with_w[2], s_with_w[3]

        v2, p2, n2 = _closest_on_segment_to_origin(a, b)
        v3, p3, n3 = _closest_on_triangle_to_origin(a, b, c)
        v4, p4, n4, inside4 = _closest_on_tetrahedron_to_origin(a, b, c, d)

        new_v = jnp.where(n_v == 1, v2, jnp.where(n_v == 2, v3, v4))
        new_p = jnp.where(n_v == 1, p2, jnp.where(n_v == 2, p3, p4))
        new_n = jnp.where(n_v == 1, n2, jnp.where(n_v == 2, n3, n4))
        new_v_sq = jnp.sum(new_v * new_v)

        hit_inside = (~converged) & (n_v >= 3) & inside4
        no_progress = (~hit_inside) & (new_v_sq >= v_sq - 1e-13)
        stop = converged | no_progress
        new_inside = inside | hit_inside
        new_done = stop | hit_inside

        out_v = jnp.where(stop, v, new_v)
        out_p = jnp.where(stop, simplex, new_p)
        out_n = jnp.where(stop, n_v, new_n)
        return (out_v, out_p, out_n, new_done, new_inside), None

    (v_final, _, _, _, inside_final), _ = jax.lax.scan(_step, init_carry, None, length=20)
    dist = jnp.sqrt(jnp.maximum(jnp.sum(v_final * v_final), 0.0))
    return jnp.where(inside_final | (dist < 1e-6), jnp.float32(0.0), dist)


@partial(jax.jit, static_argnames=("cfg",))
def compute_geometric_surface_dist_matrix(
    physics_state: PhysicsState,
    obj_shape: jax.Array,
    obj_active: jax.Array,
    cfg: EnvConfig = EnvConfig(),
) -> jax.Array:
    """Compute ``float32 (E, E)`` surface-to-surface distance fallback matrix.

    Uses exact polytope GJK on convex cores plus Minkowski radii for Cube, Sphere,
    Pyramid, Wall, and Player capsule (preserving negative penetration distances
    ``<= 0.0`` when Minkowski cores separate inside the radius sum). Diagonal
    and inactive pairs use ``1e6``.
    """
    n_obj = cfg.max_objects
    n_ent = n_obj + 1

    player_pos_0 = jnp.reshape(
        jnp.asarray(physics_state.player_pos, dtype=jnp.float32), (-1, 3)
    )[0]
    obj_pos_arr = jnp.asarray(physics_state.obj_pos, dtype=jnp.float32)
    obj_rots = jax.vmap(_quat_to_mat)(jnp.asarray(physics_state.obj_quat, dtype=jnp.float32))

    shapes = jnp.asarray(obj_shape, dtype=jnp.int32)
    active = jnp.concatenate(
        [
            jnp.asarray(obj_active, dtype=jnp.bool_) & (shapes != SHAPE_NONE),
            jnp.ones((1,), dtype=jnp.bool_),
        ]
    )

    cube_lv = jnp.array(_CUBE_LOCAL_VERTS, dtype=jnp.float32)
    wall_lv = jnp.array(_WALL_LOCAL_VERTS, dtype=jnp.float32)
    pyr_lv = jnp.array(_PYRAMID_LOCAL_VERTS, dtype=jnp.float32)
    zero_lv = jnp.zeros((8, 3), dtype=jnp.float32)

    def _obj_core(pos: jax.Array, rot: jax.Array, shape: jax.Array) -> tuple[jax.Array, jax.Array]:
        lv = jnp.where(
            shape == SHAPE_CUBE,
            cube_lv,
            jnp.where(
                shape == SHAPE_WALL,
                wall_lv,
                jnp.where(shape == SHAPE_PYRAMID, pyr_lv, zero_lv),
            ),
        )
        world_v = pos[None, :] + lv @ rot.T
        rad = jnp.where(shape == SHAPE_SPHERE, jnp.float32(SPHERE_RADIUS), jnp.float32(0.0))
        return world_v, rad

    obj_verts, obj_rads = jax.vmap(_obj_core)(obj_pos_arr, obj_rots, shapes)

    h_seg = max(0.5 * float(cfg.player_height) - float(cfg.player_radius), 0.0)
    player_lv = jnp.array(
        [[0.0, 0.0, -h_seg]] + [[0.0, 0.0, h_seg]] * 7,
        dtype=jnp.float32,
    )
    player_verts = player_pos_0[None, :] + player_lv
    player_rad = jnp.array([float(cfg.player_radius)], dtype=jnp.float32)

    all_verts = jnp.concatenate([obj_verts, player_verts[None, :, :]], axis=0)
    mink_r = jnp.concatenate([obj_rads, player_rad], axis=0)

    iu, ju = jnp.triu_indices(n_ent, k=1)
    pair_active = active[iu] & active[ju]

    def _pair_surf_dist(i: jax.Array, j: jax.Array, is_act: jax.Array) -> jax.Array:
        d_core = _gjk_polytope_distance(all_verts[i], all_verts[j])
        d_surf = d_core - (mink_r[i] + mink_r[j])
        return jnp.where(is_act, d_surf, jnp.float32(_DISTANCE_SENTINEL))

    pair_dists = jax.vmap(_pair_surf_dist)(iu, ju, pair_active)

    surf_mat = jnp.full((n_ent, n_ent), jnp.float32(_DISTANCE_SENTINEL), dtype=jnp.float32)
    surf_mat = surf_mat.at[iu, ju].set(pair_dists)
    surf_mat = surf_mat.at[ju, iu].set(pair_dists)

    valid_pair = active[:, None] & active[None, :] & (~jnp.eye(n_ent, dtype=jnp.bool_))
    return jnp.where(valid_pair, surf_mat, jnp.float32(_DISTANCE_SENTINEL))


# =============================================================================
# Analytical Line-of-Sight Segment Intersections
# =============================================================================
def _segment_box_hit(o: jax.Array, d: jax.Array, he: jax.Array) -> jax.Array:
    """Return True if segment ``o + u * d`` (``u in (eps, 1 - eps)``) hits box ``[-he, he]``."""
    is_moving = jnp.abs(d) > 1e-8
    d_safe = jnp.where(is_moving, d, 1.0)
    t0 = (-he - o) / d_safe
    t1 = (he - o) / d_safe
    t_min = jnp.minimum(t0, t1)
    t_max = jnp.maximum(t0, t1)

    inside_slab = jnp.abs(o) <= he
    u_min = jnp.where(is_moving, t_min, jnp.where(inside_slab, -1e9, 1e9))
    u_max = jnp.where(is_moving, t_max, jnp.where(inside_slab, 1e9, -1e9))

    u_enter = jnp.max(u_min)
    u_exit = jnp.min(u_max)
    return jnp.maximum(u_enter, _LOS_EPS) < jnp.minimum(u_exit, 1.0 - _LOS_EPS)


def _segment_convex_planes_hit(
    o: jax.Array, d: jax.Array, normals: jax.Array, rhs: jax.Array
) -> jax.Array:
    """Return True if segment ``o + u * d`` hits convex polyhedron ``normals @ p <= rhs``."""
    denom = normals @ d  # (K,)
    num = rhs - (normals @ o)  # (K,)

    pos = denom > 1e-8
    neg = denom < -1e-8
    denom_safe = jnp.where(pos | neg, denom, 1.0)
    t = num / denom_safe

    par_inside = num >= -1e-7
    u_min = jnp.where(neg, t, jnp.where(pos, -1e9, jnp.where(par_inside, -1e9, 1e9)))
    u_max = jnp.where(pos, t, jnp.where(neg, 1e9, jnp.where(par_inside, 1e9, -1e9)))

    u_enter = jnp.max(u_min)
    u_exit = jnp.min(u_max)
    return jnp.maximum(u_enter, _LOS_EPS) < jnp.minimum(u_exit, 1.0 - _LOS_EPS)


def _segment_sphere_hit(o: jax.Array, d: jax.Array, radius: float) -> jax.Array:
    """Return True if segment ``o + u * d`` hits sphere of ``radius`` centered at 0."""
    a = jnp.dot(d, d)
    b = jnp.dot(o, d)
    c = jnp.dot(o, o) - radius * radius
    disc = b * b - a * c
    a_safe = jnp.maximum(a, 1e-12)
    sqrt_disc = jnp.sqrt(jnp.maximum(disc, 0.0))
    u_enter = (-b - sqrt_disc) / a_safe
    u_exit = (-b + sqrt_disc) / a_safe
    return (disc > 0.0) & (
        jnp.maximum(u_enter, _LOS_EPS) < jnp.minimum(u_exit, 1.0 - _LOS_EPS)
    )


def _segment_zcapsule_hit(
    o: jax.Array, d: jax.Array, radius: float, h_seg: float
) -> jax.Array:
    """Return True if segment ``o + u * d`` hits Z-aligned capsule at origin."""
    # Finite Z-cylinder in XY intersected with Z-slab [-h_seg, h_seg]
    a_xy = d[0] * d[0] + d[1] * d[1]
    b_xy = o[0] * d[0] + o[1] * d[1]
    c_xy = o[0] * o[0] + o[1] * o[1] - radius * radius
    disc_xy = b_xy * b_xy - a_xy * c_xy

    xy_moving = a_xy > 1e-10
    a_safe = jnp.where(xy_moving, a_xy, 1.0)
    sqrt_xy = jnp.sqrt(jnp.maximum(disc_xy, 0.0))
    t_xy_0 = (-b_xy - sqrt_xy) / a_safe
    t_xy_1 = (-b_xy + sqrt_xy) / a_safe

    par_in_xy = c_xy <= 0.0
    u_xy_min = jnp.where(
        xy_moving,
        jnp.where(disc_xy > 0.0, t_xy_0, 1e9),
        jnp.where(par_in_xy, -1e9, 1e9),
    )
    u_xy_max = jnp.where(
        xy_moving,
        jnp.where(disc_xy > 0.0, t_xy_1, -1e9),
        jnp.where(par_in_xy, 1e9, -1e9),
    )

    z_moving = jnp.abs(d[2]) > 1e-8
    dz_safe = jnp.where(z_moving, d[2], 1.0)
    tz0 = (-h_seg - o[2]) / dz_safe
    tz1 = (h_seg - o[2]) / dz_safe
    z_in = jnp.abs(o[2]) <= h_seg
    u_z_min = jnp.where(z_moving, jnp.minimum(tz0, tz1), jnp.where(z_in, -1e9, 1e9))
    u_z_max = jnp.where(z_moving, jnp.maximum(tz0, tz1), jnp.where(z_in, 1e9, -1e9))

    u_enter = jnp.maximum(u_xy_min, u_z_min)
    u_exit = jnp.minimum(u_xy_max, u_z_max)
    hit_cyl = jnp.maximum(u_enter, _LOS_EPS) < jnp.minimum(u_exit, 1.0 - _LOS_EPS)

    off = jnp.array([0.0, 0.0, h_seg], dtype=jnp.float32)
    hit_top = _segment_sphere_hit(o - off, d, radius)
    hit_bot = _segment_sphere_hit(o + off, d, radius)
    return hit_cyl | hit_top | hit_bot


@partial(jax.jit, static_argnames=("cfg",))
def check_line_of_sight(
    topology: WorldTopology,
    obj_pos: jax.Array,
    obj_quat: jax.Array,
    obj_shape: jax.Array,
    obj_active: jax.Array,
    player_pos: jax.Array,
    origin: jax.Array,
    target: jax.Array,
    ignore_idx_a: jax.Array | int,
    ignore_idx_b: jax.Array | int,
    cfg: EnvConfig = EnvConfig(),
) -> jax.Array:
    """Check unobstructed line of sight between ``origin`` and ``target``.

    Occludes against active terrain boxes, active ramps (rising along ``+X`` at
    ``ramp_yaw = 0``), active dynamic objects (excluding ``ignore_idx_a`` and
    ``ignore_idx_b``), and the player avatar capsule (index ``cfg.max_objects``).
    """
    n_obj = cfg.max_objects
    origin_3 = jnp.asarray(origin, dtype=jnp.float32).reshape((3,))
    target_3 = jnp.asarray(target, dtype=jnp.float32).reshape((3,))
    seg = target_3 - origin_3
    seg_ok = jnp.linalg.norm(seg) >= 1e-6

    ig_a = jnp.asarray(ignore_idx_a, dtype=jnp.int32).reshape(())
    ig_b = jnp.asarray(ignore_idx_b, dtype=jnp.int32).reshape(())

    # 1. Static terrain boxes
    hit_boxes = jax.vmap(
        lambda pos, size, act: act & _segment_box_hit(origin_3 - pos, seg, size)
    )(topology.box_pos, topology.box_size, topology.box_active)

    # 2. Static ramps (wedge rising along +X in local frame)
    def _ramp_hit(
        r_pos: jax.Array, r_yaw: jax.Array, r_size: jax.Array, act: jax.Array
    ) -> jax.Array:
        cy = jnp.cos(-r_yaw)
        sy = jnp.sin(-r_yaw)
        rel = origin_3 - r_pos
        o_loc = jnp.array(
            [cy * rel[0] - sy * rel[1], sy * rel[0] + cy * rel[1], rel[2]],
            dtype=jnp.float32,
        )
        d_loc = jnp.array(
            [cy * seg[0] - sy * seg[1], sy * seg[0] + cy * seg[1], seg[2]],
            dtype=jnp.float32,
        )
        hx, hy, hz = r_size[0], r_size[1], r_size[2]
        normals = jnp.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                [-hz, 0.0, hx],
            ],
            dtype=jnp.float32,
        )
        rhs = jnp.array([hy, hy, hx, hz, 0.0], dtype=jnp.float32)
        return act & _segment_convex_planes_hit(o_loc, d_loc, normals, rhs)

    hit_ramps = jax.vmap(_ramp_hit)(
        topology.ramp_pos, topology.ramp_yaw, topology.ramp_size, topology.ramp_active
    )

    # 3. Dynamic objects (0..max_objects-1)
    pyr_normals = jnp.array(_PYRAMID_PLANES_N, dtype=jnp.float32)
    pyr_rhs = jnp.array(_PYRAMID_PLANES_C, dtype=jnp.float32)
    cube_he = jnp.array(
        [CUBE_HALF_EXTENT, CUBE_HALF_EXTENT, CUBE_HALF_EXTENT], dtype=jnp.float32
    )
    wall_he = jnp.array(WALL_HALF_EXTENTS, dtype=jnp.float32)
    obj_indices = jnp.arange(n_obj, dtype=jnp.int32)

    def _dyn_obj_hit(
        idx: jax.Array,
        pos: jax.Array,
        quat: jax.Array,
        shape: jax.Array,
        act: jax.Array,
    ) -> jax.Array:
        rot = _quat_to_mat(quat)
        o_loc = rot.T @ (origin_3 - pos)
        d_loc = rot.T @ seg
        hit_sphere = _segment_sphere_hit(o_loc, d_loc, SPHERE_RADIUS)
        hit_cube = _segment_box_hit(o_loc, d_loc, cube_he)
        hit_wall = _segment_box_hit(o_loc, d_loc, wall_he)
        hit_pyr = _segment_convex_planes_hit(o_loc, d_loc, pyr_normals, pyr_rhs)

        shape_hit = jnp.where(shape == SHAPE_SPHERE, hit_sphere, jnp.bool_(False))
        shape_hit = jnp.where(shape == SHAPE_CUBE, hit_cube, shape_hit)
        shape_hit = jnp.where(shape == SHAPE_WALL, hit_wall, shape_hit)
        shape_hit = jnp.where(shape == SHAPE_PYRAMID, hit_pyr, shape_hit)

        not_ignored = (idx != ig_a) & (idx != ig_b)
        return act & (shape != SHAPE_NONE) & not_ignored & shape_hit

    hit_objs = jax.vmap(_dyn_obj_hit)(obj_indices, obj_pos, obj_quat, obj_shape, obj_active)

    # 4. Player capsule (index n_obj); parked z <= -20m disables player occlusion
    player_pos_0 = jnp.reshape(jnp.asarray(player_pos, dtype=jnp.float32), (-1, 3))[0]
    h_seg = max(0.5 * float(cfg.player_height) - float(cfg.player_radius), 0.0)
    ignore_player = (ig_a == n_obj) | (ig_b == n_obj) | (player_pos_0[2] <= -20.0)
    hit_player = (~ignore_player) & _segment_zcapsule_hit(
        origin_3 - player_pos_0, seg, float(cfg.player_radius), h_seg
    )

    any_hit = jnp.any(hit_boxes) | jnp.any(hit_ramps) | jnp.any(hit_objs) | hit_player
    return jnp.where(seg_ok, ~any_hit, jnp.bool_(True))


def _object_sample_points_local(shape: jax.Array) -> jax.Array:
    """Return 7 interior local sample points ``float32 (7, 3)`` for a dynamic object."""
    cube_pts = jnp.array(
        [
            [0.0, 0.0, 0.0],
            [0.8 * CUBE_HALF_EXTENT, 0.0, 0.0],
            [-0.8 * CUBE_HALF_EXTENT, 0.0, 0.0],
            [0.0, 0.8 * CUBE_HALF_EXTENT, 0.0],
            [0.0, -0.8 * CUBE_HALF_EXTENT, 0.0],
            [0.0, 0.0, 0.8 * CUBE_HALF_EXTENT],
            [0.0, 0.0, -0.8 * CUBE_HALF_EXTENT],
        ],
        dtype=jnp.float32,
    )
    sphere_pts = jnp.array(
        [
            [0.0, 0.0, 0.0],
            [0.8 * SPHERE_RADIUS, 0.0, 0.0],
            [-0.8 * SPHERE_RADIUS, 0.0, 0.0],
            [0.0, 0.8 * SPHERE_RADIUS, 0.0],
            [0.0, -0.8 * SPHERE_RADIUS, 0.0],
            [0.0, 0.0, 0.8 * SPHERE_RADIUS],
            [0.0, 0.0, -0.8 * SPHERE_RADIUS],
        ],
        dtype=jnp.float32,
    )
    wx, wy, wz = WALL_HALF_EXTENTS
    wall_pts = jnp.array(
        [
            [0.0, 0.0, 0.0],
            [0.8 * wx, 0.0, 0.0],
            [-0.8 * wx, 0.0, 0.0],
            [0.0, 0.8 * wy, 0.0],
            [0.0, -0.8 * wy, 0.0],
            [0.0, 0.0, 0.8 * wz],
            [0.0, 0.0, -0.8 * wz],
        ],
        dtype=jnp.float32,
    )
    pz = 0.8 * PYRAMID_HALF_EXTENT
    pxy = 0.70 * PYRAMID_HALF_EXTENT
    pyr_pts = jnp.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, pz],
            [0.0, 0.0, -pz],
            [pxy, pxy, -pz],
            [pxy, -pxy, -pz],
            [-pxy, pxy, -pz],
            [-pxy, -pxy, -pz],
        ],
        dtype=jnp.float32,
    )
    pts = jnp.where(shape == SHAPE_SPHERE, sphere_pts, cube_pts)
    pts = jnp.where(shape == SHAPE_WALL, wall_pts, pts)
    pts = jnp.where(shape == SHAPE_PYRAMID, pyr_pts, pts)
    return pts


def compute_see_matrix(
    topology: WorldTopology,
    physics_state: PhysicsState,
    obj_shape: jax.Array,
    obj_active: jax.Array,
    player_yaw: jax.Array,
    player_pitch: jax.Array,
    cfg: EnvConfig = EnvConfig(),
    los_fn: Callable[..., jax.Array] | None = None,
) -> jax.Array:
    """Compute full ``(E, E) bool`` line-of-sight matrix ONCE using batched LOS."""
    n_obj = cfg.max_objects
    n_ent = n_obj + 1

    obj_shape_arr = jnp.asarray(obj_shape, dtype=jnp.int32)
    obj_active_arr = jnp.asarray(obj_active, dtype=jnp.bool_)
    yaw = jnp.asarray(player_yaw, dtype=jnp.float32).reshape(())
    pitch = jnp.asarray(player_pitch, dtype=jnp.float32).reshape(())

    see_fn = getattr(los_fn, "see_matrix_call", None) if los_fn is not None else None
    if see_fn is not None:
        see_res = see_fn(
            topology,
            physics_state,
            obj_shape_arr,
            obj_active_arr,
            yaw,
            pitch,
        )
        if see_res is not None:
            return jnp.asarray(see_res, dtype=jnp.bool_)

    player_pos_0 = jnp.reshape(
        jnp.asarray(physics_state.player_pos, dtype=jnp.float32), (-1, 3)
    )[0]
    # Exclude the player's own capsule from occluding object-to-object see(obj_a, obj_b)
    # sightlines so agents cannot cheese ~see(obj_a, obj_b) tasks (e.g. Antimatter) by
    # body-blocking the ray between two objects instead of moving/occluding/annihilating them.
    los_player_pos = jnp.array([0.0, 0.0, -100.0], dtype=jnp.float32)

    batch_fn = getattr(los_fn, "batch_call", None) if los_fn is not None else None
    if batch_fn is not None:
        def _batch_los(origs, targs, iga, igb):
            return jnp.asarray(
                batch_fn(
                    topology,
                    physics_state.obj_pos,
                    physics_state.obj_quat,
                    obj_shape_arr,
                    obj_active_arr,
                    los_player_pos,
                    origs,
                    targs,
                    iga,
                    igb,
                ),
                dtype=jnp.bool_,
            )
    elif los_fn is None:
        single_los = lambda orig, tgt, ia, ib: check_line_of_sight(
            topology,
            physics_state.obj_pos,
            physics_state.obj_quat,
            obj_shape_arr,
            obj_active_arr,
            los_player_pos,
            orig,
            tgt,
            ia,
            ib,
            cfg,
        )
        _batch_los = jax.vmap(single_los, in_axes=(0, 0, 0, 0))
    else:
        single_los = lambda orig, tgt, ia, ib: jnp.asarray(
            los_fn(
                topology,
                physics_state.obj_pos,
                physics_state.obj_quat,
                obj_shape_arr,
                obj_active_arr,
                los_player_pos,
                orig,
                tgt,
                ia,
                ib,
            ),
            dtype=jnp.bool_,
        ).reshape(())
        _batch_los = jax.vmap(single_los, in_axes=(0, 0, 0, 0))

    # --- Player row (idx_a == n_obj): FOV frustum + 7 interior sample points ---
    eye_pos = player_pos_0 + jnp.array(
        [0.0, 0.0, float(cfg.render.eye_height_offset)], dtype=jnp.float32
    )
    cp = jnp.cos(pitch)
    sp = jnp.sin(pitch)
    cy = jnp.cos(yaw)
    sy = jnp.sin(yaw)
    forward = jnp.array([cp * cy, cp * sy, sp], dtype=jnp.float32)
    right = jnp.array([sy, -cy, 0.0], dtype=jnp.float32)
    cam_up = jnp.array([-sp * cy, -sp * sy, cp], dtype=jnp.float32)

    tan_half_y = math.tan(0.5 * math.radians(float(cfg.render.fov_y_deg)))
    tan_half_x = (float(cfg.render.obs_width) / float(cfg.render.obs_height)) * tan_half_y
    max_dist = float(cfg.render.max_ray_distance)

    def _world_samples(pos: jax.Array, quat: jax.Array, shape: jax.Array) -> jax.Array:
        rot = _quat_to_mat(quat)
        loc_pts = _object_sample_points_local(shape)  # (7, 3)
        return pos[None, :] + loc_pts @ rot.T

    sample_pts = jax.vmap(_world_samples)(
        physics_state.obj_pos, physics_state.obj_quat, obj_shape_arr
    )  # (n_obj, 7, 3)

    flat_targets = sample_pts.reshape((n_obj * 7, 3))
    flat_origins = jnp.broadcast_to(eye_pos[None, :], (n_obj * 7, 3))
    flat_iga = jnp.full((n_obj * 7,), n_obj, dtype=jnp.int32)
    flat_igb = jnp.repeat(jnp.arange(n_obj, dtype=jnp.int32), 7)

    d_vec = flat_targets - flat_origins
    z_cam = d_vec @ forward
    x_cam = d_vec @ right
    y_cam = d_vec @ cam_up
    dist = jnp.linalg.norm(d_vec, axis=-1)
    in_fov = (
        (z_cam > 1e-4)
        & (dist <= max_dist)
        & (jnp.abs(x_cam) <= z_cam * tan_half_x)
        & (jnp.abs(y_cam) <= z_cam * tan_half_y)
    )

    # --- Non-player rows (idx_a < n_obj): center-to-center LOS ---
    entity_pos = jnp.concatenate([physics_state.obj_pos, player_pos_0[None, :]], axis=0)
    obj_orig = jnp.broadcast_to(
        physics_state.obj_pos[:, None, :], (n_obj, n_ent, 3)
    ).reshape((n_obj * n_ent, 3))
    ent_tgt = jnp.broadcast_to(
        entity_pos[None, :, :], (n_obj, n_ent, 3)
    ).reshape((n_obj * n_ent, 3))
    idx_a_grid = jnp.broadcast_to(
        jnp.arange(n_obj, dtype=jnp.int32)[:, None], (n_obj, n_ent)
    ).reshape((-1,))
    idx_b_grid = jnp.broadcast_to(
        jnp.arange(n_ent, dtype=jnp.int32)[None, :], (n_obj, n_ent)
    ).reshape((-1,))

    # Combine all player + object rays into ONE single batched scene-prepared LOS call!
    all_origs = jnp.concatenate([flat_origins, obj_orig], axis=0)
    all_targs = jnp.concatenate([flat_targets, ent_tgt], axis=0)
    all_iga = jnp.concatenate([flat_iga, idx_a_grid], axis=0)
    all_igb = jnp.concatenate([flat_igb, idx_b_grid], axis=0)
    all_los = _batch_los(all_origs, all_targs, all_iga, all_igb)

    n_p_rays = n_obj * 7
    los_player = all_los[:n_p_rays]
    obj_los = all_los[n_p_rays:].reshape((n_obj, n_ent))

    player_sees_obj = jnp.any((in_fov & los_player).reshape((n_obj, 7)), axis=-1)
    player_row = jnp.concatenate([player_sees_obj, jnp.zeros((1,), dtype=jnp.bool_)])
    return jnp.concatenate([obj_los, player_row[None, :]], axis=0)


@partial(jax.jit, static_argnames=("cfg", "los_fn"))
def evaluate_predicate_matrix(
    cond: jax.Array,
    topology: WorldTopology,
    physics_state: PhysicsState,
    obj_shape: jax.Array,
    obj_color: jax.Array,
    obj_active: jax.Array,
    player_yaw: jax.Array,
    player_pitch: jax.Array,
    held_obj_idx: jax.Array,
    cfg: EnvConfig = EnvConfig(),
    contact_dist_matrix: jax.Array | None = None,
    los_fn: Callable[..., jax.Array] | None = None,
    precomputed_see_matrix: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate predicate condition ``[negated, pred, s1, c1, s2, c2]``.

    Returns:
        ``(satisfied, pair_matrix)`` where ``satisfied`` is ``bool ()`` (negated
        if ``cond[0] == 1``) and ``pair_matrix`` is ``bool (E, E)`` for positive
        matching entity pairs (``0..max_objects-1`` objects, ``max_objects`` player).
    """
    n_obj = cfg.max_objects
    n_ent = n_obj + 1

    cond_arr = jnp.asarray(cond, dtype=jnp.int32)
    negated = cond_arr[0]
    pred = cond_arr[1]
    s1, c1, s2, c2 = cond_arr[2], cond_arr[3], cond_arr[4], cond_arr[5]

    obj_shape_arr = jnp.asarray(obj_shape, dtype=jnp.int32)
    obj_color_arr = jnp.asarray(obj_color, dtype=jnp.int32)
    obj_active_arr = jnp.asarray(obj_active, dtype=jnp.bool_)
    yaw = jnp.asarray(player_yaw, dtype=jnp.float32).reshape(())
    pitch = jnp.asarray(player_pitch, dtype=jnp.float32).reshape(())
    held_idx = jnp.asarray(held_obj_idx, dtype=jnp.int32).reshape(())
    player_pos_0 = jnp.reshape(
        jnp.asarray(physics_state.player_pos, dtype=jnp.float32), (-1, 3)
    )[0]

    entity_shape = jnp.concatenate(
        [obj_shape_arr, jnp.array([SHAPE_PLAYER], dtype=jnp.int32)]
    )
    entity_color = jnp.concatenate(
        [obj_color_arr, jnp.array([COLOR_NONE], dtype=jnp.int32)]
    )
    entity_active = jnp.concatenate(
        [obj_active_arr & (obj_shape_arr != SHAPE_NONE), jnp.ones((1,), dtype=jnp.bool_)]
    )

    def _match_entity(s: jax.Array, c: jax.Array) -> jax.Array:
        valid_spec = (s != SHAPE_NONE) & ((s == SHAPE_PLAYER) | (c != COLOR_NONE))
        return entity_active & valid_spec & (entity_shape == s) & (entity_color == c)

    match_a = _match_entity(s1, c1)
    match_b = _match_entity(s2, c2)
    non_diag = ~jnp.eye(n_ent, dtype=jnp.bool_)
    type_pair_mask = match_a[:, None] & match_b[None, :] & non_diag

    def _get_surf_dist() -> jax.Array:
        if contact_dist_matrix is not None:
            return jnp.asarray(contact_dist_matrix, dtype=jnp.float32)
        return compute_geometric_surface_dist_matrix(
            physics_state, obj_shape_arr, obj_active_arr, cfg
        )

    def _eval_none(_: None) -> jax.Array:
        return jnp.zeros((n_ent, n_ent), dtype=jnp.bool_)

    def _eval_dist(_: None) -> jax.Array:
        thresh = jnp.where(
            pred == PRED_TOUCHING,
            jnp.float32(cfg.touching_threshold),
            jnp.float32(cfg.near_threshold),
        )
        return _get_surf_dist() <= thresh

    def _eval_hold(_: None) -> jax.Array:
        idx_b = jnp.arange(n_ent, dtype=jnp.int32)
        row_player = jnp.zeros((n_ent,), dtype=jnp.bool_).at[n_obj].set(True)
        col_held = (idx_b < n_obj) & (idx_b == held_idx) & entity_active
        return row_player[:, None] & col_held[None, :] & (s1 == SHAPE_PLAYER)

    def _eval_see(_: None) -> jax.Array:
        if precomputed_see_matrix is not None:
            return jnp.asarray(precomputed_see_matrix, dtype=jnp.bool_)
        return compute_see_matrix(
            topology=topology,
            physics_state=physics_state,
            obj_shape=obj_shape_arr,
            obj_active=obj_active_arr,
            player_yaw=yaw,
            player_pitch=pitch,
            cfg=cfg,
            los_fn=los_fn,
        )

    branch_idx = jnp.int32(0)
    branch_idx = jnp.where((pred == PRED_TOUCHING) | (pred == PRED_NEAR), jnp.int32(1), branch_idx)
    branch_idx = jnp.where(pred == PRED_HOLD, jnp.int32(2), branch_idx)
    branch_idx = jnp.where(pred == PRED_SEE, jnp.int32(3), branch_idx)
    pred_matrix = jax.lax.switch(
        branch_idx,
        (_eval_none, _eval_dist, _eval_hold, _eval_see),
        None,
    )

    valid_pred = (pred >= PRED_TOUCHING) & (pred <= PRED_SEE)
    pair_matrix = jnp.where(
        valid_pred, pred_matrix & type_pair_mask, jnp.zeros((n_ent, n_ent), dtype=jnp.bool_)
    )
    any_match = jnp.any(pair_matrix)
    satisfied = jnp.where(
        valid_pred,
        jnp.where(negated == 1, ~any_match, any_match),
        jnp.bool_(False),
    )
    return satisfied, pair_matrix


def evaluate_goal(
    rules: RuleSet,
    topology: WorldTopology,
    physics_state: PhysicsState,
    obj_shape: jax.Array,
    obj_color: jax.Array,
    obj_active: jax.Array,
    player_yaw: jax.Array,
    player_pitch: jax.Array,
    held_obj_idx: jax.Array,
    cfg: EnvConfig = EnvConfig(),
    contact_dist_matrix: jax.Array | None = None,
    los_fn: Callable[..., jax.Array] | None = None,
    precomputed_see_matrix: jax.Array | None = None,
) -> jax.Array:
    """Evaluate ``rules.goal`` predicate, returning scalar ``bool ()``."""
    satisfied, _ = evaluate_predicate_matrix(
        cond=rules.goal,
        topology=topology,
        physics_state=physics_state,
        obj_shape=obj_shape,
        obj_color=obj_color,
        obj_active=obj_active,
        player_yaw=player_yaw,
        player_pitch=player_pitch,
        held_obj_idx=held_obj_idx,
        cfg=cfg,
        contact_dist_matrix=contact_dist_matrix,
        los_fn=los_fn,
        precomputed_see_matrix=precomputed_see_matrix,
    )
    return satisfied


__all__ = [
    "CUBE_HALF_EXTENT",
    "PYRAMID_HALF_EXTENT",
    "SPHERE_RADIUS",
    "WALL_HALF_EXTENTS",
    "check_line_of_sight",
    "compute_geometric_surface_dist_matrix",
    "compute_see_matrix",
    "evaluate_goal",
    "evaluate_predicate_matrix",
    "get_shape_half_extents",
]
