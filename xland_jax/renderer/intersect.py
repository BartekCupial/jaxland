"""Branchless analytical ray-primitive intersections for XLand 2.0 in JAX.

All functions are pure-JAX, branchless, ``jax.jit``- and ``jax.vmap``-compatible,
and free of ``NaN``/``Inf`` in both forward evaluation and ``jax.grad``.

Conventions:
    - Coordinate frame: ``+Z`` up, right-handed.
    - Quaternions: scalar-first ``(w, x, y, z)``, active rotation ``v_world = R @ v_local``.
    - Yaw: ``yaw = 0`` faces ``+X``, rotating counter-clockwise around ``+Z``.
    - Canonical dynamic object dimensions (synchronized with ``EnvConfig``):
        - ``SHAPE_CUBE``: half-extents ``(0.30, 0.30, 0.30)``
        - ``SHAPE_SPHERE``: radius ``0.30``
        - ``SHAPE_PYRAMID``: square base half-extent ``0.30``, half-height ``0.30``
        - ``SHAPE_WALL``: half-extents ``(0.15, 0.65, 0.75)``
        - ``SHAPE_PLAYER``: vertical capsule ``radius = 0.35``, ``height = 1.20``
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

# =============================================================================
# Numerical & Sentinel Constants
# =============================================================================
T_MISS: float = 1e9
EPS_DIR: float = 1e-8
EPS_NORM: float = 1e-12
T_MIN_DEFAULT: float = 1e-4

# Canonical dynamic object metric dimensions (meters)
CUBE_HALF_EXTENTS: tuple[float, float, float] = (0.30, 0.30, 0.30)
SPHERE_RADIUS: float = 0.30
PYRAMID_HALF_BASE: float = 0.30
PYRAMID_HALF_HEIGHT: float = 0.30
WALL_HALF_EXTENTS: tuple[float, float, float] = (0.15, 0.65, 0.75)
DEFAULT_PLAYER_RADIUS: float = 0.35
DEFAULT_PLAYER_HEIGHT: float = 1.20


# =============================================================================
# Quaternion & Reciprocal Helpers
# =============================================================================
def safe_quat_to_mat(quat: jax.Array) -> jax.Array:
    """Convert scalar-first ``(w, x, y, z)`` quaternion(s) to rotation matrix ``R``.

    Zero-norm quaternions fall back cleanly to the identity rotation ``[1, 0, 0, 0]``
    with finite forward and gradient values.

    Args:
        quat: ``(..., 4)`` float array in ``(w, x, y, z)`` order.

    Returns:
        ``(..., 3, 3)`` float32 rotation matrix ``R`` such that ``v_world = R @ v_local``.
    """
    q = jnp.asarray(quat, dtype=jnp.float32)
    q_sq = jnp.sum(q * q, axis=-1, keepdims=True)
    identity_q = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    q_normed = q * jax.lax.rsqrt(jnp.maximum(q_sq, EPS_NORM))
    q_safe = jnp.where(q_sq > EPS_NORM, q_normed, identity_q)

    w = q_safe[..., 0]
    x = q_safe[..., 1]
    y = q_safe[..., 2]
    z = q_safe[..., 3]

    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z

    row0 = jnp.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], axis=-1)
    row1 = jnp.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], axis=-1)
    row2 = jnp.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], axis=-1)
    return jnp.stack([row0, row1, row2], axis=-2)


def safe_inv_dir(d: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Compute branchless reciprocal direction ``1 / d`` avoiding ``0 * inf = NaN``.

    Args:
        d: ``(..., 3)`` ray direction vector(s).

    Returns:
        Tuple ``(inv_d, d_sign)``, each ``(..., 3)`` float32.
    """
    d_f = jnp.asarray(d, dtype=jnp.float32)
    d_sign = jnp.where(d_f >= 0.0, 1.0, -1.0)
    d_safe = jnp.where(jnp.abs(d_f) < EPS_DIR, d_sign * EPS_DIR, d_f)
    return 1.0 / d_safe, d_sign


# =============================================================================
# Ray-AABB & Ray-OBB (Slab Method)
# =============================================================================
def _slab_intersect_local(
    o_local: jax.Array,
    d_local: jax.Array,
    half_extents: jax.Array,
    t_min: float | jax.Array,
    t_max: float | jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    inv_d, d_sign = safe_inv_dir(d_local)
    t1 = (-half_extents - o_local) * inv_d
    t2 = (half_extents - o_local) * inv_d
    t_mins = jnp.minimum(t1, t2)
    t_maxs = jnp.maximum(t1, t2)

    t_enter = jnp.max(t_mins, axis=-1)
    t_exit = jnp.min(t_maxs, axis=-1)
    from_outside = t_enter > t_min
    t_hit = jnp.where(from_outside, t_enter, t_exit)
    hit = (t_exit >= t_enter) & (t_hit > t_min) & (t_hit < t_max)

    enter_n = -d_sign * jax.nn.one_hot(jnp.argmax(t_mins, axis=-1), 3, dtype=o_local.dtype)
    exit_n = d_sign * jax.nn.one_hot(jnp.argmin(t_maxs, axis=-1), 3, dtype=o_local.dtype)
    n_local = jnp.where(from_outside[..., None], enter_n, exit_n)
    t_out = jnp.where(hit, t_hit, jnp.asarray(T_MISS, dtype=jnp.float32))
    return t_out, n_local, hit


def _slab_hit_local(
    o_local: jax.Array,
    d_local: jax.Array,
    half_extents: jax.Array,
    t_min: float | jax.Array,
    t_max: float | jax.Array,
) -> jax.Array:
    inv_d, _ = safe_inv_dir(d_local)
    t1 = (-half_extents - o_local) * inv_d
    t2 = (half_extents - o_local) * inv_d
    t_mins = jnp.minimum(t1, t2)
    t_maxs = jnp.maximum(t1, t2)

    t_enter = jnp.max(t_mins, axis=-1)
    t_exit = jnp.min(t_maxs, axis=-1)
    t_hit = jnp.where(t_enter > t_min, t_enter, t_exit)
    return (t_exit >= t_enter) & (t_hit > t_min) & (t_hit < t_max)


def intersect_aabb(
    o: jax.Array,
    d: jax.Array,
    box_pos: jax.Array,
    box_size: jax.Array,
    t_min: float | jax.Array = T_MIN_DEFAULT,
    t_max: float | jax.Array = T_MISS,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Branchless ray-AABB intersection using center and half-extents.

    Args:
        o: ``(..., 3)`` ray origin.
        d: ``(..., 3)`` ray direction.
        box_pos: ``(..., 3)`` AABB center.
        box_size: ``(..., 3)`` AABB half-extents.
        t_min: Minimum valid ray parameter.
        t_max: Maximum valid ray parameter.

    Returns:
        ``(t, normal, hit)`` where ``t`` is ``T_MISS`` on miss and ``normal`` is unit outward.
    """
    o_l = jnp.asarray(o, dtype=jnp.float32) - jnp.asarray(box_pos, dtype=jnp.float32)
    d_l = jnp.asarray(d, dtype=jnp.float32)
    h = jnp.asarray(box_size, dtype=jnp.float32)
    return _slab_intersect_local(o_l, d_l, h, t_min, t_max)


def intersect_aabb_hit(
    o: jax.Array,
    d: jax.Array,
    box_pos: jax.Array,
    box_size: jax.Array,
    t_min: float | jax.Array = T_MIN_DEFAULT,
    t_max: float | jax.Array = T_MISS,
) -> jax.Array:
    """Fast boolean-only ray-AABB hit test (no normal computation)."""
    o_l = jnp.asarray(o, dtype=jnp.float32) - jnp.asarray(box_pos, dtype=jnp.float32)
    d_l = jnp.asarray(d, dtype=jnp.float32)
    h = jnp.asarray(box_size, dtype=jnp.float32)
    return _slab_hit_local(o_l, d_l, h, t_min, t_max)


def intersect_obb(
    o: jax.Array,
    d: jax.Array,
    pos: jax.Array,
    quat: jax.Array,
    half_extents: jax.Array,
    t_min: float | jax.Array = T_MIN_DEFAULT,
    t_max: float | jax.Array = T_MISS,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Branchless ray-OBB intersection with scalar-first ``(w, x, y, z)`` orientation.

    Args:
        o: ``(..., 3)`` ray origin.
        d: ``(..., 3)`` ray direction.
        pos: ``(..., 3)`` OBB world center.
        quat: ``(..., 4)`` scalar-first ``(w, x, y, z)`` orientation.
        half_extents: ``(..., 3)`` OBB local half-extents.
        t_min: Minimum valid ray parameter.
        t_max: Maximum valid ray parameter.

    Returns:
        ``(t, normal_world, hit)``.
    """
    rot = safe_quat_to_mat(quat)
    return intersect_obb_with_mat(o, d, pos, rot, half_extents, t_min, t_max)


def intersect_obb_with_mat(
    o: jax.Array,
    d: jax.Array,
    pos: jax.Array,
    rot: jax.Array,
    half_extents: jax.Array,
    t_min: float | jax.Array = T_MIN_DEFAULT,
    t_max: float | jax.Array = T_MISS,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Ray-OBB intersection using precomputed rotation matrix ``rot`` (local -> world)."""
    delta = jnp.asarray(o, dtype=jnp.float32) - jnp.asarray(pos, dtype=jnp.float32)
    d_f = jnp.asarray(d, dtype=jnp.float32)
    h = jnp.asarray(half_extents, dtype=jnp.float32)

    # Local ray: R^T @ v
    o_l = jnp.einsum("...ji,...j->...i", rot, delta)
    d_l = jnp.einsum("...ji,...j->...i", rot, d_f)
    t_out, n_local, hit = _slab_intersect_local(o_l, d_l, h, t_min, t_max)
    n_world = jnp.einsum("...ij,...j->...i", rot, n_local)
    return t_out, n_world, hit


def intersect_obb_hit(
    o: jax.Array,
    d: jax.Array,
    pos: jax.Array,
    quat: jax.Array,
    half_extents: jax.Array,
    t_min: float | jax.Array = T_MIN_DEFAULT,
    t_max: float | jax.Array = T_MISS,
) -> jax.Array:
    """Fast boolean-only ray-OBB hit test."""
    rot = safe_quat_to_mat(quat)
    return intersect_obb_with_mat_hit(o, d, pos, rot, half_extents, t_min, t_max)


def intersect_obb_with_mat_hit(
    o: jax.Array,
    d: jax.Array,
    pos: jax.Array,
    rot: jax.Array,
    half_extents: jax.Array,
    t_min: float | jax.Array = T_MIN_DEFAULT,
    t_max: float | jax.Array = T_MISS,
) -> jax.Array:
    """Fast boolean-only ray-OBB hit test with precomputed rotation matrix ``rot``."""
    delta = jnp.asarray(o, dtype=jnp.float32) - jnp.asarray(pos, dtype=jnp.float32)
    d_f = jnp.asarray(d, dtype=jnp.float32)
    h = jnp.asarray(half_extents, dtype=jnp.float32)
    o_l = jnp.einsum("...ji,...j->...i", rot, delta)
    d_l = jnp.einsum("...ji,...j->...i", rot, d_f)
    return _slab_hit_local(o_l, d_l, h, t_min, t_max)


# =============================================================================
# Ray-Sphere (Precision-Improved Quadratic)
# =============================================================================
def intersect_sphere(
    o: jax.Array,
    d: jax.Array,
    center: jax.Array,
    radius: float | jax.Array,
    t_min: float | jax.Array = T_MIN_DEFAULT,
    t_max: float | jax.Array = T_MISS,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Branchless ray-sphere intersection using precision-improved discriminant.

    Assumes ``d`` is unit-normalized. Handles grazing tangents (``disc == 0``),
    rays originating inside the sphere, and keeps ``jax.grad`` finite at all points.
    """
    o_f = jnp.asarray(o, dtype=jnp.float32)
    d_f = jnp.asarray(d, dtype=jnp.float32)
    c_f = jnp.asarray(center, dtype=jnp.float32)
    r_f = jnp.asarray(radius, dtype=jnp.float32)

    oc = o_f - c_f
    b = jnp.sum(oc * d_f, axis=-1)
    v_perp = oc - b[..., None] * d_f
    disc = r_f * r_f - jnp.sum(v_perp * v_perp, axis=-1)

    has_disc = disc >= 0.0
    sqrt_disc = jnp.where(disc > EPS_NORM, jnp.sqrt(jnp.maximum(disc, EPS_NORM)), 0.0)
    t0 = -b - sqrt_disc
    t1 = -b + sqrt_disc
    t_hit = jnp.where(t0 > t_min, t0, t1)
    hit = has_disc & (t_hit > t_min) & (t_hit < t_max)

    diff = (o_f + t_hit[..., None] * d_f) - c_f
    diff_sq = jnp.sum(diff * diff, axis=-1, keepdims=True)
    n_raw = diff * jax.lax.rsqrt(jnp.maximum(diff_sq, EPS_NORM))
    fallback_n = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)
    n_world = jnp.where(diff_sq > EPS_NORM, n_raw, fallback_n)
    t_out = jnp.where(hit, t_hit, jnp.asarray(T_MISS, dtype=jnp.float32))
    return t_out, n_world, hit


def intersect_sphere_hit(
    o: jax.Array,
    d: jax.Array,
    center: jax.Array,
    radius: float | jax.Array,
    t_min: float | jax.Array = T_MIN_DEFAULT,
    t_max: float | jax.Array = T_MISS,
) -> jax.Array:
    """Fast boolean-only ray-sphere hit test (assumes unit ``d``)."""
    o_f = jnp.asarray(o, dtype=jnp.float32)
    d_f = jnp.asarray(d, dtype=jnp.float32)
    c_f = jnp.asarray(center, dtype=jnp.float32)
    r_f = jnp.asarray(radius, dtype=jnp.float32)

    oc = o_f - c_f
    b = jnp.sum(oc * d_f, axis=-1)
    v_perp = oc - b[..., None] * d_f
    disc = r_f * r_f - jnp.sum(v_perp * v_perp, axis=-1)
    sqrt_disc = jnp.where(disc > EPS_NORM, jnp.sqrt(jnp.maximum(disc, EPS_NORM)), 0.0)
    t0 = -b - sqrt_disc
    t1 = -b + sqrt_disc
    t_hit = jnp.where(t0 > t_min, t0, t1)
    return (disc >= 0.0) & (t_hit > t_min) & (t_hit < t_max)


# =============================================================================
# 5-Plane Convex Polyhedra (Ramp / Wedge & Square Pyramid)
# =============================================================================
def ramp_planes_world(
    ramp_pos: jax.Array,
    ramp_yaw: jax.Array,
    ramp_size: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Build world-space 5 outward half-spaces ``(normals, dists)`` for ramp wedge(s).

    At ``ramp_yaw = 0``, the ramp slopes linearly upward from ``(-hx, -hz)`` to
    ``(+hx, +hz)`` in its local frame centered at ``ramp_pos``.

    Args:
        ramp_pos: ``(..., 3)`` ramp center(s).
        ramp_yaw: ``(...)`` yaw angle(s) in radians around ``+Z`` (CCW).
        ramp_size: ``(..., 3)`` half-extents ``(hx, hy, hz)``.

    Returns:
        ``(normals_world, dists_world)`` with shapes ``(..., 5, 3)`` and ``(..., 5)``.
    """
    pos = jnp.asarray(ramp_pos, dtype=jnp.float32)
    yaw = jnp.asarray(ramp_yaw, dtype=jnp.float32)
    size = jnp.asarray(ramp_size, dtype=jnp.float32)

    hx = size[..., 0]
    hy = size[..., 1]
    hz = size[..., 2]

    len_sq = hx * hx + hz * hz
    inv_len = jax.lax.rsqrt(jnp.maximum(len_sq, EPS_NORM))
    has_slope = len_sq > EPS_NORM
    sx = jnp.where(has_slope, -hz * inv_len, 0.0)
    sz = jnp.where(has_slope, hx * inv_len, 1.0)

    zeros = jnp.zeros_like(hx)
    ones = jnp.ones_like(hx)

    # Local planes: Base (-Z), Back (+X), Left (+Y), Right (-Y), Sloped top
    n0 = jnp.stack([zeros, zeros, -ones], axis=-1)
    n1 = jnp.stack([ones, zeros, zeros], axis=-1)
    n2 = jnp.stack([zeros, ones, zeros], axis=-1)
    n3 = jnp.stack([zeros, -ones, zeros], axis=-1)
    n4 = jnp.stack([sx, zeros, sz], axis=-1)
    n_local = jnp.stack([n0, n1, n2, n3, n4], axis=-2)  # (..., 5, 3)

    d_local = jnp.stack([hz, hx, hy, hy, zeros], axis=-1)  # (..., 5)

    c = jnp.cos(yaw)[..., None]
    s = jnp.sin(yaw)[..., None]
    nx_l = n_local[..., 0]
    ny_l = n_local[..., 1]
    nz_l = n_local[..., 2]
    n_world = jnp.stack([c * nx_l - s * ny_l, s * nx_l + c * ny_l, nz_l], axis=-1)
    d_world = d_local + jnp.sum(n_world * pos[..., None, :], axis=-1)
    return n_world, d_world


def pyramid_planes_world(
    obj_pos: jax.Array,
    obj_quat: jax.Array,
    half_base_xy: float | jax.Array = PYRAMID_HALF_BASE,
    half_height: float | jax.Array = PYRAMID_HALF_HEIGHT,
) -> tuple[jax.Array, jax.Array]:
    """Build world-space 5 outward half-spaces ``(normals, dists)`` for square pyramid(s).

    Local frame has square base at ``z = -half_height`` with half-extents
    ``(half_base_xy, half_base_xy)`` and apex at ``(0, 0, +half_height)``.

    Args:
        obj_pos: ``(..., 3)`` pyramid center(s).
        obj_quat: ``(..., 4)`` scalar-first ``(w, x, y, z)`` orientation(s).
        half_base_xy: Half-width of square base (or ``(...,)`` array).
        half_height: Half-height from center to apex/base (or ``(...,)`` array).

    Returns:
        ``(normals_world, dists_world)`` with shapes ``(..., 5, 3)`` and ``(..., 5)``.
    """
    pos = jnp.asarray(obj_pos, dtype=jnp.float32)
    rot = safe_quat_to_mat(obj_quat)
    b = jnp.broadcast_to(jnp.asarray(half_base_xy, dtype=jnp.float32), pos.shape[:-1])
    h = jnp.broadcast_to(jnp.asarray(half_height, dtype=jnp.float32), pos.shape[:-1])

    len_sq = 4.0 * h * h + b * b
    inv_len = jax.lax.rsqrt(jnp.maximum(len_sq, EPS_NORM))
    valid = len_sq > EPS_NORM
    nx = jnp.where(valid, 2.0 * h * inv_len, 1.0)
    nz = jnp.where(valid, b * inv_len, 0.0)
    d_side = jnp.where(valid, b * h * inv_len, 0.0)

    zeros = jnp.zeros_like(b)
    ones = jnp.ones_like(b)

    # Base (-Z), +X, -X, +Y, -Y faces
    n0 = jnp.stack([zeros, zeros, -ones], axis=-1)
    n1 = jnp.stack([nx, zeros, nz], axis=-1)
    n2 = jnp.stack([-nx, zeros, nz], axis=-1)
    n3 = jnp.stack([zeros, nx, nz], axis=-1)
    n4 = jnp.stack([zeros, -nx, nz], axis=-1)
    n_local = jnp.stack([n0, n1, n2, n3, n4], axis=-2)  # (..., 5, 3)
    d_local = jnp.stack([h, d_side, d_side, d_side, d_side], axis=-1)  # (..., 5)

    n_world = jnp.einsum("...ij,...pj->...pi", rot, n_local)
    d_world = d_local + jnp.sum(n_world * pos[..., None, :], axis=-1)
    return n_world, d_world


def intersect_convex_5planes(
    o: jax.Array,
    d: jax.Array,
    normals: jax.Array,
    dists: jax.Array,
    t_min: float | jax.Array = T_MIN_DEFAULT,
    t_max: float | jax.Array = T_MISS,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Branchless ray vs. 5-plane convex polyhedron (``n_i . x <= d_i``).

    Args:
        o: ``(..., 3)`` ray origin.
        d: ``(..., 3)`` ray direction.
        normals: ``(..., 5, 3)`` outward unit plane normals.
        dists: ``(..., 5)`` plane offsets ``n_i . x = d_i``.
        t_min: Minimum valid ray parameter.
        t_max: Maximum valid ray parameter.

    Returns:
        ``(t, normal, hit)``.
    """
    o_f = jnp.asarray(o, dtype=jnp.float32)
    d_f = jnp.asarray(d, dtype=jnp.float32)
    n_f = jnp.asarray(normals, dtype=jnp.float32)
    dist_f = jnp.asarray(dists, dtype=jnp.float32)

    s = jnp.sum(n_f * o_f[..., None, :], axis=-1) - dist_f
    v = jnp.sum(n_f * d_f[..., None, :], axis=-1)

    parallel = jnp.abs(v) < EPS_DIR
    miss_parallel = jnp.any(parallel & (s > 0.0), axis=-1)
    v_sign = jnp.where(v >= 0.0, 1.0, -1.0)
    v_safe = jnp.where(parallel, v_sign * EPS_DIR, v)
    t_plane = -s / v_safe

    t_enter_cand = jnp.where(v < -EPS_DIR, t_plane, -T_MISS)
    t_exit_cand = jnp.where(v > EPS_DIR, t_plane, T_MISS)
    t_enter = jnp.max(t_enter_cand, axis=-1)
    t_exit = jnp.min(t_exit_cand, axis=-1)

    from_outside = t_enter > t_min
    t_hit = jnp.where(from_outside, t_enter, t_exit)
    hit = (~miss_parallel) & (t_exit >= t_enter) & (t_hit > t_min) & (t_hit < t_max)

    enter_oh = jax.nn.one_hot(jnp.argmax(t_enter_cand, axis=-1), 5, dtype=n_f.dtype)
    exit_oh = jax.nn.one_hot(jnp.argmin(t_exit_cand, axis=-1), 5, dtype=n_f.dtype)
    enter_n = jnp.sum(n_f * enter_oh[..., None], axis=-2)
    exit_n = jnp.sum(n_f * exit_oh[..., None], axis=-2)
    n_out = jnp.where(from_outside[..., None], enter_n, exit_n)

    t_out = jnp.where(hit, t_hit, jnp.asarray(T_MISS, dtype=jnp.float32))
    return t_out, n_out, hit


def intersect_convex_5planes_hit(
    o: jax.Array,
    d: jax.Array,
    normals: jax.Array,
    dists: jax.Array,
    t_min: float | jax.Array = T_MIN_DEFAULT,
    t_max: float | jax.Array = T_MISS,
) -> jax.Array:
    """Fast boolean-only ray vs. 5-plane convex polyhedron hit test."""
    o_f = jnp.asarray(o, dtype=jnp.float32)
    d_f = jnp.asarray(d, dtype=jnp.float32)
    n_f = jnp.asarray(normals, dtype=jnp.float32)
    dist_f = jnp.asarray(dists, dtype=jnp.float32)

    s = jnp.sum(n_f * o_f[..., None, :], axis=-1) - dist_f
    v = jnp.sum(n_f * d_f[..., None, :], axis=-1)

    parallel = jnp.abs(v) < EPS_DIR
    miss_parallel = jnp.any(parallel & (s > 0.0), axis=-1)
    v_sign = jnp.where(v >= 0.0, 1.0, -1.0)
    v_safe = jnp.where(parallel, v_sign * EPS_DIR, v)
    t_plane = -s / v_safe

    t_enter_cand = jnp.where(v < -EPS_DIR, t_plane, -T_MISS)
    t_exit_cand = jnp.where(v > EPS_DIR, t_plane, T_MISS)
    t_enter = jnp.max(t_enter_cand, axis=-1)
    t_exit = jnp.min(t_exit_cand, axis=-1)
    t_hit = jnp.where(t_enter > t_min, t_enter, t_exit)
    return (~miss_parallel) & (t_exit >= t_enter) & (t_hit > t_min) & (t_hit < t_max)


# =============================================================================
# Ray-Player Capsule (Vertical +Z Aligned, Boundary-Partitioned)
# =============================================================================
def _capsule_candidates(
    o_f: jax.Array,
    d_f: jax.Array,
    c_f: jax.Array,
    r_f: jax.Array,
    hl: jax.Array,
    t_min: float | jax.Array,
    t_max: float | jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute the 6 boundary-partitioned candidate root distances and normals."""
    oc = o_f - c_f
    ox, oy, oz = oc[..., 0], oc[..., 1], oc[..., 2]
    dx, dy, dz = d_f[..., 0], d_f[..., 1], d_f[..., 2]
    r_sq = r_f * r_f

    # 1. Finite cylinder wall: |z_hit| <= hl + 1e-6
    a = dx * dx + dy * dy
    b = ox * dx + oy * dy
    c = ox * ox + oy * oy - r_sq
    disc_c = b * b - a * c
    valid_a = a > 1e-10
    a_safe = jnp.where(valid_a, a, 1.0)
    sqrt_dc = jnp.where(disc_c > EPS_NORM, jnp.sqrt(jnp.maximum(disc_c, EPS_NORM)), 0.0)
    tc0 = (-b - sqrt_dc) / a_safe
    tc1 = (-b + sqrt_dc) / a_safe

    def _cyl_valid(tc: jax.Array) -> jax.Array:
        zc = oz + tc * dz
        return valid_a & (disc_c >= 0.0) & (jnp.abs(zc) <= hl + 1e-6) & (tc > t_min) & (tc < t_max)

    vc0 = _cyl_valid(tc0)
    vc1 = _cyl_valid(tc1)

    # 2. Bottom hemisphere centered at (0, 0, -hl), clipped to oz_rel <= +1e-6
    oc_b = jnp.stack([ox, oy, oz + hl], axis=-1)
    bb = jnp.sum(oc_b * d_f, axis=-1)
    vp_b = oc_b - bb[..., None] * d_f
    disc_b = r_sq - jnp.sum(vp_b * vp_b, axis=-1)
    sqrt_db = jnp.where(disc_b > EPS_NORM, jnp.sqrt(jnp.maximum(disc_b, EPS_NORM)), 0.0)
    tb0 = -bb - sqrt_db
    tb1 = -bb + sqrt_db
    vb0 = (disc_b >= 0.0) & (oc_b[..., 2] + tb0 * dz <= 1e-6) & (tb0 > t_min) & (tb0 < t_max)
    vb1 = (disc_b >= 0.0) & (oc_b[..., 2] + tb1 * dz <= 1e-6) & (tb1 > t_min) & (tb1 < t_max)

    # 3. Top hemisphere centered at (0, 0, +hl), clipped to oz_rel >= -1e-6
    oc_t = jnp.stack([ox, oy, oz - hl], axis=-1)
    bt = jnp.sum(oc_t * d_f, axis=-1)
    vp_t = oc_t - bt[..., None] * d_f
    disc_t = r_sq - jnp.sum(vp_t * vp_t, axis=-1)
    sqrt_dt = jnp.where(disc_t > EPS_NORM, jnp.sqrt(jnp.maximum(disc_t, EPS_NORM)), 0.0)
    tt0 = -bt - sqrt_dt
    tt1 = -bt + sqrt_dt
    vt0 = (disc_t >= 0.0) & (oc_t[..., 2] + tt0 * dz >= -1e-6) & (tt0 > t_min) & (tt0 < t_max)
    vt1 = (disc_t >= 0.0) & (oc_t[..., 2] + tt1 * dz >= -1e-6) & (tt1 > t_min) & (tt1 < t_max)

    ts_raw = jnp.stack([tc0, tc1, tb0, tb1, tt0, tt1], axis=-1)
    valids = jnp.stack([vc0, vc1, vb0, vb1, vt0, vt1], axis=-1)
    ts = jnp.where(valids, ts_raw, jnp.asarray(T_MISS, dtype=jnp.float32))
    return ts, valids, oc


def intersect_capsule(
    o: jax.Array,
    d: jax.Array,
    center: jax.Array,
    radius: float | jax.Array = DEFAULT_PLAYER_RADIUS,
    height: float | jax.Array = DEFAULT_PLAYER_HEIGHT,
    t_min: float | jax.Array = T_MIN_DEFAULT,
    t_max: float | jax.Array = T_MISS,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Branchless ray vs. vertical ``+Z``-aligned capsule intersection.

    Partitions the capsule boundary into cylinder wall + clipped bottom/top
    hemispheres so rays starting inside the top hemisphere (e.g., ``eye_pos``)
    exit cleanly without hitting internal seams, and vertical rays work without
    singularities. Assumes ``d`` is unit-normalized.
    """
    o_f = jnp.asarray(o, dtype=jnp.float32)
    d_f = jnp.asarray(d, dtype=jnp.float32)
    c_f = jnp.asarray(center, dtype=jnp.float32)
    r_f = jnp.asarray(radius, dtype=jnp.float32)
    h_f = jnp.asarray(height, dtype=jnp.float32)
    hl = jnp.maximum(0.0, 0.5 * h_f - r_f)

    ts, valids, oc = _capsule_candidates(o_f, d_f, c_f, r_f, hl, t_min, t_max)
    best_idx = jnp.argmin(ts, axis=-1)
    t_hit = jnp.min(ts, axis=-1)
    hit = jnp.any(valids, axis=-1) & (t_hit < t_max)

    # Normal center z-offset per candidate: cyl -> z_hit (so diff_z=0), bot -> -hl, top -> +hl
    p_rel = oc + t_hit[..., None] * d_f
    is_cyl = best_idx < 2
    is_bot = (best_idx == 2) | (best_idx == 3)
    nz_offset = jnp.where(is_cyl, p_rel[..., 2], jnp.where(is_bot, -hl, hl))
    diff = jnp.stack([p_rel[..., 0], p_rel[..., 1], p_rel[..., 2] - nz_offset], axis=-1)
    diff_sq = jnp.sum(diff * diff, axis=-1, keepdims=True)
    n_raw = diff * jax.lax.rsqrt(jnp.maximum(diff_sq, EPS_NORM))
    fallback_n = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)
    n_world = jnp.where(diff_sq > EPS_NORM, n_raw, fallback_n)

    t_out = jnp.where(hit, t_hit, jnp.asarray(T_MISS, dtype=jnp.float32))
    return t_out, n_world, hit


def intersect_capsule_hit(
    o: jax.Array,
    d: jax.Array,
    center: jax.Array,
    radius: float | jax.Array = DEFAULT_PLAYER_RADIUS,
    height: float | jax.Array = DEFAULT_PLAYER_HEIGHT,
    t_min: float | jax.Array = T_MIN_DEFAULT,
    t_max: float | jax.Array = T_MISS,
) -> jax.Array:
    """Fast boolean-only ray vs. vertical capsule hit test (assumes unit ``d``)."""
    o_f = jnp.asarray(o, dtype=jnp.float32)
    d_f = jnp.asarray(d, dtype=jnp.float32)
    c_f = jnp.asarray(center, dtype=jnp.float32)
    r_f = jnp.asarray(radius, dtype=jnp.float32)
    h_f = jnp.asarray(height, dtype=jnp.float32)
    hl = jnp.maximum(0.0, 0.5 * h_f - r_f)

    _, valids, _ = _capsule_candidates(o_f, d_f, c_f, r_f, hl, t_min, t_max)
    return jnp.any(valids, axis=-1)


__all__ = [
    "CUBE_HALF_EXTENTS",
    "DEFAULT_PLAYER_HEIGHT",
    "DEFAULT_PLAYER_RADIUS",
    "EPS_DIR",
    "EPS_NORM",
    "PYRAMID_HALF_BASE",
    "PYRAMID_HALF_HEIGHT",
    "SPHERE_RADIUS",
    "T_MIN_DEFAULT",
    "T_MISS",
    "WALL_HALF_EXTENTS",
    "intersect_aabb",
    "intersect_aabb_hit",
    "intersect_capsule",
    "intersect_capsule_hit",
    "intersect_convex_5planes",
    "intersect_convex_5planes_hit",
    "intersect_obb",
    "intersect_obb_hit",
    "intersect_obb_with_mat",
    "intersect_obb_with_mat_hit",
    "intersect_sphere",
    "intersect_sphere_hit",
    "pyramid_planes_world",
    "ramp_planes_world",
    "safe_inv_dir",
    "safe_quat_to_mat",
]
