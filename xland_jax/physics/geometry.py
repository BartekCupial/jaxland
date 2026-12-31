"""Shared pure-JAX geometry primitives, raycasts, and exact (25, 25) GJK distances.

All dimensions and conventions are synchronized with ``xland_jax/renderer/intersect.py``,
``xland_jax/types.py``, and ``xland_jax/config.py``:
    - Coordinate frame: ``+Z`` up, right-handed, SI meters.
    - Quaternions: scalar-first ``(w, x, y, z)``, active rotation ``v_world = R @ v_local``.
    - Yaw: ``yaw = 0`` faces ``+X``, rotating counter-clockwise around ``+Z``.
    - Ramps: at ``ramp_yaw = 0``, ascends along ``+X`` from ``(-hx, -hz)`` to ``(+hx, +hz)``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from xland_jax.config import EnvConfig
from xland_jax.types import (
    SHAPE_PYRAMID,
    SHAPE_SPHERE,
    SHAPE_WALL,
    WorldTopology,
)

# =============================================================================
# Canonical Physical Dimensions & Masses (Synchronized with renderer/intersect.py)
# =============================================================================
CUBE_HALF_EXTENTS: tuple[float, float, float] = (0.30, 0.30, 0.30)
SPHERE_RADIUS: float = 0.30
PYRAMID_HALF_BASE: float = 0.30
PYRAMID_HALF_HEIGHT: float = 0.30
WALL_HALF_EXTENTS: tuple[float, float, float] = (0.15, 0.65, 0.75)

CUBE_MASS: float = 2.5
SPHERE_MASS: float = 2.5
PYRAMID_MASS: float = 2.5
WALL_MASS: float = 6.0
PLAYER_MASS: float = 20.0

DEFAULT_PLAYER_RADIUS: float = 0.35
DEFAULT_PLAYER_HEIGHT: float = 1.20

PARKING_POS_Z: float = -50.0
TERRAIN_PARKING_Z: float = -200.0
SENTINEL_DISTANCE: float = 1e6
GRAVITY: float = 9.81

T_MISS: float = 1e9
EPS: float = 1e-8
EPS_NORM: float = 1e-12


# =============================================================================
# Quaternion & Vector Helpers (Scalar-First wxyz)
# =============================================================================
def safe_quat_normalize(quat: jax.Array) -> jax.Array:
    """Normalize scalar-first ``(w, x, y, z)`` quaternion with identity fallback."""
    q = jnp.asarray(quat, dtype=jnp.float32)
    sq = jnp.sum(q * q, axis=-1, keepdims=True)
    ident = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    q_norm = q * jax.lax.rsqrt(jnp.maximum(sq, EPS_NORM))
    return jnp.where(sq > EPS_NORM, q_norm, ident)


def safe_quat_to_mat(quat: jax.Array) -> jax.Array:
    """Convert scalar-first ``(w, x, y, z)`` quaternion to ``(3, 3)`` rotation matrix."""
    q = safe_quat_normalize(quat)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    row0 = jnp.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], axis=-1)
    row1 = jnp.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], axis=-1)
    row2 = jnp.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], axis=-1)
    return jnp.stack([row0, row1, row2], axis=-2)


def quat_mul(q1: jax.Array, q2: jax.Array) -> jax.Array:
    """Hamilton product of scalar-first ``(w, x, y, z)`` quaternions."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return jnp.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_conj(q: jax.Array) -> jax.Array:
    """Conjugate (inverse for unit quaternions) of ``(w, x, y, z)``."""
    return q * jnp.array([1.0, -1.0, -1.0, -1.0], dtype=jnp.float32)


def quat_rotate(q: jax.Array, v: jax.Array) -> jax.Array:
    """Rotate 3-vector ``v`` by unit quaternion ``q`` (``R(q) @ v``)."""
    q_v = jnp.concatenate([jnp.zeros_like(v[..., :1]), v], axis=-1)
    return quat_mul(quat_mul(q, q_v), quat_conj(q))[..., 1:]


def quat_rotate_inv(q: jax.Array, v: jax.Array) -> jax.Array:
    """Rotate 3-vector ``v`` by inverse of unit quaternion ``q`` (``R(q)^T @ v``)."""
    return quat_rotate(quat_conj(q), v)


def yaw_to_quat(yaw: jax.Array) -> jax.Array:
    """Convert yaw angle around ``+Z`` (radians) to ``(w, x, y, z)`` quaternion."""
    half = 0.5 * jnp.asarray(yaw, dtype=jnp.float32)
    zeros = jnp.zeros_like(half)
    return jnp.stack([jnp.cos(half), zeros, zeros, jnp.sin(half)], axis=-1)


def yaw_pitch_to_dir(yaw: jax.Array, pitch: jax.Array) -> jax.Array:
    """Compute unit gaze vector from yaw (CCW around +Z from +X) and pitch (+Z up)."""
    cp = jnp.cos(pitch)
    return jnp.stack([cp * jnp.cos(yaw), cp * jnp.sin(yaw), jnp.sin(pitch)], axis=-1)


def clamp_norm(v: jax.Array, max_norm: float | jax.Array) -> jax.Array:
    """Clamp Euclidean norm of vector ``v`` to ``max_norm`` without NaNs at zero."""
    sq = jnp.sum(v * v, axis=-1, keepdims=True)
    norm = jnp.sqrt(jnp.maximum(sq, EPS_NORM))
    scale = jnp.minimum(1.0, max_norm / norm)
    return jnp.where(sq > EPS_NORM, v * scale, v)


# =============================================================================
# Arena Floor, Perimeter Walls & Ramp Transform Helpers
# =============================================================================
def get_perimeter_walls_4(cfg: EnvConfig) -> tuple[jax.Array, jax.Array]:
    """Return 4 outer boundary wall AABBs ``(pos (4, 3), half_size (4, 3))``.

    Encloses ``[0, W_x] x [0, W_y]`` with thickness ``0.5m`` and height ``cfg.wall_height``.
    """
    wx, wy = cfg.arena_size_xy
    h = float(cfg.wall_height)
    ht = 0.25  # half-thickness (0.5m total)
    hh = 0.5 * h
    pos = jnp.array(
        [
            [-ht, 0.5 * wy, hh],       # West (x <= 0)
            [wx + ht, 0.5 * wy, hh],   # East (x >= wx)
            [0.5 * wx, -ht, hh],       # South (y <= 0)
            [0.5 * wx, wy + ht, hh],   # North (y >= wy)
        ],
        dtype=jnp.float32,
    )
    half_size = jnp.array(
        [
            [ht, 0.5 * wy + 2.0 * ht, hh],
            [ht, 0.5 * wy + 2.0 * ht, hh],
            [0.5 * wx + 2.0 * ht, ht, hh],
            [0.5 * wx + 2.0 * ht, ht, hh],
        ],
        dtype=jnp.float32,
    )
    return pos, half_size


def get_perimeter_walls_segmented(
    cfg: EnvConfig, segments_per_side: int = 3
) -> tuple[jax.Array, jax.Array]:
    """Return segmented outer perimeter walls to keep MJX geom ``rbound`` small.

    Returns ``(pos (4 * S, 3), half_size (4 * S, 3))``.
    """
    wx, wy = cfg.arena_size_xy
    h = float(cfg.wall_height)
    ht = 0.25
    hh = 0.5 * h
    s = segments_per_side

    seg_x = (wx + 4.0 * ht) / s
    seg_y = (wy + 4.0 * ht) / s
    hx_seg = 0.5 * seg_x + 0.02  # slight overlap prevents micro-seams
    hy_seg = 0.5 * seg_y + 0.02

    positions = []
    sizes = []
    # West & East (vary y)
    for k in range(s):
        cy = -2.0 * ht + (k + 0.5) * seg_y
        positions.append([-ht, cy, hh])
        sizes.append([ht, hy_seg, hh])
        positions.append([wx + ht, cy, hh])
        sizes.append([ht, hy_seg, hh])
    # South & North (vary x)
    for k in range(s):
        cx = -2.0 * ht + (k + 0.5) * seg_x
        positions.append([cx, -ht, hh])
        sizes.append([hx_seg, ht, hh])
        positions.append([cx, wy + ht, hh])
        sizes.append([hx_seg, ht, hh])

    return (
        jnp.array(positions, dtype=jnp.float32),
        jnp.array(sizes, dtype=jnp.float32),
    )


def ramp_planes_world(
    ramp_pos: jax.Array,
    ramp_yaw: jax.Array,
    ramp_size: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Build world-space 5 outward half-spaces ``(normals (..., 5, 3), dists (..., 5))``."""
    pos = jnp.asarray(ramp_pos, dtype=jnp.float32)
    yaw = jnp.asarray(ramp_yaw, dtype=jnp.float32)
    size = jnp.asarray(ramp_size, dtype=jnp.float32)

    hx, hy, hz = size[..., 0], size[..., 1], size[..., 2]
    len_sq = hx * hx + hz * hz
    inv_len = jax.lax.rsqrt(jnp.maximum(len_sq, EPS_NORM))
    has_slope = len_sq > EPS_NORM
    sx = jnp.where(has_slope, -hz * inv_len, 0.0)
    sz = jnp.where(has_slope, hx * inv_len, 1.0)

    zeros = jnp.zeros_like(hx)
    ones = jnp.ones_like(hx)
    n0 = jnp.stack([zeros, zeros, -ones], axis=-1)
    n1 = jnp.stack([ones, zeros, zeros], axis=-1)
    n2 = jnp.stack([zeros, ones, zeros], axis=-1)
    n3 = jnp.stack([zeros, -ones, zeros], axis=-1)
    n4 = jnp.stack([sx, zeros, sz], axis=-1)
    n_local = jnp.stack([n0, n1, n2, n3, n4], axis=-2)
    d_local = jnp.stack([hz, hx, hy, hy, zeros], axis=-1)

    c = jnp.cos(yaw)[..., None]
    s = jnp.sin(yaw)[..., None]
    nx_l, ny_l, nz_l = n_local[..., 0], n_local[..., 1], n_local[..., 2]
    n_world = jnp.stack([c * nx_l - s * ny_l, s * nx_l + c * ny_l, nz_l], axis=-1)
    d_world = d_local + jnp.sum(n_world * pos[..., None, :], axis=-1)
    return n_world, d_world


def ramp_to_tilted_box(
    ramp_pos: jax.Array,
    ramp_yaw: jax.Array,
    ramp_size: jax.Array,
    ramp_active: jax.Array,
    slab_half_thickness: float = 0.05,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Convert ramp wedges into tilted box slabs whose top face matches the ramp slope.

    Returns ``(box_pos (N, 3), box_quat (N, 4), box_half_size (N, 3))`` with inactive
    ramps parked safely at ``z = TERRAIN_PARKING_Z``.
    """
    hx = jnp.maximum(ramp_size[..., 0], 1e-3)
    hy = jnp.maximum(ramp_size[..., 1], 1e-3)
    hz = jnp.maximum(ramp_size[..., 2], 1e-3)

    slope_half_len = jnp.sqrt(hx * hx + hz * hz)
    theta = jnp.arctan2(hz, hx)

    # Local offset so the box's +Z face passes cleanly through (-hx, -hz) -> (+hx, +hz)
    sin_t = jnp.sin(theta)
    cos_t = jnp.cos(theta)
    t_slab = jnp.minimum(slab_half_thickness, 0.5 * hz)
    c_local = jnp.stack(
        [t_slab * sin_t, jnp.zeros_like(t_slab), -t_slab * cos_t], axis=-1
    )

    # Rotate local center by yaw around +Z
    cy = jnp.cos(ramp_yaw)
    sy = jnp.sin(ramp_yaw)
    c_rot = jnp.stack(
        [
            cy * c_local[..., 0] - sy * c_local[..., 1],
            sy * c_local[..., 0] + cy * c_local[..., 1],
            c_local[..., 2],
        ],
        axis=-1,
    )
    active_pos = ramp_pos + c_rot

    # Orientation: q_yaw * q_pitch(-theta)
    q_yaw = yaw_to_quat(ramp_yaw)
    half_neg_t = -0.5 * theta
    zeros = jnp.zeros_like(half_neg_t)
    q_pitch = jnp.stack(
        [jnp.cos(half_neg_t), zeros, jnp.sin(half_neg_t), zeros], axis=-1
    )
    active_quat = safe_quat_normalize(quat_mul(q_yaw, q_pitch))
    active_size = jnp.stack([slope_half_len, hy, t_slab], axis=-1)

    parked_pos = jnp.broadcast_to(
        jnp.array([0.0, 0.0, TERRAIN_PARKING_Z], dtype=jnp.float32), active_pos.shape
    )
    parked_quat = jnp.broadcast_to(
        jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), active_quat.shape
    )
    parked_size = jnp.broadcast_to(
        jnp.array([0.01, 0.01, 0.01], dtype=jnp.float32), active_size.shape
    )

    mask3 = ramp_active[..., None]
    mask4 = ramp_active[..., None]
    return (
        jnp.where(mask3, active_pos, parked_pos),
        jnp.where(mask4, active_quat, parked_quat),
        jnp.where(mask3, active_size, parked_size),
    )


def closest_point_wedge_local(
    p_local: jax.Array,
    half_extents: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact closest point and signed distance on canonical ramp wedge in local frame.

    At ``ramp_yaw = 0``, wedge is ``Triangle_uw((-hx,-hz), (+hx,-hz), (+hx,+hz)) x [-hy, +hy]``.

    Returns:
        ``(q_local (3,), signed_dist (), normal_local (3,))`` where ``normal_local`` points
        outward from the wedge toward ``p_local``.
    """
    u, v, w = p_local[0], p_local[1], p_local[2]
    hx = jnp.maximum(half_extents[0], 1e-5)
    hy = jnp.maximum(half_extents[1], 1e-5)
    hz = jnp.maximum(half_extents[2], 1e-5)

    inv_l = jax.lax.rsqrt(hx * hx + hz * hz)
    sx = -hz * inv_l
    sz = hx * inv_l

    # 5 half-space signed distances
    s0 = -w - hz
    s1 = u - hx
    s2 = -v - hy
    s3 = v - hy
    s4 = sx * u + sz * w
    s_all = jnp.stack([s0, s1, s2, s3, s4], axis=0)
    s_max = jnp.max(s_all)
    inside = s_max <= 0.0

    normals = jnp.array(
        [
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [sx, 0.0, sz],
        ],
        dtype=jnp.float32,
    )
    k_star = jnp.argmax(s_all)
    n_inside = normals[k_star]
    q_inside = p_local - s_max * n_inside

    # Exterior: v clamps independently, (u, w) projects onto 2D right triangle A-B-C
    q_v = jnp.clip(v, -hy, hy)
    uw = jnp.array([u, w], dtype=jnp.float32)
    tri_inside = (s0 <= 0.0) & (s1 <= 0.0) & (s4 <= 0.0)

    a = jnp.array([-hx, -hz], dtype=jnp.float32)
    b = jnp.array([hx, -hz], dtype=jnp.float32)
    c = jnp.array([hx, hz], dtype=jnp.float32)

    def _proj_seg(p0: jax.Array, p1: jax.Array) -> tuple[jax.Array, jax.Array]:
        seg = p1 - p0
        denom = jnp.maximum(jnp.sum(seg * seg), EPS_NORM)
        t = jnp.clip(jnp.sum((uw - p0) * seg) / denom, 0.0, 1.0)
        proj = p0 + t * seg
        d2 = jnp.sum((uw - proj) * (uw - proj))
        return proj, d2

    p_ab, d2_ab = _proj_seg(a, b)
    p_bc, d2_bc = _proj_seg(b, c)
    p_ca, d2_ca = _proj_seg(c, a)
    cands = jnp.stack([p_ab, p_bc, p_ca], axis=0)
    d2s = jnp.stack([d2_ab, d2_bc, d2_ca], axis=0)
    uw_edge = cands[jnp.argmin(d2s)]
    q_uw = jnp.where(tri_inside, uw, uw_edge)
    q_ext = jnp.array([q_uw[0], q_v, q_uw[1]], dtype=jnp.float32)

    diff = p_local - q_ext
    dist_sq = jnp.sum(diff * diff)
    dist_ext = jnp.sqrt(jnp.maximum(dist_sq, EPS_NORM))
    n_ext = jnp.where(
        dist_sq > EPS_NORM,
        diff / dist_ext,
        jnp.array([sx, 0.0, sz], dtype=jnp.float32),
    )

    q_local = jnp.where(inside, q_inside, q_ext)
    signed_dist = jnp.where(inside, s_max, dist_ext)
    n_local = jnp.where(inside, n_inside, n_ext)
    return q_local, signed_dist, n_local


# =============================================================================
# Raycasts & Gaze Grab Occlusion
# =============================================================================
def _safe_inv_dir(d: jax.Array) -> jax.Array:
    d_sign = jnp.where(d >= 0.0, 1.0, -1.0)
    d_safe = jnp.where(jnp.abs(d) < EPS, d_sign * EPS, d)
    return 1.0 / d_safe


def ray_aabb_hit_t(
    o: jax.Array,
    d: jax.Array,
    pos: jax.Array,
    half_size: jax.Array,
    t_min: float = 1e-4,
    t_max: float = T_MISS,
) -> jax.Array:
    """Branchless ray-AABB intersection distance (``T_MISS`` on miss)."""
    inv_d = _safe_inv_dir(d)
    rel_min = pos - half_size - o
    rel_max = pos + half_size - o
    t1 = rel_min * inv_d
    t2 = rel_max * inv_d
    t_enter = jnp.max(jnp.minimum(t1, t2), axis=-1)
    t_exit = jnp.min(jnp.maximum(t1, t2), axis=-1)
    t_hit = jnp.where(t_enter > t_min, t_enter, t_exit)
    hit = (t_exit >= t_enter) & (t_hit > t_min) & (t_hit < t_max)
    return jnp.where(hit, t_hit, jnp.float32(T_MISS))


def ray_obb_hit_t(
    o: jax.Array,
    d: jax.Array,
    pos: jax.Array,
    quat: jax.Array,
    half_size: jax.Array,
    t_min: float = 1e-4,
    t_max: float = T_MISS,
) -> jax.Array:
    """Branchless ray-OBB intersection distance (``T_MISS`` on miss)."""
    rot = safe_quat_to_mat(quat)
    o_local = jnp.einsum("...ji,...j->...i", rot, o - pos)
    d_local = jnp.einsum("...ji,...j->...i", rot, d)
    return ray_aabb_hit_t(
        o_local, d_local, jnp.zeros_like(half_size), half_size, t_min=t_min, t_max=t_max
    )


def ray_sphere_hit_t(
    o: jax.Array,
    d: jax.Array,
    center: jax.Array,
    radius: float | jax.Array,
    t_min: float = 1e-4,
    t_max: float = T_MISS,
) -> jax.Array:
    """Branchless ray-sphere intersection distance (assumes unit ``d``)."""
    oc = o - center
    b = jnp.sum(oc * d, axis=-1)
    v_perp = oc - b[..., None] * d
    disc = radius * radius - jnp.sum(v_perp * v_perp, axis=-1)
    sqrt_disc = jnp.sqrt(jnp.maximum(disc, 0.0))
    t0 = -b - sqrt_disc
    t1 = -b + sqrt_disc
    t_hit = jnp.where(t0 > t_min, t0, t1)
    hit = (disc >= 0.0) & (t_hit > t_min) & (t_hit < t_max)
    return jnp.where(hit, t_hit, jnp.float32(T_MISS))


def ray_convex_5planes_hit_t(
    o: jax.Array,
    d: jax.Array,
    normals: jax.Array,
    dists: jax.Array,
    t_min: float = 1e-4,
    t_max: float = T_MISS,
) -> jax.Array:
    """Branchless ray vs. 5-plane convex polyhedron distance (``T_MISS`` on miss)."""
    s = jnp.sum(normals * o[..., None, :], axis=-1) - dists
    v = jnp.sum(normals * d[..., None, :], axis=-1)
    parallel = jnp.abs(v) < EPS
    miss_parallel = jnp.any(parallel & (s > 0.0), axis=-1)
    v_sign = jnp.where(v >= 0.0, 1.0, -1.0)
    v_safe = jnp.where(parallel, v_sign * EPS, v)
    t_plane = -s / v_safe
    t_enter = jnp.max(jnp.where(v < -EPS, t_plane, -T_MISS), axis=-1)
    t_exit = jnp.min(jnp.where(v > EPS, t_plane, T_MISS), axis=-1)
    t_hit = jnp.where(t_enter > t_min, t_enter, t_exit)
    hit = (~miss_parallel) & (t_exit >= t_enter) & (t_hit > t_min) & (t_hit < t_max)
    return jnp.where(hit, t_hit, jnp.float32(T_MISS))


def pyramid_planes_world(
    obj_pos: jax.Array,
    obj_quat: jax.Array,
    half_base: float = PYRAMID_HALF_BASE,
    half_height: float = PYRAMID_HALF_HEIGHT,
) -> tuple[jax.Array, jax.Array]:
    """Build world-space 5 outward half-spaces for square pyramid(s)."""
    rot = safe_quat_to_mat(obj_quat)
    b = jnp.float32(half_base)
    h = jnp.float32(half_height)
    inv_len = jax.lax.rsqrt(4.0 * h * h + b * b)
    nx = 2.0 * h * inv_len
    nz = b * inv_len
    d_side = b * h * inv_len
    n_local = jnp.array(
        [
            [0.0, 0.0, -1.0],
            [nx, 0.0, nz],
            [-nx, 0.0, nz],
            [0.0, nx, nz],
            [0.0, -nx, nz],
        ],
        dtype=jnp.float32,
    )
    d_local = jnp.array([h, d_side, d_side, d_side, d_side], dtype=jnp.float32)
    n_world = jnp.einsum("...ij,pj->...pi", rot, n_local)
    d_world = d_local + jnp.sum(n_world * obj_pos[..., None, :], axis=-1)
    return n_world, d_world


def gaze_raycast_grab(
    eye_pos: jax.Array,
    gaze_dir: jax.Array,
    topology: WorldTopology,
    obj_pos: jax.Array,
    obj_quat: jax.Array,
    obj_active: jax.Array,
    obj_frozen: jax.Array,
    cfg: EnvConfig,
) -> jax.Array:
    """Cast gaze ray up to ``cfg.max_reach`` to find nearest unoccluded, non-frozen object.

    Frozen objects, terrain boxes, ramps, perimeter walls, and the z=0 floor all occlude
    objects behind them. Returns ``int32`` slot index in ``0..max_objects-1`` or ``-1``.
    """
    max_reach = jnp.float32(cfg.max_reach)
    # 1. Static occluders: z=0 floor, 4 perimeter walls, 48 terrain boxes, 16 ramps
    dz = gaze_dir[2]
    t_floor_raw = jnp.where(dz < -EPS, -eye_pos[2] / jnp.minimum(dz, -EPS), T_MISS)
    t_floor = jnp.where(t_floor_raw > 1e-4, t_floor_raw, jnp.float32(T_MISS))

    wall_pos, wall_half = get_perimeter_walls_4(cfg)
    t_walls = jax.vmap(
        lambda p, s: ray_aabb_hit_t(eye_pos, gaze_dir, p, s, 1e-4, max_reach + 0.1)
    )(wall_pos, wall_half)

    t_boxes_raw = jax.vmap(
        lambda p, s: ray_aabb_hit_t(eye_pos, gaze_dir, p, s, 1e-4, max_reach + 0.1)
    )(topology.box_pos, topology.box_size)
    t_boxes = jnp.where(topology.box_active, t_boxes_raw, jnp.float32(T_MISS))

    r_n, r_d = ramp_planes_world(topology.ramp_pos, topology.ramp_yaw, topology.ramp_size)
    t_ramps_raw = jax.vmap(
        lambda n, d: ray_convex_5planes_hit_t(eye_pos, gaze_dir, n, d, 1e-4, max_reach + 0.1)
    )(r_n, r_d)
    t_ramps = jnp.where(topology.ramp_active, t_ramps_raw, jnp.float32(T_MISS))

    t_terrain = jnp.minimum(
        jnp.minimum(t_floor, jnp.min(t_walls)),
        jnp.minimum(jnp.min(t_boxes), jnp.min(t_ramps)),
    )

    # 2. All 24 dynamic object slots (including frozen objects as occluders)
    slot_shapes = jnp.array(cfg.pool.slot_shapes(), dtype=jnp.int32)
    cube_h = jnp.array(CUBE_HALF_EXTENTS, dtype=jnp.float32)
    wall_h = jnp.array(WALL_HALF_EXTENTS, dtype=jnp.float32)

    def _hit_obj(i_shape, pos, quat, active):
        t_cube = ray_obb_hit_t(eye_pos, gaze_dir, pos, quat, cube_h, 1e-4, max_reach + 0.1)
        t_wall = ray_obb_hit_t(eye_pos, gaze_dir, pos, quat, wall_h, 1e-4, max_reach + 0.1)
        t_sph = ray_sphere_hit_t(eye_pos, gaze_dir, pos, SPHERE_RADIUS, 1e-4, max_reach + 0.1)
        pn, pd = pyramid_planes_world(pos, quat)
        t_pyr = ray_convex_5planes_hit_t(eye_pos, gaze_dir, pn, pd, 1e-4, max_reach + 0.1)
        t = jnp.where(
            i_shape == SHAPE_SPHERE,
            t_sph,
            jnp.where(
                i_shape == SHAPE_PYRAMID,
                t_pyr,
                jnp.where(i_shape == SHAPE_WALL, t_wall, t_cube),
            ),
        )
        return jnp.where(active, t, jnp.float32(T_MISS))

    t_objs = jax.vmap(_hit_obj)(slot_shapes, obj_pos, obj_quat, obj_active)
    best_idx = jnp.argmin(t_objs).astype(jnp.int32)
    t_best = t_objs[best_idx]

    valid = (
        obj_active[best_idx]
        & (~obj_frozen[best_idx])
        & (t_best <= max_reach)
        & (t_best < t_terrain)
    )
    return jnp.where(valid, best_idx, jnp.int32(-1))


# =============================================================================
# Vectorized Exact Polytope GJK & (25, 25) Entity Distance Matrices
# =============================================================================
_CUBE_LOCAL_VERTS = np.array(
    [
        [-0.30, -0.30, -0.30],
        [0.30, -0.30, -0.30],
        [0.30, 0.30, -0.30],
        [-0.30, 0.30, -0.30],
        [-0.30, -0.30, 0.30],
        [0.30, -0.30, 0.30],
        [0.30, 0.30, 0.30],
        [-0.30, 0.30, 0.30],
    ],
    dtype=np.float32,
)
_WALL_LOCAL_VERTS = np.array(
    [
        [-0.15, -0.65, -0.75],
        [0.15, -0.65, -0.75],
        [0.15, 0.65, -0.75],
        [-0.15, 0.65, -0.75],
        [-0.15, -0.65, 0.75],
        [0.15, -0.65, 0.75],
        [0.15, 0.65, 0.75],
        [-0.15, 0.65, 0.75],
    ],
    dtype=np.float32,
)
# Padded to 8 vertices (repeat apex) so every entity has uniform (8, 3) vertex array
_PYRAMID_LOCAL_VERTS = np.array(
    [
        [-0.30, -0.30, -0.30],
        [0.30, -0.30, -0.30],
        [0.30, 0.30, -0.30],
        [-0.30, 0.30, -0.30],
        [0.0, 0.0, 0.30],
        [0.0, 0.0, 0.30],
        [0.0, 0.0, 0.30],
        [0.0, 0.0, 0.30],
    ],
    dtype=np.float32,
)
_SPHERE_LOCAL_VERTS = np.zeros((8, 3), dtype=np.float32)


def _player_local_verts(player_radius: float, player_height: float) -> jax.Array:
    hl = max(0.0, 0.5 * player_height - player_radius)
    return jnp.array(
        [[0.0, 0.0, -hl], [0.0, 0.0, hl]] + [[0.0, 0.0, hl]] * 6,
        dtype=jnp.float32,
    )


def _closest_on_segment_to_origin(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Closest point to origin on segment [a, b]. Returns (v, simplex_pts (4,3), n_verts)."""
    ab = b - a
    denom = jnp.sum(ab * ab)
    t = jnp.where(denom > 1e-12, jnp.clip(-jnp.sum(a * ab) / jnp.maximum(denom, 1e-12), 0.0, 1.0), 0.0)
    v = a + t * ab
    # Keep only active vertices when t==0 or t==1 to prevent degeneracy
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
    """Exact Euclidean distance between two 8-vertex convex polytopes via robust 20-iter GJK.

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

    (v_final, _, _, _, inside_final), _ = jax.lax.scan(_step, init_carry, None, length=12)
    dist = jnp.sqrt(jnp.maximum(jnp.sum(v_final * v_final), 0.0))
    return jnp.where(inside_final | (dist < 1e-6), jnp.float32(0.0), dist)


def compute_entity_distances(
    player_pos: jax.Array,
    obj_pos: jax.Array,
    obj_quat: jax.Array,
    obj_active: jax.Array,
    cfg: EnvConfig,
) -> tuple[jax.Array, jax.Array]:
    """Compute exact symmetric ``(25, 25)`` surface and center distance matrices.

    Indices ``0..23`` are dynamic pool slots, ``24`` is ``player_0``.
    Diagonal ``i == j`` and inactive pairs are set to ``SENTINEL_DISTANCE = 1e6``.
    """
    from xland_jax.physics.cuda_physics_ffi import (
        can_use_cuda_distances,
        compute_entity_distances_cuda,
    )

    if can_use_cuda_distances(cfg):
        return compute_entity_distances_cuda(
            player_pos, obj_pos, obj_quat, obj_active, cfg
        )

    n_obj = cfg.max_objects
    n_tot = n_obj + 1

    # Positions (25, 3) and active mask (25,)
    p0 = player_pos[0]
    all_pos = jnp.concatenate([obj_pos, p0[None, :]], axis=0)
    active_all = jnp.concatenate([obj_active, jnp.ones((1,), dtype=jnp.bool_)], axis=0)

    # Center-to-center Euclidean distance
    diffs = all_pos[:, None, :] - all_pos[None, :, :]
    center_raw = jnp.sqrt(jnp.maximum(jnp.sum(diffs * diffs, axis=-1), 0.0))

    # Build world-space 8-vertex core polytopes and inflation radii for all 25 entities
    slot_shapes = jnp.array(cfg.pool.slot_shapes(), dtype=jnp.int32)
    obj_rots = jax.vmap(safe_quat_to_mat)(obj_quat)  # (24, 3, 3)

    sphere_lv = jnp.asarray(_SPHERE_LOCAL_VERTS, dtype=jnp.float32)
    pyr_lv = jnp.asarray(_PYRAMID_LOCAL_VERTS, dtype=jnp.float32)
    wall_lv = jnp.asarray(_WALL_LOCAL_VERTS, dtype=jnp.float32)
    cube_lv = jnp.asarray(_CUBE_LOCAL_VERTS, dtype=jnp.float32)

    def _obj_polytope(shape_id, pos, rot):
        local_v = jnp.where(
            shape_id == SHAPE_SPHERE,
            sphere_lv,
            jnp.where(
                shape_id == SHAPE_PYRAMID,
                pyr_lv,
                jnp.where(shape_id == SHAPE_WALL, wall_lv, cube_lv),
            ),
        )
        world_v = pos[None, :] + jnp.einsum("ij,vj->vi", rot, local_v)
        rad = jnp.where(shape_id == SHAPE_SPHERE, jnp.float32(SPHERE_RADIUS), jnp.float32(0.0))
        return world_v, rad

    obj_verts, obj_rads = jax.vmap(_obj_polytope)(slot_shapes, obj_pos, obj_rots)
    p_verts = p0[None, :] + _player_local_verts(cfg.player_radius, cfg.player_height)
    p_rad = jnp.float32(cfg.player_radius)

    all_verts = jnp.concatenate([obj_verts, p_verts[None, :, :]], axis=0)  # (25, 8, 3)
    all_rads = jnp.concatenate([obj_rads, jnp.array([p_rad], dtype=jnp.float32)], axis=0)

    # Compute only upper triangle (300 pairs for N=25) via vmap
    iu, ju = jnp.triu_indices(n_tot, k=1)
    pair_active = active_all[iu] & active_all[ju]

    def _pair_surface_dist(i, j, is_act):
        # Fast path: only run GJK on active pairs (avoid wasted work? jax.vmap runs all,
        # which is cheap for 300 pairs, and pure branchless keeps compile fast)
        d_poly = _gjk_polytope_distance(all_verts[i], all_verts[j])
        d_surf = jnp.maximum(d_poly - (all_rads[i] + all_rads[j]), 0.0)
        return jnp.where(is_act, d_surf, jnp.float32(SENTINEL_DISTANCE))

    pair_dists = jax.vmap(_pair_surface_dist)(iu, ju, pair_active)

    surf_mat = jnp.full((n_tot, n_tot), jnp.float32(SENTINEL_DISTANCE), dtype=jnp.float32)
    surf_mat = surf_mat.at[iu, ju].set(pair_dists)
    surf_mat = surf_mat.at[ju, iu].set(pair_dists)

    valid_mask = (active_all[:, None] & active_all[None, :]) & (~jnp.eye(n_tot, dtype=jnp.bool_))
    center_mat = jnp.where(valid_mask, center_raw, jnp.float32(SENTINEL_DISTANCE))
    surf_mat = jnp.where(valid_mask, surf_mat, jnp.float32(SENTINEL_DISTANCE))
    return surf_mat, center_mat


def update_entity_distances_for_mask(
    prev_surf_mat: jax.Array,
    player_pos: jax.Array,
    obj_pos: jax.Array,
    obj_quat: jax.Array,
    obj_active: jax.Array,
    spawn_mask: jax.Array,
    cfg: EnvConfig,
) -> jax.Array:
    """Incrementally update ``(25, 25)`` surface distance matrix after rule spawns/despawns.

    Recomputes exact GJK distances only for the up to ``cfg.max_spawns_per_rule``
    newly spawned object slots (instead of all 300 pairs) and masks out inactive
    entities. Mathematically identical to ``compute_entity_distances(...)[0]``
    when at most ``cfg.max_spawns_per_rule`` slots spawned.
    """
    from xland_jax.physics.cuda_physics_ffi import (
        can_use_cuda_distances,
        compute_entity_distances_cuda,
    )

    if can_use_cuda_distances(cfg):
        surf_mat, _ = compute_entity_distances_cuda(
            player_pos, obj_pos, obj_quat, obj_active, cfg
        )
        return surf_mat

    n_obj = cfg.max_objects
    n_tot = n_obj + 1
    k_max = int(cfg.max_spawns_per_rule)

    p0 = player_pos[0]
    active_all = jnp.concatenate([obj_active, jnp.ones((1,), dtype=jnp.bool_)], axis=0)

    # Identify up to k_max spawned object indices
    spawn_i32 = jnp.asarray(spawn_mask, dtype=jnp.int32)
    top_vals, top_idx = jax.lax.top_k(spawn_i32, k_max)  # (k_max,)
    top_valid = top_vals > 0

    slot_shapes = jnp.array(cfg.pool.slot_shapes(), dtype=jnp.int32)
    obj_rots = jax.vmap(safe_quat_to_mat)(obj_quat)
    sphere_lv = jnp.asarray(_SPHERE_LOCAL_VERTS, dtype=jnp.float32)
    pyr_lv = jnp.asarray(_PYRAMID_LOCAL_VERTS, dtype=jnp.float32)
    wall_lv = jnp.asarray(_WALL_LOCAL_VERTS, dtype=jnp.float32)
    cube_lv = jnp.asarray(_CUBE_LOCAL_VERTS, dtype=jnp.float32)

    def _obj_polytope(shape_id, pos, rot):
        local_v = jnp.where(
            shape_id == SHAPE_SPHERE,
            sphere_lv,
            jnp.where(
                shape_id == SHAPE_PYRAMID,
                pyr_lv,
                jnp.where(shape_id == SHAPE_WALL, wall_lv, cube_lv),
            ),
        )
        world_v = pos[None, :] + jnp.einsum("ij,vj->vi", rot, local_v)
        rad = jnp.where(shape_id == SHAPE_SPHERE, jnp.float32(SPHERE_RADIUS), jnp.float32(0.0))
        return world_v, rad

    obj_verts, obj_rads = jax.vmap(_obj_polytope)(slot_shapes, obj_pos, obj_rots)
    p_verts = p0[None, :] + _player_local_verts(cfg.player_radius, cfg.player_height)
    p_rad = jnp.float32(cfg.player_radius)
    all_verts = jnp.concatenate([obj_verts, p_verts[None, :, :]], axis=0)
    all_rads = jnp.concatenate([obj_rads, jnp.array([p_rad], dtype=jnp.float32)], axis=0)

    all_j = jnp.arange(n_tot, dtype=jnp.int32)

    def _row_dists(s_idx):
        va = all_verts[s_idx]
        ra = all_rads[s_idx]

        def _one(j):
            d_poly = _gjk_polytope_distance(va, all_verts[j])
            d_surf = jnp.maximum(d_poly - (ra + all_rads[j]), 0.0)
            ok = active_all[s_idx] & active_all[j] & (s_idx != j)
            return jnp.where(ok, d_surf, jnp.float32(SENTINEL_DISTANCE))

        return jax.vmap(_one)(all_j)

    new_rows = jax.vmap(_row_dists)(top_idx)  # (k_max, n_tot)

    surf_mat = jnp.asarray(prev_surf_mat, dtype=jnp.float32)
    for m in range(k_max):
        idx_m = top_idx[m]
        row_m = new_rows[m]
        val_m = top_valid[m]
        cur_row = surf_mat[idx_m]
        upd_row = jnp.where(val_m, row_m, cur_row)
        surf_mat = surf_mat.at[idx_m, :].set(upd_row)
        surf_mat = surf_mat.at[:, idx_m].set(upd_row)

    valid_mask = (active_all[:, None] & active_all[None, :]) & (~jnp.eye(n_tot, dtype=jnp.bool_))
    return jnp.where(valid_mask, surf_mat, jnp.float32(SENTINEL_DISTANCE))


__all__ = [
    "CUBE_HALF_EXTENTS",
    "CUBE_MASS",
    "DEFAULT_PLAYER_HEIGHT",
    "DEFAULT_PLAYER_RADIUS",
    "GRAVITY",
    "PARKING_POS_Z",
    "PLAYER_MASS",
    "PYRAMID_HALF_BASE",
    "PYRAMID_HALF_HEIGHT",
    "PYRAMID_MASS",
    "SENTINEL_DISTANCE",
    "SPHERE_MASS",
    "SPHERE_RADIUS",
    "TERRAIN_PARKING_Z",
    "T_MISS",
    "WALL_HALF_EXTENTS",
    "WALL_MASS",
    "clamp_norm",
    "closest_point_wedge_local",
    "compute_entity_distances",
    "gaze_raycast_grab",
    "get_perimeter_walls_4",
    "get_perimeter_walls_segmented",
    "pyramid_planes_world",
    "quat_conj",
    "quat_mul",
    "quat_rotate",
    "quat_rotate_inv",
    "ramp_planes_world",
    "ramp_to_tilted_box",
    "ray_aabb_hit_t",
    "ray_convex_5planes_hit_t",
    "ray_obb_hit_t",
    "ray_sphere_hit_t",
    "safe_quat_normalize",
    "safe_quat_to_mat",
    "yaw_pitch_to_dir",
    "yaw_to_quat",
]
