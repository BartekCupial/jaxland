"""Pure-JAX vectorized PGS/XPBD rigid-body physics backend implementing ``PhysicsBackend``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from xland_jax.config import EnvConfig
from xland_jax.physics.geometry import (
    CUBE_HALF_EXTENTS,
    CUBE_MASS,
    GRAVITY,
    PARKING_POS_Z,
    PLAYER_MASS,
    PYRAMID_HALF_BASE,
    PYRAMID_HALF_HEIGHT,
    SPHERE_MASS,
    SPHERE_RADIUS,
    WALL_HALF_EXTENTS,
    WALL_MASS,
    clamp_norm,
    closest_point_wedge_local,
    compute_entity_distances,
    gaze_raycast_grab,
    quat_mul,
    safe_quat_normalize,
    safe_quat_to_mat,
    yaw_pitch_to_dir,
)
from xland_jax.types import (
    SHAPE_CUBE,
    SHAPE_PYRAMID,
    SHAPE_SPHERE,
    SHAPE_WALL,
    PhysicsState,
    TaskSpec,
)

# =============================================================================
# Precomputed Stencils & Canonical Inertias (10 samples per object)
# =============================================================================
_CUBE_SAMPLES = np.array(
    [
        [-0.30, -0.30, -0.30],
        [0.30, -0.30, -0.30],
        [0.30, 0.30, -0.30],
        [-0.30, 0.30, -0.30],
        [-0.30, -0.30, 0.30],
        [0.30, -0.30, 0.30],
        [0.30, 0.30, 0.30],
        [-0.30, 0.30, 0.30],
        [0.0, 0.0, -0.30],
        [0.0, 0.0, 0.30],
    ],
    dtype=np.float32,
)
_WALL_SAMPLES = np.array(
    [
        [-0.15, -0.65, -0.75],
        [0.15, -0.65, -0.75],
        [0.15, 0.65, -0.75],
        [-0.15, 0.65, -0.75],
        [-0.15, -0.65, 0.75],
        [0.15, -0.65, 0.75],
        [0.15, 0.65, 0.75],
        [-0.15, 0.65, 0.75],
        [0.0, -0.65, 0.0],
        [0.0, 0.65, 0.0],
    ],
    dtype=np.float32,
)
_PYRAMID_SAMPLES = np.array(
    [
        [-0.30, -0.30, -0.30],
        [0.30, -0.30, -0.30],
        [0.30, 0.30, -0.30],
        [-0.30, 0.30, -0.30],
        [0.0, 0.0, 0.30],
        [0.0, 0.0, -0.30],
        [0.0, -0.30, -0.30],
        [0.30, 0.0, -0.30],
        [0.0, 0.30, -0.30],
        [-0.30, 0.0, -0.30],
    ],
    dtype=np.float32,
)
_SPHERE_SAMPLES = np.zeros((10, 3), dtype=np.float32)


def _box_inv_inertia(m: float, hx: float, hy: float, hz: float) -> tuple[float, float, float]:
    # Solid cuboid: I_x = (1/3) * m * (hy^2 + hz^2) since half-extents are (hx, hy, hz)
    ix = (1.0 / 3.0) * m * (hy * hy + hz * hz)
    iy = (1.0 / 3.0) * m * (hx * hx + hz * hz)
    iz = (1.0 / 3.0) * m * (hx * hx + hy * hy)
    return (1.0 / ix, 1.0 / iy, 1.0 / iz)


def _sphere_inv_inertia(m: float, r: float) -> tuple[float, float, float]:
    ii = 1.0 / (0.4 * m * r * r)
    return (ii, ii, ii)


# =============================================================================
# Analytical Primitive Signed Distance Helpers (Pure JAX)
# =============================================================================
def _closest_point_aabb_local(
    p: jax.Array, half: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Signed distance and outward normal from point ``p`` to origin-centered AABB ``±half``."""
    q = jnp.clip(p, -half, half)
    diff = p - q
    dist_sq = jnp.sum(diff * diff)
    outside = dist_sq > 1e-12
    dist_out = jnp.sqrt(jnp.maximum(dist_sq, 1e-12))
    n_out = diff / dist_out

    # Interior penetration along minimum-clearance face
    rem = half - jnp.abs(p)
    axis = jnp.argmin(rem)
    pen = rem[axis]
    sign = jnp.where(p[axis] >= 0.0, 1.0, -1.0)
    n_in = jax.nn.one_hot(axis, 3, dtype=jnp.float32) * sign
    q_in = p.at[axis].set(sign * half[axis])

    return (
        jnp.where(outside, q, q_in),
        jnp.where(outside, dist_out, -pen),
        jnp.where(outside, n_out, n_in),
    )


def _closest_point_pyramid_local(
    p: jax.Array, half_base: float = PYRAMID_HALF_BASE, half_h: float = PYRAMID_HALF_HEIGHT
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Signed distance and outward normal from point ``p`` to square pyramid in local frame."""
    b = jnp.float32(half_base)
    h = jnp.float32(half_h)
    inv_l = jax.lax.rsqrt(4.0 * h * h + b * b)
    nx = 2.0 * h * inv_l
    nz = b * inv_l
    d_side = b * h * inv_l

    normals = jnp.array(
        [
            [0.0, 0.0, -1.0],
            [nx, 0.0, nz],
            [-nx, 0.0, nz],
            [0.0, nx, nz],
            [0.0, -nx, nz],
        ],
        dtype=jnp.float32,
    )
    dists = jnp.array([h, d_side, d_side, d_side, d_side], dtype=jnp.float32)
    s_all = jnp.sum(normals * p[None, :], axis=-1) - dists
    s_max = jnp.max(s_all)
    k_star = jnp.argmax(s_all)
    n_in = normals[k_star]
    q_in = p - s_max * n_in

    # Approximate closest point when outside: clamp onto base or project onto most-violated plane
    q_proj = jnp.clip(
        q_in,
        jnp.array([-b, -b, -h], dtype=jnp.float32),
        jnp.array([b, b, h], dtype=jnp.float32),
    )
    diff = p - q_proj
    d_sq = jnp.sum(diff * diff)
    d_out = jnp.sqrt(jnp.maximum(d_sq, 1e-12))
    n_out = jnp.where(d_sq > 1e-12, diff / d_out, n_in)

    inside = s_max <= 0.0
    return (
        jnp.where(inside, q_in, q_proj),
        jnp.where(inside, s_max, d_out),
        jnp.where(inside, n_in, n_out),
    )


def _capsule_aabb_contact(
    p_center: jax.Array,
    hl: float,
    r_cap: float,
    box_pos: jax.Array,
    box_half: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact contact (depth, normal_on_capsule, pt_world) between upright capsule and AABB."""
    rel = p_center - box_pos
    p_bot_z = rel[2] - hl
    p_top_z = rel[2] + hl

    z_lo = jnp.maximum(p_bot_z, -box_half[2])
    z_hi = jnp.minimum(p_top_z, box_half[2])
    overlap_z = z_lo <= z_hi
    s_z = jnp.where(overlap_z, 0.5 * (z_lo + z_hi), jnp.clip(0.0, p_bot_z, p_top_z))

    p_seg_local = jnp.array([rel[0], rel[1], s_z], dtype=jnp.float32)
    q_local, sdist, n_local = _closest_point_aabb_local(p_seg_local, box_half)
    depth = r_cap - sdist
    return depth, n_local, box_pos + q_local


def _closest_points_segments(
    p0: jax.Array, d0: jax.Array, half0: jax.Array,
    p1: jax.Array, d1: jax.Array, half1: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Closest points ``(c0, c1)`` between two 3D segments ``p0 + s*d0`` and ``p1 + t*d1``."""
    r = p0 - p1
    a = jnp.sum(d0 * d0)
    e = jnp.sum(d1 * d1)
    f = jnp.sum(d1 * r)
    b = jnp.sum(d0 * d1)
    c = jnp.sum(d0 * r)
    denom = a * e - b * b

    s_unc = jnp.where(denom > 1e-6, (b * f - c * e) / jnp.maximum(denom, 1e-6), jnp.float32(0.0))
    s = jnp.clip(s_unc, -half0, half0)
    t_unc = (b * s + f) / jnp.maximum(e, 1e-6)
    t = jnp.clip(t_unc, -half1, half1)
    # Re-clamp s if t hit an endpoint
    s = jnp.clip((b * t - c) / jnp.maximum(a, 1e-6), -half0, half0)
    return p0 + s * d0, p1 + t * d1


def _obb_obb_sat_contacts(
    pa: jax.Array,
    ra: jax.Array,
    ha: jax.Array,
    pb: jax.Array,
    rb: jax.Array,
    hb: jax.Array,
    tie_dir: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact 15-axis OBB-OBB SAT returning ``(depths (4,), normals (4,3), pts (4,3))``.

    Normals point from B toward A.
    """
    d_vec = pa - pb
    d_sq = jnp.sum(d_vec * d_vec)
    coincident = d_sq < 1e-6

    C = ra.T @ rb
    absC = jnp.abs(C)
    t_a = ra.T @ d_vec
    t_b = rb.T @ d_vec
    tie_a = ra.T @ tie_dir
    tie_b = rb.T @ tie_dir

    # 3 face axes of A
    r_b_A = absC @ hb
    pen_A = (ha + r_b_A) - jnp.abs(t_a)
    sgn_A = jnp.where(
        jnp.abs(t_a) > 1e-5,
        jnp.where(t_a >= 0.0, 1.0, -1.0),
        jnp.where(tie_a >= 0.0, 1.0, -1.0),
    )
    norm_A = ra.T * sgn_A[:, None]

    # 3 face axes of B
    r_a_B = absC.T @ ha
    pen_B = (r_a_B + hb) - jnp.abs(t_b)
    sgn_B = jnp.where(
        jnp.abs(t_b) > 1e-5,
        jnp.where(t_b >= 0.0, 1.0, -1.0),
        jnp.where(tie_b >= 0.0, 1.0, -1.0),
    )
    norm_B = rb.T * sgn_B[:, None]

    # 9 edge-edge cross axes
    ra_cols = ra.T  # (3, 3)
    rb_cols = rb.T  # (3, 3)
    cross_raw = jnp.cross(ra_cols[:, None, :], rb_cols[None, :, :]).reshape(9, 3)
    len_sq = jnp.sum(cross_raw * cross_raw, axis=-1)
    inv_len = jax.lax.rsqrt(jnp.maximum(len_sq, 1e-6))
    u_edge = cross_raw * inv_len[:, None]
    proj_d = u_edge @ d_vec
    r_a_E = jnp.sum(jnp.abs(u_edge @ ra) * ha[None, :], axis=-1)
    r_b_E = jnp.sum(jnp.abs(u_edge @ rb) * hb[None, :], axis=-1)
    pen_E_raw = (r_a_E + r_b_E) - jnp.abs(proj_d)
    pen_E = jnp.where(len_sq > 1e-5, pen_E_raw, jnp.float32(1e6))
    tie_e = u_edge @ tie_dir
    sgn_E = jnp.where(
        jnp.abs(proj_d) > 1e-5,
        jnp.where(proj_d >= 0.0, 1.0, -1.0),
        jnp.where(tie_e >= 0.0, 1.0, -1.0),
    )
    norm_E = u_edge * sgn_E[:, None]

    all_pen = jnp.concatenate([pen_A, pen_B, pen_E], axis=0)
    all_score = jnp.concatenate([pen_A, pen_B, pen_E + 1e-4], axis=0)
    all_norm = jnp.concatenate([norm_A, norm_B, norm_E], axis=0)

    k_star = jnp.argmin(all_score)
    sat_d = all_pen[k_star]
    sat_n = jnp.where(coincident, tie_dir, all_norm[k_star])

    # Face-face patch generation (reference face A if k_star < 3, else B)
    is_face = k_star < 6
    ref_is_a = k_star < 3
    ref_ax = jnp.where(ref_is_a, k_star, k_star - 3)
    ref_pos = jnp.where(ref_is_a, pa, pb)
    ref_rot = jnp.where(ref_is_a, ra, rb)
    ref_h = jnp.where(ref_is_a, ha, hb)
    inc_pos = jnp.where(ref_is_a, pb, pa)
    inc_rot = jnp.where(ref_is_a, rb, ra)
    inc_h = jnp.where(ref_is_a, hb, ha)
    # n_ref points from ref center toward inc center
    n_ref = jnp.where(ref_is_a, -sat_n, sat_n)

    t1 = (ref_ax + 1) % 3
    t2 = (ref_ax + 2) % 3
    u_ax = ref_rot[:, t1]
    v_ax = ref_rot[:, t2]
    face_c = ref_pos + n_ref * ref_h[ref_ax]
    rel_inc = inc_pos - face_c
    c_u = jnp.sum(rel_inc * u_ax)
    c_v = jnp.sum(rel_inc * v_ax)
    e_inc_u = jnp.sum(jnp.abs(u_ax @ inc_rot) * inc_h)
    e_inc_v = jnp.sum(jnp.abs(v_ax @ inc_rot) * inc_h)

    lo_u = jnp.maximum(-ref_h[t1], c_u - e_inc_u)
    hi_u = jnp.minimum(ref_h[t1], c_u + e_inc_u)
    lo_v = jnp.maximum(-ref_h[t2], c_v - e_inc_v)
    hi_v = jnp.minimum(ref_h[t2], c_v + e_inc_v)

    cu_mid = 0.5 * (lo_u + hi_u)
    cv_mid = 0.5 * (lo_v + hi_v)
    eu = jnp.maximum(0.45 * (hi_u - lo_u), 0.0)
    ev = jnp.maximum(0.45 * (hi_v - lo_v), 0.0)

    patch_c = face_c + cu_mid * u_ax + cv_mid * v_ax
    du = jnp.array([-1.0, 1.0, 1.0, -1.0], dtype=jnp.float32) * eu
    dv = jnp.array([-1.0, -1.0, 1.0, 1.0], dtype=jnp.float32) * ev
    pts_patch = patch_c[None, :] + du[:, None] * u_ax[None, :] + dv[:, None] * v_ax[None, :]

    # Clip 4 patch corners into inc OBB footprint, then project back onto ref face plane
    pts_inc_l = jnp.einsum("ji,kj->ki", inc_rot, pts_patch - inc_pos[None, :])
    pts_inc_clamped = inc_pos[None, :] + jnp.einsum(
        "ij,kj->ki", inc_rot, jnp.clip(pts_inc_l, -inc_h[None, :], inc_h[None, :])
    )
    shift_n = jnp.sum((face_c[None, :] - pts_inc_clamped) * n_ref[None, :], axis=-1, keepdims=True)
    pts_face = pts_inc_clamped + shift_n * n_ref[None, :]

    dots_inc = inc_rot.T @ (-n_ref)
    k_inc = jnp.argmax(jnp.abs(dots_inc))
    sgn_inc = jnp.where(dots_inc[k_inc] >= 0.0, 1.0, -1.0)
    n_inc_face = sgn_inc * inc_rot[:, k_inc]
    p_inc_face = inc_pos + inc_h[k_inc] * n_inc_face
    denom_cos = jnp.maximum(jnp.sum(n_inc_face * (-n_ref)), 0.25)
    depths_face = jnp.sum((p_inc_face[None, :] - pts_face) * n_inc_face[None, :], axis=-1) / denom_cos
    depths_face = jnp.minimum(depths_face, sat_d)
    # For deep overlaps (> 2cm), push all 4 corners with sat_d for rapid clean separation
    depths_face = jnp.where(sat_d > 0.02, jnp.full((4,), sat_d, dtype=jnp.float32), depths_face)

    # Edge-edge single contact point
    e_idx = jnp.maximum(k_star - 6, 0)
    ei = e_idx // 3
    ej = e_idx % 3
    sa_signs = jnp.where(ra.T @ (-sat_n) >= 0.0, 1.0, -1.0) * jnp.where(jnp.arange(3, dtype=jnp.int32) == ei, 0.0, 1.0)
    sb_signs = jnp.where(rb.T @ sat_n >= 0.0, 1.0, -1.0) * jnp.where(jnp.arange(3, dtype=jnp.int32) == ej, 0.0, 1.0)
    ca_edge = pa + ra @ (sa_signs * ha)
    cb_edge = pb + rb @ (sb_signs * hb)
    pt_ea, pt_eb = _closest_points_segments(
        ca_edge, ra[:, ei], ha[ei], cb_edge, rb[:, ej], hb[ej]
    )
    pt_edge = 0.5 * (pt_ea + pt_eb)
    depths_edge = jnp.array([sat_d, -1.0, -1.0, -1.0], dtype=jnp.float32)
    pts_edge = jnp.broadcast_to(pt_edge[None, :], (4, 3))

    out_d = jnp.where(is_face, depths_face, depths_edge)
    out_pt = jnp.where(is_face, pts_face, pts_edge)
    out_n = jnp.broadcast_to(sat_n[None, :], (4, 3))
    return out_d, out_n, out_pt


# =============================================================================
# JAXPhysicsBackend
# =============================================================================
class JAXPhysicsBackend:
    """Fast pure-JAX rigid-body impulse + split-XPBD physics backend."""

    def __init__(
        self,
        micro_substeps: int = 2,
        pgs_iters: int = 8,
        pos_iters: int = 2,
        cfg: EnvConfig | None = None,
    ) -> None:
        self.micro_substeps = micro_substeps
        self.pgs_iters = pgs_iters
        self.pos_iters = pos_iters
        self.cfg = cfg if cfg is not None else EnvConfig()

    def init_physics(self, task: TaskSpec, cfg: EnvConfig) -> PhysicsState:
        n = cfg.max_objects
        p = cfg.num_players
        parked = jnp.broadcast_to(
            jnp.array([0.0, 0.0, PARKING_POS_Z], dtype=jnp.float32), (n, 3)
        )
        obj_pos = jnp.where(task.init_obj_active[:, None], task.init_obj_pos, parked)
        obj_quat = jnp.broadcast_to(
            jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (n, 4)
        ).copy()
        player_pos = jnp.broadcast_to(task.topology.spawn_pos[None, :], (p, 3)).copy()
        return PhysicsState(
            player_pos=player_pos,
            player_vel=jnp.zeros((p, 3), dtype=jnp.float32),
            obj_pos=obj_pos,
            obj_quat=obj_quat,
            obj_vel=jnp.zeros((n, 3), dtype=jnp.float32),
            obj_angvel=jnp.zeros((n, 3), dtype=jnp.float32),
            backend_state={"grounded": jnp.bool_(True)},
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
        from xland_jax.physics.cuda_physics_ffi import (
            can_use_cuda_step_physics,
            step_physics_cuda,
        )

        if can_use_cuda_step_physics(cfg):
            return step_physics_cuda(
                physics_state,
                task,
                obj_active,
                obj_frozen,
                player_yaw,
                player_pitch,
                action,
                held_obj_idx,
                cfg,
                micro_substeps=self.micro_substeps,
                pgs_iters=self.pgs_iters,
            )

        n = cfg.max_objects
        topo = task.topology
        wx = jnp.float32(cfg.arena_size_xy[0])
        wy = jnp.float32(cfg.arena_size_xy[1])
        r_p = jnp.float32(cfg.player_radius)
        hl_p = jnp.float32(max(0.0, 0.5 * cfg.player_height - cfg.player_radius))

        slot_shapes = jnp.array(cfg.pool.slot_shapes(), dtype=jnp.int32)
        immobile = obj_frozen | (~obj_active)

        # Per-slot physical properties
        nom_mass = jnp.where(
            slot_shapes == SHAPE_WALL, jnp.float32(WALL_MASS), jnp.float32(CUBE_MASS)
        )
        inv_mass_obj = jnp.where(immobile, jnp.float32(0.0), 1.0 / nom_mass)

        ii_cube = jnp.array(_box_inv_inertia(CUBE_MASS, *CUBE_HALF_EXTENTS), dtype=jnp.float32)
        ii_sph = jnp.array(_sphere_inv_inertia(SPHERE_MASS, SPHERE_RADIUS), dtype=jnp.float32)
        ii_pyr = ii_cube
        ii_wall = jnp.array(_box_inv_inertia(WALL_MASS, *WALL_HALF_EXTENTS), dtype=jnp.float32)
        inv_inertia_local = jnp.where(
            (slot_shapes == SHAPE_SPHERE)[:, None],
            ii_sph[None, :],
            jnp.where(
                (slot_shapes == SHAPE_WALL)[:, None],
                ii_wall[None, :],
                jnp.where((slot_shapes == SHAPE_PYRAMID)[:, None], ii_pyr[None, :], ii_cube[None, :]),
            ),
        )
        inv_inertia_local = jnp.where(immobile[:, None], 0.0, inv_inertia_local)

        # Per-slot sample points (10, 3) and point radius
        local_samples = jnp.where(
            (slot_shapes == SHAPE_SPHERE)[:, None, None],
            jnp.asarray(_SPHERE_SAMPLES, dtype=jnp.float32)[None, :, :],
            jnp.where(
                (slot_shapes == SHAPE_WALL)[:, None, None],
                jnp.asarray(_WALL_SAMPLES, dtype=jnp.float32)[None, :, :],
                jnp.where(
                    (slot_shapes == SHAPE_PYRAMID)[:, None, None],
                    jnp.asarray(_PYRAMID_SAMPLES, dtype=jnp.float32)[None, :, :],
                    jnp.asarray(_CUBE_SAMPLES, dtype=jnp.float32)[None, :, :],
                ),
            ),
        )
        # Only index 0 is active for spheres; all 10 are active for polyhedra
        sample_valid = jnp.where(
            (slot_shapes == SHAPE_SPHERE)[:, None],
            jnp.arange(10, dtype=jnp.int32)[None, :] == 0,
            jnp.ones((n, 10), dtype=jnp.bool_),
        )
        obj_point_rad = jnp.where(slot_shapes == SHAPE_SPHERE, jnp.float32(SPHERE_RADIUS), jnp.float32(0.0))
        obj_local_h = jnp.where(
            (slot_shapes == SHAPE_WALL)[:, None],
            jnp.array(WALL_HALF_EXTENTS, dtype=jnp.float32)[None, :],
            jnp.where(
                (slot_shapes == SHAPE_SPHERE)[:, None],
                jnp.full((1, 3), SPHERE_RADIUS, dtype=jnp.float32),
                jnp.array(CUBE_HALF_EXTENTS, dtype=jnp.float32)[None, :],
            ),
        )
        obj_rbound = jnp.where(
            slot_shapes == SHAPE_WALL,
            jnp.float32(jnp.linalg.norm(jnp.array(WALL_HALF_EXTENTS, dtype=jnp.float32))),
            jnp.where(
                slot_shapes == SHAPE_SPHERE,
                jnp.float32(SPHERE_RADIUS),
                jnp.float32(jnp.linalg.norm(jnp.array(CUBE_HALF_EXTENTS, dtype=jnp.float32))),
            ),
        )

        # Grab / hold / drop / throw state machine
        p_pos0 = physics_state.player_pos[0]
        p_vel0 = physics_state.player_vel[0]
        eye_pos0 = p_pos0 + jnp.array([0.0, 0.0, cfg.render.eye_height_offset], dtype=jnp.float32)
        gaze_dir = yaw_pitch_to_dir(player_yaw, player_pitch)

        safe_held = jnp.clip(held_obj_idx, 0, n - 1)
        held_dist_pre = jnp.linalg.norm(physics_state.obj_pos[safe_held] - eye_pos0)
        held_still_valid = (
            (held_obj_idx >= 0)
            & (held_obj_idx < n)
            & obj_active[safe_held]
            & (~obj_frozen[safe_held])
            & (held_dist_pre <= cfg.max_reach + 0.7)
        )
        curr_held = jnp.where(held_still_valid, safe_held, jnp.int32(-1))

        interact = action[5]
        grab_hit = gaze_raycast_grab(
            eye_pos0,
            gaze_dir,
            topo,
            physics_state.obj_pos,
            physics_state.obj_quat,
            obj_active,
            obj_frozen,
            cfg,
        )
        do_grab = (curr_held < 0) & (interact == 1)
        do_drop = (curr_held >= 0) & (interact == 2)
        do_release = (curr_held >= 0) & ((interact == 2) | (interact == 3))
        do_throw = (curr_held >= 0) & (interact == 3)
        new_held = jnp.where(do_grab, grab_hit, jnp.where(do_release, jnp.int32(-1), curr_held))

        throw_vel = p_vel0 + 8.5 * gaze_dir + jnp.array([0.0, 0.0, 1.5], dtype=jnp.float32)
        throw_mask = do_throw & (jnp.arange(n, dtype=jnp.int32) == curr_held)
        drop_mask = do_drop & (jnp.arange(n, dtype=jnp.int32) == curr_held)

        o_pos0 = jnp.where(
            obj_active[:, None],
            physics_state.obj_pos,
            jnp.array([0.0, 0.0, PARKING_POS_Z], dtype=jnp.float32),
        )
        o_quat0 = jnp.where(
            obj_active[:, None],
            safe_quat_normalize(physics_state.obj_quat),
            jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
        )
        o_vel0 = jnp.where(immobile[:, None], 0.0, physics_state.obj_vel)
        o_vel0 = jnp.where(drop_mask[:, None], 0.35 * o_vel0, o_vel0)
        o_vel0 = jnp.where(throw_mask[:, None], throw_vel, o_vel0)
        o_ang0 = jnp.where(immobile[:, None], 0.0, physics_state.obj_angvel)
        o_ang0 = jnp.where(drop_mask[:, None], 0.25 * o_ang0, o_ang0)

        # Locomotion target
        fwd_xy = jnp.array([jnp.cos(player_yaw), jnp.sin(player_yaw)], dtype=jnp.float32)
        left_xy = jnp.array([-jnp.sin(player_yaw), jnp.cos(player_yaw)], dtype=jnp.float32)
        fb = jnp.where(action[0] == 1, 1.0, jnp.where(action[0] == 2, -1.0, 0.0))
        lr = jnp.where(action[1] == 1, 1.0, jnp.where(action[1] == 2, -1.0, 0.0))
        move_dir = fb * fwd_xy + lr * left_xy
        m_norm = jnp.linalg.norm(move_dir)
        v_target_xy = 4.0 * jnp.where(m_norm > 1e-5, move_dir / jnp.maximum(m_norm, 1e-5), 0.0)
        want_jump = action[4] == 1

        total_ticks = cfg.physics_substeps * self.micro_substeps
        dt = jnp.float32(cfg.dt_physics / self.micro_substeps)
        inv_m_p = jnp.float32(1.0 / PLAYER_MASS)

        prev_grounded = (
            physics_state.backend_state["grounded"]
            if isinstance(physics_state.backend_state, dict) and "grounded" in physics_state.backend_state
            else jnp.bool_(True)
        )

        # Upper-triangle indices for dynamic object pairs (276 pairs for n=24) -> select top K<=32
        iu_oo, ju_oo = jnp.triu_indices(n, k=1)
        K_PAIRS = min(32, iu_oo.shape[0])

        def _micro_step(i_tick, carry):
            p_pos, p_vel, o_pos, o_quat, o_vel, o_ang, _, _, touched_any = carry

            # 1. Compute world rotations & inverse inertia tensors
            o_rots = jax.vmap(safe_quat_to_mat)(o_quat)  # (24, 3, 3)
            # I_inv_world = R @ diag(I_inv_local) @ R^T
            I_inv_w = jnp.einsum("nij,nj,nkj->nik", o_rots, inv_inertia_local, o_rots)

            # 2. Detect all contacts against current positions
            # --- A. Player vs Static (Floor + 4 Walls + 48 Boxes + 16 Ramps) ---
            # Floor: (1,)
            d_pfl = r_p - (p_pos[2] - hl_p)
            n_pfl = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)
            pt_pfl = jnp.array([p_pos[0], p_pos[1], 0.0], dtype=jnp.float32)

            # Perimeter walls (4,) - active at all heights
            d_pw = jnp.array(
                [r_p - p_pos[0], p_pos[0] - (wx - r_p), r_p - p_pos[1], p_pos[1] - (wy - r_p)],
                dtype=jnp.float32,
            )
            n_pw = jnp.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=jnp.float32)
            pt_pw = jnp.array(
                [[0.0, p_pos[1], p_pos[2]], [wx, p_pos[1], p_pos[2]], [p_pos[0], 0.0, p_pos[2]], [p_pos[0], wy, p_pos[2]]],
                dtype=jnp.float32,
            )

            # 48 terrain boxes -> broadphase top-4
            p_box_gap = jnp.max(
                jnp.abs(p_pos[None, :] - topo.box_pos)
                - (topo.box_size + jnp.array([r_p, r_p, hl_p + r_p], dtype=jnp.float32)[None, :]),
                axis=-1,
            )
            p_box_score = jnp.where(topo.box_active, -p_box_gap, -1e6)
            _, p_cand_b = jax.lax.top_k(p_box_score, min(4, cfg.max_terrain_boxes))
            d_pb, n_pb, pt_pb = jax.vmap(
                lambda bp, bs: _capsule_aabb_contact(p_pos, hl_p, r_p, bp, bs)
            )(topo.box_pos[p_cand_b], topo.box_size[p_cand_b])
            d_pb = jnp.where(topo.box_active[p_cand_b], d_pb, -1.0)

            # 16 ramps -> broadphase top-2
            ramp_rbound = jnp.linalg.norm(topo.ramp_size, axis=-1)
            p_ramp_score = jnp.where(
                topo.ramp_active,
                (ramp_rbound + hl_p + r_p + 0.1) - jnp.linalg.norm(p_pos[None, :] - topo.ramp_pos, axis=-1),
                -1e6,
            )
            _, p_cand_r = jax.lax.top_k(p_ramp_score, min(2, cfg.max_ramps))
            hl_vec = jnp.array([0.0, 0.0, hl_p], dtype=jnp.float32)
            cap_pts = jnp.stack([p_pos - hl_vec, p_pos, p_pos + hl_vec], axis=0)  # (3, 3)

            def _ramp_cap_contact(rp, ry, rs):
                cy, sy = jnp.cos(ry), jnp.sin(ry)
                rel = cap_pts - rp[None, :]
                loc = jnp.stack([cy * rel[:, 0] + sy * rel[:, 1], -sy * rel[:, 0] + cy * rel[:, 1], rel[:, 2]], axis=-1)
                q_l, sd, n_l = jax.vmap(lambda pl: closest_point_wedge_local(pl, rs))(loc)
                k = jnp.argmin(sd)
                nl = n_l[k]
                ql = q_l[k]
                nw = jnp.array([cy * nl[0] - sy * nl[1], sy * nl[0] + cy * nl[1], nl[2]], dtype=jnp.float32)
                qw = rp + jnp.array([cy * ql[0] - sy * ql[1], sy * ql[0] + cy * ql[1], ql[2]], dtype=jnp.float32)
                return r_p - sd[k], nw, qw

            d_pr, n_pr, pt_pr = jax.vmap(_ramp_cap_contact)(
                topo.ramp_pos[p_cand_r], topo.ramp_yaw[p_cand_r], topo.ramp_size[p_cand_r]
            )
            d_pr = jnp.where(topo.ramp_active[p_cand_r], d_pr, -1.0)

            # Combine player static contacts (1 + 4 + 4 + 2 = 11)
            p_stat_d = jnp.concatenate([d_pfl[None], d_pw, d_pb, d_pr], axis=0)
            p_stat_n = jnp.concatenate([n_pfl[None, :], n_pw, n_pb, n_pr], axis=0)
            p_stat_pt = jnp.concatenate([pt_pfl[None, :], pt_pw, pt_pb, pt_pr], axis=0)
            p_stat_act = p_stat_d > 0.0

            # --- B. Player vs 24 Objects ---
            # Exclude the currently held object (`slot_i == new_held`) so the non-Newtonian
            # hand spring cannot collide with or ground the player capsule (Half-Life 2 prop-flying).
            def _player_vs_obj(slot_i, i_shp, opos, orot, oact):
                # 5 capsule sample points in object local frame
                ts = jnp.linspace(-hl_p, hl_p, 5, dtype=jnp.float32)
                pts_w = p_pos[None, :] + ts[:, None] * jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)[None, :]
                pts_l = jnp.einsum("ji,kj->ki", orot, pts_w - opos[None, :])

                def _pt_sdf(pl):
                    # Sphere
                    len_p = jnp.sqrt(jnp.maximum(jnp.sum(pl * pl), 1e-12))
                    n_s = jnp.where(len_p > 1e-6, pl / len_p, jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32))
                    q_s = SPHERE_RADIUS * n_s
                    sd_s = len_p - SPHERE_RADIUS
                    # Cube / Wall
                    q_c, sd_c, n_c = _closest_point_aabb_local(pl, jnp.array(CUBE_HALF_EXTENTS, dtype=jnp.float32))
                    q_w, sd_w, n_w = _closest_point_aabb_local(pl, jnp.array(WALL_HALF_EXTENTS, dtype=jnp.float32))
                    # Pyramid
                    q_p, sd_p, n_p = _closest_point_pyramid_local(pl)

                    q_sel = jnp.where(i_shp == SHAPE_SPHERE, q_s, jnp.where(i_shp == SHAPE_WALL, q_w, jnp.where(i_shp == SHAPE_PYRAMID, q_p, q_c)))
                    sd_sel = jnp.where(i_shp == SHAPE_SPHERE, sd_s, jnp.where(i_shp == SHAPE_WALL, sd_w, jnp.where(i_shp == SHAPE_PYRAMID, sd_p, sd_c)))
                    n_sel = jnp.where(i_shp == SHAPE_SPHERE, n_s, jnp.where(i_shp == SHAPE_WALL, n_w, jnp.where(i_shp == SHAPE_PYRAMID, n_p, n_c)))
                    return q_sel, sd_sel, n_sel

                qs, sds, ns = jax.vmap(_pt_sdf)(pts_l)
                k = jnp.argmin(sds)
                n_w = orot @ ns[k]
                pt_w = opos + orot @ qs[k]
                depth = jnp.where(oact & (slot_i != new_held), r_p - sds[k], jnp.float32(-1.0))
                return depth, n_w, pt_w

            po_d, po_n, po_pt = jax.vmap(_player_vs_obj)(
                jnp.arange(n, dtype=jnp.int32), slot_shapes, o_pos, o_rots, obj_active
            )
            po_act = po_d > 0.0

            # Speculative ground detection (handles resting contacts within v_margin/slop)
            ground_margin = jnp.float32(-0.01)
            is_grounded_now = (
                jnp.any((p_stat_d > ground_margin) & (p_stat_n[:, 2] > 0.45))
                | jnp.any((po_d > ground_margin) & (po_n[:, 2] > 0.45))
            )

            # 3. Gravity, jump, horizontal locomotion, & held-object PD spring
            p_vel = p_vel + jnp.array([0.0, 0.0, -GRAVITY * dt], dtype=jnp.float32)
            o_vel = o_vel + jnp.where(
                (~immobile)[:, None],
                jnp.array([0.0, 0.0, -GRAVITY * dt], dtype=jnp.float32),
                0.0,
            )

            # Player jump on tick 0 if grounded and not already rising fast
            can_jump = want_jump & is_grounded_now & (i_tick == 0) & (p_vel[2] <= 1.0)
            p_vel = p_vel.at[2].set(jnp.where(can_jump, jnp.float32(3.2), p_vel[2]))

            # Horizontal velocity tracking
            blend = jnp.where(is_grounded_now, jnp.minimum(1.0, 18.0 * dt), jnp.minimum(1.0, 4.0 * dt))
            p_vel_xy = p_vel[:2] + blend * (v_target_xy - p_vel[:2])
            p_vel = p_vel.at[:2].set(p_vel_xy)

            # Held object PD spring
            curr_eye = p_pos + jnp.array([0.0, 0.0, cfg.render.eye_height_offset], dtype=jnp.float32)
            anchor = curr_eye + 1.25 * gaze_dir
            anchor = anchor.at[2].set(jnp.maximum(anchor[2], jnp.float32(0.28)))
            held_s = jnp.clip(new_held, 0, n - 1)
            f_spring_raw = 160.0 * (anchor - o_pos[held_s]) + 28.0 * (p_vel - o_vel[held_s])
            f_spring = jnp.where(
                new_held >= 0,
                clamp_norm(f_spring_raw, jnp.float32(cfg.max_grip_force)),
                jnp.zeros((3,), dtype=jnp.float32),
            )
            held_mask = (new_held >= 0) & (jnp.arange(n, dtype=jnp.int32) == held_s)
            o_vel = o_vel + jnp.where(
                held_mask[:, None],
                f_spring[None, :] * inv_mass_obj[:, None] * dt,
                0.0,
            )
            o_ang = jnp.where(held_mask[:, None], o_ang * 0.65, o_ang)

            # --- C. 24 Objects vs Static World (per-object broadphase: 48->3 boxes, 16->1 ramp) ---
            pts_obj_w = o_pos[:, None, :] + jnp.einsum("nij,nkj->nki", o_rots, local_samples)  # (24, 10, 3)
            active_pts = (~immobile)[:, None] & sample_valid

            # Floor (z = 0)
            os_fl_d = jnp.where(active_pts, obj_point_rad[:, None] - pts_obj_w[:, :, 2], -1.0)
            os_fl_n = jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32), (n, 10, 3))
            os_fl_pt = pts_obj_w.at[:, :, 2].add(-obj_point_rad[:, None])

            # Perimeter walls (pick single deepest wall per sample point, active at all heights)
            d_x0 = obj_point_rad[:, None] - pts_obj_w[:, :, 0]
            d_x1 = pts_obj_w[:, :, 0] - (wx - obj_point_rad[:, None])
            d_y0 = obj_point_rad[:, None] - pts_obj_w[:, :, 1]
            d_y1 = pts_obj_w[:, :, 1] - (wy - obj_point_rad[:, None])
            pw_ds = jnp.stack([d_x0, d_x1, d_y0, d_y1], axis=-1)  # (24, 10, 4)
            pw_ns = jnp.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=jnp.float32)
            k_pw = jnp.argmax(pw_ds, axis=-1)  # (24, 10)
            os_pw_d = jnp.where(active_pts, jnp.take_along_axis(pw_ds, k_pw[..., None], axis=-1)[..., 0], -1.0)
            os_pw_n = pw_ns[k_pw]
            os_pw_pt = pts_obj_w - obj_point_rad[:, None, None] * os_pw_n

            # Terrain boxes broadphase: pick top-3 candidate boxes per object (24 x 48 -> 24 x 3)
            box_gap = jnp.max(
                jnp.abs(o_pos[:, None, :] - topo.box_pos[None, :, :])
                - (topo.box_size[None, :, :] + obj_rbound[:, None, None]),
                axis=-1,
            )  # (24, 48), <= 0 when overlapping
            box_score = jnp.where(topo.box_active[None, :] & (~immobile)[:, None], -box_gap, -1e6)
            _, cand_box_idx = jax.lax.top_k(box_score, min(3, cfg.max_terrain_boxes))  # (n, <=3)

            def _obj_vs_cand_boxes(pts_10, rad, b_idx):
                c_pos = topo.box_pos[b_idx]    # (3, 3)
                c_size = topo.box_size[b_idx]  # (3, 3)
                c_act = topo.box_active[b_idx] # (3,)

                def _pt_boxes(pt):
                    qs, ds, ns = jax.vmap(lambda bp, bs: _closest_point_aabb_local(pt - bp, bs))(c_pos, c_size)
                    pens = jnp.where(c_act, rad - ds, -1.0)
                    k = jnp.argmax(pens)
                    return pens[k], ns[k], c_pos[k] + qs[k]

                return jax.vmap(_pt_boxes)(pts_10)

            os_bx_d, os_bx_n, os_bx_pt = jax.vmap(_obj_vs_cand_boxes)(pts_obj_w, obj_point_rad, cand_box_idx)
            os_bx_d = jnp.where(active_pts, os_bx_d, -1.0)

            # Ramps broadphase: pick top-1 candidate ramp per object (24 x 16 -> 24 x 1)
            ramp_rbound = jnp.linalg.norm(topo.ramp_size, axis=-1)
            ramp_dist = jnp.linalg.norm(o_pos[:, None, :] - topo.ramp_pos[None, :, :], axis=-1)
            ramp_score = jnp.where(
                topo.ramp_active[None, :] & (~immobile)[:, None],
                (ramp_rbound[None, :] + obj_rbound[:, None] + 0.1) - ramp_dist,
                -1e6,
            )
            cand_ramp_idx = jnp.argmax(ramp_score, axis=-1)  # (24,)

            def _obj_vs_cand_ramp(pts_10, rad, r_idx):
                rp = topo.ramp_pos[r_idx]
                ry = topo.ramp_yaw[r_idx]
                rs = topo.ramp_size[r_idx]
                ract = topo.ramp_active[r_idx]
                cy, sy = jnp.cos(ry), jnp.sin(ry)

                def _pt_ramp(pt):
                    rel = pt - rp
                    loc = jnp.array([cy * rel[0] + sy * rel[1], -sy * rel[0] + cy * rel[1], rel[2]], dtype=jnp.float32)
                    ql, sd, nl = closest_point_wedge_local(loc, rs)
                    nw = jnp.array([cy * nl[0] - sy * nl[1], sy * nl[0] + cy * nl[1], nl[2]], dtype=jnp.float32)
                    qw = rp + jnp.array([cy * ql[0] - sy * ql[1], sy * ql[0] + cy * ql[1], ql[2]], dtype=jnp.float32)
                    return jnp.where(ract, rad - sd, -1.0), nw, qw

                return jax.vmap(_pt_ramp)(pts_10)

            os_rm_d, os_rm_n, os_rm_pt = jax.vmap(_obj_vs_cand_ramp)(pts_obj_w, obj_point_rad, cand_ramp_idx)
            os_rm_d = jnp.where(active_pts, os_rm_d, -1.0)

            # Merge the 4 static channels into 1 deepest static contact per sample point (24, 10)
            all_st_d = jnp.stack([os_fl_d, os_pw_d, os_bx_d, os_rm_d], axis=-1)      # (24, 10, 4)
            all_st_n = jnp.stack([os_fl_n, os_pw_n, os_bx_n, os_rm_n], axis=-2)      # (24, 10, 4, 3)
            all_st_pt = jnp.stack([os_fl_pt, os_pw_pt, os_bx_pt, os_rm_pt], axis=-2) # (24, 10, 4, 3)
            all_st_mu = jnp.array([0.6, 0.0, 0.6, 0.25], dtype=jnp.float32)

            st_ch = jnp.argmax(all_st_d, axis=-1)  # (24, 10)
            os_d = jnp.take_along_axis(all_st_d, st_ch[..., None], axis=-1)[..., 0]
            os_n = jnp.take_along_axis(all_st_n, st_ch[..., None, None], axis=-2)[..., 0, :]
            os_pt = jnp.take_along_axis(all_st_pt, st_ch[..., None, None], axis=-2)[..., 0, :]
            os_mu = all_st_mu[st_ch]

            # --- D. Object-Object Top-K=32 Close Pairs (world-AABB overlap broadphase) ---
            world_h = jnp.where(
                (slot_shapes == SHAPE_SPHERE)[:, None],
                jnp.full((n, 3), SPHERE_RADIUS, dtype=jnp.float32),
                jnp.einsum("nij,nj->ni", jnp.abs(o_rots), obj_local_h),
            )
            pair_both_act = obj_active[iu_oo] & obj_active[ju_oo] & (~(immobile[iu_oo] & immobile[ju_oo]))
            pair_aabb_pen = jnp.min(
                (world_h[iu_oo] + world_h[ju_oo] + 0.02) - jnp.abs(o_pos[iu_oo] - o_pos[ju_oo]),
                axis=-1,
            )
            pair_margin = jnp.where(pair_both_act, pair_aabb_pen, jnp.float32(-1e6))
            _, top_idx = jax.lax.top_k(pair_margin, K_PAIRS)
            pk_i = iu_oo[top_idx]
            pk_j = ju_oo[top_idx]
            pk_valid = pair_margin[top_idx] > 0.0

            def _oo_pair_contacts(idx_a, idx_b, valid_pair):
                # Returns (4,) depth, (4, 3) normal (B -> A), (4, 3) contact_pt
                shp_a, shp_b = slot_shapes[idx_a], slot_shapes[idx_b]
                pa, pb = o_pos[idx_a], o_pos[idx_b]
                ra, rb = o_rots[idx_a], o_rots[idx_b]
                pts_wa = pts_obj_w[idx_a]  # (10, 3)
                pts_wb = pts_obj_w[idx_b]  # (10, 3)

                # Deterministic per-pair radial tie-breaker for coincident centers
                angle = jnp.float32(2.3999632) * (
                    idx_a.astype(jnp.float32) * 24.0 + idx_b.astype(jnp.float32) + 1.0
                )
                tie_raw = jnp.array([jnp.cos(angle), jnp.sin(angle), jnp.float32(0.1)], dtype=jnp.float32)
                tie_dir = tie_raw * jax.lax.rsqrt(jnp.sum(tie_raw * tie_raw))

                # Helper: sdf of point pt_w wrt entity idx
                def _sdf_entity(pt_w, shp, pos, rot):
                    pl = rot.T @ (pt_w - pos)
                    len_sq = jnp.sum(pl * pl)
                    len_p = jnp.sqrt(jnp.maximum(len_sq, 1e-12))
                    n_s = jnp.where(len_p > 1e-4, pl / len_p, tie_dir)
                    sd_s = len_p - SPHERE_RADIUS
                    _, sd_c, n_c = _closest_point_aabb_local(pl, jnp.array(CUBE_HALF_EXTENTS, dtype=jnp.float32))
                    _, sd_w, n_w = _closest_point_aabb_local(pl, jnp.array(WALL_HALF_EXTENTS, dtype=jnp.float32))
                    _, sd_p, n_p = _closest_point_pyramid_local(pl)
                    sd = jnp.where(shp == SHAPE_SPHERE, sd_s, jnp.where(shp == SHAPE_WALL, sd_w, jnp.where(shp == SHAPE_PYRAMID, sd_p, sd_c)))
                    nl = jnp.where(shp == SHAPE_SPHERE, n_s, jnp.where(shp == SHAPE_WALL, n_w, jnp.where(shp == SHAPE_PYRAMID, n_p, n_c)))
                    return sd, rot @ nl

                # 1) Sphere-Sphere / Sphere-Any analytic (slot 0)
                is_a_sph = shp_a == SHAPE_SPHERE
                is_b_sph = shp_b == SHAPE_SPHERE
                any_sph = is_a_sph | is_b_sph

                sd_ab_sph, n_b_out = _sdf_entity(pa, shp_b, pb, rb)
                sd_ba_sph, n_a_out = _sdf_entity(pb, shp_a, pa, ra)
                sph_d = jnp.where(is_a_sph, SPHERE_RADIUS - sd_ab_sph, SPHERE_RADIUS - sd_ba_sph)
                sph_n_raw = jnp.where(is_a_sph, n_b_out, -n_a_out)  # points B -> A
                coincident_ab = jnp.sum((pa - pb) * (pa - pb)) < 1e-6
                sph_n = jnp.where(coincident_ab, tie_dir, sph_n_raw)
                sph_pt = jnp.where(is_a_sph, pa - SPHERE_RADIUS * sph_n, pb + SPHERE_RADIUS * sph_n)

                # 2) Exact 15-axis OBB-OBB SAT (Cube/Wall vs Cube/Wall)
                is_a_box = (shp_a == SHAPE_CUBE) | (shp_a == SHAPE_WALL)
                is_b_box = (shp_b == SHAPE_CUBE) | (shp_b == SHAPE_WALL)
                both_box = is_a_box & is_b_box
                ha = jnp.where(
                    shp_a == SHAPE_WALL,
                    jnp.array(WALL_HALF_EXTENTS, dtype=jnp.float32),
                    jnp.array(CUBE_HALF_EXTENTS, dtype=jnp.float32),
                )
                hb = jnp.where(
                    shp_b == SHAPE_WALL,
                    jnp.array(WALL_HALF_EXTENTS, dtype=jnp.float32),
                    jnp.array(CUBE_HALF_EXTENTS, dtype=jnp.float32),
                )
                sat_d, sat_n, sat_pt = _obb_obb_sat_contacts(pa, ra, ha, pb, rb, hb, tie_dir)

                # 3) Pyramid-Any: test vertices + body center (avoids coplanar base s0=0 trap)
                pts_a_test = jnp.concatenate([pts_wa, pa[None, :]], axis=0)  # (11, 3)
                valid_a_test = jnp.concatenate([sample_valid[idx_a], jnp.array([True], dtype=jnp.bool_)], axis=0)
                sds_a_in_b, ns_b_w = jax.vmap(lambda p: _sdf_entity(p, shp_b, pb, rb))(pts_a_test)
                pens_a = jnp.where(valid_a_test, -sds_a_in_b, -1.0)
                top2_a_vals, top2_a_idx = jax.lax.top_k(pens_a, 2)
                n_2a = ns_b_w[top2_a_idx]
                pt_2a = pts_a_test[top2_a_idx]

                pts_b_test = jnp.concatenate([pts_wb, pb[None, :]], axis=0)  # (11, 3)
                valid_b_test = jnp.concatenate([sample_valid[idx_b], jnp.array([True], dtype=jnp.bool_)], axis=0)
                sds_b_in_a, ns_a_w = jax.vmap(lambda p: _sdf_entity(p, shp_a, pa, ra))(pts_b_test)
                pens_b = jnp.where(valid_b_test, -sds_b_in_a, -1.0)
                top2_b_vals, top2_b_idx = jax.lax.top_k(pens_b, 2)
                n_2b = -ns_a_w[top2_b_idx]
                pt_2b = pts_b_test[top2_b_idx]

                poly_d = jnp.concatenate([top2_a_vals, top2_b_vals], axis=0)
                poly_n = jnp.concatenate([n_2a, n_2b], axis=0)
                poly_pt = jnp.concatenate([pt_2a, pt_2b], axis=0)

                # Guard against opposing-normal cancellation on deeply overlapping pyramids
                pos_d = jnp.maximum(poly_d, 0.0)
                sum_dn = jnp.sum(pos_d[:, None] * poly_n, axis=0)
                sum_d = jnp.sum(pos_d)
                cancelled = (sum_d > 0.01) & (jnp.linalg.norm(sum_dn) < 0.25 * sum_d)
                d_deep = jnp.max(poly_d)
                rel_ab = pa - pb
                rel_nrm = jnp.linalg.norm(rel_ab)
                fb_n = jnp.where(rel_nrm > 1e-3, rel_ab / jnp.maximum(rel_nrm, 1e-6), tie_dir)
                poly_n = jnp.where(cancelled, jnp.broadcast_to(fb_n[None, :], (4, 3)), poly_n)
                poly_d = jnp.where(cancelled, jnp.array([d_deep, -1.0, -1.0, -1.0], dtype=jnp.float32), poly_d)

                out_d = jnp.where(
                    any_sph,
                    jnp.array([sph_d, -1.0, -1.0, -1.0], dtype=jnp.float32),
                    jnp.where(both_box, sat_d, poly_d),
                )
                out_n = jnp.where(
                    any_sph,
                    jnp.broadcast_to(sph_n[None, :], (4, 3)),
                    jnp.where(both_box, sat_n, poly_n),
                )
                out_pt = jnp.where(
                    any_sph,
                    jnp.broadcast_to(sph_pt[None, :], (4, 3)),
                    jnp.where(both_box, sat_pt, poly_pt),
                )
                out_d = jnp.where(valid_pair, out_d, jnp.float32(-1.0))
                return out_d, out_n, out_pt

            oo_d, oo_n, oo_pt = jax.vmap(_oo_pair_contacts)(pk_i, pk_j, pk_valid)  # (K, 4), (K, 4, 3)

            # Accumulate intra-step physical contacts (<= touching_threshold on ANY micro-tick)
            # so genuine collisions that bounce >1mm apart by tick 8 still fire touching(a, b).
            touch_neg_thr = -jnp.float32(cfg.touching_threshold)
            po_touch = po_d >= touch_neg_thr
            oo_touch = pk_valid & jnp.any(oo_d >= touch_neg_thr, axis=-1)
            touched_any = (
                touched_any.at[n, :n].set(touched_any[n, :n] | po_touch)
                .at[:n, n].set(touched_any[:n, n] | po_touch)
                .at[pk_i, pk_j].set(touched_any[pk_i, pk_j] | oo_touch)
                .at[pk_j, pk_i].set(touched_any[pk_j, pk_i] | oo_touch)
            )

            # 4. Count active dynamic contacts (player-obj + obj-obj) for Jacobi relaxation
            # Static object contacts are solved via exact sequential Gauss-Seidel (no Jacobi attenuation).
            v_margin = jnp.float32(-0.0005)
            stat_spec_margin = jnp.float32(-0.015)
            p_vel_act = p_stat_d > v_margin
            po_vel_act = po_d > v_margin
            oo_vel_act = oo_d > v_margin

            p_cnt = jnp.sum(p_vel_act.astype(jnp.float32)) + jnp.sum(po_vel_act.astype(jnp.float32))
            p_omega = 1.0 / jnp.maximum(p_cnt, 1.0)

            o_dyn_cnt = po_vel_act.astype(jnp.float32)
            oo_cnt_flat = jnp.sum(oo_vel_act.astype(jnp.float32), axis=-1)  # (K,)
            o_dyn_cnt = o_dyn_cnt.at[pk_i].add(oo_cnt_flat)
            o_dyn_cnt = o_dyn_cnt.at[pk_j].add(oo_cnt_flat)
            o_omega = 1.0 / jnp.maximum(o_dyn_cnt, 1.0)  # (24,)

            # Helper to solve one impulse iteration across all contact groups
            def _impulse_iter(_, vel_carry):
                pv, ov, ow = vel_carry

                # --- Player vs Static (11,) ---
                p_rel = pv[None, :]
                p_vn = jnp.sum(p_rel * p_stat_n, axis=-1)
                e_ps = jnp.where(p_vn < -1.5, 0.05, 0.0)
                jn_ps = jnp.where(p_vel_act, jnp.maximum(0.0, -(1.0 + e_ps) * p_vn * PLAYER_MASS), 0.0)
                dv_p_stat = jnp.sum(jn_ps[:, None] * p_stat_n, axis=0) * inv_m_p * p_omega

                # --- Player vs 24 Objects ---
                def _imp_po(d_act, n_w, pt_w, op, ov_i, ow_i, im_i, ii_w_i):
                    r_b = pt_w - op
                    vb = ov_i + jnp.cross(ow_i, r_b)
                    v_rel = pv - vb
                    vn = jnp.sum(v_rel * n_w)
                    rc_b = jnp.cross(r_b, n_w)
                    ang_b = jnp.sum(rc_b * (ii_w_i @ rc_b))
                    eff_m = 1.0 / jnp.maximum(inv_m_p + im_i + ang_b, 1e-6)
                    e = jnp.where(vn < -1.5, 0.05, 0.0)
                    jn = jnp.where(d_act, jnp.maximum(0.0, -(1.0 + e) * vn * eff_m), 0.0)

                    vt = v_rel - vn * n_w
                    vt_norm = jnp.sqrt(jnp.maximum(jnp.sum(vt * vt), 1e-12))
                    t_dir = vt / vt_norm
                    rt_b = jnp.cross(r_b, t_dir)
                    eff_mt = 1.0 / jnp.maximum(inv_m_p + im_i + jnp.sum(rt_b * (ii_w_i @ rt_b)), 1e-6)
                    jt = jnp.where(d_act & (vt_norm > 1e-6), jnp.clip(-vt_norm * eff_mt, -0.35 * jn, 0.35 * jn), 0.0)

                    imp = jn * n_w + jt * t_dir
                    return imp, jnp.cross(r_b, -imp)

                imp_po, torq_po = jax.vmap(_imp_po)(po_vel_act, po_n, po_pt, o_pos, ov, ow, inv_mass_obj, I_inv_w)
                dv_p_po = jnp.sum(imp_po, axis=0) * inv_m_p * p_omega
                dv_o_po = -imp_po * inv_mass_obj[:, None] * o_omega[:, None]
                dw_o_po = jnp.einsum("nij,nj->ni", I_inv_w, torq_po) * o_omega[:, None]

                # --- Object-Object Top-K=32 Pairs (each has 4 contacts) ---
                def _imp_oo_pair(d_4, n_4, pt_4, ia, ib):
                    pa, pb = o_pos[ia], o_pos[ib]
                    va, vb = ov[ia], ov[ib]
                    wa, wb = ow[ia], ow[ib]
                    ima, imb = inv_mass_obj[ia], inv_mass_obj[ib]
                    iia, iib = I_inv_w[ia], I_inv_w[ib]

                    def _one_c(d_k, n_k, pt_k):
                        act = d_k > v_margin
                        ra = pt_k - pa
                        rb = pt_k - pb
                        v_rel = (va + jnp.cross(wa, ra)) - (vb + jnp.cross(wb, rb))
                        vn = jnp.sum(v_rel * n_k)
                        rca = jnp.cross(ra, n_k)
                        rcb = jnp.cross(rb, n_k)
                        k_n = ima + imb + jnp.sum(rca * (iia @ rca)) + jnp.sum(rcb * (iib @ rcb))
                        eff_m = 1.0 / jnp.maximum(k_n, 1e-6)
                        e = jnp.where(vn < -1.5, 0.05, 0.0)
                        jn = jnp.where(act, jnp.maximum(0.0, -(1.0 + e) * vn * eff_m), 0.0)

                        vt = v_rel - vn * n_k
                        vt_norm = jnp.sqrt(jnp.maximum(jnp.sum(vt * vt), 1e-12))
                        t_dir = vt / vt_norm
                        rta = jnp.cross(ra, t_dir)
                        rtb = jnp.cross(rb, t_dir)
                        k_t = ima + imb + jnp.sum(rta * (iia @ rta)) + jnp.sum(rtb * (iib @ rtb))
                        eff_mt = 1.0 / jnp.maximum(k_t, 1e-6)
                        jt = jnp.where(act & (vt_norm > 1e-6), jnp.clip(-vt_norm * eff_mt, -0.5 * jn, 0.5 * jn), 0.0)

                        imp = jn * n_k + jt * t_dir
                        return imp, jnp.cross(ra, imp), jnp.cross(rb, -imp)

                    imps, ta, tb = jax.vmap(_one_c)(d_4, n_4, pt_4)
                    return jnp.sum(imps, axis=0), jnp.sum(ta, axis=0), jnp.sum(tb, axis=0)

                oo_imp, oo_ta, oo_tb = jax.vmap(_imp_oo_pair)(oo_d, oo_n, oo_pt, pk_i, pk_j)
                acc_oo_imp = jnp.zeros((n, 3), dtype=jnp.float32).at[pk_i].add(oo_imp).at[pk_j].add(-oo_imp)
                acc_oo_torq = jnp.zeros((n, 3), dtype=jnp.float32).at[pk_i].add(oo_ta).at[pk_j].add(oo_tb)

                pv_next = pv + dv_p_stat + dv_p_po
                ov_mid = jnp.where(
                    immobile[:, None],
                    0.0,
                    ov + dv_o_po + acc_oo_imp * inv_mass_obj[:, None] * o_omega[:, None],
                )
                ow_mid = jnp.where(
                    immobile[:, None],
                    0.0,
                    ow + dw_o_po + jnp.einsum("nij,nj->ni", I_inv_w, acc_oo_torq) * o_omega[:, None],
                )

                # --- 24 Objects vs Merged Static (Sequential Gauss-Seidel + Speculative Contacts!) ---
                # Each object's static contacts are independent of other objects, so in-place
                # Gauss-Seidel converges cleanly without Jacobi over-impulse or energy injection.
                def _one_obj_static_gs(d_10, n_10, pt_10, mu_10, op, ov_i, ow_i, im_i, ii_w_i, imm_i):
                    def _gs_step(s_idx, vw):
                        cur_v, cur_w = vw
                        d_k = d_10[s_idx]
                        n_k = n_10[s_idx]
                        pt_k = pt_10[s_idx]
                        mu_k = mu_10[s_idx]
                        act = (~imm_i) & (d_k > stat_spec_margin)
                        r = pt_k - op
                        v_pt = cur_v + jnp.cross(cur_w, r)
                        vn = jnp.sum(v_pt * n_k)
                        rc = jnp.cross(r, n_k)
                        eff_m = 1.0 / jnp.maximum(im_i + jnp.sum(rc * (ii_w_i @ rc)), 1e-6)
                        gap = jnp.maximum(0.0, -d_k)
                        e = jnp.where((d_k >= 0.0) & (vn < -1.5), 0.05, 0.0)
                        vn_req = (1.0 + e) * vn + gap / dt
                        jn = jnp.where(act, jnp.maximum(0.0, -vn_req * eff_m), 0.0)

                        vt = v_pt - vn * n_k
                        vt_norm = jnp.sqrt(jnp.maximum(jnp.sum(vt * vt), 1e-12))
                        t_dir = vt / vt_norm
                        rt = jnp.cross(r, t_dir)
                        eff_mt = 1.0 / jnp.maximum(im_i + jnp.sum(rt * (ii_w_i @ rt)), 1e-6)
                        jt = jnp.where(act & (vt_norm > 1e-6), jnp.clip(-vt_norm * eff_mt, -mu_k * jn, mu_k * jn), 0.0)
                        imp = jn * n_k + jt * t_dir
                        nxt_v = cur_v + imp * im_i
                        nxt_w = cur_w + (ii_w_i @ jnp.cross(r, imp))
                        return (nxt_v, nxt_w)

                    return jax.lax.fori_loop(0, 10, _gs_step, (ov_i, ow_i))

                ov_next, ow_next = jax.vmap(_one_obj_static_gs)(
                    os_d, os_n, os_pt, os_mu, o_pos, ov_mid, ow_mid, inv_mass_obj, I_inv_w, immobile
                )
                return (pv_next, ov_next, ow_next)

            p_vel, o_vel, o_ang = jax.lax.fori_loop(
                0, self.pgs_iters, _impulse_iter, (p_vel, o_vel, o_ang)
            )
            # Prevent corner-pinch / multi-contact depenetration velocity explosions
            p_vel = clamp_norm(p_vel, 14.0)
            o_vel = jax.vmap(lambda v: clamp_norm(v, 18.0))(o_vel)
            o_ang = jax.vmap(lambda w: clamp_norm(w, 25.0))(o_ang)

            # Pre-integration angular micro-sleep: zero tiny residual GS spin BEFORE
            # integrating o_quat so resting cubes/pyramids have exact 0.0 rad/step rotation,
            # while leaving linear separation velocities untouched until post-step damping!
            slop = jnp.float32(0.0001)
            oo_pos_act = oo_d > slop
            oo_pair_has = jnp.any(oo_pos_act, axis=1).astype(jnp.float32)
            oo_body_cnt = jnp.zeros((n,), dtype=jnp.float32).at[pk_i].add(oo_pair_has).at[pk_j].add(oo_pair_has)
            on_flat_static = (
                jnp.any((os_d > v_margin) & (os_n[:, :, 2] > 0.90), axis=1)
                & (~held_mask)
                & (~immobile)
                & (oo_body_cnt < 2.0)
            )
            pre_v_sq = jnp.sum(o_vel * o_vel, axis=-1)
            pre_w_sq = jnp.sum(o_ang * o_ang, axis=-1)
            pre_sleep = on_flat_static & (oo_body_cnt == 0.0) & (pre_v_sq < (0.06 * 0.06)) & (pre_w_sq < (0.25 * 0.25))
            o_vel = jnp.where(pre_sleep[:, None], 0.0, o_vel)
            o_ang = jnp.where(pre_sleep[:, None], 0.0, o_ang)

            # 5. Integrate positions & orientations
            p_pos = p_pos + p_vel * dt
            o_pos = o_pos + jnp.where((~immobile)[:, None], o_vel * dt, 0.0)

            ang_quat = jnp.concatenate([jnp.zeros((n, 1), dtype=jnp.float32), o_ang], axis=-1)
            dq = 0.5 * jax.vmap(quat_mul)(ang_quat, o_quat)
            o_quat = jnp.where(
                (~immobile)[:, None],
                safe_quat_normalize(o_quat + dt * dq),
                o_quat,
            )

            # 6. Split-impulse position projection: dynamic pairs first, then static floor/boxes/ramps LAST
            po_corr_val = jnp.where(po_act, jnp.maximum(0.0, po_d - slop), 0.0) / jnp.maximum(
                inv_m_p + inv_mass_obj, 1e-6
            )
            po_cnt_p = jnp.maximum(jnp.sum(po_act.astype(jnp.float32)), 1.0)
            p_pos = p_pos + jnp.sum(po_corr_val[:, None] * po_n, axis=0) * inv_m_p / po_cnt_p
            o_pos = o_pos + jnp.where((~immobile)[:, None], -po_corr_val[:, None] * po_n * inv_mass_obj[:, None], 0.0)

            oo_inv_sum = inv_mass_obj[pk_i] + inv_mass_obj[pk_j]
            oo_pos_cnt = jnp.maximum(jnp.sum(oo_pos_act.astype(jnp.float32), axis=1, keepdims=True), 1.0)
            oo_corr_mag = jnp.where(
                oo_pos_act,
                (oo_d - slop) / jnp.maximum(oo_inv_sum[:, None], 1e-6),
                0.0,
            )
            oo_corr_vec = jnp.sum(oo_corr_mag[..., None] * oo_n, axis=1) / oo_pos_cnt
            oo_pos_omega = 1.0 / jnp.maximum(jnp.sqrt(jnp.maximum(oo_body_cnt, 1.0)), 1.0)
            o_pos_dyn = o_pos.at[pk_i].add(oo_corr_vec * (inv_mass_obj[pk_i] * oo_pos_omega[pk_i])[:, None])
            o_pos_dyn = o_pos_dyn.at[pk_j].add(-oo_corr_vec * (inv_mass_obj[pk_j] * oo_pos_omega[pk_j])[:, None])
            o_pos = jnp.where((~immobile)[:, None], o_pos_dyn, o_pos)

            # Static projection last (using fresh displacement delta from original static contacts)
            p_corr_stat = jnp.sum(
                jnp.where(p_stat_act[:, None], jnp.maximum(0.0, p_stat_d - slop)[:, None] * p_stat_n, 0.0),
                axis=0,
            ) / jnp.maximum(jnp.sum(p_stat_act.astype(jnp.float32)), 1.0)
            p_pos = p_pos + p_corr_stat

            os_pos_act = os_d > slop
            os_pos_cnt = jnp.maximum(jnp.sum(os_pos_act.astype(jnp.float32), axis=1, keepdims=True), 1.0)
            os_corr_stat = jnp.sum(
                jnp.where(os_pos_act[..., None], (os_d - slop)[..., None] * os_n, 0.0),
                axis=1,
            ) / os_pos_cnt
            o_pos = o_pos + jnp.where((~immobile)[:, None], os_corr_stat, 0.0)
            # Re-project any floor penetration caused by dynamic stack separation
            pts_z_after = o_pos[:, None, 2] + jnp.einsum("nj,nkj->nk", o_rots[:, 2, :], local_samples)
            min_z_after = jnp.min(jnp.where(sample_valid, pts_z_after - obj_point_rad[:, None], 1e6), axis=1)
            floor_fix = jnp.maximum(0.0, -min_z_after - slop)
            o_pos = o_pos.at[:, 2].add(jnp.where(~immobile, floor_fix, 0.0))

            # Hard arena containment clamp for safety (all heights, prevents sky-launch OOB)
            p_pos = p_pos.at[0].set(jnp.clip(p_pos[0], r_p, wx - r_p))
            p_pos = p_pos.at[1].set(jnp.clip(p_pos[1], r_p, wy - r_p))
            p_pos = p_pos.at[2].set(jnp.clip(p_pos[2], r_p + hl_p, jnp.float32(5.5)))
            o_pos = o_pos.at[:, 0].set(
                jnp.where(~immobile, jnp.clip(o_pos[:, 0], jnp.float32(0.15), wx - jnp.float32(0.15)), o_pos[:, 0])
            )
            o_pos = o_pos.at[:, 1].set(
                jnp.where(~immobile, jnp.clip(o_pos[:, 1], jnp.float32(0.15), wy - jnp.float32(0.15)), o_pos[:, 1])
            )
            hit_ceil = (~immobile) & (o_pos[:, 2] > jnp.float32(5.5))
            o_pos = o_pos.at[:, 2].set(
                jnp.where(~immobile, jnp.minimum(o_pos[:, 2], jnp.float32(5.5)), o_pos[:, 2])
            )
            o_vel = o_vel.at[:, 2].set(
                jnp.where(hit_ceil, jnp.minimum(o_vel[:, 2], jnp.float32(0.0)), o_vel[:, 2])
            )

            # Post-step rolling/spin damping & micro-sleep
            vel_scale_xy = jnp.where(on_flat_static, jnp.float32(0.985), jnp.float32(0.998))
            vel_scale_z = jnp.where(on_flat_static, jnp.float32(0.95), jnp.float32(0.998))
            ang_scale = jnp.where(on_flat_static, jnp.float32(0.85), jnp.float32(0.990))
            o_vel = o_vel.at[:, :2].multiply(vel_scale_xy[:, None])
            o_vel = o_vel.at[:, 2].multiply(vel_scale_z)
            o_ang = o_ang * ang_scale[:, None]

            v_spd_sq = jnp.sum(o_vel * o_vel, axis=-1)
            w_spd_sq = jnp.sum(o_ang * o_ang, axis=-1)
            can_sleep = on_flat_static & (v_spd_sq < (0.06 * 0.06)) & (w_spd_sq < (0.25 * 0.25))
            o_vel = jnp.where(can_sleep[:, None] | (jnp.abs(o_vel) < 1e-3), 0.0, o_vel)
            o_ang = jnp.where(can_sleep[:, None] | (jnp.abs(o_ang) < 5e-3), 0.0, o_ang)

            return (p_pos, p_vel, o_pos, o_quat, o_vel, o_ang, is_grounded_now, f_spring, touched_any)

        init_carry = (
            p_pos0,
            p_vel0,
            o_pos0,
            o_quat0,
            o_vel0,
            o_ang0,
            prev_grounded,
            jnp.zeros((3,), dtype=jnp.float32),
            jnp.zeros((n + 1, n + 1), dtype=jnp.bool_),
        )
        p_pos_f, p_vel_f, o_pos_f, o_quat_f, o_vel_f, o_ang_f, grounded_f, last_f, touched_any_f = jax.lax.fori_loop(
            0, total_ticks, _micro_step, init_carry
        )

        # Enforce exact inactive parking & frozen zero velocity
        parked = jnp.broadcast_to(
            jnp.array([0.0, 0.0, PARKING_POS_Z], dtype=jnp.float32), (n, 3)
        )
        id_quat = jnp.broadcast_to(
            jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (n, 4)
        )
        out_o_pos = jnp.where(obj_active[:, None], o_pos_f, parked)
        out_o_quat = jnp.where(obj_active[:, None], safe_quat_normalize(o_quat_f), id_quat)
        out_o_vel = jnp.where(immobile[:, None], 0.0, o_vel_f)
        out_o_ang = jnp.where(immobile[:, None], 0.0, o_ang_f)

        new_state = PhysicsState(
            player_pos=p_pos_f[None, :],
            player_vel=p_vel_f[None, :],
            obj_pos=out_o_pos,
            obj_quat=out_o_quat,
            obj_vel=out_o_vel,
            obj_angvel=out_o_ang,
            backend_state={"grounded": grounded_f},
        )

        eye_f = p_pos_f + jnp.array([0.0, 0.0, cfg.render.eye_height_offset], dtype=jnp.float32)
        h_s = jnp.clip(new_held, 0, n - 1)
        h_dist = jnp.where(
            new_held >= 0,
            jnp.clip(jnp.linalg.norm(out_o_pos[h_s] - eye_f) / cfg.max_reach, 0.0, 1.0),
            jnp.float32(0.0),
        )
        h_force = jnp.where(
            new_held >= 0,
            jnp.clip(jnp.linalg.norm(last_f) / cfg.max_grip_force, 0.0, 1.0),
            jnp.float32(0.0),
        )
        surf_dist, _ = compute_entity_distances(
            new_state.player_pos,
            new_state.obj_pos,
            new_state.obj_quat,
            obj_active,
            cfg,
        )
        surf_dist = jnp.where(touched_any_f, jnp.float32(0.0), surf_dist)
        return new_state, new_held, h_dist, h_force, surf_dist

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
            jnp.array([0.0, 0.0, PARKING_POS_Z], dtype=jnp.float32), (n, 3)
        )
        id_quat = jnp.broadcast_to(
            jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (n, 4)
        )

        # Despawn first, then spawn takes precedence
        pos = jnp.where(despawn_mask[:, None], parked, physics_state.obj_pos)
        pos = jnp.where(spawn_mask[:, None], spawn_pos, pos)
        quat = jnp.where(despawn_mask[:, None], id_quat, physics_state.obj_quat)
        quat = jnp.where(spawn_mask[:, None], safe_quat_normalize(spawn_quat), quat)

        clear = despawn_mask | spawn_mask
        vel = jnp.where(clear[:, None], 0.0, physics_state.obj_vel)
        angvel = jnp.where(clear[:, None], 0.0, physics_state.obj_angvel)
        return physics_state.replace(obj_pos=pos, obj_quat=quat, obj_vel=vel, obj_angvel=angvel)

    def get_object_distances(
        self,
        physics_state: PhysicsState,
        obj_active: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return compute_entity_distances(
            physics_state.player_pos,
            physics_state.obj_pos,
            physics_state.obj_quat,
            obj_active,
            self.cfg,
        )

    def update_object_distances_for_mask(
        self,
        prev_surf_mat: jax.Array,
        physics_state: PhysicsState,
        obj_active: jax.Array,
        spawn_mask: jax.Array,
    ) -> jax.Array:
        from xland_jax.physics.geometry import update_entity_distances_for_mask

        return update_entity_distances_for_mask(
            prev_surf_mat,
            physics_state.player_pos,
            physics_state.obj_pos,
            physics_state.obj_quat,
            obj_active,
            spawn_mask,
            self.cfg,
        )


__all__ = ["JAXPhysicsBackend"]
