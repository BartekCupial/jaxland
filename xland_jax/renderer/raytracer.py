"""Pure-JAX branchless analytical raytracer for XLand 2.0.

Provides:
    - ``render_rgb``: First-person perspective RGB renderer (``72x96`` RL and
      ``600x800`` / ``360x480`` human play) with XLand 2.0 elevation palette,
      charcoal perimeter walls, anti-aliased ``1.5m`` floor-tile grid lines,
      toggleable directional shadows, and crosshair/tether UI cues.
    - ``render_top_down``: Orthographic ``-Z`` arena overview map with dynamic
      topology bounds, ramp slope cues, and blue player badge + yaw arrow.
    - ``check_line_of_sight``: Exact analytical segment occlusion test across
      terrain boxes, ramps, active objects, and the player capsule.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from xland_jax.config import EnvConfig, RenderConfig
from xland_jax.renderer.intersect import (
    CUBE_HALF_EXTENTS,
    EPS_DIR,
    EPS_NORM,
    PYRAMID_HALF_BASE,
    PYRAMID_HALF_HEIGHT,
    SPHERE_RADIUS,
    T_MISS,
    WALL_HALF_EXTENTS,
    intersect_aabb,
    intersect_aabb_hit,
    intersect_capsule_hit,
    intersect_convex_5planes,
    intersect_convex_5planes_hit,
    intersect_obb_with_mat,
    intersect_obb_with_mat_hit,
    intersect_sphere,
    intersect_sphere_hit,
    pyramid_planes_world,
    ramp_planes_world,
    safe_inv_dir,
    safe_quat_to_mat,
)
from xland_jax.types import (
    SHAPE_CUBE,
    SHAPE_PYRAMID,
    SHAPE_SPHERE,
    SHAPE_WALL,
    WorldTopology,
)

# =============================================================================
# XLand 2.0 sRGB Color Palette (Matched to arXiv:2301.07608 Figs 1, B.1-B.5)
# =============================================================================
SKY_HORIZON_SRGB: tuple[float, float, float] = (0.76, 0.88, 0.98)
SKY_ZENITH_SRGB: tuple[float, float, float] = (0.38, 0.64, 0.92)
TOPDOWN_BG_SRGB: tuple[float, float, float] = (0.14, 0.16, 0.20)

FLOOR_PALETTE_SRGB: tuple[tuple[float, float, float], ...] = (
    (0.67, 0.75, 0.84),  # Level 0 (z ~ 0m): cool pale blue-gray
    (0.86, 0.84, 0.78),  # Level 1 (z ~ 1m): light warm cream/stone
    (0.88, 0.78, 0.59),  # Level 2 (z ~ 2m): warm cream-tan
    (0.82, 0.66, 0.43),  # Level 3 (z ~ 3m): sandy tan plateau
)
WALL_CHARCOAL_SRGB: tuple[float, float, float] = (0.18, 0.19, 0.22)

# Indexed by COLOR_* token IDs: 0=NONE, 1=BLACK, 2=PURPLE, 3=YELLOW, 4=HIDDEN
OBJECT_PALETTE_SRGB: tuple[tuple[float, float, float], ...] = (
    (0.55, 0.55, 0.58),  # COLOR_NONE
    (0.17, 0.17, 0.19),  # COLOR_BLACK (charcoal so 3D facets remain crisp)
    (0.53, 0.24, 0.86),  # COLOR_PURPLE
    (0.96, 0.83, 0.18),  # COLOR_YELLOW
    (0.55, 0.55, 0.58),  # COLOR_HIDDEN
)

_FILL_DIR: tuple[float, float, float] = (-0.7, 0.3, 0.6)
_MIN_VALID_Z: float = -20.0
_PRIMARY_T_MIN: float = 0.05
_ORTHO_T_MIN: float = 1e-4
_SHADOW_T_MIN: float = 1e-3
_SHADOW_NORMAL_BIAS: float = 2e-3


# =============================================================================
# Internal Helpers
# =============================================================================
def _choose_chunk_size(num_rays: int) -> int:
    """Pick a static ray chunk size for ``jax.lax.map``."""
    target = 576 if num_rays <= 16384 else 4800
    if num_rays <= target:
        return num_rays
    min_div = max(1, target // 4)
    for c in range(target, min_div - 1, -1):
        if num_rays % c == 0:
            return c
    return target


def _normalize_vec(v: jax.Array) -> jax.Array:
    v_f = jnp.asarray(v, dtype=jnp.float32)
    sq = jnp.sum(v_f * v_f, axis=-1, keepdims=True)
    return v_f * jax.lax.rsqrt(jnp.maximum(sq, EPS_NORM))


def _prepare_scene(
    topology: WorldTopology,
    obj_pos: jax.Array,
    obj_quat: jax.Array,
    obj_shape: jax.Array,
    obj_color: jax.Array,
    obj_active: jax.Array,
    height_step: float,
) -> dict[str, jax.Array]:
    """Precompute per-frame masks, transforms, 5-plane polyhedra, and albedos."""
    box_pos = jnp.asarray(topology.box_pos, dtype=jnp.float32)
    box_size = jnp.asarray(topology.box_size, dtype=jnp.float32)
    box_color = jnp.asarray(topology.box_color, dtype=jnp.float32)
    box_active = jnp.asarray(topology.box_active, dtype=jnp.bool_)

    ramp_pos = jnp.asarray(topology.ramp_pos, dtype=jnp.float32)
    ramp_yaw = jnp.asarray(topology.ramp_yaw, dtype=jnp.float32)
    ramp_size = jnp.asarray(topology.ramp_size, dtype=jnp.float32)
    ramp_color = jnp.asarray(topology.ramp_color, dtype=jnp.float32)
    ramp_active = jnp.asarray(topology.ramp_active, dtype=jnp.bool_)

    o_pos = jnp.asarray(obj_pos, dtype=jnp.float32)
    o_quat = jnp.asarray(obj_quat, dtype=jnp.float32)
    o_shape = jnp.asarray(obj_shape, dtype=jnp.int32)
    o_color = jnp.asarray(obj_color, dtype=jnp.int32)
    o_active = jnp.asarray(obj_active, dtype=jnp.bool_)

    floor_pal = jnp.array(FLOOR_PALETTE_SRGB, dtype=jnp.float32)
    wall_col = jnp.array(WALL_CHARCOAL_SRGB, dtype=jnp.float32)
    obj_pal = jnp.array(OBJECT_PALETTE_SRGB, dtype=jnp.float32)

    box_valid = box_active & (box_pos[:, 2] > _MIN_VALID_Z) & jnp.all(box_size > 0.0, axis=-1)
    box_top_z = box_pos[:, 2] + box_size[:, 2]
    box_is_floor = box_top_z < 3.3
    box_has_col = jnp.sum(jnp.abs(box_color), axis=-1) > 1e-4
    box_level = jnp.clip(jnp.round(box_top_z / height_step).astype(jnp.int32), 0, 3)
    box_fallback = jnp.where(box_is_floor[:, None], floor_pal[box_level], wall_col)
    box_albedo = jnp.where(box_has_col[:, None], jnp.clip(box_color, 0.0, 1.0), box_fallback)

    ramp_valid = ramp_active & (ramp_pos[:, 2] > _MIN_VALID_Z) & jnp.all(ramp_size > 0.0, axis=-1)
    ramp_planes, ramp_dists = ramp_planes_world(ramp_pos, ramp_yaw, ramp_size)
    ramp_top_z = ramp_pos[:, 2] + ramp_size[:, 2]
    ramp_has_col = jnp.sum(jnp.abs(ramp_color), axis=-1) > 1e-4
    ramp_level = jnp.clip(jnp.round(ramp_top_z / height_step).astype(jnp.int32), 0, 3)
    ramp_low_level = jnp.maximum(ramp_level - 1, 0)
    ramp_col_low = jnp.where(ramp_has_col[:, None], jnp.clip(ramp_color, 0.0, 1.0), floor_pal[ramp_low_level])
    ramp_col_high = jnp.where(ramp_has_col[:, None], jnp.clip(ramp_color, 0.0, 1.0), floor_pal[ramp_level])

    is_wall = o_shape == SHAPE_WALL
    is_cube = o_shape == SHAPE_CUBE
    is_sphere = o_shape == SHAPE_SPHERE
    is_pyramid = o_shape == SHAPE_PYRAMID
    obj_valid = o_active & (is_wall | is_cube | is_sphere | is_pyramid) & (o_pos[:, 2] > _MIN_VALID_Z)

    obj_rot = safe_quat_to_mat(o_quat)
    obj_box_half = jnp.where(
        is_wall[:, None],
        jnp.array(WALL_HALF_EXTENTS, dtype=jnp.float32),
        jnp.array(CUBE_HALF_EXTENTS, dtype=jnp.float32),
    )
    pyr_planes, pyr_dists = pyramid_planes_world(o_pos, o_quat, PYRAMID_HALF_BASE, PYRAMID_HALF_HEIGHT)
    obj_albedo = obj_pal[jnp.clip(o_color, 0, obj_pal.shape[0] - 1)]

    return {
        "box_pos": box_pos,
        "box_size": box_size,
        "box_valid": box_valid,
        "box_is_floor": box_is_floor,
        "box_albedo": box_albedo,
        "ramp_pos": ramp_pos,
        "ramp_yaw": ramp_yaw,
        "ramp_size": ramp_size,
        "ramp_valid": ramp_valid,
        "ramp_planes": ramp_planes,
        "ramp_dists": ramp_dists,
        "ramp_col_low": ramp_col_low,
        "ramp_col_high": ramp_col_high,
        "ramp_has_col": ramp_has_col,
        "obj_pos": o_pos,
        "obj_rot": obj_rot,
        "obj_valid": obj_valid,
        "obj_box_half": obj_box_half,
        "is_wall_or_cube": is_wall | is_cube,
        "is_sphere": is_sphere,
        "is_pyramid": is_pyramid,
        "pyr_planes": pyr_planes,
        "pyr_dists": pyr_dists,
        "obj_albedo": obj_albedo,
    }


def _trace_shadow_ray(
    scene: dict[str, jax.Array],
    shadow_o: jax.Array,
    sun_dir_n: jax.Array,
    max_ray_distance: float,
) -> jax.Array:
    """Trace fast hit-only shadow ray for a single origin ``(3,)``."""
    o_b = shadow_o[None, :]
    d_b = sun_dir_n[None, :]

    # Terrain boxes: (48,)
    hit_b = intersect_aabb_hit(
        o_b,
        d_b,
        scene["box_pos"],
        scene["box_size"],
        t_min=_SHADOW_T_MIN,
        t_max=max_ray_distance,
    )
    any_b = jnp.any(hit_b & scene["box_valid"])

    # Ramps: (16,)
    hit_r = intersect_convex_5planes_hit(
        o_b,
        d_b,
        scene["ramp_planes"],
        scene["ramp_dists"],
        t_min=_SHADOW_T_MIN,
        t_max=max_ray_distance,
    )
    any_r = jnp.any(hit_r & scene["ramp_valid"])

    # Dynamic objects: (24,)
    hit_obb = intersect_obb_with_mat_hit(
        o_b,
        d_b,
        scene["obj_pos"],
        scene["obj_rot"],
        scene["obj_box_half"],
        t_min=_SHADOW_T_MIN,
        t_max=max_ray_distance,
    )
    hit_sph = intersect_sphere_hit(
        o_b,
        d_b,
        scene["obj_pos"],
        SPHERE_RADIUS,
        t_min=_SHADOW_T_MIN,
        t_max=max_ray_distance,
    )
    hit_pyr = intersect_convex_5planes_hit(
        o_b,
        d_b,
        scene["pyr_planes"],
        scene["pyr_dists"],
        t_min=_SHADOW_T_MIN,
        t_max=max_ray_distance,
    )
    hit_obj = (
        (hit_obb & scene["is_wall_or_cube"])
        | (hit_sph & scene["is_sphere"])
        | (hit_pyr & scene["is_pyramid"])
    ) & scene["obj_valid"]
    any_obj = jnp.any(hit_obj)

    return any_b | any_r | any_obj


def _t_slab_from_bounds(
    lo: jax.Array,
    hi: jax.Array,
    inv_d: jax.Array,
    t_min: float,
    t_max: float,
) -> jax.Array:
    """Distance-only slab intersection given pre-shifted bounds ``[-h - o_l, h - o_l]``."""
    t1 = lo * inv_d
    t2 = hi * inv_d
    t_enter = jnp.max(jnp.minimum(t1, t2), axis=-1)
    t_exit = jnp.min(jnp.maximum(t1, t2), axis=-1)
    t_hit = jnp.where(t_enter > t_min, t_enter, t_exit)
    hit = (t_exit >= t_enter) & (t_hit > t_min) & (t_hit < t_max)
    return jnp.where(hit, t_hit, jnp.asarray(T_MISS, dtype=jnp.float32))


def _t_convex_5planes_from_s(
    s: jax.Array,
    normals: jax.Array,
    rd: jax.Array,
    t_min: float,
    t_max: float,
) -> jax.Array:
    """Distance-only 5-plane convex polyhedron intersection given ``s = n . o - d``."""
    v = jnp.einsum("...pk,k->...p", normals, rd)
    parallel = jnp.abs(v) < EPS_DIR
    miss_parallel = jnp.any(parallel & (s > 0.0), axis=-1)
    v_sign = jnp.where(v >= 0.0, 1.0, -1.0)
    v_safe = jnp.where(parallel, v_sign * EPS_DIR, v)
    t_plane = -s / v_safe
    t_enter = jnp.max(jnp.where(v < -EPS_DIR, t_plane, -T_MISS), axis=-1)
    t_exit = jnp.min(jnp.where(v > EPS_DIR, t_plane, T_MISS), axis=-1)
    t_hit = jnp.where(t_enter > t_min, t_enter, t_exit)
    hit = (~miss_parallel) & (t_exit >= t_enter) & (t_hit > t_min) & (t_hit < t_max)
    return jnp.where(hit, t_hit, jnp.asarray(T_MISS, dtype=jnp.float32))


def _t_sphere_from_oc(
    oc: jax.Array,
    rd: jax.Array,
    radius: float,
    t_min: float,
    t_max: float,
) -> jax.Array:
    """Distance-only ray-sphere intersection given ``oc = o - center``."""
    b = jnp.sum(oc * rd[None, :], axis=-1)
    v_perp = oc - b[:, None] * rd[None, :]
    disc = (radius * radius) - jnp.sum(v_perp * v_perp, axis=-1)
    sqrt_disc = jnp.where(disc > EPS_NORM, jnp.sqrt(jnp.maximum(disc, EPS_NORM)), 0.0)
    t0 = -b - sqrt_disc
    t1 = -b + sqrt_disc
    t_hit = jnp.where(t0 > t_min, t0, t1)
    hit = (disc >= 0.0) & (t_hit > t_min) & (t_hit < t_max)
    return jnp.where(hit, t_hit, jnp.asarray(T_MISS, dtype=jnp.float32))


def _render_rays_chunked(
    scene: dict[str, jax.Array],
    ray_o: jax.Array,
    ray_d: jax.Array,
    *,
    num_rays: int,
    t_min: float,
    max_ray_distance: float,
    tile_size: float,
    sun_dir_n: jax.Array,
    fill_dir_n: jax.Array,
    shadows: bool | jax.Array,
    held_idx: jax.Array,
    is_ortho: bool,
    persp_pixel_scale: float,
    ortho_pixel_size: float | jax.Array,
    miss_srgb: jax.Array | None,
    shared_origin: jax.Array | None = None,
) -> jax.Array:
    """Trace and shade ``num_rays`` rays using ``jax.lax.map`` chunking.

    Uses a two-pass distance-then-winning-normal pipeline so intermediate
    ``(N_primitives, 3)`` surface normal arrays are never materialized across
    all rays, and hoists all origin-dependent terms outside the ray loop when
    ``shared_origin`` is provided (perspective first-person rendering).
    """
    chunk_size = _choose_chunk_size(num_rays)
    trace_shadows = not (isinstance(shadows, bool) and not shadows)
    shadows_flag = jnp.asarray(shadows, dtype=jnp.bool_)
    t_miss_f = jnp.asarray(T_MISS, dtype=jnp.float32)

    # Hoist all ray-origin-dependent geometry terms ONCE per frame for perspective rays
    if shared_origin is not None:
        eye = shared_origin
        box_ol_shared = eye[None, :] - scene["box_pos"]
        box_lo_shared = -scene["box_size"] - box_ol_shared
        box_hi_shared = scene["box_size"] - box_ol_shared
        ramp_s_shared = (
            jnp.sum(scene["ramp_planes"] * eye[None, None, :], axis=-1) - scene["ramp_dists"]
        )
        obj_delta_shared = eye[None, :] - scene["obj_pos"]
        obj_ol_shared = jnp.einsum("nji,nj->ni", scene["obj_rot"], obj_delta_shared)
        obj_lo_shared = -scene["obj_box_half"] - obj_ol_shared
        obj_hi_shared = scene["obj_box_half"] - obj_ol_shared
        pyr_s_shared = (
            jnp.sum(scene["pyr_planes"] * eye[None, None, :], axis=-1) - scene["pyr_dists"]
        )

    def _trace_single_ray(pair: tuple[jax.Array, jax.Array]) -> jax.Array:
        ro, rd = pair  # (3,), (3,)
        inv_rd, _ = safe_inv_dir(rd)

        if shared_origin is not None:
            # 1. Terrain boxes (48) — distance only
            t_b_raw = _t_slab_from_bounds(
                box_lo_shared, box_hi_shared, inv_rd[None, :], t_min, max_ray_distance
            )
            t_b = jnp.where(scene["box_valid"], t_b_raw, t_miss_f)
            box_idx = jnp.argmin(t_b)
            t_box_best = t_b[box_idx]

            # 2. Ramps (16) — distance only
            t_r_raw = _t_convex_5planes_from_s(
                ramp_s_shared, scene["ramp_planes"], rd, t_min, max_ray_distance
            )
            t_r = jnp.where(scene["ramp_valid"], t_r_raw, t_miss_f)
            ramp_idx = jnp.argmin(t_r)
            t_ramp_best = t_r[ramp_idx]

            # 3. Dynamic objects (24) — distance only
            obj_dl = jnp.einsum("nji,j->ni", scene["obj_rot"], rd)
            inv_obj_dl, _ = safe_inv_dir(obj_dl)
            t_obb = _t_slab_from_bounds(
                obj_lo_shared, obj_hi_shared, inv_obj_dl, t_min, max_ray_distance
            )
            t_sph = _t_sphere_from_oc(
                obj_delta_shared, rd, SPHERE_RADIUS, t_min, max_ray_distance
            )
            t_pyr = _t_convex_5planes_from_s(
                pyr_s_shared, scene["pyr_planes"], rd, t_min, max_ray_distance
            )
        else:
            # Orthographic / per-ray origin path — still distance-only
            box_ol = ro[None, :] - scene["box_pos"]
            t_b_raw = _t_slab_from_bounds(
                -scene["box_size"] - box_ol,
                scene["box_size"] - box_ol,
                inv_rd[None, :],
                t_min,
                max_ray_distance,
            )
            t_b = jnp.where(scene["box_valid"], t_b_raw, t_miss_f)
            box_idx = jnp.argmin(t_b)
            t_box_best = t_b[box_idx]

            ramp_s = (
                jnp.sum(scene["ramp_planes"] * ro[None, None, :], axis=-1) - scene["ramp_dists"]
            )
            t_r_raw = _t_convex_5planes_from_s(
                ramp_s, scene["ramp_planes"], rd, t_min, max_ray_distance
            )
            t_r = jnp.where(scene["ramp_valid"], t_r_raw, t_miss_f)
            ramp_idx = jnp.argmin(t_r)
            t_ramp_best = t_r[ramp_idx]

            obj_delta = ro[None, :] - scene["obj_pos"]
            obj_ol = jnp.einsum("nji,nj->ni", scene["obj_rot"], obj_delta)
            obj_dl = jnp.einsum("nji,j->ni", scene["obj_rot"], rd)
            inv_obj_dl, _ = safe_inv_dir(obj_dl)
            t_obb = _t_slab_from_bounds(
                -scene["obj_box_half"] - obj_ol,
                scene["obj_box_half"] - obj_ol,
                inv_obj_dl,
                t_min,
                max_ray_distance,
            )
            t_sph = _t_sphere_from_oc(
                obj_delta, rd, SPHERE_RADIUS, t_min, max_ray_distance
            )
            pyr_s = (
                jnp.sum(scene["pyr_planes"] * ro[None, None, :], axis=-1) - scene["pyr_dists"]
            )
            t_pyr = _t_convex_5planes_from_s(
                pyr_s, scene["pyr_planes"], rd, t_min, max_ray_distance
            )

        t_o_raw = jnp.where(
            scene["is_sphere"], t_sph, jnp.where(scene["is_pyramid"], t_pyr, t_obb)
        )
        t_o = jnp.where(scene["obj_valid"], t_o_raw, t_miss_f)
        obj_idx = jnp.argmin(t_o)
        t_obj_best = t_o[obj_idx]

        # Combine categories: 0=box, 1=ramp, 2=obj
        t_cats = jnp.stack([t_box_best, t_ramp_best, t_obj_best], axis=0)
        cat = jnp.argmin(t_cats)
        t_best = t_cats[cat]
        hit_any = t_best < max_ray_distance
        hit_pos = ro + t_best * rd

        # Pass 2: Compute surface normal ONLY for the single winning primitive per category
        _, n_box_best, _ = intersect_aabb(
            ro,
            rd,
            scene["box_pos"][box_idx],
            scene["box_size"][box_idx],
            t_min=t_min,
            t_max=max_ray_distance,
        )
        _, n_ramp_best, _ = intersect_convex_5planes(
            ro,
            rd,
            scene["ramp_planes"][ramp_idx],
            scene["ramp_dists"][ramp_idx],
            t_min=t_min,
            t_max=max_ray_distance,
        )
        # Single winning object normal
        w_pos = scene["obj_pos"][obj_idx]
        w_rot = scene["obj_rot"][obj_idx]
        w_half = scene["obj_box_half"][obj_idx]
        _, n_obb_w, _ = intersect_obb_with_mat(
            ro, rd, w_pos, w_rot, w_half, t_min=t_min, t_max=max_ray_distance
        )
        _, n_sph_w, _ = intersect_sphere(
            ro, rd, w_pos, SPHERE_RADIUS, t_min=t_min, t_max=max_ray_distance
        )
        _, n_pyr_w, _ = intersect_convex_5planes(
            ro,
            rd,
            scene["pyr_planes"][obj_idx],
            scene["pyr_dists"][obj_idx],
            t_min=t_min,
            t_max=max_ray_distance,
        )
        n_obj_best = jnp.where(
            scene["is_sphere"][obj_idx],
            n_sph_w,
            jnp.where(scene["is_pyramid"][obj_idx], n_pyr_w, n_obb_w),
        )
        normal = jnp.where(cat == 0, n_box_best, jnp.where(cat == 1, n_ramp_best, n_obj_best))

        # Ramp local coordinate along slope axis
        r_delta = hit_pos[:2] - scene["ramp_pos"][ramp_idx, :2]
        r_yaw = scene["ramp_yaw"][ramp_idx]
        r_c = jnp.cos(r_yaw)
        r_s = jnp.sin(r_yaw)
        r_x_loc = r_c * r_delta[0] + r_s * r_delta[1]
        r_y_loc = -r_s * r_delta[0] + r_c * r_delta[1]
        r_hx = jnp.maximum(scene["ramp_size"][ramp_idx, 0], 1e-4)
        r_hy = jnp.maximum(scene["ramp_size"][ramp_idx, 1], 1e-4)
        u_ramp = jnp.clip(0.5 * (r_x_loc / r_hx + 1.0), 0.0, 1.0)
        ramp_col = scene["ramp_col_low"][ramp_idx] * (1.0 - u_ramp) + scene["ramp_col_high"][ramp_idx] * u_ramp

        albedo_srgb = jnp.where(
            cat == 0,
            scene["box_albedo"][box_idx],
            jnp.where(cat == 1, ramp_col, scene["obj_albedo"][obj_idx]),
        )

        # Top-down ramp slope & edge readability cue
        if is_ortho:
            slope_mod = 0.90 + 0.18 * u_ramp
            on_edge = (jnp.abs(r_y_loc) > r_hy - 0.06) | (jnp.abs(r_x_loc) > r_hx - 0.06)
            ramp_ortho_col = albedo_srgb * jnp.where(on_edge, 0.78, slope_mod)
            albedo_srgb = jnp.where(cat == 1, ramp_ortho_col, albedo_srgb)

        # Procedural 1.5m tile grid lines on walkable floor boxes & ramp top slopes
        grid_eligible = (
            ((cat == 0) & scene["box_is_floor"][box_idx] & (normal[2] > 0.7))
            | ((cat == 1) & (normal[2] > 0.35))
        )
        mx = jnp.mod(hit_pos[0], tile_size)
        my = jnp.mod(hit_pos[1], tile_size)
        dx = jnp.minimum(mx, tile_size - mx)
        dy = jnp.minimum(my, tile_size - my)
        d_grid = jnp.minimum(dx, dy)

        cos_v = jnp.maximum(jnp.abs(jnp.sum(normal * (-rd))), 0.15)
        pixel_world = (
            ortho_pixel_size / cos_v
            if is_ortho
            else (t_best * persp_pixel_scale) / cos_v
        )
        aa = jnp.maximum(0.010, 0.85 * pixel_world)
        line_mask = 1.0 - jnp.clip((d_grid - 0.016) / aa, 0.0, 1.0)
        fade = jnp.clip(0.045 / jnp.maximum(pixel_world, 1e-4), 0.15, 1.0)
        albedo_srgb = jnp.where(
            grid_eligible,
            albedo_srgb * (1.0 - 0.22 * fade * line_mask),
            albedo_srgb,
        )

        ndotl = jnp.maximum(jnp.sum(normal * sun_dir_n), 0.0)
        ndot_fill = jnp.maximum(jnp.sum(normal * fill_dir_n), 0.0)

        if trace_shadows:
            shadow_o = hit_pos + normal * _SHADOW_NORMAL_BIAS
            shadow_hit = _trace_shadow_ray(scene, shadow_o, sun_dir_n, max_ray_distance)
            need_shadow = hit_any & (ndotl > 0.0) & shadows_flag
            vis = jnp.where(need_shadow & shadow_hit, 0.0, 1.0)
        else:
            vis = jnp.ones_like(ndotl)

        # Linear-light illumination + 1/2.2 sRGB encoding
        albedo_lin = jnp.power(jnp.clip(albedo_srgb, 0.0, 1.0), 2.2)
        hemi_t = 0.5 * normal[2] + 0.5
        ambient_col = (
            jnp.array([0.20, 0.19, 0.17], dtype=jnp.float32) * (1.0 - hemi_t)
            + jnp.array([0.30, 0.34, 0.40], dtype=jnp.float32) * hemi_t
        )
        sun_col = jnp.array([1.00, 0.98, 0.94], dtype=jnp.float32) * (0.72 * ndotl * vis)
        fill_col = jnp.array([0.75, 0.85, 1.00], dtype=jnp.float32) * (0.14 * ndot_fill)
        lit_lin = albedo_lin * (ambient_col + sun_col + fill_col)
        lit_srgb = jnp.power(jnp.clip(lit_lin, 0.0, 1.0), 1.0 / 2.2)

        # Held-object subtle 3D Fresnel rim cue
        if not is_ortho:
            is_held = hit_any & (cat == 2) & (held_idx >= 0) & (obj_idx == held_idx)
            fresnel = jnp.power(
                1.0 - jnp.clip(jnp.sum(normal * (-rd)), 0.0, 1.0),
                2.2,
            )
            rim_col = jnp.array([0.40, 0.88, 1.00], dtype=jnp.float32)
            rim_w = 0.38 * fresnel
            lit_srgb = jnp.where(
                is_held,
                lit_srgb * (1.0 - rim_w) + rim_col * rim_w,
                lit_srgb,
            )

        # Sky / background composite on miss
        if miss_srgb is None:
            t_sky = jnp.power(jnp.clip(rd[2], 0.0, 1.0), 0.70)
            sky_h = jnp.array(SKY_HORIZON_SRGB, dtype=jnp.float32)
            sky_z = jnp.array(SKY_ZENITH_SRGB, dtype=jnp.float32)
            bg_srgb = sky_h * (1.0 - t_sky) + sky_z * t_sky
        else:
            bg_srgb = miss_srgb

        return jnp.where(hit_any, lit_srgb, bg_srgb)

    return jax.lax.map(_trace_single_ray, (ray_o, ray_d), batch_size=chunk_size)


def _apply_crosshair_and_tether(
    img_srgb: jax.Array,
    obj_pos: jax.Array,
    eye_pos: jax.Array,
    right: jax.Array,
    cam_up: jax.Array,
    forward: jax.Array,
    tan_half_x: float,
    tan_half_y: float,
    height: int,
    width: int,
    held_idx: jax.Array,
    show_crosshair: bool | jax.Array,
) -> jax.Array:
    """Overlay centered crosshair reticle and cyan tether cue in sRGB space."""
    show_flag = jnp.asarray(show_crosshair, dtype=jnp.bool_)
    cols = jnp.arange(width, dtype=jnp.float32)[None, :]
    rows = jnp.arange(height, dtype=jnp.float32)[:, None]

    scale = max(1.0, height / 240.0)
    cx = 0.5 * (width - 1)
    cy = 0.5 * (height - 1)
    dx = jnp.abs(cols - cx)
    dy = jnp.abs(rows - cy)

    gap = 3.0 * scale
    arm_end = 10.0 * scale
    half_t = 0.85 * scale
    halo_t = 1.35 * scale

    in_reticle = (
        ((dx >= gap) & (dx <= arm_end) & (dy <= half_t))
        | ((dy >= gap) & (dy <= arm_end) & (dx <= half_t))
    )
    in_halo = (
        ((dx >= gap - 0.5 * scale) & (dx <= arm_end + 0.5 * scale) & (dy <= halo_t))
        | ((dy >= gap - 0.5 * scale) & (dy <= arm_end + 0.5 * scale) & (dx <= halo_t))
    )

    reticle_col = jnp.where(
        held_idx >= 0,
        jnp.array([0.55, 0.95, 1.00], dtype=jnp.float32),
        jnp.array([1.00, 1.00, 1.00], dtype=jnp.float32),
    )

    # Screen-space tether line from lower-center hand anchor to projected held object
    max_objs = obj_pos.shape[0]
    p_held = jnp.asarray(obj_pos, dtype=jnp.float32)[jnp.clip(held_idx, 0, max_objs - 1)]
    rel = p_held - eye_pos
    cam_x = jnp.sum(rel * right)
    cam_y = jnp.sum(rel * cam_up)
    cam_z = jnp.sum(rel * forward)
    cz_safe = jnp.maximum(cam_z, 0.05)
    u_ndc = cam_x / (cz_safe * tan_half_x)
    v_ndc = cam_y / (cz_safe * tan_half_y)
    x1 = (u_ndc + 1.0) * 0.5 * width - 0.5
    y1 = (1.0 - v_ndc) * 0.5 * height - 0.5
    x0 = cx
    y0 = 0.92 * (height - 1)

    vx = x1 - x0
    vy = y1 - y0
    seg_sq = jnp.maximum(vx * vx + vy * vy, 1e-4)
    proj_t = jnp.clip(((cols - x0) * vx + (rows - y0) * vy) / seg_sq, 0.0, 1.0)
    dist_seg = jnp.sqrt((cols - (x0 + proj_t * vx)) ** 2 + (rows - (y0 + proj_t * vy)) ** 2 + 1e-8)
    tether_alpha = 0.55 * jnp.clip(1.0 - (dist_seg - 0.6 * scale) / max(0.8 * scale, 0.5), 0.0, 1.0)
    tether_alpha = jnp.where(show_flag & (held_idx >= 0) & (cam_z > 0.05), tether_alpha, 0.0)

    tether_col = jnp.array([0.45, 0.90, 1.00], dtype=jnp.float32)[None, None, :]
    out = img_srgb * (1.0 - tether_alpha[..., None]) + tether_col * tether_alpha[..., None]

    halo_alpha = jnp.where(show_flag & in_halo & (~in_reticle), 0.45, 0.0)
    out = out * (1.0 - halo_alpha[..., None])
    reticle_alpha = jnp.where(show_flag & in_reticle, 0.85, 0.0)
    out = out * (1.0 - reticle_alpha[..., None]) + reticle_col[None, None, :] * reticle_alpha[..., None]
    return out


def _apply_topdown_player_marker(
    img_srgb: jax.Array,
    pixel_xy: jax.Array,
    player_xy: jax.Array,
    player_z: jax.Array,
    player_yaw: jax.Array,
) -> jax.Array:
    """Overlay crisp blue player badge and directional yaw arrow in world XY."""
    valid_p = player_z > _MIN_VALID_Z
    d_xy = pixel_xy - player_xy[None, None, :]
    dist = jnp.sqrt(jnp.sum(d_xy * d_xy, axis=-1) + 1e-12)

    in_core = valid_p & (dist <= 0.32)
    in_ring = valid_p & (dist > 0.32) & (dist <= 0.41)

    cy = jnp.cos(player_yaw)
    sy = jnp.sin(player_yaw)
    fwd = jnp.array([cy, sy], dtype=jnp.float32)
    perp = jnp.array([-sy, cy], dtype=jnp.float32)

    u = jnp.sum(d_xy * fwd[None, None, :], axis=-1)
    v = jnp.abs(jnp.sum(d_xy * perp[None, None, :], axis=-1))

    # Inner bright arrow (shaft + arrowhead extending to 0.76m)
    in_shaft = (u >= 0.0) & (u <= 0.46) & (v <= 0.075)
    head_half_w = 0.24 * jnp.clip((0.76 - u) / 0.36, 0.0, 1.0)
    in_head = (u >= 0.40) & (u <= 0.76) & (v <= head_half_w)
    in_arrow = valid_p & (in_shaft | in_head)

    # Thin dark outline around arrow for contrast on cream floors & dark walls
    out_shaft = (u >= -0.04) & (u <= 0.48) & (v <= 0.115)
    out_head_w = 0.29 * jnp.clip((0.81 - u) / 0.43, 0.0, 1.0)
    out_head = (u >= 0.38) & (u <= 0.81) & (v <= out_head_w)
    in_arrow_outline = valid_p & (out_shaft | out_head) & (~in_arrow)

    blue_col = jnp.array([0.16, 0.48, 0.92], dtype=jnp.float32)
    white_col = jnp.array([0.98, 0.99, 1.00], dtype=jnp.float32)
    dark_col = jnp.array([0.06, 0.10, 0.18], dtype=jnp.float32)
    arrow_col = jnp.array([0.95, 0.99, 1.00], dtype=jnp.float32)

    out = jnp.where(in_ring[..., None], white_col[None, None, :], img_srgb)
    out = jnp.where(in_core[..., None], blue_col[None, None, :], out)
    out = jnp.where(in_arrow_outline[..., None], dark_col[None, None, :], out)
    out = jnp.where(in_arrow[..., None], arrow_col[None, None, :], out)
    return out


# =============================================================================
# Public Renderer API
# =============================================================================
def render_rgb(
    topology: WorldTopology,
    obj_pos: jax.Array,
    obj_quat: jax.Array,
    obj_shape: jax.Array,
    obj_color: jax.Array,
    obj_active: jax.Array,
    player_pos: jax.Array,
    player_yaw: float | jax.Array,
    player_pitch: float | jax.Array,
    height: int = 72,
    width: int = 96,
    shadows: bool | jax.Array = True,
    held_obj_idx: int | jax.Array = -1,
    show_crosshair: bool | jax.Array = False,
    *,
    cfg: RenderConfig | None = None,
    env_cfg: EnvConfig | None = None,
) -> jax.Array:
    """Render first-person RGB image ``uint8 (height, width, 3)``.

    Camera convention:
        - Eye position: ``player_pos + [0, 0, eye_height_offset]`` (``+0.35m``).
        - ``player_yaw = 0`` faces ``+X``, rotating CCW around ``+Z``.
        - ``player_pitch > 0`` tilts upward toward ``+Z`` sky.
        - Player's own capsule is excluded from first-person rays.
    """
    r_cfg = cfg if cfg is not None else RenderConfig()
    e_cfg = env_cfg if env_cfg is not None else EnvConfig()

    from xland_jax.renderer.cuda_ffi import can_use_cuda_renderer, render_rgb_cuda

    if can_use_cuda_renderer(topology, obj_pos, show_crosshair):
        rgb_u8 = render_rgb_cuda(
            topology,
            obj_pos,
            obj_quat,
            obj_shape,
            obj_color,
            obj_active,
            player_pos,
            player_yaw,
            player_pitch,
            height=height,
            width=width,
            shadows=shadows,
            held_obj_idx=held_obj_idx,
            cfg=r_cfg,
            env_cfg=e_cfg,
        )
        if isinstance(show_crosshair, bool) and not show_crosshair:
            return rgb_u8
        p_pos = jnp.asarray(player_pos, dtype=jnp.float32).reshape(-1, 3)[0]
        eye_pos = p_pos + jnp.array([0.0, 0.0, r_cfg.eye_height_offset], dtype=jnp.float32)
        yaw = jnp.asarray(player_yaw, dtype=jnp.float32)
        pitch = jnp.asarray(player_pitch, dtype=jnp.float32)
        cy, sy = jnp.cos(yaw), jnp.sin(yaw)
        cp, sp = jnp.cos(pitch), jnp.sin(pitch)
        forward = jnp.stack([cp * cy, cp * sy, sp], axis=0)
        right = jnp.stack([sy, -cy, jnp.zeros_like(cy)], axis=0)
        cam_up = jnp.cross(right, forward)
        tan_half_y = math.tan(math.radians(r_cfg.fov_y_deg) * 0.5)
        tan_half_x = tan_half_y * (width / height)
        held_idx = jnp.asarray(held_obj_idx, dtype=jnp.int32)
        img_srgb = _apply_crosshair_and_tether(
            rgb_u8.astype(jnp.float32) / 255.0,
            jnp.asarray(obj_pos, dtype=jnp.float32),
            eye_pos,
            right,
            cam_up,
            forward,
            tan_half_x,
            tan_half_y,
            height,
            width,
            held_idx,
            show_crosshair,
        )
        return jnp.clip(jnp.round(img_srgb * 255.0), 0.0, 255.0).astype(jnp.uint8)

    p_pos = jnp.asarray(player_pos, dtype=jnp.float32).reshape(-1, 3)[0]
    eye_pos = p_pos + jnp.array([0.0, 0.0, r_cfg.eye_height_offset], dtype=jnp.float32)

    yaw = jnp.asarray(player_yaw, dtype=jnp.float32)
    pitch = jnp.asarray(player_pitch, dtype=jnp.float32)
    cy, sy = jnp.cos(yaw), jnp.sin(yaw)
    cp, sp = jnp.cos(pitch), jnp.sin(pitch)

    forward = jnp.stack([cp * cy, cp * sy, sp], axis=0)
    right = jnp.stack([sy, -cy, jnp.zeros_like(cy)], axis=0)
    cam_up = jnp.cross(right, forward)

    tan_half_y = math.tan(math.radians(r_cfg.fov_y_deg) * 0.5)
    tan_half_x = tan_half_y * (width / height)

    cols = jnp.arange(width, dtype=jnp.float32)
    rows = jnp.arange(height, dtype=jnp.float32)
    u = (((cols + 0.5) / width) * 2.0 - 1.0) * tan_half_x
    v = (1.0 - ((rows + 0.5) / height) * 2.0) * tan_half_y
    uu, vv = jnp.meshgrid(u, v)  # (H, W)

    ray_d_grid = (
        forward[None, None, :]
        + uu[..., None] * right[None, None, :]
        + vv[..., None] * cam_up[None, None, :]
    )
    ray_d_grid = _normalize_vec(ray_d_grid)

    num_rays = height * width
    ray_d_flat = ray_d_grid.reshape(num_rays, 3)
    ray_o_flat = jnp.broadcast_to(eye_pos[None, :], (num_rays, 3))

    scene = _prepare_scene(
        topology,
        obj_pos,
        obj_quat,
        obj_shape,
        obj_color,
        obj_active,
        e_cfg.height_step,
    )
    sun_dir_n = _normalize_vec(jnp.array(r_cfg.sun_dir, dtype=jnp.float32))
    fill_dir_n = _normalize_vec(jnp.array(_FILL_DIR, dtype=jnp.float32))
    held_idx = jnp.asarray(held_obj_idx, dtype=jnp.int32)

    img_flat = _render_rays_chunked(
        scene,
        ray_o_flat,
        ray_d_flat,
        num_rays=num_rays,
        t_min=_PRIMARY_T_MIN,
        max_ray_distance=r_cfg.max_ray_distance,
        tile_size=e_cfg.tile_size,
        sun_dir_n=sun_dir_n,
        fill_dir_n=fill_dir_n,
        shadows=shadows,
        held_idx=held_idx,
        is_ortho=False,
        persp_pixel_scale=(2.0 * tan_half_y) / height,
        ortho_pixel_size=0.0,
        miss_srgb=None,
        shared_origin=eye_pos,
    )
    img_srgb = img_flat.reshape(height, width, 3)

    if not (isinstance(show_crosshair, bool) and not show_crosshair):
        img_srgb = _apply_crosshair_and_tether(
            img_srgb,
            scene["obj_pos"],
            eye_pos,
            right,
            cam_up,
            forward,
            tan_half_x,
            tan_half_y,
            height,
            width,
            held_idx,
            show_crosshair,
        )

    return jnp.clip(jnp.round(img_srgb * 255.0), 0.0, 255.0).astype(jnp.uint8)


def render_top_down(
    topology: WorldTopology,
    obj_pos: jax.Array,
    obj_quat: jax.Array,
    obj_shape: jax.Array,
    obj_color: jax.Array,
    obj_active: jax.Array,
    player_pos: jax.Array,
    player_yaw: float | jax.Array,
    height: int = 256,
    width: int = 256,
    *,
    shadows: bool | jax.Array = True,
    cfg: RenderConfig | None = None,
    env_cfg: EnvConfig | None = None,
) -> jax.Array:
    """Render orthographic ``-Z`` arena overview map ``uint8 (height, width, 3)``.

    Automatically frames all active terrain boxes and ramps (falling back to
    ``[0, 16.5] x [0, 16.5]``), preserves ``1:1`` metric aspect ratio, renders
    ramps with slope/edge cues, and overlays the blue player marker + yaw arrow.
    """
    r_cfg = cfg if cfg is not None else RenderConfig()
    e_cfg = env_cfg if env_cfg is not None else EnvConfig()

    scene = _prepare_scene(
        topology,
        obj_pos,
        obj_quat,
        obj_shape,
        obj_color,
        obj_active,
        e_cfg.height_step,
    )

    box_valid = scene["box_valid"]
    ramp_valid = scene["ramp_valid"]
    b_min = jnp.where(box_valid[:, None], scene["box_pos"][:, :2] - scene["box_size"][:, :2], 1e6)
    b_max = jnp.where(box_valid[:, None], scene["box_pos"][:, :2] + scene["box_size"][:, :2], -1e6)
    r_min = jnp.where(ramp_valid[:, None], scene["ramp_pos"][:, :2] - scene["ramp_size"][:, :2], 1e6)
    r_max = jnp.where(ramp_valid[:, None], scene["ramp_pos"][:, :2] + scene["ramp_size"][:, :2], -1e6)

    any_geom = jnp.any(box_valid) | jnp.any(ramp_valid)
    arena_w, arena_h = e_cfg.arena_size_xy
    min_xy = jnp.where(
        any_geom,
        jnp.minimum(jnp.min(b_min, axis=0), jnp.min(r_min, axis=0)),
        jnp.array([0.0, 0.0], dtype=jnp.float32),
    )
    max_xy = jnp.where(
        any_geom,
        jnp.maximum(jnp.max(b_max, axis=0), jnp.max(r_max, axis=0)),
        jnp.array([arena_w, arena_h], dtype=jnp.float32),
    )

    margin = 0.25
    center_xy = 0.5 * (min_xy + max_xy)
    span_x_raw = (max_xy[0] - min_xy[0]) + 2.0 * margin
    span_y_raw = (max_xy[1] - min_xy[1]) + 2.0 * margin
    aspect = width / height
    span_y = jnp.maximum(span_y_raw, span_x_raw / aspect)
    span_x = span_y * aspect
    ortho_pixel_size = span_y / height

    cols = (jnp.arange(width, dtype=jnp.float32) + 0.5) / width - 0.5
    rows = 0.5 - (jnp.arange(height, dtype=jnp.float32) + 0.5) / height
    xs = center_xy[0] + cols * span_x
    ys = center_xy[1] + rows * span_y
    xx, yy = jnp.meshgrid(xs, ys)  # (H, W)
    pixel_xy = jnp.stack([xx, yy], axis=-1)

    num_rays = height * width
    ray_o_flat = jnp.stack(
        [xx.reshape(num_rays), yy.reshape(num_rays), jnp.full((num_rays,), 20.0, dtype=jnp.float32)],
        axis=-1,
    )
    ray_d_flat = jnp.broadcast_to(
        jnp.array([[0.0, 0.0, -1.0]], dtype=jnp.float32),
        (num_rays, 3),
    )

    sun_dir_n = _normalize_vec(jnp.array(r_cfg.sun_dir, dtype=jnp.float32))
    fill_dir_n = _normalize_vec(jnp.array(_FILL_DIR, dtype=jnp.float32))

    img_flat = _render_rays_chunked(
        scene,
        ray_o_flat,
        ray_d_flat,
        num_rays=num_rays,
        t_min=_ORTHO_T_MIN,
        max_ray_distance=r_cfg.max_ray_distance,
        tile_size=e_cfg.tile_size,
        sun_dir_n=sun_dir_n,
        fill_dir_n=fill_dir_n,
        shadows=shadows,
        held_idx=jnp.int32(-1),
        is_ortho=True,
        persp_pixel_scale=0.0,
        ortho_pixel_size=ortho_pixel_size,
        miss_srgb=jnp.array(TOPDOWN_BG_SRGB, dtype=jnp.float32),
    )
    img_srgb = img_flat.reshape(height, width, 3)

    p_pos = jnp.asarray(player_pos, dtype=jnp.float32).reshape(-1, 3)[0]
    img_srgb = _apply_topdown_player_marker(
        img_srgb,
        pixel_xy,
        p_pos[:2],
        p_pos[2],
        jnp.asarray(player_yaw, dtype=jnp.float32),
    )
    return jnp.clip(jnp.round(img_srgb * 255.0), 0.0, 255.0).astype(jnp.uint8)


def diorama_camera_params(
    topology: WorldTopology,
    height: int = 512,
    width: int = 512,
    *,
    elev_deg: float = 68.0,
    azimuth_deg: float = -90.0,
    fov_y_deg: float = 34.0,
    distance: float | None = None,
    env_cfg: EnvConfig | None = None,
) -> dict[str, np.ndarray | float | int]:
    """Compute steep elevated perspective camera parameters framing the arena diorama."""
    del topology
    e_cfg = env_cfg if env_cfg is not None else EnvConfig()
    arena_w, arena_h = e_cfg.arena_size_xy
    cx, cy = 0.5 * arena_w, 0.5 * arena_h
    target = np.array([cx, cy, 0.85], dtype=np.float32)

    elev = math.radians(float(elev_deg))
    az = math.radians(float(azimuth_deg))
    fov_y = math.radians(float(fov_y_deg))
    tan_half_y = math.tan(0.5 * fov_y)
    aspect = float(width) / float(height)
    tan_half_x = tan_half_y * aspect

    if distance is None:
        half_span = 0.5 * max(arena_w, arena_h) + 1.35
        dist = float(half_span / min(tan_half_x, tan_half_y) * 1.08)
    else:
        dist = float(distance)

    eye = target + np.array(
        [
            dist * math.cos(elev) * math.cos(az),
            dist * math.cos(elev) * math.sin(az),
            dist * math.sin(elev),
        ],
        dtype=np.float32,
    )
    fwd = target - eye
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(fwd, world_up)
    if float(np.linalg.norm(right)) < 1e-5:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        right = right / float(np.linalg.norm(right))
    cam_up = np.cross(right, fwd)
    cam_up = cam_up / max(float(np.linalg.norm(cam_up)), 1e-6)

    return {
        "eye": eye,
        "target": target,
        "forward": fwd,
        "right": right,
        "cam_up": cam_up,
        "tan_half_x": float(tan_half_x),
        "tan_half_y": float(tan_half_y),
        "width": int(width),
        "height": int(height),
        "elev_deg": float(elev_deg),
        "azimuth_deg": float(azimuth_deg),
    }


def project_diorama_points(
    pts_xyz: np.ndarray,
    cam: dict[str, np.ndarray | float | int],
) -> np.ndarray:
    """Project world 3D points ``(..., 3)`` into diorama pixel coordinates ``(..., 2)`` ``(u, v)``."""
    pts = np.asarray(pts_xyz, dtype=np.float32)
    rel = pts - np.asarray(cam["eye"], dtype=np.float32)
    cx = np.sum(rel * np.asarray(cam["right"], dtype=np.float32), axis=-1)
    cy = np.sum(rel * np.asarray(cam["cam_up"], dtype=np.float32), axis=-1)
    cz = np.maximum(np.sum(rel * np.asarray(cam["forward"], dtype=np.float32), axis=-1), 1e-3)
    u_ndc = cx / (cz * float(cam["tan_half_x"]))
    v_ndc = cy / (cz * float(cam["tan_half_y"]))
    u_px = (u_ndc + 1.0) * 0.5 * float(cam["width"]) - 0.5
    v_px = (1.0 - v_ndc) * 0.5 * float(cam["height"]) - 0.5
    return np.stack([u_px, v_px], axis=-1)


def render_diorama(
    topology: WorldTopology,
    obj_pos: jax.Array,
    obj_quat: jax.Array,
    obj_shape: jax.Array,
    obj_color: jax.Array,
    obj_active: jax.Array,
    height: int = 512,
    width: int = 512,
    *,
    elev_deg: float = 68.0,
    azimuth_deg: float = -90.0,
    fov_y_deg: float = 34.0,
    distance: float | None = None,
    cutaway_front_wall: bool = True,
    bg_srgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    shadows: bool | jax.Array = True,
    cfg: RenderConfig | None = None,
    env_cfg: EnvConfig | None = None,
) -> tuple[jax.Array, dict[str, np.ndarray | float | int]]:
    """Render steep-perspective 3D diorama ``uint8 (H, W, 3)`` + camera dict for 3D projection."""
    r_cfg = cfg if cfg is not None else RenderConfig()
    e_cfg = env_cfg if env_cfg is not None else EnvConfig()

    scene = _prepare_scene(
        topology,
        obj_pos,
        obj_quat,
        obj_shape,
        obj_color,
        obj_active,
        e_cfg.height_step,
    )

    cam = diorama_camera_params(
        topology,
        height=height,
        width=width,
        elev_deg=elev_deg,
        azimuth_deg=azimuth_deg,
        fov_y_deg=fov_y_deg,
        distance=distance,
        env_cfg=e_cfg,
    )

    if cutaway_front_wall:
        arena_w, arena_h = e_cfg.arena_size_xy
        eye = np.asarray(cam["eye"], dtype=np.float32)
        cx, cy = 0.5 * arena_w, 0.5 * arena_h
        bp = scene["box_pos"]
        is_perim = ~scene["box_is_floor"]
        if abs(eye[1] - cy) >= abs(eye[0] - cx):
            front_wall = is_perim & (bp[:, 1] < 0.0) if eye[1] < cy else is_perim & (bp[:, 1] > arena_h)
        else:
            front_wall = is_perim & (bp[:, 0] < 0.0) if eye[0] < cx else is_perim & (bp[:, 0] > arena_w)
        scene["box_valid"] = scene["box_valid"] & (~front_wall)

    eye_j = jnp.asarray(cam["eye"], dtype=jnp.float32)
    fwd_j = jnp.asarray(cam["forward"], dtype=jnp.float32)
    right_j = jnp.asarray(cam["right"], dtype=jnp.float32)
    up_j = jnp.asarray(cam["cam_up"], dtype=jnp.float32)
    tan_hx = float(cam["tan_half_x"])
    tan_hy = float(cam["tan_half_y"])

    cols = (jnp.arange(width, dtype=jnp.float32) + 0.5) / width * 2.0 - 1.0
    rows = 1.0 - (jnp.arange(height, dtype=jnp.float32) + 0.5) / height * 2.0
    uu, vv = jnp.meshgrid(cols, rows)
    ray_d = (
        fwd_j[None, None, :]
        + (uu * tan_hx)[..., None] * right_j[None, None, :]
        + (vv * tan_hy)[..., None] * up_j[None, None, :]
    )
    ray_d = _normalize_vec(ray_d)
    num_rays = height * width
    ray_d_flat = ray_d.reshape(num_rays, 3)
    ray_o_flat = jnp.broadcast_to(eye_j[None, :], (num_rays, 3))

    sun_dir_n = _normalize_vec(jnp.array(r_cfg.sun_dir, dtype=jnp.float32))
    fill_dir_n = _normalize_vec(jnp.array(_FILL_DIR, dtype=jnp.float32))
    persp_pixel_scale = (2.0 * tan_hy) / max(float(height), 1.0)

    img_flat = _render_rays_chunked(
        scene,
        ray_o_flat,
        ray_d_flat,
        num_rays=num_rays,
        t_min=0.1,
        max_ray_distance=120.0,
        tile_size=e_cfg.tile_size,
        sun_dir_n=sun_dir_n,
        fill_dir_n=fill_dir_n,
        shadows=shadows,
        held_idx=jnp.int32(-1),
        is_ortho=False,
        persp_pixel_scale=persp_pixel_scale,
        ortho_pixel_size=0.0,
        miss_srgb=jnp.array(bg_srgb, dtype=jnp.float32),
    )
    img_u8 = jnp.clip(jnp.round(img_flat.reshape(height, width, 3) * 255.0), 0.0, 255.0).astype(jnp.uint8)
    return img_u8, cam


def check_line_of_sight(
    topology: WorldTopology,
    obj_pos: jax.Array,
    obj_quat: jax.Array,
    obj_shape: jax.Array,
    obj_active: jax.Array,
    player_pos: jax.Array,
    origin: jax.Array,
    target: jax.Array,
    ignore_idx_a: int | jax.Array = -1,
    ignore_idx_b: int | jax.Array = -1,
    *,
    env_cfg: EnvConfig | None = None,
) -> jax.Array:
    """Check unobstructed line of sight between ``origin`` and ``target``.

    Entity index convention (matching ``PhysicsBackend``):
        - ``0 .. max_objects - 1`` (``0..23``): dynamic objects
        - ``max_objects`` (``24``): ``player_0`` capsule
        - ``-1`` (any ``< 0``): ignore nothing

    Returns:
        Scalar ``bool`` JAX array (``True`` if unobstructed, ``False`` if occluded).
    """
    e_cfg = env_cfg if env_cfg is not None else EnvConfig()

    orig = jnp.asarray(origin, dtype=jnp.float32).reshape(3)
    targ = jnp.asarray(target, dtype=jnp.float32).reshape(3)
    p_pos = jnp.asarray(player_pos, dtype=jnp.float32).reshape(-1, 3)[0]

    delta = targ - orig
    dist_sq = jnp.sum(delta * delta)
    dist = jnp.sqrt(jnp.maximum(dist_sq, EPS_NORM))
    d = jnp.where(
        dist_sq > 1e-10,
        delta / dist,
        jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32),
    )
    eps = 1e-4
    t_min = eps
    t_max = jnp.maximum(dist - eps, eps)

    # Terrain boxes (48)
    box_pos = jnp.asarray(topology.box_pos, dtype=jnp.float32)
    box_size = jnp.asarray(topology.box_size, dtype=jnp.float32)
    box_valid = (
        jnp.asarray(topology.box_active, dtype=jnp.bool_)
        & (box_pos[:, 2] > _MIN_VALID_Z)
        & jnp.all(box_size > 0.0, axis=-1)
    )
    box_hits = intersect_aabb_hit(orig[None, :], d[None, :], box_pos, box_size, t_min=t_min, t_max=t_max)
    occ_box = jnp.any(box_hits & box_valid)

    # Ramps (16)
    ramp_pos = jnp.asarray(topology.ramp_pos, dtype=jnp.float32)
    ramp_yaw = jnp.asarray(topology.ramp_yaw, dtype=jnp.float32)
    ramp_size = jnp.asarray(topology.ramp_size, dtype=jnp.float32)
    ramp_valid = (
        jnp.asarray(topology.ramp_active, dtype=jnp.bool_)
        & (ramp_pos[:, 2] > _MIN_VALID_Z)
        & jnp.all(ramp_size > 0.0, axis=-1)
    )
    r_planes, r_dists = ramp_planes_world(ramp_pos, ramp_yaw, ramp_size)
    ramp_hits = intersect_convex_5planes_hit(orig[None, :], d[None, :], r_planes, r_dists, t_min=t_min, t_max=t_max)
    occ_ramp = jnp.any(ramp_hits & ramp_valid)

    # Dynamic objects (24)
    o_pos = jnp.asarray(obj_pos, dtype=jnp.float32)
    o_quat = jnp.asarray(obj_quat, dtype=jnp.float32)
    o_shape = jnp.asarray(obj_shape, dtype=jnp.int32)
    o_active = jnp.asarray(obj_active, dtype=jnp.bool_)

    num_objs = o_pos.shape[0]
    idx_a = jnp.asarray(ignore_idx_a, dtype=jnp.int32)
    idx_b = jnp.asarray(ignore_idx_b, dtype=jnp.int32)
    slot_ids = jnp.arange(num_objs, dtype=jnp.int32)

    is_wall = o_shape == SHAPE_WALL
    is_cube = o_shape == SHAPE_CUBE
    is_sphere = o_shape == SHAPE_SPHERE
    is_pyramid = o_shape == SHAPE_PYRAMID
    obj_valid = (
        o_active
        & (is_wall | is_cube | is_sphere | is_pyramid)
        & (o_pos[:, 2] > _MIN_VALID_Z)
        & (slot_ids != idx_a)
        & (slot_ids != idx_b)
    )

    obj_box_half = jnp.where(
        is_wall[:, None],
        jnp.array(WALL_HALF_EXTENTS, dtype=jnp.float32),
        jnp.array(CUBE_HALF_EXTENTS, dtype=jnp.float32),
    )
    obj_rot = safe_quat_to_mat(o_quat)
    p_planes, p_dists = pyramid_planes_world(o_pos, o_quat, PYRAMID_HALF_BASE, PYRAMID_HALF_HEIGHT)

    hit_obb = intersect_obb_with_mat_hit(
        orig[None, :], d[None, :], o_pos, obj_rot, obj_box_half, t_min=t_min, t_max=t_max
    )
    hit_sph = intersect_sphere_hit(orig[None, :], d[None, :], o_pos, SPHERE_RADIUS, t_min=t_min, t_max=t_max)
    hit_pyr = intersect_convex_5planes_hit(orig[None, :], d[None, :], p_planes, p_dists, t_min=t_min, t_max=t_max)
    obj_hits = (
        (hit_obb & (is_wall | is_cube))
        | (hit_sph & is_sphere)
        | (hit_pyr & is_pyramid)
    ) & obj_valid
    occ_obj = jnp.any(obj_hits)

    # Player capsule (index = num_objs, default 24)
    player_mask = (p_pos[2] > _MIN_VALID_Z) & (num_objs != idx_a) & (num_objs != idx_b)
    player_hit = intersect_capsule_hit(
        orig,
        d,
        p_pos,
        radius=e_cfg.player_radius,
        height=e_cfg.player_height,
        t_min=t_min,
        t_max=t_max,
    )
    occ_player = player_mask & player_hit

    occluded = occ_box | occ_ramp | occ_obj | occ_player
    return jnp.where(dist_sq <= 1e-10, jnp.bool_(True), ~occluded)


def check_line_of_sight_batch(
    topology: WorldTopology,
    obj_pos: jax.Array,
    obj_quat: jax.Array,
    obj_shape: jax.Array,
    obj_active: jax.Array,
    player_pos: jax.Array,
    origins: jax.Array,
    targets: jax.Array,
    ignore_idx_a: jax.Array,
    ignore_idx_b: jax.Array,
    *,
    env_cfg: EnvConfig | None = None,
) -> jax.Array:
    """Vectorized line-of-sight check for ``(R,)`` rays preparing scene geometry ONCE."""
    e_cfg = env_cfg if env_cfg is not None else EnvConfig()

    origs = jnp.asarray(origins, dtype=jnp.float32).reshape(-1, 3)
    targs = jnp.asarray(targets, dtype=jnp.float32).reshape(-1, 3)
    p_pos = jnp.asarray(player_pos, dtype=jnp.float32).reshape(-1, 3)[0]
    idx_a = jnp.asarray(ignore_idx_a, dtype=jnp.int32).reshape(-1)
    idx_b = jnp.asarray(ignore_idx_b, dtype=jnp.int32).reshape(-1)

    # Prepare static + dynamic scene geometry ONCE across all R rays
    box_pos = jnp.asarray(topology.box_pos, dtype=jnp.float32)
    box_size = jnp.asarray(topology.box_size, dtype=jnp.float32)
    box_valid = (
        jnp.asarray(topology.box_active, dtype=jnp.bool_)
        & (box_pos[:, 2] > _MIN_VALID_Z)
        & jnp.all(box_size > 0.0, axis=-1)
    )

    ramp_pos = jnp.asarray(topology.ramp_pos, dtype=jnp.float32)
    ramp_yaw = jnp.asarray(topology.ramp_yaw, dtype=jnp.float32)
    ramp_size = jnp.asarray(topology.ramp_size, dtype=jnp.float32)
    ramp_valid = (
        jnp.asarray(topology.ramp_active, dtype=jnp.bool_)
        & (ramp_pos[:, 2] > _MIN_VALID_Z)
        & jnp.all(ramp_size > 0.0, axis=-1)
    )
    r_planes, r_dists = ramp_planes_world(ramp_pos, ramp_yaw, ramp_size)

    o_pos = jnp.asarray(obj_pos, dtype=jnp.float32)
    o_quat = jnp.asarray(obj_quat, dtype=jnp.float32)
    o_shape = jnp.asarray(obj_shape, dtype=jnp.int32)
    o_active = jnp.asarray(obj_active, dtype=jnp.bool_)
    num_objs = o_pos.shape[0]
    slot_ids = jnp.arange(num_objs, dtype=jnp.int32)

    is_wall = o_shape == SHAPE_WALL
    is_cube = o_shape == SHAPE_CUBE
    is_sphere = o_shape == SHAPE_SPHERE
    is_pyramid = o_shape == SHAPE_PYRAMID
    base_obj_valid = (
        o_active
        & (is_wall | is_cube | is_sphere | is_pyramid)
        & (o_pos[:, 2] > _MIN_VALID_Z)
    )
    obj_box_half = jnp.where(
        is_wall[:, None],
        jnp.array(WALL_HALF_EXTENTS, dtype=jnp.float32),
        jnp.array(CUBE_HALF_EXTENTS, dtype=jnp.float32),
    )
    obj_rot = safe_quat_to_mat(o_quat)
    p_planes, p_dists = pyramid_planes_world(o_pos, o_quat, PYRAMID_HALF_BASE, PYRAMID_HALF_HEIGHT)
    p_valid_base = p_pos[2] > _MIN_VALID_Z
    p_rad = e_cfg.player_radius
    p_h = e_cfg.player_height

    def _trace_one(orig, targ, ia, ib):
        delta = targ - orig
        dist_sq = jnp.sum(delta * delta)
        dist = jnp.sqrt(jnp.maximum(dist_sq, EPS_NORM))
        d = jnp.where(
            dist_sq > 1e-10,
            delta / dist,
            jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32),
        )
        eps = 1e-4
        t_min = eps
        t_max = jnp.maximum(dist - eps, eps)

        occ_box = jnp.any(
            intersect_aabb_hit(orig[None, :], d[None, :], box_pos, box_size, t_min=t_min, t_max=t_max)
            & box_valid
        )
        occ_ramp = jnp.any(
            intersect_convex_5planes_hit(orig[None, :], d[None, :], r_planes, r_dists, t_min=t_min, t_max=t_max)
            & ramp_valid
        )
        obj_valid = base_obj_valid & (slot_ids != ia) & (slot_ids != ib)
        hit_obb = intersect_obb_with_mat_hit(
            orig[None, :], d[None, :], o_pos, obj_rot, obj_box_half, t_min=t_min, t_max=t_max
        )
        hit_sph = intersect_sphere_hit(orig[None, :], d[None, :], o_pos, SPHERE_RADIUS, t_min=t_min, t_max=t_max)
        hit_pyr = intersect_convex_5planes_hit(orig[None, :], d[None, :], p_planes, p_dists, t_min=t_min, t_max=t_max)
        occ_obj = jnp.any(
            ((hit_obb & (is_wall | is_cube)) | (hit_sph & is_sphere) | (hit_pyr & is_pyramid))
            & obj_valid
        )
        occ_player = (
            p_valid_base
            & (num_objs != ia)
            & (num_objs != ib)
            & intersect_capsule_hit(orig, d, p_pos, radius=p_rad, height=p_h, t_min=t_min, t_max=t_max)
        )
        occluded = occ_box | occ_ramp | occ_obj | occ_player
        return jnp.where(dist_sq <= 1e-10, jnp.bool_(True), ~occluded)

    return jax.vmap(_trace_one)(origs, targs, idx_a, idx_b)


__all__ = [
    "FLOOR_PALETTE_SRGB",
    "OBJECT_PALETTE_SRGB",
    "SKY_HORIZON_SRGB",
    "SKY_ZENITH_SRGB",
    "TOPDOWN_BG_SRGB",
    "WALL_CHARCOAL_SRGB",
    "check_line_of_sight",
    "check_line_of_sight_batch",
    "diorama_camera_params",
    "project_diorama_points",
    "render_diorama",
    "render_rgb",
    "render_top_down",
]
