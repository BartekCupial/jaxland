"""Elevated 3rd-person perspective raytraced camera for JaxLand visualizations.

Purely offline visualization utility built on top of ``xland_jax.renderer.raytracer``
without modifying any training physics, task generation, or observation rendering code.

Features:
  - Auto-framed elevated 3/4 arena diorama view (``mode="arena"``) and smooth
    fixed-azimuth elevated follow camera (``mode="follow"``).
  - Stylized 3D raytraced player avatar (ceramic capsule + cobalt base ring +
    dark visor with glowing cyan eye band) with true depth occlusion and cast shadows.
  - Screen-space anti-aliased cyan tether beam when carrying an object.
  - Optional 2x2 supersampling (``ssaa=2``) for crisp publication/blog anti-aliasing.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from xland_jax.config import EnvConfig, RenderConfig
from xland_jax.renderer.intersect import (
    DEFAULT_PLAYER_HEIGHT,
    DEFAULT_PLAYER_RADIUS,
    SPHERE_RADIUS,
    T_MISS,
    intersect_aabb,
    intersect_capsule,
    intersect_capsule_hit,
    intersect_convex_5planes,
    intersect_obb_with_mat,
    intersect_sphere,
    safe_inv_dir,
)
from xland_jax.renderer.raytracer import (
    SKY_HORIZON_SRGB,
    SKY_ZENITH_SRGB,
    _FILL_DIR,
    _PRIMARY_T_MIN,
    _SHADOW_NORMAL_BIAS,
    _choose_chunk_size,
    _normalize_vec,
    _prepare_scene,
    _t_convex_5planes_from_s,
    _t_slab_from_bounds,
    _t_sphere_from_oc,
    _trace_shadow_ray,
)
from xland_jax.types import WorldTopology


def _project_point(
    pt: jax.Array,
    cam_pos: jax.Array,
    right: jax.Array,
    cam_up: jax.Array,
    forward: jax.Array,
    tan_half_x: float,
    tan_half_y: float,
    height: int,
    width: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Project a 3D world point to pixel coordinates ``(px, py, in_front)``."""
    rel = pt - cam_pos
    z_cam = jnp.sum(rel * forward)
    x_cam = jnp.sum(rel * right)
    y_cam = jnp.sum(rel * cam_up)
    z_safe = jnp.where(z_cam > 1e-3, z_cam, 1.0)
    u = (x_cam / z_safe) / tan_half_x
    v = (y_cam / z_safe) / tan_half_y
    px = (0.5 * (u + 1.0)) * width - 0.5
    py = (0.5 * (1.0 - v)) * height - 0.5
    return px, py, z_cam > 1e-3


def _draw_tether_beam(
    img_srgb: jax.Array,
    start_world: jax.Array,
    end_world: jax.Array,
    cam_pos: jax.Array,
    right: jax.Array,
    cam_up: jax.Array,
    forward: jax.Array,
    tan_half_x: float,
    tan_half_y: float,
    height: int,
    width: int,
    active: jax.Array,
) -> jax.Array:
    """Blend a crisp anti-aliased cyan tether beam between avatar and held object."""
    x0, y0, ok0 = _project_point(
        start_world, cam_pos, right, cam_up, forward, tan_half_x, tan_half_y, height, width
    )
    x1, y1, ok1 = _project_point(
        end_world, cam_pos, right, cam_up, forward, tan_half_x, tan_half_y, height, width
    )
    draw_ok = active & ok0 & ok1

    cols = jnp.arange(width, dtype=jnp.float32)
    rows = jnp.arange(height, dtype=jnp.float32)
    xx, yy = jnp.meshgrid(cols, rows)

    dx = x1 - x0
    dy = y1 - y0
    seg_len_sq = jnp.maximum(dx * dx + dy * dy, 1e-5)
    t = jnp.clip(((xx - x0) * dx + (yy - y0) * dy) / seg_len_sq, 0.0, 1.0)
    cx = x0 + t * dx
    cy = y0 + t * dy
    dist = jnp.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    scale = max(1.0, height / 480.0)
    core = jnp.clip(1.0 - (dist - 1.1 * scale) / (1.4 * scale), 0.0, 1.0)
    glow = jnp.exp(-0.5 * (dist / (3.8 * scale)) ** 2) * 0.42
    alpha = jnp.where(draw_ok, jnp.clip(core * 0.85 + glow, 0.0, 0.92), 0.0)

    beam_col = jnp.array([0.22, 0.88, 1.00], dtype=jnp.float32)
    return img_srgb * (1.0 - alpha[..., None]) + beam_col * alpha[..., None]


def _render_third_person_rays(
    scene: dict[str, jax.Array],
    cam_pos: jax.Array,
    ray_d: jax.Array,
    *,
    player_pos: jax.Array,
    player_yaw: jax.Array,
    player_radius: float,
    player_height: float,
    num_rays: int,
    max_ray_distance: float,
    tile_size: float,
    sun_dir_n: jax.Array,
    fill_dir_n: jax.Array,
    shadows: bool | jax.Array,
    held_idx: jax.Array,
    persp_pixel_scale: float,
    bg_mode: str = "sky",
) -> jax.Array:
    """Trace 3rd-person perspective rays against terrain, objects, and 3D player avatar."""
    chunk_size = _choose_chunk_size(num_rays)
    trace_shadows = not (isinstance(shadows, bool) and not shadows)
    shadows_flag = jnp.asarray(shadows, dtype=jnp.bool_)
    t_miss_f = jnp.asarray(T_MISS, dtype=jnp.float32)
    t_min = _PRIMARY_T_MIN

    # Hoist all origin-dependent geometry terms once per frame
    eye = cam_pos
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

    cy = jnp.cos(player_yaw)
    sy = jnp.sin(player_yaw)
    p_fwd_xy = jnp.array([cy, sy], dtype=jnp.float32)
    p_right_xy = jnp.array([sy, -cy], dtype=jnp.float32)

    def _trace_single_ray(rd: jax.Array) -> jax.Array:
        ro = eye
        inv_rd, _ = safe_inv_dir(rd)

        # 1. Terrain boxes
        t_b_raw = _t_slab_from_bounds(
            box_lo_shared, box_hi_shared, inv_rd[None, :], t_min, max_ray_distance
        )
        t_b = jnp.where(scene["box_valid"], t_b_raw, t_miss_f)
        box_idx = jnp.argmin(t_b)
        t_box_best = t_b[box_idx]

        # 2. Ramps
        t_r_raw = _t_convex_5planes_from_s(
            ramp_s_shared, scene["ramp_planes"], rd, t_min, max_ray_distance
        )
        t_r = jnp.where(scene["ramp_valid"], t_r_raw, t_miss_f)
        ramp_idx = jnp.argmin(t_r)
        t_ramp_best = t_r[ramp_idx]

        # 3. Dynamic objects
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
        t_o_raw = jnp.where(
            scene["is_sphere"], t_sph, jnp.where(scene["is_pyramid"], t_pyr, t_obb)
        )
        t_o = jnp.where(scene["obj_valid"], t_o_raw, t_miss_f)
        obj_idx = jnp.argmin(t_o)
        t_obj_best = t_o[obj_idx]

        # 4. 3D Player Avatar capsule
        t_player, n_player, _ = intersect_capsule(
            ro,
            rd,
            player_pos,
            radius=player_radius,
            height=player_height,
            t_min=t_min,
            t_max=max_ray_distance,
        )

        # Combine categories: 0=box, 1=ramp, 2=obj, 3=player
        t_cats = jnp.stack([t_box_best, t_ramp_best, t_obj_best, t_player], axis=0)
        cat = jnp.argmin(t_cats)
        t_best = t_cats[cat]
        hit_any = t_best < max_ray_distance
        hit_pos = ro + t_best * rd

        # Winning normals
        _, n_box_best, _ = intersect_aabb(
            ro, rd, scene["box_pos"][box_idx], scene["box_size"][box_idx],
            t_min=t_min, t_max=max_ray_distance,
        )
        _, n_ramp_best, _ = intersect_convex_5planes(
            ro, rd, scene["ramp_planes"][ramp_idx], scene["ramp_dists"][ramp_idx],
            t_min=t_min, t_max=max_ray_distance,
        )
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
            ro, rd, scene["pyr_planes"][obj_idx], scene["pyr_dists"][obj_idx],
            t_min=t_min, t_max=max_ray_distance,
        )
        n_obj_best = jnp.where(
            scene["is_sphere"][obj_idx],
            n_sph_w,
            jnp.where(scene["is_pyramid"][obj_idx], n_pyr_w, n_obb_w),
        )
        normal = jnp.where(
            cat == 0,
            n_box_best,
            jnp.where(cat == 1, n_ramp_best, jnp.where(cat == 2, n_obj_best, n_player)),
        )

        # Ramp gradient color
        r_delta = hit_pos[:2] - scene["ramp_pos"][ramp_idx, :2]
        r_yaw = scene["ramp_yaw"][ramp_idx]
        r_c = jnp.cos(r_yaw)
        r_s = jnp.sin(r_yaw)
        r_x_loc = r_c * r_delta[0] + r_s * r_delta[1]
        r_hx = jnp.maximum(scene["ramp_size"][ramp_idx, 0], 1e-4)
        u_ramp = jnp.clip(0.5 * (r_x_loc / r_hx + 1.0), 0.0, 1.0)
        ramp_col = (
            scene["ramp_col_low"][ramp_idx] * (1.0 - u_ramp)
            + scene["ramp_col_high"][ramp_idx] * u_ramp
        )

        # Stylized 3D Player Avatar material (ceramic body + cobalt base + dark visor + cyan eye glow)
        p_rel = hit_pos - player_pos
        p_fwd_dot = p_rel[0] * p_fwd_xy[0] + p_rel[1] * p_fwd_xy[1]
        p_right_abs = jnp.abs(p_rel[0] * p_right_xy[0] + p_rel[1] * p_right_xy[1])
        half_h = 0.5 * player_height
        z_norm = p_rel[2] / jnp.maximum(half_h, 1e-4)  # [-1, +1]

        in_visor = (p_fwd_dot > 0.10 * player_radius) & (z_norm > 0.16) & (z_norm < 0.68) & (p_right_abs < 0.88 * player_radius)
        in_eye_glow = (p_fwd_dot > 0.42 * player_radius) & (z_norm > 0.34) & (z_norm < 0.50) & (p_right_abs < 0.68 * player_radius)
        in_base_ring = (z_norm < -0.35) & (z_norm > -0.78)
        in_head_cap = z_norm > 0.78

        body_col = jnp.array([0.93, 0.95, 0.98], dtype=jnp.float32)
        base_col = jnp.array([0.16, 0.42, 0.84], dtype=jnp.float32)
        cap_col = jnp.array([0.84, 0.88, 0.94], dtype=jnp.float32)
        visor_col = jnp.array([0.09, 0.13, 0.22], dtype=jnp.float32)

        player_albedo = jnp.where(
            in_visor,
            visor_col,
            jnp.where(in_base_ring, base_col, jnp.where(in_head_cap, cap_col, body_col)),
        )

        albedo_srgb = jnp.where(
            cat == 0,
            scene["box_albedo"][box_idx],
            jnp.where(cat == 1, ramp_col, jnp.where(cat == 2, scene["obj_albedo"][obj_idx], player_albedo)),
        )
        # Subtle brighter architectural top-cap on non-floor walls so wall edges pop cleanly
        is_wall_top = (cat == 0) & (~scene["box_is_floor"][box_idx]) & (normal[2] > 0.7)
        albedo_srgb = jnp.where(is_wall_top, jnp.minimum(albedo_srgb * 1.28 + 0.06, 1.0), albedo_srgb)

        # Procedural 1.5m tile grid lines on walkable floors & ramps
        grid_eligible = (
            ((cat == 0) & scene["box_is_floor"][box_idx] & (normal[2] > 0.7))
            | ((cat == 1) & (normal[2] > 0.35))
        )
        mx = jnp.mod(hit_pos[0], tile_size)
        my = jnp.mod(hit_pos[1], tile_size)
        d_grid = jnp.minimum(jnp.minimum(mx, tile_size - mx), jnp.minimum(my, tile_size - my))
        cos_v = jnp.maximum(jnp.abs(jnp.sum(normal * (-rd))), 0.15)
        pixel_world = (t_best * persp_pixel_scale) / cos_v
        aa = jnp.maximum(0.010, 0.85 * pixel_world)
        line_mask = 1.0 - jnp.clip((d_grid - 0.016) / aa, 0.0, 1.0)
        fade = jnp.clip(0.045 / jnp.maximum(pixel_world, 1e-4), 0.18, 1.0)
        albedo_srgb = jnp.where(
            grid_eligible,
            albedo_srgb * (1.0 - 0.22 * fade * line_mask),
            albedo_srgb,
        )

        # Subtle ground facing ring right under player feet (helps readability from afar)
        d_p_xy = hit_pos[:2] - player_pos[:2]
        r_p = jnp.sqrt(jnp.sum(d_p_xy * d_p_xy) + 1e-8)
        on_player_floor = grid_eligible & (jnp.abs(hit_pos[2] - (player_pos[2] - half_h)) < 0.35)
        ring_dist = jnp.abs(r_p - (player_radius + 0.16))
        ring_w = jnp.clip(1.0 - ring_dist / 0.05, 0.0, 1.0) * 0.45
        # Small forward pointer chevron on the ring
        dir_dot = (d_p_xy[0] * p_fwd_xy[0] + d_p_xy[1] * p_fwd_xy[1]) / r_p
        in_wedge = (r_p > player_radius + 0.10) & (r_p < player_radius + 0.62) & (dir_dot > 0.88)
        ring_col = jnp.array([0.20, 0.68, 0.98], dtype=jnp.float32)
        floor_cue = jnp.where(on_player_floor, jnp.maximum(ring_w, jnp.where(in_wedge, 0.55, 0.0)), 0.0)
        albedo_srgb = albedo_srgb * (1.0 - floor_cue) + ring_col * floor_cue

        # Direct + hemisphere + fill lighting with hard shadows (including player shadow!)
        ndotl = jnp.maximum(jnp.sum(normal * sun_dir_n), 0.0)
        ndot_fill = jnp.maximum(jnp.sum(normal * fill_dir_n), 0.0)
        if trace_shadows:
            shadow_o = hit_pos + normal * _SHADOW_NORMAL_BIAS
            scene_shadow = _trace_shadow_ray(scene, shadow_o, sun_dir_n, max_ray_distance)
            player_shadow = jnp.where(
                cat != 3,
                intersect_capsule_hit(
                    shadow_o,
                    sun_dir_n,
                    player_pos,
                    radius=player_radius,
                    height=player_height,
                    t_min=0.02,
                    t_max=max_ray_distance,
                ),
                False,
            )
            need_shadow = hit_any & (ndotl > 0.0) & shadows_flag
            vis = jnp.where(need_shadow & (scene_shadow | player_shadow), 0.0, 1.0)
        else:
            vis = jnp.ones_like(ndotl)

        albedo_lin = jnp.power(jnp.clip(albedo_srgb, 0.0, 1.0), 2.2)
        hemi_t = 0.5 * normal[2] + 0.5
        ambient_col = (
            jnp.array([0.24, 0.24, 0.23], dtype=jnp.float32) * (1.0 - hemi_t)
            + jnp.array([0.38, 0.42, 0.48], dtype=jnp.float32) * hemi_t
        )
        sun_col = jnp.array([1.00, 0.98, 0.94], dtype=jnp.float32) * (0.76 * ndotl * vis)
        fill_col = jnp.array([0.78, 0.88, 1.00], dtype=jnp.float32) * (0.20 * ndot_fill)
        lit_lin = albedo_lin * (ambient_col + sun_col + fill_col)
        lit_srgb = jnp.power(jnp.clip(lit_lin, 0.0, 1.0), 1.0 / 2.2)

        # Emissive cyan eye stripe on avatar visor
        eye_col = jnp.array([0.25, 0.90, 1.00], dtype=jnp.float32)
        lit_srgb = jnp.where((cat == 3) & in_eye_glow, eye_col, lit_srgb)

        # Held-object Fresnel rim cue
        is_held = hit_any & (cat == 2) & (held_idx >= 0) & (obj_idx == held_idx)
        fresnel = jnp.power(1.0 - jnp.clip(jnp.sum(normal * (-rd)), 0.0, 1.0), 2.0)
        rim_col = jnp.array([0.35, 0.90, 1.00], dtype=jnp.float32)
        rim_w = 0.48 * fresnel
        lit_srgb = jnp.where(is_held, lit_srgb * (1.0 - rim_w) + rim_col * rim_w, lit_srgb)

        # Clean backdrop on sky/miss
        if bg_mode == "white":
            bg_srgb = jnp.array([1.0, 1.0, 1.0], dtype=jnp.float32)
        elif bg_mode == "dark":
            t_bg = jnp.clip(0.5 * (rd[2] + 0.5), 0.0, 1.0)
            bg_srgb = (
                jnp.array([0.07, 0.09, 0.14], dtype=jnp.float32) * (1.0 - t_bg)
                + jnp.array([0.13, 0.17, 0.25], dtype=jnp.float32) * t_bg
            )
        else:
            t_sky = jnp.power(jnp.clip(rd[2] * 0.8 + 0.35, 0.0, 1.0), 0.85)
            sky_h = jnp.array(SKY_HORIZON_SRGB, dtype=jnp.float32)
            sky_z = jnp.array(SKY_ZENITH_SRGB, dtype=jnp.float32)
            bg_srgb = sky_h * (1.0 - t_sky) + sky_z * t_sky

        return jnp.where(hit_any, lit_srgb, bg_srgb)

    return jax.lax.map(_trace_single_ray, ray_d, batch_size=chunk_size)


def render_third_person(
    topology: WorldTopology,
    obj_pos: jax.Array,
    obj_quat: jax.Array,
    obj_shape: jax.Array,
    obj_color: jax.Array,
    obj_active: jax.Array,
    player_pos: jax.Array,
    player_yaw: float | jax.Array,
    held_obj_idx: int | jax.Array = -1,
    height: int = 480,
    width: int = 480,
    *,
    mode: str = "arena",
    azimuth_deg: float | jax.Array = -132.0,
    elevation_deg: float | jax.Array = 40.0,
    distance: float | None = None,
    fov_y_deg: float = 38.0,
    shadows: bool | jax.Array = True,
    ssaa: int = 1,
    bg_mode: str = "sky",
    perim_mode: str = "cutaway",
    return_camera: bool = False,
    cfg: RenderConfig | None = None,
    env_cfg: EnvConfig | None = None,
) -> jax.Array | tuple[jax.Array, dict[str, object]]:
    """Render an AdA-style elevated 3rd-person perspective view ``uint8 (H, W, 3)``.

    Args:
        mode:
            - ``"arena"``: Auto-framed elevated 3/4 diorama view showing the whole 3D world.
            - ``"follow"``: Elevated fixed-azimuth camera smoothly tracking ``player_pos``.
        azimuth_deg: Camera horizontal angle in degrees (can be varied per frame to orbit).
        elevation_deg: Camera pitch above the horizontal plane in degrees (e.g. ``35..50``).
        distance: Optional camera distance from target (auto-computed if ``None``).
        fov_y_deg: Vertical FOV in degrees (``35..42`` gives a clean architectural look).
        ssaa: Supersampling factor (``1`` = fast, ``2`` = crisp 2x2 anti-aliased blog export).
        bg_mode: ``"sky"`` (light AdA pastel sky) or ``"dark"`` (slate studio backdrop).
    """
    r_cfg = cfg if cfg is not None else RenderConfig()
    e_cfg = env_cfg if env_cfg is not None else EnvConfig()
    ssaa_i = max(1, int(ssaa))
    ren_h = int(height) * ssaa_i
    ren_w = int(width) * ssaa_i

    scene = _prepare_scene(
        topology,
        obj_pos,
        obj_quat,
        obj_shape,
        obj_color,
        obj_active,
        e_cfg.height_step,
    )

    p_pos = jnp.asarray(player_pos, dtype=jnp.float32).reshape((3,))
    p_yaw = jnp.asarray(player_yaw, dtype=jnp.float32).reshape(())
    held_i = jnp.asarray(held_obj_idx, dtype=jnp.int32).reshape(())

    # Compute arena bounds for auto-framing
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
    center_xy = 0.5 * (min_xy + max_xy)
    span_xy = jnp.maximum(max_xy[0] - min_xy[0], max_xy[1] - min_xy[1])

    tan_half_y = math.tan(math.radians(fov_y_deg) * 0.5)
    aspect = float(ren_w) / float(ren_h)
    tan_half_x = tan_half_y * aspect

    if mode == "follow":
        target = jnp.array([p_pos[0], p_pos[1], p_pos[2] + 0.25], dtype=jnp.float32)
        cam_dist = jnp.asarray(9.0 if distance is None else float(distance), dtype=jnp.float32)
    else:
        target = jnp.array([center_xy[0], center_xy[1], 0.8], dtype=jnp.float32)
        # Fit diagonal bounding sphere cleanly inside the perspective frustum
        radius_xy = 0.62 * span_xy
        min_tan = min(tan_half_x, tan_half_y)
        auto_dist = (radius_xy / max(min_tan, 0.15)) * 1.02
        cam_dist = (
            auto_dist
            if distance is None
            else jnp.asarray(float(distance), dtype=jnp.float32)
        )

    az = jnp.asarray(azimuth_deg, dtype=jnp.float32) * (math.pi / 180.0)
    el = jnp.asarray(elevation_deg, dtype=jnp.float32) * (math.pi / 180.0)
    cam_offset = cam_dist * jnp.stack(
        [jnp.cos(el) * jnp.cos(az), jnp.cos(el) * jnp.sin(az), jnp.sin(el)],
        axis=0,
    )
    cam_pos = target + cam_offset

    # Architectural dollhouse cutaway:
    # 1) Lower camera-facing outer perimeter walls to a sleek 0.42m curb (all 4 in follow mode)
    # 2) Cap remaining tall walls to a clean 2.65m architectural height & lift charcoal slate albedo
    #    so the entire 3D maze, ramps, objects, and player avatar remain unobstructed and legible.
    bp = scene["box_pos"]
    bs = scene["box_size"]
    is_tall_wall = scene["box_valid"] & (~scene["box_is_floor"])
    # Detect outer perimeter slabs (long & thin along arena boundary)
    thin_x = (bs[:, 0] < 0.75) & (bs[:, 1] > 0.35 * span_xy)
    thin_y = (bs[:, 1] < 0.75) & (bs[:, 0] > 0.35 * span_xy)
    is_perim = is_tall_wall & (thin_x | thin_y)
    cam_dir_xy = cam_pos[:2] - center_xy
    rel_box_xy = bp[:, :2] - center_xy
    cam_facing_perim = is_perim & (
        (rel_box_xy[:, 0] * cam_dir_xy[0] + rel_box_xy[:, 1] * cam_dir_xy[1]) > 0.0
    )
    if perim_mode == "curb" or mode == "follow":
        cut_to_curb = is_perim
    elif perim_mode == "full":
        cut_to_curb = jnp.zeros_like(is_perim)
    else:
        cut_to_curb = cam_facing_perim

    z_bot = bp[:, 2] - bs[:, 2]
    z_top = bp[:, 2] + bs[:, 2]
    curb_h = 0.58 if perim_mode == "curb" else 0.42
    z_top_new = jnp.where(
        cut_to_curb,
        jnp.minimum(z_top, curb_h),
        jnp.where(is_tall_wall, jnp.minimum(z_top, 2.55), z_top),
    )
    z_top_new = jnp.maximum(z_top_new, z_bot + 0.05)
    new_cz = 0.5 * (z_bot + z_top_new)
    new_hz = 0.5 * (z_top_new - z_bot)
    bp_new = bp.at[:, 2].set(new_cz)
    bs_new = bs.at[:, 2].set(new_hz)
    # Lift near-black charcoal walls to sleek architectural slate so 3D shading reads clearly
    wall_slate = jnp.array([0.28, 0.32, 0.39], dtype=jnp.float32)
    curb_slate = jnp.array([0.40, 0.44, 0.51], dtype=jnp.float32)
    ba_new = jnp.where(
        cut_to_curb[:, None],
        curb_slate[None, :],
        jnp.where(is_tall_wall[:, None], wall_slate[None, :], scene["box_albedo"]),
    )
    scene = {**scene, "box_pos": bp_new, "box_size": bs_new, "box_albedo": ba_new}

    forward = _normalize_vec(target - cam_pos)
    world_up = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)
    right = _normalize_vec(jnp.cross(forward, world_up))
    cam_up = _normalize_vec(jnp.cross(right, forward))

    cols = jnp.arange(ren_w, dtype=jnp.float32)
    rows = jnp.arange(ren_h, dtype=jnp.float32)
    u = (((cols + 0.5) / ren_w) * 2.0 - 1.0) * tan_half_x
    v = (1.0 - ((rows + 0.5) / ren_h) * 2.0) * tan_half_y
    uu, vv = jnp.meshgrid(u, v)

    ray_d_grid = _normalize_vec(
        forward[None, None, :]
        + uu[..., None] * right[None, None, :]
        + vv[..., None] * cam_up[None, None, :]
    )
    num_rays = ren_h * ren_w
    ray_d_flat = ray_d_grid.reshape(num_rays, 3)

    sun_dir_n = _normalize_vec(jnp.array(r_cfg.sun_dir, dtype=jnp.float32))
    fill_dir_n = _normalize_vec(jnp.array(_FILL_DIR, dtype=jnp.float32))
    max_dist = float(max(r_cfg.max_ray_distance, 80.0))

    avatar_scale = 1.25 if mode == "arena" else 1.05
    p_rad_vis = float(e_cfg.player_radius) * avatar_scale
    p_h_vis = float(e_cfg.player_height) * (1.12 if mode == "arena" else 1.0)
    p_pos_vis = p_pos.at[2].add(0.5 * (p_h_vis - float(e_cfg.player_height)))

    img_flat = _render_third_person_rays(
        scene,
        cam_pos,
        ray_d_flat,
        player_pos=p_pos_vis,
        player_yaw=p_yaw,
        player_radius=p_rad_vis,
        player_height=p_h_vis,
        num_rays=num_rays,
        max_ray_distance=max_dist,
        tile_size=float(e_cfg.tile_size),
        sun_dir_n=sun_dir_n,
        fill_dir_n=fill_dir_n,
        shadows=shadows,
        held_idx=held_i,
        persp_pixel_scale=(2.0 * tan_half_y) / ren_h,
        bg_mode=bg_mode,
    )
    img_srgb = img_flat.reshape(ren_h, ren_w, 3)

    # Optional cyan tether beam between avatar visor and held object
    held_safe = jnp.clip(held_i, 0, scene["obj_pos"].shape[0] - 1)
    held_active = (held_i >= 0) & scene["obj_valid"][held_safe]
    visor_world = p_pos + jnp.array(
        [
            jnp.cos(p_yaw) * float(e_cfg.player_radius) * 0.9,
            jnp.sin(p_yaw) * float(e_cfg.player_radius) * 0.9,
            0.22 * float(e_cfg.player_height),
        ],
        dtype=jnp.float32,
    )
    img_srgb = _draw_tether_beam(
        img_srgb,
        visor_world,
        scene["obj_pos"][held_safe],
        cam_pos,
        right,
        cam_up,
        forward,
        tan_half_x,
        tan_half_y,
        ren_h,
        ren_w,
        held_active,
    )

    if ssaa_i > 1:
        img_srgb = img_srgb.reshape(height, ssaa_i, width, ssaa_i, 3).mean(axis=(1, 3))

    img_u8 = jnp.clip(jnp.round(img_srgb * 255.0), 0.0, 255.0).astype(jnp.uint8)
    if return_camera:
        cam_dict = {
            "eye": cam_pos,
            "target": target,
            "forward": forward,
            "right": right,
            "cam_up": cam_up,
            "tan_half_x": float(tan_half_x),
            "tan_half_y": float(tan_half_y),
            "width": int(width),
            "height": int(height),
        }
        return img_u8, cam_dict
    return img_u8


__all__ = ["render_third_person"]
