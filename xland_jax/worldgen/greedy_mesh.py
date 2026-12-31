"""Pure-JAX greedy 2D rectangle terrain mesher and ramp extractor.

Converts a discrete ``(H, W)`` elevation grid, optional interior ``wall_mask``,
and optional ``ramp_grid`` into fixed-budget AABB terrain boxes and ramp wedges
matching the ``WorldTopology`` contract (``+Z`` up, half-extents).

Ramp Geometry & ``ramp_yaw`` Convention (shared across M2 physics, M3 renderer,
and M4 worldgen/rules):
    - ``ramp_yaw`` is the counter-clockwise rotation angle (radians) around
      ``+Z`` pointing in the **uphill direction** from the low side to the high
      side:
        * ``0.0``      -> uphill along ``+X`` (``dc = +1, dr = 0``, ``ramp_grid = 1``)
        * ``pi / 2``   -> uphill along ``+Y`` (``dc = 0, dr = +1``, ``ramp_grid = 2``)
        * ``pi``       -> uphill along ``-X`` (``dc = -1, dr = 0``, ``ramp_grid = 3``)
        * ``-pi / 2``  -> uphill along ``-Y`` (``dc = 0, dr = -1``, ``ramp_grid = 4``)
    - For a single-tile ramp on cell ``(r, c)`` with base height ``h_low``:
        * ``ramp_pos = [(c + 0.5) * T, (r + 0.5) * T, (h_low + 0.5) * H_s]``
          (world-space bounding-box center)
        * ``ramp_size = [0.5 * T, 0.5 * T, 0.5 * H_s]`` (half-extents ``(hx, hy, hz)``)
    - Exact 5-plane convex wedge in the ramp's local frame
      (``x_l in [-hx, hx], y_l in [-hy, hy], z_l in [-hz, hz]``):
        1. Bottom face:        ``z_l >= -hz``
        2. High-end back face: ``x_l <= +hx``
        3. Left side face:     ``y_l >= -hy``
        4. Right side face:    ``y_l <= +hy``
        5. Sloped top plane:   ``hx * z_l - hz * x_l <= 0``
           (outward normal ``(-hz, 0, +hx) / sqrt(hx^2 + hz^2)``).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from xland_jax.config import EnvConfig
from xland_jax.types import WorldTopology

# Height-tinted neutral floor palette (RGB float32 in [0, 1], +Z up):
# h=0 pale blue-gray, h=1 warm cream, h=2 sandy tan, h=3 deep sandstone.
FLOOR_PALETTE: tuple[tuple[float, float, float], ...] = (
    (0.76, 0.80, 0.85),
    (0.86, 0.84, 0.78),
    (0.82, 0.74, 0.62),
    (0.74, 0.63, 0.50),
)
WALL_COLOR_RGB: tuple[float, float, float] = (0.18, 0.19, 0.22)
RAMP_COLOR_RGB: tuple[float, float, float] = (0.65, 0.68, 0.72)

INACTIVE_Z_SENTINEL: float = -100.0


class TerrainMesh(NamedTuple):
    """Fixed-capacity terrain boxes and ramp wedges (all sizes are half-extents)."""

    box_pos: jax.Array      # (max_terrain_boxes, 3) float32
    box_size: jax.Array     # (max_terrain_boxes, 3) float32
    box_color: jax.Array    # (max_terrain_boxes, 3) float32
    box_active: jax.Array   # (max_terrain_boxes,) bool
    ramp_pos: jax.Array     # (max_ramps, 3) float32
    ramp_yaw: jax.Array     # (max_ramps,) float32
    ramp_size: jax.Array    # (max_ramps, 3) float32
    ramp_color: jax.Array   # (max_ramps, 3) float32
    ramp_active: jax.Array  # (max_ramps,) bool


def greedy_mesh_terrain(
    grid_heights: jax.Array,
    wall_mask: jax.Array | None = None,
    ramp_grid: jax.Array | None = None,
    cfg: EnvConfig = EnvConfig(),
) -> TerrainMesh:
    """Greedy-mesh terrain heights, walls, and ramps into fixed-size JAX arrays.

    Emits 5 fixed boxes (1 full-arena base floor slab spanning ``z in [-0.5, 0.0]``
    plus 4 outer perimeter walls just outside ``[0, W*T] x [0, H*T]``), followed
    by up to ``max(0, cfg.max_terrain_boxes - 5)`` greedy 2D rectangles extracted
    over stacked layers:
      - Layer ``0``: interior walls (``wall_mask``) spanning
        ``z in [0.0, max(cfg.wall_height, cfg.max_height_level * cfg.height_step + 0.5)]``.
      - Layers ``L = 1 .. cfg.max_height_level``: threshold slices
        ``(grid_heights >= L) & (~wall_mask)`` spanning
        ``z in [(L - 1) * height_step, L * height_step]``.

    Threshold-slice stacking avoids donut holes around nested plateaus while
    maintaining exact volume equivalence above ``z = 0`` and zero 3D box-box
    interior overlap.

    Args:
        grid_heights: ``(H, W) int32`` height levels in ``[0, cfg.max_height_level]``.
        wall_mask: Optional ``(H, W) bool`` interior wall mask (default: all False).
        ramp_grid: Optional ``(H, W) int32`` ramp direction grid
            (``0=none, 1=+X, 2=+Y, 3=-X, 4=-Y``; default: all 0).
        cfg: Frozen ``EnvConfig`` providing capacities and metric scales.

    Returns:
        ``TerrainMesh`` NamedTuple matching ``WorldTopology`` box/ramp fields.
    """
    heights = jnp.asarray(grid_heights, dtype=jnp.int32)
    h_cells, w_cells = heights.shape
    t_size = float(cfg.tile_size)
    h_step = float(cfg.height_step)
    max_h = int(cfg.max_height_level)
    arena_w = float(w_cells) * t_size
    arena_h = float(h_cells) * t_size

    if wall_mask is None:
        w_mask = jnp.zeros((h_cells, w_cells), dtype=jnp.bool_)
    else:
        w_mask = jnp.asarray(wall_mask, dtype=jnp.bool_)

    if ramp_grid is None:
        r_grid = jnp.zeros((h_cells, w_cells), dtype=jnp.int32)
    else:
        r_grid = jnp.asarray(ramp_grid, dtype=jnp.int32)
    r_grid = jnp.where(w_mask, jnp.int32(0), r_grid)

    floor_colors = jnp.asarray(FLOOR_PALETTE, dtype=jnp.float32)
    wall_color = jnp.asarray(WALL_COLOR_RGB, dtype=jnp.float32)
    ramp_color = jnp.asarray(RAMP_COLOR_RGB, dtype=jnp.float32)

    # -------------------------------------------------------------------------
    # Fixed 5 boxes: 1 base floor slab + 4 outer perimeter walls
    # -------------------------------------------------------------------------
    # Base floor slab: z in [-0.5, 0.0], zero 3D overlap with z >= 0 layers.
    base_pos = jnp.array([0.5 * arena_w, 0.5 * arena_h, -0.25], dtype=jnp.float32)
    base_size = jnp.array([0.5 * arena_w, 0.5 * arena_h, 0.25], dtype=jnp.float32)
    base_col = floor_colors[0]

    # Outer perimeter walls just outside [0, arena_w] x [0, arena_h].
    # Thickness t = 0.5 * tile_size; z in [-0.5, max_height_level * height_step + wall_height].
    wall_t = 0.5 * t_size
    outer_z_min = -0.5
    outer_z_max = float(max_h) * h_step + float(cfg.wall_height)
    outer_cz = 0.5 * (outer_z_min + outer_z_max)
    outer_hz = 0.5 * (outer_z_max - outer_z_min)

    west_pos = jnp.array([-0.5 * wall_t, 0.5 * arena_h, outer_cz], dtype=jnp.float32)
    west_size = jnp.array([0.5 * wall_t, 0.5 * arena_h + wall_t, outer_hz], dtype=jnp.float32)

    east_pos = jnp.array([arena_w + 0.5 * wall_t, 0.5 * arena_h, outer_cz], dtype=jnp.float32)
    east_size = jnp.array([0.5 * wall_t, 0.5 * arena_h + wall_t, outer_hz], dtype=jnp.float32)

    south_pos = jnp.array([0.5 * arena_w, -0.5 * wall_t, outer_cz], dtype=jnp.float32)
    south_size = jnp.array([0.5 * arena_w, 0.5 * wall_t, outer_hz], dtype=jnp.float32)

    north_pos = jnp.array([0.5 * arena_w, arena_h + 0.5 * wall_t, outer_cz], dtype=jnp.float32)
    north_size = jnp.array([0.5 * arena_w, 0.5 * wall_t, outer_hz], dtype=jnp.float32)

    fixed_pos = jnp.stack([base_pos, west_pos, east_pos, south_pos, north_pos], axis=0)
    fixed_size = jnp.stack([base_size, west_size, east_size, south_size, north_size], axis=0)
    fixed_color = jnp.stack([base_col, wall_color, wall_color, wall_color, wall_color], axis=0)
    fixed_active = jnp.ones((5,), dtype=jnp.bool_)

    # -------------------------------------------------------------------------
    # Stacked binary layers for greedy 2D rectangle extraction
    # -------------------------------------------------------------------------
    # Layer 0: interior wall_mask; z_top strictly > max_height_level * height_step.
    interior_wall_z_top = max(float(cfg.wall_height), float(max_h) * h_step + 0.5)
    layers_list = [w_mask]
    layer_z_bounds = [(0.0, interior_wall_z_top)]
    layer_colors_list = [wall_color]

    for lvl in range(1, max_h + 1):
        layers_list.append((heights >= lvl) & (~w_mask))
        layer_z_bounds.append((float(lvl - 1) * h_step, float(lvl) * h_step))
        c_idx = min(lvl, len(FLOOR_PALETTE) - 1)
        layer_colors_list.append(floor_colors[c_idx])

    init_masks = jnp.stack(layers_list, axis=0)  # (L, H, W)
    z_bounds_arr = jnp.asarray(layer_z_bounds, dtype=jnp.float32)  # (L, 2)
    layer_cols_arr = jnp.stack(layer_colors_list, axis=0)  # (L, 3)

    row_indices = jnp.arange(h_cells, dtype=jnp.int32)
    col_indices = jnp.arange(w_cells, dtype=jnp.int32)

    inactive_pos = jnp.array([0.0, 0.0, INACTIVE_Z_SENTINEL], dtype=jnp.float32)
    zero_vec3 = jnp.zeros((3,), dtype=jnp.float32)

    def _extract_one_box(masks: jax.Array, _unused: None):
        layer_has = jnp.any(masks, axis=(1, 2))
        has_any = jnp.any(layer_has)
        l_idx = jnp.argmax(layer_has)
        m = masks[l_idx]

        flat_idx = jnp.argmax(m.reshape(-1))
        r = flat_idx // w_cells
        c = flat_idx % w_cells

        ge_c = col_indices >= c
        ge_r = row_indices >= r

        # Option A: width-first maximal rectangle anchored at (r, c)
        col_w_mask = jnp.cumprod(jnp.where(ge_c, m[r], True)).astype(jnp.bool_) & ge_c
        rows_all_cols_ok = jnp.all(jnp.where(col_w_mask[None, :], m, True), axis=1)
        row_w_mask = jnp.cumprod(jnp.where(ge_r, rows_all_cols_ok, True)).astype(jnp.bool_) & ge_r
        area_w = jnp.sum(row_w_mask) * jnp.sum(col_w_mask)

        # Option B: height-first maximal rectangle anchored at (r, c)
        row_h_mask = jnp.cumprod(jnp.where(ge_r, m[:, c], True)).astype(jnp.bool_) & ge_r
        cols_all_rows_ok = jnp.all(jnp.where(row_h_mask[:, None], m, True), axis=0)
        col_h_mask = jnp.cumprod(jnp.where(ge_c, cols_all_rows_ok, True)).astype(jnp.bool_) & ge_c
        area_h = jnp.sum(row_h_mask) * jnp.sum(col_h_mask)

        use_w = area_w >= area_h
        row_mask = jnp.where(use_w, row_w_mask, row_h_mask)
        col_mask = jnp.where(use_w, col_w_mask, col_h_mask)

        h_rect = jnp.sum(row_mask).astype(jnp.float32)
        w_rect = jnp.sum(col_mask).astype(jnp.float32)

        r0 = r.astype(jnp.float32)
        c0 = c.astype(jnp.float32)
        r1 = r0 + h_rect
        c1 = c0 + w_rect

        z0 = z_bounds_arr[l_idx, 0]
        z1 = z_bounds_arr[l_idx, 1]

        valid_pos = jnp.array(
            [0.5 * (c0 + c1) * t_size, 0.5 * (r0 + r1) * t_size, 0.5 * (z0 + z1)],
            dtype=jnp.float32,
        )
        valid_size = jnp.array(
            [0.5 * w_rect * t_size, 0.5 * h_rect * t_size, 0.5 * (z1 - z0)],
            dtype=jnp.float32,
        )
        valid_color = layer_cols_arr[l_idx]

        pos = jnp.where(has_any, valid_pos, inactive_pos)
        size = jnp.where(has_any, valid_size, zero_vec3)
        color = jnp.where(has_any, valid_color, zero_vec3)

        rect_mask = row_mask[:, None] & col_mask[None, :]
        new_m = jnp.where(has_any, m & (~rect_mask), m)
        new_masks = masks.at[l_idx].set(new_m)
        return new_masks, (pos, size, color, has_any)

    max_boxes = int(cfg.max_terrain_boxes)
    b_rem = max(0, max_boxes - 5)

    if b_rem > 0:
        _, (rem_pos, rem_size, rem_color, rem_active) = jax.lax.scan(
            _extract_one_box,
            init_masks,
            xs=None,
            length=b_rem,
        )
        box_pos = jnp.concatenate([fixed_pos, rem_pos], axis=0)
        box_size = jnp.concatenate([fixed_size, rem_size], axis=0)
        box_color = jnp.concatenate([fixed_color, rem_color], axis=0)
        box_active = jnp.concatenate([fixed_active, rem_active], axis=0)
    else:
        box_pos = fixed_pos[:max_boxes]
        box_size = fixed_size[:max_boxes]
        box_color = fixed_color[:max_boxes]
        box_active = fixed_active[:max_boxes]

    # -------------------------------------------------------------------------
    # Extract up to cfg.max_ramps single-tile ramp wedges
    # -------------------------------------------------------------------------
    yaw_lut = jnp.array(
        [0.0, 0.0, 0.5 * jnp.pi, jnp.pi, -0.5 * jnp.pi],
        dtype=jnp.float32,
    )

    def _extract_one_ramp(rg: jax.Array, _unused: None):
        has_ramp = jnp.any(rg > 0)
        flat_idx = jnp.argmax((rg > 0).reshape(-1))
        r = flat_idx // w_cells
        c = flat_idx % w_cells
        d = jnp.clip(rg[r, c], 0, 4)

        h_low = heights[r, c].astype(jnp.float32)
        valid_r_pos = jnp.array(
            [
                (c.astype(jnp.float32) + 0.5) * t_size,
                (r.astype(jnp.float32) + 0.5) * t_size,
                (h_low + 0.5) * h_step,
            ],
            dtype=jnp.float32,
        )
        valid_r_size = jnp.array(
            [0.5 * t_size, 0.5 * t_size, 0.5 * h_step],
            dtype=jnp.float32,
        )
        valid_r_yaw = yaw_lut[d]

        r_pos = jnp.where(has_ramp, valid_r_pos, inactive_pos)
        r_yaw = jnp.where(has_ramp, valid_r_yaw, jnp.float32(0.0))
        r_size = jnp.where(has_ramp, valid_r_size, zero_vec3)
        r_color = jnp.where(has_ramp, ramp_color, zero_vec3)

        new_rg = jnp.where(has_ramp, rg.at[r, c].set(jnp.int32(0)), rg)
        return new_rg, (r_pos, r_yaw, r_size, r_color, has_ramp)

    _, (ramp_pos, ramp_yaw, ramp_size, ramp_color_out, ramp_active) = jax.lax.scan(
        _extract_one_ramp,
        r_grid,
        xs=None,
        length=int(cfg.max_ramps),
    )

    return TerrainMesh(
        box_pos=box_pos,
        box_size=box_size,
        box_color=box_color,
        box_active=box_active,
        ramp_pos=ramp_pos,
        ramp_yaw=ramp_yaw,
        ramp_size=ramp_size,
        ramp_color=ramp_color_out,
        ramp_active=ramp_active,
    )


def extract_wall_mask(
    topology: WorldTopology,
    cfg: EnvConfig = EnvConfig(),
) -> jax.Array:
    """Reconstruct ``(H, W) bool`` interior wall cell mask from ``WorldTopology``."""
    heights = topology.grid_heights
    h_cells, w_cells = cfg.grid_size
    t_size = float(cfg.tile_size)
    h_step = float(cfg.height_step)

    rr, cc = jnp.meshgrid(
        jnp.arange(h_cells, dtype=jnp.float32),
        jnp.arange(w_cells, dtype=jnp.float32),
        indexing="ij",
    )
    cell_x = (cc + 0.5) * t_size  # (H, W)
    cell_y = (rr + 0.5) * t_size  # (H, W)
    cell_z = heights.astype(jnp.float32) * h_step  # (H, W)

    b_min = topology.box_pos - topology.box_size  # (B, 3)
    b_max = topology.box_pos + topology.box_size  # (B, 3)
    eps = 1e-3

    in_xy = (
        (cell_x[..., None] > b_min[None, None, :, 0] + eps)
        & (cell_x[..., None] < b_max[None, None, :, 0] - eps)
        & (cell_y[..., None] > b_min[None, None, :, 1] + eps)
        & (cell_y[..., None] < b_max[None, None, :, 1] - eps)
    )
    blocks_z = (
        (b_max[None, None, :, 2] > cell_z[..., None] + 0.1)
        & (b_min[None, None, :, 2] < cell_z[..., None] + float(cfg.player_height))
    )
    box_blocks = topology.box_active[None, None, :] & in_xy & blocks_z
    invalid_h = (heights < 0) | (heights > int(cfg.max_height_level))
    return jnp.any(box_blocks, axis=-1) | invalid_h


def extract_ramp_grid(
    topology: WorldTopology,
    cfg: EnvConfig = EnvConfig(),
) -> jax.Array:
    """Reconstruct ``(H, W) int32`` ramp direction grid from ``WorldTopology``.

    Values match ``greedy_mesh_terrain``: ``0=none, 1=+X, 2=+Y, 3=-X, 4=-Y``.
    """
    h_cells, w_cells = cfg.grid_size
    t_size = float(cfg.tile_size)
    arena_w = float(w_cells) * t_size
    arena_h = float(h_cells) * t_size

    r_pos = topology.ramp_pos
    r_yaw = topology.ramp_yaw
    r_act = topology.ramp_active

    in_arena = (
        r_act
        & (r_pos[:, 0] >= 0.0)
        & (r_pos[:, 0] < arena_w)
        & (r_pos[:, 1] >= 0.0)
        & (r_pos[:, 1] < arena_h)
    )
    cols = jnp.clip(jnp.floor(r_pos[:, 0] / t_size).astype(jnp.int32), 0, w_cells - 1)
    rows = jnp.clip(jnp.floor(r_pos[:, 1] / t_size).astype(jnp.int32), 0, h_cells - 1)

    ux = jnp.cos(r_yaw)
    uy = jnp.sin(r_yaw)
    dir_code = jnp.where(
        jnp.abs(ux) >= jnp.abs(uy),
        jnp.where(ux >= 0.0, jnp.int32(1), jnp.int32(3)),
        jnp.where(uy >= 0.0, jnp.int32(2), jnp.int32(4)),
    )
    dir_code = jnp.where(in_arena, dir_code, jnp.int32(0))

    rr, cc = jnp.meshgrid(
        jnp.arange(h_cells, dtype=jnp.int32),
        jnp.arange(w_cells, dtype=jnp.int32),
        indexing="ij",
    )
    match_cell = (rr[..., None] == rows[None, None, :]) & (cc[..., None] == cols[None, None, :])
    return jnp.max(jnp.where(match_cell, dir_code[None, None, :], jnp.int32(0)), axis=-1)


__all__ = [
    "FLOOR_PALETTE",
    "INACTIVE_Z_SENTINEL",
    "RAMP_COLOR_RGB",
    "TerrainMesh",
    "WALL_COLOR_RGB",
    "extract_ramp_grid",
    "extract_wall_mask",
    "greedy_mesh_terrain",
]
