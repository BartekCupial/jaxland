"""Pure-JAX directed BFS reachability and grid/world coordinate helpers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from xland_jax.config import EnvConfig
from xland_jax.types import WorldTopology
from xland_jax.worldgen.greedy_mesh import extract_wall_mask


def cell_to_world_pos(
    cell: jax.Array | tuple[int, int],
    grid_heights: WorldTopology | jax.Array | int | float | None = None,
    cfg: EnvConfig = EnvConfig(),
    z_offset: float | jax.Array = 0.0,
) -> jax.Array:
    """Map integer grid cell ``(r, c)`` (or batch ``(..., 2)``) to world ``[x, y, z]``.

    Args:
        cell: ``(..., 2)`` integer cell coordinates ``(r, c)`` where ``r`` indexes
            ``+Y`` and ``c`` indexes ``+X``.
        grid_heights: Optional ``WorldTopology``, ``(H, W)`` height-level grid,
            scalar height level, or ``None`` (defaults to level ``0``).
        cfg: Frozen ``EnvConfig``.
        z_offset: Vertical offset added on top of ``h * cfg.height_step`` (e.g.,
            ``0.5 * cfg.player_height`` for player capsule center).

    Returns:
        ``float32 (..., 3)`` world coordinates ``[x, y, z]``.
    """
    cell_arr = jnp.asarray(cell, dtype=jnp.int32)
    r = cell_arr[..., 0]
    c = cell_arr[..., 1]
    h_cells, w_cells = cfg.grid_size

    if grid_heights is None:
        h = jnp.zeros_like(r, dtype=jnp.float32)
    elif isinstance(grid_heights, WorldTopology):
        gh = grid_heights.grid_heights
        r_clip = jnp.clip(r, 0, h_cells - 1)
        c_clip = jnp.clip(c, 0, w_cells - 1)
        h = gh[r_clip, c_clip].astype(jnp.float32)
    else:
        gh = jnp.asarray(grid_heights)
        if gh.ndim >= 2:
            r_clip = jnp.clip(r, 0, gh.shape[0] - 1)
            c_clip = jnp.clip(c, 0, gh.shape[1] - 1)
            h = gh[r_clip, c_clip].astype(jnp.float32)
        else:
            h = gh.astype(jnp.float32)

    t_size = float(cfg.tile_size)
    h_step = float(cfg.height_step)
    x = (c.astype(jnp.float32) + 0.5) * t_size
    y = (r.astype(jnp.float32) + 0.5) * t_size
    z = h * h_step + jnp.asarray(z_offset, dtype=jnp.float32)
    return jnp.stack([x, y, z], axis=-1)


def world_pos_to_cell(
    pos: jax.Array,
    cfg: EnvConfig = EnvConfig(),
) -> jax.Array:
    """Map world position ``[x, y[, z]]`` (or batch ``(..., 2|3)``) to ``int32 (..., 2)`` ``[r, c]``."""
    pos_arr = jnp.asarray(pos, dtype=jnp.float32)
    h_cells, w_cells = cfg.grid_size
    t_size = float(cfg.tile_size)
    c = jnp.clip(jnp.floor(pos_arr[..., 0] / t_size).astype(jnp.int32), 0, w_cells - 1)
    r = jnp.clip(jnp.floor(pos_arr[..., 1] / t_size).astype(jnp.int32), 0, h_cells - 1)
    return jnp.stack([r, c], axis=-1)


def _compute_edge_walls(
    heights: jax.Array,
    topology: WorldTopology,
    cfg: EnvConfig,
    dr: int,
    dc: int,
) -> jax.Array:
    """Detect thin box obstacles sitting strictly on the edge midpoint between neighbor cells."""
    h_cells, w_cells = cfg.grid_size
    t_size = float(cfg.tile_size)
    h_step = float(cfg.height_step)

    rr, cc = jnp.meshgrid(
        jnp.arange(h_cells, dtype=jnp.int32),
        jnp.arange(w_cells, dtype=jnp.int32),
        indexing="ij",
    )
    nb_r = rr + dr
    nb_c = cc + dc
    valid_nb = (nb_r >= 0) & (nb_r < h_cells) & (nb_c >= 0) & (nb_c < w_cells)
    nb_r_safe = jnp.clip(nb_r, 0, h_cells - 1)
    nb_c_safe = jnp.clip(nb_c, 0, w_cells - 1)

    src_x = (cc.astype(jnp.float32) + 0.5) * t_size
    src_y = (rr.astype(jnp.float32) + 0.5) * t_size
    dst_x = (nb_c_safe.astype(jnp.float32) + 0.5) * t_size
    dst_y = (nb_r_safe.astype(jnp.float32) + 0.5) * t_size

    mid_x = 0.5 * (src_x + dst_x)
    mid_y = 0.5 * (src_y + dst_y)
    max_floor_z = jnp.maximum(heights, heights[nb_r_safe, nb_c_safe]).astype(jnp.float32) * h_step

    b_min = topology.box_pos - topology.box_size
    b_max = topology.box_pos + topology.box_size
    eps = 1e-3

    in_xy = (
        (mid_x[..., None] > b_min[None, None, :, 0] + eps)
        & (mid_x[..., None] < b_max[None, None, :, 0] - eps)
        & (mid_y[..., None] > b_min[None, None, :, 1] + eps)
        & (mid_y[..., None] < b_max[None, None, :, 1] - eps)
    )
    blocks_z = (
        (b_max[None, None, :, 2] > max_floor_z[..., None] + 0.1)
        & (b_min[None, None, :, 2] < max_floor_z[..., None] + float(cfg.player_height))
    )
    return valid_nb & jnp.any(topology.box_active[None, None, :] & in_xy & blocks_z, axis=-1)


def _compute_ramp_edge_ok_from_topology(
    heights: jax.Array,
    topology: WorldTopology,
    cfg: EnvConfig,
    dr: int,
    dc: int,
) -> jax.Array:
    """Detect bidirectional Δh = ±1 ramp traversal along (dr, dc) from WorldTopology."""
    h_cells, w_cells = cfg.grid_size
    t_size = float(cfg.tile_size)
    h_step = float(cfg.height_step)
    eps = 1e-3

    rr, cc = jnp.meshgrid(
        jnp.arange(h_cells, dtype=jnp.int32),
        jnp.arange(w_cells, dtype=jnp.int32),
        indexing="ij",
    )
    nb_r = rr + dr
    nb_c = cc + dc
    valid_nb = (nb_r >= 0) & (nb_r < h_cells) & (nb_c >= 0) & (nb_c < w_cells)
    nb_r_safe = jnp.clip(nb_r, 0, h_cells - 1)
    nb_c_safe = jnp.clip(nb_c, 0, w_cells - 1)

    h_src = heights
    h_dst = heights[nb_r_safe, nb_c_safe]
    is_up = valid_nb & (h_dst == h_src + 1)
    is_down = valid_nb & (h_src == h_dst + 1)
    is_step1 = is_up | is_down

    src_x = (cc.astype(jnp.float32) + 0.5) * t_size
    src_y = (rr.astype(jnp.float32) + 0.5) * t_size
    dst_x = (nb_c_safe.astype(jnp.float32) + 0.5) * t_size
    dst_y = (nb_r_safe.astype(jnp.float32) + 0.5) * t_size

    low_x = jnp.where(is_up, src_x, dst_x)
    low_y = jnp.where(is_up, src_y, dst_y)
    high_x = jnp.where(is_up, dst_x, src_x)
    high_y = jnp.where(is_up, dst_y, src_y)
    mid_x = 0.5 * (low_x + high_x)
    mid_y = 0.5 * (low_y + high_y)
    h_low_edge = jnp.where(is_up, h_src, h_dst)

    dir_x = (high_x - low_x) / t_size
    dir_y = (high_y - low_y) / t_size

    # Ramp properties: shape (R,)
    rx = topology.ramp_pos[:, 0]
    ry = topology.ramp_pos[:, 1]
    rz = topology.ramp_pos[:, 2]
    hx = topology.ramp_size[:, 0]
    hy = topology.ramp_size[:, 1]
    hz = topology.ramp_size[:, 2]
    yaw = topology.ramp_yaw

    h_ramp_low = jnp.round((rz - hz) / h_step).astype(jnp.int32)
    h_ramp_high = jnp.round((rz + hz) / h_step).astype(jnp.int32)
    valid_ramp = (
        topology.ramp_active
        & (hx > eps)
        & (hy > eps)
        & (hz > eps)
        & (h_ramp_high == h_ramp_low + 1)
    )

    ux = jnp.cos(yaw)
    uy = jnp.sin(yaw)
    vx = -uy
    vy = ux

    # Broadcast shapes: edges (H, W, 1), ramps (1, 1, R)
    aligned = (dir_x[..., None] * ux[None, None, :] + dir_y[..., None] * uy[None, None, :]) > 0.7
    h_match = h_low_edge[..., None] == h_ramp_low[None, None, :]

    d_low_x = low_x[..., None] - rx[None, None, :]
    d_low_y = low_y[..., None] - ry[None, None, :]
    d_high_x = high_x[..., None] - rx[None, None, :]
    d_high_y = high_y[..., None] - ry[None, None, :]
    d_mid_x = mid_x[..., None] - rx[None, None, :]
    d_mid_y = mid_y[..., None] - ry[None, None, :]

    lx_low = d_low_x * ux[None, None, :] + d_low_y * uy[None, None, :]
    lx_high = d_high_x * ux[None, None, :] + d_high_y * uy[None, None, :]
    lx_mid = d_mid_x * ux[None, None, :] + d_mid_y * uy[None, None, :]
    ly_mid = d_mid_x * vx[None, None, :] + d_mid_y * vy[None, None, :]

    hx_b = hx[None, None, :]
    hy_b = hy[None, None, :]

    lateral_ok = jnp.abs(ly_mid) < (hy_b - eps)
    # Supports 1-tile ramp on low cell, 1-tile ramp on high cell, or boundary-centered ramp.
    on_low_cell = (jnp.abs(lx_low) < (hx_b - eps)) & (lx_mid > 0.0) & (lx_mid <= hx_b + 0.25 * t_size)
    on_high_cell = (jnp.abs(lx_high) < (hx_b - eps)) & (lx_mid < 0.0) & (lx_mid >= -(hx_b + 0.25 * t_size))
    on_boundary = (
        (jnp.abs(lx_mid) < (hx_b - eps))
        & (jnp.abs(lx_low) <= hx_b + 0.1)
        & (jnp.abs(lx_high) <= hx_b + 0.1)
    )
    longitudinal_ok = on_low_cell | on_high_cell | on_boundary

    matches = (
        valid_ramp[None, None, :]
        & is_step1[..., None]
        & h_match
        & aligned
        & lateral_ok
        & longitudinal_ok
    )
    return jnp.any(matches, axis=-1)


def _compute_ramp_edge_ok_from_grid(
    heights: jax.Array,
    ramp_grid: jax.Array,
    cfg: EnvConfig,
    dr: int,
    dc: int,
) -> jax.Array:
    """Detect bidirectional Δh = ±1 ramp traversal along (dr, dc) from a ramp_grid array."""
    h_cells, w_cells = cfg.grid_size
    rr, cc = jnp.meshgrid(
        jnp.arange(h_cells, dtype=jnp.int32),
        jnp.arange(w_cells, dtype=jnp.int32),
        indexing="ij",
    )
    nb_r = rr + dr
    nb_c = cc + dc
    valid_nb = (nb_r >= 0) & (nb_r < h_cells) & (nb_c >= 0) & (nb_c < w_cells)
    nb_r_safe = jnp.clip(nb_r, 0, h_cells - 1)
    nb_c_safe = jnp.clip(nb_c, 0, w_cells - 1)

    # Direction codes: 1=+X (dr=0, dc=+1), 2=+Y (dr=+1, dc=0), 3=-X (0, -1), 4=-Y (-1, 0)
    if (dr, dc) == (0, 1):
        fwd_code, rev_code = 1, 3
    elif (dr, dc) == (1, 0):
        fwd_code, rev_code = 2, 4
    elif (dr, dc) == (0, -1):
        fwd_code, rev_code = 3, 1
    else:  # (-1, 0)
        fwd_code, rev_code = 4, 2

    h_src = heights
    h_dst = heights[nb_r_safe, nb_c_safe]
    r_src = ramp_grid
    r_dst = ramp_grid[nb_r_safe, nb_c_safe]

    up_ok = (h_dst == h_src + 1) & (r_src == fwd_code)
    down_ok = (h_src == h_dst + 1) & (r_dst == rev_code)
    return valid_nb & (up_ok | down_ok)


def _compute_directed_edges(
    topology_or_heights: WorldTopology | jax.Array,
    ramp_grid: jax.Array | None,
    wall_mask: jax.Array | None,
    cfg: EnvConfig,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return ``(go_N, go_S, go_W, go_E, cell_blocked)`` boolean ``(H, W)`` masks."""
    h_cells, w_cells = cfg.grid_size
    dirs = ((-1, 0), (1, 0), (0, -1), (0, 1))  # N (-Y), S (+Y), W (-X), E (+X)

    if isinstance(topology_or_heights, WorldTopology):
        topo = topology_or_heights
        heights = topo.grid_heights
        cell_blocked = extract_wall_mask(topo, cfg=cfg)
        if wall_mask is not None:
            cell_blocked = cell_blocked | jnp.asarray(wall_mask, dtype=jnp.bool_)
        has_topo = True
    else:
        heights = jnp.asarray(topology_or_heights, dtype=jnp.int32)
        cell_blocked = (heights < 0) | (heights > int(cfg.max_height_level))
        if wall_mask is not None:
            cell_blocked = cell_blocked | jnp.asarray(wall_mask, dtype=jnp.bool_)
        topo = None
        has_topo = False

    if ramp_grid is not None:
        rg_arr = jnp.asarray(ramp_grid, dtype=jnp.int32)
    else:
        rg_arr = jnp.zeros((h_cells, w_cells), dtype=jnp.int32)

    rr, cc = jnp.meshgrid(
        jnp.arange(h_cells, dtype=jnp.int32),
        jnp.arange(w_cells, dtype=jnp.int32),
        indexing="ij",
    )

    go_list = []
    for dr, dc in dirs:
        nb_r = rr + dr
        nb_c = cc + dc
        valid_nb = (nb_r >= 0) & (nb_r < h_cells) & (nb_c >= 0) & (nb_c < w_cells)
        nb_r_safe = jnp.clip(nb_r, 0, h_cells - 1)
        nb_c_safe = jnp.clip(nb_c, 0, w_cells - 1)

        h_src = heights
        h_dst = heights[nb_r_safe, nb_c_safe]
        dst_blocked = cell_blocked[nb_r_safe, nb_c_safe]

        if has_topo:
            assert topo is not None
            edge_wall = _compute_edge_walls(heights, topo, cfg, dr, dc)
            ramp_ok = _compute_ramp_edge_ok_from_topology(heights, topo, cfg, dr, dc)
            if ramp_grid is not None:
                ramp_ok = ramp_ok | _compute_ramp_edge_ok_from_grid(heights, rg_arr, cfg, dr, dc)
        else:
            edge_wall = jnp.zeros((h_cells, w_cells), dtype=jnp.bool_)
            ramp_ok = _compute_ramp_edge_ok_from_grid(heights, rg_arr, cfg, dr, dc)

        can_step = (h_src == h_dst) | (h_src > h_dst) | ramp_ok
        go_d = valid_nb & (~cell_blocked) & (~dst_blocked) & (~edge_wall) & can_step
        go_list.append(go_d)

    return go_list[0], go_list[1], go_list[2], go_list[3], cell_blocked


def _is_int_scalar(v: object) -> bool:
    """Return True if ``v`` is a non-boolean Python, NumPy, or 0-D JAX integer scalar."""
    if isinstance(v, (bool, np.bool_)):
        return False
    if isinstance(v, (int, np.integer)):
        return True
    if isinstance(v, (jax.Array, np.ndarray)):
        return v.ndim == 0 and bool(jnp.issubdtype(v.dtype, jnp.integer))
    return False


def _parse_start_cell(
    start_cell_or_pos: jax.Array | tuple[int, int] | list[int] | tuple[float, ...] | None,
    topology_or_heights: WorldTopology | jax.Array,
    cfg: EnvConfig,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Parse start cell or world position into ``(r, c, in_bounds)``."""
    h_cells, w_cells = cfg.grid_size
    t_size = float(cfg.tile_size)

    if start_cell_or_pos is None:
        if isinstance(topology_or_heights, WorldTopology):
            pos = topology_or_heights.spawn_pos
            x, y = pos[0], pos[1]
            in_bounds = (x >= 0.0) & (x < float(w_cells) * t_size) & (y >= 0.0) & (y < float(h_cells) * t_size)
            c = jnp.clip(jnp.floor(x / t_size).astype(jnp.int32), 0, w_cells - 1)
            r = jnp.clip(jnp.floor(y / t_size).astype(jnp.int32), 0, h_cells - 1)
            return r, c, in_bounds
        raise ValueError("start_cell_or_pos cannot be None when passing raw grid_heights.")

    if isinstance(start_cell_or_pos, (tuple, list)):
        if len(start_cell_or_pos) == 2 and all(_is_int_scalar(v) for v in start_cell_or_pos):
            arr = jnp.asarray(start_cell_or_pos, dtype=jnp.int32)
        else:
            arr = jnp.asarray(start_cell_or_pos, dtype=jnp.float32)
    else:
        arr = jnp.asarray(start_cell_or_pos)

    if jnp.issubdtype(arr.dtype, jnp.integer):
        r = arr[0].astype(jnp.int32)
        c = arr[1].astype(jnp.int32)
        in_bounds = (r >= 0) & (r < h_cells) & (c >= 0) & (c < w_cells)
        return jnp.clip(r, 0, h_cells - 1), jnp.clip(c, 0, w_cells - 1), in_bounds

    x = arr[0].astype(jnp.float32)
    y = arr[1].astype(jnp.float32)
    in_bounds = (x >= 0.0) & (x < float(w_cells) * t_size) & (y >= 0.0) & (y < float(h_cells) * t_size)
    c = jnp.clip(jnp.floor(x / t_size).astype(jnp.int32), 0, w_cells - 1)
    r = jnp.clip(jnp.floor(y / t_size).astype(jnp.int32), 0, h_cells - 1)
    return r, c, in_bounds


def _bfs_expand_step(
    visited: jax.Array,
    go_N: jax.Array,
    go_S: jax.Array,
    go_W: jax.Array,
    go_E: jax.Array,
) -> jax.Array:
    """Propagate reachability frontier 1 grid step along 4 directed edge masks."""
    # visited has shape (..., H, W); go_* have shape (..., H, W)
    # Moving N (dr = -1) from r+1 to r:
    from_S = jnp.pad(visited[..., 1:, :] & go_N[..., 1:, :], ((0, 0),) * (visited.ndim - 2) + ((0, 1), (0, 0)))
    # Moving S (dr = +1) from r-1 to r:
    from_N = jnp.pad(visited[..., :-1, :] & go_S[..., :-1, :], ((0, 0),) * (visited.ndim - 2) + ((1, 0), (0, 0)))
    # Moving W (dc = -1) from c+1 to c:
    from_E = jnp.pad(visited[..., :, 1:] & go_W[..., :, 1:], ((0, 0),) * (visited.ndim - 2) + ((0, 0), (0, 1)))
    # Moving E (dc = +1) from c-1 to c:
    from_W = jnp.pad(visited[..., :, :-1] & go_E[..., :, :-1], ((0, 0),) * (visited.ndim - 2) + ((0, 0), (1, 0)))
    return visited | from_S | from_N | from_E | from_W


def compute_reachability(
    topology_or_heights: WorldTopology | jax.Array,
    start_cell_or_pos: jax.Array | tuple[int, int] | tuple[float, ...] | None = None,
    ramp_grid: jax.Array | None = None,
    wall_mask: jax.Array | None = None,
    cfg: EnvConfig = EnvConfig(),
) -> jax.Array:
    """Compute ``(H, W) bool`` directed BFS reachable cell mask from ``start_cell_or_pos``.

    Directed transition rules:
      - Same-level 4-neighbor walking (``h_src == h_dst``), unless blocked by wall.
      - Bidirectional ramps (``|Δh| == 1`` along ramp axis, respecting ``ramp_yaw``).
      - One-way drop-offs (``h_src > h_dst``), never upward without a ramp.

    Args:
        topology_or_heights: ``WorldTopology`` instance or raw ``(H, W) int32`` height grid.
        start_cell_or_pos: Start cell ``(r, c)``, world pos ``(x, y[, z])``, or ``None``
            (defaults to ``topology.spawn_pos`` when given a ``WorldTopology``).
        ramp_grid: Optional ``(H, W) int32`` ramp grid (used when passing raw ``grid_heights``).
        wall_mask: Optional ``(H, W) bool`` wall mask.
        cfg: Frozen ``EnvConfig``.

    Returns:
        ``bool (H, W)`` reachable cell mask.
    """
    h_cells, w_cells = cfg.grid_size
    max_steps = h_cells * w_cells

    go_N, go_S, go_W, go_E, cell_blocked = _compute_directed_edges(
        topology_or_heights, ramp_grid, wall_mask, cfg
    )
    sr, sc, in_bounds = _parse_start_cell(start_cell_or_pos, topology_or_heights, cfg)

    start_valid = in_bounds & (~cell_blocked[sr, sc])
    init_visited = jnp.zeros((h_cells, w_cells), dtype=jnp.bool_).at[sr, sc].set(start_valid)

    def cond_fn(carry):
        _visited, changed, step = carry
        return changed & (step < max_steps)

    def body_fn(carry):
        visited, _changed, step = carry
        nxt = _bfs_expand_step(visited, go_N, go_S, go_W, go_E)
        changed = jnp.any(nxt & (~visited))
        return nxt, changed, step + 1

    final_visited, _, _ = jax.lax.while_loop(
        cond_fn,
        body_fn,
        (init_visited, start_valid, jnp.int32(0)),
    )
    return final_visited


def compute_reachability_matrix(
    topology_or_heights: WorldTopology | jax.Array,
    ramp_grid: jax.Array | None = None,
    wall_mask: jax.Array | None = None,
    cfg: EnvConfig = EnvConfig(),
) -> jax.Array:
    """Compute ``(H * W, H * W) bool`` all-pairs directed cell reachability matrix.

    Cell index ``idx = r * W + c``. Entry ``mat[src_idx, dst_idx]`` is ``True``
    iff ``dst`` is reachable from ``src`` under the directed traversal rules.
    """
    h_cells, w_cells = cfg.grid_size
    n_cells = h_cells * w_cells

    go_N, go_S, go_W, go_E, cell_blocked = _compute_directed_edges(
        topology_or_heights, ramp_grid, wall_mask, cfg
    )

    init_visited = (
        jnp.eye(n_cells, dtype=jnp.bool_).reshape(n_cells, h_cells, w_cells)
        & (~cell_blocked[None, :, :])
    )

    def cond_fn(carry):
        _visited, changed, step = carry
        return changed & (step < n_cells)

    def body_fn(carry):
        visited, _changed, step = carry
        nxt = _bfs_expand_step(
            visited,
            go_N[None, :, :],
            go_S[None, :, :],
            go_W[None, :, :],
            go_E[None, :, :],
        )
        changed = jnp.any(nxt & (~visited))
        return nxt, changed, step + 1

    final_visited, _, _ = jax.lax.while_loop(
        cond_fn,
        body_fn,
        (init_visited, jnp.bool_(True), jnp.int32(0)),
    )
    return final_visited.reshape(n_cells, n_cells)


def is_pos_reachable(
    topology: WorldTopology,
    pos: jax.Array,
    start_pos: jax.Array | None = None,
    cfg: EnvConfig = EnvConfig(),
    reachable_mask: jax.Array | None = None,
) -> jax.Array:
    """Return ``bool ()`` indicating whether world ``pos`` is inside bounds and reachable."""
    h_cells, w_cells = cfg.grid_size
    t_size = float(cfg.tile_size)
    pos_arr = jnp.asarray(pos, dtype=jnp.float32)

    in_bounds = (
        (pos_arr[0] >= 0.0)
        & (pos_arr[0] < float(w_cells) * t_size)
        & (pos_arr[1] >= 0.0)
        & (pos_arr[1] < float(h_cells) * t_size)
    )
    if reachable_mask is None:
        r_mask = compute_reachability(topology, start_pos, cfg=cfg)
    else:
        r_mask = reachable_mask
    cell = world_pos_to_cell(pos_arr, cfg=cfg)
    return in_bounds & r_mask[cell[0], cell[1]]


__all__ = [
    "cell_to_world_pos",
    "compute_reachability",
    "compute_reachability_matrix",
    "is_pos_reachable",
    "world_pos_to_cell",
]
