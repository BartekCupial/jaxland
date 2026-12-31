"""CPU unit and JAX transform tests for M4.1 (`xland_jax.worldgen`)."""

from __future__ import annotations

from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xland_jax.config import EnvConfig, PoolConfig
from xland_jax.types import WorldTopology
import xland_jax.worldgen as worldgen
from xland_jax.worldgen import (
    TerrainMesh,
    cell_to_world_pos,
    compute_reachability,
    compute_reachability_matrix,
    generate_topology,
    greedy_mesh_terrain,
    is_pos_reachable,
    world_pos_to_cell,
)
from xland_jax.worldgen.greedy_mesh import (
    INACTIVE_Z_SENTINEL,
    WALL_COLOR_RGB,
    extract_ramp_grid,
    extract_wall_mask,
)
from xland_jax.worldgen.reachability import _is_int_scalar, _parse_start_cell


def _mesh_to_topology(
    grid_heights: jax.Array,
    mesh: TerrainMesh,
    spawn_cell: tuple[int, int] = (0, 0),
    cfg: EnvConfig = EnvConfig(),
) -> WorldTopology:
    spawn_pos = cell_to_world_pos(
        spawn_cell,
        grid_heights,
        cfg=cfg,
        z_offset=0.5 * cfg.player_height,
    )
    return WorldTopology(
        grid_heights=jnp.asarray(grid_heights, dtype=jnp.int32),
        box_pos=mesh.box_pos,
        box_size=mesh.box_size,
        box_color=mesh.box_color,
        box_active=mesh.box_active,
        ramp_pos=mesh.ramp_pos,
        ramp_yaw=mesh.ramp_yaw,
        ramp_size=mesh.ramp_size,
        ramp_color=mesh.ramp_color,
        ramp_active=mesh.ramp_active,
        spawn_pos=spawn_pos,
    )


# =============================================================================
# Group 1: Package Exports & Coordinate Helpers
# =============================================================================
def test_worldgen_exports_present():
    expected = {
        "TerrainMesh",
        "cell_to_world_pos",
        "compute_reachability",
        "compute_reachability_matrix",
        "generate_topology",
        "greedy_mesh_terrain",
        "is_pos_reachable",
        "world_pos_to_cell",
    }
    assert expected.issubset(set(worldgen.__all__))
    for name in expected:
        assert hasattr(worldgen, name)


def test_coordinate_roundtrip_all_cells_and_z_offset():
    cfg = EnvConfig()
    heights = (jnp.arange(11 * 11, dtype=jnp.int32).reshape(11, 11)) % 4

    rr, cc = jnp.meshgrid(jnp.arange(11), jnp.arange(11), indexing="ij")
    cells = jnp.stack([rr, cc], axis=-1).reshape(-1, 2)

    pos = jax.vmap(lambda c: cell_to_world_pos(c, heights, cfg=cfg, z_offset=0.6))(cells)
    assert pos.shape == (121, 3)
    assert pos.dtype == jnp.float32

    recovered = jax.vmap(lambda p: world_pos_to_cell(p, cfg=cfg))(pos)
    assert recovered.dtype == jnp.int32
    assert jnp.array_equal(recovered, cells)

    # Check exact metric formulas
    p_3_5 = cell_to_world_pos((3, 5), heights, cfg=cfg, z_offset=0.6)
    expected_z = float(heights[3, 5]) * cfg.height_step + 0.6
    assert np.allclose(np.asarray(p_3_5), [5.5 * 1.5, 3.5 * 1.5, expected_z], atol=1e-6)


def test_coordinate_non_square_grid_and_jit_clamping():
    cfg = EnvConfig(grid_size=(7, 9), tile_size=2.0, height_step=1.5)
    p = cell_to_world_pos((6, 8), 2, cfg=cfg, z_offset=0.25)
    assert np.allclose(np.asarray(p), [8.5 * 2.0, 6.5 * 2.0, 2 * 1.5 + 0.25], atol=1e-6)

    jit_c2w = jax.jit(partial(cell_to_world_pos, cfg=cfg))
    jit_w2c = jax.jit(partial(world_pos_to_cell, cfg=cfg))
    c_back = jit_w2c(jit_c2w(jnp.array([6, 8], dtype=jnp.int32), 2))
    assert jnp.array_equal(c_back, jnp.array([6, 8], dtype=jnp.int32))

    # world_pos_to_cell clips out-of-bounds coordinates safely
    clipped = jit_w2c(jnp.array([999.0, -5.0, 0.0], dtype=jnp.float32))
    assert jnp.array_equal(clipped, jnp.array([0, 8], dtype=jnp.int32))


def test_coordinate_scalar_tuple_and_list_variants():
    cfg = EnvConfig()
    heights = (jnp.arange(11 * 11, dtype=jnp.int32).reshape(11, 11)) % 4
    ref_pos = cell_to_world_pos((5, 6), heights, cfg=cfg, z_offset=0.6)

    ur, uc = jnp.unravel_index(jnp.int32(5 * 11 + 6), (11, 11))
    variants = [
        (np.int32(5), np.int32(6)),
        (np.int64(5), np.int64(6)),
        (jnp.int32(5), jnp.int32(6)),
        [jnp.int32(5), jnp.int32(6)],
        (ur, uc),
    ]
    for v in variants:
        pos = cell_to_world_pos(v, heights, cfg=cfg, z_offset=0.6)
        assert jnp.allclose(pos, ref_pos, atol=1e-6)
        assert jnp.array_equal(world_pos_to_cell(pos, cfg=cfg), jnp.array([5, 6], dtype=jnp.int32))

    jit_c2w = jax.jit(lambda r, c: cell_to_world_pos((r, c), heights, cfg=cfg, z_offset=0.6))
    jit_unravel_c2w = jax.jit(
        lambda idx: cell_to_world_pos(
            jnp.unravel_index(idx, (11, 11)), heights, cfg=cfg, z_offset=0.6
        )
    )
    assert jnp.allclose(jit_c2w(jnp.int32(5), jnp.int32(6)), ref_pos, atol=1e-6)
    assert jnp.allclose(jit_unravel_c2w(jnp.int32(5 * 11 + 6)), ref_pos, atol=1e-6)


# =============================================================================
# Group 2: generate_topology Splits, Disjointness, Determinism & JAX Transforms
# =============================================================================
@pytest.mark.parametrize("bad_split", ["val", "test", "TRAIN", "", "heldout"])
def test_generate_topology_invalid_split_raises(bad_split: str):
    with pytest.raises(ValueError, match="split must be 'train' or 'eval'"):
        generate_topology(jax.random.PRNGKey(0), split=bad_split)

    jitted = jax.jit(generate_topology, static_argnames=("split", "cfg"))
    with pytest.raises(ValueError, match="split must be 'train' or 'eval'"):
        jitted(jax.random.PRNGKey(0), split=bad_split)


def test_generate_topology_determinism_and_diversity():
    k0 = jax.random.PRNGKey(42)
    k1 = jax.random.PRNGKey(43)

    t0_a = generate_topology(k0, split="train")
    t0_b = generate_topology(k0, split="train")
    t1 = generate_topology(k1, split="train")

    leaves_match = jax.tree_util.tree_map(jnp.array_equal, t0_a, t0_b)
    assert all(bool(x) for x in jax.tree_util.tree_leaves(leaves_match))

    # Distinct seeds produce distinct worlds (across heights/walls/spawn)
    diff = not (
        bool(jnp.array_equal(t0_a.grid_heights, t1.grid_heights))
        and bool(jnp.array_equal(t0_a.box_pos, t1.box_pos))
        and bool(jnp.array_equal(t0_a.spawn_pos, t1.spawn_pos))
    )
    assert diff

    # Multiple seeds exercise all 4 archetypes / diverse elevation distributions
    keys = jax.random.split(jax.random.PRNGKey(123), 24)
    batch = jax.vmap(lambda k: generate_topology(k, split="train"))(keys)
    max_heights = np.asarray(jnp.max(batch.grid_heights, axis=(1, 2)))
    assert np.any(max_heights >= 2)
    assert np.any(max_heights == 3)
    assert int(jnp.sum(batch.ramp_active)) > 0


def test_generate_topology_train_eval_strictly_disjoint():
    cfg = EnvConfig()
    keys = jnp.stack([jax.random.PRNGKey(i) for i in range(32)])

    train_batch = jax.vmap(lambda k: generate_topology(k, split="train", cfg=cfg))(keys)
    eval_batch = jax.vmap(lambda k: generate_topology(k, split="eval", cfg=cfg))(keys)

    # Disjoint wall-line parity invariant
    train_walls = jax.vmap(partial(extract_wall_mask, cfg=cfg))(train_batch)
    eval_walls = jax.vmap(partial(extract_wall_mask, cfg=cfg))(eval_batch)

    assert bool(jnp.all(jnp.any(train_walls[:, ::2, ::2], axis=(1, 2))))
    assert not bool(jnp.any(train_walls[:, 1::2, 1::2]))

    assert bool(jnp.all(jnp.any(eval_walls[:, 1::2, 1::2], axis=(1, 2))))
    assert not bool(jnp.any(eval_walls[:, ::2, ::2]))

    # Disjoint elevated-cell parity invariant
    train_elev_counts = jnp.sum(train_batch.grid_heights > 0, axis=(1, 2))
    eval_elev_counts = jnp.sum(eval_batch.grid_heights > 0, axis=(1, 2))
    assert bool(jnp.all(train_elev_counts % 2 == 0))
    assert bool(jnp.all(eval_elev_counts % 2 == 1))

    # Cross-check zero pair-wise collision across all 32x32 pairs
    th = np.asarray(train_batch.grid_heights)
    eh = np.asarray(eval_batch.grid_heights)
    for i in range(32):
        for j in range(32):
            assert not np.array_equal(th[i], eh[j])


def test_generate_topology_jit_vmap_and_invariants():
    cfg = EnvConfig()
    keys = jnp.stack([jax.random.PRNGKey(100 + i) for i in range(16)])

    jit_fn = jax.jit(generate_topology, static_argnames=("split", "cfg"))
    vmap_fn = jax.jit(jax.vmap(lambda k: generate_topology(k, split="train", cfg=cfg)))

    batch = vmap_fn(keys)
    single_0 = jit_fn(keys[0], split="train", cfg=cfg)
    assert jnp.allclose(batch.spawn_pos[0], single_0.spawn_pos, atol=1e-6)
    assert jnp.array_equal(batch.grid_heights[0], single_0.grid_heights)

    # Zero NaNs or Infs in any float leaf
    for leaf in jax.tree_util.tree_leaves(batch):
        if jnp.issubdtype(leaf.dtype, jnp.floating):
            assert bool(jnp.all(jnp.isfinite(leaf)))

    # Height bounds, border clamp, spawn height, and reachability
    assert batch.grid_heights.dtype == jnp.int32
    assert int(jnp.min(batch.grid_heights)) >= 0
    assert int(jnp.max(batch.grid_heights)) <= cfg.max_height_level

    # Border cells <= 2 so perimeter walls always tower above border
    assert int(jnp.max(batch.grid_heights[:, 0, :])) <= 2
    assert int(jnp.max(batch.grid_heights[:, -1, :])) <= 2
    assert int(jnp.max(batch.grid_heights[:, :, 0])) <= 2
    assert int(jnp.max(batch.grid_heights[:, :, -1])) <= 2

    # Check spawn_pos height and connectivity across all 16 worlds
    for i in range(16):
        topo = jax.tree_util.tree_map(lambda x: x[i], batch)
        sc = world_pos_to_cell(topo.spawn_pos, cfg=cfg)
        expected_z = float(topo.grid_heights[sc[0], sc[1]]) * cfg.height_step + 0.5 * cfg.player_height
        assert np.isclose(float(topo.spawn_pos[2]), expected_z, atol=1e-5)
        assert bool(is_pos_reachable(topo, topo.spawn_pos, cfg=cfg))
        reach = compute_reachability(topo, topo.spawn_pos, cfg=cfg)
        assert int(jnp.sum(reach)) >= 25


def test_generate_topology_custom_configs():
    # 1. Non-square grid with custom scale and max_height_level=2
    cfg_nonsq = EnvConfig(
        grid_size=(7, 9),
        tile_size=2.0,
        height_step=0.5,
        max_height_level=2,
    )
    keys = jnp.stack([jax.random.PRNGKey(300 + i) for i in range(8)])
    train_ns = jax.jit(jax.vmap(lambda k: generate_topology(k, split="train", cfg=cfg_nonsq)))(keys)
    eval_ns = jax.jit(jax.vmap(lambda k: generate_topology(k, split="eval", cfg=cfg_nonsq)))(keys)
    assert train_ns.grid_heights.shape == (8, 7, 9)
    assert int(jnp.max(train_ns.grid_heights)) <= 2
    assert bool(jnp.all(jnp.sum(train_ns.grid_heights > 0, axis=(1, 2)) % 2 == 0))
    assert bool(jnp.all(jnp.sum(eval_ns.grid_heights > 0, axis=(1, 2)) % 2 == 1))
    for i in range(4):
        topo = jax.tree_util.tree_map(lambda x: x[i], train_ns)
        for leaf in jax.tree_util.tree_leaves(topo):
            if jnp.issubdtype(leaf.dtype, jnp.floating):
                assert bool(jnp.all(jnp.isfinite(leaf)))
        assert bool(is_pos_reachable(topo, topo.spawn_pos, cfg=cfg_nonsq))
        wm = extract_wall_mask(topo, cfg=cfg_nonsq)
        rg = extract_ramp_grid(topo, cfg=cfg_nonsq)
        mesh = TerrainMesh(
            box_pos=topo.box_pos,
            box_size=topo.box_size,
            box_color=topo.box_color,
            box_active=topo.box_active,
            ramp_pos=topo.ramp_pos,
            ramp_yaw=topo.ramp_yaw,
            ramp_size=topo.ramp_size,
            ramp_color=topo.ramp_color,
            ramp_active=topo.ramp_active,
        )
        _check_mesh_invariants(mesh, topo.grid_heights, wm, ramp_grid=rg, cfg=cfg_nonsq)

    # 2. Flat world (max_height_level=0)
    cfg_flat = EnvConfig(max_height_level=0)
    topo_flat = jax.jit(generate_topology, static_argnames=("split", "cfg"))(
        jax.random.PRNGKey(7), split="train", cfg=cfg_flat
    )
    assert int(jnp.max(topo_flat.grid_heights)) == 0
    assert int(jnp.sum(topo_flat.ramp_active)) == 0
    assert bool(is_pos_reachable(topo_flat, topo_flat.spawn_pos, cfg=cfg_flat))

    # 3. Tight terrain/ramp budgets: no OOB/crash and upper-level ramps are not starved
    cfg_tight = EnvConfig(pool=PoolConfig(max_terrain_boxes=16, max_ramps=2))
    tight_keys = jnp.stack([jax.random.PRNGKey(400 + i) for i in range(16)])
    tight_batch = jax.jit(jax.vmap(lambda k: generate_topology(k, split="train", cfg=cfg_tight)))(tight_keys)
    assert tight_batch.box_pos.shape == (16, 16, 3)
    assert tight_batch.ramp_pos.shape == (16, 2, 3)
    assert int(jnp.max(jnp.sum(tight_batch.box_active, axis=1))) <= 16
    assert int(jnp.max(jnp.sum(tight_batch.ramp_active, axis=1))) <= 2

    ramp_low_levels = []
    for i in range(16):
        topo_t = jax.tree_util.tree_map(lambda x: x[i], tight_batch)
        assert bool(is_pos_reachable(topo_t, topo_t.spawn_pos, cfg=cfg_tight))
        active_r = np.asarray(topo_t.ramp_active)
        if np.any(active_r):
            h_lows = np.round(
                (np.asarray(topo_t.ramp_pos)[active_r, 2] - np.asarray(topo_t.ramp_size)[active_r, 2])
                / cfg_tight.height_step
            ).astype(int)
            ramp_low_levels.extend(h_lows.tolist())
    assert 0 in ramp_low_levels
    assert 1 in ramp_low_levels


# =============================================================================
# Group 3: greedy_mesh_terrain Geometry, Budgets, Volume & Zero Overlaps
# =============================================================================
def _check_mesh_invariants(
    mesh: TerrainMesh,
    grid_heights: jax.Array,
    wall_mask: jax.Array,
    ramp_grid: jax.Array | None = None,
    cfg: EnvConfig = EnvConfig(),
    check_exact_coverage: bool = True,
):
    h_cells, w_cells = cfg.grid_size
    t_size = cfg.tile_size
    h_step = cfg.height_step
    arena_w = w_cells * t_size
    arena_h = h_cells * t_size

    assert isinstance(mesh, tuple)
    assert len(mesh) == 9
    assert mesh.box_pos.shape == (cfg.max_terrain_boxes, 3)
    assert mesh.ramp_pos.shape == (cfg.max_ramps, 3)

    n_boxes = int(jnp.sum(mesh.box_active))
    n_ramps = int(jnp.sum(mesh.ramp_active))
    assert 5 <= n_boxes <= cfg.max_terrain_boxes
    assert n_ramps <= cfg.max_ramps

    # Unused slots sentinel checks
    inactive_boxes = ~np.asarray(mesh.box_active)
    if np.any(inactive_boxes):
        assert np.allclose(np.asarray(mesh.box_pos)[inactive_boxes, 2], INACTIVE_Z_SENTINEL)
        assert np.allclose(np.asarray(mesh.box_size)[inactive_boxes], 0.0)

    inactive_ramps = ~np.asarray(mesh.ramp_active)
    if np.any(inactive_ramps):
        assert np.allclose(np.asarray(mesh.ramp_pos)[inactive_ramps, 2], INACTIVE_Z_SENTINEL)
        assert np.allclose(np.asarray(mesh.ramp_size)[inactive_ramps], 0.0)
        assert np.allclose(np.asarray(mesh.ramp_yaw)[inactive_ramps], 0.0)

    active_b_pos = np.asarray(mesh.box_pos)[np.asarray(mesh.box_active)]
    active_b_size = np.asarray(mesh.box_size)[np.asarray(mesh.box_active)]
    assert np.all(active_b_size > 0.0)

    # Zero 3D interior overlap between any two distinct active boxes
    b_min = active_b_pos - active_b_size
    b_max = active_b_pos + active_b_size
    for i in range(len(active_b_pos)):
        for j in range(i + 1, len(active_b_pos)):
            ov = np.maximum(0.0, np.minimum(b_max[i], b_max[j]) - np.maximum(b_min[i], b_min[j]))
            vol = float(ov[0] * ov[1] * ov[2])
            assert vol <= 1e-6, f"Boxes {i} and {j} overlap with volume {vol}"

    # 4 outer perimeter walls present outside [0, arena_w] x [0, arena_h]
    outside = (
        (b_max[:, 0] <= 1e-5)
        | (b_min[:, 0] >= arena_w - 1e-5)
        | (b_max[:, 1] <= 1e-5)
        | (b_min[:, 1] >= arena_h - 1e-5)
    )
    assert int(np.sum(outside)) == 4
    assert np.all(b_max[outside, 2] >= cfg.wall_height)

    if check_exact_coverage:
        # Exact volume equivalence above z=0 (interior boxes only, excluding perimeter walls)
        interior = ~outside
        interior_above_z0_min = np.maximum(0.0, b_min[interior, 2])
        interior_above_z0_max = np.maximum(0.0, b_max[interior, 2])
        box_vols = (
            (b_max[interior, 0] - b_min[interior, 0])
            * (b_max[interior, 1] - b_min[interior, 1])
            * (interior_above_z0_max - interior_above_z0_min)
        )
        wall_top = max(cfg.wall_height, cfg.max_height_level * h_step + 0.5)
        gh_np = np.asarray(grid_heights)
        wm_np = np.asarray(wall_mask)
        expected_vol = (
            float(np.sum(wm_np)) * (t_size ** 2) * wall_top
            + float(np.sum(np.where(wm_np, 0, gh_np))) * (t_size ** 2) * h_step
        )
        assert np.isclose(float(np.sum(box_vols)), expected_vol, atol=1e-4)

        # Per-cell surface height / wall coverage check
        for r in range(h_cells):
            for c in range(w_cells):
                cx = (c + 0.5) * t_size
                cy = (r + 0.5) * t_size
                hit = (
                    (b_min[:, 0] + 1e-4 < cx)
                    & (cx < b_max[:, 0] - 1e-4)
                    & (b_min[:, 1] + 1e-4 < cy)
                    & (cy < b_max[:, 1] - 1e-4)
                )
                assert np.any(hit)
                top_z = float(np.max(b_max[hit, 2]))
                if wm_np[r, c]:
                    assert top_z >= cfg.wall_height - 1e-4
                else:
                    assert np.isclose(top_z, float(gh_np[r, c]) * h_step, atol=1e-4)

    if ramp_grid is not None:
        topo = _mesh_to_topology(grid_heights, mesh, cfg=cfg)
        rg_recovered = extract_ramp_grid(topo, cfg=cfg)
        rg_expected = jnp.where(wall_mask, 0, ramp_grid)
        if int(jnp.sum(rg_expected > 0)) <= cfg.max_ramps:
            assert jnp.array_equal(rg_recovered, rg_expected)


def test_greedy_mesh_steep_pyramid_and_walls():
    cfg = EnvConfig()
    heights = jnp.zeros((11, 11), dtype=jnp.int32)
    heights = heights.at[2:9, 2:9].set(1)
    heights = heights.at[3:8, 3:8].set(2)
    heights = heights.at[4:7, 4:7].set(3)

    wall_mask = jnp.zeros((11, 11), dtype=jnp.bool_)
    wall_mask = wall_mask.at[1, 1:9].set(True)
    wall_mask = wall_mask.at[1:6, 1].set(True)

    ramp_grid = jnp.zeros((11, 11), dtype=jnp.int32)
    ramp_grid = ramp_grid.at[5, 1].set(1)  # on wall -> masked out & ignored
    ramp_grid = ramp_grid.at[5, 2].set(1)  # +X (cell (5,2) h=1 -> (5,3) h=2)

    mesh = greedy_mesh_terrain(heights, wall_mask=wall_mask, ramp_grid=ramp_grid, cfg=cfg)
    _check_mesh_invariants(mesh, heights, wall_mask, ramp_grid=ramp_grid, cfg=cfg)
    # 5 fixed + 2 wall boxes + 3 stacked pyramid boxes = 10 boxes total!
    assert int(jnp.sum(mesh.box_active)) == 10
    assert int(jnp.sum(mesh.ramp_active)) == 1
    assert np.isclose(float(mesh.ramp_yaw[0]), 0.0, atol=1e-6)
    assert np.allclose(np.asarray(mesh.ramp_size[0]), [0.75, 0.75, 0.5], atol=1e-6)


def test_greedy_mesh_all_generated_worlds_under_budget_and_exact():
    cfg = EnvConfig()
    for split in ("train", "eval"):
        keys = jnp.stack([jax.random.PRNGKey(200 + i) for i in range(32)])
        batch = jax.vmap(lambda k: generate_topology(k, split=split, cfg=cfg))(keys)
        for i in range(32):
            topo = jax.tree_util.tree_map(lambda x: x[i], batch)
            wm = extract_wall_mask(topo, cfg=cfg)
            rg = extract_ramp_grid(topo, cfg=cfg)
            mesh = TerrainMesh(
                box_pos=topo.box_pos,
                box_size=topo.box_size,
                box_color=topo.box_color,
                box_active=topo.box_active,
                ramp_pos=topo.ramp_pos,
                ramp_yaw=topo.ramp_yaw,
                ramp_size=topo.ramp_size,
                ramp_color=topo.ramp_color,
                ramp_active=topo.ramp_active,
            )
            _check_mesh_invariants(mesh, topo.grid_heights, wm, ramp_grid=rg, cfg=cfg)


def test_greedy_mesh_checkerboard_stress_caps_gracefully():
    cfg = EnvConfig()
    rr, cc = jnp.meshgrid(jnp.arange(11), jnp.arange(11), indexing="ij")
    checker = ((rr + cc) % 2).astype(jnp.int32)
    mesh = greedy_mesh_terrain(checker, cfg=cfg)
    assert int(jnp.sum(mesh.box_active)) == cfg.max_terrain_boxes
    _check_mesh_invariants(
        mesh,
        checker,
        jnp.zeros((11, 11), dtype=jnp.bool_),
        cfg=cfg,
        check_exact_coverage=False,
    )


def test_greedy_mesh_explicit_wall_colors_including_low_wall_height():
    # Verify explicit non-zero charcoal box_color on ALL perimeter and interior walls
    # (including when wall_height < 3.3 so M3 _prepare_scene never misclassifies them as floor).
    for cfg_case in (
        EnvConfig(),
        EnvConfig(wall_height=1.5, max_height_level=1),
        EnvConfig(wall_height=2.0, max_height_level=0),
    ):
        topo = generate_topology(jax.random.PRNGKey(17), split="train", cfg=cfg_case)
        active = np.asarray(topo.box_active)
        b_pos = np.asarray(topo.box_pos)[active]
        b_size = np.asarray(topo.box_size)[active]
        b_col = np.asarray(topo.box_color)[active]
        b_min = b_pos - b_size
        b_max = b_pos + b_size

        h_cells, w_cells = cfg_case.grid_size
        arena_w = w_cells * cfg_case.tile_size
        arena_h = h_cells * cfg_case.tile_size

        # 4 outer perimeter walls (slots 1..4)
        outside = (
            (b_max[:, 0] <= 1e-5)
            | (b_min[:, 0] >= arena_w - 1e-5)
            | (b_max[:, 1] <= 1e-5)
            | (b_min[:, 1] >= arena_h - 1e-5)
        )
        assert int(np.sum(outside)) == 4
        assert np.allclose(b_col[outside], WALL_COLOR_RGB, atol=1e-6)
        assert np.all(np.sum(np.abs(b_col[outside]), axis=-1) > 1e-4)

        # Interior divider walls (active boxes covering wall_mask cells with top_z > max_h * h_step)
        wm = np.asarray(extract_wall_mask(topo, cfg=cfg_case))
        assert np.any(wm)
        wall_cells_r, wall_cells_c = np.where(wm)
        found_interior_wall_boxes = 0
        for r, c in zip(wall_cells_r, wall_cells_c):
            cx = (c + 0.5) * cfg_case.tile_size
            cy = (r + 0.5) * cfg_case.tile_size
            hit = (
                (~outside)
                & (b_min[:, 0] + 1e-4 < cx)
                & (cx < b_max[:, 0] - 1e-4)
                & (b_min[:, 1] + 1e-4 < cy)
                & (cy < b_max[:, 1] - 1e-4)
                & (b_max[:, 2] > cfg_case.max_height_level * cfg_case.height_step + 0.1)
            )
            assert np.any(hit)
            found_interior_wall_boxes += int(np.sum(hit))
            assert np.allclose(b_col[hit], WALL_COLOR_RGB, atol=1e-6)
            assert np.all(np.sum(np.abs(b_col[hit]), axis=-1) > 1e-4)
        assert found_interior_wall_boxes > 0

        if cfg_case.wall_height < 3.3:
            # Confirm top_z < 3.3 is explicitly exercised for both perimeter & interior walls
            assert np.all(b_max[outside, 2] < 3.3)
            interior_wall_boxes = (~outside) & (
                b_max[:, 2] > cfg_case.max_height_level * cfg_case.height_step + 0.1
            )
            assert np.any(interior_wall_boxes)
            assert np.all(b_max[interior_wall_boxes, 2] < 3.3)


# =============================================================================
# Group 4: Directed Reachability BFS & Matrix Semantics
# =============================================================================
def test_reachability_flat_and_walls_and_thin_walls():
    cfg = EnvConfig()
    flat = jnp.zeros((11, 11), dtype=jnp.int32)
    mesh_flat = greedy_mesh_terrain(flat, cfg=cfg)
    topo_flat = _mesh_to_topology(flat, mesh_flat, spawn_cell=(5, 5), cfg=cfg)
    reach_flat = compute_reachability(topo_flat, cfg=cfg)
    assert int(jnp.sum(reach_flat)) == 121

    # Full vertical wall at col 5 splits arena into left (cols 0..4) and right (cols 6..10)
    wall = jnp.zeros((11, 11), dtype=jnp.bool_).at[:, 5].set(True)
    mesh_split = greedy_mesh_terrain(flat, wall_mask=wall, cfg=cfg)
    topo_split = _mesh_to_topology(flat, mesh_split, spawn_cell=(5, 2), cfg=cfg)
    reach_split = compute_reachability(topo_split, cfg=cfg)
    assert bool(jnp.all(reach_split[:, :5]))
    assert not bool(jnp.any(reach_split[:, 5:]))

    # Blocked start cell returns all False
    reach_blocked = compute_reachability(topo_split, (5, 5), cfg=cfg)
    assert not bool(jnp.any(reach_blocked))

    # Carve 1 doorway at (5, 5) -> both halves reachable except wall tiles
    wall_door = wall.at[5, 5].set(False)
    mesh_door = greedy_mesh_terrain(flat, wall_mask=wall_door, cfg=cfg)
    topo_door = _mesh_to_topology(flat, mesh_door, spawn_cell=(5, 2), cfg=cfg)
    reach_door = compute_reachability(topo_door, cfg=cfg)
    assert jnp.array_equal(reach_door, ~wall_door)

    # Thin boundary wall placed strictly on edge midpoint between col 4 and col 5
    thin_box_pos = topo_flat.box_pos.at[5].set(jnp.array([5.0 * 1.5, 5.5 * 1.5, 1.75], dtype=jnp.float32))
    thin_box_size = topo_flat.box_size.at[5].set(jnp.array([0.05, 5.5 * 1.5, 1.75], dtype=jnp.float32))
    thin_box_active = topo_flat.box_active.at[5].set(True)
    topo_thin = topo_flat.replace(
        box_pos=thin_box_pos,
        box_size=thin_box_size,
        box_active=thin_box_active,
    )
    reach_thin = compute_reachability(topo_thin, (5, 2), cfg=cfg)
    assert bool(jnp.all(reach_thin[:, :5]))
    assert not bool(jnp.any(reach_thin[:, 5:]))


@pytest.mark.parametrize(
    "dir_code,dr,dc,expected_yaw",
    [
        (1, 0, 1, 0.0),
        (2, 1, 0, 0.5 * math.pi),
        (3, 0, -1, math.pi),
        (4, -1, 0, -0.5 * math.pi),
    ],
)
def test_reachability_ramps_all_four_orientations_bidirectional_and_side_blocked(
    dir_code: int,
    dr: int,
    dc: int,
    expected_yaw: float,
):
    cfg = EnvConfig()
    # Surrounded 3x3 plateau at (4..6, 4..6) with height 1, except walls isolate other edges
    heights = jnp.zeros((11, 11), dtype=jnp.int32).at[4:7, 4:7].set(1)
    # Place ramp on low cell adjacent to plateau face so it connects (r_low, c_low) <-> (r_high, c_high)
    r_high, c_high = 5 + dr, 5 + dc  # wrong way? No: plateau center is (5,5), edge cell is (5+dr, 5+dc)
    # Wait: uphill direction is (dr, dc): low cell is (r_low, c_low), high cell is (r_low + dr, c_low + dc)
    # Place high cell at (5 - dr, 5 - dc) on plateau boundary? Let's make it explicit:
    # Center of plateau at (5,5); if climbing +X (dc=+1), ramp is at (5, 3) (h=0) climbing to (5, 4) (h=1).
    r_low = 5 - 2 * dr
    c_low = 5 - 2 * dc
    r_hi = 5 - dr
    c_hi = 5 - dc
    assert heights[r_low, c_low] == 0
    assert heights[r_hi, c_hi] == 1

    ramp_grid = jnp.zeros((11, 11), dtype=jnp.int32).at[r_low, c_low].set(dir_code)
    mesh = greedy_mesh_terrain(heights, ramp_grid=ramp_grid, cfg=cfg)
    assert np.isclose(float(mesh.ramp_yaw[0]), expected_yaw, atol=1e-5)

    topo = _mesh_to_topology(heights, mesh, spawn_cell=(0, 0), cfg=cfg)
    # Climb UP from h=0 to plateau
    reach_up = compute_reachability(topo, (0, 0), cfg=cfg)
    assert bool(reach_up[5, 5])
    assert bool(reach_up[r_hi, c_hi])

    # Descend DOWN from plateau center (5, 5) to (0, 0) via ramp (even if surrounded, drop-offs exist,
    # so also test climbing UP is impossible if ramp is removed or rotated 180 deg)
    ramp_rev = jnp.zeros((11, 11), dtype=jnp.int32).at[r_low, c_low].set(((dir_code + 1) % 4) + 1)
    mesh_rev = greedy_mesh_terrain(heights, ramp_grid=ramp_rev, cfg=cfg)
    topo_rev = _mesh_to_topology(heights, mesh_rev, spawn_cell=(0, 0), cfg=cfg)
    reach_rev = compute_reachability(topo_rev, (0, 0), cfg=cfg)
    # Reversed ramp points away from plateau -> cannot climb up onto plateau!
    assert not bool(reach_rev[5, 5])

    # 1) Behind-ramp cliff cannot be climbed (lateral sides remain h=0 so ramp entry is reachable)
    r_behind = r_low - dr
    c_behind = c_low - dc
    heights_2 = heights.at[r_behind, c_behind].set(1)
    mesh_2 = greedy_mesh_terrain(heights_2, ramp_grid=ramp_grid, cfg=cfg)
    topo_2 = _mesh_to_topology(heights_2, mesh_2, spawn_cell=(0, 0), cfg=cfg)
    reach_2 = compute_reachability(topo_2, (0, 0), cfg=cfg)
    assert bool(reach_2[5, 5])
    assert not bool(reach_2[r_behind, c_behind])  # cannot climb behind low end of ramp!

    # 2) Isolated lateral h=1 cells next to both ramp sides cannot be climbed laterally
    # (behind cell remains h=0 so (0, 0) can enter the low end of the ramp)
    r_lat1, c_lat1 = r_low + dc, c_low + dr
    r_lat2, c_lat2 = r_low - dc, c_low - dr
    heights_lat = (
        jnp.zeros((11, 11), dtype=jnp.int32)
        .at[r_hi, c_hi].set(1)
        .at[r_lat1, c_lat1].set(1)
        .at[r_lat2, c_lat2].set(1)
    )
    mesh_lat = greedy_mesh_terrain(heights_lat, ramp_grid=ramp_grid, cfg=cfg)
    topo_lat = _mesh_to_topology(heights_lat, mesh_lat, spawn_cell=(0, 0), cfg=cfg)
    reach_lat = compute_reachability(topo_lat, (0, 0), cfg=cfg)
    assert bool(reach_lat[r_hi, c_hi])
    assert not bool(reach_lat[r_lat1, c_lat1])  # cannot climb laterally from ramp side!
    assert not bool(reach_lat[r_lat2, c_lat2])  # cannot climb laterally from other ramp side!

    # Isolated downward ramp traversal: surround single-cell plateau (r_hi, c_hi) on 3 sides with walls
    # so the ONLY path between (r_hi, c_hi) and the rest of the arena passes through (r_low, c_low)
    heights_1x1 = jnp.zeros((11, 11), dtype=jnp.int32).at[r_hi, c_hi].set(1)
    wall_iso = jnp.zeros((11, 11), dtype=jnp.bool_)
    for w_dr, w_dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        if (w_dr, w_dc) != (-dr, -dc):
            wall_iso = wall_iso.at[r_hi + w_dr, c_hi + w_dc].set(True)
    mesh_down = greedy_mesh_terrain(heights_1x1, wall_mask=wall_iso, ramp_grid=ramp_grid, cfg=cfg)
    topo_down = _mesh_to_topology(heights_1x1, mesh_down, spawn_cell=(r_hi, c_hi), cfg=cfg)
    reach_down = compute_reachability(topo_down, (r_hi, c_hi), cfg=cfg)
    assert bool(reach_down[r_low, c_low])
    assert bool(reach_down[0, 0])
    assert int(jnp.sum(reach_down)) == 118  # all 121 cells minus 3 wall cells

    # Bidirectional check with 3-sided walls: climbing UP from (0, 0) reaches (r_hi, c_hi) ONLY with ramp
    reach_up_iso = compute_reachability(topo_down, (0, 0), cfg=cfg)
    assert bool(reach_up_iso[r_hi, c_hi])
    mesh_no_ramp = greedy_mesh_terrain(heights_1x1, wall_mask=wall_iso, cfg=cfg)
    topo_no_ramp = _mesh_to_topology(heights_1x1, mesh_no_ramp, spawn_cell=(0, 0), cfg=cfg)
    reach_no_ramp_up = compute_reachability(topo_no_ramp, (0, 0), cfg=cfg)
    assert not bool(reach_no_ramp_up[r_hi, c_hi])


def test_reachability_wide_merged_and_boundary_ramps():
    cfg = EnvConfig()
    # Plateau at cols 6..10 (h=1), floor at cols 0..5 (h=0)
    heights = jnp.zeros((11, 11), dtype=jnp.int32).at[:, 6:].set(1)
    mesh_base = greedy_mesh_terrain(heights, cfg=cfg)
    topo_base = _mesh_to_topology(heights, mesh_base, spawn_cell=(0, 0), cfg=cfg)

    # Wide merged ramp spanning rows 4..6 (hy = 1.5 * 1.5 = 2.25) centered on col 5 (x = 5.5*1.5)
    topo_wide = topo_base.replace(
        ramp_pos=topo_base.ramp_pos.at[0].set(jnp.array([5.5 * 1.5, 5.5 * 1.5, 0.5], dtype=jnp.float32)),
        ramp_yaw=topo_base.ramp_yaw.at[0].set(0.0),
        ramp_size=topo_base.ramp_size.at[0].set(jnp.array([0.75, 2.25, 0.5], dtype=jnp.float32)),
        ramp_active=topo_base.ramp_active.at[0].set(True),
    )
    reach_wide = compute_reachability(topo_wide, (0, 0), cfg=cfg)
    assert bool(reach_wide[5, 8])

    # Boundary-centered 2-tile ramp spanning col 5..6 (cx = 6.0 * 1.5, hx = 1.5)
    topo_bnd = topo_base.replace(
        ramp_pos=topo_base.ramp_pos.at[0].set(jnp.array([6.0 * 1.5, 5.5 * 1.5, 0.5], dtype=jnp.float32)),
        ramp_yaw=topo_base.ramp_yaw.at[0].set(0.0),
        ramp_size=topo_base.ramp_size.at[0].set(jnp.array([1.5, 0.75, 0.5], dtype=jnp.float32)),
        ramp_active=topo_base.ramp_active.at[0].set(True),
    )
    reach_bnd = compute_reachability(topo_bnd, (0, 0), cfg=cfg)
    assert bool(reach_bnd[5, 8])


def test_reachability_one_way_dropoffs_oob_and_matrix():
    cfg = EnvConfig()
    # Isolated high tower at (5, 5) with h=2 surrounded by h=0
    heights = jnp.zeros((11, 11), dtype=jnp.int32).at[5, 5].set(2)
    mesh = greedy_mesh_terrain(heights, cfg=cfg)
    topo = _mesh_to_topology(heights, mesh, spawn_cell=(5, 5), cfg=cfg)

    # From h=2 tower, can drop down everywhere (all 121 cells reachable)
    reach_from_top = compute_reachability(topo, (5, 5), cfg=cfg)
    assert int(jnp.sum(reach_from_top)) == 121

    # From h=0 floor, cannot climb up onto h=2 tower!
    reach_from_floor = compute_reachability(topo, (0, 0), cfg=cfg)
    assert int(jnp.sum(reach_from_floor)) == 120
    assert not bool(reach_from_floor[5, 5])

    # is_pos_reachable checks strict bounds
    assert bool(is_pos_reachable(topo, jnp.array([0.75, 0.75, 0.6]), start_pos=jnp.array([0.75, 0.75, 0.6])))
    assert not bool(is_pos_reachable(topo, jnp.array([-0.1, 0.75, 0.6])))
    assert not bool(is_pos_reachable(topo, jnp.array([16.6, 0.75, 0.6])))
    assert not bool(is_pos_reachable(topo, jnp.array([0.75, 16.5, 0.6])))

    # Raw grid_heights + ramp_grid API equivalence
    reach_raw = compute_reachability(heights, (0, 0), cfg=cfg)
    assert jnp.array_equal(reach_raw, reach_from_floor)

    # All-pairs matrix matches single-source BFS & captures asymmetry
    mat = compute_reachability_matrix(topo, cfg=cfg)
    assert mat.shape == (121, 121)
    assert mat.dtype == jnp.bool_
    top_idx = 5 * 11 + 5
    floor_idx = 0
    assert bool(mat[top_idx, floor_idx])
    assert not bool(mat[floor_idx, top_idx])
    assert jnp.array_equal(mat[top_idx].reshape(11, 11), reach_from_top)
    assert jnp.array_equal(mat[floor_idx].reshape(11, 11), reach_from_floor)


# =============================================================================
# Group 5: Reachability Under jit, vmap & End-to-End Procedural Worlds
# =============================================================================
def test_reachability_jit_vmap_and_end_to_end_procedural():
    cfg = EnvConfig()
    keys = jnp.stack([jax.random.PRNGKey(500 + i) for i in range(8)])
    batch = jax.vmap(lambda k: generate_topology(k, split="eval", cfg=cfg))(keys)

    jit_reach = jax.jit(partial(compute_reachability, cfg=cfg))
    vmap_reach = jax.jit(jax.vmap(lambda t: compute_reachability(t, cfg=cfg)))
    vmap_mat = jax.jit(jax.vmap(lambda t: compute_reachability_matrix(t, cfg=cfg)))

    batch_reach = vmap_reach(batch)
    batch_mat = vmap_mat(batch)
    assert batch_reach.shape == (8, 11, 11)
    assert batch_mat.shape == (8, 121, 121)

    for i in range(8):
        topo = jax.tree_util.tree_map(lambda x: x[i], batch)
        eager_reach = compute_reachability(topo, topo.spawn_pos, cfg=cfg)
        jitted_reach = jit_reach(topo, topo.spawn_pos)
        assert jnp.array_equal(batch_reach[i], eager_reach)
        assert jnp.array_equal(jitted_reach, eager_reach)

        sc = world_pos_to_cell(topo.spawn_pos, cfg=cfg)
        s_idx = int(sc[0]) * 11 + int(sc[1])
        assert bool(eager_reach[sc[0], sc[1]])
        assert jnp.array_equal(batch_mat[i, s_idx].reshape(11, 11), eager_reach)

        # Blocked wall cells have all-False rows in reachability matrix
        wm = extract_wall_mask(topo, cfg=cfg)
        wall_indices = np.where(np.asarray(wm).reshape(-1))[0]
        assert len(wall_indices) > 0
        assert not bool(jnp.any(batch_mat[i, wall_indices]))


def test_reachability_start_cell_scalar_types_eager_and_jit():
    cfg = EnvConfig()
    heights = jnp.zeros((11, 11), dtype=jnp.int32)
    wall = jnp.zeros((11, 11), dtype=jnp.bool_).at[:, 8].set(True)
    mesh = greedy_mesh_terrain(heights, wall_mask=wall, cfg=cfg)
    topo = _mesh_to_topology(heights, mesh, spawn_cell=(0, 0), cfg=cfg)

    # Cell (10, 10) is on the right side (cols 9..10, 22 cells).
    # If mistakenly treated as world-space meters (10.0, 10.0), it maps to cell (6, 6) on the left (88 cells)!
    ref_reach = compute_reachability(topo, (10, 10), cfg=cfg)
    assert int(jnp.sum(ref_reach[:, 9:])) == 22
    assert int(jnp.sum(ref_reach[:, :8])) == 0

    ur, uc = jnp.unravel_index(jnp.int32(10 * 11 + 10), (11, 11))
    eager_inputs = [
        (np.int32(10), np.int32(10)),
        (np.int64(10), np.int64(10)),
        (jnp.int32(10), jnp.int32(10)),
        [jnp.int32(10), jnp.int32(10)],
        (ur, uc),
        jnp.array([10, 10], dtype=jnp.int32),
        np.array([10, 10], dtype=np.int64),
    ]
    for start in eager_inputs:
        got = compute_reachability(topo, start, cfg=cfg)
        assert jnp.array_equal(got, ref_reach), f"Mismatch for eager start={start!r}"

    # Verify under jax.jit where tuple/list elements are 0-D Traced jax.Arrays
    jit_tuple = jax.jit(lambda r, c: compute_reachability(topo, (r, c), cfg=cfg))
    jit_list = jax.jit(lambda r, c: compute_reachability(topo, [r, c], cfg=cfg))
    jit_unravel = jax.jit(
        lambda idx: compute_reachability(topo, jnp.unravel_index(idx, (11, 11)), cfg=cfg)
    )
    assert jnp.array_equal(jit_tuple(jnp.int32(10), jnp.int32(10)), ref_reach)
    assert jnp.array_equal(jit_list(jnp.int32(10), jnp.int32(10)), ref_reach)
    assert jnp.array_equal(jit_unravel(jnp.int32(10 * 11 + 10)), ref_reach)

    # Booleans must NOT be misclassified as integer cell coordinates
    assert not _is_int_scalar(True)
    assert not _is_int_scalar(False)
    assert not _is_int_scalar(np.bool_(True))
    assert not _is_int_scalar(jnp.bool_(True))
    assert not _is_int_scalar(jnp.array(True))
    assert _is_int_scalar(5)
    assert _is_int_scalar(np.int32(5))
    assert _is_int_scalar(np.int64(5))
    assert _is_int_scalar(jnp.int32(5))

    # If (1, 0) is walled off while (0, 0) is open, (1, 0) -> all False, whereas (True, False)
    # is NOT treated as integer cell (1, 0) -> parses as float (1.0, 0.0) in cell (0, 0).
    wall_10 = wall.at[1, 0].set(True)
    topo_bool = _mesh_to_topology(heights, greedy_mesh_terrain(heights, wall_mask=wall_10, cfg=cfg), cfg=cfg)
    assert not bool(jnp.any(compute_reachability(topo_bool, (1, 0), cfg=cfg)))
    r_b, c_b, in_b = _parse_start_cell((True, False), topo_bool, cfg)
    assert (int(r_b), int(c_b), bool(in_b)) == (0, 0, True)
    r_jb, c_jb, in_jb = _parse_start_cell((jnp.bool_(True), jnp.bool_(False)), topo_bool, cfg)
    assert (int(r_jb), int(c_jb), bool(in_jb)) == (0, 0, True)
