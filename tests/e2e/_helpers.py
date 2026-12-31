"""Opaque-box helpers, contract assertions, geometry/BFS utilities, and scripted bots.

Collection-safe: top-level imports ONLY stdlib, jax, numpy, pytest, and M1 contracts.
All M2-M5 imports and optional runtime utilities (PIL, websockets) remain lazy inside functions.
"""

from __future__ import annotations

import base64
from collections import deque
import heapq
import io
import json
import math
import re
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xland_jax.config import EnvConfig
from xland_jax.physics import PhysicsBackend
from xland_jax.types import (
    COLOR_BLACK,
    COLOR_NONE,
    COLOR_PURPLE,
    COLOR_YELLOW,
    Observation,
    PRED_HOLD,
    PRED_NEAR,
    PRED_NONE,
    PRED_SEE,
    PRED_TOUCHING,
    RuleSet,
    SHAPE_CUBE,
    SHAPE_NONE,
    SHAPE_PLAYER,
    SHAPE_PLAYER_1,
    SHAPE_PYRAMID,
    SHAPE_SPHERE,
    SHAPE_WALL,
    TaskSpec,
    WorldTopology,
    EnvState,
)

# Idle discrete action vector across the 6 action groups:
# (move_fb=0, move_lr=0, turn_yaw=2[idle], look_pitch=1[idle], jump=0, interact=0)
IDLE_ACTION: jax.Array = jnp.array([0, 0, 2, 1, 0, 0], dtype=jnp.int32)

_COMPILED_ENV_CACHE: dict[EnvConfig, tuple[Any, Any, Any, Any]] = {}
_COMPILED_TOPO_CACHE: dict[tuple[int, str, EnvConfig], Any] = {}


def make_action(
    move_fb: int = 0,
    move_lr: int = 0,
    turn_yaw: int = 2,
    look_pitch: int = 1,
    jump: int = 0,
    interact: int = 0,
) -> jax.Array:
    """Build a discrete int32 (6,) action vector."""
    return jnp.array(
        [move_fb, move_lr, turn_yaw, look_pitch, jump, interact],
        dtype=jnp.int32,
    )


def assert_pytree_finite(tree: Any, name: str = "tree") -> None:
    """Assert every floating leaf in a PyTree has zero NaNs and zero Infs."""
    for idx, leaf in enumerate(jax.tree_util.tree_leaves(tree)):
        arr = np.asarray(leaf)
        if np.issubdtype(arr.dtype, np.floating):
            assert not np.isnan(arr).any(), f"{name} leaf {idx} contains NaN"
            assert not np.isinf(arr).any(), f"{name} leaf {idx} contains Inf"


def assert_valid_rgb(
    rgb: Any,
    expected_hw: tuple[int, int] = (72, 96),
    min_std: float = 1.0,
) -> None:
    """Assert RGB image matches (H, W, 3) uint8 contract with non-degenerate variance."""
    arr = np.asarray(rgb)
    assert arr.shape == (*expected_hw, 3), f"Expected RGB shape {(*expected_hw, 3)}, got {arr.shape}"
    assert arr.dtype == np.uint8, f"Expected uint8 RGB dtype, got {arr.dtype}"
    assert float(arr.astype(np.float32).std()) > min_std, "Rendered RGB has near-zero variance"


def assert_observation_contract(obs: Observation, cfg: EnvConfig) -> None:
    """Validate all 17 Table C.1 Observation fields, dtypes, shapes, and invariants."""
    assert isinstance(obs, Observation)
    assert_pytree_finite(obs, name="Observation")

    expected_hw = (cfg.render.obs_height, cfg.render.obs_width)
    assert np.asarray(obs.rgb).shape == (*expected_hw, 3)
    assert np.asarray(obs.rgb).dtype == np.uint8

    assert np.asarray(obs.is_holding).shape == ()
    assert np.asarray(obs.is_holding).dtype == np.int32
    assert int(obs.is_holding) in (0, 1)

    for scalar_float in (
        "hand_distance",
        "hand_force",
        "reward",
        "time_until_last_trial",
        "time_left_in_current_trial",
        "duration_of_last_trial",
        "duration_of_next_trial",
    ):
        arr = np.asarray(getattr(obs, scalar_float))
        assert arr.shape == (), f"{scalar_float} shape {arr.shape} != ()"
        assert np.issubdtype(arr.dtype, np.floating), f"{scalar_float} dtype {arr.dtype} not float"

    assert np.asarray(obs.last_action).shape == (cfg.last_action_dim,)
    assert np.issubdtype(np.asarray(obs.last_action).dtype, np.floating)

    assert np.asarray(obs.goal_atoms).shape == (6, 6)
    assert np.asarray(obs.goal_atoms).dtype == np.int32
    assert np.asarray(obs.goal_sop_matrix).shape == (6, 6)
    assert np.asarray(obs.goal_sop_matrix).dtype == np.int32

    assert np.asarray(obs.atom_rewards).shape == (6,)
    assert np.issubdtype(np.asarray(obs.atom_rewards).dtype, np.floating)
    assert np.asarray(obs.option_rewards).shape == (6,)
    assert np.issubdtype(np.asarray(obs.option_rewards).dtype, np.floating)

    assert np.asarray(obs.production_rules).shape == (cfg.max_rules, 26)
    assert np.asarray(obs.production_rules).dtype == np.int32

    trials_rem = np.asarray(obs.trials_remaining)
    assert trials_rem.shape == (5,)
    assert np.issubdtype(trials_rem.dtype, np.floating)
    assert float(trials_rem.sum()) <= 1.0 + 1e-5

    gt5 = np.asarray(obs.more_than_5_trials)
    assert gt5.shape == ()
    assert gt5.dtype == np.int32
    assert int(gt5) in (0, 1)
    if int(gt5) == 1:
        assert abs(float(trials_rem.sum())) <= 1e-5


def make_flat_topology(
    cfg: EnvConfig,
    height: int = 0,
    with_walls: bool = True,
    spawn_xy: tuple[float, float] = (8.25, 8.25),
) -> WorldTopology:
    """Build a valid flat 11x11 WorldTopology at the given height level."""
    topo = WorldTopology.zeros(cfg)
    h, w = cfg.grid_size
    ax, ay = cfg.arena_size_xy
    z_top = float(height) * cfg.height_step

    grid_heights = jnp.full((h, w), int(height), dtype=jnp.int32)
    box_pos = np.zeros((cfg.max_terrain_boxes, 3), dtype=np.float32)
    box_size = np.zeros((cfg.max_terrain_boxes, 3), dtype=np.float32)
    box_color = np.zeros((cfg.max_terrain_boxes, 3), dtype=np.float32)
    box_active = np.zeros((cfg.max_terrain_boxes,), dtype=bool)

    # Active floor slab covering [0, ax] x [0, ay] with top at z_top
    box_pos[0] = [ax * 0.5, ay * 0.5, z_top - 0.5]
    box_size[0] = [ax * 0.5, ay * 0.5, 0.5]
    box_color[0] = [0.75, 0.78, 0.82]
    box_active[0] = True

    if with_walls and cfg.max_terrain_boxes >= 5:
        wt = 0.5
        wh = cfg.wall_height * 0.5
        wz = z_top + wh
        walls = [
            ([ax * 0.5, -wt, wz], [ax * 0.5 + 2 * wt, wt, wh]),
            ([ax * 0.5, ay + wt, wz], [ax * 0.5 + 2 * wt, wt, wh]),
            ([-wt, ay * 0.5, wz], [wt, ay * 0.5, wh]),
            ([ax + wt, ay * 0.5, wz], [wt, ay * 0.5, wh]),
        ]
        for idx, (pos, size) in enumerate(walls, start=1):
            box_pos[idx] = pos
            box_size[idx] = size
            box_color[idx] = [0.18, 0.19, 0.22]
            box_active[idx] = True

    spawn_pos = jnp.array(
        [float(spawn_xy[0]), float(spawn_xy[1]), z_top + 0.6],
        dtype=jnp.float32,
    )
    return topo.replace(
        grid_heights=grid_heights,
        box_pos=jnp.asarray(box_pos),
        box_size=jnp.asarray(box_size),
        box_color=jnp.asarray(box_color),
        box_active=jnp.asarray(box_active),
        spawn_pos=spawn_pos,
    )


def encode_rule_row(
    cond: Sequence[int],
    spawns: Sequence[tuple[int, int]] = (),
) -> list[int]:
    """Encode a rule into a 26-int Table C.1 row: cond(6) + pad(12) + spawns(8)."""
    row = [0] * 26
    for idx in range(min(6, len(cond))):
        row[idx] = int(cond[idx])
    for s_idx, (shp, col) in enumerate(spawns[:4]):
        row[18 + 2 * s_idx] = int(shp)
        row[18 + 2 * s_idx + 1] = int(col)
    return row


def make_custom_task(
    cfg: EnvConfig,
    *,
    topology: WorldTopology | None = None,
    goal: Sequence[int] | jax.Array = (0, 0, 0, 0, 0, 0),
    rules: Sequence[tuple[Sequence[int], Sequence[tuple[int, int]]]] = (),
    objects: Sequence[dict[str, Any]] = (),
    trial_steps: int = 150,
    num_trials: int = 3,
    rule_consume_frozen: Sequence[bool] = (),
    obs_rules_masked: jax.Array | None = None,
) -> TaskSpec:
    """Build a valid TaskSpec using only public M1 PyTrees and PoolConfig slices."""
    if topology is None:
        topology = make_flat_topology(cfg)

    goal_arr = jnp.asarray(goal, dtype=jnp.int32)
    rule_cond = np.zeros((cfg.max_rules, 6), dtype=np.int32)
    rule_spawns = np.zeros((cfg.max_rules, cfg.max_spawns_per_rule, 2), dtype=np.int32)
    rule_active = np.zeros((cfg.max_rules,), dtype=bool)
    consume_frozen = np.zeros((cfg.max_rules,), dtype=bool)
    masked = np.zeros((cfg.max_rules, 26), dtype=np.int32)

    for r_idx, (cond, spawns) in enumerate(rules):
        if r_idx >= cfg.max_rules:
            raise ValueError(f"Exceeded max_rules={cfg.max_rules}")
        rule_cond[r_idx, :6] = np.asarray(cond[:6], dtype=np.int32)
        rule_active[r_idx] = True
        for s_idx, (shp, col) in enumerate(spawns[: cfg.max_spawns_per_rule]):
            rule_spawns[r_idx, s_idx] = [int(shp), int(col)]
        if r_idx < len(rule_consume_frozen):
            consume_frozen[r_idx] = bool(rule_consume_frozen[r_idx])
        masked[r_idx] = encode_rule_row(cond, spawns)

    final_masked = jnp.asarray(masked) if obs_rules_masked is None else jnp.asarray(obs_rules_masked, dtype=jnp.int32)

    ruleset = RuleSet(
        goal=goal_arr,
        rule_cond=jnp.asarray(rule_cond),
        rule_spawns=jnp.asarray(rule_spawns),
        rule_active=jnp.asarray(rule_active),
        rule_consume_frozen=jnp.asarray(consume_frozen),
        obs_rules_masked=final_masked,
    )

    slice_map = {
        SHAPE_CUBE: list(range(*cfg.pool.cube_slice.indices(cfg.max_objects))),
        SHAPE_SPHERE: list(range(*cfg.pool.sphere_slice.indices(cfg.max_objects))),
        SHAPE_PYRAMID: list(range(*cfg.pool.pyramid_slice.indices(cfg.max_objects))),
        SHAPE_WALL: list(range(*cfg.pool.wall_slice.indices(cfg.max_objects))),
    }
    used_counts = {shp: 0 for shp in slice_map}

    init_pos = np.zeros((cfg.max_objects, 3), dtype=np.float32)
    init_shape = np.zeros((cfg.max_objects,), dtype=np.int32)
    init_color = np.zeros((cfg.max_objects,), dtype=np.int32)
    init_frozen = np.zeros((cfg.max_objects,), dtype=bool)
    init_active = np.zeros((cfg.max_objects,), dtype=bool)

    for obj in objects:
        shp = int(obj["shape"])
        col = int(obj["color"])
        pos = tuple(float(v) for v in obj["pos"])
        frozen = bool(obj.get("frozen", False))
        slots = slice_map[shp]
        idx_in_slice = used_counts[shp]
        if idx_in_slice >= len(slots):
            raise ValueError(f"Exceeded pool slice capacity for shape {shp}")
        slot = slots[idx_in_slice]
        used_counts[shp] += 1
        init_pos[slot] = pos
        init_shape[slot] = shp
        init_color[slot] = col
        init_frozen[slot] = frozen
        init_active[slot] = True

    return TaskSpec(
        topology=topology,
        rules=ruleset,
        init_obj_pos=jnp.asarray(init_pos),
        init_obj_shape=jnp.asarray(init_shape),
        init_obj_color=jnp.asarray(init_color),
        init_obj_frozen=jnp.asarray(init_frozen),
        init_obj_active=jnp.asarray(init_active),
        trial_steps=jnp.int32(trial_steps),
        num_trials=jnp.int32(num_trials),
    )


def first_slot_for_shape(cfg: EnvConfig, shape: int) -> int:
    """Return the first PoolConfig slot index for the given physical shape."""
    if shape == SHAPE_CUBE:
        return cfg.pool.cube_slice.start
    if shape == SHAPE_SPHERE:
        return cfg.pool.sphere_slice.start
    if shape == SHAPE_PYRAMID:
        return cfg.pool.pyramid_slice.start
    if shape == SHAPE_WALL:
        return cfg.pool.wall_slice.start
    raise ValueError(f"Unsupported object shape: {shape}")


def calibrate_pair_surface_offset(
    backend: PhysicsBackend,
    cfg: EnvConfig,
    shape_a: int,
    shape_b: int,
) -> float:
    """Calibrate sum-of-effective-radii between shape_a and shape_b via PhysicsBackend."""
    slot_a = first_slot_for_shape(cfg, shape_a)
    slot_b = first_slot_for_shape(cfg, shape_b)
    if slot_b == slot_a:
        slot_b = slot_a + 1

    sep = 4.0
    pos = np.zeros((cfg.max_objects, 3), dtype=np.float32)
    shp = np.zeros((cfg.max_objects,), dtype=np.int32)
    col = np.zeros((cfg.max_objects,), dtype=np.int32)
    act = np.zeros((cfg.max_objects,), dtype=bool)
    frz = np.zeros((cfg.max_objects,), dtype=bool)

    pos[slot_a] = [4.0, 8.25, 0.5]
    pos[slot_b] = [4.0 + sep, 8.25, 0.5]
    shp[slot_a] = shape_a
    shp[slot_b] = shape_b
    col[slot_a] = COLOR_PURPLE
    col[slot_b] = COLOR_YELLOW
    act[slot_a] = True
    act[slot_b] = True

    task = TaskSpec(
        topology=make_flat_topology(cfg),
        rules=RuleSet.zeros(cfg),
        init_obj_pos=jnp.asarray(pos),
        init_obj_shape=jnp.asarray(shp),
        init_obj_color=jnp.asarray(col),
        init_obj_frozen=jnp.asarray(frz),
        init_obj_active=jnp.asarray(act),
        trial_steps=jnp.int32(75),
        num_trials=jnp.int32(1),
    )
    phys = backend.init_physics(task, cfg)
    surf, _ = backend.get_object_distances(phys, task.init_obj_active)
    return sep - float(surf[slot_a, slot_b])


def infer_grid_transpose(topology: WorldTopology, cfg: EnvConfig) -> bool:
    """Detect whether grid_heights uses [y, x] (False) or [x, y] (True) indexing."""
    gh = np.asarray(topology.grid_heights, dtype=np.int32)
    h, w = gh.shape
    ts = cfg.tile_size
    bpos = np.asarray(topology.box_pos, dtype=np.float32)
    bsize = np.asarray(topology.box_size, dtype=np.float32)
    bact = np.asarray(topology.box_active, dtype=bool)

    def _matches(transpose: bool) -> int:
        hits = 0
        for r in range(h):
            for c in range(w):
                cx = (c + 0.5) * ts
                cy = (r + 0.5) * ts
                expected_z = float(gh[c, r] if transpose else gh[r, c]) * cfg.height_step
                for idx in range(len(bact)):
                    if not bact[idx]:
                        continue
                    dx = abs(cx - float(bpos[idx, 0]))
                    dy = abs(cy - float(bpos[idx, 1]))
                    top_z = float(bpos[idx, 2] + bsize[idx, 2])
                    if dx <= float(bsize[idx, 0]) + 1e-3 and dy <= float(bsize[idx, 1]) + 1e-3:
                        if abs(top_z - expected_z) <= 0.15:
                            hits += 1
                            break
        return hits

    hits_rc = _matches(False)
    hits_xy = _matches(True)
    return hits_xy > hits_rc


def _xy_to_rc(x: float, y: float, cfg: EnvConfig, gh_shape: tuple[int, int], transpose: bool) -> tuple[int, int]:
    h, w = gh_shape
    ix = int(np.clip(math.floor(x / cfg.tile_size), 0, w - 1))
    iy = int(np.clip(math.floor(y / cfg.tile_size), 0, h - 1))
    return (ix, iy) if transpose else (iy, ix)


def _rc_to_xy(rc: tuple[int, int], cfg: EnvConfig, transpose: bool) -> tuple[float, float]:
    r, c = rc
    if transpose:
        return ((r + 0.5) * cfg.tile_size, (c + 0.5) * cfg.tile_size)
    return ((c + 0.5) * cfg.tile_size, (r + 0.5) * cfg.tile_size)


def select_ramp_axis(
    topology: WorldTopology,
    idx: int,
    cfg: EnvConfig,
    transpose: bool | None = None,
) -> float | None:
    """Return the single active travel axis (yaw or yaw+pi/2) with |h_a - h_b| == 1."""
    if transpose is None:
        transpose = infer_grid_transpose(topology, cfg)
    gh = np.asarray(topology.grid_heights, dtype=np.int32)
    cx = float(topology.ramp_pos[idx, 0])
    cy = float(topology.ramp_pos[idx, 1])
    yaw = float(topology.ramp_yaw[idx])
    half_len = max(float(topology.ramp_size[idx, 0]), float(topology.ramp_size[idx, 1]), cfg.tile_size * 0.5)
    step = half_len + 0.25 * cfg.tile_size
    ax, ay = cfg.arena_size_xy

    for angle in (yaw, yaw + math.pi * 0.5):
        dx = math.cos(angle) * step
        dy = math.sin(angle) * step
        ax0, ay0 = cx - dx, cy - dy
        bx0, by0 = cx + dx, cy + dy
        if not (0.0 <= ax0 < ax and 0.0 <= ay0 < ay and 0.0 <= bx0 < ax and 0.0 <= by0 < ay):
            continue
        rc_a = _xy_to_rc(ax0, ay0, cfg, gh.shape, transpose)
        rc_b = _xy_to_rc(bx0, by0, cfg, gh.shape, transpose)
        if rc_a != rc_b and abs(int(gh[rc_a]) - int(gh[rc_b])) == 1:
            return angle
    return None


def _ramp_connected_pairs(
    topology: WorldTopology,
    cfg: EnvConfig,
    transpose: bool,
) -> set[tuple[tuple[int, int], tuple[int, int]]]:
    """Infer bidirectional ramp-connected grid tile pairs from active ramps."""
    gh = np.asarray(topology.grid_heights, dtype=np.int32)
    rpos = np.asarray(topology.ramp_pos, dtype=np.float32)
    rsize = np.asarray(topology.ramp_size, dtype=np.float32)
    ract = np.asarray(topology.ramp_active, dtype=bool)
    edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()

    for idx in range(len(ract)):
        if not ract[idx]:
            continue
        angle = select_ramp_axis(topology, idx, cfg, transpose=transpose)
        if angle is None:
            continue
        cx, cy = float(rpos[idx, 0]), float(rpos[idx, 1])
        half_len = max(float(rsize[idx, 0]), float(rsize[idx, 1]), cfg.tile_size * 0.5)
        step = half_len + 0.25 * cfg.tile_size
        dx = math.cos(angle) * step
        dy = math.sin(angle) * step
        rc_a = _xy_to_rc(cx - dx, cy - dy, cfg, gh.shape, transpose)
        rc_b = _xy_to_rc(cx + dx, cy + dy, cfg, gh.shape, transpose)
        rc_mid = _xy_to_rc(cx, cy, cfg, gh.shape, transpose)
        if rc_a != rc_b:
            for p, q in ((rc_a, rc_b), (rc_a, rc_mid), (rc_mid, rc_b)):
                edges.add((p, q))
                edges.add((q, p))
    return edges


def bfs_reachable_tiles(
    topology: WorldTopology,
    cfg: EnvConfig,
    start_rc: tuple[int, int] | None = None,
) -> set[tuple[int, int]]:
    """Independent reference directed BFS over 11x11 grid + ramps + drop-offs."""
    gh = np.asarray(topology.grid_heights, dtype=np.int32)
    h, w = gh.shape
    transpose = infer_grid_transpose(topology, cfg)
    if start_rc is None:
        sp = np.asarray(topology.spawn_pos, dtype=np.float32)
        start_rc = _xy_to_rc(float(sp[0]), float(sp[1]), cfg, gh.shape, transpose)

    ramp_edges = _ramp_connected_pairs(topology, cfg, transpose)
    visited: set[tuple[int, int]] = {start_rc}
    q: deque[tuple[int, int]] = deque([start_rc])

    while q:
        r, c = q.popleft()
        h_cur = int(gh[r, c])
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            nxt = (nr, nc)
            if nxt in visited:
                continue
            h_nxt = int(gh[nr, nc])
            # Walkable if same level, one-way drop-off (h_cur > h_nxt), or ramp-connected
            if h_nxt <= h_cur or ((r, c), nxt) in ramp_edges:
                visited.add(nxt)
                q.append(nxt)
    return visited


def is_xy_reachable(
    topology: WorldTopology,
    xy: tuple[float, float],
    cfg: EnvConfig,
    start_rc: tuple[int, int] | None = None,
) -> bool:
    """Return True iff the grid tile containing xy is reachable from spawn (or start_rc)."""
    gh = np.asarray(topology.grid_heights, dtype=np.int32)
    transpose = infer_grid_transpose(topology, cfg)
    target_rc = _xy_to_rc(float(xy[0]), float(xy[1]), cfg, gh.shape, transpose)
    reachable = bfs_reachable_tiles(topology, cfg, start_rc=start_rc)
    return target_rc in reachable


def bfs_tile_waypoints(
    topology: WorldTopology,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    cfg: EnvConfig,
    *,
    avoid_dropoff: bool = False,
) -> list[tuple[float, float]]:
    """Find shortest tile-center path via directed BFS over WorldTopology."""
    gh = np.asarray(topology.grid_heights, dtype=np.int32)
    h, w = gh.shape
    transpose = infer_grid_transpose(topology, cfg)
    start_rc = _xy_to_rc(start_xy[0], start_xy[1], cfg, gh.shape, transpose)
    goal_rc = _xy_to_rc(goal_xy[0], goal_xy[1], cfg, gh.shape, transpose)
    if start_rc == goal_rc:
        return [goal_xy]

    ramp_edges = _ramp_connected_pairs(topology, cfg, transpose)
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start_rc: None}
    q: deque[tuple[int, int]] = deque([start_rc])

    while q:
        r, c = q.popleft()
        if (r, c) == goal_rc:
            break
        h_cur = int(gh[r, c])
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            nxt = (nr, nc)
            if nxt in parent:
                continue
            h_nxt = int(gh[nr, nc])
            same_or_ramp = (h_nxt == h_cur) or (((r, c), nxt) in ramp_edges)
            allowed = same_or_ramp if avoid_dropoff else (h_nxt <= h_cur or (((r, c), nxt) in ramp_edges))
            if allowed:
                parent[nxt] = (r, c)
                q.append(nxt)

    if goal_rc not in parent:
        return [goal_xy]

    path_rc: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = goal_rc
    while cur is not None:
        path_rc.append(cur)
        cur = parent[cur]
    path_rc.reverse()
    waypoints = [_rc_to_xy(rc, cfg, transpose) for rc in path_rc[1:-1]]
    waypoints.append(goal_xy)
    return waypoints


def normalize_probe_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def resolve_probe_name(
    aliases: Sequence[str],
    available_names: Sequence[str],
) -> str:
    """Resolve a canonical Table F.1 probe name against list_probe_tasks()."""
    norm_map = {normalize_probe_name(n): n for n in available_names}
    norm_aliases = [normalize_probe_name(a) for a in aliases]
    for a in norm_aliases:
        if a in norm_map:
            return norm_map[a]
    for a in norm_aliases:
        matches = [orig for norm, orig in norm_map.items() if a in norm or norm in a]
        if len(matches) == 1:
            return matches[0]
    raise AssertionError(
        f"Probe aliases {list(aliases)!r} not found in available probes: {list(available_names)!r}"
    )


def get_compiled_env(cfg: EnvConfig):
    """Return cached (env, jit_reset_episode, jit_reset_trial, jit_step) per EnvConfig."""
    if cfg not in _COMPILED_ENV_CACHE:
        import xland_jax.env as env_mod

        env = env_mod.XLandEnv(cfg)
        _COMPILED_ENV_CACHE[cfg] = (
            env,
            jax.jit(env.reset_episode),
            jax.jit(env.reset_trial),
            jax.jit(env.step),
        )
    return _COMPILED_ENV_CACHE[cfg]


def get_compiled_topology_gen(worldgen_mod, split: str, cfg: EnvConfig):
    """Return a cached jax.jit topology generator for (worldgen_mod, split, cfg)."""
    key = (id(worldgen_mod), str(split), cfg)
    if key not in _COMPILED_TOPO_CACHE:
        _COMPILED_TOPO_CACHE[key] = jax.jit(
            lambda k: worldgen_mod.generate_topology(k, split=split, cfg=cfg)
        )
    return _COMPILED_TOPO_CACHE[key]


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def calibrate_kinematics(cfg: EnvConfig) -> dict[str, float]:
    """Self-calibrate forward yaw axis, turn sign, and pitch sign from 1-step flat rollouts."""
    _, jit_reset_episode, _, jit_step = get_compiled_env(cfg)
    task = make_custom_task(cfg, trial_steps=75, num_trials=1)
    state, _ = jit_reset_episode(jax.random.PRNGKey(0), task)

    p0 = np.asarray(state.physics_state.player_pos[0], dtype=np.float32)
    yaw0 = float(state.player_yaw)
    pitch0 = float(state.player_pitch)
    s_fwd, _, _, _, _ = jit_step(state, make_action(move_fb=1))
    p1 = np.asarray(s_fwd.physics_state.player_pos[0], dtype=np.float32)
    dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
    move_angle = math.atan2(dy, dx) if (dx * dx + dy * dy) > 1e-8 else yaw0
    fwd_yaw_offset = _wrap_angle(move_angle - yaw0)

    s_turn, _, _, _, _ = jit_step(state, make_action(turn_yaw=4))
    dyaw = _wrap_angle(float(s_turn.player_yaw) - yaw0)
    yaw_turn_sign = 1.0 if dyaw >= 0.0 else -1.0

    s_pitch, _, _, _, _ = jit_step(state, make_action(look_pitch=2))
    dpitch = float(s_pitch.player_pitch) - pitch0
    pitch_sign = 1.0 if dpitch >= 0.0 else -1.0
    return {
        "fwd_yaw_offset": fwd_yaw_offset,
        "yaw_turn_sign": yaw_turn_sign,
        "pitch_sign": pitch_sign,
        "fast_turn_rad": max(abs(dyaw), 0.05),
        "step_dist": max(math.hypot(dx, dy), 0.05),
    }


def find_objects(
    state: EnvState,
    shape: int | None = None,
    color: int | None = None,
    *,
    active_only: bool = True,
    unfrozen_only: bool = False,
) -> list[int]:
    """Return slot indices matching shape/color/active/frozen criteria."""
    act = np.asarray(state.obj_active, dtype=bool)
    shp = np.asarray(state.obj_shape, dtype=np.int32)
    col = np.asarray(state.obj_color, dtype=np.int32)
    frz = np.asarray(state.obj_frozen, dtype=bool)
    out: list[int] = []
    for idx in range(len(act)):
        if active_only and not act[idx]:
            continue
        if unfrozen_only and frz[idx]:
            continue
        if shape is not None and int(shp[idx]) != int(shape):
            continue
        if color is not None and int(col[idx]) != int(color):
            continue
        out.append(idx)
    return out


def step_steer_toward(
    state: EnvState,
    target_xy: tuple[float, float],
    kinematics: dict[str, float],
    *,
    move_fb: int = 1,
    look_pitch: int = 1,
    interact: int = 0,
    align_thresh: float = 0.35,
) -> jax.Array:
    """Choose a discrete action steering the player toward target_xy."""
    px, py = float(state.physics_state.player_pos[0, 0]), float(state.physics_state.player_pos[0, 1])
    desired_move_angle = math.atan2(target_xy[1] - py, target_xy[0] - px)
    cur_move_angle = float(state.player_yaw) + kinematics["fwd_yaw_offset"]
    err = _wrap_angle(desired_move_angle - cur_move_angle)

    sign = kinematics["yaw_turn_sign"]
    # Choose turn action that shifts player_yaw toward desired_move_angle
    if abs(err) < 0.08:
        turn = 2
    elif abs(err) < 0.25:
        turn = 3 if (err * sign > 0) else 1
    else:
        turn = 4 if (err * sign > 0) else 0

    fb = move_fb if abs(err) <= align_thresh else 0
    lp = look_pitch
    if lp == 1:
        pitch = float(state.player_pitch)
        pitch_sign = kinematics.get("pitch_sign", 1.0)
        if pitch > 0.15:
            lp = 0 if pitch_sign > 0 else 2
        elif pitch < -0.15:
            lp = 2 if pitch_sign > 0 else 0
    return make_action(move_fb=fb, turn_yaw=turn, look_pitch=lp, interact=interact)


def step_look_at(
    state: EnvState,
    target_xyz: tuple[float, float, float],
    kinematics: dict[str, float],
    *,
    interact: int = 0,
    move_fb: int = 0,
    cfg: EnvConfig | None = None,
    eye_height_offset: float = 0.35,
) -> jax.Array:
    """Choose a discrete action turning yaw & pitch toward target_xyz."""
    px, py, pz = (
        float(state.physics_state.player_pos[0, 0]),
        float(state.physics_state.player_pos[0, 1]),
        float(state.physics_state.player_pos[0, 2]),
    )
    eye_offset = float(cfg.render.eye_height_offset) if cfg is not None else float(eye_height_offset)
    dx = target_xyz[0] - px
    dy = target_xyz[1] - py
    dz = target_xyz[2] - (pz + eye_offset)
    horiz = max(math.hypot(dx, dy), 1e-4)
    desired_angle = math.atan2(dy, dx)
    cur_angle = float(state.player_yaw) + kinematics["fwd_yaw_offset"]
    err = _wrap_angle(desired_angle - cur_angle)
    sign = kinematics["yaw_turn_sign"]
    if abs(err) < 0.08:
        turn = 2
    elif abs(err) < 0.25:
        turn = 3 if (err * sign > 0) else 1
    else:
        turn = 4 if (err * sign > 0) else 0

    desired_pitch = math.atan2(dz, horiz)
    pitch_err = desired_pitch - float(state.player_pitch)
    pitch_sign = kinematics.get("pitch_sign", 1.0)
    if abs(pitch_err) < 0.10:
        pitch = 1
    elif pitch_err * pitch_sign > 0:
        pitch = 2
    else:
        pitch = 0
    fb = move_fb if abs(err) <= 0.35 else 0
    return make_action(move_fb=fb, turn_yaw=turn, look_pitch=pitch, interact=interact)


def navigate_and_grab(
    jit_step,
    state: EnvState,
    obs: Observation,
    target_idx: int,
    kinematics: dict[str, float],
    cfg: EnvConfig,
    *,
    max_steps: int = 100,
    avoid_dropoff: bool = False,
) -> tuple[EnvState, Observation]:
    """Steer to target_idx and grab it with interact=1."""
    for _ in range(max_steps):
        if int(state.held_obj_idx) == target_idx:
            break
        if not bool(state.obj_active[target_idx]):
            break
        if int(state.held_obj_idx) >= 0:
            state, obs, _, trial_done, _ = jit_step(state, make_action(interact=2))
            if bool(trial_done):
                break
            continue
        p_xy = (
            float(state.physics_state.player_pos[0, 0]),
            float(state.physics_state.player_pos[0, 1]),
        )
        t_pos = np.asarray(state.physics_state.obj_pos[target_idx], dtype=np.float32)
        t_xy = (float(t_pos[0]), float(t_pos[1]))
        dist = math.hypot(t_xy[0] - p_xy[0], t_xy[1] - p_xy[1])
        if dist <= min(cfg.max_reach * 0.75, 1.8):
            act = step_look_at(
                state,
                (float(t_pos[0]), float(t_pos[1]), float(t_pos[2])),
                kinematics,
                interact=1,
                move_fb=1 if dist > 1.15 else 0,
                cfg=cfg,
            )
        else:
            wps = bfs_tile_waypoints(state.task.topology, p_xy, t_xy, cfg, avoid_dropoff=avoid_dropoff)
            wp = wps[0]
            if len(wps) > 1 and math.hypot(wp[0] - p_xy[0], wp[1] - p_xy[1]) < 0.65:
                wp = wps[1]
            act = step_steer_toward(state, wp, kinematics, move_fb=1, interact=0)
        state, obs, _, trial_done, _ = jit_step(state, act)
        if bool(trial_done):
            break
    return state, obs


def navigate_to_xy(
    jit_step,
    state: EnvState,
    obs: Observation,
    target_xy: tuple[float, float],
    kinematics: dict[str, float],
    cfg: EnvConfig,
    *,
    stop_dist: float = 0.6,
    max_steps: int = 90,
    avoid_dropoff: bool = False,
) -> tuple[EnvState, Observation]:
    """Steer player toward target_xy along BFS waypoints."""
    for _ in range(max_steps):
        p_xy = (
            float(state.physics_state.player_pos[0, 0]),
            float(state.physics_state.player_pos[0, 1]),
        )
        if math.hypot(target_xy[0] - p_xy[0], target_xy[1] - p_xy[1]) <= stop_dist:
            break
        wps = bfs_tile_waypoints(state.task.topology, p_xy, target_xy, cfg, avoid_dropoff=avoid_dropoff)
        wp = wps[0]
        if len(wps) > 1 and math.hypot(wp[0] - p_xy[0], wp[1] - p_xy[1]) < 0.65:
            wp = wps[1]
        act = step_steer_toward(state, wp, kinematics, move_fb=1)
        state, obs, _, trial_done, _ = jit_step(state, act)
        if bool(trial_done):
            break
    return state, obs


def run_bring_pair_together(
    jit_step,
    state: EnvState,
    obs: Observation,
    idx_a: int,
    idx_b: int,
    kinematics: dict[str, float],
    cfg: EnvConfig,
    *,
    mode: str = "carry",
    max_steps: int = 160,
    avoid_dropoff: bool = False,
) -> tuple[EnvState, Observation]:
    """Bring active object idx_a into contact/near idx_b via carry or body-push."""
    if mode == "carry":
        state, obs = navigate_and_grab(
            jit_step, state, obs, idx_a, kinematics, cfg, max_steps=max_steps // 2, avoid_dropoff=avoid_dropoff
        )
        for _ in range(max_steps // 2):
            if not (bool(state.obj_active[idx_a]) and bool(state.obj_active[idx_b])):
                break
            pb = np.asarray(state.physics_state.obj_pos[idx_b], dtype=np.float32)
            pa = np.asarray(state.physics_state.obj_pos[idx_a], dtype=np.float32)
            d_ab = float(np.linalg.norm(pa[:2] - pb[:2]))
            dz_ab = abs(float(pa[2] - pb[2]))
            if int(state.held_obj_idx) == idx_a and d_ab <= 0.62 and dz_ab <= 0.48:
                state, obs, _, trial_done, _ = jit_step(state, make_action(interact=2))
                for _ in range(5):
                    if bool(trial_done) or not (bool(state.obj_active[idx_a]) and bool(state.obj_active[idx_b])):
                        break
                    state, obs, _, trial_done, _ = jit_step(state, IDLE_ACTION)
                break
            p_xy = (
                float(state.physics_state.player_pos[0, 0]),
                float(state.physics_state.player_pos[0, 1]),
            )
            if int(state.held_obj_idx) != idx_a:
                if int(state.held_obj_idx) >= 0:
                    act = make_action(interact=2)
                else:
                    dist_a = math.hypot(float(pa[0]) - p_xy[0], float(pa[1]) - p_xy[1])
                    if dist_a <= min(cfg.max_reach * 0.75, 1.8):
                        act = step_look_at(
                            state,
                            (float(pa[0]), float(pa[1]), float(pa[2])),
                            kinematics,
                            interact=1,
                            move_fb=1 if dist_a > 1.15 else 0,
                            cfg=cfg,
                        )
                    else:
                        wps = bfs_tile_waypoints(
                            state.task.topology, p_xy, (float(pa[0]), float(pa[1])), cfg, avoid_dropoff=avoid_dropoff
                        )
                        wp = wps[0]
                        if len(wps) > 1 and math.hypot(wp[0] - p_xy[0], wp[1] - p_xy[1]) < 0.65:
                            wp = wps[1]
                        act = step_steer_toward(state, wp, kinematics, move_fb=1, interact=0)
            else:
                d_pb = math.hypot(float(pb[0]) - p_xy[0], float(pb[1]) - p_xy[1])
                if d_pb <= 1.75:
                    should_walk = d_ab > 0.60 and (dz_ab <= 0.48 or d_pb > 1.35)
                    act = step_look_at(
                        state,
                        (float(pb[0]), float(pb[1]), float(pb[2])),
                        kinematics,
                        interact=1,
                        move_fb=1 if should_walk else 0,
                        cfg=cfg,
                    )
                else:
                    wps = bfs_tile_waypoints(
                        state.task.topology, p_xy, (float(pb[0]), float(pb[1])), cfg, avoid_dropoff=avoid_dropoff
                    )
                    wp = wps[0]
                    if len(wps) > 1 and math.hypot(wp[0] - p_xy[0], wp[1] - p_xy[1]) < 0.65:
                        wp = wps[1]
                    act = step_steer_toward(state, wp, kinematics, move_fb=1, interact=1)
            state, obs, _, trial_done, _ = jit_step(state, act)
            if bool(trial_done):
                break
        return state, obs

    # Body-push mode (never grabs)
    for _ in range(max_steps):
        if not (bool(state.obj_active[idx_a]) and bool(state.obj_active[idx_b])):
            break
        pa = np.asarray(state.physics_state.obj_pos[idx_a], dtype=np.float32)
        pb = np.asarray(state.physics_state.obj_pos[idx_b], dtype=np.float32)
        vec = pb[:2] - pa[:2]
        dist = float(np.linalg.norm(vec))
        if dist <= 0.7:
            break
        unit = vec / max(dist, 1e-6)
        # Stand slightly behind idx_a relative to idx_b and walk through idx_a
        p_xy = (
            float(state.physics_state.player_pos[0, 0]),
            float(state.physics_state.player_pos[0, 1]),
        )
        behind = (float(pa[0] - 0.7 * unit[0]), float(pa[1] - 0.7 * unit[1]))
        d_behind = math.hypot(behind[0] - p_xy[0], behind[1] - p_xy[1])
        target = (float(pb[0]), float(pb[1])) if d_behind < 0.55 else behind
        act = step_steer_toward(state, target, kinematics, move_fb=1, interact=0)
        state, obs, _, trial_done, _ = jit_step(state, act)
        if bool(trial_done):
            break
    return state, obs


def plan_constructive_chain(task: TaskSpec) -> list[int]:
    """Opaque-box backward subgraph + topological sort over TaskSpec.rules."""
    goal = np.asarray(task.rules.goal, dtype=np.int32)
    r_cond = np.asarray(task.rules.rule_cond, dtype=np.int32)
    r_spawns = np.asarray(task.rules.rule_spawns, dtype=np.int32)
    r_act = np.asarray(task.rules.rule_active, dtype=bool)

    wanted_types: set[tuple[int, int]] = set()
    for s_idx, c_idx in ((2, 3), (4, 5)):
        s, c = int(goal[s_idx]), int(goal[c_idx])
        if s not in (SHAPE_NONE, SHAPE_PLAYER, SHAPE_PLAYER_1, 6):
            wanted_types.add((s, c))

    # Precompute condition & non-empty spawn types for active constructive rules
    cond_types: dict[int, set[tuple[int, int]]] = {}
    spawn_types: dict[int, set[tuple[int, int]]] = {}
    for r_idx in range(len(r_act)):
        if not r_act[r_idx]:
            continue
        spawns = {
            (int(r_spawns[r_idx, k, 0]), int(r_spawns[r_idx, k, 1]))
            for k in range(r_spawns.shape[1])
            if int(r_spawns[r_idx, k, 0]) != SHAPE_NONE
        }
        if not spawns:
            continue
        c = r_cond[r_idx]
        conds: set[tuple[int, int]] = set()
        for s_i, c_i in ((2, 3), (4, 5)):
            cs, cc = int(c[s_i]), int(c[c_i])
            if cs not in (SHAPE_NONE, SHAPE_PLAYER, SHAPE_PLAYER_1, 6):
                conds.add((cs, cc))
        cond_types[r_idx] = conds
        spawn_types[r_idx] = spawns

    # 1. Collect relevant constructive rule subgraph backward from wanted_types
    relevant_rules: set[int] = set()
    visited_types: set[tuple[int, int]] = set(wanted_types)
    frontier = deque(sorted(wanted_types))
    while frontier:
        target_type = frontier.popleft()
        for r_idx, spawns in spawn_types.items():
            if target_type in spawns and r_idx not in relevant_rules:
                relevant_rules.add(r_idx)
                for ct in sorted(cond_types[r_idx]):
                    if ct not in visited_types:
                        visited_types.add(ct)
                        frontier.append(ct)

    if not relevant_rules:
        return []

    # 2. Build producer -> consumer DAG edges among relevant_rules & run Kahn's topological sort
    adj: dict[int, set[int]] = {r: set() for r in relevant_rules}
    in_deg: dict[int, int] = {r: 0 for r in relevant_rules}
    for r_prod in relevant_rules:
        for r_cons in relevant_rules:
            if r_prod == r_cons:
                continue
            if spawn_types[r_prod] & cond_types[r_cons]:
                if r_cons not in adj[r_prod]:
                    adj[r_prod].add(r_cons)
                    in_deg[r_cons] += 1

    heap: list[int] = [r for r in relevant_rules if in_deg[r] == 0]
    heapq.heapify(heap)
    ordered: list[int] = []
    remaining = set(relevant_rules)

    while remaining:
        while heap:
            u = heapq.heappop(heap)
            if u not in remaining:
                continue
            remaining.remove(u)
            ordered.append(u)
            for v in sorted(adj[u]):
                if v in remaining:
                    in_deg[v] -= 1
                    if in_deg[v] == 0:
                        heapq.heappush(heap, v)
        if remaining:
            # Fallback cycle breaker (if a hand-authored task contains a reversible cycle)
            u = min(remaining, key=lambda r: (in_deg[r], r))
            heapq.heappush(heap, u)

    return ordered


def discover_ws_route(play_server_mod) -> str:
    """Discover the WebSocket route path from FastAPI app.routes (default '/ws')."""
    app = getattr(play_server_mod, "app", None)
    if app is None and callable(getattr(play_server_mod, "create_app", None)):
        app = play_server_mod.create_app()
    if app is not None:
        for route in getattr(app, "routes", ()):
            path = getattr(route, "path", "")
            cls_name = type(route).__name__.lower()
            if "websocket" in cls_name or path.endswith("/ws"):
                return path or "/ws"
    return "/ws"


def http_to_ws_url(base_url: str, ws_path: str) -> str:
    ws_base = base_url.replace("http://", "ws://", 1).replace("https://", "wss://", 1)
    if not ws_path.startswith("/"):
        ws_path = "/" + ws_path
    return ws_base + ws_path


def extract_hud(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize HUD dict whether server sends fields nested in 'hud' or top-level."""
    hud = payload.get("hud")
    if isinstance(hud, dict):
        merged = dict(payload)
        merged.update(hud)
        return merged
    return payload


def decode_ws_frame(payload: dict[str, Any]) -> np.ndarray:
    """Decode RGB image from WebSocket JSON payload into uint8 (H, W, 3) ndarray."""
    from PIL import Image

    raw = payload.get("frame_b64")
    if raw is None:
        raw = payload.get("frame")
    if raw is None:
        raw = payload.get("image")
    assert raw is not None, f"WebSocket payload missing frame data: keys={list(payload.keys())}"

    if isinstance(raw, list):
        arr = np.asarray(raw, dtype=np.uint8)
        assert arr.ndim == 3 and arr.shape[2] == 3
        return arr

    if isinstance(raw, str):
        if "," in raw and raw.startswith("data:"):
            raw = raw.split(",", 1)[1]
        data = base64.b64decode(raw)
        img = Image.open(io.BytesIO(data)).convert("RGB")
        return np.asarray(img, dtype=np.uint8)

    raise AssertionError(f"Unsupported WebSocket frame type: {type(raw)}")


def ws_recv_json(ws, timeout: float = 10.0) -> dict[str, Any]:
    raw = ws.recv(timeout=timeout)
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    data = json.loads(raw)
    assert isinstance(data, dict)
    return data


def ws_send_and_recv(ws, message: dict[str, Any], timeout: float = 10.0) -> dict[str, Any]:
    ws.send(json.dumps(message))
    return ws_recv_json(ws, timeout=timeout)
