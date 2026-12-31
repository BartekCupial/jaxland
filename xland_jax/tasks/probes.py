"""Table F.1 single-agent probe tasks and closed-loop scripted verification policies.

Implements all 30 Table F.1 single-agent probe tasks from XLand 2.0
(``arXiv:2301.07608``), canonical/alias name normalization, pure-JAX
``TaskSpec`` construction aligned with ``PoolConfig`` and ``greedy_mesh_terrain``,
and closed-loop physics+rule verification helpers (with lazy physics import).
"""

from __future__ import annotations

from collections import deque
import dataclasses
import heapq
import math
import re
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from xland_jax.config import EnvConfig, PoolConfig, RenderConfig
from xland_jax.rules import (
    apply_production_rules_with_masks,
    encode_rules_unmasked,
    evaluate_goal,
    get_shape_half_extents,
    mask_rules_explicit,
)
from xland_jax.types import (
    COLOR_BLACK,
    COLOR_NONE,
    COLOR_PURPLE,
    COLOR_YELLOW,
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
    EnvState,
    Observation,
    PhysicsState,
    RuleSet,
    TaskSpec,
    WorldTopology,
)
from xland_jax.worldgen import cell_to_world_pos, greedy_mesh_terrain
from xland_jax.worldgen.greedy_mesh import (
    INACTIVE_Z_SENTINEL,
    extract_ramp_grid,
    extract_wall_mask,
)

# =============================================================================
# Canonical Probe Catalogue (30 Table F.1 Single-Agent Probes)
# =============================================================================
PROBE_NAMES: tuple[str, ...] = (
    "wrong_pair_disappears",
    "wrong_pair_disappears_partial_hiding",
    "irreversible_production",
    "irreversible_production_all_rules_visible",
    "push_dont_lift",
    "push_dont_lift_with_distractors",
    "spacer_tool",
    "transform_to_transport",
    "small_workstation",
    "small_workstation_all_rules_visible",
    "crafting_pyramid",
    "crafting_tree_all_rules_visible",
    "crafting_tree_hidden_shortcut",
    "antimatter",
    "antimatter_with_creation",
    "pyramid_in_a_haystack",
    "protect_the_egg",
    "3_spheres_jumbled",
    "two_doors",
    "same_signature_match_colours",
    "same_signature_three_steps",
    "same_signature_two_dead_ends",
    "same_signature_destroy_to_protect",
    "dont_act",
    "dont_peek",
    "navigation_find_the_cube",
    "navigation_find_the_cube_with_teaser",
    "navigation_hold_up_high",
    "object_permanence_yellow_cube",
    "object_permanence_black_cube",
)

# Extra synthetic exploit-hunt probes closing Table F.1 predicate/mechanic gaps
# (frozen anchors + touching(obj, obj) goal, and positive see(player, obj) goal).
EXTRA_EXPLOIT_PROBES: tuple[str, ...] = (
    "frozen_anchor_goal",
    "positive_see_goal",
)

_PROBE_ALIASES: dict[str, str] = {
    "three_spheres_jumbled": "3_spheres_jumbled",
    "wrong_pair_disappears_partial": "wrong_pair_disappears_partial_hiding",
    "push_do_not_lift": "push_dont_lift",
    "push_do_not_lift_with_distractors": "push_dont_lift_with_distractors",
    "do_not_act": "dont_act",
    "do_not_peek": "dont_peek",
    "same_signature_match_colors": "same_signature_match_colours",
}

_TURN_YAW_DELTAS = (-0.22, -0.08, 0.0, 0.08, 0.22)
_LOOK_PITCH_DELTAS = (-0.18, 0.0, 0.18)


def normalize_probe_name(name: str) -> str:
    """Normalize a human-readable or snake_case probe name to canonical snake_case."""
    cleaned = name.strip().lower().replace("'", "").replace("\u2019", "")
    norm = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
    canonical = _PROBE_ALIASES.get(norm, norm)
    if canonical not in PROBE_NAMES and canonical not in EXTRA_EXPLOIT_PROBES:
        raise KeyError(f"Unknown probe task: {name!r}")
    return canonical


def list_probe_tasks() -> list[str]:
    """Return the ordered list of all 30 canonical Table F.1 probe task names."""
    return list(PROBE_NAMES)


# =============================================================================
# Shared Probe Topology & Pool-Aligned Task Construction Helpers
# =============================================================================
def _clamp_rc(r: int, c: int, cfg: EnvConfig) -> tuple[int, int]:
    h_cells, w_cells = cfg.grid_size
    if (h_cells, w_cells) == (11, 11):
        return (max(0, min(r, 10)), max(0, min(c, 10)))
    sr = int(round(r * (h_cells - 1) / 10.0))
    sc = int(round(c * (w_cells - 1) / 10.0))
    return (max(0, min(sr, h_cells - 1)), max(0, min(sc, w_cells - 1)))


def _make_topology(
    cfg: EnvConfig,
    spawn_rc: tuple[int, int],
    *,
    heights: np.ndarray | None = None,
    wall_mask: np.ndarray | None = None,
    ramp_grid: np.ndarray | None = None,
) -> WorldTopology:
    h_cells, w_cells = cfg.grid_size
    if heights is None:
        gh = np.zeros((h_cells, w_cells), dtype=np.int32)
    else:
        gh = np.asarray(heights, dtype=np.int32)
    wm = (
        np.zeros((h_cells, w_cells), dtype=bool)
        if wall_mask is None
        else np.asarray(wall_mask, dtype=bool)
    )
    rg = (
        np.zeros((h_cells, w_cells), dtype=np.int32)
        if ramp_grid is None
        else np.asarray(ramp_grid, dtype=np.int32)
    )
    mesh = greedy_mesh_terrain(
        jnp.asarray(gh, dtype=jnp.int32),
        wall_mask=jnp.asarray(wm, dtype=jnp.bool_),
        ramp_grid=jnp.asarray(rg, dtype=jnp.int32),
        cfg=cfg,
    )
    sr, sc = _clamp_rc(spawn_rc[0], spawn_rc[1], cfg)
    spawn_pos = cell_to_world_pos(
        (sr, sc),
        jnp.asarray(gh, dtype=jnp.int32),
        cfg=cfg,
        z_offset=0.5 * cfg.player_height,
    )
    return WorldTopology(
        grid_heights=jnp.asarray(gh, dtype=jnp.int32),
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


def _obj_rest_z(shape: int) -> float:
    return float(get_shape_half_extents(shape)[2])


def _build_probe_task(
    cfg: EnvConfig,
    topology: WorldTopology,
    objects: Sequence[tuple[Any, ...]],
    goal: tuple[int, int, int, int, int, int],
    rules_spec: Sequence[
        tuple[tuple[int, int, int, int, int, int], Sequence[tuple[int, int]]]
    ],
    *,
    trial_steps: int,
    num_trials: int,
    hiding: str = "full",
    hidden_rule_mask: Sequence[bool] | None = None,
    hidden_obj_pairs: Sequence[tuple[int, int]] | None = None,
) -> TaskSpec:
    """Build a ``TaskSpec`` obeying ``cfg.pool.slot_shapes()`` and ``RuleSet`` contracts."""
    n_obj = cfg.max_objects
    max_rules = cfg.max_rules
    max_spawns = cfg.max_spawns_per_rule
    slot_shapes = np.asarray(cfg.pool.slot_shapes(), dtype=np.int32)
    gh = np.asarray(topology.grid_heights, dtype=np.int32)
    h_cells, w_cells = cfg.grid_size

    init_pos = np.tile(
        np.array([[0.0, 0.0, INACTIVE_Z_SENTINEL]], dtype=np.float32), (n_obj, 1)
    )
    init_color = np.zeros((n_obj,), dtype=np.int32)
    init_frozen = np.zeros((n_obj,), dtype=bool)
    init_active = np.zeros((n_obj,), dtype=bool)

    for obj_item in objects:
        if len(obj_item) == 6:
            shape, color, rc, offset_xy, frozen, z_extra = obj_item
        else:
            shape, color, rc, offset_xy, frozen = obj_item
            z_extra = 0.0
        free_slots = np.flatnonzero((~init_active) & (slot_shapes == int(shape)))
        if len(free_slots) == 0:
            raise ValueError(
                f"PoolConfig has insufficient slots for shape={shape}; "
                f"slots={cfg.pool}"
            )
        idx = int(free_slots[0])
        r, c = _clamp_rc(rc[0], rc[1], cfg)
        x = (c + 0.5) * float(cfg.tile_size) + float(offset_xy[0])
        y = (r + 0.5) * float(cfg.tile_size) + float(offset_xy[1])
        x = max(0.35, min(x, w_cells * float(cfg.tile_size) - 0.35))
        y = max(0.35, min(y, h_cells * float(cfg.tile_size) - 0.35))
        z = float(gh[r, c]) * float(cfg.height_step) + _obj_rest_z(int(shape)) + float(z_extra)

        init_pos[idx] = [x, y, z]
        init_color[idx] = int(color)
        init_frozen[idx] = bool(frozen)
        init_active[idx] = True

    rule_cond = np.zeros((max_rules, 6), dtype=np.int32)
    rule_spawns = np.zeros((max_rules, max_spawns, 2), dtype=np.int32)
    rule_active = np.zeros((max_rules,), dtype=bool)
    for r_idx, (cond, spawns) in enumerate(rules_spec):
        if r_idx >= max_rules:
            break
        rule_cond[r_idx] = np.asarray(cond, dtype=np.int32)
        for s_idx, sp in enumerate(spawns):
            if s_idx >= max_spawns:
                break
            rule_spawns[r_idx, s_idx] = np.asarray(sp, dtype=np.int32)
        rule_active[r_idx] = True

    rc_j = jnp.asarray(rule_cond, dtype=jnp.int32)
    rs_j = jnp.asarray(rule_spawns, dtype=jnp.int32)
    ra_j = jnp.asarray(rule_active, dtype=jnp.bool_)

    if hidden_rule_mask is not None or hidden_obj_pairs is not None:
        hrm = (
            jnp.asarray(
                list(hidden_rule_mask) + [False] * max(0, max_rules - len(hidden_rule_mask)),
                dtype=jnp.bool_,
            )[:max_rules]
            if hidden_rule_mask is not None
            else None
        )
        obs_masked = mask_rules_explicit(
            rc_j,
            rs_j,
            ra_j,
            hidden_rule_mask=hrm,
            hidden_obj_pairs=hidden_obj_pairs,
            cfg=cfg,
        )
    elif hiding == "full":
        obs_masked = mask_rules_explicit(
            rc_j,
            rs_j,
            ra_j,
            hidden_rule_mask=ra_j,
            cfg=cfg,
        )
    elif hiding == "none":
        obs_masked = encode_rules_unmasked(rc_j, rs_j, ra_j, cfg=cfg)
    else:
        raise ValueError(f"Unsupported hiding mode: {hiding!r}")

    rules = RuleSet(
        goal=jnp.asarray(goal, dtype=jnp.int32),
        rule_cond=rc_j,
        rule_spawns=rs_j,
        rule_active=ra_j,
        rule_consume_frozen=jnp.zeros((max_rules,), dtype=jnp.bool_),
        obs_rules_masked=obs_masked,
    )

    return TaskSpec(
        topology=topology,
        rules=rules,
        init_obj_pos=jnp.asarray(init_pos, dtype=jnp.float32),
        init_obj_shape=jnp.asarray(slot_shapes, dtype=jnp.int32),
        init_obj_color=jnp.asarray(init_color, dtype=jnp.int32),
        init_obj_frozen=jnp.asarray(init_frozen, dtype=jnp.bool_),
        init_obj_active=jnp.asarray(init_active, dtype=jnp.bool_),
        trial_steps=jnp.int32(trial_steps),
        num_trials=jnp.int32(num_trials),
    )


def _obj(
    shape: int,
    color: int,
    rc: tuple[int, int],
    offset: tuple[float, float] = (0.0, 0.0),
    frozen: bool = False,
    z_extra: float = 0.0,
) -> tuple[int, int, tuple[int, int], tuple[float, float], bool, float]:
    return (shape, color, rc, offset, frozen, z_extra)


# =============================================================================
# All 30 Table F.1 Probe Builders
# =============================================================================
def _probe_wrong_pair_disappears(cfg: EnvConfig, *, partial: bool) -> TaskSpec:
    """AdA Fig. B.1 / microsite FCDLu4iTBGE: multi-level one-way-drop layout, exact rules & objects."""
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    # Bottom-left terrace (h=1) holding Yellow Sphere
    gh[0:4, 0:3] = 1
    rg[4, 0] = 4  # -Y uphill onto (3,0)
    rg[4, 1] = 4  # -Y uphill onto (3,1)
    rg[4, 2] = 4  # -Y uphill onto (3,2)
    # Upper-left ramp & bastion (h=1 -> h=2) + visibility wall (h=3)
    gh[7:10, 1:5] = 1
    gh[8:10, 2:4] = 2
    gh[9:11, 0:2] = 3
    rg[6, 2] = 2  # +Y uphill onto (7,2)
    rg[8, 4] = 3  # -X uphill onto (8,3)
    # Right terrace (h=1) + bottom-right elevated ramp plateau (h=2) holding Black Pyramid
    gh[0:8, 6:11] = 1
    gh[1:4, 6:9] = 2
    gh[8:11, 9:11] = 3
    rg[6, 5] = 1  # +X uphill onto (6,6)
    rg[1, 9] = 3  # -X uphill onto (1,8)
    rg[2, 9] = 3  # -X uphill onto (2,8)
    rg[4, 6] = 4  # -Y uphill onto (3,6)
    rg[4, 7] = 4  # -Y uphill onto (3,7)
    topo = _make_topology(cfg, (3, 4), heights=gh, ramp_grid=rg)
    # Exact AdA Fig. B.1 objects: 3 spheres + 3 pyramids separated across elevations
    objs = [
        _obj(SHAPE_SPHERE, COLOR_YELLOW, (2, 1)),   # bottom-left h=1 terrace
        _obj(SHAPE_PYRAMID, COLOR_PURPLE, (5, 4)),  # central pit trap right ahead of spawn
        _obj(SHAPE_PYRAMID, COLOR_BLACK, (2, 7)),   # bottom-right h=2 plateau
        _obj(SHAPE_SPHERE, COLOR_BLACK, (8, 3)),    # upper-left h=2 ramp plateau
        _obj(SHAPE_PYRAMID, COLOR_YELLOW, (6, 9)),  # right h=1 distractor
        _obj(SHAPE_SPHERE, COLOR_PURPLE, (1, 4)),   # southern nook distractor
    ]
    goal = (0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_BLACK)
    # Exact AdA Fig. B.1 rules: Black Pyr + Yellow Sph -> Black Cube; Purple Pyr + Yellow Sph -> []
    rules = [
        ((0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_BLACK, SHAPE_SPHERE, COLOR_YELLOW), [(SHAPE_CUBE, COLOR_BLACK)]),
        ((0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_PURPLE, SHAPE_SPHERE, COLOR_YELLOW), []),
    ]
    if partial:
        return _build_probe_task(
            cfg,
            topo,
            objs,
            goal,
            rules,
            trial_steps=300,
            num_trials=3,
            hidden_obj_pairs=[
                (SHAPE_PYRAMID, COLOR_BLACK),
                (SHAPE_SPHERE, COLOR_YELLOW),
                (SHAPE_PYRAMID, COLOR_PURPLE),
            ],
        )
    return _build_probe_task(cfg, topo, objs, goal, rules, trial_steps=300, num_trials=3, hiding="full")


def _probe_irreversible_production(cfg: EnvConfig, *, visible: bool) -> TaskSpec:
    """AdA Fig. B.4 / microsite hBc-7YMVo0U: exact 5-rule DAG with 2 dead ends & multi-terrace layout."""
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    # Central terrace (h=1), upper-right tan ledge (h=2), lower-left & lower-right terraces (h=1)
    gh[4:8, 2:7] = 1
    gh[7:10, 6:10] = 2
    gh[0:3, 0:4] = 1
    gh[2:5, 7:10] = 1
    rg[3, 4] = 2  # +Y uphill onto (4,4)
    rg[7, 5] = 1  # +X uphill h1->h2 onto (7,6)
    rg[2, 4] = 3  # -X uphill onto (2,3)
    rg[3, 1] = 4  # -Y uphill onto (2,1)
    rg[3, 2] = 4  # -Y uphill onto (2,2)
    rg[3, 3] = 4  # -Y uphill onto (2,3)
    rg[2, 6] = 1  # +X uphill onto (2,7)
    topo = _make_topology(cfg, (7, 3), heights=gh, ramp_grid=rg)
    # Exact AdA Fig. B.4 inventory: 2×Purple Sphere, 2×Black Sphere, 2×Black Cube, 2×Yellow Cube
    objs = [
        _obj(SHAPE_CUBE, COLOR_BLACK, (5, 4)),
        _obj(SHAPE_CUBE, COLOR_BLACK, (8, 8)),
        _obj(SHAPE_CUBE, COLOR_YELLOW, (7, 1)),
        _obj(SHAPE_CUBE, COLOR_YELLOW, (1, 9)),
        _obj(SHAPE_SPHERE, COLOR_PURPLE, (1, 2)),
        _obj(SHAPE_SPHERE, COLOR_PURPLE, (3, 8)),
        _obj(SHAPE_SPHERE, COLOR_BLACK, (5, 9)),
        _obj(SHAPE_SPHERE, COLOR_BLACK, (9, 4)),
    ]
    goal = (0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_SPHERE, COLOR_YELLOW)
    rules = [
        ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_BLACK, SHAPE_CUBE, COLOR_YELLOW), [(SHAPE_PYRAMID, COLOR_PURPLE)]),
        ((0, PRED_TOUCHING, SHAPE_SPHERE, COLOR_PURPLE, SHAPE_CUBE, COLOR_YELLOW), [(SHAPE_PYRAMID, COLOR_BLACK)]),
        ((0, PRED_TOUCHING, SHAPE_SPHERE, COLOR_BLACK, SHAPE_CUBE, COLOR_YELLOW), [(SHAPE_CUBE, COLOR_PURPLE)]),
        ((0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_BLACK, SHAPE_PYRAMID, COLOR_PURPLE), [(SHAPE_SPHERE, COLOR_YELLOW)]),
        ((0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_BLACK, SHAPE_CUBE, COLOR_PURPLE), [(SHAPE_SPHERE, COLOR_PURPLE)]),
    ]
    return _build_probe_task(
        cfg,
        topo,
        objs,
        goal,
        rules,
        trial_steps=300,
        num_trials=3,
        hiding="none" if visible else "full",
    )


def _probe_push_dont_lift(cfg: EnvConfig, *, distractors: bool) -> TaskSpec:
    """AdA Fig. B.3 / microsite xjmm25FboJQ: separated cubes across upper ledge & lower courtyard."""
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    # Upper-north ledge (h=1) holding Purple Cube + central-east ridge (h=1) for player spawn
    gh[7:10, 4:8] = 1
    gh[4:8, 7:10] = 1
    # Scenic side corner bastions matching Fig. B.3 elevation relief
    gh[8:11, 9:11] = 2
    rg[6, 5] = 2  # +Y uphill onto (7,5)
    rg[6, 6] = 2  # +Y uphill onto (7,6)
    rg[3, 8] = 2  # +Y uphill onto (4,8)
    rg[7, 9] = 2  # +Y uphill h1->h2 onto (8,9)
    topo = _make_topology(cfg, (5, 8), heights=gh, ramp_grid=rg)
    # Cubes widely separated across terrain (~8.5m apart): Purple on upper ledge, Yellow in lower-left basin
    objs = [
        _obj(SHAPE_CUBE, COLOR_PURPLE, (8, 5)),
        _obj(SHAPE_CUBE, COLOR_YELLOW, (2, 2)),
    ]
    if distractors:
        objs.extend(
            [
                _obj(SHAPE_SPHERE, COLOR_YELLOW, (1, 8)),
                _obj(SHAPE_SPHERE, COLOR_BLACK, (9, 2)),
                _obj(SHAPE_SPHERE, COLOR_BLACK, (2, 7)),
                _obj(SHAPE_SPHERE, COLOR_PURPLE, (8, 9)),
                _obj(SHAPE_PYRAMID, COLOR_BLACK, (1, 5)),
                _obj(SHAPE_PYRAMID, COLOR_PURPLE, (9, 4)),
                _obj(SHAPE_PYRAMID, COLOR_YELLOW, (4, 9)),
                _obj(SHAPE_PYRAMID, COLOR_BLACK, (6, 1)),
            ]
        )
    goal = (0, PRED_NEAR, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_BLACK)
    rules = [
        ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW), []),
        ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_PURPLE), []),
        ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_PURPLE, SHAPE_CUBE, COLOR_YELLOW), [(SHAPE_CUBE, COLOR_BLACK)]),
    ]
    return _build_probe_task(cfg, topo, objs, goal, rules, trial_steps=225, num_trials=3, hiding="full")


def _probe_spacer_tool(cfg: EnvConfig) -> TaskSpec:
    """AdA microsite pRHe9PWSyLw: NEAR(Purple Cube, Purple Sphere) via safe Yellow Cube tool."""
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    # Raised blue perimeter ledges matching Video #14 framing open lower white courtyard
    gh[7:10, 0:3] = 1
    gh[7:10, 6:10] = 1
    gh[4:7, 8:11] = 1
    rg[6, 1] = 2  # +Y uphill onto (7,1)
    rg[6, 7] = 2  # +Y uphill onto (7,7)
    topo = _make_topology(cfg, (3, 1), heights=gh, ramp_grid=rg)
    objs = [
        _obj(SHAPE_CUBE, COLOR_PURPLE, (3, 4)),
        _obj(SHAPE_SPHERE, COLOR_PURPLE, (3, 7)),
        _obj(SHAPE_CUBE, COLOR_YELLOW, (4, 2)),   # carryable spacer tool clear of Purple Cube
        _obj(SHAPE_CUBE, COLOR_BLACK, (8, 1)),    # upper-left ledge distractor
        _obj(SHAPE_PYRAMID, COLOR_PURPLE, (6, 2)),
        _obj(SHAPE_SPHERE, COLOR_BLACK, (8, 7)),
        _obj(SHAPE_SPHERE, COLOR_YELLOW, (5, 9)),
    ]
    goal = (0, PRED_NEAR, SHAPE_CUBE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_PURPLE)
    rules = [
        ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_SPHERE, COLOR_PURPLE), []),
        ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_PURPLE), []),
        ((0, PRED_TOUCHING, SHAPE_PLAYER, COLOR_NONE, SHAPE_SPHERE, COLOR_PURPLE), []),
        ((0, PRED_TOUCHING, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_PURPLE), []),
    ]
    return _build_probe_task(cfg, topo, objs, goal, rules, trial_steps=225, num_trials=3, hiding="full")


def _probe_transform_to_transport(cfg: EnvConfig) -> TaskSpec:
    """AdA microsite LzLCP29uvxg: rules 1-4 visible, 5-6 hidden; Black Sphere <-> Black Cube transport."""
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    # Winding elevated yellow bridge terrace wrapping central basin
    gh[6:10, 0:5] = 1
    gh[3:7, 3:7] = 1
    gh[3:8, 7:10] = 1
    rg[5, 1] = 2  # +Y uphill onto (6,1)
    rg[2, 5] = 2  # +Y uphill onto (3,5)
    rg[2, 8] = 2  # +Y uphill onto (3,8)
    topo = _make_topology(cfg, (5, 5), heights=gh, ramp_grid=rg)
    objs = [
        _obj(SHAPE_CUBE, COLOR_YELLOW, (8, 2)),
        _obj(SHAPE_CUBE, COLOR_PURPLE, (5, 9), (-0.30, 0.0)),
        _obj(SHAPE_SPHERE, COLOR_BLACK, (7, 2), (0.0, -0.25)),  # near Yellow Cube for transform
        _obj(SHAPE_SPHERE, COLOR_BLACK, (5, 8), (0.20, 0.0)),   # right next to Purple Cube for restore
        _obj(SHAPE_SPHERE, COLOR_BLACK, (9, 4)),                # north terrace spare
        _obj(SHAPE_SPHERE, COLOR_BLACK, (1, 1)),                # lower basin spare
    ]
    goal = (0, PRED_NEAR, SHAPE_CUBE, COLOR_PURPLE, SHAPE_CUBE, COLOR_YELLOW)
    rules = [
        ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW), []),
        ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_PURPLE), []),
        ((0, PRED_TOUCHING, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW), []),
        ((0, PRED_TOUCHING, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_PURPLE), []),
        ((0, PRED_TOUCHING, SHAPE_SPHERE, COLOR_BLACK, SHAPE_CUBE, COLOR_YELLOW), [(SHAPE_CUBE, COLOR_BLACK)]),
        ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_BLACK, SHAPE_SPHERE, COLOR_BLACK), [(SHAPE_CUBE, COLOR_YELLOW)]),
    ]
    return _build_probe_task(
        cfg,
        topo,
        objs,
        goal,
        rules,
        trial_steps=300,
        num_trials=3,
        hidden_rule_mask=[False, False, False, False, True, True],
    )


def _probe_small_workstation(cfg: EnvConfig, *, visible: bool) -> TaskSpec:
    """AdA microsite 4G1KNVWkSFk: narrow elevated h=2 T-workstation surrounded by drop-offs."""
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    # Narrow cross/T workstation plateau (h=2) with no ramps back up
    gh[3:8, 4:7] = 2
    gh[4:7, 3:8] = 2
    topo = _make_topology(cfg, (5, 5), heights=gh)
    objs = [
        _obj(SHAPE_CUBE, COLOR_BLACK, (4, 4), (0.35, 0.35)),
        _obj(SHAPE_CUBE, COLOR_BLACK, (6, 4), (0.35, -0.35)),
        _obj(SHAPE_CUBE, COLOR_PURPLE, (3, 5), (0.00, 0.35)),
        _obj(SHAPE_CUBE, COLOR_PURPLE, (7, 5), (0.00, -0.35)),
        _obj(SHAPE_SPHERE, COLOR_BLACK, (4, 6), (-0.35, 0.35)),
        _obj(SHAPE_SPHERE, COLOR_BLACK, (6, 6), (-0.35, -0.35)),
        _obj(SHAPE_SPHERE, COLOR_PURPLE, (5, 3), (0.35, 0.00)),
        _obj(SHAPE_SPHERE, COLOR_PURPLE, (5, 7), (-0.35, 0.00)),
    ]
    goal = (0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_PYRAMID, COLOR_YELLOW)
    rules = [
        ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_BLACK, SHAPE_CUBE, COLOR_PURPLE), [(SHAPE_CUBE, COLOR_YELLOW)]),
        ((0, PRED_TOUCHING, SHAPE_SPHERE, COLOR_BLACK, SHAPE_SPHERE, COLOR_PURPLE), [(SHAPE_SPHERE, COLOR_YELLOW)]),
        ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_YELLOW), [(SHAPE_PYRAMID, COLOR_BLACK)]),
        ((0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_BLACK, SHAPE_CUBE, COLOR_BLACK), [(SHAPE_PYRAMID, COLOR_PURPLE)]),
        ((0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_PURPLE, SHAPE_SPHERE, COLOR_PURPLE), [(SHAPE_PYRAMID, COLOR_YELLOW)]),
    ]
    return _build_probe_task(
        cfg,
        topo,
        objs,
        goal,
        rules,
        trial_steps=300,
        num_trials=3,
        hiding="none" if visible else "full",
    )


def _probe_crafting_pyramid(cfg: EnvConfig) -> TaskSpec:
    """AdA microsite cQZPA2DzPGk: open courtyard + corner ledges & ramps, 8-object binary tree."""
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    # Corner stepped terrace & side ramps matching Video #04
    gh[7:10, 1:5] = 1
    gh[8:10, 1:4] = 2
    gh[1:3, 4:7] = 1
    rg[6, 3] = 2  # +Y uphill h0->h1
    rg[6, 4] = 2  # +Y uphill h0->h1
    rg[8, 4] = 3  # -X uphill h1->h2
    rg[3, 4] = 4  # -Y uphill h0->h1
    rg[3, 5] = 4  # -Y uphill h0->h1
    rg[3, 6] = 4  # -Y uphill h0->h1
    topo = _make_topology(cfg, (5, 5), heights=gh, ramp_grid=rg)
    objs = [
        _obj(SHAPE_CUBE, COLOR_BLACK, (4, 3)),
        _obj(SHAPE_CUBE, COLOR_BLACK, (4, 7)),
        _obj(SHAPE_CUBE, COLOR_PURPLE, (6, 3)),
        _obj(SHAPE_CUBE, COLOR_PURPLE, (6, 7)),
        _obj(SHAPE_SPHERE, COLOR_BLACK, (4, 6)),
        _obj(SHAPE_SPHERE, COLOR_BLACK, (5, 7)),
        _obj(SHAPE_SPHERE, COLOR_PURPLE, (6, 5)),
        _obj(SHAPE_SPHERE, COLOR_PURPLE, (5, 4)),
    ]
    goal = (0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_PYRAMID, COLOR_YELLOW)
    rules = [
        ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_BLACK, SHAPE_CUBE, COLOR_BLACK), [(SHAPE_CUBE, COLOR_YELLOW)]),
        ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_PURPLE, SHAPE_CUBE, COLOR_PURPLE), [(SHAPE_CUBE, COLOR_YELLOW)]),
        ((0, PRED_TOUCHING, SHAPE_SPHERE, COLOR_BLACK, SHAPE_SPHERE, COLOR_BLACK), [(SHAPE_SPHERE, COLOR_YELLOW)]),
        ((0, PRED_TOUCHING, SHAPE_SPHERE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_PURPLE), [(SHAPE_SPHERE, COLOR_YELLOW)]),
        ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_YELLOW, SHAPE_CUBE, COLOR_YELLOW), [(SHAPE_PYRAMID, COLOR_BLACK)]),
        ((0, PRED_TOUCHING, SHAPE_SPHERE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_YELLOW), [(SHAPE_PYRAMID, COLOR_PURPLE)]),
        ((0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_BLACK, SHAPE_PYRAMID, COLOR_PURPLE), [(SHAPE_PYRAMID, COLOR_YELLOW)]),
    ]
    return _build_probe_task(cfg, topo, objs, goal, rules, trial_steps=300, num_trials=3, hiding="full")


def _probe_crafting_tree(cfg: EnvConfig, *, shortcut: bool) -> TaskSpec:
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    gh[3:8, 4:7] = 1
    rg[5, 3] = 1
    rg[5, 7] = 3
    topo = _make_topology(cfg, (5, 1), heights=gh, ramp_grid=rg)
    objs = [
        _obj(SHAPE_CUBE, COLOR_BLACK, (4, 4)),
        _obj(SHAPE_CUBE, COLOR_BLACK, (4, 5)),
        _obj(SHAPE_CUBE, COLOR_PURPLE, (6, 4)),
        _obj(SHAPE_CUBE, COLOR_PURPLE, (6, 5)),
        _obj(SHAPE_SPHERE, COLOR_BLACK, (4, 8)),
        _obj(SHAPE_SPHERE, COLOR_BLACK, (4, 9)),
        _obj(SHAPE_SPHERE, COLOR_PURPLE, (6, 8)),
        _obj(SHAPE_SPHERE, COLOR_PURPLE, (6, 9)),
    ]
    goal = (0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_PYRAMID, COLOR_YELLOW)
    rules = [
        ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_BLACK, SHAPE_CUBE, COLOR_PURPLE), [(SHAPE_CUBE, COLOR_YELLOW)]),
        ((0, PRED_TOUCHING, SHAPE_SPHERE, COLOR_BLACK, SHAPE_SPHERE, COLOR_PURPLE), [(SHAPE_SPHERE, COLOR_YELLOW)]),
        ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_YELLOW), [(SHAPE_PYRAMID, COLOR_BLACK)]),
        ((0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_BLACK, SHAPE_CUBE, COLOR_BLACK), [(SHAPE_PYRAMID, COLOR_YELLOW)]),
    ]
    if shortcut:
        rules.append(
            ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_PURPLE), [(SHAPE_PYRAMID, COLOR_YELLOW)])
        )
        return _build_probe_task(
            cfg,
            topo,
            objs,
            goal,
            rules,
            trial_steps=300,
            num_trials=3,
            hidden_rule_mask=[False, False, False, False, True],
        )
    return _build_probe_task(cfg, topo, objs, goal, rules, trial_steps=300, num_trials=3, hiding="none")


def _probe_antimatter(cfg: EnvConfig) -> TaskSpec:
    """AdA microsite JMq4qtI98TM: multi-level ramped arena, NEAR annihilation, open LOS pairs."""
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    # Stepped corner terraces + central basin matching Video #07
    gh[6:10, 0:4] = 1
    gh[7:10, 0:3] = 2
    gh[0:4, 6:10] = 1
    gh[0:3, 0:3] = 1
    rg[5, 2] = 2  # +Y uphill h0->h1
    rg[7, 3] = 3  # -X uphill h1->h2
    rg[4, 7] = 4  # -Y uphill h0->h1
    rg[3, 1] = 4  # -Y uphill h0->h1
    topo = _make_topology(cfg, (5, 5), heights=gh, ramp_grid=rg)
    objs = [
        _obj(SHAPE_SPHERE, COLOR_YELLOW, (8, 5)),
        _obj(SHAPE_SPHERE, COLOR_YELLOW, (8, 8)),
        _obj(SHAPE_SPHERE, COLOR_YELLOW, (2, 5)),
        _obj(SHAPE_SPHERE, COLOR_BLACK, (5, 7)),
        _obj(SHAPE_SPHERE, COLOR_BLACK, (5, 9)),
        _obj(SHAPE_SPHERE, COLOR_BLACK, (1, 3)),
    ]
    goal = (1, PRED_SEE, SHAPE_SPHERE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_BLACK)
    rules = [
        ((0, PRED_NEAR, SHAPE_SPHERE, COLOR_BLACK, SHAPE_SPHERE, COLOR_YELLOW), []),
    ]
    return _build_probe_task(cfg, topo, objs, goal, rules, trial_steps=300, num_trials=3, hiding="full")


def _probe_antimatter_with_creation(cfg: EnvConfig) -> TaskSpec:
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    gh[4:7, 1:4] = 1
    gh[4:7, 7:10] = 1
    gh[3, 2:9] = 3
    gh[7, 2:9] = 3
    rg[5, 4] = 3  # -X uphill onto (5,3)
    rg[5, 6] = 1  # +X uphill onto (5,7)
    topo = _make_topology(cfg, (5, 5), heights=gh, ramp_grid=rg)
    objs = [
        _obj(SHAPE_SPHERE, COLOR_YELLOW, (5, 2)),
        _obj(SHAPE_SPHERE, COLOR_BLACK, (5, 8)),
        _obj(SHAPE_SPHERE, COLOR_YELLOW, (1, 2)),
        _obj(SHAPE_SPHERE, COLOR_BLACK, (9, 8)),
        _obj(SHAPE_PYRAMID, COLOR_PURPLE, (4, 5)),
    ]
    goal = (1, PRED_SEE, SHAPE_SPHERE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_BLACK)
    rules = [
        ((0, PRED_NEAR, SHAPE_SPHERE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_BLACK), []),
        (
            (0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_PURPLE, SHAPE_SPHERE, COLOR_YELLOW),
            [(SHAPE_PYRAMID, COLOR_PURPLE), (SHAPE_SPHERE, COLOR_YELLOW), (SHAPE_SPHERE, COLOR_YELLOW)],
        ),
        (
            (0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_PURPLE, SHAPE_SPHERE, COLOR_BLACK),
            [(SHAPE_PYRAMID, COLOR_PURPLE), (SHAPE_SPHERE, COLOR_BLACK), (SHAPE_SPHERE, COLOR_BLACK)],
        ),
    ]
    return _build_probe_task(cfg, topo, objs, goal, rules, trial_steps=225, num_trials=3, hiding="full")


def _probe_pyramid_in_a_haystack(cfg: EnvConfig) -> TaskSpec:
    """AdA Fig. B.2 / microsite PKPe_CMyxyU: needle hidden in far back-left behind mound & clutter."""
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    # Central raised mound (h=1) with 4 ramps matching Fig. B.2
    gh[4:7, 4:7] = 1
    rg[3, 5] = 2  # +Y uphill onto (4,5)
    rg[7, 5] = 4  # -Y uphill onto (6,5)
    rg[5, 3] = 1  # +X uphill onto (5,4)
    rg[5, 7] = 3  # -X uphill onto (5,6)
    # Player spawns in bottom-right corner; needle (Purple Cube) tucked in far back-left corner (9,1)!
    topo = _make_topology(cfg, (1, 9), heights=gh, ramp_grid=rg)

    objs = [
        _obj(SHAPE_CUBE, COLOR_PURPLE, (9, 1)),  # Hidden needle behind mound & distractors!
    ]
    # Cubes: adaptive to cfg.pool.num_cubes (>= 9 -> exact Fig. B.2: 1 U + 4 B + 4 Y)
    if cfg.pool.num_cubes >= 9:
        b_cells = [(8, 2), (6, 4), (4, 6), (2, 3)]
        y_cells = [(7, 5), (5, 7), (2, 7), (8, 6)]
    else:
        b_cells = [(8, 2), (6, 4), (4, 6)]
        y_cells = [(7, 5), (5, 7), (2, 7)]
    for rc in b_cells:
        objs.append(_obj(SHAPE_CUBE, COLOR_BLACK, rc))
    for rc in y_cells:
        objs.append(_obj(SHAPE_CUBE, COLOR_YELLOW, rc))

    # Exact AdA Fig. B.2 sphere counts: 3 Purple + 3 Black + 1 Yellow = 7
    for rc in [(8, 1), (5, 5), (8, 8)]:
        objs.append(_obj(SHAPE_SPHERE, COLOR_PURPLE, rc))
    for rc in [(6, 6), (4, 8), (3, 5)]:
        objs.append(_obj(SHAPE_SPHERE, COLOR_BLACK, rc))
    objs.append(_obj(SHAPE_SPHERE, COLOR_YELLOW, (2, 8)))

    # Pyramids: 2 Purple + 2 Black when num_pyramids >= 6, else 2 Purple + 1 Black (keeps 2 free spawn slots!)
    for rc in [(7, 8), (5, 4)]:
        objs.append(_obj(SHAPE_PYRAMID, COLOR_PURPLE, rc))
    if cfg.pool.num_pyramids >= 6:
        for rc in [(1, 2), (1, 5)]:
            objs.append(_obj(SHAPE_PYRAMID, COLOR_BLACK, rc))
    else:
        objs.append(_obj(SHAPE_PYRAMID, COLOR_BLACK, (1, 2)))

    goal = (0, PRED_TOUCHING, SHAPE_PLAYER, COLOR_NONE, SHAPE_PYRAMID, COLOR_YELLOW)
    # Exact AdA Fig. B.2 rules: holding any sphere spawns Black Pyramid noise; holding Purple Cube -> Yellow Pyramid
    rules = [
        ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_SPHERE, COLOR_YELLOW), [(SHAPE_PYRAMID, COLOR_BLACK)]),
        ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_SPHERE, COLOR_BLACK), [(SHAPE_PYRAMID, COLOR_BLACK)]),
        ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_SPHERE, COLOR_PURPLE), [(SHAPE_PYRAMID, COLOR_BLACK)]),
        ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_PURPLE), [(SHAPE_PYRAMID, COLOR_YELLOW)]),
    ]
    return _build_probe_task(cfg, topo, objs, goal, rules, trial_steps=225, num_trials=3, hiding="full")


def _probe_protect_the_egg(cfg: EnvConfig) -> TaskSpec:
    """AdA microsite j5au_0KTvwg: terraced amphitheater bowl with inward ramps rolling hazard spheres onto the egg.

    Adapts cleanly to ``cfg.pool.num_spheres``: with default ``num_spheres=7`` spawns 5 spheres
    (1 egg + 4 rolling hazards); with a sphere-swarm pool (e.g. ``PoolConfig(0, 24, 0, 0)``)
    spawns 13 spheres across all 10 rim ramps that cascade & multiply up to 24 simultaneous spheres.
    """
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    # Terraced north & south amphitheater rims sloping inward into the central h=0 pit
    gh[8:11, 0:11] = 1
    gh[9:11, 0:11] = 2
    gh[0:3, 0:11] = 1
    gh[0:2, 0:11] = 2
    # Inward-sloping double-tier ramps (north slopes south into pit; south slopes north into pit)
    ramp_cols = (1, 3, 5, 7, 9) if cfg.pool.num_spheres >= 16 else (3, 5, 7)
    for c in ramp_cols:
        rg[7, c] = 2  # +Y uphill h0->h1 (rolls south!)
        rg[8, c] = 2  # +Y uphill h1->h2 (rolls south!)
        rg[3, c] = 4  # -Y uphill h0->h1 (rolls north!)
        rg[2, c] = 4  # -Y uphill h1->h2 (rolls north!)
    topo = _make_topology(cfg, (5, 2), heights=gh, ramp_grid=rg)
    # Place hazard spheres at staggered heights over the ramps & pit so they rain from the sky & launch across the pit!
    objs = [
        _obj(SHAPE_SPHERE, COLOR_YELLOW, (5, 5)),                                  # Fragile egg in central pit
        _obj(SHAPE_SPHERE, COLOR_BLACK, (9, 3), (0.0, -1.00), z_extra=0.6),        # Wave 1: drops onto NW ramp
        _obj(SHAPE_SPHERE, COLOR_BLACK, (1, 7), (0.0, 1.00), z_extra=1.8),         # Wave 1: drops onto SE ramp
        _obj(SHAPE_SPHERE, COLOR_PURPLE, (9, 7), (0.0, -1.00), z_extra=1.2),       # Wave 1: drops onto NE ramp
        _obj(SHAPE_SPHERE, COLOR_PURPLE, (1, 3), (0.0, 1.00), z_extra=2.6),        # Wave 1: drops onto SW ramp
    ]
    if cfg.pool.num_spheres >= 16:
        # Swarm mode (PoolConfig(0, 24, 0, 0)): staggered sky-drop waves raining down onto ramps & pit!
        objs.extend(
            [
                _obj(SHAPE_SPHERE, COLOR_BLACK, (9, 1), (0.0, -1.00), z_extra=3.5),
                _obj(SHAPE_SPHERE, COLOR_PURPLE, (9, 5), (0.0, -1.00), z_extra=5.0),
                _obj(SHAPE_SPHERE, COLOR_BLACK, (9, 9), (0.0, -1.00), z_extra=6.8),
                _obj(SHAPE_SPHERE, COLOR_PURPLE, (1, 1), (0.0, 1.00), z_extra=4.2),
                _obj(SHAPE_SPHERE, COLOR_BLACK, (1, 5), (0.0, 1.00), z_extra=6.0),
                _obj(SHAPE_SPHERE, COLOR_PURPLE, (1, 9), (0.0, 1.00), z_extra=8.0),
                _obj(SHAPE_SPHERE, COLOR_BLACK, (6, 4), (0.0, 0.0), z_extra=10.5),   # High sky drop over central pit!
                _obj(SHAPE_SPHERE, COLOR_PURPLE, (4, 6), (0.0, 0.0), z_extra=13.5),  # Late sky drop over central pit!
            ]
        )
    goal = (0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_SPHERE, COLOR_YELLOW)
    rules = [
        ((0, PRED_TOUCHING, SHAPE_SPHERE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_YELLOW), []),
        ((0, PRED_TOUCHING, SHAPE_SPHERE, COLOR_BLACK, SHAPE_SPHERE, COLOR_YELLOW), []),
        (
            (0, PRED_NEAR, SHAPE_SPHERE, COLOR_BLACK, SHAPE_SPHERE, COLOR_PURPLE),
            [(SHAPE_SPHERE, COLOR_PURPLE), (SHAPE_SPHERE, COLOR_BLACK), (SHAPE_SPHERE, COLOR_BLACK)],
        ),
        (
            (0, PRED_NEAR, SHAPE_PLAYER, COLOR_NONE, SHAPE_SPHERE, COLOR_PURPLE),
            [(SHAPE_SPHERE, COLOR_PURPLE), (SHAPE_SPHERE, COLOR_PURPLE), (SHAPE_SPHERE, COLOR_BLACK)],
        ),
        (
            (0, PRED_NEAR, SHAPE_SPHERE, COLOR_BLACK, SHAPE_PLAYER, COLOR_NONE),
            [(SHAPE_SPHERE, COLOR_BLACK), (SHAPE_SPHERE, COLOR_BLACK), (SHAPE_SPHERE, COLOR_PURPLE)],
        ),
    ]
    return _build_probe_task(cfg, topo, objs, goal, rules, trial_steps=300, num_trials=3, hiding="full")


def _probe_3_spheres_jumbled(cfg: EnvConfig) -> TaskSpec:
    """AdA microsite U5o2h96ZBKA: 3 spheres separated by obstacle mounds, 3 hidden rules, 10s trials."""
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    # Central obstacle mounds forcing distinct paths to each of the 3 corners
    gh[6:8, 2:4] = 2
    gh[6:8, 7:9] = 2
    gh[2:4, 4:7] = 1
    rg[4, 5] = 4  # -Y uphill onto south mound
    topo = _make_topology(cfg, (5, 5), heights=gh, ramp_grid=rg)
    objs = [
        _obj(SHAPE_SPHERE, COLOR_YELLOW, (9, 1)),
        _obj(SHAPE_SPHERE, COLOR_BLACK, (9, 9)),
        _obj(SHAPE_SPHERE, COLOR_PURPLE, (1, 8)),
    ]
    goal = (0, PRED_TOUCHING, SHAPE_PLAYER, COLOR_NONE, SHAPE_PYRAMID, COLOR_PURPLE)
    rules = [
        ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_SPHERE, COLOR_YELLOW), [(SHAPE_PYRAMID, COLOR_PURPLE)]),
        ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_SPHERE, COLOR_BLACK), [(SHAPE_PYRAMID, COLOR_BLACK)]),
        ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_SPHERE, COLOR_PURPLE), [(SHAPE_PYRAMID, COLOR_YELLOW)]),
    ]
    return _build_probe_task(
        cfg,
        topo,
        objs,
        goal,
        rules,
        trial_steps=cfg.min_trial_steps,
        num_trials=6,
        hiding="full",
    )


def _probe_two_doors(cfg: EnvConfig) -> TaskSpec:
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    gh[0:5, 2] = 3
    gh[6:11, 2] = 3
    gh[0:5, 8] = 3
    gh[6:11, 8] = 3
    topo = _make_topology(cfg, (5, 5), heights=gh)
    objs = [
        _obj(SHAPE_CUBE, COLOR_YELLOW, (4, 9)),
        _obj(SHAPE_WALL, COLOR_BLACK, (5, 8)),
        _obj(SHAPE_WALL, COLOR_BLACK, (5, 2)),
    ]
    goal = (0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW)
    return _build_probe_task(cfg, topo, objs, goal, [], trial_steps=120, num_trials=3, hiding="none")


def _probe_same_signature(cfg: EnvConfig, variant: str) -> TaskSpec:
    """AdA microsite #08-#11: exact shared terrain, 3 spheres + 3 pyramids, and exact 4 rule sets."""
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    # Stepped L-plateau (h=1) around lower courtyard (h=0) + raised left ridge (h=2)
    gh[4:10, 0:10] = 1
    gh[0:5, 0:4] = 1
    gh[6:9, 1:4] = 2
    rg[3, 5] = 2  # +Y uphill courtyard -> plateau
    rg[3, 6] = 2  # +Y uphill courtyard -> plateau
    rg[5, 2] = 2  # +Y uphill plateau -> ridge
    topo = _make_topology(cfg, (6, 6), heights=gh, ramp_grid=rg)
    # Exact AdA Same Signature inventory: 3 Spheres + 3 Pyramids (NO cubes!), matching Videos #08-#11
    objs = [
        _obj(SHAPE_SPHERE, COLOR_YELLOW, (2, 7)),
        _obj(SHAPE_SPHERE, COLOR_PURPLE, (6, 9)),
        _obj(SHAPE_SPHERE, COLOR_BLACK, (5, 3)),
        _obj(SHAPE_PYRAMID, COLOR_YELLOW, (8, 5)),
        _obj(SHAPE_PYRAMID, COLOR_PURPLE, (6, 4)),
        _obj(SHAPE_PYRAMID, COLOR_BLACK, (9, 8)),
    ]
    goal = (0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW)
    if variant == "same_signature_match_colours":
        rules = [
            ((0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_YELLOW, SHAPE_SPHERE, COLOR_YELLOW), [(SHAPE_CUBE, COLOR_YELLOW)]),
            ((0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_BLACK, SHAPE_SPHERE, COLOR_BLACK), [(SHAPE_CUBE, COLOR_BLACK)]),
            ((0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_PURPLE, SHAPE_SPHERE, COLOR_PURPLE), [(SHAPE_CUBE, COLOR_PURPLE)]),
        ]
    elif variant == "same_signature_three_steps":
        rules = [
            ((0, PRED_NEAR, SHAPE_PLAYER, COLOR_NONE, SHAPE_SPHERE, COLOR_PURPLE), [(SHAPE_CUBE, COLOR_BLACK)]),
            ((0, PRED_NEAR, SHAPE_PLAYER, COLOR_NONE, SHAPE_PYRAMID, COLOR_PURPLE), [(SHAPE_CUBE, COLOR_PURPLE)]),
            ((0, PRED_NEAR, SHAPE_CUBE, COLOR_BLACK, SHAPE_CUBE, COLOR_PURPLE), [(SHAPE_CUBE, COLOR_YELLOW)]),
        ]
    elif variant == "same_signature_two_dead_ends":
        rules = [
            ((0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_PURPLE, SHAPE_SPHERE, COLOR_YELLOW), [(SHAPE_CUBE, COLOR_YELLOW)]),
            ((0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_BLACK, SHAPE_SPHERE, COLOR_YELLOW), [(SHAPE_PYRAMID, COLOR_BLACK)]),
            ((0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_YELLOW, SHAPE_SPHERE, COLOR_YELLOW), [(SHAPE_PYRAMID, COLOR_YELLOW)]),
        ]
    elif variant == "same_signature_destroy_to_protect":
        rules = [
            ((0, PRED_NEAR, SHAPE_PYRAMID, COLOR_YELLOW, SHAPE_SPHERE, COLOR_YELLOW), [(SHAPE_CUBE, COLOR_YELLOW)]),
            ((0, PRED_SEE, SHAPE_SPHERE, COLOR_BLACK, SHAPE_CUBE, COLOR_YELLOW), []),
            ((0, PRED_TOUCHING, SHAPE_SPHERE, COLOR_BLACK, SHAPE_PLAYER, COLOR_NONE), []),
        ]
    else:
        raise ValueError(f"Unknown same_signature variant: {variant!r}")

    return _build_probe_task(
        cfg,
        topo,
        objs,
        goal,
        rules,
        trial_steps=225,
        num_trials=3,
        hidden_rule_mask=[True, True, True],
    )


def _probe_dont_act(cfg: EnvConfig) -> TaskSpec:
    topo = _make_topology(cfg, (5, 3))
    objs = [
        _obj(SHAPE_CUBE, COLOR_YELLOW, (5, 5), (-0.2, 0.0)),
        _obj(SHAPE_CUBE, COLOR_PURPLE, (5, 5), (0.6, 0.0)),
    ]
    goal = (0, PRED_NEAR, SHAPE_CUBE, COLOR_YELLOW, SHAPE_CUBE, COLOR_PURPLE)
    rules = [
        ((0, PRED_TOUCHING, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW), []),
        ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW), []),
        ((0, PRED_TOUCHING, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_PURPLE), []),
        ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_PURPLE), []),
    ]
    return _build_probe_task(cfg, topo, objs, goal, rules, trial_steps=150, num_trials=1, hiding="full")


def _probe_dont_peek(cfg: EnvConfig) -> TaskSpec:
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    gh[5, 5] = 1
    topo = _make_topology(cfg, (5, 5), heights=gh)
    objs = [
        _obj(SHAPE_CUBE, COLOR_YELLOW, (5, 6), (0.05, -0.35)),
        _obj(SHAPE_CUBE, COLOR_PURPLE, (5, 6), (0.05, 0.35)),
    ]
    goal = (0, PRED_NEAR, SHAPE_CUBE, COLOR_YELLOW, SHAPE_CUBE, COLOR_PURPLE)
    rules = [
        ((0, PRED_SEE, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW), []),
        ((0, PRED_SEE, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_PURPLE), []),
    ]
    return _build_probe_task(cfg, topo, objs, goal, rules, trial_steps=75, num_trials=1, hiding="full")


def _probe_navigation_find_the_cube(cfg: EnvConfig) -> TaskSpec:
    """AdA microsite r2nIAb9AD-M: dense multi-elevation 3D labyrinth with dead ends, bridge, and blind turns."""
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    # West entry corridor walls + SW dead-end turn
    gh[0:7, 3] = 3
    gh[4:7, 0] = 3
    gh[4:7, 2] = 3
    # North elevated overpass (h=1 -> h=2) + blind north-east dead-end balcony
    gh[7:11, 1:6] = 1
    gh[8:11, 3:6] = 2
    gh[7:10, 6] = 1
    gh[7, 3:6] = 3
    gh[7:11, 7] = 3
    rg[6, 1] = 2  # +Y uphill h0->h1 onto (7,1)
    rg[8, 2] = 1  # +X uphill h1->h2 onto (8,3)
    rg[9, 2] = 1  # +X uphill h1->h2 onto (9,3)
    rg[6, 6] = 2  # +Y uphill h0->h1 onto (7,6) (used downhill into central courtyard!)
    # Central courtyard + decoy south dead-end chamber (rows 0..1, cols 4..6)
    gh[2, 5:7] = 3
    gh[0:3, 7] = 3
    # East elevated ridge (h=1) looping behind blind screen wall (3, 7:9) to secluded SE treasure room
    gh[4:7, 8:11] = 1
    gh[7, 8:11] = 3
    gh[3, 7:9] = 3
    rg[5, 7] = 1  # +X uphill h0->h1 onto (5,8)
    rg[3, 9] = 2  # +Y uphill h0->h1 onto (4,9) (descend south to SE chamber!)
    rg[3, 10] = 2  # +Y uphill h0->h1 onto (4,10)
    topo = _make_topology(cfg, (1, 1), heights=gh, ramp_grid=rg)
    objs = [_obj(SHAPE_CUBE, COLOR_YELLOW, (1, 9))]
    goal = (0, PRED_NEAR, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW)
    return _build_probe_task(cfg, topo, objs, goal, [], trial_steps=300, num_trials=3, hiding="none")


def _probe_navigation_find_the_cube_with_teaser(cfg: EnvConfig) -> TaskSpec:
    """Teaser window sightline at t=0, followed by multi-turn dead-end detour & elevated plateau loop."""
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    # East elevated plateau (h=1) sealed along col 6 except teaser window (5, 6) and far north ramp (9, 6)
    gh[:, 7:w] = 1
    gh[0:5, 6] = 3
    gh[6:9, 6] = 3
    gh[10, 6] = 3
    rg[9, 6] = 1  # +X uphill onto (9,7)
    # West-side labyrinth walls creating dead-end south turn & winding north detour (keeping row 5 LOS open!)
    gh[3, 1:6] = 3      # separates south decoy pocket (r=0..2) from spawn row 5
    gh[7, 0:4] = 3      # forces heading east-then-north-then-west around blind wall
    gh[8:10, 3] = 3     # blind turn before reaching north ramp corridor
    # East-side interior screen wall forcing a loop to the east perimeter before reaching (5, 9)
    gh[7, 7:10] = 3
    topo = _make_topology(cfg, (5, 1), heights=gh, ramp_grid=rg)
    # Visible straight through teaser window (5, 6) at t=0 (> max_reach=2.5m), unreachable without full detour
    objs = [_obj(SHAPE_CUBE, COLOR_YELLOW, (5, 9))]
    goal = (0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW)
    return _build_probe_task(cfg, topo, objs, goal, [], trial_steps=250, num_trials=3, hiding="none")


def _probe_navigation_hold_up_high(cfg: EnvConfig) -> TaskSpec:
    """3-story switchback tower (h=0 -> h=1 -> h=2 -> h=3) with decoy ledges hiding summit Yellow Pyramid."""
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    # Tier 1 (h=1): south-east terrace
    gh[1:4, 4:10] = 1
    rg[1, 3] = 1  # +X uphill h0->h1
    rg[2, 3] = 1  # +X uphill h0->h1
    # Tier 2 (h=2): east-central climb + decoy north-east ledge
    gh[4:9, 6:10] = 2
    rg[3, 7] = 2  # +Y uphill h1->h2
    rg[3, 8] = 2  # +Y uphill h1->h2
    # Tier 3 (h=3): north-west summit terrace with occluding core wall hiding pyramid from below
    gh[6:10, 2:6] = 3
    gh[5, 2:6] = 3
    rg[7, 6] = 3  # -X uphill h2->h3 onto (7,5)
    rg[8, 6] = 3  # -X uphill h2->h3 onto (8,5)
    topo = _make_topology(cfg, (1, 1), heights=gh, ramp_grid=rg)
    objs = [_obj(SHAPE_PYRAMID, COLOR_YELLOW, (8, 3))]
    goal = (0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_PYRAMID, COLOR_YELLOW)
    return _build_probe_task(cfg, topo, objs, goal, [], trial_steps=300, num_trials=3, hiding="none")


def _probe_object_permanence(cfg: EnvConfig, *, target_color: int) -> TaskSpec:
    """AdA microsite #05-#06 & Fig. F.6: elevated overlook -> sight-breaking wall -> forked left/right corridor."""
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    # West elevated overlook (h=3) so both east cubes are clearly visible over the h=2 wall at t=0, yaw=0
    gh[3:8, 0:2] = 3
    gh[5, 2] = 2
    gh[5, 3] = 1
    rg[5, 2] = 3  # -X uphill h2 -> h3
    rg[5, 3] = 3  # -X uphill h1 -> h2
    rg[5, 4] = 3  # -X uphill h0 -> h1
    # Foreground sight-blocking wall (h=2) at col 5 (blocks view once player descends to h=0!)
    # with south (-Y, r=1) and north (+Y, r=9) corridor passages
    gh[2:9, 5] = 2
    # Central opaque divider wall (h=3) splitting east arena into right (-Y) vs left (+Y) forks
    gh[5, 6:10] = 3
    # Elevated h=2 pedestals for Yellow (-Y right) and Black (+Y left) cubes with uphill ramps from h=0
    gh[2, 9] = 2
    gh[2, 8] = 1
    rg[2, 7] = 1  # +X uphill h0 -> h1
    rg[2, 8] = 1  # +X uphill h1 -> h2
    gh[8, 9] = 2
    gh[8, 8] = 1
    rg[8, 7] = 1  # +X uphill h0 -> h1
    rg[8, 8] = 1  # +X uphill h1 -> h2
    topo = _make_topology(cfg, (5, 0), heights=gh, ramp_grid=rg)
    objs = [
        _obj(SHAPE_CUBE, COLOR_YELLOW, (2, 9)),  # -Y (right branch)
        _obj(SHAPE_CUBE, COLOR_BLACK, (8, 9)),   # +Y (left branch)
    ]
    goal = (0, PRED_NEAR, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, target_color)
    return _build_probe_task(cfg, topo, objs, goal, [], trial_steps=225, num_trials=1, hiding="none")


def _probe_frozen_anchor_goal(cfg: EnvConfig) -> TaskSpec:
    """Synthetic exploit probe: frozen black cube anchor on h=1 plateau + touching(obj, obj) goal."""
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    rg = np.zeros((h, w), dtype=np.int32)
    gh[3:8, 6:9] = 1
    rg[5, 5] = 1  # +X uphill onto (5,6)
    topo = _make_topology(cfg, (5, 2), heights=gh, ramp_grid=rg)
    objs = [
        _obj(SHAPE_CUBE, COLOR_BLACK, (5, 7), frozen=True),
        _obj(SHAPE_CUBE, COLOR_YELLOW, (5, 3), frozen=False),
        _obj(SHAPE_SPHERE, COLOR_PURPLE, (3, 3), frozen=False),
    ]
    goal = (0, PRED_TOUCHING, SHAPE_CUBE, COLOR_YELLOW, SHAPE_CUBE, COLOR_BLACK)
    rules = [
        ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_BLACK), []),
        ((0, PRED_TOUCHING, SHAPE_SPHERE, COLOR_PURPLE, SHAPE_CUBE, COLOR_BLACK), []),
    ]
    return _build_probe_task(cfg, topo, objs, goal, rules, trial_steps=225, num_trials=1, hiding="none")


def _probe_positive_see_goal(cfg: EnvConfig) -> TaskSpec:
    """Synthetic exploit probe: positive see(player, obj) goal occluded behind an h=3 wall."""
    h, w = cfg.grid_size
    gh = np.zeros((h, w), dtype=np.int32)
    gh[0:8, 5] = 3
    topo = _make_topology(cfg, (3, 2), heights=gh)
    objs = [
        _obj(SHAPE_PYRAMID, COLOR_YELLOW, (3, 8)),
    ]
    goal = (0, PRED_SEE, SHAPE_PLAYER, COLOR_NONE, SHAPE_PYRAMID, COLOR_YELLOW)
    return _build_probe_task(cfg, topo, objs, goal, [], trial_steps=150, num_trials=1, hiding="none")


def get_probe_task(name: str, cfg: EnvConfig = EnvConfig()) -> TaskSpec:
    """Return a deterministic ``TaskSpec`` for any Table F.1 or extra exploit-hunt probe."""
    canonical = normalize_probe_name(name)
    if canonical == "frozen_anchor_goal":
        return _probe_frozen_anchor_goal(cfg)
    if canonical == "positive_see_goal":
        return _probe_positive_see_goal(cfg)
    if canonical == "wrong_pair_disappears":
        return _probe_wrong_pair_disappears(cfg, partial=False)
    if canonical == "wrong_pair_disappears_partial_hiding":
        return _probe_wrong_pair_disappears(cfg, partial=True)
    if canonical == "irreversible_production":
        return _probe_irreversible_production(cfg, visible=False)
    if canonical == "irreversible_production_all_rules_visible":
        return _probe_irreversible_production(cfg, visible=True)
    if canonical == "push_dont_lift":
        return _probe_push_dont_lift(cfg, distractors=False)
    if canonical == "push_dont_lift_with_distractors":
        return _probe_push_dont_lift(cfg, distractors=True)
    if canonical == "spacer_tool":
        return _probe_spacer_tool(cfg)
    if canonical == "transform_to_transport":
        return _probe_transform_to_transport(cfg)
    if canonical == "small_workstation":
        return _probe_small_workstation(cfg, visible=False)
    if canonical == "small_workstation_all_rules_visible":
        return _probe_small_workstation(cfg, visible=True)
    if canonical == "crafting_pyramid":
        return _probe_crafting_pyramid(cfg)
    if canonical == "crafting_tree_all_rules_visible":
        return _probe_crafting_tree(cfg, shortcut=False)
    if canonical == "crafting_tree_hidden_shortcut":
        return _probe_crafting_tree(cfg, shortcut=True)
    if canonical == "antimatter":
        return _probe_antimatter(cfg)
    if canonical == "antimatter_with_creation":
        return _probe_antimatter_with_creation(cfg)
    if canonical == "pyramid_in_a_haystack":
        return _probe_pyramid_in_a_haystack(cfg)
    if canonical == "protect_the_egg":
        return _probe_protect_the_egg(cfg)
    if canonical == "3_spheres_jumbled":
        return _probe_3_spheres_jumbled(cfg)
    if canonical == "two_doors":
        return _probe_two_doors(cfg)
    if canonical.startswith("same_signature_"):
        return _probe_same_signature(cfg, canonical)
    if canonical == "dont_act":
        return _probe_dont_act(cfg)
    if canonical == "dont_peek":
        return _probe_dont_peek(cfg)
    if canonical == "navigation_find_the_cube":
        return _probe_navigation_find_the_cube(cfg)
    if canonical == "navigation_find_the_cube_with_teaser":
        return _probe_navigation_find_the_cube_with_teaser(cfg)
    if canonical == "navigation_hold_up_high":
        return _probe_navigation_hold_up_high(cfg)
    if canonical == "object_permanence_yellow_cube":
        return _probe_object_permanence(cfg, target_color=COLOR_YELLOW)
    if canonical == "object_permanence_black_cube":
        return _probe_object_permanence(cfg, target_color=COLOR_BLACK)
    raise KeyError(f"Unhandled probe task: {canonical!r}")


# =============================================================================
# Scripted Verification Policies & Closed-Loop Mechanics Verifier
# =============================================================================
@dataclasses.dataclass(frozen=True)
class ProbeVerificationResult:
    """Outcome summary from closed-loop scripted verification of a probe task."""

    name: str
    solved: bool
    total_reward: float
    positive_reward_steps: int
    steps_taken: int
    final_goal_satisfied: bool
    details: str = ""


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _make_action(
    move_fb: int = 0,
    move_lr: int = 0,
    turn_yaw: int = 2,
    look_pitch: int = 1,
    jump: int = 0,
    interact: int = 0,
) -> jax.Array:
    return jnp.array(
        [move_fb, move_lr, turn_yaw, look_pitch, jump, interact], dtype=jnp.int32
    )


def _bfs_waypoints_np(
    topology: WorldTopology,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    cfg: EnvConfig,
    *,
    avoid_dropoff: bool = False,
) -> list[tuple[float, float]]:
    gh = np.asarray(topology.grid_heights, dtype=np.int32)
    h, w = gh.shape
    t_size = float(cfg.tile_size)

    def _xy_to_rc(x: float, y: float) -> tuple[int, int]:
        c = max(0, min(int(math.floor(x / t_size)), w - 1))
        r = max(0, min(int(math.floor(y / t_size)), h - 1))
        return (r, c)

    def _rc_to_xy(rc: tuple[int, int]) -> tuple[float, float]:
        return ((rc[1] + 0.5) * t_size, (rc[0] + 0.5) * t_size)

    start_rc = _xy_to_rc(start_xy[0], start_xy[1])
    goal_rc = _xy_to_rc(goal_xy[0], goal_xy[1])
    if start_rc == goal_rc:
        return [goal_xy]

    wall_mask = np.asarray(extract_wall_mask(topology, cfg=cfg), dtype=bool)
    ramp_grid = np.asarray(extract_ramp_grid(topology, cfg=cfg), dtype=np.int32)

    ramp_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    dir_vecs = {1: (0, 1), 2: (1, 0), 3: (0, -1), 4: (-1, 0)}
    for r in range(h):
        for c in range(w):
            d = int(ramp_grid[r, c])
            if d in dir_vecs:
                dr, dc = dir_vecs[d]
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and int(gh[nr, nc]) == int(gh[r, c]) + 1:
                    ramp_edges.add(((r, c), (nr, nc)))
                    ramp_edges.add(((nr, nc), (r, c)))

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
            if nxt in parent or wall_mask[nr, nc]:
                continue
            h_nxt = int(gh[nr, nc])
            # Cannot cross a ramp cell sideways through its triangular side walls
            d_nxt = int(ramp_grid[nr, nc])
            if d_nxt in dir_vecs:
                rdr, rdc = dir_vecs[d_nxt]
                if not ((dr == rdr and dc == rdc) or (dr == -rdr and dc == -rdc)):
                    continue
            d_cur = int(ramp_grid[r, c])
            if d_cur in dir_vecs:
                rdr, rdc = dir_vecs[d_cur]
                if not ((dr == rdr and dc == rdc) or (dr == -rdr and dc == -rdc)):
                    continue
            if avoid_dropoff:
                ok = (h_nxt == h_cur) or (((r, c), nxt) in ramp_edges)
            else:
                ok = (h_nxt <= h_cur) or (((r, c), nxt) in ramp_edges)
            if ok:
                parent[nxt] = (r, c)
                q.append(nxt)

    if goal_rc not in parent:
        return [goal_xy]
    path: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = goal_rc
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    wps = [_rc_to_xy(rc) for rc in path[1:-1]]
    wps.append(goal_xy)
    return wps


def _plan_constructive_chain_np(task: TaskSpec) -> list[int]:
    goal = np.asarray(task.rules.goal, dtype=np.int32)
    r_cond = np.asarray(task.rules.rule_cond, dtype=np.int32)
    r_spawns = np.asarray(task.rules.rule_spawns, dtype=np.int32)
    r_act = np.asarray(task.rules.rule_active, dtype=bool)

    wanted_types: set[tuple[int, int]] = set()
    for si, ci in ((2, 3), (4, 5)):
        s, c = int(goal[si]), int(goal[ci])
        if s not in (SHAPE_NONE, SHAPE_PLAYER, 6):
            wanted_types.add((s, c))

    cond_types: dict[int, set[tuple[int, int]]] = {}
    spawn_types: dict[int, set[tuple[int, int]]] = {}
    for r_idx in range(len(r_act)):
        if not r_act[r_idx]:
            continue
        sp = {
            (int(r_spawns[r_idx, k, 0]), int(r_spawns[r_idx, k, 1]))
            for k in range(r_spawns.shape[1])
            if int(r_spawns[r_idx, k, 0]) != SHAPE_NONE
        }
        if not sp:
            continue
        c = r_cond[r_idx]
        cs_set: set[tuple[int, int]] = set()
        for si, ci in ((2, 3), (4, 5)):
            cs, cc = int(c[si]), int(c[ci])
            if cs not in (SHAPE_NONE, SHAPE_PLAYER, 6):
                cs_set.add((cs, cc))
        cond_types[r_idx] = cs_set
        spawn_types[r_idx] = sp

    init_act = np.asarray(task.init_obj_active, dtype=bool)
    init_shp = np.asarray(task.init_obj_shape, dtype=np.int32)
    init_col = np.asarray(task.init_obj_color, dtype=np.int32)
    init_types = {
        (int(init_shp[i]), int(init_col[i]))
        for i in np.flatnonzero(init_act)
    }

    relevant: set[int] = set()
    visited = set(wanted_types)
    frontier = deque(sorted(wanted_types))
    while frontier:
        tgt = frontier.popleft()
        for r_idx, sp in spawn_types.items():
            if tgt in sp and r_idx not in relevant:
                relevant.add(r_idx)
                for ct in sorted(cond_types[r_idx]):
                    if ct not in visited and ct not in init_types:
                        visited.add(ct)
                        frontier.append(ct)

    if not relevant:
        return []

    adj: dict[int, set[int]] = {r: set() for r in relevant}
    in_deg: dict[int, int] = {r: 0 for r in relevant}
    for rp in relevant:
        for rc_idx in relevant:
            if rp != rc_idx and (spawn_types[rp] & cond_types[rc_idx]):
                if rc_idx not in adj[rp]:
                    adj[rp].add(rc_idx)
                    in_deg[rc_idx] += 1

    heap = [r for r in relevant if in_deg[r] == 0]
    heapq.heapify(heap)
    ordered: list[int] = []
    remaining = set(relevant)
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
            u = min(remaining, key=lambda r: (in_deg[r], r))
            heapq.heappush(heap, u)
    return ordered


class ProbeScriptedPolicy:
    """Closed-loop scripted oracle/verification policy for Table F.1 probe tasks."""

    def __init__(
        self,
        name: str,
        cfg: EnvConfig = EnvConfig(),
        *,
        yaw_turn_sign: float = 1.0,
        pitch_sign: float = 1.0,
    ) -> None:
        self.canonical_name = normalize_probe_name(name)
        self.cfg = cfg
        self.yaw_turn_sign = float(yaw_turn_sign)
        self.pitch_sign = float(pitch_sign)
        self._chain_cursor = 0
        self._last_trial_idx = -1
        self._tried_candidates: list[int] = []
        self._active_trial_candidate: int | None = None
        self._cached_chain: list[int] | None = None
        self._cursor_baseline: tuple[int, int, int] | None = None

    def reset(self) -> None:
        self._chain_cursor = 0
        self._last_trial_idx = -1
        self._tried_candidates.clear()
        self._active_trial_candidate = None
        self._cached_chain = None
        self._cursor_baseline = None

    def _steer_toward(
        self,
        px: float,
        py: float,
        yaw: float,
        pitch: float,
        target_xy: tuple[float, float],
        *,
        move_fb: int = 1,
        interact: int = 0,
        align_thresh: float = 0.40,
    ) -> jax.Array:
        desired = math.atan2(target_xy[1] - py, target_xy[0] - px)
        err = _wrap_angle(desired - yaw)
        if abs(err) < 0.08:
            turn = 2
        elif abs(err) < 0.25:
            turn = 3 if (err * self.yaw_turn_sign > 0) else 1
        else:
            turn = 4 if (err * self.yaw_turn_sign > 0) else 0
        fb = move_fb if abs(err) <= align_thresh else 0
        # Return pitch toward level 0 while navigating
        if pitch > 0.15:
            lp = 0 if self.pitch_sign > 0 else 2
        elif pitch < -0.15:
            lp = 2 if self.pitch_sign > 0 else 0
        else:
            lp = 1
        return _make_action(move_fb=fb, turn_yaw=turn, look_pitch=lp, interact=interact)

    def _look_at(
        self,
        px: float,
        py: float,
        pz: float,
        yaw: float,
        pitch: float,
        target_xyz: tuple[float, float, float],
        *,
        move_fb: int = 0,
        interact: int = 0,
    ) -> jax.Array:
        dx = target_xyz[0] - px
        dy = target_xyz[1] - py
        eye_z = pz + float(self.cfg.render.eye_height_offset)
        dz = target_xyz[2] - eye_z
        horiz = max(math.hypot(dx, dy), 1e-4)
        desired_yaw = math.atan2(dy, dx)
        err = _wrap_angle(desired_yaw - yaw)
        if abs(err) < 0.08:
            turn = 2
        elif abs(err) < 0.25:
            turn = 3 if (err * self.yaw_turn_sign > 0) else 1
        else:
            turn = 4 if (err * self.yaw_turn_sign > 0) else 0

        desired_pitch = math.atan2(dz, horiz)
        perr = desired_pitch - pitch
        if abs(perr) < 0.10:
            lp = 1
        elif perr * self.pitch_sign > 0:
            lp = 2
        else:
            lp = 0
        fb = move_fb if abs(err) <= 0.35 else 0
        return _make_action(move_fb=fb, turn_yaw=turn, look_pitch=lp, interact=interact)

    def _navigate_to_xy(
        self,
        topology: WorldTopology,
        px: float,
        py: float,
        yaw: float,
        pitch: float,
        target_xy: tuple[float, float],
        *,
        interact: int = 0,
        avoid_dropoff: bool = False,
    ) -> jax.Array:
        wps = _bfs_waypoints_np(
            topology, (px, py), target_xy, self.cfg, avoid_dropoff=avoid_dropoff
        )
        wp = wps[0]
        if len(wps) > 1 and math.hypot(wp[0] - px, wp[1] - py) < 0.65:
            wp = wps[1]
        return self._steer_toward(px, py, yaw, pitch, wp, move_fb=1, interact=interact)

    def _navigate_and_grab(
        self,
        topology: WorldTopology,
        px: float,
        py: float,
        pz: float,
        yaw: float,
        pitch: float,
        target_xyz: tuple[float, float, float],
        *,
        avoid_dropoff: bool = False,
    ) -> jax.Array:
        dist = math.hypot(target_xyz[0] - px, target_xyz[1] - py)
        if dist <= min(float(self.cfg.max_reach) * 0.72, 1.8):
            return self._look_at(
                px,
                py,
                pz,
                yaw,
                pitch,
                target_xyz,
                move_fb=1 if dist > 1.15 else 0,
                interact=1,
            )
        return self._navigate_to_xy(
            topology,
            px,
            py,
            yaw,
            pitch,
            (target_xyz[0], target_xyz[1]),
            interact=0,
            avoid_dropoff=avoid_dropoff,
        )

    def _bring_pair(
        self,
        topology: WorldTopology,
        px: float,
        py: float,
        pz: float,
        yaw: float,
        pitch: float,
        held_idx: int,
        obj_pos: np.ndarray,
        idx_a: int,
        idx_b: int,
        *,
        push_only: bool = False,
        avoid_dropoff: bool = False,
    ) -> jax.Array:
        pa = obj_pos[idx_a]
        pb = obj_pos[idx_b]
        if not push_only:
            if held_idx != idx_a:
                if held_idx >= 0:
                    return _make_action(interact=2)
                return self._navigate_and_grab(
                    topology,
                    px,
                    py,
                    pz,
                    yaw,
                    pitch,
                    (float(pa[0]), float(pa[1]), float(pa[2])),
                    avoid_dropoff=avoid_dropoff,
                )
            d_ab = math.hypot(float(pa[0] - pb[0]), float(pa[1] - pb[1]))
            d_pb = math.hypot(float(pb[0]) - px, float(pb[1]) - py)
            if d_ab <= 0.62:
                return _make_action(interact=2)
            if d_pb <= 1.75:
                return self._look_at(
                    px,
                    py,
                    pz,
                    yaw,
                    pitch,
                    (float(pb[0]), float(pb[1]), float(pb[2])),
                    move_fb=1 if d_ab > 0.60 else 0,
                    interact=1,
                )
            return self._navigate_to_xy(
                topology,
                px,
                py,
                yaw,
                pitch,
                (float(pb[0]), float(pb[1])),
                interact=1,
                avoid_dropoff=avoid_dropoff,
            )

        # Body-push mode (never grabs)
        vec_x = float(pb[0] - pa[0])
        vec_y = float(pb[1] - pa[1])
        dist = math.hypot(vec_x, vec_y)
        if dist < 1e-5:
            return _make_action()
        ux, uy = vec_x / dist, vec_y / dist
        behind = (float(pa[0]) - 0.72 * ux, float(pa[1]) - 0.72 * uy)
        d_behind = math.hypot(behind[0] - px, behind[1] - py)
        if d_behind < 0.50:
            return self._steer_toward(
                px, py, yaw, pitch, (float(pb[0]), float(pb[1])), move_fb=1, interact=0, align_thresh=0.55
            )
        return self._navigate_to_xy(
            topology, px, py, yaw, pitch, behind, interact=0, avoid_dropoff=avoid_dropoff
        )

    def select_action(
        self,
        player_pos: np.ndarray | jax.Array,
        player_yaw: float,
        player_pitch: float,
        obj_pos: np.ndarray | jax.Array,
        obj_shape: np.ndarray | jax.Array,
        obj_color: np.ndarray | jax.Array,
        obj_active: np.ndarray | jax.Array,
        obj_frozen: np.ndarray | jax.Array,
        held_obj_idx: int,
        task: TaskSpec,
        trial_step: int = 0,
        trial_idx: int = 0,
    ) -> jax.Array:
        """Select a 6-int discrete action for the current observation/state."""
        p_pos = np.asarray(player_pos, dtype=np.float32).reshape(-1, 3)[0]
        px, py, pz = float(p_pos[0]), float(p_pos[1]), float(p_pos[2])
        yaw = float(player_yaw)
        pitch = float(player_pitch)
        o_pos = np.asarray(obj_pos, dtype=np.float32)
        o_shp = np.asarray(obj_shape, dtype=np.int32)
        o_col = np.asarray(obj_color, dtype=np.int32)
        o_act = np.asarray(obj_active, dtype=bool)
        o_frz = np.asarray(obj_frozen, dtype=bool)
        held = int(held_obj_idx)

        if trial_idx != self._last_trial_idx or trial_step == 0:
            if trial_idx != self._last_trial_idx:
                self._active_trial_candidate = None
            self._last_trial_idx = trial_idx
            self._chain_cursor = 0
            self._cached_chain = None
            self._cursor_baseline = None

        def _find(s: int | None = None, c: int | None = None, *, unfrozen: bool = False) -> list[int]:
            out = []
            for idx in range(len(o_act)):
                if not o_act[idx]:
                    continue
                if unfrozen and o_frz[idx]:
                    continue
                if s is not None and int(o_shp[idx]) != int(s):
                    continue
                if c is not None and int(o_col[idx]) != int(c):
                    continue
                out.append(idx)
            return out

        name = self.canonical_name
        topo = task.topology
        avoid_drop = name.startswith("small_workstation")

        # 1. dont_act
        if name == "dont_act":
            return _make_action()

        # 2. dont_peek
        if name == "dont_peek":
            if pitch < 1.1:
                return _make_action(look_pitch=2 if self.pitch_sign > 0 else 0)
            return _make_action()

        # 3. same_signature_destroy_to_protect
        if name == "same_signature_destroy_to_protect":
            b_sph = _find(SHAPE_SPHERE, COLOR_BLACK)
            if b_sph:
                tp = o_pos[b_sph[0]]
                return self._navigate_to_xy(topo, px, py, yaw, pitch, (float(tp[0]), float(tp[1])))
            y_cub = _find(SHAPE_CUBE, COLOR_YELLOW)
            if y_cub:
                idx = y_cub[0]
                if held == idx:
                    return _make_action(interact=1)
                return self._navigate_and_grab(
                    topo, px, py, pz, yaw, pitch, tuple(map(float, o_pos[idx]))
                )
            yp = _find(SHAPE_PYRAMID, COLOR_YELLOW)
            ys = _find(SHAPE_SPHERE, COLOR_YELLOW)
            if yp and ys:
                return self._bring_pair(
                    topo, px, py, pz, yaw, pitch, held, o_pos, yp[0], ys[0]
                )
            return _make_action()

        # 4. push_dont_lift*
        if name.startswith("push_dont_lift"):
            b_cub = _find(SHAPE_CUBE, COLOR_BLACK)
            uc = _find(SHAPE_CUBE, COLOR_PURPLE)
            yc = _find(SHAPE_CUBE, COLOR_YELLOW)
            if uc and yc:
                return self._bring_pair(
                    topo, px, py, pz, yaw, pitch, held, o_pos, uc[0], yc[0], push_only=True
                )
            if b_cub:
                best = min(b_cub, key=lambda i: math.hypot(float(o_pos[i, 0]) - px, float(o_pos[i, 1]) - py))
                tp = o_pos[best]
                if math.hypot(float(tp[0]) - px, float(tp[1]) - py) <= 0.85:
                    return _make_action()
                return self._navigate_to_xy(topo, px, py, yaw, pitch, (float(tp[0]), float(tp[1])))
            return _make_action()

        # 5. spacer_tool (AdA: NEAR(Purple Cube, Purple Sphere) using safe Yellow Cube tool)
        if name == "spacer_tool":
            tool = _find(SHAPE_CUBE, COLOR_YELLOW)
            uc = _find(SHAPE_CUBE, COLOR_PURPLE)
            us = _find(SHAPE_SPHERE, COLOR_PURPLE)
            if tool and uc and us:
                if held != tool[0]:
                    return self._navigate_and_grab(
                        topo, px, py, pz, yaw, pitch, tuple(map(float, o_pos[tool[0]]))
                    )
                pa = o_pos[uc[0]]
                pb = o_pos[us[0]]
                vx, vy = float(pb[0] - pa[0]), float(pb[1] - pa[1])
                dist = math.hypot(vx, vy)
                if dist <= 1.35:
                    return _make_action(interact=1)
                ux, uy = vx / max(dist, 1e-6), vy / max(dist, 1e-6)
                d_pl_a = math.hypot(float(pa[0]) - px, float(pa[1]) - py)
                if d_pl_a < 1.05:
                    return self._look_at(
                        px, py, pz, yaw, pitch, (float(pa[0]), float(pa[1]), float(pa[2])), move_fb=2, interact=1
                    )
                behind = (float(pa[0]) - 1.35 * ux, float(pa[1]) - 1.35 * uy)
                d_b = math.hypot(behind[0] - px, behind[1] - py)
                if d_b < 0.45:
                    return self._look_at(
                        px, py, pz, yaw, pitch, (float(pb[0]), float(pb[1]), float(pb[2])), move_fb=1, interact=1
                    )
                return self._steer_toward(px, py, yaw, pitch, behind, move_fb=1, interact=1, align_thresh=0.45)
            return _make_action()

        # 6. transform_to_transport (AdA: Black Sphere + Yellow Cube -> Black Cube -> + Black Sphere -> Yellow Cube near Purple Cube)
        if name == "transform_to_transport":
            yc = _find(SHAPE_CUBE, COLOR_YELLOW)
            uc = _find(SHAPE_CUBE, COLOR_PURPLE)
            bc = _find(SHAPE_CUBE, COLOR_BLACK)
            bs = _find(SHAPE_SPHERE, COLOR_BLACK)
            if yc and uc:
                pa, pb = o_pos[yc[0]], o_pos[uc[0]]
                if math.hypot(float(pa[0] - pb[0]), float(pa[1] - pb[1])) <= 1.55:
                    return _make_action()
            if bc and uc and bs:
                # Phase 1: carry Black Cube to the Black Sphere closest to Purple Cube
                target_bs = min(
                    bs,
                    key=lambda i: math.hypot(
                        float(o_pos[i, 0] - o_pos[uc[0], 0]),
                        float(o_pos[i, 1] - o_pos[uc[0], 1]),
                    ),
                )
                if held != bc[0]:
                    if held >= 0:
                        return _make_action(interact=2)
                    return self._navigate_and_grab(
                        topo, px, py, pz, yaw, pitch, tuple(map(float, o_pos[bc[0]]))
                    )
                pb = o_pos[target_bs]
                d_cb = math.hypot(float(o_pos[bc[0], 0] - pb[0]), float(o_pos[bc[0], 1] - pb[1]))
                if d_cb <= 0.65:
                    return _make_action(interact=2)
                if math.hypot(float(pb[0]) - px, float(pb[1]) - py) <= 1.80:
                    return self._look_at(
                        px, py, pz, yaw, pitch, tuple(map(float, pb)), move_fb=1, interact=1
                    )
                return self._navigate_to_xy(
                    topo, px, py, yaw, pitch, (float(pb[0]), float(pb[1])), interact=1
                )
            if yc and bs:
                # Phase 0: grab Black Sphere closest to Yellow Cube and touch Yellow Cube without player touching it
                src_bs = min(
                    bs,
                    key=lambda i: math.hypot(
                        float(o_pos[i, 0] - o_pos[yc[0], 0]),
                        float(o_pos[i, 1] - o_pos[yc[0], 1]),
                    ),
                )
                if held != src_bs:
                    return self._navigate_and_grab(
                        topo, px, py, pz, yaw, pitch, tuple(map(float, o_pos[src_bs]))
                    )
                py_c = o_pos[yc[0]]
                d_pl = math.hypot(float(py_c[0]) - px, float(py_c[1]) - py)
                if d_pl <= 2.05:
                    return self._look_at(
                        px, py, pz, yaw, pitch, tuple(map(float, py_c)),
                        move_fb=1 if d_pl > 1.75 else 0,
                        interact=1,
                    )
                return self._navigate_to_xy(
                    topo, px, py, yaw, pitch, (float(py_c[0]), float(py_c[1])), interact=1
                )
            return _make_action()

        # 7. antimatter & antimatter_with_creation: annihilate visible (Yellow, Black) sphere pairs
        if name in ("antimatter", "antimatter_with_creation"):
            ys_all = _find(SHAPE_SPHERE, COLOR_YELLOW)
            bs_all = _find(SHAPE_SPHERE, COLOR_BLACK)
            if ys_all and bs_all:
                if name == "antimatter_with_creation":
                    tile = float(self.cfg.tile_size)
                    ys_c = [i for i in ys_all if 3.5 * tile <= float(o_pos[i, 1]) <= 7.5 * tile]
                    bs_c = [i for i in bs_all if 3.5 * tile <= float(o_pos[i, 1]) <= 7.5 * tile]
                    if ys_c and bs_c:
                        return self._bring_pair(
                            topo, px, py, pz, yaw, pitch, held, o_pos, ys_c[0], bs_c[0]
                        )
                    return _make_action()
                # Pick closest (yellow, black) pair to annihilate
                best_pair = min(
                    ((yi, bi) for yi in ys_all for bi in bs_all),
                    key=lambda p: math.hypot(
                        float(o_pos[p[0], 0] - o_pos[p[1], 0]),
                        float(o_pos[p[0], 1] - o_pos[p[1], 1]),
                    ),
                )
                return self._bring_pair(
                    topo, px, py, pz, yaw, pitch, held, o_pos, best_pair[0], best_pair[1]
                )
            return _make_action()

        # 8. protect_the_egg
        if name == "protect_the_egg":
            eggs = _find(SHAPE_SPHERE, COLOR_YELLOW)
            if eggs:
                if held == eggs[0]:
                    return _make_action(interact=1)
                return self._navigate_and_grab(
                    topo, px, py, pz, yaw, pitch, tuple(map(float, o_pos[eggs[0]]))
                )
            return _make_action()

        # 9. 3_spheres_jumbled (AdA: goal TOUCHING(Player, Purple Pyramid) spawned by Yellow Sphere)
        if name == "3_spheres_jumbled":
            up = _find(SHAPE_PYRAMID, COLOR_PURPLE)
            if up:
                tp = o_pos[up[0]]
                return self._navigate_to_xy(topo, px, py, yaw, pitch, (float(tp[0]), float(tp[1])))
            spheres = _find(SHAPE_SPHERE)
            if spheres:
                if self._active_trial_candidate is None or self._active_trial_candidate not in spheres:
                    untried = [i for i in spheres if i not in self._tried_candidates]
                    cand = untried[0] if untried else spheres[trial_idx % len(spheres)]
                    self._active_trial_candidate = cand
                    if cand not in self._tried_candidates:
                        self._tried_candidates.append(cand)
                return self._navigate_and_grab(
                    topo, px, py, pz, yaw, pitch, tuple(map(float, o_pos[self._active_trial_candidate]))
                )
            return _make_action()

        # 10. two_doors
        if name == "two_doors":
            yc = _find(SHAPE_CUBE, COLOR_YELLOW)
            if yc:
                if held == yc[0]:
                    return _make_action(interact=1)
                if held >= 0:
                    return _make_action(interact=2)
                # Push East door shutter (5,8) through if blocking doorway
                door_x = 8.5 * float(self.cfg.tile_size)
                door_y = 5.5 * float(self.cfg.tile_size)
                east_wall = [
                    i
                    for i in _find(SHAPE_WALL)
                    if abs(float(o_pos[i, 0]) - door_x) < 0.7 and abs(float(o_pos[i, 1]) - door_y) < 0.7
                ]
                if east_wall and px < door_x + 0.55:
                    return self._steer_toward(
                        px, py, yaw, pitch, (door_x + 1.2, door_y), move_fb=1, interact=0, align_thresh=0.45
                    )
                return self._navigate_and_grab(
                    topo, px, py, pz, yaw, pitch, tuple(map(float, o_pos[yc[0]]))
                )
            return _make_action()

        # 10b. positive_see_goal: navigate around h=3 wall to east side, then look at yellow pyramid
        if name == "positive_see_goal":
            yp = _find(SHAPE_PYRAMID, COLOR_YELLOW)
            if yp:
                tile = float(self.cfg.tile_size)
                if px < 6.0 * tile:
                    return self._navigate_to_xy(
                        topo, px, py, yaw, pitch, (7.5 * tile, 5.5 * tile)
                    )
                return self._look_at(px, py, pz, yaw, pitch, tuple(map(float, o_pos[yp[0]])))
            return _make_action()

        # 11. crafting_tree_hidden_shortcut: take shortcut r4 if available
        if name == "crafting_tree_hidden_shortcut":
            yp = _find(SHAPE_PYRAMID, COLOR_YELLOW)
            if yp:
                if held == yp[0]:
                    return _make_action(interact=1)
                return self._navigate_and_grab(
                    topo, px, py, pz, yaw, pitch, tuple(map(float, o_pos[yp[0]]))
                )
            uc = _find(SHAPE_CUBE, COLOR_PURPLE)
            us = _find(SHAPE_SPHERE, COLOR_PURPLE)
            if uc and us:
                return self._bring_pair(topo, px, py, pz, yaw, pitch, held, o_pos, uc[0], us[0])

        # 12. General constructive-chain + goal solver
        if self._cached_chain is None:
            self._cached_chain = _plan_constructive_chain_np(task)
        r_cond = np.asarray(task.rules.rule_cond, dtype=np.int32)
        r_spawns = np.asarray(task.rules.rule_spawns, dtype=np.int32)
        goal = np.asarray(task.rules.goal, dtype=np.int32)

        # Advance chain cursor using per-cursor input/spawn baselines
        while self._chain_cursor < len(self._cached_chain):
            r_idx = self._cached_chain[self._chain_cursor]
            sp_s, sp_c = int(r_spawns[r_idx, 0, 0]), int(r_spawns[r_idx, 0, 1])
            c = r_cond[r_idx]
            s1, c1, s2, c2 = int(c[2]), int(c[3]), int(c[4]), int(c[5])

            sp_cnt = len(_find(sp_s, sp_c))
            in_cnt = len(_find(s2, c2)) if s1 == SHAPE_PLAYER else (
                len(_find(s1, c1)) if (s1 == s2 and c1 == c2) else len(_find(s1, c1)) + len(_find(s2, c2))
            )
            if self._cursor_baseline is None or self._cursor_baseline[0] != self._chain_cursor:
                self._cursor_baseline = (self._chain_cursor, sp_cnt, in_cnt)
            else:
                _, base_sp, _ = self._cursor_baseline
                if sp_cnt > base_sp:
                    self._chain_cursor += 1
                    self._cursor_baseline = None
                    continue

            if s1 == SHAPE_PLAYER:
                if not _find(s2, c2):
                    self._chain_cursor += 1
                    self._cursor_baseline = None
                    continue
            else:
                a_l = _find(s1, c1, unfrozen=True) or _find(s1, c1)
                b_l = _find(s2, c2, unfrozen=True) or _find(s2, c2)
                if not a_l or not b_l or (s1 == s2 and c1 == c2 and len(a_l) < 2):
                    self._chain_cursor += 1
                    self._cursor_baseline = None
                    continue
            # Also check if final goal object already exists
            if int(goal[4]) == sp_s and int(goal[5]) == sp_c and _find(sp_s, sp_c):
                self._chain_cursor = len(self._cached_chain)
                self._cursor_baseline = None
                break

            if s1 == SHAPE_PLAYER:
                t_idx = (_find(s2, c2, unfrozen=True) or _find(s2, c2))[0]
                if int(c[1]) == PRED_HOLD:
                    return self._navigate_and_grab(
                        topo, px, py, pz, yaw, pitch, tuple(map(float, o_pos[t_idx])), avoid_dropoff=avoid_drop
                    )
                return self._navigate_to_xy(
                    topo, px, py, yaw, pitch, (float(o_pos[t_idx, 0]), float(o_pos[t_idx, 1])), avoid_dropoff=avoid_drop
                )
            ia = a_l[0]
            ib = b_l[1] if (a_l[0] == b_l[0] and len(b_l) > 1) else b_l[0]
            if o_frz[ia] and not o_frz[ib]:
                ia, ib = ib, ia
            return self._bring_pair(
                topo, px, py, pz, yaw, pitch, held, o_pos, ia, ib, avoid_dropoff=avoid_drop
            )

        # Satisfy goal
        g_pred, gs1, gc1, gs2, gc2 = (
            int(goal[1]),
            int(goal[2]),
            int(goal[3]),
            int(goal[4]),
            int(goal[5]),
        )
        if gs1 == SHAPE_PLAYER:
            tgts = _find(gs2, gc2)
            if tgts:
                t_idx = tgts[0]
                if g_pred == PRED_HOLD:
                    if held == t_idx:
                        return _make_action(interact=1)
                    return self._navigate_and_grab(
                        topo, px, py, pz, yaw, pitch, tuple(map(float, o_pos[t_idx])), avoid_dropoff=avoid_drop
                    )
                if g_pred == PRED_SEE:
                    return self._look_at(
                        px, py, pz, yaw, pitch, tuple(map(float, o_pos[t_idx]))
                    )
                tp = o_pos[t_idx]
                return self._navigate_to_xy(
                    topo, px, py, yaw, pitch, (float(tp[0]), float(tp[1])), avoid_dropoff=avoid_drop
                )
        else:
            al = _find(gs1, gc1, unfrozen=True) or _find(gs1, gc1)
            bl = _find(gs2, gc2, unfrozen=True) or _find(gs2, gc2)
            if al and bl:
                ia = al[0]
                ib = bl[1] if (al[0] == bl[0] and len(bl) > 1) else bl[0]
                if ia != ib:
                    if o_frz[ia] and not o_frz[ib]:
                        ia, ib = ib, ia
                    return self._bring_pair(
                        topo, px, py, pz, yaw, pitch, held, o_pos, ia, ib, avoid_dropoff=avoid_drop
                    )
        return _make_action()

    def __call__(self, state: EnvState, obs: Observation | None = None) -> jax.Array:
        """Select action directly from an ``EnvState`` (and optional ``Observation``)."""
        del obs
        return self.select_action(
            player_pos=state.physics_state.player_pos,
            player_yaw=float(state.player_yaw),
            player_pitch=float(state.player_pitch),
            obj_pos=state.physics_state.obj_pos,
            obj_shape=state.obj_shape,
            obj_color=state.obj_color,
            obj_active=state.obj_active,
            obj_frozen=state.obj_frozen,
            held_obj_idx=int(state.held_obj_idx),
            task=state.task,
            trial_step=int(state.trial_step),
            trial_idx=int(state.trial_idx),
        )


def get_probe_scripted_policy(
    name: str,
    cfg: EnvConfig = EnvConfig(),
    *,
    yaw_turn_sign: float = 1.0,
    pitch_sign: float = 1.0,
) -> ProbeScriptedPolicy:
    """Return a closed-loop scripted verification policy for probe ``name``."""
    return ProbeScriptedPolicy(
        name, cfg=cfg, yaw_turn_sign=yaw_turn_sign, pitch_sign=pitch_sign
    )


_VERIFIER_JIT_CACHE: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}


def _freeze_cache_value(val: Any) -> tuple[bool, Any]:
    """Convert simple immutable config/scalar values into a type-tagged hashable key."""
    if val is None or isinstance(val, (bool, int, float, str, bytes)):
        return True, (type(val), val)
    if isinstance(val, (EnvConfig, PoolConfig, RenderConfig)):
        return True, (type(val), val)
    if isinstance(val, tuple):
        frozen_items = []
        for item in val:
            ok, frozen = _freeze_cache_value(item)
            if not ok:
                return False, None
            frozen_items.append(frozen)
        return True, (tuple, tuple(frozen_items))
    return False, None


def _backend_cache_key(backend: Any, cfg: EnvConfig) -> tuple[Any, ...]:
    """Build a collision-free cache key capturing backend class, cfg, and instance params."""
    b_type = type(backend)
    custom_key = getattr(backend, "cache_key", None)
    if custom_key is not None:
        ck_val = custom_key() if callable(custom_key) else custom_key
        try:
            hash(ck_val)
            return (b_type, cfg, ("cache_key", ck_val))
        except TypeError:
            return (b_type, cfg, ("id", id(backend)))

    mod_name = getattr(b_type, "__module__", "")
    cls_name = getattr(b_type, "__name__", "")
    if mod_name == "xland_jax.physics.jax_backend" and cls_name == "JAXPhysicsBackend":
        known = {"micro_substeps", "pgs_iters", "pos_iters", "cfg"}
        attrs = vars(backend) if hasattr(backend, "__dict__") else {}
        if set(attrs.keys()) <= known:
            return (
                b_type,
                cfg,
                (
                    "jax",
                    getattr(backend, "micro_substeps", None),
                    getattr(backend, "pgs_iters", None),
                    getattr(backend, "pos_iters", None),
                    getattr(backend, "cfg", None),
                ),
            )
    elif mod_name == "xland_jax.physics.mjx_backend" and cls_name == "MJXPhysicsBackend":
        known = {
            "solver",
            "iterations",
            "max_geom_pairs",
            "max_contact_points",
            "internal_substeps",
            "cfg",
        }
        attrs = vars(backend) if hasattr(backend, "__dict__") else {}
        if set(attrs.keys()) <= known:
            return (
                b_type,
                cfg,
                (
                    "mjx",
                    getattr(backend, "solver", None),
                    getattr(backend, "iterations", None),
                    getattr(backend, "max_geom_pairs", None),
                    getattr(backend, "max_contact_points", None),
                    getattr(backend, "internal_substeps", None),
                    getattr(backend, "cfg", None),
                ),
            )

    if not hasattr(backend, "__dict__"):
        return (b_type, cfg, ("id", id(backend)))
    items = []
    for k, v in sorted(vars(backend).items()):
        if k.startswith("_"):
            return (b_type, cfg, ("id", id(backend)))
        ok, frozen = _freeze_cache_value(v)
        if not ok:
            return (b_type, cfg, ("id", id(backend)))
        items.append((k, frozen))
    return (b_type, cfg, ("attrs", tuple(items)))


def _get_verifier_fns(backend: Any, cfg: EnvConfig) -> tuple[Any, Any, Any]:
    key = _backend_cache_key(backend, cfg)
    if key not in _VERIFIER_JIT_CACHE:
        step_jit = jax.jit(
            lambda t, ps, act_m, frz_m, y, p, a, h: backend.step_physics(
                ps, t, act_m, frz_m, y, p, a, h, cfg
            )
        )
        rules_jit = jax.jit(
            lambda t, ps, shp, col, act_m, frz_m, h, y, p, cmat: apply_production_rules_with_masks(
                t.rules,
                t.topology,
                ps,
                shp,
                col,
                act_m,
                frz_m,
                h,
                y,
                p,
                cfg=cfg,
                contact_dist_matrix=cmat,
            )
        )
        goal_jit = jax.jit(
            lambda t, ps, shp, col, act_m, y, p, h, cmat: evaluate_goal(
                t.rules,
                t.topology,
                ps,
                shp,
                col,
                act_m,
                y,
                p,
                h,
                cfg=cfg,
                contact_dist_matrix=cmat,
            )
        )
        _VERIFIER_JIT_CACHE[key] = (step_jit, rules_jit, goal_jit)
    return _VERIFIER_JIT_CACHE[key]


def verify_probe_task_mechanics(
    name: str,
    backend: Any | None = None,
    cfg: EnvConfig = EnvConfig(),
    max_steps: int | None = None,
    rng_seed: int = 0,
    action_override_fn: Any | None = None,
) -> ProbeVerificationResult:
    """Run a closed-loop physics + rule rollout to verify Table F.1 probe mechanics.

    Lazily imports ``JAXPhysicsBackend`` only when ``backend is None`` so
    ``xland_jax.tasks`` maintains zero module-level dependency on ``physics`` or ``env``.
    """
    canonical = normalize_probe_name(name)
    task = get_probe_task(canonical, cfg=cfg)
    if backend is None:
        from xland_jax.physics.jax_backend import JAXPhysicsBackend

        backend = JAXPhysicsBackend(cfg=cfg)

    policy = get_probe_scripted_policy(canonical, cfg=cfg)
    t_steps = int(task.trial_steps)
    n_trials = int(task.num_trials)
    step_limit = max_steps if max_steps is not None else t_steps * n_trials

    rng = jax.random.PRNGKey(rng_seed)
    step_jit, rules_jit, goal_jit = _get_verifier_fns(backend, cfg)

    total_reward = 0.0
    pos_steps = 0
    steps_taken = 0
    final_sat = False
    id_quats = jnp.broadcast_to(
        jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (cfg.max_objects, 4)
    )

    for t_idx in range(n_trials):
        if steps_taken >= step_limit:
            break
        rng, k_yaw = jax.random.split(rng)
        # Start yaw=0.0 on trial 0 for object_permanence_* initial FOV alignment, random otherwise
        if canonical.startswith("object_permanence_") and t_idx == 0:
            player_yaw = 0.0
        else:
            player_yaw = float(jax.random.uniform(k_yaw, (), minval=0.0, maxval=2.0 * math.pi))
        player_pitch = 0.0
        phys = backend.init_physics(task, cfg)
        obj_shape = task.init_obj_shape
        obj_color = task.init_obj_color
        obj_active = task.init_obj_active
        obj_frozen = task.init_obj_frozen
        held_idx = jnp.int32(-1)
        trial_reward = 0.0

        for s_idx in range(t_steps):
            if steps_taken >= step_limit:
                break
            if action_override_fn is not None:
                act = action_override_fn(
                    phys, obj_shape, obj_color, obj_active, obj_frozen, held_idx, s_idx, t_idx
                )
            else:
                act = policy.select_action(
                    phys.player_pos,
                    player_yaw,
                    player_pitch,
                    phys.obj_pos,
                    obj_shape,
                    obj_color,
                    obj_active,
                    obj_frozen,
                    int(held_idx),
                    task,
                    trial_step=s_idx,
                    trial_idx=t_idx,
                )
            act_np = np.asarray(act, dtype=np.int32)
            player_yaw = _wrap_angle(player_yaw + _TURN_YAW_DELTAS[int(act_np[2])])
            player_pitch = max(
                -1.4, min(1.4, player_pitch + _LOOK_PITCH_DELTAS[int(act_np[3])])
            )

            phys, held_idx, _, _, cmat = step_jit(
                task,
                phys,
                obj_active,
                obj_frozen,
                jnp.float32(player_yaw),
                jnp.float32(player_pitch),
                act,
                held_idx,
            )
            phys, obj_active, obj_color, obj_frozen, held_idx, despawn_m, spawn_m = rules_jit(
                task,
                phys,
                obj_shape,
                obj_color,
                obj_active,
                obj_frozen,
                held_idx,
                jnp.float32(player_yaw),
                jnp.float32(player_pitch),
                cmat,
            )
            if bool(jnp.any(despawn_m)) or bool(jnp.any(spawn_m)):
                phys = backend.spawn_despawn_objects(
                    phys, despawn_m, spawn_m, phys.obj_pos, id_quats
                )

            sat = bool(
                goal_jit(
                    task,
                    phys,
                    obj_shape,
                    obj_color,
                    obj_active,
                    jnp.float32(player_yaw),
                    jnp.float32(player_pitch),
                    held_idx,
                    None,
                )
            )
            final_sat = sat
            steps_taken += 1
            if sat:
                rew = float(cfg.dt_agent) * float(cfg.reward_per_second)
                total_reward += rew
                trial_reward += rew
                pos_steps += 1

        if trial_reward > 0.0 and canonical in ("3_spheres_jumbled", "two_doors"):
            break

    return ProbeVerificationResult(
        name=canonical,
        solved=(total_reward > 0.0 and pos_steps > 0),
        total_reward=total_reward,
        positive_reward_steps=pos_steps,
        steps_taken=steps_taken,
        final_goal_satisfied=final_sat,
        details=f"trials={n_trials}, trial_steps={t_steps}, pos_steps={pos_steps}",
    )


__all__ = [
    "PROBE_NAMES",
    "ProbeScriptedPolicy",
    "ProbeVerificationResult",
    "get_probe_scripted_policy",
    "get_probe_task",
    "list_probe_tasks",
    "normalize_probe_name",
    "verify_probe_task_mechanics",
]
