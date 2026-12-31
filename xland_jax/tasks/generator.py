"""Pure-JAX Appendix A.2 procedural task and rule-graph generator for XLand 2.0.

Implements backward-chaining linear and branching 2-subchain crafting DAGs
(depth ``L in {0..4}``), multi-spawn outputs (``1..3`` per rule), multi-copy
initial ingredients (``1..2`` copies), distractor objects (``0..10``),
initial and intermediate-crafted dead-end rules (``0..4``, including
``PRED_SEE``/``PRED_NEAR``/``PRED_TOUCHING``/``PRED_HOLD``),
solvability-preserving frozen object sampling, uniform 3-mechanism rule hiding,
directed reachability placement, and yaw-invariant ``t=0`` pre-solved rejection
under ``jax.jit`` and ``jax.vmap``.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from xland_jax.config import EnvConfig
from xland_jax.rules import (
    apply_production_rules_with_masks,
    apply_rule_hiding,
    check_line_of_sight,
    encode_rules_unmasked,
    evaluate_predicate_matrix,
    get_shape_half_extents,
)
from xland_jax.types import (
    COLOR_BLACK,
    COLOR_HIDDEN,
    COLOR_NONE,
    COLOR_PURPLE,
    COLOR_YELLOW,
    PRED_HIDDEN_RULE,
    PRED_HOLD,
    PRED_NEAR,
    PRED_NONE,
    PRED_SEE,
    PRED_TOUCHING,
    SHAPE_CUBE,
    SHAPE_HIDDEN_RULE,
    SHAPE_NONE,
    SHAPE_PLAYER,
    SHAPE_PYRAMID,
    SHAPE_SPHERE,
    SHAPE_WALL,
    PhysicsState,
    RuleSet,
    TaskSpec,
    WorldTopology,
)
from xland_jax.worldgen import (
    compute_reachability,
    compute_reachability_matrix,
    generate_topology,
    world_pos_to_cell,
)
from xland_jax.worldgen.greedy_mesh import INACTIVE_Z_SENTINEL, extract_wall_mask

_MAX_INIT_OBJECTS_CAP: int = 20
_MAX_CHAIN_LEN_CAP: int = 4
_MAX_DISTRACTORS_CAP: int = 10
_MAX_DEAD_ENDS_CAP: int = 4
_MAX_MULTICOPY_SCAN: int = 8
_MAX_RESAMPLE_ATTEMPTS: int = 24
_NUM_PHYS_TYPES: int = 12

_TRAIN_TASK_TAG: int = 0x5441534B
_EVAL_TASK_TAG: int = 0x4556544B

# Physical type lookup: tid in 0..11 -> (shape in {1..4}, color in {1..3})
# Matches hiding.py convention: tid = (shape - 1) * 3 + (color - 1)
_PHYS_TYPES = np.array(
    [
        [SHAPE_WALL, COLOR_BLACK],
        [SHAPE_WALL, COLOR_PURPLE],
        [SHAPE_WALL, COLOR_YELLOW],
        [SHAPE_CUBE, COLOR_BLACK],
        [SHAPE_CUBE, COLOR_PURPLE],
        [SHAPE_CUBE, COLOR_YELLOW],
        [SHAPE_SPHERE, COLOR_BLACK],
        [SHAPE_SPHERE, COLOR_PURPLE],
        [SHAPE_SPHERE, COLOR_YELLOW],
        [SHAPE_PYRAMID, COLOR_BLACK],
        [SHAPE_PYRAMID, COLOR_PURPLE],
        [SHAPE_PYRAMID, COLOR_YELLOW],
    ],
    dtype=np.int32,
)
_PHYS_SHAPES = _PHYS_TYPES[:, 0]
_PHYS_COLORS = _PHYS_TYPES[:, 1]
_EVAL_NUM_TRIALS = np.array([1, 2, 3, 5, 8, 13], dtype=np.int32)
_YAW_PROBE_8 = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False, dtype=np.float32)
_BRANCH_PREDS = np.array([PRED_TOUCHING, PRED_NEAR, PRED_SEE], dtype=np.int32)

# Role tags for initial object buffer
_ROLE_NONE: int = 0
_ROLE_GOAL_MAIN: int = 1
_ROLE_GOAL_PARTNER: int = 2
_ROLE_CHAIN_ROOT: int = 3
_ROLE_CHAIN_PARTNER: int = 4
_ROLE_DISTRACTOR: int = 5


def _masked_choice(rng: jax.Array, valid_mask: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Sample uniformly over True entries in 1D ``valid_mask``; returns ``(idx, any_valid)``."""
    any_valid = jnp.any(valid_mask)
    scores = jax.random.uniform(rng, valid_mask.shape, dtype=jnp.float32)
    masked_scores = jnp.where(valid_mask, scores, jnp.float32(-1.0))
    idx = jnp.argmax(masked_scores).astype(jnp.int32)
    return idx, any_valid


def _compute_ramp_cell_mask(topology: WorldTopology, cfg: EnvConfig) -> jax.Array:
    """Return ``(H, W) bool`` mask of grid cells covered by active ramps."""
    h_cells, w_cells = cfg.grid_size
    t_size = float(cfg.tile_size)
    rr, cc = jnp.meshgrid(
        jnp.arange(h_cells, dtype=jnp.float32),
        jnp.arange(w_cells, dtype=jnp.float32),
        indexing="ij",
    )
    cx = (cc + 0.5) * t_size
    cy = (rr + 0.5) * t_size

    dx = cx[..., None] - topology.ramp_pos[None, None, :, 0]
    dy = cy[..., None] - topology.ramp_pos[None, None, :, 1]
    cos_y = jnp.cos(topology.ramp_yaw)[None, None, :]
    sin_y = jnp.sin(topology.ramp_yaw)[None, None, :]
    lx = dx * cos_y + dy * sin_y
    ly = -dx * sin_y + dy * cos_y

    hx = topology.ramp_size[None, None, :, 0]
    hy = topology.ramp_size[None, None, :, 1]
    on_ramp = (
        topology.ramp_active[None, None, :]
        & (jnp.abs(lx) < (hx - 1e-3))
        & (jnp.abs(ly) < (hy - 1e-3))
    )
    return jnp.any(on_ramp, axis=-1)


@partial(
    jax.jit,
    static_argnames=(
        "split",
        "cfg",
        "min_chain_len",
        "max_chain_len",
        "branch_prob",
        "hiding_mode",
        "max_distractors",
        "max_dead_ends",
        "allow_wall_goals",
        "goal_profile",
        "spawn_spread_mode",
        "restraint_prob",
        "obj_obj_rule_prob",
        "allow_wall_craft",
        "push_only_prob",
        "allow_frozen",
    ),
)
def _generate_task_from_topology_jit(
    rng: jax.Array,
    topology: WorldTopology,
    split: str,
    cfg: EnvConfig,
    min_chain_len: int = 0,
    max_chain_len: int = _MAX_CHAIN_LEN_CAP,
    branch_prob: float = 0.50,
    hiding_mode: str = "uniform",
    max_distractors: int = _MAX_DISTRACTORS_CAP,
    max_dead_ends: int = _MAX_DEAD_ENDS_CAP,
    allow_wall_goals: bool = True,
    goal_profile: str = "legacy",
    spawn_spread_mode: str = "full",
    restraint_prob: float = 0.0,
    obj_obj_rule_prob: float = -1.0,
    allow_wall_craft: bool = True,
    push_only_prob: float = 0.0,
    allow_frozen: bool = True,
) -> TaskSpec:
    """JIT-compiled Appendix A.2 task generator conditioned on a fixed ``WorldTopology``."""
    tag = _TRAIN_TASK_TAG if split == "train" else _EVAL_TASK_TAG
    base_rng = jax.random.fold_in(rng, tag)
    rng_trials, rng_steps, rng_loop, rng_rest, rng_push = jax.random.split(base_rng, 5)

    n_obj = cfg.max_objects
    max_init_objs = min(_MAX_INIT_OBJECTS_CAP, n_obj)
    max_rules = cfg.max_rules
    max_chain_len = min(max(0, int(max_chain_len)), _MAX_CHAIN_LEN_CAP, max_rules)
    min_chain_len = min(max(0, int(min_chain_len)), max_chain_len)
    eff_max_distractors = min(max(0, int(max_distractors)), _MAX_DISTRACTORS_CAP)
    eff_max_dead_ends = min(max(0, int(max_dead_ends)), _MAX_DEAD_ENDS_CAP)
    eff_branch_prob = float(branch_prob)
    max_spawns = cfg.max_spawns_per_rule
    max_multi = min(3, max_spawns)
    h_cells, w_cells = cfg.grid_size
    n_cells = h_cells * w_cells
    t_size = float(cfg.tile_size)
    h_step = float(cfg.height_step)

    slot_shapes = jnp.asarray(cfg.pool.slot_shapes(), dtype=jnp.int32)
    phys_shapes = jnp.asarray(_PHYS_SHAPES, dtype=jnp.int32)
    phys_colors = jnp.asarray(_PHYS_COLORS, dtype=jnp.int32)
    phys_ids = jnp.arange(_NUM_PHYS_TYPES, dtype=jnp.int32)
    eval_num_trials = jnp.asarray(_EVAL_NUM_TRIALS, dtype=jnp.int32)
    yaw_probe_8 = jnp.asarray(_YAW_PROBE_8, dtype=jnp.float32)
    branch_preds = jnp.asarray(_BRANCH_PREDS, dtype=jnp.int32)
    pool_cap_by_shape = jnp.array(
        [
            0,
            cfg.pool.num_walls,
            cfg.pool.num_cubes,
            cfg.pool.num_spheres,
            cfg.pool.num_pyramids,
        ],
        dtype=jnp.int32,
    )
    valid_phys_type = jnp.array(
        [
            int(
                [
                    0,
                    cfg.pool.num_walls,
                    cfg.pool.num_cubes,
                    cfg.pool.num_spheres,
                    cfg.pool.num_pyramids,
                ][(tid // 3) + 1]
            )
            > 0
            for tid in range(_NUM_PHYS_TYPES)
        ],
        dtype=jnp.bool_,
    )

    # -------------------------------------------------------------------------
    # Step 0: Topology reachability & cell-level geometric precomputations
    # -------------------------------------------------------------------------
    reachable_mask = compute_reachability(topology, cfg=cfg)  # (H, W)
    reach_mat = compute_reachability_matrix(topology, cfg=cfg)  # (N_cells, N_cells)
    wall_mask = extract_wall_mask(topology, cfg=cfg)  # (H, W)
    ramp_mask = _compute_ramp_cell_mask(topology, cfg)  # (H, W)

    flat_ok_2d = reachable_mask & (~wall_mask) & (~ramp_mask)
    flat_ok_2d = jnp.where(
        jnp.any(flat_ok_2d), flat_ok_2d, reachable_mask & (~wall_mask)
    )
    flat_ok_2d = jnp.where(jnp.any(flat_ok_2d), flat_ok_2d, reachable_mask)
    flat_ok = flat_ok_2d.reshape((n_cells,))
    n_flat_ok = jnp.sum(flat_ok.astype(jnp.int32))

    rr, cc = jnp.meshgrid(
        jnp.arange(h_cells, dtype=jnp.int32),
        jnp.arange(w_cells, dtype=jnp.int32),
        indexing="ij",
    )
    cell_r = rr.reshape((n_cells,))
    cell_c = cc.reshape((n_cells,))
    cell_x = (cell_c.astype(jnp.float32) + 0.5) * t_size
    cell_y = (cell_r.astype(jnp.float32) + 0.5) * t_size
    cell_xy = jnp.stack([cell_x, cell_y], axis=-1)  # (N_cells, 2)
    cell_heights = topology.grid_heights.reshape((n_cells,))
    cell_floor_z = cell_heights.astype(jnp.float32) * h_step
    cell_ids = jnp.arange(n_cells, dtype=jnp.int32)

    spawn_cell = world_pos_to_cell(topology.spawn_pos, cfg=cfg)
    spawn_flat = spawn_cell[0] * w_cells + spawn_cell[1]

    # Distance matrices between cell centers
    diff_xy = cell_xy[:, None, :] - cell_xy[None, :, :]
    dist_mat = jnp.linalg.norm(diff_xy, axis=-1)  # (N_cells, N_cells)
    dist_to_spawn = jnp.linalg.norm(
        cell_xy - topology.spawn_pos[None, :2], axis=-1
    )  # (N_cells,)

    # Same-height 4-adjacent unobstructed cells (dist = tile_size = 1.5m -> near <= 1.0m)
    manhattan_mat = jnp.abs(cell_r[:, None] - cell_r[None, :]) + jnp.abs(
        cell_c[:, None] - cell_c[None, :]
    )
    adj_same_h = (
        (manhattan_mat == 1)
        & (cell_heights[:, None] == cell_heights[None, :])
        & reach_mat
        & reach_mat.T
        & flat_ok[:, None]
        & flat_ok[None, :]
    )

    # Check static terrain occlusion from spawn eye_pos to each cell's object height
    eye_pos = topology.spawn_pos + jnp.array(
        [0.0, 0.0, float(cfg.render.eye_height_offset)], dtype=jnp.float32
    )
    empty_obj_pos = jnp.full((n_obj, 3), INACTIVE_Z_SENTINEL, dtype=jnp.float32)
    empty_obj_quat = jnp.broadcast_to(
        jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (n_obj, 4)
    )
    empty_obj_active = jnp.zeros((n_obj,), dtype=jnp.bool_)

    def _cell_los_from_spawn(cx: jax.Array, cy: jax.Array, fz: jax.Array) -> jax.Array:
        tgt_mid = jnp.array([cx, cy, fz + 0.30], dtype=jnp.float32)
        tgt_hi = jnp.array([cx, cy, fz + 0.54], dtype=jnp.float32)
        vis_mid = check_line_of_sight(
            topology,
            empty_obj_pos,
            empty_obj_quat,
            slot_shapes,
            empty_obj_active,
            topology.spawn_pos,
            eye_pos,
            tgt_mid,
            n_obj,
            -1,
            cfg,
        )
        vis_hi = check_line_of_sight(
            topology,
            empty_obj_pos,
            empty_obj_quat,
            slot_shapes,
            empty_obj_active,
            topology.spawn_pos,
            eye_pos,
            tgt_hi,
            n_obj,
            -1,
            cfg,
        )
        return vis_mid | vis_hi

    cell_vis_from_spawn = jax.vmap(_cell_los_from_spawn)(cell_x, cell_y, cell_floor_z)
    cell_occluded_from_spawn = (~cell_vis_from_spawn) & (cell_ids != spawn_flat)
    has_occluded_cell = jnp.any(flat_ok & cell_occluded_from_spawn)
    has_nonspawn_pair = jnp.any(
        adj_same_h
        & (cell_ids[:, None] != spawn_flat)
        & (cell_ids[None, :] != spawn_flat)
    )

    id_quats = jnp.broadcast_to(
        jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (n_obj, 4)
    )
    zero_vel = jnp.zeros((n_obj, 3), dtype=jnp.float32)
    park_pos = jnp.array([0.0, 0.0, INACTIVE_Z_SENTINEL], dtype=jnp.float32)

    # Precompute shape resting Z offsets (1..4)
    z_rest_by_shape = jnp.stack(
        [
            jnp.float32(0.0),
            get_shape_half_extents(jnp.int32(SHAPE_WALL))[2],
            get_shape_half_extents(jnp.int32(SHAPE_CUBE))[2],
            get_shape_half_extents(jnp.int32(SHAPE_SPHERE))[2],
            get_shape_half_extents(jnp.int32(SHAPE_PYRAMID))[2],
        ]
    ).astype(jnp.float32)

    # -------------------------------------------------------------------------
    # Step 1: Candidate Task Sampling (used inside bounded rejection while_loop)
    # -------------------------------------------------------------------------
    def _sample_candidate(attempt_rng: jax.Array) -> tuple[
        RuleSet, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
    ]:
        (
            k_neg,
            k_pred,
            k_lhs,
            k_tid2,
            k_tid1,
            k_L,
            k_chain,
            k_mspawn,
            k_mcopy,
            k_dist,
            k_dead,
            k_frz,
            k_place,
            k_hide,
            k_spread,
        ) = jax.random.split(attempt_rng, 15)

        u_spread = jax.random.uniform(k_spread)
        spread_close = u_spread < 0.25
        spread_occl = (u_spread >= 0.25) & (u_spread < 0.60)

        goal_valid_type = (
            valid_phys_type
            if allow_wall_goals
            else (valid_phys_type & (phys_shapes != jnp.int32(SHAPE_WALL)))
        )
        goal_valid_type = jnp.where(jnp.any(goal_valid_type), goal_valid_type, valid_phys_type)
        craft_valid_type = (
            valid_phys_type
            if allow_wall_craft
            else (valid_phys_type & (phys_shapes != jnp.int32(SHAPE_WALL)))
        )
        craft_valid_type = jnp.where(jnp.any(craft_valid_type), craft_valid_type, valid_phys_type)

        num_valid_types = jnp.sum(valid_phys_type.astype(jnp.int32))
        num_goal_valid_types = jnp.sum(goal_valid_type.astype(jnp.int32))
        total_pool_slots = jnp.sum(pool_cap_by_shape)
        can_two_types = (num_goal_valid_types >= 2) & (total_pool_slots >= 2) & (max_init_objs >= 2)

        # 1. Goal sampling
        if goal_profile == "ada_v2":
            # Rebalanced AdA-aligned stationary predicate mix (0% see_oo):
            # 38% hold_p, 14% near_oo, 12% touch_oo, 10% near_p, 7% touch_p,
            # 6% see_p, 7% not_near_oo, 6% not_see_oo.
            u_g = jax.random.uniform(k_pred)
            negated = jnp.where((max_init_objs >= 1) & (u_g >= 0.87), jnp.int32(1), jnp.int32(0))
            pos_pred = jnp.where(
                u_g < 0.38,
                jnp.int32(PRED_HOLD),
                jnp.where(
                    u_g < 0.52,
                    jnp.int32(PRED_NEAR),
                    jnp.where(
                        u_g < 0.64,
                        jnp.int32(PRED_TOUCHING),
                        jnp.where(
                            u_g < 0.74,
                            jnp.int32(PRED_NEAR),
                            jnp.where(
                                u_g < 0.81,
                                jnp.int32(PRED_TOUCHING),
                                jnp.int32(PRED_SEE),
                            ),
                        ),
                    ),
                ),
            )
            pos_player_lhs = (u_g < 0.38) | (u_g >= 0.64) | (~can_two_types)
            neg_pred = jnp.where(u_g >= 0.94, jnp.int32(PRED_SEE), jnp.int32(PRED_NEAR))
            neg_player_lhs = ~can_two_types
            neg_pred = jnp.where(neg_player_lhs, jnp.int32(PRED_NEAR), neg_pred)
        else:
            negated = jnp.where(
                (max_init_objs >= 1) & (jax.random.uniform(k_neg) < 0.2),
                jnp.int32(1),
                jnp.int32(0),
            )
            # Positive predicate in {TOUCHING(1), NEAR(2), HOLD(3), SEE(4)}
            pos_pred = jax.random.randint(k_pred, (), 1, 5, dtype=jnp.int32)
            pos_player_lhs = (pos_pred == PRED_HOLD) | (jax.random.uniform(k_lhs) < (1.0 / 3.0))
            pos_player_lhs = pos_player_lhs | (~can_two_types)

            # Negated yaw-independent templates: avoid trivial `not(near(player, X))` (solvable in
            # 1 random step backward) whenever >= 2 physical types are available; use object-object
            # `not(near(X, Y))` or `not(see(X, Y))` (e.g. antimatter / separation tasks).
            neg_tmpl = jax.random.randint(k_pred, (), 1, 3, dtype=jnp.int32)
            neg_tmpl = jnp.where(can_two_types, neg_tmpl, jnp.int32(0))
            neg_pred = jnp.where(neg_tmpl == 2, jnp.int32(PRED_SEE), jnp.int32(PRED_NEAR))
            neg_player_lhs = neg_tmpl == 0

        # Ensure spawn has an adjacent flat cell if negated player-LHS is chosen
        has_spawn_adj = jnp.any(flat_ok & adj_same_h[spawn_flat])
        negated = jnp.where(
            (negated == 1) & neg_player_lhs & (~has_spawn_adj),
            jnp.int32(0),
            negated,
        )
        negated = jnp.where(
            (negated == 1) & (~neg_player_lhs) & (~has_nonspawn_pair) & (max_chain_len == 0),
            jnp.int32(0),
            negated,
        )

        g_pred = jnp.where(negated == 1, neg_pred, pos_pred)
        is_player_lhs = jnp.where(negated == 1, neg_player_lhs, pos_player_lhs)

        tid2, _ = _masked_choice(k_tid2, goal_valid_type)
        s2, c2 = phys_shapes[tid2], phys_colors[tid2]
        tid1_cand = (
            goal_valid_type
            & (jnp.arange(_NUM_PHYS_TYPES, dtype=jnp.int32) != tid2)
            & ((phys_shapes != s2) | (pool_cap_by_shape[phys_shapes] >= 2))
        )
        tid1, has_tid1 = _masked_choice(k_tid1, tid1_cand)
        is_player_lhs = is_player_lhs | (~has_tid1)

        s1 = jnp.where(is_player_lhs, jnp.int32(SHAPE_PLAYER), phys_shapes[tid1])
        c1 = jnp.where(is_player_lhs, jnp.int32(COLOR_NONE), phys_colors[tid1])
        goal = jnp.array([negated, g_pred, s1, c1, s2, c2], dtype=jnp.int32)

        # 2. Chain depth L in min_chain_len..max_chain_len
        L_raw = jax.random.randint(k_L, (), min_chain_len, max_chain_len + 1, dtype=jnp.int32)
        # Positive see(obj_a, obj_b) at L=0 is almost always pre-satisfied on open arenas;
        # craft at least one side (L >= 1) so t=0 rejection rarely triggers.
        need_chain_for_see = (negated == 0) & (g_pred == PRED_SEE) & (
            (is_player_lhs & (~has_occluded_cell)) | (~is_player_lhs)
        )
        need_chain_for_cells = (negated == 0) & (~is_player_lhs) & (jnp.sum(flat_ok.astype(jnp.int32)) < 2)
        need_chain_for_neg = (negated == 1) & (~is_player_lhs) & (~has_nonspawn_pair)
        L = jnp.where(
            (need_chain_for_see | need_chain_for_cells | need_chain_for_neg) & (max_chain_len >= 1),
            jnp.maximum(L_raw, jnp.int32(1)),
            L_raw,
        )
        # Cap L by available physical types and init object budget
        max_L_by_types = jnp.maximum(0, num_valid_types - jnp.where(is_player_lhs, 1, 2))
        max_L_by_objs = jnp.maximum(0, max_init_objs - jnp.where(is_player_lhs, 1, 2))
        L = jnp.minimum(L, jnp.minimum(max_L_by_types, max_L_by_objs))

        # 3. Unified DAG rule construction (linear chains + branching 2-subchain DAGs)
        rule_cond = jnp.zeros((max_rules, 6), dtype=jnp.int32)
        rule_spawns = jnp.zeros((max_rules, max_spawns, 2), dtype=jnp.int32)
        rule_active = jnp.zeros((max_rules,), dtype=jnp.bool_)

        init_types = jnp.full((max_init_objs,), -1, dtype=jnp.int32)
        init_roles = jnp.full((max_init_objs,), _ROLE_NONE, dtype=jnp.int32)
        init_partner = jnp.full((max_init_objs,), -1, dtype=jnp.int32)
        n_init = jnp.int32(0)

        is_goal_t = (phys_ids == tid2) | ((~is_player_lhs) & (phys_ids == tid1))
        used_types = jnp.zeros((_NUM_PHYS_TYPES,), dtype=jnp.bool_).at[tid2].set(True)
        used_types = jnp.where(~is_player_lhs, used_types.at[tid1].set(True), used_types)
        shape_peak_used = jnp.zeros((5,), dtype=jnp.int32).at[s2].add(1)
        shape_peak_used = jnp.where(
            ~is_player_lhs, shape_peak_used.at[s1].add(1), shape_peak_used
        )
        must_not_freeze = jnp.zeros((_NUM_PHYS_TYPES,), dtype=jnp.bool_)

        def _append_init_masked(
            i_types, i_roles, i_part, cnt, tid_val, role_val, part_idx, do_add
        ):
            can_add = do_add & (cnt < max_init_objs)
            safe_cnt = jnp.minimum(cnt, max_init_objs - 1)
            i_types = jnp.where(can_add, i_types.at[safe_cnt].set(tid_val), i_types)
            i_roles = jnp.where(can_add, i_roles.at[safe_cnt].set(role_val), i_roles)
            i_part = jnp.where(can_add, i_part.at[safe_cnt].set(part_idx), i_part)
            new_idx = jnp.where(can_add, safe_cnt, jnp.int32(-1))
            cnt = jnp.where(can_add, cnt + 1, cnt)
            return i_types, i_roles, i_part, cnt, new_idx

        def _avail_distinct_capacity(ut: jax.Array, spu: jax.Array) -> jax.Array:
            unused_per_shape = jnp.sum(((~ut) & valid_phys_type).reshape((4, 3)), axis=1)
            rem_slots_per_shape = jnp.maximum(pool_cap_by_shape[1:] - spu[1:], 0)
            return jnp.sum(jnp.minimum(unused_per_shape, rem_slots_per_shape))

        k_setup, k_branch, k_lin_steps, k_br_xy, k_br_steps = jax.random.split(k_chain, 5)

        def _setup_positive(_):
            # L == 0: goal object(s) placed directly in init
            it0, ir0, ip0, ni0, idx_m0 = _append_init_masked(
                init_types, init_roles, init_partner, n_init,
                tid2, _ROLE_GOAL_MAIN, -1, jnp.bool_(True),
            )
            it0, ir0, ip0, ni0, idx_p0 = _append_init_masked(
                it0, ir0, ip0, ni0,
                tid1, _ROLE_GOAL_PARTNER, idx_m0, ~is_player_lhs,
            )
            ip0 = jnp.where(
                (~is_player_lhs) & (idx_m0 >= 0) & (idx_p0 >= 0),
                ip0.at[idx_m0].set(idx_p0),
                ip0,
            )
            mnf0 = jnp.where(
                g_pred == PRED_HOLD, must_not_freeze.at[tid2].set(True), must_not_freeze
            )

            # L >= 1: pick which goal target to craft (tid2, or randomly tid1 if 2-input)
            craft_tid1 = (~is_player_lhs) & (jax.random.uniform(k_setup) < 0.5)
            t_tgt = jnp.where(craft_tid1, tid1, tid2)
            t_part = jnp.where(craft_tid1, tid2, tid1)
            it1, ir1, ip1, ni1, _ = _append_init_masked(
                init_types, init_roles, init_partner, n_init,
                t_part, _ROLE_GOAL_PARTNER, -1, ~is_player_lhs,
            )
            is_l0 = L == 0
            return (
                rule_cond,
                rule_spawns,
                rule_active,
                jnp.where(is_l0, it0, it1),
                jnp.where(is_l0, ir0, ir1),
                jnp.where(is_l0, ip0, ip1),
                jnp.where(is_l0, ni0, ni1),
                used_types,
                shape_peak_used,
                jnp.where(is_l0, mnf0, must_not_freeze),
                jnp.where(is_l0, jnp.int32(0), L),
                t_tgt,
            )

        def _setup_negated(_):
            # Goal target tid2 (and tid1 if 2-input) MUST exist at t=0
            it0, ir0, ip0, ni0, idx_m0 = _append_init_masked(
                init_types, init_roles, init_partner, n_init,
                tid2, _ROLE_GOAL_MAIN, -1, jnp.bool_(True),
            )
            it0, ir0, ip0, ni0, idx_p0 = _append_init_masked(
                it0, ir0, ip0, ni0,
                tid1, _ROLE_GOAL_PARTNER, idx_m0, ~is_player_lhs,
            )
            ip0 = jnp.where(
                (~is_player_lhs) & (idx_m0 >= 0) & (idx_p0 >= 0),
                ip0.at[idx_m0].set(idx_p0),
                ip0,
            )
            kp, kc = jax.random.split(k_setup, 2)
            mnf1 = jnp.where(L >= 1, must_not_freeze.at[tid2].set(True), must_not_freeze)

            # L == 1: rule 0 destroys tid2 directly via player interaction
            p_1 = jnp.where(
                jax.random.uniform(kp) < 0.5, jnp.int32(PRED_HOLD), jnp.int32(PRED_TOUCHING)
            )
            rc_1 = rule_cond.at[0].set(
                jnp.array([0, p_1, SHAPE_PLAYER, COLOR_NONE, s2, c2], dtype=jnp.int32)
            )
            ra_1 = rule_active.at[0].set(True)

            # L >= 2: rule L-1 uses catalyst tid_cat + tid2 -> [], rules 0..L-2 craft tid_cat
            cand_cat = (
                (~used_types)
                & valid_phys_type
                & (shape_peak_used[phys_shapes] < pool_cap_by_shape[phys_shapes])
            )
            cand_cat = jnp.where(jnp.any(cand_cat), cand_cat, (~used_types) & valid_phys_type)
            tid_cat, has_cat = _masked_choice(kc, cand_cat)
            is_l2 = (L >= 2) & has_cat
            ut_2 = jnp.where(is_l2, used_types.at[tid_cat].set(True), used_types)
            spu_2 = jnp.where(
                is_l2, shape_peak_used.at[phys_shapes[tid_cat]].add(1), shape_peak_used
            )
            safe_ann_slot = jnp.clip(L - 1, 0, max(0, max_rules - 1))
            rc_2 = rule_cond.at[safe_ann_slot].set(
                jnp.array(
                    [0, PRED_TOUCHING, phys_shapes[tid_cat], phys_colors[tid_cat], s2, c2],
                    dtype=jnp.int32,
                )
            )
            ra_2 = rule_active.at[safe_ann_slot].set(True)

            rc_out = jnp.where(L == 1, rc_1, jnp.where(is_l2, rc_2, rule_cond))
            ra_out = jnp.where(L == 1, ra_1, jnp.where(is_l2, ra_2, rule_active))
            n_craft = jnp.where(is_l2, L - 1, jnp.int32(0))
            return (
                rc_out,
                rule_spawns,
                ra_out,
                it0,
                ir0,
                ip0,
                ni0,
                ut_2,
                spu_2,
                mnf1,
                n_craft,
                tid_cat,
            )

        (
            rule_cond,
            rule_spawns,
            rule_active,
            init_types,
            init_roles,
            init_partner,
            n_init,
            used_types,
            shape_peak_used,
            must_not_freeze,
            n_craft_rules,
            t_target_craft,
        ) = jax.lax.cond(negated == 0, _setup_positive, _setup_negated, None)

        if max_chain_len > 0:
            lin_step_keys = jax.random.split(k_lin_steps, max_chain_len)
            lin_step_ids = jnp.arange(max_chain_len - 1, -1, -1, dtype=jnp.int32)

            def _build_linear(_):
                def _lin_scan_body(carry, xs):
                    (
                        c_rc,
                        c_rs,
                        c_ra,
                        c_it,
                        c_ir,
                        c_ip,
                        c_ni,
                        c_ut,
                        c_spu,
                        c_mnf,
                        t_curr,
                        pending_sec,
                    ) = carry
                    step_idx, ks = xs
                    active_step = step_idx < n_craft_rules

                    def _do_step(_):
                        kp, kp_2in, kl, k1, k2, k_cosp = jax.random.split(ks, 6)
                        is_step0 = step_idx == 0
                        pred_raw = jax.random.randint(kp, (), 1, 5, dtype=jnp.int32)
                        r_pred = jnp.where(
                            is_step0 & (~has_occluded_cell) & (pred_raw == PRED_SEE),
                            jnp.int32(PRED_NEAR),
                            pred_raw,
                        )
                        if float(obj_obj_rule_prob) >= 0.0:
                            r_player_lhs = jax.random.uniform(kl) >= float(obj_obj_rule_prob)
                            r_pred_oo = jnp.where(
                                jax.random.uniform(kp_2in) < 0.55,
                                jnp.int32(PRED_TOUCHING),
                                jnp.int32(PRED_NEAR),
                            )
                            r_pred = jnp.where(~r_player_lhs, r_pred_oo, r_pred)
                        else:
                            r_player_lhs = (r_pred == PRED_HOLD) | (
                                jax.random.uniform(kl) < (1.0 / 3.0)
                            )

                        init_shapes_v = jnp.where(
                            c_it >= 0, phys_shapes[jnp.maximum(c_it, 0)], 0
                        )
                        init_spu = jnp.bincount(init_shapes_v, length=5).at[0].set(0)
                        cand1 = (
                            (~c_ut)
                            & craft_valid_type
                            & (c_spu[phys_shapes] < pool_cap_by_shape[phys_shapes])
                        )
                        cand1_cap_fb = (
                            (~c_ut)
                            & craft_valid_type
                            & (init_spu[phys_shapes] < pool_cap_by_shape[phys_shapes])
                        )
                        cand1_fb = jnp.where(
                            jnp.any(cand1_cap_fb), cand1_cap_fb, (~c_ut) & craft_valid_type
                        )
                        cand1 = jnp.where(jnp.any(cand1), cand1, cand1_fb)
                        cand1 = jnp.where(jnp.any(cand1), cand1, (~c_ut) & valid_phys_type)
                        tid_in1, has_in1 = _masked_choice(k1, cand1)

                        n_ut = jnp.where(has_in1, c_ut.at[tid_in1].set(True), c_ut)
                        s_in1 = phys_shapes[tid_in1]
                        c_in1 = phys_colors[tid_in1]
                        n_spu = jnp.where(has_in1, c_spu.at[s_in1].add(1), c_spu)

                        cand2 = (
                            (~n_ut)
                            & craft_valid_type
                            & (n_spu[phys_shapes] < pool_cap_by_shape[phys_shapes])
                        )
                        want_in2 = (
                            (~r_player_lhs)
                            & jnp.any(cand2)
                            & (c_ni + jnp.where(is_step0, 1, 0) < max_init_objs)
                        )
                        tid_in2, has_in2 = _masked_choice(k2, cand2)
                        use_in2 = want_in2 & has_in2 & has_in1
                        r_player_lhs_eff = ~use_in2

                        # Optionally co-spawn tid_in2 from step_idx - 1 (multi-spawn secondary ingredient)
                        co_spawn_in2 = (
                            use_in2
                            & (~is_step0)
                            & (max_multi >= 2)
                            & (jax.random.uniform(k_cosp) < 0.30)
                        )

                        r_pred_2in = jnp.where(
                            jax.random.uniform(kp_2in) < 0.5,
                            jnp.int32(PRED_TOUCHING),
                            jnp.int32(PRED_NEAR),
                        )
                        r_pred = jnp.where(
                            is_step0 & (~r_player_lhs_eff) & (r_pred == PRED_SEE),
                            r_pred_2in,
                            r_pred,
                        )
                        r_pred = jnp.where(co_spawn_in2, jnp.int32(PRED_TOUCHING), r_pred)

                        n_ut = jnp.where(use_in2, n_ut.at[tid_in2].set(True), n_ut)
                        s_in2 = phys_shapes[tid_in2]
                        c_in2 = phys_colors[tid_in2]
                        n_spu = jnp.where(use_in2, n_spu.at[s_in2].add(1), n_spu)

                        cond_s1 = jnp.where(r_player_lhs_eff, jnp.int32(SHAPE_PLAYER), s_in2)
                        cond_c1 = jnp.where(r_player_lhs_eff, jnp.int32(COLOR_NONE), c_in2)

                        n_rc = c_rc.at[step_idx].set(
                            jnp.array([0, r_pred, cond_s1, cond_c1, s_in1, c_in1], dtype=jnp.int32)
                        )
                        n_rs = c_rs.at[step_idx, 0].set(
                            jnp.array([phys_shapes[t_curr], phys_colors[t_curr]], dtype=jnp.int32)
                        )
                        if max_multi >= 2:
                            safe_sec = jnp.maximum(pending_sec, 0)
                            n_rs = jnp.where(
                                (pending_sec >= 0) & has_in1,
                                n_rs.at[step_idx, 1].set(
                                    jnp.array(
                                        [phys_shapes[safe_sec], phys_colors[safe_sec]],
                                        dtype=jnp.int32,
                                    )
                                ),
                                n_rs,
                            )
                        n_ra = c_ra.at[step_idx].set(has_in1)
                        n_mnf = jnp.where(
                            r_player_lhs_eff & has_in1, c_mnf.at[tid_in1].set(True), c_mnf
                        )

                        n_it, n_ir, n_ip, n_ni, idx_r1 = _append_init_masked(
                            c_it, c_ir, c_ip, c_ni,
                            tid_in1, _ROLE_CHAIN_ROOT, -1, is_step0 & has_in1,
                        )
                        add_in2_init = use_in2 & (~co_spawn_in2)
                        n_it, n_ir, n_ip, n_ni, idx_r2 = _append_init_masked(
                            n_it, n_ir, n_ip, n_ni,
                            tid_in2, _ROLE_CHAIN_PARTNER, idx_r1, add_in2_init,
                        )
                        n_ip = jnp.where(
                            add_in2_init & (idx_r1 >= 0) & (idx_r2 >= 0),
                            n_ip.at[idx_r1].set(idx_r2),
                            n_ip,
                        )
                        next_pending = jnp.where(co_spawn_in2, tid_in2, jnp.int32(-1))
                        return (
                            n_rc, n_rs, n_ra, n_it, n_ir, n_ip, n_ni,
                            n_ut, n_spu, n_mnf, tid_in1, next_pending,
                        )

                    next_carry = jax.lax.cond(active_step, _do_step, lambda _: carry, None)
                    return next_carry, None

                init_carry = (
                    rule_cond, rule_spawns, rule_active,
                    init_types, init_roles, init_partner, n_init,
                    used_types, shape_peak_used, must_not_freeze,
                    t_target_craft, jnp.int32(-1),
                )
                final_carry, _ = jax.lax.scan(_lin_scan_body, init_carry, (lin_step_ids, lin_step_keys))
                return final_carry[:10]

            if max_chain_len >= 3:
                br_sub_len = max_chain_len - 1
                br_step_keys = jax.random.split(k_br_steps, br_sub_len)
                br_step_ids = jnp.arange(br_sub_len, dtype=jnp.int32)

                def _build_branching(_):
                    # Final combining rule at slot (n_craft_rules - 1): pred_final(X, Y) -> t_target_craft
                    k_x, k_y, k_pf = jax.random.split(k_br_xy, 3)
                    cand_x = (
                        (~used_types)
                        & craft_valid_type
                        & (shape_peak_used[phys_shapes] < pool_cap_by_shape[phys_shapes])
                    )
                    cand_x = jnp.where(jnp.any(cand_x), cand_x, (~used_types) & craft_valid_type)
                    cand_x = jnp.where(jnp.any(cand_x), cand_x, (~used_types) & valid_phys_type)
                    tid_x, has_x = _masked_choice(k_x, cand_x)
                    ut1 = jnp.where(has_x, used_types.at[tid_x].set(True), used_types)
                    spu1 = jnp.where(
                        has_x, shape_peak_used.at[phys_shapes[tid_x]].add(1), shape_peak_used
                    )

                    cand_y = (
                        (~ut1)
                        & craft_valid_type
                        & (spu1[phys_shapes] < pool_cap_by_shape[phys_shapes])
                    )
                    cand_y = jnp.where(jnp.any(cand_y), cand_y, (~ut1) & craft_valid_type)
                    cand_y = jnp.where(jnp.any(cand_y), cand_y, (~ut1) & valid_phys_type)
                    tid_y, has_y = _masked_choice(k_y, cand_y)
                    ut2 = jnp.where(has_y, ut1.at[tid_y].set(True), ut1)
                    spu2 = jnp.where(
                        has_y, spu1.at[phys_shapes[tid_y]].add(1), spu1
                    )

                    pred_final = branch_preds[jax.random.randint(k_pf, (), 0, 3, dtype=jnp.int32)]
                    r_final = jnp.clip(n_craft_rules - 1, 0, max_rules - 1)
                    rc_b = rule_cond.at[r_final].set(
                        jnp.array(
                            [
                                0,
                                pred_final,
                                phys_shapes[tid_x],
                                phys_colors[tid_x],
                                phys_shapes[tid_y],
                                phys_colors[tid_y],
                            ],
                            dtype=jnp.int32,
                        )
                    )
                    rs_b = rule_spawns.at[r_final, 0].set(
                        jnp.array(
                            [phys_shapes[t_target_craft], phys_colors[t_target_craft]],
                            dtype=jnp.int32,
                        )
                    )
                    ra_b = rule_active.at[r_final].set(has_x & has_y)

                    def _br_scan_body(carry, xs):
                        (
                            c_rc,
                            c_rs,
                            c_ra,
                            c_it,
                            c_ir,
                            c_ip,
                            c_ni,
                            c_ut,
                            c_spu,
                            c_mnf,
                            tid_w,
                            pending_sec,
                        ) = carry
                        j, ks = xs
                        active_j = j < (n_craft_rules - 1)

                        def _do_sub(_):
                            kp, kp_2in, kl, k1, k2, k_cosp = jax.random.split(ks, 6)
                            is_n3 = n_craft_rules == 3
                            slot_j = jnp.where(
                                is_n3,
                                j,
                                jnp.where(
                                    j == 0,
                                    jnp.int32(1),
                                    jnp.where(j == 1, jnp.int32(0), jnp.int32(2)),
                                ),
                            )
                            t_out_j = jnp.where(
                                is_n3,
                                jnp.where(j == 0, tid_x, tid_y),
                                jnp.where(
                                    j == 0, tid_x, jnp.where(j == 1, tid_w, tid_y)
                                ),
                            )
                            is_root_j = is_n3 | (j >= 1)
                            rem_req = jnp.maximum(0, (n_craft_rules - 2) - j)

                            pred_raw = jax.random.randint(kp, (), 1, 5, dtype=jnp.int32)
                            r_pred = jnp.where(
                                is_root_j & (~has_occluded_cell) & (pred_raw == PRED_SEE),
                                jnp.int32(PRED_NEAR),
                                pred_raw,
                            )
                            if float(obj_obj_rule_prob) >= 0.0:
                                r_player_lhs = jax.random.uniform(kl) >= float(obj_obj_rule_prob)
                                r_pred_oo = jnp.where(
                                    jax.random.uniform(kp_2in) < 0.55,
                                    jnp.int32(PRED_TOUCHING),
                                    jnp.int32(PRED_NEAR),
                                )
                                r_pred = jnp.where(~r_player_lhs, r_pred_oo, r_pred)
                            else:
                                r_player_lhs = (r_pred == PRED_HOLD) | (
                                    jax.random.uniform(kl) < (1.0 / 3.0)
                                )

                            cand1 = (
                                (~c_ut)
                                & craft_valid_type
                                & (c_spu[phys_shapes] < pool_cap_by_shape[phys_shapes])
                            )
                            cand1 = jnp.where(jnp.any(cand1), cand1, (~c_ut) & craft_valid_type)
                            cand1 = jnp.where(jnp.any(cand1), cand1, (~c_ut) & valid_phys_type)
                            tid_in1, has_in1 = _masked_choice(k1, cand1)
                            n_ut = jnp.where(has_in1, c_ut.at[tid_in1].set(True), c_ut)
                            s_in1 = phys_shapes[tid_in1]
                            c_in1 = phys_colors[tid_in1]
                            n_spu = jnp.where(has_in1, c_spu.at[s_in1].add(1), c_spu)

                            cand2 = (
                                (~n_ut)
                                & craft_valid_type
                                & (n_spu[phys_shapes] < pool_cap_by_shape[phys_shapes])
                            )
                            want_in2 = (
                                (~r_player_lhs)
                                & jnp.any(cand2)
                                & (_avail_distinct_capacity(n_ut, n_spu) >= (rem_req + 1))
                                & (
                                    c_ni
                                    + jnp.where(is_root_j, 1, 0)
                                    + rem_req
                                    < max_init_objs
                                )
                            )
                            tid_in2, has_in2 = _masked_choice(k2, cand2)
                            use_in2 = want_in2 & has_in2 & has_in1
                            r_player_lhs_eff = ~use_in2

                            co_spawn_in2 = (
                                use_in2
                                & (~is_root_j)
                                & (max_multi >= 2)
                                & (jax.random.uniform(k_cosp) < 0.30)
                            )

                            r_pred_2in = jnp.where(
                                jax.random.uniform(kp_2in) < 0.5,
                                jnp.int32(PRED_TOUCHING),
                                jnp.int32(PRED_NEAR),
                            )
                            r_pred = jnp.where(
                                is_root_j & (~r_player_lhs_eff) & (r_pred == PRED_SEE),
                                r_pred_2in,
                                r_pred,
                            )
                            r_pred = jnp.where(co_spawn_in2, jnp.int32(PRED_TOUCHING), r_pred)

                            n_ut = jnp.where(use_in2, n_ut.at[tid_in2].set(True), n_ut)
                            s_in2 = phys_shapes[tid_in2]
                            c_in2 = phys_colors[tid_in2]
                            n_spu = jnp.where(use_in2, n_spu.at[s_in2].add(1), n_spu)

                            cond_s1 = jnp.where(r_player_lhs_eff, jnp.int32(SHAPE_PLAYER), s_in2)
                            cond_c1 = jnp.where(r_player_lhs_eff, jnp.int32(COLOR_NONE), c_in2)

                            n_rc = c_rc.at[slot_j].set(
                                jnp.array(
                                    [0, r_pred, cond_s1, cond_c1, s_in1, c_in1],
                                    dtype=jnp.int32,
                                )
                            )
                            n_rs = c_rs.at[slot_j, 0].set(
                                jnp.array(
                                    [phys_shapes[t_out_j], phys_colors[t_out_j]],
                                    dtype=jnp.int32,
                                )
                            )
                            if max_multi >= 2:
                                consume_pend = (~is_n3) & (j == 1) & (pending_sec >= 0) & has_in1
                                safe_sec = jnp.maximum(pending_sec, 0)
                                n_rs = jnp.where(
                                    consume_pend,
                                    n_rs.at[slot_j, 1].set(
                                        jnp.array(
                                            [phys_shapes[safe_sec], phys_colors[safe_sec]],
                                            dtype=jnp.int32,
                                        )
                                    ),
                                    n_rs,
                                )
                            n_ra = c_ra.at[slot_j].set(has_in1)
                            n_mnf = jnp.where(
                                r_player_lhs_eff & has_in1, c_mnf.at[tid_in1].set(True), c_mnf
                            )

                            n_it, n_ir, n_ip, n_ni, idx_r1 = _append_init_masked(
                                c_it, c_ir, c_ip, c_ni,
                                tid_in1, _ROLE_CHAIN_ROOT, -1, is_root_j & has_in1,
                            )
                            add_in2_init = use_in2 & (~co_spawn_in2)
                            n_it, n_ir, n_ip, n_ni, idx_r2 = _append_init_masked(
                                n_it, n_ir, n_ip, n_ni,
                                tid_in2, _ROLE_CHAIN_PARTNER, idx_r1, add_in2_init,
                            )
                            n_ip = jnp.where(
                                add_in2_init & (idx_r1 >= 0) & (idx_r2 >= 0),
                                n_ip.at[idx_r1].set(idx_r2),
                                n_ip,
                            )
                            next_tid_w = jnp.where((~is_n3) & (j == 0), tid_in1, tid_w)
                            next_pend = jnp.where(co_spawn_in2, tid_in2, jnp.int32(-1))
                            return (
                                n_rc, n_rs, n_ra, n_it, n_ir, n_ip, n_ni,
                                n_ut, n_spu, n_mnf, next_tid_w, next_pend,
                            )

                        next_carry = jax.lax.cond(active_j, _do_sub, lambda _: carry, None)
                        return next_carry, None

                    init_br = (
                        rc_b, rs_b, ra_b,
                        init_types, init_roles, init_partner, n_init,
                        ut2, spu2, must_not_freeze,
                        jnp.int32(0), jnp.int32(-1),
                    )
                    final_br, _ = jax.lax.scan(_br_scan_body, init_br, (br_step_ids, br_step_keys))
                    return final_br[:10]

                need_br_types = jnp.where(n_craft_rules >= 4, jnp.int32(5), jnp.int32(4))
                can_branch = (
                    (n_craft_rules >= 3)
                    & (_avail_distinct_capacity(used_types, shape_peak_used) >= need_br_types)
                    & (n_init + 2 <= max_init_objs)
                )
                want_branch = can_branch & (jax.random.uniform(k_branch) < jnp.float32(eff_branch_prob))

                def _run_craft_dag(_):
                    return jax.lax.cond(want_branch, _build_branching, _build_linear, None)
            else:
                def _run_craft_dag(_):
                    return _build_linear(None)

            (
                rule_cond,
                rule_spawns,
                rule_active,
                init_types,
                init_roles,
                init_partner,
                n_init,
                used_types,
                shape_peak_used,
                must_not_freeze,
            ) = jax.lax.cond(
                n_craft_rules > 0,
                _run_craft_dag,
                lambda _: (
                    rule_cond,
                    rule_spawns,
                    rule_active,
                    init_types,
                    init_roles,
                    init_partner,
                    n_init,
                    used_types,
                    shape_peak_used,
                    must_not_freeze,
                ),
                None,
            )

        # 3b. Multi-spawns (1..min(3, max_spawns_per_rule) outputs) via lax.scan
        # Runs after DAG construction so optional extra spawns never starve required chain objects.
        if max_chain_len > 0 and max_multi >= 2:
            mspawn_keys = jax.random.split(k_mspawn, max_chain_len)
            extra_slots = jnp.arange(1, max_multi, dtype=jnp.int32)

            def _mspawn_rule_body(carry, xs):
                c_rs, c_ut, c_spu = carry
                r_idx, kr = xs
                is_constructive = rule_active[r_idx] & (c_rs[r_idx, 0, 0] != SHAPE_NONE)
                k_cnt, k_slots = jax.random.split(kr, 2)
                u_cnt = jax.random.uniform(k_cnt)
                target_n = jnp.where(
                    u_cnt < 0.50,
                    jnp.int32(1),
                    jnp.where(u_cnt < 0.80, jnp.int32(2), jnp.int32(3)),
                )
                target_n = jnp.minimum(target_n, jnp.int32(max_multi))
                prim_s = c_rs[r_idx, 0, 0]
                prim_c = c_rs[r_idx, 0, 1]
                prim_tid = jnp.clip((prim_s - 1) * 3 + (prim_c - 1), 0, _NUM_PHYS_TYPES - 1)
                slot_keys = jax.random.split(k_slots, max_multi - 1)

                def _mspawn_slot_body(s_carry, s_xs):
                    s_rs, s_ut, s_spu = s_carry
                    k_slot, ks = s_xs
                    k_fr, k_dup = jax.random.split(ks, 2)
                    need_slot = (
                        is_constructive
                        & (k_slot < target_n)
                        & (s_rs[r_idx, k_slot, 0] == SHAPE_NONE)
                    )
                    cand_fresh = (
                        (~s_ut)
                        & valid_phys_type
                        & (s_spu[phys_shapes] < pool_cap_by_shape[phys_shapes])
                    )
                    tid_fr, has_fr = _masked_choice(k_fr, cand_fresh)
                    can_dup = s_spu[phys_shapes[prim_tid]] < pool_cap_by_shape[phys_shapes[prim_tid]]
                    pick_dup = can_dup & ((~has_fr) | (jax.random.uniform(k_dup) < 0.25))
                    tid_ex = jnp.where(pick_dup, prim_tid, tid_fr)
                    has_ex = jnp.where(pick_dup, can_dup, has_fr)
                    do_ex = need_slot & has_ex

                    n_rs = jnp.where(
                        do_ex,
                        s_rs.at[r_idx, k_slot].set(
                            jnp.array([phys_shapes[tid_ex], phys_colors[tid_ex]], dtype=jnp.int32)
                        ),
                        s_rs,
                    )
                    n_ut = jnp.where(do_ex, s_ut.at[tid_ex].set(True), s_ut)
                    n_spu = jnp.where(do_ex, s_spu.at[phys_shapes[tid_ex]].add(1), s_spu)
                    return (n_rs, n_ut, n_spu), None

                next_carry, _ = jax.lax.scan(
                    _mspawn_slot_body, (c_rs, c_ut, c_spu), (extra_slots, slot_keys)
                )
                return next_carry, None

            (rule_spawns, used_types, shape_peak_used), _ = jax.lax.scan(
                _mspawn_rule_body,
                (rule_spawns, used_types, shape_peak_used),
                (jnp.arange(max_chain_len, dtype=jnp.int32), mspawn_keys),
            )

        # Compute mask of all crafted (spawned) types across active chain rules
        sp_s_all = rule_spawns[:, :, 0]
        sp_c_all = rule_spawns[:, :, 1]
        sp_v_all = (
            rule_active[:, None]
            & (sp_s_all >= 1)
            & (sp_s_all <= 4)
            & (sp_c_all >= 1)
            & (sp_c_all <= 3)
        )
        sp_tid_all = jnp.where(sp_v_all, (sp_s_all - 1) * 3 + (sp_c_all - 1), -1)
        rule_spawns_tid = jnp.any(
            sp_v_all[:, :, None] & (sp_tid_all[:, :, None] == phys_ids[None, None, :]),
            axis=1,
        )  # (max_rules, _NUM_PHYS_TYPES)
        crafted_types_mask = jnp.any(rule_spawns_tid, axis=0)
        # Pairs of physical types co-spawned side-by-side by the same constructive rule
        cospawned_pair_mat = jnp.any(
            rule_spawns_tid[:, :, None] & rule_spawns_tid[:, None, :],
            axis=0,
        )  # (_NUM_PHYS_TYPES, _NUM_PHYS_TYPES)
        # Types spawned directly next to the player by a player-proximal constructive rule
        player_prox_rule = (
            rule_active
            & (rule_cond[:, 2] == SHAPE_PLAYER)
            & (
                (rule_cond[:, 1] == PRED_HOLD)
                | (rule_cond[:, 1] == PRED_NEAR)
                | (rule_cond[:, 1] == PRED_TOUCHING)
            )
        )
        spawned_near_player_tid = jnp.any(
            player_prox_rule[:, None] & rule_spawns_tid, axis=0
        )  # (_NUM_PHYS_TYPES,)

        # 3c. Multi-copy initial ingredients (1-2 copies when pool budget allows) via lax.scan
        mcopy_len = min(_MAX_MULTICOPY_SCAN, max_init_objs)
        n_base_init = n_init
        k_mcopy_steps = jax.random.split(k_mcopy, mcopy_len)

        def _mcopy_body(carry, xs):
            c_it, c_ir, c_ip, c_ni, c_spu, c_copied = carry
            idx, km = xs
            tid_i = c_it[idx]
            role_i = c_ir[idx]
            safe_tid = jnp.maximum(tid_i, 0)
            s_i = phys_shapes[safe_tid]
            is_ing = (
                (idx < n_base_init)
                & (tid_i >= 0)
                & ((role_i == _ROLE_CHAIN_ROOT) | (role_i == _ROLE_CHAIN_PARTNER))
            )
            can_copy = (
                is_ing
                & (~is_goal_t[safe_tid])
                & (~crafted_types_mask[safe_tid])
                & (~c_copied[safe_tid])
                & (c_spu[s_i] < pool_cap_by_shape[s_i])
                & (c_ni < max_init_objs)
                & ((c_ni + 1) < n_flat_ok)
            )
            do_copy = can_copy & (jax.random.uniform(km) < 0.40)
            nit, nir, nip, nni, _ = _append_init_masked(
                c_it, c_ir, c_ip, c_ni, safe_tid, role_i, c_ip[idx], do_copy
            )
            nspu = jnp.where(do_copy, c_spu.at[s_i].add(1), c_spu)
            ncop = jnp.where(do_copy, c_copied.at[safe_tid].set(True), c_copied)
            return (nit, nir, nip, nni, nspu, ncop), None

        (init_types, init_roles, init_partner, n_init, shape_peak_used, _), _ = jax.lax.scan(
            _mcopy_body,
            (
                init_types,
                init_roles,
                init_partner,
                n_init,
                shape_peak_used,
                jnp.zeros((_NUM_PHYS_TYPES,), dtype=jnp.bool_),
            ),
            (jnp.arange(mcopy_len, dtype=jnp.int32), k_mcopy_steps),
        )

        # 4. Distractor objects (0..10) — jax.lax.scan avoids 10x HLO unrolling
        # Protect all goal, chain-input, and chain-produced intermediate/multi-spawn types from reuse
        protected_types = used_types
        k_nd, k_dist_items = jax.random.split(k_dist, 2)
        n_dist = jax.random.randint(k_nd, (), 0, eff_max_distractors + 1, dtype=jnp.int32)
        k_dist_step = jax.random.split(k_dist_items, _MAX_DISTRACTORS_CAP)

        def _dist_body(carry, xs):
            c_it, c_ir, c_ip, c_ni, c_ut, c_spu = carry
            d_idx, kd = xs
            want_d = (d_idx < n_dist) & (c_ni < max_init_objs)
            cand_fresh = (
                (~c_ut)
                & valid_phys_type
                & (c_spu[phys_shapes] < pool_cap_by_shape[phys_shapes])
            )
            cand_reuse = (
                (~protected_types)
                & (~is_goal_t)
                & c_ut
                & valid_phys_type
                & (c_spu[phys_shapes] < pool_cap_by_shape[phys_shapes])
            )
            cand_d = jnp.where(jnp.any(cand_fresh), cand_fresh, cand_reuse)
            tid_d, has_d = _masked_choice(kd, cand_d)
            do_d = want_d & has_d

            nit, nir, nip, nni, _ = _append_init_masked(
                c_it, c_ir, c_ip, c_ni, tid_d, _ROLE_DISTRACTOR, -1, do_d
            )
            nut = jnp.where(do_d, c_ut.at[tid_d].set(True), c_ut)
            nspu = jnp.where(do_d, c_spu.at[phys_shapes[tid_d]].add(1), c_spu)
            return (nit, nir, nip, nni, nut, nspu), None

        (init_types, init_roles, init_partner, n_init, used_types, shape_peak_used), _ = jax.lax.scan(
            _dist_body,
            (init_types, init_roles, init_partner, n_init, used_types, shape_peak_used),
            (jnp.arange(_MAX_DISTRACTORS_CAP, dtype=jnp.int32), k_dist_step),
        )

        # 5. Dead-end rules (0..4) placed in slots L .. L + n_dead - 1 — vectorized + lax.scan
        # Supports both initial and intermediate-crafted targets plus PRED_SEE/NEAR/TOUCHING/HOLD.
        k_ndead, k_dead_items = jax.random.split(k_dead, 2)
        n_dead = jax.random.randint(k_ndead, (), 0, eff_max_dead_ends + 1, dtype=jnp.int32)
        k_dead_step = jax.random.split(k_dead_items, _MAX_DEAD_ENDS_CAP)
        present_init_mask = jnp.any(init_types[:, None] == phys_ids[None, :], axis=0)
        crafted_non_goal = crafted_types_mask & (~is_goal_t)
        any_crafted = jnp.any(crafted_types_mask)
        any_crafted_non_goal = jnp.any(crafted_non_goal)
        present_or_crafted = present_init_mask | crafted_types_mask
        init_see_ok = present_init_mask & (~jnp.where(negated == 1, is_goal_t, jnp.bool_(False)))

        def _dead_body(carry, xs):
            c_rc, c_rs, c_ra, c_ut, c_spu = carry
            d_idx, k_d = xs
            r_slot = L + d_idx
            want_dead = (d_idx < n_dead) & (r_slot < max_rules) & (n_init > 0)
            kp_d, ku_cr, kl_d, kb_d, ka_d, ksp_prob, ksp_t1, ksp_t2 = jax.random.split(k_d, 8)

            # Choose RHS tid_b from intermediate crafted types (~45% when available) or init_types
            want_cr_b = any_crafted & (jax.random.uniform(ku_cr) < 0.45)
            cand_b_cr = jnp.where(any_crafted_non_goal, crafted_non_goal, crafted_types_mask)
            cand_b = jnp.where(want_cr_b, cand_b_cr, present_init_mask)
            tid_b, has_b = _masked_choice(kb_d, cand_b)
            b_is_crafted = crafted_types_mask[tid_b]

            # Predicate in {TOUCHING, NEAR, HOLD, SEE}
            u_p = jax.random.uniform(kp_d)
            d_pred = jnp.where(
                u_p < 0.30,
                jnp.int32(PRED_TOUCHING),
                jnp.where(
                    u_p < 0.55,
                    jnp.int32(PRED_NEAR),
                    jnp.where(u_p < 0.80, jnp.int32(PRED_HOLD), jnp.int32(PRED_SEE)),
                ),
            )
            d_player_lhs = (d_pred == PRED_HOLD) | (jax.random.uniform(kl_d) < 0.35)

            cand_a = valid_phys_type & (phys_ids != tid_b)
            cand_a_pool = cand_a & present_or_crafted
            cand_a_eff = jnp.where(jnp.any(cand_a_pool), cand_a_pool, cand_a)
            tid_a, has_a = _masked_choice(ka_d, cand_a_eff)
            d_player_lhs = d_player_lhs | (~has_a)
            a_is_crafted = (~d_player_lhs) & crafted_types_mask[tid_a]

            # t=0 safety for PRED_SEE dead-ends:
            # - If either side is crafted (absent at t=0), both player-LHS and obj-obj PRED_SEE are safe.
            # - If both sides exist at t=0, require player-LHS + occluded cell + non-negated-goal target.
            either_crafted = b_is_crafted | a_is_crafted
            see_init_safe = has_occluded_cell & init_see_ok[tid_b]
            d_player_lhs = jnp.where(
                (d_pred == PRED_SEE) & (~either_crafted) & see_init_safe,
                jnp.bool_(True),
                d_player_lhs,
            )
            d_pred = jnp.where(
                (d_pred == PRED_SEE) & (~either_crafted) & (~see_init_safe),
                jnp.int32(PRED_TOUCHING),
                d_pred,
            )
            # Avoid see(player, required_obj) -> [] dead-ends on goal or required chain objects
            # (forbidding looking at an ingredient you must fetch & combine makes tasks unplayable).
            d_pred = jnp.where(
                (negated == 0)
                & (d_pred == PRED_SEE)
                & d_player_lhs
                & (is_goal_t[tid_b] | protected_types[tid_b]),
                jnp.int32(PRED_TOUCHING),
                d_pred,
            )
            # Avoid near/see dead-end on negated-goal objects forced adjacent at t=0
            neg_adj_conflict = (
                (negated == 1)
                & (~b_is_crafted)
                & is_goal_t[tid_b]
                & ((d_pred == PRED_NEAR) | (d_pred == PRED_SEE))
                & (d_player_lhs | is_goal_t[tid_a])
            )
            d_pred = jnp.where(neg_adj_conflict, jnp.int32(PRED_TOUCHING), d_pred)

            ds1 = jnp.where(d_player_lhs, jnp.int32(SHAPE_PLAYER), phys_shapes[tid_a])
            dc1 = jnp.where(d_player_lhs, jnp.int32(COLOR_NONE), phys_colors[tid_a])
            ds2 = phys_shapes[tid_b]
            dc2 = phys_colors[tid_b]
            cand_cond = jnp.array([0, d_pred, ds1, dc1, ds2, dc2], dtype=jnp.int32)
            cand_swap = jnp.array([0, d_pred, ds2, dc2, ds1, dc1], dtype=jnp.int32)

            pair_eq_rule = jnp.all(c_rc[:, 2:] == cand_cond[None, 2:], axis=-1) | (
                (~d_player_lhs) & jnp.all(c_rc[:, 2:] == cand_swap[None, 2:], axis=-1)
            )
            collides_rule = jnp.any(
                c_ra & (c_rc[:, 1] == d_pred) & pair_eq_rule
            )
            # Prevent PRED_NEAR dead-end from blocking a PRED_TOUCHING rule on the exact same pair,
            # and prevent PRED_NEAR/PRED_TOUCHING dead-ends from blocking PRED_HOLD on the same pair.
            blocks_touch_rule = (d_pred == PRED_NEAR) & jnp.any(
                c_ra & (c_rc[:, 1] == PRED_TOUCHING) & pair_eq_rule
            )
            blocks_hold_rule = (
                (d_pred == PRED_NEAR) | (d_pred == PRED_TOUCHING)
            ) & jnp.any(
                c_ra & (c_rc[:, 1] == PRED_HOLD) & pair_eq_rule
            )
            pair_eq_goal = jnp.all(goal[2:] == cand_cond[2:]) | (
                (~d_player_lhs) & jnp.all(goal[2:] == cand_swap[2:])
            )
            collides_goal = (goal[1] == d_pred) & pair_eq_goal
            blocks_touch_goal = (
                (negated == 0)
                & (d_pred == PRED_NEAR)
                & (goal[1] == PRED_TOUCHING)
                & pair_eq_goal
            )
            blocks_hold_goal = (
                (negated == 0)
                & ((d_pred == PRED_NEAR) | (d_pred == PRED_TOUCHING))
                & (goal[1] == PRED_HOLD)
                & pair_eq_goal
            )
            # Prevent co-spawn self-destruction: two types spawned side-by-side by the same rule
            # must not trigger an immediate obj-obj see/near/touch dead-end on the very next tick.
            cospawn_self_destruct = (
                (~d_player_lhs)
                & (
                    (d_pred == PRED_SEE)
                    | (d_pred == PRED_NEAR)
                    | (d_pred == PRED_TOUCHING)
                )
                & cospawned_pair_mat[tid_a, tid_b]
            )
            # Prevent player-proximal dead-ends from instantly vaporizing a type spawned right next
            # to the player by a player-hold/near/touch constructive rule.
            spawns_into_player_trap = (
                d_player_lhs
                & ((d_pred == PRED_NEAR) | (d_pred == PRED_TOUCHING))
                & spawned_near_player_tid[tid_b]
            )
            # On negated goals with a multi-step catalyst chain (L >= 2), forbid extra dead-end
            # rules from directly consuming a goal type (which creates a trivial 1-step shortcut).
            neg_goal_shortcut = (
                (negated == 1)
                & (L >= 2)
                & (is_goal_t[tid_b] | ((~d_player_lhs) & is_goal_t[tid_a]))
            )
            do_dead = (
                want_dead
                & has_b
                & (~collides_rule)
                & (~blocks_touch_rule)
                & (~blocks_hold_rule)
                & (~collides_goal)
                & (~blocks_touch_goal)
                & (~blocks_hold_goal)
                & (~cospawn_self_destruct)
                & (~spawns_into_player_trap)
                & (~neg_goal_shortcut)
            )
            safe_slot = jnp.minimum(r_slot, max_rules - 1)

            # 70% annihilation (0 spawns), 30% distractor spawn (1-2 outputs respecting pool budget)
            u_sp = jax.random.uniform(ksp_prob)
            want_sp1 = u_sp < 0.30
            cand_sp1 = (
                (~c_ut)
                & valid_phys_type
                & (c_spu[phys_shapes] < pool_cap_by_shape[phys_shapes])
            )
            tid_sp1, has_sp1 = _masked_choice(ksp_t1, cand_sp1)
            do_sp1 = do_dead & want_sp1 & has_sp1
            sp1_vec = jnp.where(
                do_sp1,
                jnp.array([phys_shapes[tid_sp1], phys_colors[tid_sp1]], dtype=jnp.int32),
                jnp.array([SHAPE_NONE, COLOR_NONE], dtype=jnp.int32),
            )
            ut_after1 = jnp.where(do_sp1, c_ut.at[tid_sp1].set(True), c_ut)
            spu_after1 = jnp.where(do_sp1, c_spu.at[phys_shapes[tid_sp1]].add(1), c_spu)

            n_rc = jnp.where(do_dead, c_rc.at[safe_slot].set(cand_cond), c_rc)
            n_rs = jnp.where(do_dead, c_rs.at[safe_slot, 0].set(sp1_vec), c_rs)
            n_ra = jnp.where(do_dead, c_ra.at[safe_slot].set(True), c_ra)
            n_ut = ut_after1
            n_spu = spu_after1

            if max_multi >= 2:
                want_sp2 = u_sp < 0.10
                cand_sp2 = (
                    (~ut_after1)
                    & valid_phys_type
                    & (spu_after1[phys_shapes] < pool_cap_by_shape[phys_shapes])
                )
                tid_sp2, has_sp2 = _masked_choice(ksp_t2, cand_sp2)
                do_sp2 = do_sp1 & want_sp2 & has_sp2
                sp2_vec = jnp.where(
                    do_sp2,
                    jnp.array([phys_shapes[tid_sp2], phys_colors[tid_sp2]], dtype=jnp.int32),
                    jnp.array([SHAPE_NONE, COLOR_NONE], dtype=jnp.int32),
                )
                n_rs = jnp.where(do_dead, n_rs.at[safe_slot, 1].set(sp2_vec), n_rs)
                n_ut = jnp.where(do_sp2, ut_after1.at[tid_sp2].set(True), ut_after1)
                n_spu = jnp.where(
                    do_sp2, spu_after1.at[phys_shapes[tid_sp2]].add(1), spu_after1
                )

            return (n_rc, n_rs, n_ra, n_ut, n_spu), None

        (rule_cond, rule_spawns, rule_active, used_types, shape_peak_used), _ = jax.lax.scan(
            _dead_body,
            (rule_cond, rule_spawns, rule_active, used_types, shape_peak_used),
            (jnp.arange(_MAX_DEAD_ENDS_CAP, dtype=jnp.int32), k_dead_step),
        )

        # 6. Frozen object sampling (50% tasks, 20% per type, strictly solvability-preserving)
        k_frz_en, k_frz_types = jax.random.split(k_frz, 2)
        enable_frozen = jnp.bool_(allow_frozen) & (jax.random.uniform(k_frz_en) < 0.5)
        type_frozen = (
            enable_frozen
            & (~must_not_freeze)
            & (jax.random.uniform(k_frz_types, (_NUM_PHYS_TYPES,)) < 0.2)
        )

        # Never freeze both sides of any initial pair
        def _frz_pair_body(tf, i):
            p_idx = init_partner[i]
            ti = jnp.maximum(init_types[i], 0)
            tp = jnp.maximum(init_types[jnp.maximum(p_idx, 0)], 0)
            both_frz = (init_types[i] >= 0) & (p_idx >= 0) & tf[ti] & tf[tp]
            return jnp.where(both_frz, tf.at[ti].set(False), tf), None

        type_frozen, _ = jax.lax.scan(
            _frz_pair_body, type_frozen, jnp.arange(max_init_objs, dtype=jnp.int32)
        )

        init_frozen_list = jnp.where(
            init_types >= 0, type_frozen[jnp.maximum(init_types, 0)], jnp.bool_(False)
        )

        # 7. Reachable non-overlapping placement — jax.lax.scan avoids 20x 121x121 HLO bloat
        k_place_items = jax.random.split(k_place, max_init_objs + 1)
        init_cells = jnp.full((max_init_objs,), spawn_flat, dtype=jnp.int32)
        occupied = cell_ids == spawn_flat

        need_spawn_adj = (negated == 1) & (g_pred == PRED_NEAR) & is_player_lhs
        need_pair_adj = (negated == 1) & (~is_player_lhs)

        # Vectorized t=0 safety constraints across ALL active rules (linear, branching, multi-copy, dead-end)
        r_pred_all = rule_cond[:, 1]
        r_p_lhs = rule_active & (rule_cond[:, 2] == SHAPE_PLAYER)
        r_rhs_valid = (
            (rule_cond[:, 4] >= 1)
            & (rule_cond[:, 4] <= 4)
            & (rule_cond[:, 5] >= 1)
            & (rule_cond[:, 5] <= 3)
        )
        r_lhs_valid = (
            (rule_cond[:, 2] >= 1)
            & (rule_cond[:, 2] <= 4)
            & (rule_cond[:, 3] >= 1)
            & (rule_cond[:, 3] <= 3)
        )
        r_rhs_tid = jnp.where(r_rhs_valid, (rule_cond[:, 4] - 1) * 3 + (rule_cond[:, 5] - 1), -1)
        r_lhs_tid = jnp.where(r_lhs_valid, (rule_cond[:, 2] - 1) * 3 + (rule_cond[:, 3] - 1), -1)
        r_rhs_match = (r_p_lhs & r_rhs_valid)[:, None] & (r_rhs_tid[:, None] == phys_ids[None, :])
        type_avoid_see_spawn = jnp.any(r_rhs_match & (r_pred_all[:, None] == PRED_SEE), axis=0)
        type_avoid_near_spawn = jnp.any(
            r_rhs_match
            & ((r_pred_all[:, None] == PRED_TOUCHING) | (r_pred_all[:, None] == PRED_NEAR)),
            axis=0,
        )
        pos_l0_p = (negated == 0) & (L == 0) & is_player_lhs
        type_avoid_see_spawn = jnp.where(
            pos_l0_p & (g_pred == PRED_SEE),
            type_avoid_see_spawn.at[tid2].set(True),
            type_avoid_see_spawn,
        )
        type_avoid_near_spawn = jnp.where(
            pos_l0_p & ((g_pred == PRED_TOUCHING) | (g_pred == PRED_NEAR)),
            type_avoid_near_spawn.at[tid2].set(True),
            type_avoid_near_spawn,
        )
        r_two_near = (
            rule_active
            & r_lhs_valid
            & r_rhs_valid
            & ((r_pred_all == PRED_TOUCHING) | (r_pred_all == PRED_NEAR))
        )
        pair_mat_r = (
            r_two_near[:, None, None]
            & (r_lhs_tid[:, None, None] == phys_ids[None, :, None])
            & (r_rhs_tid[:, None, None] == phys_ids[None, None, :])
        )
        type_avoid_near_pair = jnp.any(pair_mat_r, axis=0)
        type_avoid_near_pair = type_avoid_near_pair | type_avoid_near_pair.T
        pos_l0_2 = (
            (negated == 0)
            & (L == 0)
            & (~is_player_lhs)
            & ((g_pred == PRED_TOUCHING) | (g_pred == PRED_NEAR))
        )
        type_avoid_near_pair = jnp.where(
            pos_l0_2,
            type_avoid_near_pair.at[tid1, tid2].set(True).at[tid2, tid1].set(True),
            type_avoid_near_pair,
        )
        init_idx_arange = jnp.arange(max_init_objs, dtype=jnp.int32)
        safe_init_tids = jnp.maximum(init_types, 0)

        def _place_body(carry, xs):
            c_cells, c_occ = carry
            i, kp_i = xs
            active_i = (i < n_init) & (init_types[i] >= 0)
            ti = safe_init_tids[i]
            role_i = init_roles[i]
            p_idx = init_partner[i]
            has_partner_before = (p_idx >= 0) & (p_idx < i)
            safe_p = jnp.clip(p_idx, 0, max_init_objs - 1)
            partner_cell = c_cells[safe_p]
            frz_i = init_frozen_list[i]
            frz_p = init_frozen_list[safe_p]

            free_flat = flat_ok & (~c_occ)
            cand_cells = free_flat

            is_neg_player_goal = (role_i == _ROLE_GOAL_MAIN) & need_spawn_adj
            cand_spawn_adj = free_flat & adj_same_h[spawn_flat]
            cand_cells = jnp.where(
                is_neg_player_goal & jnp.any(cand_spawn_adj), cand_spawn_adj, cand_cells
            )

            has_free_adj_nb = jnp.any(
                adj_same_h & free_flat[None, :] & (cell_ids[None, :] != spawn_flat), axis=1
            )
            is_neg_pair_main = (role_i == _ROLE_GOAL_MAIN) & need_pair_adj
            cand_pair_main = free_flat & has_free_adj_nb
            cand_cells = jnp.where(
                is_neg_pair_main & jnp.any(cand_pair_main), cand_pair_main, cand_cells
            )

            is_neg_pair_part = (role_i == _ROLE_GOAL_PARTNER) & need_pair_adj & has_partner_before
            cand_neg_part = free_flat & adj_same_h[partner_cell]
            cand_cells = jnp.where(
                is_neg_pair_part & jnp.any(cand_neg_part), cand_neg_part, cand_cells
            )

            is_neg_forced = is_neg_player_goal | is_neg_pair_main | is_neg_pair_part

            # Non-negated-goal objects: apply type-level spawn/LOS/pair separation constraints
            placed_before = (init_idx_arange < i) & (init_types >= 0)
            conflict_prev = placed_before & type_avoid_near_pair[ti, safe_init_tids]
            too_close_conflict = jnp.any(
                conflict_prev[:, None] & (dist_mat[c_cells] < 2.5), axis=0
            )
            pair_sep_ok = ~too_close_conflict

            cand_non_neg = free_flat
            cand_occ = cand_non_neg & cell_occluded_from_spawn
            cand_non_neg = jnp.where(
                type_avoid_see_spawn[ti] & jnp.any(cand_occ), cand_occ, cand_non_neg
            )
            cand_far = cand_non_neg & (dist_to_spawn >= 2.5)
            cand_non_neg = jnp.where(
                type_avoid_near_spawn[ti] & jnp.any(cand_far), cand_far, cand_non_neg
            )
            cand_sep = cand_non_neg & pair_sep_ok
            cand_non_neg = jnp.where(jnp.any(cand_sep), cand_sep, cand_non_neg)

            if spawn_spread_mode == "mixed":
                # Stationary 3-band spatial spread mixture:
                # 25% close (<=4.5m, dense early bootstrap), 35% occluded/mid-range (<=9m),
                # 40% full 11x11 arena + elevated ramps.
                cand_sp_close = cand_non_neg & (dist_to_spawn <= 4.5)
                cand_sp_occl = cand_non_neg & cell_occluded_from_spawn & (dist_to_spawn <= 9.0)
                cand_sp_occl_fb = cand_non_neg & (dist_to_spawn <= 7.5)
                cand_non_neg = jnp.where(
                    spread_close & jnp.any(cand_sp_close),
                    cand_sp_close,
                    jnp.where(
                        spread_occl & jnp.any(cand_sp_occl),
                        cand_sp_occl,
                        jnp.where(
                            spread_occl & jnp.any(cand_sp_occl_fb),
                            cand_sp_occl_fb,
                            cand_non_neg,
                        ),
                    ),
                )

            cand_cells = jnp.where(~is_neg_forced, cand_non_neg, cand_cells)

            is_pos_partner = (
                has_partner_before
                & (~is_neg_pair_part)
                & ((role_i == _ROLE_GOAL_PARTNER) | (role_i == _ROLE_CHAIN_PARTNER))
            )
            pair_reach_ok = jnp.where(
                frz_p & (~frz_i),
                reach_mat[:, partner_cell],
                jnp.where(
                    frz_i & (~frz_p),
                    reach_mat[partner_cell, :],
                    jnp.any(reach_mat & reach_mat[partner_cell][None, :], axis=1),
                ),
            )
            pair_dist_ok = dist_mat[partner_cell] >= 2.5
            cand_pos_part = cand_non_neg & pair_reach_ok & pair_dist_ok
            cand_pos_part_relaxed = free_flat & pair_reach_ok & pair_sep_ok & (dist_mat[partner_cell] >= 1.5)
            cand_pos_part_fb = free_flat & pair_reach_ok & (dist_mat[partner_cell] >= 1.5)
            cand_pos_part_eff = jnp.where(
                jnp.any(cand_pos_part),
                cand_pos_part,
                jnp.where(
                    jnp.any(cand_pos_part_relaxed),
                    cand_pos_part_relaxed,
                    jnp.where(jnp.any(cand_pos_part_fb), cand_pos_part_fb, cand_non_neg),
                ),
            )
            cand_cells = jnp.where(is_pos_partner, cand_pos_part_eff, cand_cells)
            cand_cells = jnp.where(jnp.any(cand_cells), cand_cells, flat_ok)

            chosen_cell, _ = _masked_choice(kp_i, cand_cells)
            n_cells_arr = jnp.where(active_i, c_cells.at[i].set(chosen_cell), c_cells)
            n_occ = jnp.where(active_i, c_occ.at[chosen_cell].set(True), c_occ)
            return (n_cells_arr, n_occ), None

        (init_cells, occupied), _ = jax.lax.scan(
            _place_body,
            (init_cells, occupied),
            (init_idx_arange, k_place_items[:max_init_objs]),
        )

        # Scatter initial objects into cfg.pool.slot_shapes() slots via lax.scan
        obj_pos = jnp.broadcast_to(park_pos[None, :], (n_obj, 3))
        obj_color = jnp.zeros((n_obj,), dtype=jnp.int32)
        obj_frozen = jnp.zeros((n_obj,), dtype=jnp.bool_)
        obj_active = jnp.zeros((n_obj,), dtype=jnp.bool_)

        def _scatter_body(carry, i):
            c_pos, c_col, c_frz, c_act = carry
            active_i = (i < n_init) & (init_types[i] >= 0)
            tid_i = jnp.maximum(init_types[i], 0)
            s_i = phys_shapes[tid_i]
            c_i = phys_colors[tid_i]
            cell_i = init_cells[i]
            pos_i = jnp.array(
                [
                    cell_x[cell_i],
                    cell_y[cell_i],
                    cell_floor_z[cell_i] + z_rest_by_shape[s_i],
                ],
                dtype=jnp.float32,
            )

            free_slots = (~c_act) & (slot_shapes == s_i)
            has_slot = jnp.any(free_slots) & active_i
            slot_idx = jnp.argmax(free_slots).astype(jnp.int32)

            n_pos = jnp.where(has_slot, c_pos.at[slot_idx].set(pos_i), c_pos)
            n_col = jnp.where(has_slot, c_col.at[slot_idx].set(c_i), c_col)
            n_frz = jnp.where(has_slot, c_frz.at[slot_idx].set(init_frozen_list[i]), c_frz)
            n_act = jnp.where(has_slot, c_act.at[slot_idx].set(True), c_act)
            return (n_pos, n_col, n_frz, n_act), None

        (obj_pos, obj_color, obj_frozen, obj_active), _ = jax.lax.scan(
            _scatter_body,
            (obj_pos, obj_color, obj_frozen, obj_active),
            jnp.arange(max_init_objs, dtype=jnp.int32),
        )

        # 8. Rule hiding ("uniform" = Appendix A.2 3-way, "visible" = unmasked, "hidden" = all hidden)
        def _mask_rules(rc_in, rs_in, ra_in, rk):
            if hiding_mode == "visible":
                return encode_rules_unmasked(rc_in, rs_in, ra_in)
            if hiding_mode == "hidden":
                hidden_row = jnp.array(
                    [
                        0,
                        PRED_HIDDEN_RULE,
                        SHAPE_HIDDEN_RULE,
                        COLOR_HIDDEN,
                        SHAPE_HIDDEN_RULE,
                        COLOR_HIDDEN,
                        *([0] * 12),
                        *([SHAPE_HIDDEN_RULE, COLOR_HIDDEN] * 4),
                    ],
                    dtype=jnp.int32,
                )
                return jnp.where(ra_in[:, None], hidden_row[None, :], jnp.zeros((max_rules, 26), dtype=jnp.int32))
            return apply_rule_hiding(rc_in, rs_in, ra_in, rk, cfg=cfg)

        obs_rules_masked = _mask_rules(rule_cond, rule_spawns, rule_active, k_hide)
        rules = RuleSet(
            goal=goal,
            rule_cond=rule_cond,
            rule_spawns=rule_spawns,
            rule_active=rule_active,
            rule_consume_frozen=jnp.zeros((max_rules,), dtype=jnp.bool_),
            obs_rules_masked=obs_rules_masked,
        )
        return rules, obj_pos, obj_color, obj_frozen, obj_active, k_place_items[-1]

    # -------------------------------------------------------------------------
    # Step 2: Yaw-Invariant t=0 Pre-Solved Rejection Loop
    # -------------------------------------------------------------------------
    def _is_presolved(
        rules: RuleSet,
        obj_pos: jax.Array,
        obj_color: jax.Array,
        obj_frozen: jax.Array,
        obj_active: jax.Array,
    ) -> jax.Array:
        phys0 = PhysicsState(
            player_pos=topology.spawn_pos[None, :],
            player_vel=jnp.zeros((1, 3), dtype=jnp.float32),
            obj_pos=obj_pos,
            obj_quat=id_quats,
            obj_vel=zero_vel,
            obj_angvel=zero_vel,
            backend_state=None,
        )

        def _check_yaw(yaw_val: jax.Array) -> jax.Array:
            sat0, _ = evaluate_predicate_matrix(
                rules.goal,
                topology,
                phys0,
                slot_shapes,
                obj_color,
                obj_active,
                yaw_val,
                jnp.float32(0.0),
                jnp.int32(-1),
                cfg,
            )
            p1, act1, col1, _, held1, dm1, sm1 = apply_production_rules_with_masks(
                rules,
                topology,
                phys0,
                slot_shapes,
                obj_color,
                obj_active,
                obj_frozen,
                jnp.int32(-1),
                yaw_val,
                jnp.float32(0.0),
                cfg,
            )
            sat1, _ = evaluate_predicate_matrix(
                rules.goal,
                topology,
                p1,
                slot_shapes,
                col1,
                act1,
                yaw_val,
                jnp.float32(0.0),
                held1,
                cfg,
            )
            rule_fired = jnp.any(dm1) | jnp.any(sm1)
            return sat0 | sat1 | rule_fired

        # Always check across 8 yaws if goal or any active rule uses PRED_SEE with PLAYER
        uses_player_see = (
            (rules.goal[1] == PRED_SEE) & (rules.goal[2] == SHAPE_PLAYER)
        ) | jnp.any(
            rules.rule_active
            & (rules.rule_cond[:, 1] == PRED_SEE)
            & (rules.rule_cond[:, 2] == SHAPE_PLAYER)
        )
        return jax.lax.cond(
            uses_player_see,
            lambda _: jnp.any(jax.vmap(_check_yaw)(yaw_probe_8)),
            lambda _: _check_yaw(jnp.float32(0.0)),
            None,
        )

    def _deterministic_fallback(fb_rng: jax.Array) -> tuple[
        RuleSet, jax.Array, jax.Array, jax.Array, jax.Array
    ]:
        # Guaranteed non-presolved hold(player, target) task
        k1, k2 = jax.random.split(fb_rng, 2)
        fb_valid = (
            valid_phys_type
            if allow_wall_goals
            else (valid_phys_type & (phys_shapes != jnp.int32(SHAPE_WALL)))
        )
        fb_valid = jnp.where(jnp.any(fb_valid), fb_valid, valid_phys_type)
        tid_t, _ = _masked_choice(k1, fb_valid)
        s_t, c_t = phys_shapes[tid_t], phys_colors[tid_t]
        goal = jnp.array([0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, s_t, c_t], dtype=jnp.int32)
        rule_cond = jnp.zeros((max_rules, 6), dtype=jnp.int32)
        rule_spawns = jnp.zeros((max_rules, max_spawns, 2), dtype=jnp.int32)
        rule_active = jnp.zeros((max_rules,), dtype=jnp.bool_)

        obj_pos = jnp.broadcast_to(park_pos[None, :], (n_obj, 3))
        obj_color = jnp.zeros((n_obj,), dtype=jnp.int32)
        obj_frozen = jnp.zeros((n_obj,), dtype=jnp.bool_)
        obj_active = jnp.zeros((n_obj,), dtype=jnp.bool_)

        cands = flat_ok & (cell_ids != spawn_flat)
        cands = jnp.where(jnp.any(cands), cands, flat_ok)
        cell_i, _ = _masked_choice(k2, cands)
        pos_i = jnp.array(
            [cell_x[cell_i], cell_y[cell_i], cell_floor_z[cell_i] + z_rest_by_shape[s_t]],
            dtype=jnp.float32,
        )
        free_slots = slot_shapes == s_t
        slot_idx = jnp.argmax(free_slots).astype(jnp.int32)
        has_slot = jnp.any(free_slots)
        obj_pos = jnp.where(has_slot, obj_pos.at[slot_idx].set(pos_i), obj_pos)
        obj_color = jnp.where(has_slot, obj_color.at[slot_idx].set(c_t), obj_color)
        obj_active = jnp.where(has_slot, obj_active.at[slot_idx].set(True), obj_active)

        obs_rules_masked = apply_rule_hiding(rule_cond, rule_spawns, rule_active, k2, cfg=cfg)
        rules = RuleSet(
            goal=goal,
            rule_cond=rule_cond,
            rule_spawns=rule_spawns,
            rule_active=rule_active,
            rule_consume_frozen=jnp.zeros((max_rules,), dtype=jnp.bool_),
            obs_rules_masked=obs_rules_masked,
        )
        return rules, obj_pos, obj_color, obj_frozen, obj_active

    k_init_loop, k_fb = jax.random.split(rng_loop, 2)
    # Initialize dummy carry so _sample_candidate + _is_presolved are traced ONLY ONCE inside while_loop
    init_rules = RuleSet(
        goal=jnp.zeros((6,), dtype=jnp.int32),
        rule_cond=jnp.zeros((max_rules, 6), dtype=jnp.int32),
        rule_spawns=jnp.zeros((max_rules, max_spawns, 2), dtype=jnp.int32),
        rule_active=jnp.zeros((max_rules,), dtype=jnp.bool_),
        rule_consume_frozen=jnp.zeros((max_rules,), dtype=jnp.bool_),
        obs_rules_masked=jnp.zeros((max_rules, 26), dtype=jnp.int32),
    )
    init_pos = jnp.broadcast_to(park_pos[None, :], (n_obj, 3))
    init_col = jnp.zeros((n_obj,), dtype=jnp.int32)
    init_frz = jnp.zeros((n_obj,), dtype=jnp.bool_)
    init_act = jnp.zeros((n_obj,), dtype=jnp.bool_)

    def _cond_fn(carry):
        _rules, _p, _c, _f, _a, ok, attempt = carry
        return (~ok) & (attempt < _MAX_RESAMPLE_ATTEMPTS)

    def _body_fn(carry):
        _, _, _, _, _, _, attempt = carry
        r_new, p_new, c_new, f_new, a_new, _ = _sample_candidate(
            jax.random.fold_in(k_init_loop, attempt)
        )
        ok_new = ~_is_presolved(r_new, p_new, c_new, f_new, a_new)
        return r_new, p_new, c_new, f_new, a_new, ok_new, attempt + 1

    rules_f, pos_f, col_f, frz_f, act_f, ok_f, _ = jax.lax.while_loop(
        _cond_fn,
        _body_fn,
        (init_rules, init_pos, init_col, init_frz, init_act, jnp.bool_(False), jnp.int32(0)),
    )

    rules_fb, pos_fb, col_fb, frz_fb, act_fb = _deterministic_fallback(k_fb)
    rules_out = jax.tree_util.tree_map(
        lambda a, b: jnp.where(ok_f, a, b), rules_f, rules_fb
    )
    pos_out = jnp.where(ok_f, pos_f, pos_fb)
    col_out = jnp.where(ok_f, col_f, col_fb)
    frz_out = jnp.where(ok_f, frz_f, frz_fb)
    act_out = jnp.where(ok_f, act_f, act_fb)

    # Optional stationary restraint / fragile-goal niche (dont_act / dont_peek style):
    # Two non-wall objects placed together (0.72m <= 1.0m NEAR_THRESHOLD) on a flat tile
    # with goal=near(A, B) and player-hazard DESTROY rules that punish indiscriminate action.
    if float(restraint_prob) > 0.0:
        k_rcoin, k_rmode, k_ra, k_rb, k_rcell, k_rdist_t, k_rdist_c, k_rhide = jax.random.split(rng_rest, 8)
        rest_valid = (
            valid_phys_type
            if allow_wall_goals
            else (valid_phys_type & (phys_shapes != jnp.int32(SHAPE_WALL)))
        )
        rest_valid = jnp.where(jnp.any(rest_valid), rest_valid, valid_phys_type)
        r_tid_a, _ = _masked_choice(k_ra, rest_valid)
        r_sa, r_ca = phys_shapes[r_tid_a], phys_colors[r_tid_a]
        r_cand_b = (
            rest_valid
            & (phys_ids != r_tid_a)
            & ((phys_shapes != r_sa) | (pool_cap_by_shape[phys_shapes] >= 2))
        )
        r_tid_b, r_has_b = _masked_choice(k_rb, r_cand_b)
        r_sb, r_cb = phys_shapes[r_tid_b], phys_colors[r_tid_b]

        is_peek = (jax.random.uniform(k_rmode) < 0.5) & has_occluded_cell
        c_peek = flat_ok & cell_occluded_from_spawn & (dist_to_spawn >= 2.5)
        c_peek = jnp.where(jnp.any(c_peek), c_peek, flat_ok & cell_occluded_from_spawn)
        c_act = flat_ok & (dist_to_spawn >= 2.5) & (dist_to_spawn <= 6.5)
        c_act = jnp.where(jnp.any(c_act), c_act, flat_ok & (cell_ids != spawn_flat))
        c_act = jnp.where(jnp.any(c_act), c_act, flat_ok)
        r_cell, _ = _masked_choice(k_rcell, jnp.where(is_peek, c_peek, c_act))

        # Place A and B side-by-side (0.72m apart) strictly inside flat tile r_cell
        r_pos_a = jnp.array([cell_x[r_cell] - 0.36, cell_y[r_cell], cell_floor_z[r_cell] + z_rest_by_shape[r_sa]], dtype=jnp.float32)
        r_pos_b = jnp.array([cell_x[r_cell] + 0.36, cell_y[r_cell], cell_floor_z[r_cell] + z_rest_by_shape[r_sb]], dtype=jnp.float32)

        r_obj_pos = jnp.broadcast_to(park_pos[None, :], (n_obj, 3))
        r_obj_col = jnp.zeros((n_obj,), dtype=jnp.int32)
        r_obj_frz = jnp.zeros((n_obj,), dtype=jnp.bool_)
        r_obj_act = jnp.zeros((n_obj,), dtype=jnp.bool_)

        slot_a = jnp.argmax((~r_obj_act) & (slot_shapes == r_sa)).astype(jnp.int32)
        has_sa = jnp.any((~r_obj_act) & (slot_shapes == r_sa))
        r_obj_pos = jnp.where(has_sa, r_obj_pos.at[slot_a].set(r_pos_a), r_obj_pos)
        r_obj_col = jnp.where(has_sa, r_obj_col.at[slot_a].set(r_ca), r_obj_col)
        r_obj_act = jnp.where(has_sa, r_obj_act.at[slot_a].set(True), r_obj_act)

        slot_b = jnp.argmax((~r_obj_act) & (slot_shapes == r_sb)).astype(jnp.int32)
        has_sb = jnp.any((~r_obj_act) & (slot_shapes == r_sb))
        r_obj_pos = jnp.where(has_sb, r_obj_pos.at[slot_b].set(r_pos_b), r_obj_pos)
        r_obj_col = jnp.where(has_sb, r_obj_col.at[slot_b].set(r_cb), r_obj_col)
        r_obj_act = jnp.where(has_sb, r_obj_act.at[slot_b].set(True), r_obj_act)

        # Optional 1 distractor elsewhere (if max_distractors > 0)
        if eff_max_distractors > 0:
            d_cand_t = valid_phys_type & (phys_ids != r_tid_a) & (phys_ids != r_tid_b)
            d_tid, d_has_t = _masked_choice(k_rdist_t, d_cand_t)
            d_s, d_c = phys_shapes[d_tid], phys_colors[d_tid]
            d_cells = flat_ok & (cell_ids != spawn_flat) & (cell_ids != r_cell)
            d_cell, d_has_c = _masked_choice(k_rdist_c, d_cells)
            d_free = (~r_obj_act) & (slot_shapes == d_s)
            d_slot = jnp.argmax(d_free).astype(jnp.int32)
            d_ok = d_has_t & d_has_c & jnp.any(d_free)
            d_pos = jnp.array([cell_x[d_cell], cell_y[d_cell], cell_floor_z[d_cell] + z_rest_by_shape[d_s]], dtype=jnp.float32)
            r_obj_pos = jnp.where(d_ok, r_obj_pos.at[d_slot].set(d_pos), r_obj_pos)
            r_obj_col = jnp.where(d_ok, r_obj_col.at[d_slot].set(d_c), r_obj_col)
            r_obj_act = jnp.where(d_ok, r_obj_act.at[d_slot].set(True), r_obj_act)

        r_goal = jnp.array([0, PRED_NEAR, r_sa, r_ca, r_sb, r_cb], dtype=jnp.int32)
        r_rc = jnp.zeros((max_rules, 6), dtype=jnp.int32)
        r_rs = jnp.zeros((max_rules, max_spawns, 2), dtype=jnp.int32)
        r_ra = jnp.zeros((max_rules,), dtype=jnp.bool_)
        if max_rules >= 4:
            p_haz1 = jnp.where(is_peek, jnp.int32(PRED_SEE), jnp.int32(PRED_TOUCHING))
            r_rc = (
                r_rc.at[0].set(jnp.array([0, p_haz1, SHAPE_PLAYER, COLOR_NONE, r_sa, r_ca], dtype=jnp.int32))
                .at[1].set(jnp.array([0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, r_sa, r_ca], dtype=jnp.int32))
                .at[2].set(jnp.array([0, p_haz1, SHAPE_PLAYER, COLOR_NONE, r_sb, r_cb], dtype=jnp.int32))
                .at[3].set(jnp.array([0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, r_sb, r_cb], dtype=jnp.int32))
            )
            r_ra = r_ra.at[0:4].set(True)

        if hiding_mode == "visible":
            r_obs_m = encode_rules_unmasked(r_rc, r_rs, r_ra)
        elif hiding_mode == "hidden":
            r_hrow = jnp.array(
                [
                    0, PRED_HIDDEN_RULE, SHAPE_HIDDEN_RULE, COLOR_HIDDEN,
                    SHAPE_HIDDEN_RULE, COLOR_HIDDEN, *([0] * 12),
                    *([SHAPE_HIDDEN_RULE, COLOR_HIDDEN] * 4),
                ],
                dtype=jnp.int32,
            )
            r_obs_m = jnp.where(r_ra[:, None], r_hrow[None, :], jnp.zeros((max_rules, 26), dtype=jnp.int32))
        else:
            r_obs_m = apply_rule_hiding(r_rc, r_rs, r_ra, k_rhide, cfg=cfg)

        r_rules = RuleSet(
            goal=r_goal,
            rule_cond=r_rc,
            rule_spawns=r_rs,
            rule_active=r_ra,
            rule_consume_frozen=jnp.zeros((max_rules,), dtype=jnp.bool_),
            obs_rules_masked=r_obs_m,
        )
        use_rest = (jax.random.uniform(k_rcoin) < float(restraint_prob)) & r_has_b & has_sa & has_sb
        rules_out = jax.tree_util.tree_map(lambda a, b: jnp.where(use_rest, a, b), r_rules, rules_out)
        pos_out = jnp.where(use_rest, r_obj_pos, pos_out)
        col_out = jnp.where(use_rest, r_obj_col, col_out)
        frz_out = jnp.where(use_rest, r_obj_frz, frz_out)
        act_out = jnp.where(use_rest, r_obj_act, act_out)

    # Optional stationary push-only niche (push_dont_lift / spacer_tool style):
    # Two non-wall ingredients A, B placed on adjacent same-height reachable flat tiles (1.5m apart,
    # strictly > 1.0m NEAR_THRESHOLD so 0% no-op leak) with R0: near/touch(A, B) -> C,
    # R1: hold(Player, A) -> DESTROY [], R2: hold(Player, B) -> DESTROY [], and goal=near/hold(Player, C).
    if float(push_only_prob) > 0.0:
        (
            k_pcoin, k_pa, k_pb, k_pc, k_pcell_a, k_pcell_b,
            k_ppred, k_pgoal, k_pdist_t, k_pdist_c, k_phide,
        ) = jax.random.split(rng_push, 11)
        p_valid = (
            valid_phys_type
            if allow_wall_goals
            else (valid_phys_type & (phys_shapes != jnp.int32(SHAPE_WALL)))
        )
        p_valid = jnp.where(jnp.any(p_valid), p_valid, valid_phys_type)
        p_tid_a, p_has_a = _masked_choice(k_pa, p_valid)
        p_sa, p_ca = phys_shapes[p_tid_a], phys_colors[p_tid_a]
        p_cand_b = p_valid & (phys_ids != p_tid_a) & ((phys_shapes != p_sa) | (pool_cap_by_shape[phys_shapes] >= 2))
        p_tid_b, p_has_b = _masked_choice(k_pb, p_cand_b)
        p_sb, p_cb = phys_shapes[p_tid_b], phys_colors[p_tid_b]
        p_cand_c = p_valid & (phys_ids != p_tid_a) & (phys_ids != p_tid_b)
        p_tid_c, p_has_c = _masked_choice(k_pc, p_cand_c)
        p_sc, p_cc = phys_shapes[p_tid_c], phys_colors[p_tid_c]

        # Pick adjacent same-height flat pair (cell_a, cell_b), both away from spawn (>= 2.5m)
        far_flat = flat_ok & (cell_ids != spawn_flat) & (dist_to_spawn >= 2.5)
        has_far_adj = jnp.any(adj_same_h & far_flat[:, None] & far_flat[None, :], axis=1)
        cand_pa = far_flat & has_far_adj
        cand_pa_fb = flat_ok & (cell_ids != spawn_flat) & jnp.any(adj_same_h & (cell_ids[None, :] != spawn_flat), axis=1)
        cand_pa_eff = jnp.where(jnp.any(cand_pa), cand_pa, cand_pa_fb)
        p_cell_a, p_has_ca = _masked_choice(k_pcell_a, cand_pa_eff)
        cand_pb = adj_same_h[p_cell_a] & far_flat
        cand_pb = jnp.where(jnp.any(cand_pb), cand_pb, adj_same_h[p_cell_a] & flat_ok & (cell_ids != spawn_flat))
        p_cell_b, p_has_cb = _masked_choice(k_pcell_b, cand_pb)

        p_obj_pos = jnp.broadcast_to(park_pos[None, :], (n_obj, 3))
        p_obj_col = jnp.zeros((n_obj,), dtype=jnp.int32)
        p_obj_frz = jnp.zeros((n_obj,), dtype=jnp.bool_)
        p_obj_act = jnp.zeros((n_obj,), dtype=jnp.bool_)

        pos_pa = jnp.array([cell_x[p_cell_a], cell_y[p_cell_a], cell_floor_z[p_cell_a] + z_rest_by_shape[p_sa]], dtype=jnp.float32)
        pos_pb = jnp.array([cell_x[p_cell_b], cell_y[p_cell_b], cell_floor_z[p_cell_b] + z_rest_by_shape[p_sb]], dtype=jnp.float32)

        ps_a = jnp.argmax((~p_obj_act) & (slot_shapes == p_sa)).astype(jnp.int32)
        ph_sa = jnp.any((~p_obj_act) & (slot_shapes == p_sa))
        p_obj_pos = jnp.where(ph_sa, p_obj_pos.at[ps_a].set(pos_pa), p_obj_pos)
        p_obj_col = jnp.where(ph_sa, p_obj_col.at[ps_a].set(p_ca), p_obj_col)
        p_obj_act = jnp.where(ph_sa, p_obj_act.at[ps_a].set(True), p_obj_act)

        ps_b = jnp.argmax((~p_obj_act) & (slot_shapes == p_sb)).astype(jnp.int32)
        ph_sb = jnp.any((~p_obj_act) & (slot_shapes == p_sb))
        p_obj_pos = jnp.where(ph_sb, p_obj_pos.at[ps_b].set(pos_pb), p_obj_pos)
        p_obj_col = jnp.where(ph_sb, p_obj_col.at[ps_b].set(p_cb), p_obj_col)
        p_obj_act = jnp.where(ph_sb, p_obj_act.at[ps_b].set(True), p_obj_act)

        # Optional 1 safe distractor (can even serve as a pushing/spacer object!)
        if eff_max_distractors > 0:
            pd_cand_t = valid_phys_type & (phys_ids != p_tid_a) & (phys_ids != p_tid_b) & (phys_ids != p_tid_c)
            pd_tid, pd_has_t = _masked_choice(k_pdist_t, pd_cand_t)
            pd_s, pd_c = phys_shapes[pd_tid], phys_colors[pd_tid]
            pd_cells = flat_ok & (cell_ids != spawn_flat) & (cell_ids != p_cell_a) & (cell_ids != p_cell_b)
            pd_cell, pd_has_c = _masked_choice(k_pdist_c, pd_cells)
            pd_free = (~p_obj_act) & (slot_shapes == pd_s)
            pd_slot = jnp.argmax(pd_free).astype(jnp.int32)
            pd_ok = pd_has_t & pd_has_c & jnp.any(pd_free)
            pd_pos = jnp.array([cell_x[pd_cell], cell_y[pd_cell], cell_floor_z[pd_cell] + z_rest_by_shape[pd_s]], dtype=jnp.float32)
            p_obj_pos = jnp.where(pd_ok, p_obj_pos.at[pd_slot].set(pd_pos), p_obj_pos)
            p_obj_col = jnp.where(pd_ok, p_obj_col.at[pd_slot].set(pd_c), p_obj_col)
            p_obj_act = jnp.where(pd_ok, p_obj_act.at[pd_slot].set(True), p_obj_act)

        p_gpred = jnp.where(jax.random.uniform(k_pgoal) < 0.5, jnp.int32(PRED_NEAR), jnp.int32(PRED_HOLD))
        p_goal = jnp.array([0, p_gpred, SHAPE_PLAYER, COLOR_NONE, p_sc, p_cc], dtype=jnp.int32)
        p_rpred = jnp.where(jax.random.uniform(k_ppred) < 0.5, jnp.int32(PRED_NEAR), jnp.int32(PRED_TOUCHING))
        p_rc = jnp.zeros((max_rules, 6), dtype=jnp.int32)
        p_rs = jnp.zeros((max_rules, max_spawns, 2), dtype=jnp.int32)
        p_ra = jnp.zeros((max_rules,), dtype=jnp.bool_)
        if max_rules >= 3:
            p_rc = (
                p_rc.at[0].set(jnp.array([0, p_rpred, p_sa, p_ca, p_sb, p_cb], dtype=jnp.int32))
                .at[1].set(jnp.array([0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, p_sa, p_ca], dtype=jnp.int32))
                .at[2].set(jnp.array([0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, p_sb, p_cb], dtype=jnp.int32))
            )
            p_rs = p_rs.at[0, 0].set(jnp.array([p_sc, p_cc], dtype=jnp.int32))
            p_ra = p_ra.at[0:3].set(True)

        if hiding_mode == "visible":
            p_obs_m = encode_rules_unmasked(p_rc, p_rs, p_ra)
        elif hiding_mode == "hidden":
            p_hrow = jnp.array(
                [
                    0, PRED_HIDDEN_RULE, SHAPE_HIDDEN_RULE, COLOR_HIDDEN,
                    SHAPE_HIDDEN_RULE, COLOR_HIDDEN, *([0] * 12),
                    *([SHAPE_HIDDEN_RULE, COLOR_HIDDEN] * 4),
                ],
                dtype=jnp.int32,
            )
            p_obs_m = jnp.where(p_ra[:, None], p_hrow[None, :], jnp.zeros((max_rules, 26), dtype=jnp.int32))
        else:
            p_obs_m = apply_rule_hiding(p_rc, p_rs, p_ra, k_phide, cfg=cfg)

        p_rules = RuleSet(
            goal=p_goal,
            rule_cond=p_rc,
            rule_spawns=p_rs,
            rule_active=p_ra,
            rule_consume_frozen=jnp.zeros((max_rules,), dtype=jnp.bool_),
            obs_rules_masked=p_obs_m,
        )
        use_push = (
            (jax.random.uniform(k_pcoin) < float(push_only_prob))
            & p_has_a & p_has_b & p_has_c & p_has_ca & p_has_cb & ph_sa & ph_sb
        )
        rules_out = jax.tree_util.tree_map(lambda a, b: jnp.where(use_push, a, b), p_rules, rules_out)
        pos_out = jnp.where(use_push, p_obj_pos, pos_out)
        col_out = jnp.where(use_push, p_obj_col, col_out)
        frz_out = jnp.where(use_push, p_obj_frz, frz_out)
        act_out = jnp.where(use_push, p_obj_act, act_out)

    # -------------------------------------------------------------------------
    # Step 3: Trial duration & trial count scalars
    # -------------------------------------------------------------------------
    trial_steps = jax.random.randint(
        rng_steps,
        (),
        cfg.min_trial_steps,
        cfg.max_trial_steps + 1,
        dtype=jnp.int32,
    )
    if split == "train":
        num_trials = jax.random.randint(rng_trials, (), 1, 7, dtype=jnp.int32)
    else:
        ev_idx = jax.random.randint(rng_trials, (), 0, 6, dtype=jnp.int32)
        num_trials = eval_num_trials[ev_idx]

    return TaskSpec(
        topology=topology,
        rules=rules_out,
        init_obj_pos=pos_out,
        init_obj_shape=slot_shapes,
        init_obj_color=col_out,
        init_obj_frozen=frz_out,
        init_obj_active=act_out,
        trial_steps=trial_steps,
        num_trials=num_trials,
    )


@partial(
    jax.jit,
    static_argnames=(
        "split",
        "cfg",
        "min_chain_len",
        "max_chain_len",
        "branch_prob",
        "hiding_mode",
        "max_distractors",
        "max_dead_ends",
        "allow_wall_goals",
        "goal_profile",
        "spawn_spread_mode",
        "restraint_prob",
        "obj_obj_rule_prob",
        "allow_wall_craft",
        "push_only_prob",
        "allow_frozen",
    ),
)
def _generate_task_jit(
    rng: jax.Array,
    split: str,
    cfg: EnvConfig,
    min_chain_len: int = 0,
    max_chain_len: int = _MAX_CHAIN_LEN_CAP,
    branch_prob: float = 0.50,
    hiding_mode: str = "uniform",
    max_distractors: int = _MAX_DISTRACTORS_CAP,
    max_dead_ends: int = _MAX_DEAD_ENDS_CAP,
    allow_wall_goals: bool = True,
    goal_profile: str = "legacy",
    spawn_spread_mode: str = "full",
    restraint_prob: float = 0.0,
    obj_obj_rule_prob: float = -1.0,
    allow_wall_craft: bool = True,
    push_only_prob: float = 0.0,
    allow_frozen: bool = True,
) -> TaskSpec:
    k_topo, k_task = jax.random.split(rng, 2)
    topology = generate_topology(k_topo, split=split, cfg=cfg)
    return _generate_task_from_topology_jit(
        k_task,
        topology,
        split,
        cfg,
        min_chain_len=min_chain_len,
        max_chain_len=max_chain_len,
        branch_prob=branch_prob,
        hiding_mode=hiding_mode,
        max_distractors=max_distractors,
        max_dead_ends=max_dead_ends,
        allow_wall_goals=allow_wall_goals,
        goal_profile=goal_profile,
        spawn_spread_mode=spawn_spread_mode,
        restraint_prob=restraint_prob,
        obj_obj_rule_prob=obj_obj_rule_prob,
        allow_wall_craft=allow_wall_craft,
        push_only_prob=push_only_prob,
        allow_frozen=allow_frozen,
    )


def generate_task_from_topology(
    rng: jax.Array,
    topology: WorldTopology,
    split: str = "train",
    cfg: EnvConfig = EnvConfig(),
    *,
    min_chain_len: int = 0,
    max_chain_len: int = _MAX_CHAIN_LEN_CAP,
    branch_prob: float = 0.50,
    hiding_mode: str = "uniform",
    max_distractors: int = _MAX_DISTRACTORS_CAP,
    max_dead_ends: int = _MAX_DEAD_ENDS_CAP,
    allow_wall_goals: bool = True,
    goal_profile: str = "legacy",
    spawn_spread_mode: str = "full",
    restraint_prob: float = 0.0,
    obj_obj_rule_prob: float = -1.0,
    allow_wall_craft: bool = True,
    push_only_prob: float = 0.0,
    allow_frozen: bool = True,
) -> TaskSpec:
    """Generate a procedural Appendix A.2 ``TaskSpec`` on a given ``WorldTopology``."""
    if split not in ("train", "eval"):
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
    if hiding_mode not in ("uniform", "visible", "hidden"):
        raise ValueError(f"hiding_mode must be 'uniform', 'visible', or 'hidden', got {hiding_mode!r}")
    if goal_profile not in ("legacy", "ada_v2"):
        raise ValueError(f"goal_profile must be 'legacy' or 'ada_v2', got {goal_profile!r}")
    if spawn_spread_mode not in ("full", "mixed"):
        raise ValueError(f"spawn_spread_mode must be 'full' or 'mixed', got {spawn_spread_mode!r}")
    return _generate_task_from_topology_jit(
        rng,
        topology,
        split,
        cfg,
        min_chain_len=min_chain_len,
        max_chain_len=max_chain_len,
        branch_prob=branch_prob,
        hiding_mode=hiding_mode,
        max_distractors=max_distractors,
        max_dead_ends=max_dead_ends,
        allow_wall_goals=allow_wall_goals,
        goal_profile=goal_profile,
        spawn_spread_mode=spawn_spread_mode,
        restraint_prob=restraint_prob,
        obj_obj_rule_prob=obj_obj_rule_prob,
        allow_wall_craft=allow_wall_craft,
        push_only_prob=push_only_prob,
        allow_frozen=allow_frozen,
    )


def generate_task(
    rng: jax.Array,
    split: str = "train",
    cfg: EnvConfig = EnvConfig(),
    *,
    min_chain_len: int = 0,
    max_chain_len: int = _MAX_CHAIN_LEN_CAP,
    branch_prob: float = 0.50,
    hiding_mode: str = "uniform",
    max_distractors: int = _MAX_DISTRACTORS_CAP,
    max_dead_ends: int = _MAX_DEAD_ENDS_CAP,
    allow_wall_goals: bool = True,
    goal_profile: str = "legacy",
    spawn_spread_mode: str = "full",
    restraint_prob: float = 0.0,
    obj_obj_rule_prob: float = -1.0,
    allow_wall_craft: bool = True,
    push_only_prob: float = 0.0,
    allow_frozen: bool = True,
) -> TaskSpec:
    """Generate a complete procedural XLand 2.0 ``TaskSpec`` for ``split``."""
    if split not in ("train", "eval"):
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
    if hiding_mode not in ("uniform", "visible", "hidden"):
        raise ValueError(f"hiding_mode must be 'uniform', 'visible', or 'hidden', got {hiding_mode!r}")
    if goal_profile not in ("legacy", "ada_v2"):
        raise ValueError(f"goal_profile must be 'legacy' or 'ada_v2', got {goal_profile!r}")
    if spawn_spread_mode not in ("full", "mixed"):
        raise ValueError(f"spawn_spread_mode must be 'full' or 'mixed', got {spawn_spread_mode!r}")
    return _generate_task_jit(
        rng,
        split,
        cfg,
        min_chain_len=min_chain_len,
        max_chain_len=max_chain_len,
        branch_prob=branch_prob,
        hiding_mode=hiding_mode,
        max_distractors=max_distractors,
        max_dead_ends=max_dead_ends,
        allow_wall_goals=allow_wall_goals,
        goal_profile=goal_profile,
        spawn_spread_mode=spawn_spread_mode,
        restraint_prob=restraint_prob,
        obj_obj_rule_prob=obj_obj_rule_prob,
        allow_wall_craft=allow_wall_craft,
        push_only_prob=push_only_prob,
        allow_frozen=allow_frozen,
    )


__all__ = [
    "generate_task",
    "generate_task_from_topology",
]
