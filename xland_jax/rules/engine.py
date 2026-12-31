"""Pure-JAX production rule execution and pool-sliced spawning for XLand 2.0.

Executes active rules sequentially in priority order ``0..cfg.max_rules - 1``
via ``jax.lax.scan``, maintaining strict separation between intra-step
eligibility (preventing same-step rule chaining) and pool slot availability
(allowing immediate reuse of slots freed by consumption within the same step).
"""

from __future__ import annotations

from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp

from xland_jax.config import EnvConfig
from xland_jax.rules.predicates import compute_see_matrix, evaluate_predicate_matrix
from xland_jax.types import (
    COLOR_NONE,
    PRED_NONE,
    PRED_SEE,
    SHAPE_NONE,
    SHAPE_SPHERE,
    SHAPE_WALL,
    PhysicsState,
    RuleSet,
    WorldTopology,
)

_DESPAWN_PARK_POS = (0.0, 0.0, -100.0)
_IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)
_SPAWN_RING_RADIUS: float = 0.40


@partial(jax.jit, static_argnames=("cfg", "los_fn"))
def apply_production_rules_with_masks(
    rules: RuleSet,
    topology: WorldTopology,
    physics_state: PhysicsState,
    obj_shape: jax.Array,
    obj_color: jax.Array,
    obj_active: jax.Array,
    obj_frozen: jax.Array,
    held_obj_idx: jax.Array,
    player_yaw: jax.Array,
    player_pitch: jax.Array,
    cfg: EnvConfig = EnvConfig(),
    contact_dist_matrix: jax.Array | None = None,
    los_fn: Callable[..., jax.Array] | None = None,
) -> tuple[
    PhysicsState,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Execute production rules and return updated state plus despawn/spawn masks.

    Note:
        ``obj_shape`` must match ``cfg.pool.slot_shapes()`` across all
        ``cfg.max_objects`` slots (including inactive slots) so that newly
        spawned objects are immediately visible to ``evaluate_predicate_matrix``.

    Returns:
        ``(physics_state, obj_active, obj_color, obj_frozen, held_obj_idx,
        despawn_mask, spawn_mask)`` where ``despawn_mask`` and ``spawn_mask``
        are ``bool (max_objects,)`` masks for syncing external physics backends.
    """
    n_obj = cfg.max_objects
    n_ent = n_obj + 1

    obj_shape_arr = jnp.asarray(obj_shape, dtype=jnp.int32)
    obj_color_arr = jnp.asarray(obj_color, dtype=jnp.int32)
    obj_active_arr = jnp.asarray(obj_active, dtype=jnp.bool_)
    obj_frozen_arr = jnp.asarray(obj_frozen, dtype=jnp.bool_)
    held_idx = jnp.asarray(held_obj_idx, dtype=jnp.int32).reshape(())
    yaw = jnp.asarray(player_yaw, dtype=jnp.float32).reshape(())
    pitch = jnp.asarray(player_pitch, dtype=jnp.float32).reshape(())

    player_pos_0 = jnp.reshape(
        jnp.asarray(physics_state.player_pos, dtype=jnp.float32), (-1, 3)
    )[0]
    forward_xy = jnp.array([jnp.cos(yaw), jnp.sin(yaw), 0.0], dtype=jnp.float32)
    player_forward_pos = player_pos_0 + 0.8 * forward_xy

    slot_shapes = jnp.asarray(cfg.pool.slot_shapes(), dtype=jnp.int32)
    slot_indices = jnp.arange(n_obj, dtype=jnp.int32)
    non_diag = ~jnp.eye(n_ent, dtype=jnp.bool_)

    grid_h, grid_w = topology.grid_heights.shape
    arena_w = float(grid_w) * float(cfg.tile_size)
    arena_h = float(grid_h) * float(cfg.tile_size)
    margin = min(0.5, 0.25 * min(arena_w, arena_h))
    min_xy = jnp.float32(margin)
    max_x = jnp.float32(arena_w - margin)
    max_y = jnp.float32(arena_h - margin)

    park_pos = jnp.array(_DESPAWN_PARK_POS, dtype=jnp.float32)
    id_quat = jnp.array(_IDENTITY_QUAT, dtype=jnp.float32)
    zero_vec = jnp.zeros((3,), dtype=jnp.float32)

    # Precompute see_matrix ONCE per step (avoids 16x redundant 768-ray LOS inside vmap scan!)
    any_see_rule = jnp.any(rules.rule_active & (rules.rule_cond[:, 1] == PRED_SEE))
    step_see_mat = jax.lax.cond(
        any_see_rule,
        lambda _: compute_see_matrix(
            topology=topology,
            physics_state=physics_state,
            obj_shape=obj_shape_arr,
            obj_active=obj_active_arr,
            player_yaw=yaw,
            player_pitch=pitch,
            cfg=cfg,
            los_fn=los_fn,
        ),
        lambda _: jnp.zeros((n_ent, n_ent), dtype=jnp.bool_),
        None,
    )

    def _rule_step(carry, r: jax.Array):
        (
            obj_pos,
            obj_quat,
            obj_vel,
            obj_angvel,
            cur_active,
            eligible_obj,
            cur_color,
            cur_frozen,
            cur_held,
            despawn_mask,
            spawn_mask,
        ) = carry

        cond_r = rules.rule_cond[r]
        spawns_r = rules.rule_spawns[r]  # (max_spawns_per_rule, 2)
        allow_frozen_r = rules.rule_consume_frozen[r]
        can_eval = rules.rule_active[r] & (cond_r[1] != PRED_NONE)

        def _eval(_: None):
            phys_step = PhysicsState(
                player_pos=physics_state.player_pos,
                player_vel=physics_state.player_vel,
                obj_pos=obj_pos,
                obj_quat=obj_quat,
                obj_vel=obj_vel,
                obj_angvel=obj_angvel,
                backend_state=None,
            )
            satisfied, pair_mat = evaluate_predicate_matrix(
                cond=cond_r,
                topology=topology,
                physics_state=phys_step,
                obj_shape=obj_shape_arr,
                obj_color=cur_color,
                obj_active=eligible_obj,
                player_yaw=yaw,
                player_pitch=pitch,
                held_obj_idx=cur_held,
                cfg=cfg,
                contact_dist_matrix=contact_dist_matrix,
                los_fn=los_fn,
                precomputed_see_matrix=step_see_mat,
            )
            return satisfied, pair_mat & non_diag

        def _noop(_: None):
            return jnp.bool_(False), jnp.zeros((n_ent, n_ent), dtype=jnp.bool_)

        rule_fired, pair_matrix = jax.lax.cond(can_eval, _eval, _noop, None)

        has_match = jnp.any(pair_matrix)
        consume_pair = rule_fired & has_match

        flat_idx = jnp.argmax(pair_matrix.reshape((-1,)))
        idx_a = flat_idx // n_ent
        idx_b = flat_idx % n_ent

        is_obj_a = idx_a < n_obj
        is_obj_b = idx_b < n_obj
        safe_a = jnp.minimum(idx_a, n_obj - 1)
        safe_b = jnp.minimum(idx_b, n_obj - 1)

        # Compute spawn anchor BEFORE parking consumed slots
        pos_a = obj_pos[safe_a]
        pos_b = obj_pos[safe_b]
        both_obj = is_obj_a & is_obj_b
        only_a = is_obj_a & (~is_obj_b)
        only_b = (~is_obj_a) & is_obj_b
        matched_anchor = jnp.where(
            both_obj,
            0.5 * (pos_a + pos_b),
            jnp.where(only_a, pos_a, jnp.where(only_b, pos_b, player_forward_pos)),
        )
        anchor_pos = jnp.where(consume_pair, matched_anchor, player_forward_pos)

        # Consumption (non-player, respecting frozen unless rule_consume_frozen[r])
        consume_a = consume_pair & is_obj_a & ((~cur_frozen[safe_a]) | allow_frozen_r)
        consume_b = consume_pair & is_obj_b & ((~cur_frozen[safe_b]) | allow_frozen_r)

        consumed_a = (slot_indices == safe_a) & consume_a
        consumed_b = (slot_indices == safe_b) & consume_b
        consumed_this_rule = consumed_a | consumed_b

        held_consumed = (cur_held >= 0) & jnp.any(
            consumed_this_rule & (slot_indices == cur_held)
        )
        cur_held = jnp.where(held_consumed, jnp.int32(-1), cur_held)

        # Park despawned objects and clear eligibility + active status
        mask_c = consumed_this_rule[:, None]
        obj_pos = jnp.where(mask_c, park_pos[None, :], obj_pos)
        obj_quat = jnp.where(mask_c, id_quat[None, :], obj_quat)
        obj_vel = jnp.where(mask_c, zero_vec[None, :], obj_vel)
        obj_angvel = jnp.where(mask_c, zero_vec[None, :], obj_angvel)

        cur_active = cur_active & (~consumed_this_rule)
        eligible_obj = eligible_obj & (~consumed_this_rule)
        cur_frozen = cur_frozen & (~consumed_this_rule)
        cur_color = jnp.where(consumed_this_rule, jnp.int32(COLOR_NONE), cur_color)
        despawn_mask = despawn_mask | consumed_this_rule

        # Spawn 0..max_spawns_per_rule-1 outputs into PoolConfig shape slices
        sp_shapes = spawns_r[:, 0]
        sp_colors = spawns_r[:, 1]
        valid_spawns = (sp_shapes != SHAPE_NONE) & (sp_colors != COLOR_NONE)
        num_valid = jnp.sum(valid_spawns.astype(jnp.int32))
        ranks = jnp.cumsum(valid_spawns.astype(jnp.int32)) - 1

        for k in range(cfg.max_spawns_per_rule):
            s_shape = sp_shapes[k]
            s_color = sp_colors[k]
            s_valid = rule_fired & valid_spawns[k]

            angle = (
                2.0
                * jnp.pi
                * ranks[k].astype(jnp.float32)
                / jnp.maximum(num_valid.astype(jnp.float32), 1.0)
            )
            offset_xy = jnp.where(
                num_valid > 1,
                jnp.array(
                    [
                        _SPAWN_RING_RADIUS * jnp.cos(angle),
                        _SPAWN_RING_RADIUS * jnp.sin(angle),
                    ],
                    dtype=jnp.float32,
                ),
                jnp.zeros((2,), dtype=jnp.float32),
            )
            sx = jnp.clip(anchor_pos[0] + offset_xy[0], min_xy, max_x)
            sy = jnp.clip(anchor_pos[1] + offset_xy[1], min_xy, max_y)

            col = jnp.clip(
                jnp.floor(sx / jnp.float32(cfg.tile_size)).astype(jnp.int32),
                0,
                grid_w - 1,
            )
            row = jnp.clip(
                jnp.floor(sy / jnp.float32(cfg.tile_size)).astype(jnp.int32),
                0,
                grid_h - 1,
            )
            floor_z = topology.grid_heights[row, col].astype(jnp.float32) * jnp.float32(
                cfg.height_step
            )
            z_clear = jnp.where(
                s_shape == SHAPE_WALL, jnp.float32(0.75), jnp.float32(0.35)
            )
            sz = jnp.maximum(anchor_pos[2], floor_z + z_clear)
            spawn_xyz = jnp.array([sx, sy, sz], dtype=jnp.float32)

            candidates = (~cur_active) & (slot_shapes == s_shape)
            do_spawn = s_valid & jnp.any(candidates)
            free_idx = jnp.argmax(candidates)
            write_slot = do_spawn & (slot_indices == free_idx)
            write_slot_2d = write_slot[:, None]

            if cfg.pool.num_spheres >= 16:
                spawn_vel = jnp.where(
                    (s_shape == SHAPE_SPHERE) & (num_valid >= 2),
                    jnp.array(
                        [2.4 * jnp.cos(angle), 2.4 * jnp.sin(angle), 5.2],
                        dtype=jnp.float32,
                    ),
                    zero_vec,
                )
            else:
                spawn_vel = zero_vec

            obj_pos = jnp.where(write_slot_2d, spawn_xyz[None, :], obj_pos)
            obj_quat = jnp.where(write_slot_2d, id_quat[None, :], obj_quat)
            obj_vel = jnp.where(write_slot_2d, spawn_vel[None, :], obj_vel)
            obj_angvel = jnp.where(write_slot_2d, zero_vec[None, :], obj_angvel)

            cur_active = cur_active | write_slot
            cur_frozen = jnp.where(write_slot, jnp.bool_(False), cur_frozen)
            cur_color = jnp.where(write_slot, s_color, cur_color)
            spawn_mask = spawn_mask | write_slot

        next_carry = (
            obj_pos,
            obj_quat,
            obj_vel,
            obj_angvel,
            cur_active,
            eligible_obj,
            cur_color,
            cur_frozen,
            cur_held,
            despawn_mask,
            spawn_mask,
        )
        return next_carry, None

    init_carry = (
        jnp.asarray(physics_state.obj_pos, dtype=jnp.float32),
        jnp.asarray(physics_state.obj_quat, dtype=jnp.float32),
        jnp.asarray(physics_state.obj_vel, dtype=jnp.float32),
        jnp.asarray(physics_state.obj_angvel, dtype=jnp.float32),
        obj_active_arr,
        obj_active_arr,  # eligible_obj: snapshots initial active objects
        obj_color_arr,
        obj_frozen_arr,
        held_idx,
        jnp.zeros((n_obj,), dtype=jnp.bool_),
        jnp.zeros((n_obj,), dtype=jnp.bool_),
    )

    final_carry, _ = jax.lax.scan(
        _rule_step, init_carry, jnp.arange(cfg.max_rules, dtype=jnp.int32)
    )
    (
        final_pos,
        final_quat,
        final_vel,
        final_angvel,
        final_active,
        _final_eligible,
        final_color,
        final_frozen,
        final_held,
        despawn_mask,
        spawn_mask,
    ) = final_carry

    new_physics_state = PhysicsState(
        player_pos=physics_state.player_pos,
        player_vel=physics_state.player_vel,
        obj_pos=final_pos,
        obj_quat=final_quat,
        obj_vel=final_vel,
        obj_angvel=final_angvel,
        backend_state=physics_state.backend_state,
    )
    return (
        new_physics_state,
        final_active,
        final_color,
        final_frozen,
        final_held,
        despawn_mask,
        spawn_mask,
    )


def apply_production_rules(
    rules: RuleSet,
    topology: WorldTopology,
    physics_state: PhysicsState,
    obj_shape: jax.Array,
    obj_color: jax.Array,
    obj_active: jax.Array,
    obj_frozen: jax.Array,
    held_obj_idx: jax.Array,
    player_yaw: jax.Array,
    player_pitch: jax.Array,
    cfg: EnvConfig = EnvConfig(),
    contact_dist_matrix: jax.Array | None = None,
    los_fn: Callable[..., jax.Array] | None = None,
) -> tuple[PhysicsState, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Execute up to ``cfg.max_rules`` priority production rules in one agent step.

    Note:
        ``obj_shape`` must match ``cfg.pool.slot_shapes()`` across all
        ``cfg.max_objects`` slots (including inactive slots) so that newly
        spawned objects are immediately visible to ``evaluate_predicate_matrix``.

    Returns:
        ``(physics_state, obj_active, obj_color, obj_frozen, held_obj_idx)``.
    """
    new_phys, new_active, new_color, new_frozen, new_held, _, _ = (
        apply_production_rules_with_masks(
            rules=rules,
            topology=topology,
            physics_state=physics_state,
            obj_shape=obj_shape,
            obj_color=obj_color,
            obj_active=obj_active,
            obj_frozen=obj_frozen,
            held_obj_idx=held_obj_idx,
            player_yaw=player_yaw,
            player_pitch=player_pitch,
            cfg=cfg,
            contact_dist_matrix=contact_dist_matrix,
            los_fn=los_fn,
        )
    )
    return new_phys, new_active, new_color, new_frozen, new_held


__all__ = [
    "apply_production_rules",
    "apply_production_rules_with_masks",
]
