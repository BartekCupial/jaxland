"""Rule observation encoding and 3 XLand 2.0 hiding mechanisms in pure JAX.

Produces ``(cfg.max_rules, 26) int32`` ``obs_rules_masked`` tensors matching
Table C.1 of XLand 2.0 (``arXiv:2301.07608``), supporting:
  - ``HIDING_NONE (0)``: unmasked rules
  - ``HIDING_FULL_RULE (1)``: full rule hidden (`SHAPE_HIDDEN_RULE`, `PRED_HIDDEN_RULE`)
  - ``HIDING_OBJECT (2)``: numbered hidden object types (`HIDDEN_OBJ_1..16`)
  - ``HIDING_PREDICATE (3)``: numbered hidden predicates (`HIDDEN_PRED_1..16`)
"""

from __future__ import annotations

from functools import partial
from typing import Sequence

import jax
import jax.numpy as jnp

from xland_jax.config import EnvConfig
from xland_jax.types import (
    COLOR_HIDDEN,
    PRED_HIDDEN_PRED_BASE,
    PRED_HIDDEN_RULE,
    PRED_SEE,
    PRED_TOUCHING,
    SHAPE_HIDDEN_OBJ_BASE,
    SHAPE_HIDDEN_RULE,
)

HIDING_NONE: int = 0
HIDING_FULL_RULE: int = 1
HIDING_OBJECT: int = 2
HIDING_PREDICATE: int = 3

_NUM_PHYS_TYPES: int = 12  # 4 physical shapes (1..4) x 3 physical colors (1..3)
_NUM_PRED_TYPES: int = 4   # PRED_TOUCHING(1) .. PRED_SEE(4)


def encode_rules_unmasked(
    rule_cond: jax.Array,
    rule_spawns: jax.Array,
    rule_active: jax.Array,
    cfg: EnvConfig = EnvConfig(),
) -> jax.Array:
    """Encode ``(max_rules, 26) int32`` unmasked Table C.1 production rule tensor."""
    if cfg.max_spawns_per_rule > 4:
        raise ValueError(
            f"Table C.1 supports at most 4 spawns per rule, got {cfg.max_spawns_per_rule}"
        )

    m = cfg.max_rules
    cond = jnp.asarray(rule_cond, dtype=jnp.int32).reshape((m, 6))
    spawns_raw = jnp.asarray(rule_spawns, dtype=jnp.int32).reshape(
        (m, cfg.max_spawns_per_rule, 2)
    )
    active = jnp.asarray(rule_active, dtype=jnp.bool_).reshape((m,))

    if cfg.max_spawns_per_rule < 4:
        pad = jnp.zeros((m, 4 - cfg.max_spawns_per_rule, 2), dtype=jnp.int32)
        spawns_4 = jnp.concatenate([spawns_raw, pad], axis=1)
    else:
        spawns_4 = spawns_raw

    spawns_flat = spawns_4.reshape((m, 8))
    trig_pad = jnp.zeros((m, 12), dtype=jnp.int32)
    full = jnp.concatenate([cond, trig_pad, spawns_flat], axis=1)
    return jnp.where(active[:, None], full, jnp.int32(0))


def _apply_type_token_map(obs: jax.Array, type_token_map: jax.Array) -> jax.Array:
    """Replace physical ``(shape, color)`` pairs in all 6 entity slots using ``type_token_map``."""
    entity_cols = ((2, 3), (4, 5), (18, 19), (20, 21), (22, 23), (24, 25))
    out = obs
    for s_col, c_col in entity_cols:
        s = out[:, s_col]
        c = out[:, c_col]
        is_phys = (s >= 1) & (s <= 4) & (c >= 1) & (c <= 3)
        tid = jnp.where(is_phys, (s - 1) * 3 + (c - 1), 0)
        k = jnp.where(is_phys, type_token_map[tid], 0)
        new_s = jnp.where(k > 0, jnp.int32(SHAPE_HIDDEN_OBJ_BASE) + k - 1, s)
        new_c = jnp.where(k > 0, jnp.int32(COLOR_HIDDEN), c)
        out = out.at[:, s_col].set(new_s).at[:, c_col].set(new_c)
    return out


def _apply_full_rule_mask(obs: jax.Array, full_mask: jax.Array) -> jax.Array:
    """Overwrite ``full_mask`` rows with full-rule hidden tokens."""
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
    return jnp.where(full_mask[:, None], hidden_row[None, :], obs)


def mask_rules_explicit(
    rule_cond: jax.Array,
    rule_spawns: jax.Array,
    rule_active: jax.Array,
    hidden_rule_mask: jax.Array | None = None,
    hidden_obj_pairs: jax.Array | Sequence[tuple[int, int]] | None = None,
    hidden_preds: jax.Array | Sequence[int] | None = None,
    cfg: EnvConfig = EnvConfig(),
    *,
    hidden_pred_rule_mask: jax.Array | None = None,
    pred_numbering: str = "per_type",
) -> jax.Array:
    """Deterministically apply explicit rule, object, and/or predicate hiding masks."""
    if pred_numbering not in ("per_type", "per_occurrence"):
        raise ValueError(
            f"pred_numbering must be 'per_type' or 'per_occurrence', got {pred_numbering!r}"
        )
    if pred_numbering == "per_occurrence" and cfg.max_rules > 16:
        raise ValueError(
            f"per_occurrence predicate numbering supports max_rules <= 16, got {cfg.max_rules}"
        )

    m = cfg.max_rules
    active = jnp.asarray(rule_active, dtype=jnp.bool_).reshape((m,))
    obs = encode_rules_unmasked(rule_cond, rule_spawns, active, cfg)

    # 1. Mechanism 2: hide object types (cols 2..3, 4..5, 18..25)
    if hidden_obj_pairs is not None:
        pairs = jnp.asarray(hidden_obj_pairs, dtype=jnp.int32).reshape((-1, 2))
        if pairs.shape[0] > 0:
            type_token_map = jnp.zeros((_NUM_PHYS_TYPES,), dtype=jnp.int32)
            next_k = jnp.int32(1)
            for i in range(pairs.shape[0]):
                s_i = pairs[i, 0]
                c_i = pairs[i, 1]
                is_phys = (s_i >= 1) & (s_i <= 4) & (c_i >= 1) & (c_i <= 3)
                tid = jnp.where(is_phys, (s_i - 1) * 3 + (c_i - 1), 0)
                not_assigned = type_token_map[tid] == 0
                do_assign = is_phys & not_assigned & (next_k <= 16)
                type_token_map = jnp.where(
                    do_assign, type_token_map.at[tid].set(next_k), type_token_map
                )
                next_k = jnp.where(do_assign, next_k + 1, next_k)
            obs = _apply_type_token_map(obs, type_token_map)

    # 2. Mechanism 3: hide predicates (col 1, clearing col 0 negation)
    explicit_pred_map = jnp.zeros((5,), dtype=jnp.int32)
    next_p = jnp.int32(1)
    if hidden_preds is not None:
        preds = jnp.asarray(hidden_preds, dtype=jnp.int32).reshape((-1,))
        for i in range(preds.shape[0]):
            p_i = preds[i]
            is_valid_p = (p_i >= PRED_TOUCHING) & (p_i <= PRED_SEE)
            pid = jnp.where(is_valid_p, p_i, 0)
            not_assigned = explicit_pred_map[pid] == 0
            do_assign = is_valid_p & not_assigned & (next_p <= 16)
            explicit_pred_map = jnp.where(
                do_assign, explicit_pred_map.at[pid].set(next_p), explicit_pred_map
            )
            next_p = jnp.where(do_assign, next_p + 1, next_p)

    pred_col = obs[:, 1]
    is_valid_row_pred = active & (pred_col >= PRED_TOUCHING) & (pred_col <= PRED_SEE)
    safe_pid = jnp.where(is_valid_row_pred, pred_col, 0)
    k_from_explicit = jnp.where(is_valid_row_pred, explicit_pred_map[safe_pid], 0)

    if hidden_pred_rule_mask is not None:
        pred_rule_mask = (
            jnp.asarray(hidden_pred_rule_mask, dtype=jnp.bool_).reshape((m,))
            & is_valid_row_pred
        )
        if pred_numbering == "per_occurrence":
            occ_mask = pred_rule_mask | (k_from_explicit > 0)
            k_assigned = jnp.where(
                occ_mask, jnp.cumsum(occ_mask.astype(jnp.int32)), 0
            )
        else:
            combined_pred_map = explicit_pred_map
            for p_val in range(PRED_TOUCHING, PRED_SEE + 1):
                appears_in_masked = jnp.any(pred_rule_mask & (pred_col == p_val))
                not_assigned = combined_pred_map[p_val] == 0
                do_assign = appears_in_masked & not_assigned & (next_p <= 16)
                combined_pred_map = jnp.where(
                    do_assign,
                    combined_pred_map.at[p_val].set(next_p),
                    combined_pred_map,
                )
                next_p = jnp.where(do_assign, next_p + 1, next_p)
            k_from_mask = jnp.where(pred_rule_mask, combined_pred_map[safe_pid], 0)
            k_assigned = jnp.where(k_from_explicit > 0, k_from_explicit, k_from_mask)
    else:
        k_assigned = k_from_explicit

    hide_pred_row = k_assigned > 0
    new_pred_col = jnp.where(
        hide_pred_row, jnp.int32(PRED_HIDDEN_PRED_BASE) + k_assigned - 1, pred_col
    )
    new_neg_col = jnp.where(hide_pred_row, jnp.int32(0), obs[:, 0])
    obs = obs.at[:, 0].set(new_neg_col).at[:, 1].set(new_pred_col)

    # 3. Mechanism 1: hide full rules (overrides partial masks on flagged rows)
    if hidden_rule_mask is not None:
        full_mask = (
            jnp.asarray(hidden_rule_mask, dtype=jnp.bool_).reshape((m,)) & active
        )
        obs = _apply_full_rule_mask(obs, full_mask)

    return jnp.where(active[:, None], obs, jnp.int32(0))


@partial(
    jax.jit,
    static_argnames=("cfg", "include_visible_in_sampling", "pred_numbering"),
)
def apply_rule_hiding(
    rule_cond: jax.Array,
    rule_spawns: jax.Array,
    rule_active: jax.Array,
    rng: jax.Array,
    cfg: EnvConfig = EnvConfig(),
    *,
    mode: int | jax.Array | None = None,
    include_visible_in_sampling: bool = True,
    hide_prob: float = 0.5,
    pred_numbering: str = "per_type",
) -> jax.Array:
    """Uniformly sample and apply one of the XLand 2.0 rule-hiding mechanisms."""
    if pred_numbering not in ("per_type", "per_occurrence"):
        raise ValueError(
            f"pred_numbering must be 'per_type' or 'per_occurrence', got {pred_numbering!r}"
        )
    if pred_numbering == "per_occurrence" and cfg.max_rules > 16:
        raise ValueError(
            f"per_occurrence predicate numbering supports max_rules <= 16, got {cfg.max_rules}"
        )

    m = cfg.max_rules
    active = jnp.asarray(rule_active, dtype=jnp.bool_).reshape((m,))
    unmasked = encode_rules_unmasked(rule_cond, rule_spawns, active, cfg)

    k_mode, k_full, k_obj, k_pred = jax.random.split(rng, 4)

    if mode is None:
        minval = 0 if include_visible_in_sampling else 1
        chosen_mode = jax.random.randint(
            k_mode, shape=(), minval=minval, maxval=4, dtype=jnp.int32
        )
    else:
        chosen_mode = jnp.clip(jnp.asarray(mode, dtype=jnp.int32).reshape(()), 0, 3)

    def _force_one_if_empty(
        key: jax.Array, present: jax.Array, selected: jax.Array
    ) -> jax.Array:
        n_items = present.shape[0]
        scores = jnp.where(present, jax.random.uniform(key, (n_items,)), -1.0)
        forced = jnp.arange(n_items, dtype=jnp.int32) == jnp.argmax(scores)
        return jnp.where(jnp.any(present) & (~jnp.any(selected)), forced, selected)

    def _branch_none(_: None) -> jax.Array:
        return unmasked

    def _branch_full(_: None) -> jax.Array:
        k_u, k_pick = jax.random.split(k_full)
        selected = active & (jax.random.uniform(k_u, (m,)) < hide_prob)
        selected = _force_one_if_empty(k_pick, active, selected)
        obs = _apply_full_rule_mask(unmasked, selected)
        return jnp.where(active[:, None], obs, jnp.int32(0))

    def _branch_object(_: None) -> jax.Array:
        entity_cols = ((2, 3), (4, 5), (18, 19), (20, 21), (22, 23), (24, 25))
        present_types = jnp.zeros((_NUM_PHYS_TYPES,), dtype=jnp.bool_)
        for tid in range(_NUM_PHYS_TYPES):
            s_t = (tid // 3) + 1
            c_t = (tid % 3) + 1
            found = jnp.bool_(False)
            for s_col, c_col in entity_cols:
                found = found | jnp.any(
                    active & (unmasked[:, s_col] == s_t) & (unmasked[:, c_col] == c_t)
                )
            present_types = present_types.at[tid].set(found)

        k_u, k_pick, k_perm = jax.random.split(k_obj, 3)
        selected = present_types & (
            jax.random.uniform(k_u, (_NUM_PHYS_TYPES,)) < hide_prob
        )
        selected = _force_one_if_empty(k_pick, present_types, selected)

        perm = jax.random.permutation(k_perm, _NUM_PHYS_TYPES)
        sel_perm = selected[perm]
        ranks_perm = jnp.where(sel_perm, jnp.cumsum(sel_perm.astype(jnp.int32)), 0)
        type_token_map = jnp.zeros((_NUM_PHYS_TYPES,), dtype=jnp.int32).at[perm].set(
            ranks_perm
        )

        obs = _apply_type_token_map(unmasked, type_token_map)
        return jnp.where(active[:, None], obs, jnp.int32(0))

    def _branch_predicate(_: None) -> jax.Array:
        pred_col = unmasked[:, 1]
        is_valid_row = active & (pred_col >= PRED_TOUCHING) & (pred_col <= PRED_SEE)
        k_u, k_pick, k_perm = jax.random.split(k_pred, 3)

        if pred_numbering == "per_occurrence":
            selected = is_valid_row & (jax.random.uniform(k_u, (m,)) < hide_prob)
            selected = _force_one_if_empty(k_pick, is_valid_row, selected)
            perm = jax.random.permutation(k_perm, m)
            sel_perm = selected[perm]
            ranks_perm = jnp.where(sel_perm, jnp.cumsum(sel_perm.astype(jnp.int32)), 0)
            k_assigned = jnp.zeros((m,), dtype=jnp.int32).at[perm].set(ranks_perm)
        else:
            present_preds = jnp.array(
                [
                    jnp.any(is_valid_row & (pred_col == p))
                    for p in range(PRED_TOUCHING, PRED_SEE + 1)
                ],
                dtype=jnp.bool_,
            )
            selected = present_preds & (
                jax.random.uniform(k_u, (_NUM_PRED_TYPES,)) < hide_prob
            )
            selected = _force_one_if_empty(k_pick, present_preds, selected)
            perm = jax.random.permutation(k_perm, _NUM_PRED_TYPES)
            sel_perm = selected[perm]
            ranks_perm = jnp.where(sel_perm, jnp.cumsum(sel_perm.astype(jnp.int32)), 0)
            pred_map_4 = jnp.zeros((_NUM_PRED_TYPES,), dtype=jnp.int32).at[perm].set(
                ranks_perm
            )
            pred_map = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), pred_map_4])
            safe_pid = jnp.where(is_valid_row, pred_col, 0)
            k_assigned = jnp.where(is_valid_row, pred_map[safe_pid], 0)

        hide_row = k_assigned > 0
        new_pred_col = jnp.where(
            hide_row, jnp.int32(PRED_HIDDEN_PRED_BASE) + k_assigned - 1, pred_col
        )
        new_neg_col = jnp.where(hide_row, jnp.int32(0), unmasked[:, 0])
        obs = unmasked.at[:, 0].set(new_neg_col).at[:, 1].set(new_pred_col)
        return jnp.where(active[:, None], obs, jnp.int32(0))

    return jax.lax.switch(
        chosen_mode,
        (_branch_none, _branch_full, _branch_object, _branch_predicate),
        None,
    )


__all__ = [
    "HIDING_FULL_RULE",
    "HIDING_NONE",
    "HIDING_OBJECT",
    "HIDING_PREDICATE",
    "apply_rule_hiding",
    "encode_rules_unmasked",
    "mask_rules_explicit",
]
