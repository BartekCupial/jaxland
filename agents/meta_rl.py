"""Pure-JAX Multi-Trial Meta-RL (RL^2) training & zero-shot held-out eval for XLand 2.0.

Implements XLand-MiniGrid (arXiv:2312.12044) / AdA (arXiv:2301.07608) style in-context
meta-reinforcement learning over multi-trial lifetimes in full 3D WFC worlds:
  - Within a K-trial lifetime (`episode_done == False` at trial boundary): calls
    `env.reset_trial`, preserves RNN hidden state `h`, and keeps GAE bootstrap flowing
    across trials so exploration in Trial 1 is credited by exploitation in Trials 2..K.
  - At lifetime end (`episode_done == True`): samples a brand-new heterogeneous 3D WFC
    task from the training pool (`split="train"`), resets `h = 0`, and cuts GAE bootstrap.
  - Periodically evaluates zero-shot on strictly disjoint `split="eval"` 3D WFC worlds
    and records per-trial returns (Trial 1, Trial 2, ..., Trial K) + multi-trial GIFs.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import time
from typing import Any

from flax.serialization import from_bytes, to_bytes
from flax.training.train_state import TrainState
import imageio.v2 as imageio
import jax
import jax.numpy as jnp
import numpy as np
import optax
from PIL import Image, ImageDraw, ImageFont

from agents.networks import ActorCriticRNN, MemoryCarry, ScannedRNN, symexp, symlog
from agents.wrappers import make_fast_env_config
from xland_jax.config import EnvConfig
from xland_jax.env import XLandEnv
from xland_jax.rules import encode_rules_unmasked
from xland_jax.tasks import generate_task
from xland_jax.types import (
    COLOR_BLACK,
    COLOR_HIDDEN,
    COLOR_NONE,
    COLOR_PURPLE,
    COLOR_YELLOW,
    PRED_HIDDEN_RULE,
    PRED_HOLD,
    PRED_NEAR,
    PRED_TOUCHING,
    SHAPE_CUBE,
    SHAPE_HIDDEN_RULE,
    SHAPE_NONE,
    SHAPE_PLAYER,
    SHAPE_PYRAMID,
    SHAPE_SPHERE,
    SHAPE_WALL,
    EnvState,
    Observation,
    RuleSet,
    TaskSpec,
)
from xland_jax.worldgen import compute_reachability, generate_topology, world_pos_to_cell
from xland_jax.worldgen.greedy_mesh import INACTIVE_Z_SENTINEL

# 9 grab-friendly (shape, color) physical types: Cube, Sphere, Pyramid x {Black, Purple, Yellow}
_CANDIDATE_TYPES = np.array(
    [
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


def _register_pytree_dataclass(cls):
    cls = dataclasses.dataclass(frozen=True)(cls)
    data_fields = [f.name for f in dataclasses.fields(cls)]
    return jax.tree_util.register_dataclass(cls, data_fields=data_fields, meta_fields=[])


# =============================================================================
# Procedural Multi-Trial Meta-RL Task Generators (Pure-JAX, JIT + vmap)
# =============================================================================
def generate_meta_r1_task(
    rng: jax.Array,
    *,
    split: str = "train",
    cfg: EnvConfig | None = None,
    num_trials: int = 4,
    trial_steps: int = 100,
    num_candidates: int = 4,
    max_spawn_dist_tiles: int = 4,
    add_wrong_traps: bool = False,
) -> TaskSpec:
    """Generate a 3D WFC Hidden-Rule Discovery Meta-RL task (`Meta-R1`).

    - Samples a fresh 11x11 3D WFC topology (`split="train"` vs strictly disjoint `"eval"`).
    - Spawns `num_candidates` distinct `(shape, color)` objects on reachable cells near the
      player (distance 1..`max_spawn_dist_tiles` tiles, with graceful fallback to all reachable cells).
    - Picks 1 secret candidate as `SecretKey` and a 5th distinct type as `Target` (not initially
      present). Adds 1 **fully hidden** production rule: `hold(Player, SecretKey) -> [Target]`.
    - Goal: `hold(Player, Target)` (0% pre-solved at t=0; unsolvable in Trial 1 without
      exploring candidates, immediately exploitable in Trials 2..K with cross-trial memory!).
    """
    env_cfg = cfg if cfg is not None else make_fast_env_config(shadows=False)
    k_topo, k_types, k_cells, k_jit = jax.random.split(rng, 4)

    topo = generate_topology(k_topo, split=split, cfg=env_cfg)
    grid_h, grid_w = env_cfg.grid_size
    n_cells = grid_h * grid_w
    tile_sz = jnp.float32(env_cfg.tile_size)
    h_step = jnp.float32(env_cfg.height_step)

    # Reachable cells from spawn
    spawn_rc = world_pos_to_cell(topo.spawn_pos, cfg=env_cfg)
    reach = compute_reachability(topo, spawn_rc, cfg=env_cfg)  # (H, W) bool

    rr, cc = jnp.meshgrid(
        jnp.arange(grid_h, dtype=jnp.int32),
        jnp.arange(grid_w, dtype=jnp.int32),
        indexing="ij",
    )
    manhattan = jnp.abs(rr - spawn_rc[0]) + jnp.abs(cc - spawn_rc[1])
    not_spawn = manhattan >= jnp.int32(1)
    near_ok = reach & not_spawn & (manhattan <= jnp.int32(max_spawn_dist_tiles))
    far_ok = reach & not_spawn

    # Score every cell with uniform random noise + strong preference for reachable near cells
    noise = jax.random.uniform(k_cells, (grid_h, grid_w), dtype=jnp.float32)
    cell_score = (
        noise
        + jnp.where(near_ok, jnp.float32(20.0), jnp.float32(0.0))
        + jnp.where(far_ok, jnp.float32(10.0), jnp.float32(0.0))
    ).reshape((n_cells,))
    top_cells = jnp.argsort(-cell_score)[:num_candidates]
    sel_r = top_cells // grid_w
    sel_c = top_cells % grid_w

    # Sample (num_candidates + 1) distinct (shape, color) pairs: first K are candidates, last is Target
    perm = jax.random.permutation(k_types, _CANDIDATE_TYPES.shape[0])
    cand_tbl = jnp.asarray(_CANDIDATE_TYPES, dtype=jnp.int32)
    picked_types = cand_tbl[perm[: num_candidates + 1]]  # (K+1, 2)
    cand_shapes = picked_types[:num_candidates, 0]
    cand_colors = picked_types[:num_candidates, 1]
    secret_shape = cand_shapes[0]
    secret_color = cand_colors[0]
    target_shape = picked_types[num_candidates, 0]
    target_color = picked_types[num_candidates, 1]

    # Allocate each candidate into its shape's dedicated pool slice
    cube_start = int(env_cfg.pool.cube_slice.start)
    sph_start = int(env_cfg.pool.sphere_slice.start)
    pyr_start = int(env_cfg.pool.pyramid_slice.start)

    init_pos = jnp.broadcast_to(
        jnp.array([0.0, 0.0, INACTIVE_Z_SENTINEL], dtype=jnp.float32),
        (env_cfg.max_objects, 3),
    )
    init_shape = jnp.zeros((env_cfg.max_objects,), dtype=jnp.int32)
    init_color = jnp.zeros((env_cfg.max_objects,), dtype=jnp.int32)
    init_active = jnp.zeros((env_cfg.max_objects,), dtype=jnp.bool_)
    init_frozen = jnp.zeros((env_cfg.max_objects,), dtype=jnp.bool_)

    # Pre-assign default pool shapes (matching pool slice layout)
    p = env_cfg.pool
    init_shape = (
        init_shape.at[p.cube_slice].set(SHAPE_CUBE)
        .at[p.sphere_slice].set(SHAPE_SPHERE)
        .at[p.pyramid_slice].set(SHAPE_PYRAMID)
        .at[p.wall_slice].set(SHAPE_WALL)
    )

    jitter_xy = jax.random.uniform(
        k_jit, (num_candidates, 2), minval=-0.22, maxval=0.22, dtype=jnp.float32
    )

    # Sequential slot placement (avoids pool index collision when 2+ candidates share a shape)
    def _place_one(i, carry):
        pos_a, col_a, act_a, c_cnt, s_cnt, p_cnt = carry
        sh = cand_shapes[i]
        co = cand_colors[i]
        is_c = sh == SHAPE_CUBE
        is_s = sh == SHAPE_SPHERE
        slot = jnp.where(is_c, cube_start + c_cnt, jnp.where(is_s, sph_start + s_cnt, pyr_start + p_cnt))
        r_i = sel_r[i]
        c_i = sel_c[i]
        h_i = topo.grid_heights[r_i, c_i].astype(jnp.float32) * h_step
        x_i = (c_i.astype(jnp.float32) + jnp.float32(0.5)) * tile_sz + jitter_xy[i, 0]
        y_i = (r_i.astype(jnp.float32) + jnp.float32(0.5)) * tile_sz + jitter_xy[i, 1]
        z_i = h_i + jnp.float32(0.32)
        pos_a = pos_a.at[slot].set(jnp.array([x_i, y_i, z_i], dtype=jnp.float32))
        col_a = col_a.at[slot].set(co)
        act_a = act_a.at[slot].set(True)
        return (
            pos_a,
            col_a,
            act_a,
            c_cnt + is_c.astype(jnp.int32),
            s_cnt + is_s.astype(jnp.int32),
            p_cnt + ((~is_c) & (~is_s)).astype(jnp.int32),
        )

    init_pos, init_color, init_active, _, _, _ = jax.lax.fori_loop(
        0,
        num_candidates,
        _place_one,
        (init_pos, init_color, init_active, jnp.int32(0), jnp.int32(0), jnp.int32(0)),
    )

    # Rules: rule 0 = hold(Player, SecretKey) -> [Target], FULLY HIDDEN in obs_rules_masked!
    m = env_cfg.max_rules
    s_cap = env_cfg.max_spawns_per_rule
    goal = jnp.array(
        [0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, target_shape, target_color],
        dtype=jnp.int32,
    )
    rule_cond = jnp.zeros((m, 6), dtype=jnp.int32).at[0].set(
        jnp.array([0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, secret_shape, secret_color], dtype=jnp.int32)
    )
    rule_spawns = jnp.zeros((m, s_cap, 2), dtype=jnp.int32)
    rule_spawns = rule_spawns.at[0, 0, 0].set(target_shape).at[0, 0, 1].set(target_color)
    rule_active = jnp.zeros((m,), dtype=jnp.bool_).at[0].set(True)
    rule_consume_frozen = jnp.zeros((m,), dtype=jnp.bool_)

    # Fully mask rule 0 (and optional wrong-candidate dead-end trap rules 1..K-1) matching hiding.py
    obs_rules_masked = jnp.zeros((m, 26), dtype=jnp.int32)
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
    obs_rules_masked = obs_rules_masked.at[0].set(hidden_row)

    if add_wrong_traps:
        # Rules 1..(num_candidates-1): hold(Player, Wrong_i) -> DESTROY [] (all hidden!)
        for w_i in range(1, num_candidates):
            rule_cond = rule_cond.at[w_i].set(
                jnp.array([0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, cand_shapes[w_i], cand_colors[w_i]], dtype=jnp.int32)
            )
            rule_active = rule_active.at[w_i].set(True)
            obs_rules_masked = obs_rules_masked.at[w_i].set(hidden_row)

    rules = RuleSet(
        goal=goal,
        rule_cond=rule_cond,
        rule_spawns=rule_spawns,
        rule_active=rule_active,
        rule_consume_frozen=rule_consume_frozen,
        obs_rules_masked=obs_rules_masked,
    )
    return TaskSpec(
        topology=topo,
        rules=rules,
        init_obj_pos=init_pos,
        init_obj_shape=init_shape,
        init_obj_color=init_color,
        init_obj_frozen=init_frozen,
        init_obj_active=init_active,
        trial_steps=jnp.int32(trial_steps),
        num_trials=jnp.int32(num_trials),
    )


def _find_de_player_hazards_np(pool: TaskSpec) -> np.ndarray:
    """Return bool (N,) mask of non-restraint tasks with player-proximity dead-end hazards.

    A DE Player Hazard occurs on a positive-goal task (`goal[0] == 0`) that is NOT a fragile-goal
    restraint task (i.e., goal objects do not already start adjacent with 0 constructive rules),
    when a non-chain annihilating rule (`0` spawns) triggers on `near(player, X)` or
    `touching(player, X)` for any object type `X` required by the goal or its constructive chain.
    """
    goals = np.asarray(pool.rules.goal, dtype=np.int32)
    r_cond = np.asarray(pool.rules.rule_cond, dtype=np.int32)
    r_spawns = np.asarray(pool.rules.rule_spawns, dtype=np.int32)
    r_active = np.asarray(pool.rules.rule_active, dtype=bool)
    obj_pos = np.asarray(pool.init_obj_pos, dtype=np.float32)
    obj_shp = np.asarray(pool.init_obj_shape, dtype=np.int32)
    obj_col = np.asarray(pool.init_obj_color, dtype=np.int32)
    obj_act = np.asarray(pool.init_obj_active, dtype=bool)
    n = int(goals.shape[0])
    hazards = np.zeros((n,), dtype=bool)

    for i in range(n):
        g_neg, g_pred, gs1, gc1, gs2, gc2 = [int(x) for x in goals[i]]
        if g_neg != 0:
            continue
        act_rules = np.flatnonzero(r_active[i])
        if len(act_rules) == 0:
            continue

        # Identify constructive rules & backward closure of required (shape, color) types
        required: set[tuple[int, int]] = set()
        if gs1 not in (SHAPE_NONE, SHAPE_PLAYER):
            required.add((gs1, gc1))
        if gs2 not in (SHAPE_NONE, SHAPE_PLAYER):
            required.add((gs2, gc2))

        cons_rules = [
            int(ri) for ri in act_rules if np.any(r_spawns[i, ri, :, 0] != SHAPE_NONE)
        ]

        # Preserve fragile-goal restraint tasks (e.g. near(A, B) with A & B starting <=1.6m apart & 0 constructive rules)
        if g_pred == PRED_NEAR and gs1 != SHAPE_PLAYER and len(cons_rules) == 0:
            idx_a = np.flatnonzero(obj_act[i] & (obj_shp[i] == gs1) & (obj_col[i] == gc1))
            idx_b = np.flatnonzero(obj_act[i] & (obj_shp[i] == gs2) & (obj_col[i] == gc2))
            if len(idx_a) > 0 and len(idx_b) > 0:
                dists = np.linalg.norm(
                    obj_pos[i, idx_a, None, :2] - obj_pos[i, None, idx_b, :2], axis=-1
                )
                if float(np.min(dists)) <= 1.65:
                    continue

        chain_rules: set[int] = set()
        changed = True
        while changed:
            changed = False
            for ri in cons_rules:
                if ri in chain_rules:
                    continue
                sp_set = {
                    (int(r_spawns[i, ri, k, 0]), int(r_spawns[i, ri, k, 1]))
                    for k in range(r_spawns.shape[2])
                    if int(r_spawns[i, ri, k, 0]) != SHAPE_NONE
                }
                if sp_set & required:
                    chain_rules.add(ri)
                    rc = r_cond[i, ri]
                    for si, ci in ((2, 3), (4, 5)):
                        if int(rc[si]) not in (SHAPE_NONE, SHAPE_PLAYER):
                            required.add((int(rc[si]), int(rc[ci])))
                    changed = True

        for ri in act_rules:
            ri_int = int(ri)
            if ri_int in chain_rules:
                continue
            if np.any(r_spawns[i, ri_int, :, 0] != SHAPE_NONE):
                continue
            rc = r_cond[i, ri_int]
            if int(rc[2]) == SHAPE_PLAYER and int(rc[1]) in (PRED_NEAR, PRED_TOUCHING):
                if (int(rc[4]), int(rc[5])) in required:
                    hazards[i] = True
                    break
    return hazards


_VGEN_CACHE: dict[tuple[Any, ...], Any] = {}


def _slice_carry_mb(init_h, perm: jax.Array, num_minibatches: int, mb_sz: int):
    """Permute & split initial GRU hidden state or ``MemoryCarry`` into minibatches."""
    if not isinstance(init_h, MemoryCarry):
        return jnp.take(init_h, perm, axis=0).reshape((num_minibatches, mb_sz, init_h.shape[-1]))

    def _split_b0(arr: jax.Array) -> jax.Array:
        p = jnp.take(arr, perm, axis=0)
        return p.reshape((num_minibatches, mb_sz) + arr.shape[1:])

    def _split_b1(arr: jax.Array) -> jax.Array:
        # (L, B, ...) -> (M_mb, L, mb_sz, ...)
        p = jnp.take(arr, perm, axis=1)
        p = p.reshape((arr.shape[0], num_minibatches, mb_sz) + arr.shape[2:])
        return jnp.swapaxes(p, 0, 1)

    return MemoryCarry(
        rnn_h=_split_b0(init_h.rnn_h),
        k_cache=_split_b1(init_h.k_cache),
        v_cache=_split_b1(init_h.v_cache),
        ep_id_cache=_split_b0(init_h.ep_id_cache),
        step_cache=_split_b0(init_h.step_cache),
        valid_cache=_split_b0(init_h.valid_cache),
        cur_ep_id=_split_b0(init_h.cur_ep_id),
        cur_step=_split_b0(init_h.cur_step),
        write_ptr=jnp.broadcast_to(init_h.write_ptr, (num_minibatches,)),
    )


def generate_task_pool(
    rng: jax.Array,
    pool_size: int,
    *,
    meta_suite: str = "meta_r1",
    split: str = "train",
    cfg: EnvConfig | None = None,
    num_trials: int = 4,
    num_trials_min: int = 0,
    num_trials_max: int = 0,
    trial_steps: int = 100,
    num_candidates: int = 4,
    max_spawn_dist_tiles: int = 4,
    min_chain_len: int = 0,
    max_chain_len: int = 4,
    branch_prob: float = 0.50,
    hiding_mode: str = "uniform",
    max_distractors: int = 10,
    max_dead_ends: int = 4,
    allow_wall_goals: bool = True,
    goal_profile: str = "legacy",
    spawn_spread_mode: str = "full",
    restraint_prob: float = 0.0,
    obj_obj_rule_prob: float = -1.0,
    allow_wall_craft: bool = True,
    push_only_prob: float = 0.0,
    allow_frozen: bool = True,
    trial_steps_min: int = 0,
    trial_steps_max: int = 0,
    filter_de_hazards: bool = False,
) -> TaskSpec:
    """Pre-generate a GPU-resident pool of `pool_size` heterogeneous 3D WFC Meta-RL tasks."""
    env_cfg = cfg if cfg is not None else make_fast_env_config(shadows=False)
    if meta_suite.startswith("probe:"):
        from xland_jax.tasks.probes import get_probe_task

        probe_name = meta_suite.split(":", 1)[1]
        base_task = get_probe_task(probe_name, cfg=env_cfg)
        ts_val = jnp.int32(trial_steps) if trial_steps > 0 else base_task.trial_steps
        base_task = base_task.replace(
            num_trials=jnp.int32(num_trials),
            trial_steps=ts_val,
        )
        return jax.tree_util.tree_map(
            lambda x: jnp.broadcast_to(x[None, ...], (pool_size,) + x.shape).copy(),
            base_task,
        )
    use_var_steps = (trial_steps_min > 0) and (trial_steps_max >= trial_steps_min)
    var_n_bins = ((trial_steps_max - trial_steps_min) // 25) + 1 if use_var_steps else 1
    use_var_trials = (num_trials_min > 0) and (num_trials_max >= num_trials_min)

    def _gen_one(k: jax.Array) -> TaskSpec:
        if meta_suite in ("meta_r1", "meta_bandit"):
            k_task, k_nt = jax.random.split(k)
            t = generate_meta_r1_task(
                k_task,
                split=split,
                cfg=env_cfg,
                num_trials=num_trials,
                trial_steps=trial_steps,
                num_candidates=num_candidates,
                max_spawn_dist_tiles=max_spawn_dist_tiles,
                add_wrong_traps=(meta_suite == "meta_bandit"),
            )
            if use_var_trials:
                nt_val = jax.random.randint(
                    k_nt, (), int(num_trials_min), int(num_trials_max) + 1, dtype=jnp.int32
                )
                t = t.replace(num_trials=nt_val)
            return t
        elif meta_suite == "procedural_full":
            k_task, k_ts, k_nt = jax.random.split(k, 3)
            t = generate_task(
                k_task,
                split=split,
                cfg=env_cfg,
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
            if use_var_steps:
                ts_val = jnp.int32(trial_steps_min) + jnp.int32(25) * jax.random.randint(
                    k_ts, (), 0, var_n_bins, dtype=jnp.int32
                )
            else:
                ts_val = jnp.int32(trial_steps)
            if use_var_trials:
                nt_val = jax.random.randint(
                    k_nt, (), int(num_trials_min), int(num_trials_max) + 1, dtype=jnp.int32
                )
            else:
                nt_val = jnp.int32(num_trials)
            return t.replace(
                num_trials=nt_val,
                trial_steps=ts_val,
            )
        else:
            raise ValueError(f"Unknown meta_suite: {meta_suite}")

    cache_key = (
        meta_suite, split, env_cfg, num_trials, num_trials_min, num_trials_max,
        trial_steps, trial_steps_min, trial_steps_max,
        num_candidates, max_spawn_dist_tiles, min_chain_len, max_chain_len, float(branch_prob),
        hiding_mode, max_distractors, max_dead_ends, allow_wall_goals, goal_profile,
        spawn_spread_mode, float(restraint_prob), float(obj_obj_rule_prob), allow_wall_craft,
        float(push_only_prob), allow_frozen,
    )
    v_gen = _VGEN_CACHE.get(cache_key)
    if v_gen is None:
        v_gen = jax.jit(jax.vmap(_gen_one))
        _VGEN_CACHE[cache_key] = v_gen
    chunk = min(pool_size, 256)

    if not (filter_de_hazards and meta_suite == "procedural_full"):
        keys = jax.random.split(rng, pool_size)
        parts = []
        for start in range(0, pool_size, chunk):
            end = min(start + chunk, pool_size)
            parts.append(v_gen(keys[start:end]))
        pool = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *parts)
        jax.block_until_ready(pool)
        return pool

    # Static offline Env-QD filter: reject non-restraint DE Player Hazard tasks before training
    kept_parts = []
    kept_total = 0
    sampled_total = 0
    haz_rejected = 0
    cur_rng = rng
    while kept_total < pool_size:
        cur_rng, k_batch = jax.random.split(cur_rng)
        batch = v_gen(jax.random.split(k_batch, chunk))
        haz = _find_de_player_hazards_np(batch)
        keep_idx = np.flatnonzero(~haz)
        sampled_total += chunk
        haz_rejected += int(np.sum(haz))
        if len(keep_idx) > 0:
            need = pool_size - kept_total
            sel = jnp.asarray(keep_idx[:need], dtype=jnp.int32)
            kept_parts.append(jax.tree_util.tree_map(lambda x: x[sel], batch))
            kept_total += int(sel.shape[0])
    pool = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *kept_parts)
    jax.block_until_ready(pool)
    print(
        f"[Meta-RL] Static Env-QD DE-Hazard filter ({split}): kept {kept_total} from {sampled_total} generated "
        f"(DE player hazards detected={haz_rejected}/{sampled_total}, {100.0 * haz_rejected / max(sampled_total, 1):.1f}%)",
        flush=True,
    )
    return pool


# =============================================================================
# Multi-Trial RL^2 Wrapper (Preserves RNN state & GAE across trials!)
# =============================================================================
@_register_pytree_dataclass
class MetaWrapperState:
    env_state: EnvState
    cur_trial_return: jax.Array        # () float32
    trial_returns: jax.Array           # (K,) float32 — per-trial return history in current lifetime
    returned_trial_returns: jax.Array  # (K,) float32 — completed lifetime per-trial returns
    lifetime_return: jax.Array         # () float32
    returned_lifetime_return: jax.Array  # () float32
    ep_nan_flag: jax.Array             # () bool
    ep_oob_flag: jax.Array             # () bool


class MetaRLXLandWrapper:
    """Vectorized multi-trial RL^2 wrapper sampling tasks from a heterogeneous WFC pool."""

    def __init__(
        self,
        task_pool: TaskSpec,
        *,
        cfg: EnvConfig,
        num_trials: int = 4,
        backend: str = "jax",
        reset_rnn_on_trial: bool = False,
        terminate_trial_on_deadend: bool = False,
    ) -> None:
        self.cfg = cfg
        self.env = XLandEnv(cfg=cfg, backend=backend)
        self.task_pool = task_pool
        self.pool_size = int(task_pool.trial_steps.shape[0])
        self.num_trials = int(num_trials)
        self.reset_rnn_on_trial = bool(reset_rnn_on_trial)
        self.terminate_trial_on_deadend = bool(terminate_trial_on_deadend)
        self.action_dims = tuple(cfg.action_dims)

    def _index_task(self, idx: jax.Array, pool: TaskSpec | None = None) -> TaskSpec:
        src = self.task_pool if pool is None else pool
        return jax.tree_util.tree_map(lambda x: x[idx], src)

    def reset_single(
        self, rng: jax.Array, task_pool: TaskSpec | None = None
    ) -> tuple[MetaWrapperState, Observation]:
        k_idx, k_env = jax.random.split(rng)
        pool_sz = self.pool_size if task_pool is None else int(task_pool.trial_steps.shape[0])
        idx = jax.random.randint(k_idx, (), 0, pool_sz, dtype=jnp.int32)
        task = self._index_task(idx, pool=task_pool)
        es, obs = self.env.reset_episode(k_env, task=task)
        ws = MetaWrapperState(
            env_state=es,
            cur_trial_return=jnp.float32(0.0),
            trial_returns=jnp.zeros((self.num_trials,), dtype=jnp.float32),
            returned_trial_returns=jnp.zeros((self.num_trials,), dtype=jnp.float32),
            lifetime_return=jnp.float32(0.0),
            returned_lifetime_return=jnp.float32(0.0),
            ep_nan_flag=jnp.bool_(False),
            ep_oob_flag=jnp.bool_(False),
        )
        return ws, obs

    def reset_vec(
        self, rngs: jax.Array, task_pool: TaskSpec | None = None
    ) -> tuple[MetaWrapperState, Observation]:
        return jax.vmap(lambda r: self.reset_single(r, task_pool=task_pool))(rngs)

    def reset_exact_tasks(self, tasks: TaskSpec, rngs: jax.Array) -> tuple[MetaWrapperState, Observation]:
        """Reset a batch directly onto an explicit batch of `tasks` (for deterministic eval)."""
        def _one(t, k):
            es, obs = self.env.reset_episode(k, task=t)
            ws = MetaWrapperState(
                env_state=es,
                cur_trial_return=jnp.float32(0.0),
                trial_returns=jnp.zeros((self.num_trials,), dtype=jnp.float32),
                returned_trial_returns=jnp.zeros((self.num_trials,), dtype=jnp.float32),
                lifetime_return=jnp.float32(0.0),
                returned_lifetime_return=jnp.float32(0.0),
                ep_nan_flag=jnp.bool_(False),
                ep_oob_flag=jnp.bool_(False),
            )
            return ws, obs
        return jax.vmap(_one)(tasks, rngs)

    def _step_raw(self, ws: MetaWrapperState, action: jax.Array):
        prev_active_cnt = jnp.sum(ws.env_state.obj_active.astype(jnp.int32))
        es_next, reward, trial_done, raw_info = self.env.step_state(ws.env_state, action)
        t_done = jnp.asarray(trial_done, dtype=jnp.bool_)
        ep_done = jnp.asarray(raw_info["episode_done"], dtype=jnp.bool_)
        if self.terminate_trial_on_deadend:
            # In meta_bandit: rule 0 consumes 1 & spawns 1 (count unchanged); trap rules 1..K-1
            # consume 1 & spawn 0 (count drops by 1). Triggering a trap immediately ends the trial!
            next_active_cnt = jnp.sum(es_next.obj_active.astype(jnp.int32))
            deadend_hit = jnp.asarray(raw_info["rule_fired"], dtype=jnp.bool_) & (next_active_cnt < prev_active_cnt)
            t_done = t_done | deadend_hit
            ep_done = ep_done | (
                deadend_hit
                & (ws.env_state.trial_idx + jnp.int32(1) >= ws.env_state.task.num_trials)
            )
        cur_t_idx = jnp.clip(ws.env_state.trial_idx, 0, self.num_trials - 1)
        ret_t_mask = jnp.arange(self.num_trials, dtype=jnp.int32) < ws.env_state.task.num_trials

        new_cur_ret = ws.cur_trial_return + jnp.asarray(reward, dtype=jnp.float32)
        new_life_ret = ws.lifetime_return + jnp.asarray(reward, dtype=jnp.float32)
        updated_t_rets = jnp.where(
            t_done,
            ws.trial_returns.at[cur_t_idx].set(new_cur_ret),
            ws.trial_returns,
        )
        ret_t_rets = jnp.where(ep_done, updated_t_rets, ws.returned_trial_returns)
        ret_life = jnp.where(ep_done, new_life_ret, ws.returned_lifetime_return)

        ps = es_next.physics_state
        nan_now = ~(jnp.all(jnp.isfinite(ps.player_pos)) & jnp.all(jnp.isfinite(ps.obj_pos)) & jnp.isfinite(reward))
        gh, gw = self.cfg.grid_size
        oob_now = jnp.any(
            (ps.player_pos[:, 0] < 0.0) | (ps.player_pos[:, 0] > gw * self.cfg.tile_size)
            | (ps.player_pos[:, 1] < 0.0) | (ps.player_pos[:, 1] > gh * self.cfg.tile_size)
            | (ps.player_pos[:, 2] < -0.5) | (ps.player_pos[:, 2] > 6.0)
        )

        # In RL^2, RNN resets and GAE cuts ONLY on episode_done (unless reset_rnn_on_trial ablation!)
        rl_done = t_done if self.reset_rnn_on_trial else ep_done

        post_ws = MetaWrapperState(
            env_state=es_next,
            cur_trial_return=jnp.where(t_done, jnp.float32(0.0), new_cur_ret),
            trial_returns=updated_t_rets,
            returned_trial_returns=ret_t_rets,
            lifetime_return=jnp.where(ep_done, jnp.float32(0.0), new_life_ret),
            returned_lifetime_return=ret_life,
            ep_nan_flag=ws.ep_nan_flag | nan_now,
            ep_oob_flag=ws.ep_oob_flag | oob_now,
        )
        info = {
            "returned_lifetime_return": ret_life,
            "returned_trial_returns": ret_t_rets,
            "returned_trial_mask": ret_t_mask,
            "returned_episode": ep_done,
            "trial_done": t_done,
            "nan_flag": nan_now,
            "oob_flag": oob_now,
        }
        return post_ws, reward, rl_done, t_done, ep_done, info

    def step_vec(
        self,
        states: MetaWrapperState,
        actions: jax.Array,
        rngs: jax.Array,
        task_pool: TaskSpec | None = None,
        task_indices: jax.Array | None = None,
    ):
        """Fast 1-pass-render vectorized RL^2 step (renders RGB ONCE after merging trial/episode resets)."""
        post_ws, rewards, rl_dones, t_dones, ep_dones, infos = jax.vmap(self._step_raw)(
            states, actions
        )
        pool_sz = self.pool_size if task_pool is None else int(task_pool.trial_steps.shape[0])

        # Fast-path: only compute trial/episode reset states when at least one env hit trial_done
        def _handle_resets(operand):
            p_ws, td_mask, ed_mask, r_keys = operand

            # 1) Trial reset state only (no RGB render!)
            k_split = jax.vmap(jax.random.split)(r_keys)
            k_trial = k_split[:, 0]
            k_ep = k_split[:, 1]
            tr_env_states = jax.vmap(self.env.reset_trial_state)(p_ws.env_state, k_trial)
            tr_ws = dataclasses.replace(p_ws, env_state=tr_env_states)

            # 2) Episode reset state only (no RGB render!)
            def _ep_reset_one(k, ret_tr, ret_l, forced_idx):
                k_i, k_e = jax.random.split(k)
                idx = (
                    jax.random.randint(k_i, (), 0, pool_sz, dtype=jnp.int32)
                    if forced_idx is None
                    else forced_idx
                )
                task = self._index_task(idx, pool=task_pool)
                es = self.env.reset_episode_state(k_e, task=task)
                return MetaWrapperState(
                    env_state=es,
                    cur_trial_return=jnp.float32(0.0),
                    trial_returns=jnp.zeros((self.num_trials,), dtype=jnp.float32),
                    returned_trial_returns=ret_tr,
                    lifetime_return=jnp.float32(0.0),
                    returned_lifetime_return=ret_l,
                    ep_nan_flag=jnp.bool_(False),
                    ep_oob_flag=jnp.bool_(False),
                )

            def _do_ep_merge(op2):
                tws, em, ke, pws = op2
                in_ax = (0, 0, 0, None) if task_indices is None else (0, 0, 0, 0)
                ep_ws = jax.vmap(_ep_reset_one, in_axes=in_ax)(
                    ke, pws.returned_trial_returns, pws.returned_lifetime_return, task_indices
                )
                def _sel_ep(a, b):
                    m = em.reshape((em.shape[0],) + (1,) * (a.ndim - 1))
                    return jnp.where(m, a, b)
                return jax.tree_util.tree_map(_sel_ep, ep_ws, tws)

            merged_tr_ws = jax.lax.cond(
                jnp.any(ed_mask),
                _do_ep_merge,
                lambda op2: op2[0],
                (tr_ws, ed_mask, k_ep, p_ws),
            )

            def _sel_td(a, b):
                m = td_mask.reshape((td_mask.shape[0],) + (1,) * (a.ndim - 1))
                return jnp.where(m, a, b)

            return jax.tree_util.tree_map(_sel_td, merged_tr_ws, p_ws)

        next_ws = jax.lax.cond(
            jnp.any(t_dones),
            _handle_resets,
            lambda op: op[0],
            (post_ws, t_dones, ep_dones, rngs),
        )
        # Render RGB & build Observation EXACTLY ONCE on the final selected states!
        next_obs = jax.vmap(self.env.build_observation)(next_ws.env_state)
        return next_ws, next_obs, rewards, rl_dones, infos


# =============================================================================
# RL^2 PPO-RNN Training & Zero-Shot Held-Out Evaluation
# =============================================================================
@dataclasses.dataclass
class MetaRLConfig:
    meta_suite: str = "meta_r1"
    num_trials: int = 4
    num_trials_min: int = 0
    num_trials_max: int = 0
    trial_steps: int = 100
    num_candidates: int = 4
    max_spawn_dist_tiles: int = 4
    min_chain_len: int = 0
    max_chain_len: int = 4
    branch_prob: float = 0.50
    hiding_mode: str = "uniform"
    max_distractors: int = 10
    max_dead_ends: int = 4
    allow_wall_goals: bool = True
    goal_profile: str = "legacy"
    spawn_spread_mode: str = "full"
    restraint_prob: float = 0.0
    obj_obj_rule_prob: float = -1.0
    allow_wall_craft: bool = True
    push_only_prob: float = 0.0
    allow_frozen: bool = True
    trial_steps_min: int = 0
    trial_steps_max: int = 0
    pool_refresh_steps: int = 0
    pool_refresh_size: int = 0
    filter_de_hazards: bool = False
    save_interval_steps: int = 0
    init_from: str | None = None
    train_pool_size: int = 4096
    eval_pool_size: int = 256
    eval_test_trials: int = 8
    reset_rnn_on_trial: bool = False
    terminate_trial_on_deadend: bool | None = None
    include_trial_info: bool = True
    shadows: bool = False
    backend: str = "jax"

    lr: float = 4e-4
    lr_warmup_updates: int = 0
    weight_decay: float = 0.0
    num_envs: int = 1024
    num_steps: int = 128
    total_timesteps: int = 400_000_000
    update_epochs: int = 2
    num_minibatches: int = 4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_eps: float = 0.25
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    anneal_lr: bool = True
    batch_norm_adv: bool = True
    adv_norm_eps: float = 1e-3

    hidden_size: int = 512
    cnn_features: int = 128
    prop_features: int = 64
    visual_encoder: str = "nature"
    rule_encoder: str = "mean"
    fp32_rnn: bool = False
    use_relative_time: bool = False
    value_mode: str = "linear"
    memory_type: str = "gru"
    gate_type: str = "gru"
    num_memory_layers: int = 2
    memory_heads: int = 8
    memory_ffn_mult: int = 2
    mem_len: int = 400
    eval_mem_len: int = 0
    use_rmsnorm: bool = False
    use_bias: bool = True
    use_flash_attn: bool = False
    use_simba: bool = True
    simba_expansion: int = 2
    use_bf16: bool = True
    use_bf16_activations: bool = True

    seed: int = 0
    eval_interval_updates: int = 100
    output_dir: str = "outputs/meta_rl_r1"
    run_name: str = "meta_r1_simba_rl2"
    wandb_mode: str = "online"
    wandb_entity: str | None = None
    wandb_project: str = "xland-jax"
    wandb_group: str = "meta-rl-v1"

    dist_coordinator: str = ""
    dist_num_processes: int = 1
    dist_process_id: int = 0
    skip_final_eval: bool = False

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.num_steps

    @property
    def num_updates(self) -> int:
        return max(1, int(self.total_timesteps // self.batch_size))


@_register_pytree_dataclass
class MetaTransition:
    done: jax.Array
    last_done: jax.Array
    action: jax.Array
    value: jax.Array
    reward: jax.Array
    log_prob: jax.Array
    obs: Observation
    info: dict[str, jax.Array]


@_register_pytree_dataclass
class MetaRunnerState:
    train_state: TrainState
    ws: MetaWrapperState
    last_obs: Observation
    last_done: jax.Array
    hstate: jax.Array
    rng: jax.Array


def evaluate_zero_shot_per_trial(
    params,
    network: ActorCriticRNN,
    eval_wrapper: MetaRLXLandWrapper,
    eval_tasks: TaskSpec,
    *,
    num_trials: int,
    trial_steps: int,
    reset_rnn_on_trial: bool,
    seed: int = 999,
    num_seeds: int = 1,
) -> dict[str, Any]:
    """Run deterministic/stochastic full-lifetime zero-shot eval on held-out `split='eval'` worlds."""
    n_eval = int(eval_tasks.trial_steps.shape[0])
    total_steps = num_trials * trial_steps

    @jax.jit
    def _eval_rollout(p_params, rng):
        k_rst, k_run = jax.random.split(rng)
        ws0, obs0 = eval_wrapper.reset_exact_tasks(eval_tasks, jax.random.split(k_rst, n_eval))
        eval_m = max(network.mem_len, total_steps) if network.memory_type != "gru" else None
        h0 = network.initialize_memory(n_eval, mem_len=eval_m)
        d0 = jnp.zeros((n_eval,), dtype=jnp.bool_)
        first_done0 = jnp.zeros((n_eval,), dtype=jnp.bool_)
        cap_rets0 = jnp.zeros((n_eval, num_trials), dtype=jnp.float32)

        def _step_fn(carry, _):
            ws, obs, h, last_d, f_done, cap_rets, k = carry
            k, k_act, k_step = jax.random.split(k, 3)
            obs_tb = jax.tree_util.tree_map(lambda x: x[None, ...], obs)
            h_next, pi, _ = network.apply(p_params, h, (obs_tb, last_d[None, :]))
            act = pi.sample(k_act)[0]
            ws_n, obs_n, rew, rl_d, info = eval_wrapper.step_vec(
                ws, act, jax.random.split(k_step, n_eval)
            )
            just_fin = (~f_done) & info["returned_episode"]
            cap_rets_n = jnp.where(just_fin[:, None], info["returned_trial_returns"], cap_rets)
            f_done_n = f_done | info["returned_episode"]
            return (ws_n, obs_n, h_next, rl_d, f_done_n, cap_rets_n, k), None

        (ws_f, _, _, _, f_done_f, cap_rets_f, _), _ = jax.lax.scan(
            _step_fn, (ws0, obs0, h0, d0, first_done0, cap_rets0, k_run), None, length=total_steps
        )
        # Use each eval env's exact FIRST completed K-trial lifetime (immune to early trap termination!)
        return jnp.where(f_done_f[:, None], cap_rets_f, ws_f.returned_trial_returns)  # (n_eval, K)

    if num_seeds <= 1:
        t_rets = np.asarray(_eval_rollout(params, jax.random.PRNGKey(seed)), dtype=np.float32)  # (N, K)
    else:
        raw_runs = [
            np.asarray(_eval_rollout(params, jax.random.PRNGKey(seed + 2 * i)), dtype=np.float32)
            for i in range(num_seeds)
        ]
        t_rets = np.mean(np.stack(raw_runs, axis=0), axis=0)  # (N, K)
    max_trial_r = float(trial_steps) * (2.0 / 15.0)
    per_trial_mean = np.mean(t_rets, axis=0)
    per_trial_se = np.std(t_rets, axis=0) / np.sqrt(max(n_eval, 1))
    per_trial_ci95 = 1.96 * per_trial_se
    per_trial_p20 = np.percentile(t_rets, 20, axis=0)
    per_trial_p25 = np.percentile(t_rets, 25, axis=0)
    per_trial_p50 = np.percentile(t_rets, 50, axis=0)
    per_trial_p75 = np.percentile(t_rets, 75, axis=0)
    return {
        "n_eval": n_eval,
        "max_trial_reward": max_trial_r,
        "per_trial_mean": [round(float(x), 4) for x in per_trial_mean],
        "per_trial_ci95": [round(float(x), 4) for x in per_trial_ci95],
        "per_trial_p20": [round(float(x), 4) for x in per_trial_p20],
        "per_trial_p25": [round(float(x), 4) for x in per_trial_p25],
        "per_trial_p50": [round(float(x), 4) for x in per_trial_p50],
        "per_trial_p75": [round(float(x), 4) for x in per_trial_p75],
        "per_trial_pct": [round(100.0 * float(x) / max_trial_r, 2) for x in per_trial_mean],
        "trial_gain_last_minus_first": round(float(per_trial_mean[-1] - per_trial_mean[0]), 4),
        "lifetime_mean": round(float(np.mean(np.sum(t_rets, axis=1))), 4),
        "_raw_t_rets": t_rets,
    }


def record_eval_multitrial_gif(
    params,
    network: ActorCriticRNN,
    eval_wrapper: MetaRLXLandWrapper,
    eval_tasks: TaskSpec,
    out_gif: Path,
    *,
    num_trials: int,
    trial_steps: int,
    task_idx: int = 0,
    seed: int = 1234,
) -> dict[str, Any]:
    """Record a crisp side-by-side (FP + Top-Down + Trial HUD) multi-trial eval GIF on an unseen WFC world."""
    task = jax.tree_util.tree_map(lambda x: x[task_idx], eval_tasks)
    env = eval_wrapper.env
    j_step = jax.jit(env.step)
    j_reset_t = jax.jit(env.reset_trial)
    j_fp = jax.jit(lambda st: env.render_human(st, height=240, width=320))
    j_td = jax.jit(lambda st: env.render_top_down(st, height=240, width=240))

    @jax.jit
    def _act_fn(p_params, h, obs, last_d, k):
        obs_tb = jax.tree_util.tree_map(lambda x: x[None, None, ...], obs)
        h_n, pi, _ = network.apply(p_params, h, (obs_tb, last_d[None, None]))
        return h_n, pi.sample(k)[0, 0]

    rng = jax.random.PRNGKey(seed)
    rng, k_rst = jax.random.split(rng)
    es, obs = env.reset_episode(k_rst, task=task)
    h = network.initialize_memory(1, mem_len=max(network.mem_len, num_trials * trial_steps))
    last_d = jnp.bool_(False)

    font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
    font_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)

    frames = []
    trial_rets = []
    for t_i in range(num_trials):
        cur_ret = 0.0
        for s_i in range(trial_steps):
            prev_act_cnt = int(jnp.sum(es.obj_active.astype(jnp.int32)))
            rng, k_a = jax.random.split(rng)
            h, act = _act_fn(params, h, obs, last_d, k_a)
            es, obs, rew, t_done, info = j_step(es, act)
            cur_ret += float(rew)
            next_act_cnt = int(jnp.sum(es.obj_active.astype(jnp.int32)))
            deadend_hit = (
                eval_wrapper.terminate_trial_on_deadend
                and bool(info["rule_fired"])
                and (next_act_cnt < prev_act_cnt)
            )
            t_ended = bool(t_done) or deadend_hit
            last_d = jnp.bool_(eval_wrapper.reset_rnn_on_trial and t_ended)
            if s_i % 2 == 0 or t_ended:
                fp = np.asarray(j_fp(es), dtype=np.uint8)
                td = np.asarray(j_td(es), dtype=np.uint8)
                canvas = Image.new("RGB", (560, 292), (15, 23, 42))
                canvas.paste(Image.fromarray(fp), (0, 26))
                canvas.paste(Image.fromarray(td), (320, 26))
                dr = ImageDraw.Draw(canvas)
                solved_now = float(rew) > 0.0
                hdr_col = (220, 38, 38) if deadend_hit else ((16, 185, 129) if solved_now else (30, 41, 59))
                dr.rectangle([0, 0, 560, 26], fill=hdr_col)
                tag = "  [WRONG -> RESET]" if deadend_hit else ""
                dr.text(
                    (8, 5),
                    f"EVAL WFC #{task_idx}  |  T{t_i + 1}/{num_trials}  |  Step {s_i + 1:3d}/{trial_steps}  |  Ret {cur_ret:5.2f}{tag}",
                    fill=(255, 255, 255),
                    font=font_b,
                )
                prev_str = "  ".join(f"T{j+1}:{r:.1f}" for j, r in enumerate(trial_rets))
                dr.text(
                    (8, 270),
                    f"Hidden Rule Meta-RL (RL^2)  |  Completed Trials: {prev_str or '(exploring Trial 1...)'}",
                    fill=(226, 232, 240),
                    font=font_s,
                )
                frames.append(np.asarray(canvas))
            if t_ended:
                break
        trial_rets.append(round(cur_ret, 3))
        if t_i + 1 < num_trials:
            rng, k_tr = jax.random.split(rng)
            es, obs = j_reset_t(es, k_tr)

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_gif), frames, fps=10, loop=0)
    return {"task_idx": task_idx, "trial_returns": trial_rets, "gif_path": str(out_gif)}


def run_meta_rl_training(cfg: MetaRLConfig) -> dict[str, Any]:
    n_devices = jax.device_count()
    n_local = jax.local_device_count()
    proc_idx = jax.process_index()
    is_chief = (proc_idx == 0)
    use_pmap = (n_devices > 1)

    if cfg.num_envs % n_devices != 0:
        raise ValueError(
            f"num_envs ({cfg.num_envs}) must be divisible by total device_count ({n_devices})"
        )
    envs_per_dev = cfg.num_envs // n_devices
    if envs_per_dev % cfg.num_minibatches != 0:
        raise ValueError(
            f"envs_per_dev ({envs_per_dev} = num_envs/{n_devices}) must be divisible by "
            f"num_minibatches ({cfg.num_minibatches})"
        )

    out_dir = Path(cfg.output_dir)
    if is_chief:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=2), encoding="utf-8")

    is_gpu = jax.default_backend() == "gpu"
    jax.config.update("jax_default_matmul_precision", "bfloat16" if (cfg.use_bf16 and is_gpu) else "default")
    act_dtype = jnp.bfloat16 if (cfg.use_bf16_activations and is_gpu) else jnp.float32

    env_cfg = make_fast_env_config(shadows=cfg.shadows)

    if is_chief:
        print(
            f"[Meta-RL] Devices={n_devices} (local={n_local}, procs={jax.process_count()}, pmap={use_pmap}) | "
            f"num_envs={cfg.num_envs} ({envs_per_dev}/dev) | "
            f"Generating train pool ({cfg.train_pool_size} WFC worlds, split='train') "
            f"& eval pool ({cfg.eval_pool_size} WFC worlds, split='eval') for suite={cfg.meta_suite}...",
            flush=True,
        )
    t_gen0 = time.perf_counter()
    use_var_trials = (cfg.num_trials_min > 0) and (cfg.num_trials_max >= cfg.num_trials_min)
    train_max_trials = max(cfg.num_trials, cfg.num_trials_max) if use_var_trials else cfg.num_trials

    def _make_train_pool(pool_rng: jax.Array, size: int | None = None) -> TaskSpec:
        return generate_task_pool(
            pool_rng,
            cfg.train_pool_size if size is None else int(size),
            meta_suite=cfg.meta_suite,
            split="train",
            cfg=env_cfg,
            num_trials=cfg.num_trials,
            num_trials_min=cfg.num_trials_min,
            num_trials_max=cfg.num_trials_max,
            trial_steps=cfg.trial_steps,
            num_candidates=cfg.num_candidates,
            max_spawn_dist_tiles=cfg.max_spawn_dist_tiles,
            min_chain_len=cfg.min_chain_len,
            max_chain_len=cfg.max_chain_len,
            branch_prob=cfg.branch_prob,
            hiding_mode=cfg.hiding_mode,
            max_distractors=cfg.max_distractors,
            max_dead_ends=cfg.max_dead_ends,
            allow_wall_goals=cfg.allow_wall_goals,
            goal_profile=cfg.goal_profile,
            spawn_spread_mode=cfg.spawn_spread_mode,
            restraint_prob=cfg.restraint_prob,
            obj_obj_rule_prob=cfg.obj_obj_rule_prob,
            allow_wall_craft=cfg.allow_wall_craft,
            push_only_prob=cfg.push_only_prob,
            allow_frozen=cfg.allow_frozen,
            trial_steps_min=cfg.trial_steps_min,
            trial_steps_max=cfg.trial_steps_max,
            filter_de_hazards=cfg.filter_de_hazards,
        )

    train_pool = _make_train_pool(jax.random.PRNGKey(cfg.seed * 1000 + 17))
    eval_pool = generate_task_pool(
        jax.random.PRNGKey(99991),
        cfg.eval_pool_size,
        meta_suite=cfg.meta_suite,
        split="eval",
        cfg=env_cfg,
        num_trials=cfg.num_trials,
        trial_steps=cfg.trial_steps,
        num_candidates=cfg.num_candidates,
        max_spawn_dist_tiles=cfg.max_spawn_dist_tiles,
        min_chain_len=cfg.min_chain_len,
        max_chain_len=cfg.max_chain_len,
        branch_prob=cfg.branch_prob,
        hiding_mode=cfg.hiding_mode,
        max_distractors=cfg.max_distractors,
        max_dead_ends=cfg.max_dead_ends,
        allow_wall_goals=cfg.allow_wall_goals,
        goal_profile=cfg.goal_profile,
        spawn_spread_mode=cfg.spawn_spread_mode,
        restraint_prob=cfg.restraint_prob,
        obj_obj_rule_prob=cfg.obj_obj_rule_prob,
        allow_wall_craft=cfg.allow_wall_craft,
        push_only_prob=cfg.push_only_prob,
        allow_frozen=cfg.allow_frozen,
        filter_de_hazards=cfg.filter_de_hazards,
    )
    print(f"[Meta-RL] Pools ready in {time.perf_counter() - t_gen0:.1f}s!", flush=True)

    term_de = (
        bool(cfg.terminate_trial_on_deadend)
        if cfg.terminate_trial_on_deadend is not None
        else (cfg.meta_suite == "meta_bandit")
    )
    train_wrapper = MetaRLXLandWrapper(
        train_pool,
        cfg=env_cfg,
        num_trials=train_max_trials,
        backend=cfg.backend,
        reset_rnn_on_trial=cfg.reset_rnn_on_trial,
        terminate_trial_on_deadend=term_de,
    )
    eval_wrapper = MetaRLXLandWrapper(
        eval_pool,
        cfg=env_cfg,
        num_trials=cfg.num_trials,
        backend=cfg.backend,
        reset_rnn_on_trial=cfg.reset_rnn_on_trial,
        terminate_trial_on_deadend=term_de,
    )

    network = ActorCriticRNN(
        action_dims=train_wrapper.action_dims,
        hidden_size=cfg.hidden_size,
        cnn_features=cfg.cnn_features,
        prop_features=cfg.prop_features,
        dtype=act_dtype,
        use_simba=cfg.use_simba,
        simba_expansion=cfg.simba_expansion,
        pad_rgb_to_4=bool(cfg.use_bf16_activations and is_gpu),
        include_trial_info=cfg.include_trial_info,
        visual_encoder=cfg.visual_encoder,
        rule_encoder=cfg.rule_encoder,
        fp32_rnn=cfg.fp32_rnn,
        use_relative_time=cfg.use_relative_time,
        value_mode=cfg.value_mode,
        memory_type=cfg.memory_type,
        gate_type=cfg.gate_type,
        num_memory_layers=cfg.num_memory_layers,
        memory_heads=cfg.memory_heads,
        memory_ffn_mult=cfg.memory_ffn_mult,
        mem_len=cfg.mem_len,
        use_rmsnorm=cfg.use_rmsnorm,
        use_bias=cfg.use_bias,
        use_flash_attn=cfg.use_flash_attn,
    )

    num_updates = cfg.num_updates
    steps_per_update = cfg.num_minibatches * cfg.update_epochs
    warmup_upds = max(0, int(cfg.lr_warmup_updates))

    def _lr_sched(count):
        upd = (count // steps_per_update).astype(jnp.float32)
        if warmup_upds > 0:
            warm = jnp.minimum(1.0, (upd + 1.0) / jnp.float32(warmup_upds))
            decay_den = jnp.float32(max(num_updates - warmup_upds, 1))
            decay = jnp.maximum(0.0, 1.0 - jnp.maximum(0.0, upd - jnp.float32(warmup_upds)) / decay_den)
            mult = warm * (decay if cfg.anneal_lr else jnp.float32(1.0))
        else:
            frac = 1.0 - upd / jnp.float32(max(num_updates, 1))
            mult = jnp.maximum(frac, jnp.float32(0.0)) if cfg.anneal_lr else jnp.float32(1.0)
        return jnp.float32(cfg.lr) * mult

    lr_opt = _lr_sched if (cfg.anneal_lr or warmup_upds > 0) else cfg.lr
    opt_core = (
        optax.adamw(learning_rate=lr_opt, weight_decay=cfg.weight_decay, eps=1e-5)
        if cfg.weight_decay > 0.0
        else optax.adam(learning_rate=lr_opt, eps=1e-5)
    )
    tx = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        opt_core,
    )

    @jax.jit
    def init_params_fn(k_net):
        _, obs0_one = train_wrapper.reset_vec(jax.random.split(jax.random.PRNGKey(0), 1))
        obs_init = jax.tree_util.tree_map(lambda x: x[None, :1], obs0_one)
        h_init = network.initialize_memory(1)
        return network.init(k_net, h_init, (obs_init, jnp.zeros((1, 1), dtype=jnp.bool_)))

    def _init_device_runner(dev_rng, ts_in):
        k_env, k_run = jax.random.split(dev_rng, 2)
        ws0, obs0 = train_wrapper.reset_vec(jax.random.split(k_env, envs_per_dev))
        h0 = network.initialize_memory(envs_per_dev)
        d0 = jnp.zeros((envs_per_dev,), dtype=jnp.bool_)
        return MetaRunnerState(train_state=ts_in, ws=ws0, last_obs=obs0, last_done=d0, hstate=h0, rng=k_run)

    init_runner_single = jax.jit(_init_device_runner)
    init_runner_pmap = jax.pmap(_init_device_runner, in_axes=(0, None)) if use_pmap else None

    use_symlog_v = (cfg.value_mode == "symlog")

    def _make_update_step(cur_pool: TaskSpec):
        def _update_step(rs: MetaRunnerState, _):
            init_h = rs.hstate

            def _env_step(carry, _):
                ts, ws, last_obs, last_d, h, rng = carry
                rng, k_a, k_s = jax.random.split(rng, 3)
                obs_tb = jax.tree_util.tree_map(lambda x: x[None, ...], last_obs)
                h_n, pi, val_raw = network.apply(ts.params, h, (obs_tb, last_d[None, :]))
                act = pi.sample(k_a)[0]
                logp = pi.log_prob(act[None, ...])[0]
                val = symexp(val_raw[0]) if use_symlog_v else val_raw[0]
                ws_n, obs_n, rew, rl_d, info = train_wrapper.step_vec(
                    ws, act, jax.random.split(k_s, envs_per_dev), task_pool=cur_pool
                )
                tr = MetaTransition(
                    done=rl_d, last_done=last_d, action=act, value=val,
                    reward=rew, log_prob=logp, obs=last_obs, info=info,
                )
                return (ts, ws_n, obs_n, rl_d, h_n, rng), tr

            (ts, ws, last_obs, last_d, h, rng), traj = jax.lax.scan(
                _env_step,
                (rs.train_state, rs.ws, rs.last_obs, rs.last_done, rs.hstate, rs.rng),
                None,
                length=cfg.num_steps,
            )

            # Bootstrap value
            obs_tb = jax.tree_util.tree_map(lambda x: x[None, ...], last_obs)
            _, _, last_val_raw = network.apply(ts.params, h, (obs_tb, last_d[None, :]))
            last_val = symexp(last_val_raw[0]) if use_symlog_v else last_val_raw[0]

            def _gae_step(carry, tr: MetaTransition):
                gae, next_v = carry
                nd = (~tr.done).astype(jnp.float32)
                delta = tr.reward + cfg.gamma * next_v * nd - tr.value
                gae = delta + cfg.gamma * cfg.gae_lambda * nd * gae
                return (gae, tr.value), gae

            _, advantages = jax.lax.scan(
                _gae_step, (jnp.zeros_like(last_val), last_val), traj, reverse=True, unroll=16
            )
            targets = advantages + traj.value

            if cfg.batch_norm_adv:
                if use_pmap:
                    adv_mean = jax.lax.pmean(jnp.mean(advantages), axis_name="devices")
                    adv_var = jax.lax.pmean(jnp.mean(jnp.square(advantages - adv_mean)), axis_name="devices")
                    adv_std = jnp.sqrt(jnp.maximum(adv_var, jnp.float32(0.0)))
                else:
                    adv_mean = jnp.mean(advantages)
                    adv_std = jnp.std(advantages)
                norm_adv_all = (advantages - adv_mean) / (adv_std + jnp.float32(cfg.adv_norm_eps))
            else:
                norm_adv_all = advantages

            def _epoch_step(carry, _):
                ts_e, rng_e = carry
                rng_e, k_perm = jax.random.split(rng_e)
                perm = jax.random.permutation(k_perm, envs_per_dev)
                mb_sz = envs_per_dev // cfg.num_minibatches

                def _gather_mb(x):
                    # x has shape (T, B_local, ...) -> permute B_local -> (M, T, mb_sz, ...)
                    xp = jnp.take(x, perm, axis=1)
                    return xp.reshape((x.shape[0], cfg.num_minibatches, mb_sz) + x.shape[2:]).swapaxes(0, 1)

                h_mb = _slice_carry_mb(init_h, perm, cfg.num_minibatches, mb_sz)
                traj_mb = jax.tree_util.tree_map(_gather_mb, traj)
                adv_mb = _gather_mb(norm_adv_all)
                tgt_mb = _gather_mb(targets)

                def _mb_step(ts_m, batch):
                    h_b, tr_b, adv_b, tgt_b = batch

                    def _loss_fn(params):
                        _, pi, val = network.apply(params, h_b, (tr_b.obs, tr_b.last_done))
                        logp = pi.log_prob(tr_b.action)
                        ent = jnp.mean(pi.entropy())
                        if use_symlog_v:
                            val_old = symlog(tr_b.value)
                            tgt_use = symlog(tgt_b)
                        else:
                            val_old = tr_b.value
                            tgt_use = tgt_b
                        val_pred_clip = val_old + jnp.clip(val - val_old, -cfg.clip_eps, cfg.clip_eps)
                        v_loss = 0.5 * jnp.mean(jnp.maximum(jnp.square(val - tgt_use), jnp.square(val_pred_clip - tgt_use)))
                        ratio = jnp.exp(logp - tr_b.log_prob)
                        gae_use = adv_b if cfg.batch_norm_adv else (adv_b - jnp.mean(adv_b)) / (jnp.std(adv_b) + 1e-8)
                        pg_loss = -jnp.mean(jnp.minimum(ratio * gae_use, jnp.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * gae_use))
                        loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent
                        return loss, (pg_loss, v_loss, ent)

                    (loss, (pg_l, v_l, ent)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(ts_m.params)
                    if use_pmap:
                        grads = jax.lax.pmean(grads, axis_name="devices")
                    ts_m = ts_m.apply_gradients(grads=grads)
                    return ts_m, (loss, pg_l, v_l, ent)

                ts_e, l_out = jax.lax.scan(_mb_step, ts_e, (h_mb, traj_mb, adv_mb, tgt_mb))
                return (ts_e, rng_e), l_out

            (ts, rng), (tot_l, pg_l, v_l, ent) = jax.lax.scan(
                _epoch_step, (ts, rng), None, length=cfg.update_epochs
            )

            # Compute global mean per-trial returns over completed lifetimes in this rollout
            # (mask by each completed task's actual K so shorter episodes don't dilute later trials)
            ep_m = traj.info["returned_episode"].astype(jnp.float32)  # (T, B_local)
            n_fin = jnp.sum(ep_m)
            life_sum = jnp.sum(traj.info["returned_lifetime_return"] * ep_m)
            trial_m = ep_m[..., None] * traj.info["returned_trial_mask"].astype(jnp.float32)  # (T, B_local, max_K)
            trial_sum = jnp.sum(traj.info["returned_trial_returns"] * trial_m, axis=(0, 1))
            trial_cnt = jnp.sum(trial_m, axis=(0, 1))
            nan_c = jnp.sum(traj.info["nan_flag"].astype(jnp.int32))
            oob_c = jnp.sum(traj.info["oob_flag"].astype(jnp.int32))
            if use_pmap:
                n_fin = jax.lax.psum(n_fin, axis_name="devices")
                life_sum = jax.lax.psum(life_sum, axis_name="devices")
                trial_sum = jax.lax.psum(trial_sum, axis_name="devices")
                trial_cnt = jax.lax.psum(trial_cnt, axis_name="devices")
                nan_c = jax.lax.psum(nan_c, axis_name="devices")
                oob_c = jax.lax.psum(oob_c, axis_name="devices")
            denom = jnp.maximum(n_fin, jnp.float32(1.0))
            mean_life = life_sum / denom
            mean_trials = trial_sum / jnp.maximum(trial_cnt, jnp.float32(1.0))
            mean_loss = jax.lax.pmean(jnp.mean(tot_l), axis_name="devices") if use_pmap else jnp.mean(tot_l)
            mean_pg = jax.lax.pmean(jnp.mean(pg_l), axis_name="devices") if use_pmap else jnp.mean(pg_l)
            mean_v = jax.lax.pmean(jnp.mean(v_l), axis_name="devices") if use_pmap else jnp.mean(v_l)
            mean_ent = jax.lax.pmean(jnp.mean(ent), axis_name="devices") if use_pmap else jnp.mean(ent)

            metrics = {
                "finished_lifetimes": n_fin,
                "train_lifetime_return": mean_life,
                "train_trial_returns": mean_trials,  # (K,)
                "loss": mean_loss,
                "pg_loss": mean_pg,
                "v_loss": mean_v,
                "entropy": mean_ent,
                "nan_count": nan_c,
                "oob_count": oob_c,
            }
            next_rs = MetaRunnerState(train_state=ts, ws=ws, last_obs=last_obs, last_done=last_d, hstate=h, rng=rng)
            return next_rs, metrics
        return _update_step

    chunk_sz = min(20, max(1, cfg.eval_interval_updates))
    if use_pmap:
        run_chunk = jax.pmap(
            lambda rs_d, pool_d: jax.lax.scan(_make_update_step(pool_d), rs_d, None, length=chunk_sz),
            axis_name="devices",
            in_axes=(0, None),
        )
    else:
        @jax.jit
        def run_chunk(rs_d, pool_d):
            return jax.lax.scan(_make_update_step(pool_d), rs_d, None, length=chunk_sz)

    def _unrep_params(cur_rs: MetaRunnerState):
        return jax.tree_util.tree_map(lambda x: x[0], cur_rs.train_state.params) if use_pmap else cur_rs.train_state.params

    def _unrep_metrics(m_out):
        return jax.tree_util.tree_map(lambda x: x[0], m_out) if use_pmap else m_out

    # Optional W&B logging (chief process only)
    wb_run = None
    if is_chief and cfg.wandb_mode != "disabled":
        try:
            import wandb
            wb_run = wandb.init(
                entity=cfg.wandb_entity,
                project=cfg.wandb_project,
                group=cfg.wandb_group,
                name=cfg.run_name,
                config=dataclasses.asdict(cfg),
                mode=cfg.wandb_mode,
            )
        except Exception as exc:
            print(f"[Meta-RL] W&B init failed ({exc}), continuing locally.", flush=True)

    root_rng = jax.random.PRNGKey(cfg.seed)
    k_net, k_devs = jax.random.split(root_rng, 2)
    init_params = init_params_fn(k_net)
    if cfg.init_from:
        init_p = Path(cfg.init_from)
        ckpt_file = init_p / "params.msgpack" if init_p.is_dir() else init_p
        init_params = from_bytes(init_params, ckpt_file.read_bytes())
        if is_chief:
            print(f"[Meta-RL] Warm-started weights from {ckpt_file} (fresh optimizer state)", flush=True)
    ts_init = TrainState.create(apply_fn=network.apply, params=init_params, tx=tx)

    if use_pmap:
        local_dev_rngs = jnp.stack([
            jax.random.fold_in(k_devs, proc_idx * n_local + i) for i in range(n_local)
        ])
        rs = init_runner_pmap(local_dev_rngs, ts_init)
    else:
        rs = init_runner_single(k_devs, ts_init)
    jax.block_until_ready(rs)
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(init_params))
    if is_chief:
        print(
            f"[Meta-RL] Model initialized: {n_params:,} params | devices={n_devices} | "
            f"num_updates={num_updates} | batch={cfg.batch_size:,}",
            flush=True,
        )

    # Step 0 zero-shot held-out eval (chief only)
    eval_history = []
    if is_chief:
        ev0 = evaluate_zero_shot_per_trial(
            _unrep_params(rs), network, eval_wrapper, eval_pool,
            num_trials=cfg.num_trials, trial_steps=cfg.trial_steps,
            reset_rnn_on_trial=cfg.reset_rnn_on_trial, seed=999,
        )
        ev0.pop("_raw_t_rets", None)
        ev0["global_step"] = 0
        eval_history.append(ev0)
        print(
            f"[Meta-RL] step=        0 | EVAL (split=eval, N={ev0['n_eval']}): "
            f"trials={ev0['per_trial_mean']} | gain(T{cfg.num_trials}-T1)={ev0['trial_gain_last_minus_first']:+.3f}",
            flush=True,
        )

    train_history = []
    updates_done = 0
    next_eval_update = cfg.eval_interval_updates
    pool_refresh_idx = 0
    pool_ring_ptr = 0
    cur_train_pool = train_pool
    t_compile0 = time.perf_counter()
    rs, m0_raw = run_chunk(rs, cur_train_pool)
    jax.block_until_ready(rs)
    m0 = _unrep_metrics(m0_raw)
    t_compile = time.perf_counter() - t_compile0
    updates_done += chunk_sz
    if is_chief:
        print(f"[Meta-RL] First chunk compiled+ran in {t_compile:.1f}s (updates={updates_done}/{num_updates})", flush=True)

    t_train0 = time.perf_counter()
    steps_timed = 0
    total_nans = int(np.sum(np.asarray(m0["nan_count"])))
    total_oobs = int(np.sum(np.asarray(m0["oob_count"])))

    while updates_done < num_updates:
        t_c = time.perf_counter()
        rs, m_raw = run_chunk(rs, cur_train_pool)
        jax.block_until_ready(rs)
        m = _unrep_metrics(m_raw)
        dt_c = time.perf_counter() - t_c
        updates_done += chunk_sz
        steps_timed += chunk_sz * cfg.batch_size
        global_step = updates_done * cfg.batch_size
        sps = steps_timed / max(time.perf_counter() - t_train0, 1e-6)

        # Stationary infinite-stream pool refresh (full or rolling ring-buffer, zero XLA recompile!)
        if cfg.pool_refresh_steps > 0 and (global_step // cfg.pool_refresh_steps) > pool_refresh_idx:
            pool_refresh_idx = int(global_step // cfg.pool_refresh_steps)
            t_ref0 = time.perf_counter()
            ref_key = jax.random.PRNGKey(cfg.seed * 1000 + 17 + pool_refresh_idx * 7919)
            ref_sz = cfg.pool_refresh_size if cfg.pool_refresh_size > 0 else cfg.train_pool_size
            if ref_sz < cfg.train_pool_size:
                new_slice = _make_train_pool(ref_key, size=ref_sz)
                idxs = (jnp.int32(pool_ring_ptr) + jnp.arange(ref_sz, dtype=jnp.int32)) % jnp.int32(cfg.train_pool_size)
                cur_train_pool = jax.tree_util.tree_map(
                    lambda a, b: a.at[idxs].set(b), cur_train_pool, new_slice
                )
                jax.block_until_ready(cur_train_pool)
                pool_ring_ptr = (pool_ring_ptr + ref_sz) % cfg.train_pool_size
                if is_chief:
                    print(
                        f"[Meta-RL] Rolling ring-buffer refresh #{pool_refresh_idx} (+{ref_sz}/{cfg.train_pool_size} tasks, "
                        f"ptr->{pool_ring_ptr}) at step={global_step:,} in {time.perf_counter() - t_ref0:.1f}s",
                        flush=True,
                    )
            else:
                cur_train_pool = _make_train_pool(ref_key)
                if is_chief:
                    print(
                        f"[Meta-RL] Refreshed stationary train pool #{pool_refresh_idx} ({cfg.train_pool_size} tasks) "
                        f"at step={global_step:,} in {time.perf_counter() - t_ref0:.1f}s",
                        flush=True,
                    )

        total_nans += int(np.sum(np.asarray(m["nan_count"])))
        total_oobs += int(np.sum(np.asarray(m["oob_count"])))
        if not is_chief:
            continue

        fin_mask = np.asarray(m["finished_lifetimes"]) > 0
        if np.any(fin_mask):
            tr_life = float(np.mean(np.asarray(m["train_lifetime_return"])[fin_mask]))
            tr_trials = [round(float(x), 3) for x in np.mean(np.asarray(m["train_trial_returns"])[fin_mask], axis=0)]
        else:
            tr_life = 0.0
            tr_trials = [0.0] * train_max_trials
        ent = float(np.mean(np.asarray(m["entropy"])))

        row = {
            "global_step": int(global_step),
            "sps": round(float(sps), 1),
            "train_lifetime_return": round(tr_life, 4),
            "train_trial_returns": tr_trials,
            "entropy": round(ent, 4),
            "nan_count": total_nans,
            "oob_count": total_oobs,
        }
        train_history.append(row)

        if updates_done >= next_eval_update or updates_done >= num_updates:
            while next_eval_update <= updates_done:
                next_eval_update += cfg.eval_interval_updates
            cur_params = _unrep_params(rs)
            ev = evaluate_zero_shot_per_trial(
                cur_params, network, eval_wrapper, eval_pool,
                num_trials=cfg.num_trials, trial_steps=cfg.trial_steps,
                reset_rnn_on_trial=cfg.reset_rnn_on_trial, seed=999,
            )
            ev.pop("_raw_t_rets", None)
            ev["global_step"] = int(global_step)
            eval_history.append(ev)
            print(
                f"[Meta-RL] step={global_step:10,d} | sps={sps:7.0f} | ent={ent:.2f} | "
                f"TRAIN={tr_trials} | EVAL={ev['per_trial_mean']} (gain={ev['trial_gain_last_minus_first']:+.2f})",
                flush=True,
            )
            if wb_run is not None:
                log_d = {
                    "global_step": global_step,
                    "sps": sps,
                    "train/lifetime_return": tr_life,
                    "train/entropy": ent,
                    "eval/lifetime_return": ev["lifetime_mean"],
                    "eval/adaptation_gain": ev["trial_gain_last_minus_first"],
                }
                for ti, v in enumerate(ev["per_trial_mean"]):
                    log_d[f"eval/trial_{ti+1}_return"] = v
                for ti, v in enumerate(tr_trials):
                    log_d[f"train/trial_{ti+1}_return"] = v
                wb_run.log(log_d, step=global_step)
            # Checkpoint curves & weights continuously (safe for 1B-50B runs!)
            (out_dir / "eval_history.json").write_text(json.dumps(eval_history, indent=2), encoding="utf-8")
            (out_dir / "train_history.json").write_text(json.dumps(train_history, indent=2), encoding="utf-8")
            param_bytes = to_bytes(cur_params)
            (out_dir / "params.msgpack").write_bytes(param_bytes)
            if cfg.save_interval_steps > 0:
                milestone = (global_step // cfg.save_interval_steps) * cfg.save_interval_steps
                if milestone > 0:
                    m_tag = f"{milestone / 1e9:.1f}b".replace(".0b", "b")
                    m_path = out_dir / f"ckpt_{m_tag}.msgpack"
                    if not m_path.exists():
                        m_path.write_bytes(param_bytes)
                        print(f"[Meta-RL] Saved milestone checkpoint -> {m_path}", flush=True)

    if not is_chief:
        return {}

    # Save trained checkpoint parameters & run extended test-time trial eval (e.g. K_test=13) for AdA Fig 5 & Fig 12!
    final_params = _unrep_params(rs)
    (out_dir / "params.msgpack").write_bytes(to_bytes(final_params))
    ext_eval_summary: dict[str, Any] = {}
    gifs: list[dict[str, Any]] = []
    if not cfg.skip_final_eval:
        k_test = max(cfg.num_trials, cfg.eval_test_trials)
        eval_pool_ext = eval_pool.replace(num_trials=jnp.full_like(eval_pool.num_trials, jnp.int32(k_test)))
        eval_wrapper_ext = MetaRLXLandWrapper(
            eval_pool_ext,
            cfg=env_cfg,
            num_trials=k_test,
            backend=cfg.backend,
            reset_rnn_on_trial=cfg.reset_rnn_on_trial,
            terminate_trial_on_deadend=term_de,
        )
        # Average over 32 eval seeds (single JIT compile) to get smooth, low-variance per-task scores (N_eval, K_test)
        ev_ext = evaluate_zero_shot_per_trial(
            final_params, network, eval_wrapper_ext, eval_pool_ext,
            num_trials=k_test, trial_steps=cfg.trial_steps,
            reset_rnn_on_trial=cfg.reset_rnn_on_trial, seed=999, num_seeds=32,
        )
        t_rets_avg = ev_ext["_raw_t_rets"]  # (N_eval, K_test)
        np.save(out_dir / "eval_per_task_trials.npy", t_rets_avg)
        max_tr = float(cfg.trial_steps) * (2.0 / 15.0)
        ext_eval_summary = {
            "n_eval": int(t_rets_avg.shape[0]),
            "k_test": int(k_test),
            "num_eval_seeds": 32,
            "max_trial_reward": max_tr,
            "per_trial_mean": [round(float(x), 4) for x in np.mean(t_rets_avg, axis=0)],
            "per_trial_p20": [round(float(x), 4) for x in np.percentile(t_rets_avg, 20, axis=0)],
            "per_trial_p25": [round(float(x), 4) for x in np.percentile(t_rets_avg, 25, axis=0)],
            "per_trial_p40": [round(float(x), 4) for x in np.percentile(t_rets_avg, 40, axis=0)],
            "per_trial_p50": [round(float(x), 4) for x in np.percentile(t_rets_avg, 50, axis=0)],
            "per_trial_p75": [round(float(x), 4) for x in np.percentile(t_rets_avg, 75, axis=0)],
            "per_trial_ci95": [round(float(1.96 * x / np.sqrt(t_rets_avg.shape[0])), 4) for x in np.std(t_rets_avg, axis=0)],
        }
        print(
            f"[Meta-RL] Extended Test-Time Eval (N={t_rets_avg.shape[0]}, K_test={k_test}, 32 seeds): "
            f"mean={ext_eval_summary['per_trial_mean']} | p50={ext_eval_summary['per_trial_p50']} | p20={ext_eval_summary['per_trial_p20']}",
            flush=True,
        )

        # Record 3 multi-trial eval rollout GIFs on unseen eval WFC worlds
        for tidx in (0, 1, 2):
            g_info = record_eval_multitrial_gif(
                final_params, network, eval_wrapper, eval_pool,
                out_dir / f"eval_world_{tidx}_multitrial.gif",
                num_trials=cfg.num_trials, trial_steps=cfg.trial_steps, task_idx=tidx,
            )
            gifs.append(g_info)
            print(f"[Meta-RL] Saved eval GIF {g_info['gif_path']} | trials={g_info['trial_returns']}", flush=True)

    final_sps = steps_timed / max(time.perf_counter() - t_train0, 1e-6)
    summary = {
        "run_name": cfg.run_name,
        "meta_suite": cfg.meta_suite,
        "reset_rnn_on_trial": cfg.reset_rnn_on_trial,
        "hidden_size": cfg.hidden_size,
        "num_params": n_params,
        "num_devices": n_devices,
        "total_steps": int(updates_done * cfg.batch_size),
        "sps": round(float(final_sps), 1),
        "nan_count": total_nans,
        "oob_count": total_oobs,
        "final_eval": eval_history[-1],
        "extended_eval": ext_eval_summary,
        "gifs": gifs,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if wb_run is not None:
        wb_run.finish()
    print(f"[Meta-RL] DONE! Saved summary to {out_dir / 'summary.json'}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Multi-trial RL^2 Meta-RL training for XLand 2.0 JAX.")
    p.add_argument("--meta-suite", default="meta_r1", help="meta_r1 | meta_bandit | procedural_full | probe:<probe_name>")
    p.add_argument("--num-trials", type=int, default=4)
    p.add_argument("--num-trials-min", type=int, default=0, help="If >0, sample per-task num_trials uniformly in [min, max] for training.")
    p.add_argument("--num-trials-max", type=int, default=0, help="Upper bound for per-task variable num_trials.")
    p.add_argument("--trial-steps", type=int, default=100)
    p.add_argument("--num-candidates", type=int, default=4)
    p.add_argument("--max-spawn-dist", type=int, default=4)
    p.add_argument("--min-chain-len", type=int, default=0)
    p.add_argument("--max-chain-len", type=int, default=4)
    p.add_argument("--branch-prob", type=float, default=0.50)
    p.add_argument("--hiding-mode", default="uniform", choices=("uniform", "visible", "hidden"))
    p.add_argument("--max-distractors", type=int, default=10)
    p.add_argument("--max-dead-ends", type=int, default=4)
    p.add_argument("--no-wall-goals", action="store_true", help="Exclude SHAPE_WALL from goal object sampling (walls stay as obstacles/distractors).")
    p.add_argument("--goal-profile", default="legacy", choices=("legacy", "ada_v2"))
    p.add_argument("--spawn-spread-mode", default="full", choices=("full", "mixed"))
    p.add_argument("--restraint-prob", type=float, default=0.0, help="Stationary fraction of fragile-goal restraint tasks (dont_act / dont_peek style).")
    p.add_argument("--obj-obj-rule-prob", type=float, default=-1.0, help="Override probability of 2-input obj-obj crafting rules (<0 keeps legacy).")
    p.add_argument("--no-wall-craft", action="store_true", help="Exclude SHAPE_WALL from crafting chain ingredients too.")
    p.add_argument("--push-only-prob", type=float, default=0.0, help="Stationary fraction of push-only (hold->DESTROY) crafting tasks.")
    p.add_argument("--no-frozen", action="store_true", help="Disable frozen objects (matches single-agent AdA & 0/30 Table F.1 probes).")
    p.add_argument("--trial-steps-min", type=int, default=0, help="If >0, sample per-task trial_steps uniformly in [min, max] (step 25).")
    p.add_argument("--trial-steps-max", type=int, default=0, help="Upper bound for per-task variable trial_steps.")
    p.add_argument("--pool-refresh-steps", type=int, default=0, help="Regenerate fresh stationary train pool every N env steps (0=static).")
    p.add_argument("--pool-refresh-size", type=int, default=0, help="Rolling ring-buffer slice size per refresh (0=full pool swap).")
    p.add_argument("--filter-de-hazards", action="store_true", help="Static offline Env-QD filter removing non-restraint DE player-proximity hazards before training.")
    p.add_argument("--save-interval-steps", type=int, default=0, help="Optional milestone checkpoint save interval in env steps (e.g. 2000000000).")
    p.add_argument("--init-from", type=str, default=None, help="Optional checkpoint dir/params.msgpack for warm-start bootstrapping.")
    p.add_argument("--train-pool-size", type=int, default=4096)
    p.add_argument("--eval-pool-size", type=int, default=256)
    p.add_argument("--eval-test-trials", type=int, default=8)
    p.add_argument("--reset-rnn-on-trial", action="store_true")
    p.add_argument("--no-terminate-deadend", action="store_true", help="Never terminate a trial early on dead-end traps (always run trials to full horizon).")
    p.add_argument("--no-trial-countdown", action="store_true")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--num-steps", type=int, default=128)
    p.add_argument("--total-timesteps", type=int, default=400_000_000)
    p.add_argument("--update-epochs", type=int, default=2)
    p.add_argument("--num-minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--lr-warmup-updates", type=int, default=0)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--hidden-size", type=int, default=512)
    p.add_argument("--cnn-features", type=int, default=128)
    p.add_argument("--visual-encoder", default="simba_cnn_v2", choices=("simba_cnn_v2", "simba_cnn", "nature", "impala"))
    p.add_argument("--rmsnorm", action="store_true", help="Use RMSNorm instead of LayerNorm across CNN, SimBa, Rule Attn, and Memory blocks.")
    p.add_argument("--no-bias", action="store_true", help="Disable linear/conv biases inside normalized hidden layers.")
    p.add_argument("--flash-attn", action="store_true", help="Use cuDNN FlashAttention (jax.nn.dot_product_attention) in Causal Memory blocks.")
    p.add_argument("--rule-encoder", default="mean", choices=("mean", "attn"))
    p.add_argument("--fp32-rnn", action="store_true", help="Run GRUCell carry/gates strictly in float32 to eliminate BF16 memory drift.")
    p.add_argument("--use-relative-time", action="store_true", help="Feed duration-invariant time_frac, is_trial_start, and trial_dur_norm.")
    p.add_argument("--value-mode", default="linear", choices=("linear", "symlog"))
    p.add_argument("--memory-type", default="gru", choices=("gru", "gru_attn", "transformer"))
    p.add_argument("--gate-type", default="gru", choices=("gru", "highway", "residual"))
    p.add_argument("--num-memory-layers", type=int, default=2)
    p.add_argument("--memory-heads", type=int, default=8)
    p.add_argument("--memory-ffn-mult", type=int, default=2)
    p.add_argument("--mem-len", type=int, default=400)
    p.add_argument("--eval-mem-len", type=int, default=0)
    p.add_argument("--eval-interval-updates", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="outputs/meta_rl_r1")
    p.add_argument("--run-name", default="meta_r1_simba_rl2")
    p.add_argument("--wandb-mode", default="online", choices=("online", "offline", "disabled"))
    p.add_argument("--wandb-group", default="meta-rl-v1")
    p.add_argument("--dist-coordinator", default="", help="Optional JAX distributed coordinator host:port for multi-process multi-GPU.")
    p.add_argument("--dist-num-processes", type=int, default=1, help="Number of distributed JAX processes (>1 enables jax.distributed).")
    p.add_argument("--dist-process-id", type=int, default=0, help="Rank [0..dist_num_processes-1] of this JAX process.")
    p.add_argument("--skip-final-eval", action="store_true", help="Skip 32-seed extended eval and GIF rendering (useful for fast SPS benchmarks).")
    args = p.parse_args(argv)

    if args.dist_num_processes > 1:
        if not args.dist_coordinator:
            raise ValueError("--dist-coordinator host:port is required when --dist-num-processes > 1")
        jax.distributed.initialize(
            coordinator_address=args.dist_coordinator,
            num_processes=args.dist_num_processes,
            process_id=args.dist_process_id,
        )

    cfg = MetaRLConfig(
        meta_suite=args.meta_suite,
        num_trials=args.num_trials,
        num_trials_min=args.num_trials_min,
        num_trials_max=args.num_trials_max,
        trial_steps=args.trial_steps,
        num_candidates=args.num_candidates,
        max_spawn_dist_tiles=args.max_spawn_dist,
        min_chain_len=args.min_chain_len,
        max_chain_len=args.max_chain_len,
        branch_prob=args.branch_prob,
        hiding_mode=args.hiding_mode,
        max_distractors=args.max_distractors,
        max_dead_ends=args.max_dead_ends,
        allow_wall_goals=not args.no_wall_goals,
        goal_profile=args.goal_profile,
        spawn_spread_mode=args.spawn_spread_mode,
        restraint_prob=args.restraint_prob,
        obj_obj_rule_prob=args.obj_obj_rule_prob,
        allow_wall_craft=not args.no_wall_craft,
        push_only_prob=args.push_only_prob,
        allow_frozen=not args.no_frozen,
        trial_steps_min=args.trial_steps_min,
        trial_steps_max=args.trial_steps_max,
        pool_refresh_steps=args.pool_refresh_steps,
        pool_refresh_size=args.pool_refresh_size,
        filter_de_hazards=args.filter_de_hazards,
        save_interval_steps=args.save_interval_steps,
        init_from=args.init_from,
        train_pool_size=args.train_pool_size,
        eval_pool_size=args.eval_pool_size,
        eval_test_trials=args.eval_test_trials,
        reset_rnn_on_trial=args.reset_rnn_on_trial,
        terminate_trial_on_deadend=(False if args.no_terminate_deadend else None),
        include_trial_info=not args.no_trial_countdown,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        total_timesteps=args.total_timesteps,
        update_epochs=args.update_epochs,
        num_minibatches=args.num_minibatches,
        lr=args.lr,
        lr_warmup_updates=args.lr_warmup_updates,
        weight_decay=args.weight_decay,
        ent_coef=args.ent_coef,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        hidden_size=args.hidden_size,
        cnn_features=args.cnn_features,
        visual_encoder=args.visual_encoder,
        rule_encoder=args.rule_encoder,
        fp32_rnn=args.fp32_rnn,
        use_relative_time=args.use_relative_time,
        value_mode=args.value_mode,
        memory_type=args.memory_type,
        gate_type=args.gate_type,
        num_memory_layers=args.num_memory_layers,
        memory_heads=args.memory_heads,
        memory_ffn_mult=args.memory_ffn_mult,
        mem_len=args.mem_len,
        eval_mem_len=args.eval_mem_len,
        use_rmsnorm=args.rmsnorm,
        use_bias=not args.no_bias,
        use_flash_attn=args.flash_attn,
        eval_interval_updates=args.eval_interval_updates,
        seed=args.seed,
        output_dir=args.output_dir,
        run_name=args.run_name,
        wandb_mode=args.wandb_mode,
        wandb_group=args.wandb_group,
        dist_coordinator=args.dist_coordinator,
        dist_num_processes=args.dist_num_processes,
        dist_process_id=args.dist_process_id,
        skip_final_eval=args.skip_final_eval,
    )
    run_meta_rl_training(cfg)
    if args.dist_num_processes > 1:
        jax.distributed.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
