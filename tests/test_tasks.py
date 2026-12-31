"""Comprehensive CPU unit, integration, and scripted-mechanics tests for M4.3 (`xland_jax.tasks`)."""

from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xland_jax.config import EnvConfig, PoolConfig
from xland_jax.physics.jax_backend import JAXPhysicsBackend
from xland_jax.rules import (
    apply_production_rules,
    apply_production_rules_with_masks,
    evaluate_goal,
    evaluate_predicate_matrix,
)
from xland_jax.tasks import (
    EXTRA_EXPLOIT_PROBES,
    PROBE_NAMES,
    ProbeScriptedPolicy,
    ProbeVerificationResult,
    generate_task,
    generate_task_from_topology,
    get_probe_scripted_policy,
    get_probe_task,
    list_probe_tasks,
    normalize_probe_name,
    verify_probe_task_mechanics,
)
from xland_jax.tasks.probes import _VERIFIER_JIT_CACHE, _get_verifier_fns
from xland_jax.types import (
    COLOR_BLACK,
    COLOR_PURPLE,
    COLOR_YELLOW,
    HIDDEN_OBJ_TOKENS,
    HIDDEN_PRED_TOKENS,
    PRED_HIDDEN_RULE,
    PRED_HOLD,
    PRED_NEAR,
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
    TaskSpec,
)
from xland_jax.worldgen import compute_reachability, generate_topology, world_pos_to_cell
from xland_jax.worldgen.greedy_mesh import INACTIVE_Z_SENTINEL, WALL_COLOR_RGB


def _assert_task_pytree_finite(task: TaskSpec) -> None:
    for leaf in jax.tree_util.tree_leaves(task):
        arr = np.asarray(leaf)
        if np.issubdtype(arr.dtype, np.floating):
            assert np.all(np.isfinite(arr)), f"Non-finite leaf in TaskSpec: {arr}"


# =============================================================================
# Group 0: Import Isolation & Exports
# =============================================================================
def test_zero_m2_m3_m5_module_level_import_isolation() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    tasks_dir = repo_root / "xland_jax" / "tasks"
    py_files = sorted(tasks_dir.rglob("*.py"))
    assert {p.name for p in py_files} >= {"__init__.py", "generator.py", "probes.py"}

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        # Top-level (module-scope) imports must never import physics, renderer, or env
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("xland_jax.physics"), py_file.name
                    assert not alias.name.startswith("xland_jax.renderer"), py_file.name
                    assert alias.name != "xland_jax.env", py_file.name
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith("xland_jax.physics"), py_file.name
                assert not node.module.startswith("xland_jax.renderer"), py_file.name
                assert node.module != "xland_jax.env", py_file.name

    # Subprocess check: importing xland_jax.tasks does not populate backends/renderer/env
    code = (
        "import sys, xland_jax.tasks; "
        "bad = [m for m in sys.modules if m.startswith(('xland_jax.physics.jax_backend', 'xland_jax.physics.mjx_backend', 'xland_jax.renderer', 'xland_jax.env'))]; "
        "assert not bad, f'Unexpected imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_import_does_not_initialize_jax_backend() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "nonexistent_invalid_backend"
    code = (
        "import jax._src.xla_bridge as xb; "
        "import xland_jax.tasks; "
        "import xland_jax.tasks.generator; "
        "import xland_jax.tasks.probes; "
        "assert xb._backends == {}, f'Unexpected JAX backends initialized: {xb._backends}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_tasks_package_exports() -> None:
    import xland_jax.tasks as tasks_mod

    expected = {
        "EXTRA_EXPLOIT_PROBES",
        "PROBE_NAMES",
        "ProbeScriptedPolicy",
        "ProbeVerificationResult",
        "generate_task",
        "generate_task_from_topology",
        "get_probe_scripted_policy",
        "get_probe_task",
        "list_probe_tasks",
        "normalize_probe_name",
        "verify_probe_task_mechanics",
    }
    assert expected.issubset(set(tasks_mod.__all__))
    for sym in expected:
        assert hasattr(tasks_mod, sym)


# =============================================================================
# Group 1: Appendix A.2 Procedural Task Generator
# =============================================================================
def test_generator_split_validation_raises_value_error() -> None:
    cfg = EnvConfig()
    topo = generate_topology(jax.random.PRNGKey(0), "train", cfg)
    for bad_split in ("val", "test", "INVALID", ""):
        with pytest.raises(ValueError):
            generate_task(jax.random.PRNGKey(0), split=bad_split, cfg=cfg)
        with pytest.raises(ValueError):
            generate_task_from_topology(jax.random.PRNGKey(0), topo, split=bad_split, cfg=cfg)


def test_generator_determinism_jit_and_vmap() -> None:
    cfg = EnvConfig()
    t1 = generate_task(jax.random.PRNGKey(42), "train", cfg)
    t2 = generate_task(jax.random.PRNGKey(42), "train", cfg)
    t3 = generate_task(jax.random.PRNGKey(43), "train", cfg)
    for l1, l2 in zip(jax.tree_util.tree_leaves(t1), jax.tree_util.tree_leaves(t2)):
        assert np.array_equal(np.asarray(l1), np.asarray(l2))
    assert any(
        not np.array_equal(np.asarray(l1), np.asarray(l3))
        for l1, l3 in zip(jax.tree_util.tree_leaves(t1), jax.tree_util.tree_leaves(t3))
    )

    keys = jax.random.split(jax.random.PRNGKey(99), 8)
    vmapped_fn = jax.jit(jax.vmap(lambda k: generate_task(k, "train", cfg)))
    batch = vmapped_fn(keys)
    assert batch.init_obj_pos.shape == (8, cfg.max_objects, 3)
    assert batch.init_obj_shape.shape == (8, cfg.max_objects)
    assert batch.rules.obs_rules_masked.shape == (8, cfg.max_rules, 26)
    assert batch.trial_steps.shape == (8,) and batch.trial_steps.dtype == jnp.int32
    assert batch.num_trials.shape == (8,) and batch.num_trials.dtype == jnp.int32
    _assert_task_pytree_finite(batch)

    # Also test generate_task_from_topology under vmap
    topos = jax.vmap(lambda k: generate_topology(k, "eval", cfg))(keys)
    batch_from_topo = jax.jit(
        jax.vmap(lambda k, tp: generate_task_from_topology(k, tp, "eval", cfg))
    )(keys, topos)
    assert batch_from_topo.trial_steps.shape == (8,)
    assert np.all(np.isin(np.asarray(batch_from_topo.num_trials), [1, 2, 3, 5, 8, 13]))


def test_generator_train_eval_splits_and_trial_distributions() -> None:
    cfg = EnvConfig()
    train_sigs = set()
    eval_sigs = set()
    train_trials = []
    eval_trials = []

    for i in range(16):
        tr = generate_task(jax.random.PRNGKey(i), "train", cfg)
        ev = generate_task(jax.random.PRNGKey(i), "eval", cfg)
        assert tr.trial_steps.ndim == 0 and tr.trial_steps.dtype == jnp.int32
        assert tr.num_trials.ndim == 0 and tr.num_trials.dtype == jnp.int32
        assert cfg.min_trial_steps <= int(tr.trial_steps) <= cfg.max_trial_steps
        assert cfg.min_trial_steps <= int(ev.trial_steps) <= cfg.max_trial_steps
        train_trials.append(int(tr.num_trials))
        eval_trials.append(int(ev.num_trials))
        train_sigs.add(
            np.asarray(tr.topology.grid_heights).tobytes()
            + np.asarray(tr.topology.ramp_active).tobytes()
        )
        eval_sigs.add(
            np.asarray(ev.topology.grid_heights).tobytes()
            + np.asarray(ev.topology.ramp_active).tobytes()
        )

    assert train_sigs.isdisjoint(eval_sigs)
    assert all(1 <= k <= 6 for k in train_trials)
    assert all(k in {1, 2, 3, 5, 8, 13} for k in eval_trials)


def test_generator_pool_slots_reachability_and_appendix_a2_diversity() -> None:
    cfg = EnvConfig()
    expected_slot_shapes = np.asarray(cfg.pool.slot_shapes(), dtype=np.int32)

    saw_chain_gt_1 = False
    saw_distractor = False
    saw_dead_end = False
    saw_frozen = False
    saw_full_hide = False
    saw_obj_hide = False
    saw_pred_hide = False

    for seed in range(48):
        t = generate_task(jax.random.PRNGKey(1000 + seed), "train", cfg)
        _assert_task_pytree_finite(t)

        # PoolConfig slot_shapes invariant on ALL 24 slots (including inactive)
        shp = np.asarray(t.init_obj_shape, dtype=np.int32)
        act = np.asarray(t.init_obj_active, dtype=bool)
        pos = np.asarray(t.init_obj_pos, dtype=np.float32)
        frz = np.asarray(t.init_obj_frozen, dtype=bool)
        assert np.array_equal(shp, expected_slot_shapes)
        assert 1 <= int(act.sum()) <= min(20, cfg.max_objects)
        assert np.allclose(pos[~act, 2], INACTIVE_Z_SENTINEL)

        # Per-shape slice limits
        act_shp = shp[act]
        assert int((act_shp == SHAPE_CUBE).sum()) <= cfg.pool.num_cubes
        assert int((act_shp == SHAPE_SPHERE).sum()) <= cfg.pool.num_spheres
        assert int((act_shp == SHAPE_PYRAMID).sum()) <= cfg.pool.num_pyramids
        assert int((act_shp == SHAPE_WALL).sum()) <= cfg.pool.num_walls

        # Reachability & arena bounds
        reach = np.asarray(compute_reachability(t.topology, cfg=cfg), dtype=bool)
        ax, ay = cfg.arena_size_xy
        for i in np.flatnonzero(act):
            assert 0.0 <= pos[i, 0] <= ax and 0.0 <= pos[i, 1] <= ay
            rc = np.asarray(world_pos_to_cell(pos[i], cfg=cfg), dtype=int)
            assert reach[rc[0], rc[1]], f"seed={seed}, obj={i} at {rc} unreachable"

        # Goal validity (never hidden)
        g = np.asarray(t.rules.goal, dtype=np.int32)
        assert int(g[1]) in (PRED_TOUCHING, PRED_NEAR, PRED_HOLD, PRED_SEE)
        assert int(g[2]) not in (SHAPE_HIDDEN_RULE, *HIDDEN_OBJ_TOKENS)
        assert int(g[4]) not in (SHAPE_HIDDEN_RULE, *HIDDEN_OBJ_TOKENS)

        # Chain, distractor, dead-end diversity
        r_act = np.asarray(t.rules.rule_active, dtype=bool)
        spawns = np.asarray(t.rules.rule_spawns, dtype=np.int32)
        assert t.rules.rule_consume_frozen.shape == (cfg.max_rules,)
        constructive_count = sum(
            1 for r in range(cfg.max_rules) if r_act[r] and np.any(spawns[r, :, 0] != SHAPE_NONE)
        )
        if constructive_count >= 2:
            saw_chain_gt_1 = True
        if any(r_act[r] and np.all(spawns[r, :, 0] == SHAPE_NONE) for r in range(cfg.max_rules)):
            saw_dead_end = True

        goal_types = {(int(g[2]), int(g[3])), (int(g[4]), int(g[5]))}
        col = np.asarray(t.init_obj_color, dtype=np.int32)
        for i in np.flatnonzero(act):
            if (int(shp[i]), int(col[i])) not in goal_types:
                saw_distractor = True

        # Frozen solvability check
        if np.any(frz & act):
            saw_frozen = True
        if int(g[0]) == 0 and int(g[1]) == PRED_HOLD:
            ts, tc = int(g[4]), int(g[5])
            produced = any(
                r_act[r]
                and any(
                    int(spawns[r, k, 0]) == ts and int(spawns[r, k, 1]) == tc
                    for k in range(spawns.shape[1])
                )
                for r in range(cfg.max_rules)
            )
            if not produced:
                matches = [i for i in np.flatnonzero(act) if int(shp[i]) == ts and int(col[i]) == tc]
                if matches:
                    assert any(not bool(frz[i]) for i in matches)

        # Hiding modes
        pr = np.asarray(t.rules.obs_rules_masked, dtype=np.int32)
        if np.any(pr == PRED_HIDDEN_RULE):
            saw_full_hide = True
        if np.any(np.isin(pr, HIDDEN_OBJ_TOKENS)):
            saw_obj_hide = True
        if np.any(np.isin(pr, HIDDEN_PRED_TOKENS)):
            saw_pred_hide = True

    assert saw_chain_gt_1
    assert saw_distractor
    assert saw_dead_end
    assert saw_frozen
    assert saw_full_hide
    assert saw_obj_hide
    assert saw_pred_hide


def test_generator_t0_presolved_rejection_yaw_invariant() -> None:
    cfg = EnvConfig()
    yaws = jnp.linspace(0.0, 2.0 * math.pi, 8, endpoint=False, dtype=jnp.float32)
    id_quats = jnp.broadcast_to(
        jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (cfg.max_objects, 4)
    )
    zero_vel = jnp.zeros((cfg.max_objects, 3), dtype=jnp.float32)

    @jax.jit
    def _check_8_yaws(t: TaskSpec) -> tuple[jax.Array, jax.Array]:
        phys0 = PhysicsState(
            player_pos=t.topology.spawn_pos[None, :],
            player_vel=jnp.zeros((1, 3), dtype=jnp.float32),
            obj_pos=t.init_obj_pos,
            obj_quat=id_quats,
            obj_vel=zero_vel,
            obj_angvel=zero_vel,
            backend_state=None,
        )

        def _one_yaw(y: jax.Array) -> tuple[jax.Array, jax.Array]:
            sat0 = evaluate_goal(
                t.rules,
                t.topology,
                phys0,
                t.init_obj_shape,
                t.init_obj_color,
                t.init_obj_active,
                y,
                jnp.float32(0.0),
                jnp.int32(-1),
                cfg,
            )
            p1, act1, col1, _, held1 = apply_production_rules(
                t.rules,
                t.topology,
                phys0,
                t.init_obj_shape,
                t.init_obj_color,
                t.init_obj_active,
                t.init_obj_frozen,
                jnp.int32(-1),
                y,
                jnp.float32(0.0),
                cfg,
            )
            sat1 = evaluate_goal(
                t.rules,
                t.topology,
                p1,
                t.init_obj_shape,
                col1,
                act1,
                y,
                jnp.float32(0.0),
                held1,
                cfg,
            )
            return sat0, sat1

        return jax.vmap(_one_yaw)(yaws)

    for seed in range(24):
        t = generate_task(jax.random.PRNGKey(200 + seed), "train", cfg)
        sat0_arr, sat1_arr = _check_8_yaws(t)
        assert not bool(jnp.any(sat0_arr)), f"seed={200 + seed} pre-solved at t=0"
        assert not bool(jnp.any(sat1_arr)), f"seed={200 + seed} solved after 1 rule step"


def test_generator_custom_small_pool_config() -> None:
    small_pool = PoolConfig(num_cubes=2, num_spheres=2, num_pyramids=1, num_walls=1)
    cfg = EnvConfig(pool=small_pool)
    t = generate_task(jax.random.PRNGKey(7), "train", cfg)
    _assert_task_pytree_finite(t)
    assert np.array_equal(
        np.asarray(t.init_obj_shape, dtype=np.int32),
        np.asarray(cfg.pool.slot_shapes(), dtype=np.int32),
    )
    assert 1 <= int(np.asarray(t.init_obj_active).sum()) <= cfg.max_objects

    # Tiny (1, 1, 1, 1) and single-slot (1, 0, 0, 0) pools must also produce finite slot-compliant tasks
    for tiny_pool in (
        PoolConfig(num_cubes=1, num_spheres=1, num_pyramids=1, num_walls=1, max_rules=4),
        PoolConfig(num_cubes=1, num_spheres=0, num_pyramids=0, num_walls=0, max_rules=4),
    ):
        tiny_cfg = EnvConfig(pool=tiny_pool)
        t_tiny = generate_task(jax.random.PRNGKey(11), "train", tiny_cfg)
        _assert_task_pytree_finite(t_tiny)
        assert np.array_equal(
            np.asarray(t_tiny.init_obj_shape, dtype=np.int32),
            np.asarray(tiny_cfg.pool.slot_shapes(), dtype=np.int32),
        )
        assert 1 <= int(np.asarray(t_tiny.init_obj_active).sum()) <= tiny_cfg.max_objects

    # Verify cap==1 tiny pool (1, 1, 1, 1) never drops same-shape 2-input goal objects (incl. PRNGKey(99999) idx 30, 120)
    cap1_cfg = EnvConfig(
        pool=PoolConfig(num_cubes=1, num_spheres=1, num_pyramids=1, num_walls=1, max_rules=4)
    )
    keys_99999 = jax.random.split(jax.random.PRNGKey(99999), 128)
    cap1_batch = jax.jit(jax.vmap(lambda k: generate_task(k, "train", cap1_cfg)))(keys_99999)
    act_b = np.asarray(cap1_batch.init_obj_active, dtype=bool)
    shp_b = np.asarray(cap1_batch.init_obj_shape, dtype=np.int32)
    col_b = np.asarray(cap1_batch.init_obj_color, dtype=np.int32)
    goal_b = np.asarray(cap1_batch.rules.goal, dtype=np.int32)
    ra_b = np.asarray(cap1_batch.rules.rule_active, dtype=bool)
    rc_b = np.asarray(cap1_batch.rules.rule_cond, dtype=np.int32)
    rs_b = np.asarray(cap1_batch.rules.rule_spawns, dtype=np.int32)

    for idx in range(128):
        avail = {(int(shp_b[idx, i]), int(col_b[idx, i])) for i in np.flatnonzero(act_b[idx])}
        changed = True
        while changed:
            changed = False
            for r in range(cap1_cfg.max_rules):
                if not ra_b[idx, r]:
                    continue
                cond = rc_b[idx, r]
                ok = (int(cond[4]), int(cond[5])) in avail and (
                    int(cond[2]) == SHAPE_PLAYER or (int(cond[2]), int(cond[3])) in avail
                )
                if ok:
                    for k in range(rs_b.shape[2]):
                        sp_s = int(rs_b[idx, r, k, 0])
                        if sp_s != SHAPE_NONE:
                            nt = (sp_s, int(rs_b[idx, r, k, 1]))
                            if nt not in avail:
                                avail.add(nt)
                                changed = True
        g = goal_b[idx]
        if int(g[2]) != SHAPE_PLAYER:
            # With cap==1 per shape, 2-object goals must never require two objects of the same shape
            assert int(g[2]) != int(g[4]), f"idx={idx} goal={g.tolist()} picked same shape under cap==1"
            assert (int(g[2]), int(g[3])) in avail, f"idx={idx} missing LHS goal object {g.tolist()}"
        assert (int(g[4]), int(g[5])) in avail, f"idx={idx} missing RHS goal object {g.tolist()}"


def test_generator_step0_no_rule_selffiring_and_chain_type_isolation(
    shared_backend: JAXPhysicsBackend,
) -> None:
    """Regression test for Challenger 1: 0/128 step-0 rule firings, train[56] chain root preserved,
    and zero overlap between distractor initial types and intermediate chain outputs or goal types."""
    cfg = EnvConfig()
    backend = shared_backend
    keys = jax.random.split(jax.random.PRNGKey(0), 64)
    train_batch = jax.jit(jax.vmap(lambda k: generate_task(k, "train", cfg)))(keys)
    eval_batch = jax.jit(jax.vmap(lambda k: generate_task(k, "eval", cfg)))(keys)

    yaws_16 = jnp.linspace(0.0, 2.0 * math.pi, 16, endpoint=False, dtype=jnp.float32)
    idle_action = jnp.array([0, 0, 2, 1, 0, 0], dtype=jnp.int32)
    id_quats = jnp.broadcast_to(
        jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (cfg.max_objects, 4)
    )
    zero_vel = jnp.zeros((cfg.max_objects, 3), dtype=jnp.float32)

    @jax.jit
    def _check_batch_16_yaws(batch: TaskSpec) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        def _check_one(t: TaskSpec) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            p0 = PhysicsState(
                player_pos=t.topology.spawn_pos[None, :],
                player_vel=jnp.zeros((1, 3), dtype=jnp.float32),
                obj_pos=t.init_obj_pos,
                obj_quat=id_quats,
                obj_vel=zero_vel,
                obj_angvel=zero_vel,
                backend_state=None,
            )
            p1, h1, _, _, cmat = backend.step_physics(
                p0,
                t,
                t.init_obj_active,
                t.init_obj_frozen,
                jnp.float32(0.0),
                jnp.float32(0.0),
                idle_action,
                jnp.int32(-1),
                cfg,
            )

            def _one_yaw(y: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                sat0 = evaluate_goal(
                    t.rules,
                    t.topology,
                    p0,
                    t.init_obj_shape,
                    t.init_obj_color,
                    t.init_obj_active,
                    y,
                    jnp.float32(0.0),
                    jnp.int32(-1),
                    cfg,
                )
                _, _, _, _, _, dm0, sm0 = apply_production_rules_with_masks(
                    t.rules,
                    t.topology,
                    p0,
                    t.init_obj_shape,
                    t.init_obj_color,
                    t.init_obj_active,
                    t.init_obj_frozen,
                    jnp.int32(-1),
                    y,
                    jnp.float32(0.0),
                    cfg=cfg,
                )
                _, _, _, _, _, dm1, sm1 = apply_production_rules_with_masks(
                    t.rules,
                    t.topology,
                    p1,
                    t.init_obj_shape,
                    t.init_obj_color,
                    t.init_obj_active,
                    t.init_obj_frozen,
                    h1,
                    y,
                    jnp.float32(0.0),
                    cfg=cfg,
                    contact_dist_matrix=cmat,
                )
                sat1 = evaluate_goal(
                    t.rules,
                    t.topology,
                    p1,
                    t.init_obj_shape,
                    t.init_obj_color,
                    t.init_obj_active,
                    y,
                    jnp.float32(0.0),
                    h1,
                    cfg,
                    contact_dist_matrix=cmat,
                )
                return sat0, sat1, jnp.any(dm0) | jnp.any(sm0), jnp.any(dm1) | jnp.any(sm1)

            s0, s1, f0, f1 = jax.vmap(_one_yaw)(yaws_16)
            return jnp.any(s0), jnp.any(s1), jnp.any(f0), jnp.any(f1)

        return jax.vmap(_check_one)(batch)

    for split_name, batch in (("train", train_batch), ("eval", eval_batch)):
        s0_b, s1_b, f0_b, f1_b = _check_batch_16_yaws(batch)
        assert not bool(jnp.any(s0_b)), f"{split_name} t=0 pre-solved indices: {np.flatnonzero(np.asarray(s0_b))}"
        assert not bool(jnp.any(s1_b)), f"{split_name} step-0 solved indices: {np.flatnonzero(np.asarray(s1_b))}"
        assert not bool(jnp.any(f0_b)), f"{split_name} t=0 rule-fired indices: {np.flatnonzero(np.asarray(f0_b))}"
        assert not bool(jnp.any(f1_b)), f"{split_name} step-0 IDLE rule-fired indices: {np.flatnonzero(np.asarray(f1_b))}"

        # Verify distractor initial types never overlap with intermediate chain outputs or goal types
        act_arr = np.asarray(batch.init_obj_active, dtype=bool)
        shp_arr = np.asarray(batch.init_obj_shape, dtype=np.int32)
        col_arr = np.asarray(batch.init_obj_color, dtype=np.int32)
        goal_arr = np.asarray(batch.rules.goal, dtype=np.int32)
        r_act_arr = np.asarray(batch.rules.rule_active, dtype=bool)
        r_cond_arr = np.asarray(batch.rules.rule_cond, dtype=np.int32)
        r_spawns_arr = np.asarray(batch.rules.rule_spawns, dtype=np.int32)

        for idx in range(64):
            init_types_list = [
                (int(shp_arr[idx, i]), int(col_arr[idx, i]))
                for i in np.flatnonzero(act_arr[idx])
            ]
            init_types_set = set(init_types_list)

            g = goal_arr[idx]
            goal_types = {(int(g[4]), int(g[5]))}
            if int(g[2]) != SHAPE_PLAYER:
                goal_types.add((int(g[2]), int(g[3])))

            spawn_types = set()
            chain_input_types = set()
            for r in range(cfg.max_rules):
                if not r_act_arr[idx, r]:
                    continue
                r_has_spawn = any(int(r_spawns_arr[idx, r, k, 0]) != SHAPE_NONE for k in range(r_spawns_arr.shape[2]))
                for k in range(r_spawns_arr.shape[2]):
                    sp_s = int(r_spawns_arr[idx, r, k, 0])
                    if sp_s != SHAPE_NONE:
                        spawn_types.add((sp_s, int(r_spawns_arr[idx, r, k, 1])))
                if r_has_spawn:
                    chain_input_types.add((int(r_cond_arr[idx, r, 4]), int(r_cond_arr[idx, r, 5])))
                    if int(r_cond_arr[idx, r, 2]) != SHAPE_PLAYER:
                        chain_input_types.add((int(r_cond_arr[idx, r, 2]), int(r_cond_arr[idx, r, 3])))

            assert init_types_set.isdisjoint(spawn_types), (
                f"{split_name}[{idx}] initial objects {init_types_set & spawn_types} overlap with rule spawns {spawn_types}"
            )
            # Goal and spawned types are never duplicated at t=0; initial chain ingredients allow 1-2 copies
            for t_pair in init_types_set:
                cnt = init_types_list.count(t_pair)
                if cnt > 1:
                    assert t_pair not in (goal_types | spawn_types), (
                        f"{split_name}[{idx}] duplicated protected goal/spawn type {t_pair} at t=0"
                    )
                    if t_pair in chain_input_types:
                        assert cnt <= 2, (
                            f"{split_name}[{idx}] chain ingredient {t_pair} has {cnt} > 2 copies at t=0"
                        )

    # Specifically verify PRNGKey(0) split 64 train[56] preserves all initial objects / chain root on step 0
    t56 = jax.tree_util.tree_map(lambda x: x[56], train_batch)
    p0_56 = backend.init_physics(t56, cfg)
    p1_56, h1_56, _, _, cmat_56 = backend.step_physics(
        p0_56, t56, t56.init_obj_active, t56.init_obj_frozen,
        jnp.float32(0.0), jnp.float32(0.0), idle_action, jnp.int32(-1), cfg,
    )
    _, act_56_after, _, _, _, dm_56, sm_56 = apply_production_rules_with_masks(
        t56.rules, t56.topology, p1_56, t56.init_obj_shape, t56.init_obj_color,
        t56.init_obj_active, t56.init_obj_frozen, h1_56, jnp.float32(0.0), jnp.float32(0.0),
        cfg=cfg, contact_dist_matrix=cmat_56,
    )
    assert not bool(jnp.any(dm_56)) and not bool(jnp.any(sm_56))
    assert np.array_equal(np.asarray(act_56_after), np.asarray(t56.init_obj_active))


def test_generator_rule_graph_diversity_upgrades() -> None:
    """Verify multi-spawns (1-3), branching 2-subchain DAGs, intermediate dead-ends,
    PRED_SEE rules/dead-ends, multi-copy initial ingredients, and forward solvability."""
    cfg = EnvConfig()
    saw_multi_spawn_2 = False
    saw_multi_spawn_3 = False
    saw_branching_dag = False
    saw_intermediate_dead_end = False
    saw_pred_see_rule = False
    saw_pred_see_dead_end = False
    saw_multicopy_ingredient = False

    for seed in range(64):
        t = generate_task(jax.random.PRNGKey(5000 + seed), "train", cfg)
        _assert_task_pytree_finite(t)

        ra = np.asarray(t.rules.rule_active, dtype=bool)
        rc = np.asarray(t.rules.rule_cond, dtype=np.int32)
        rs = np.asarray(t.rules.rule_spawns, dtype=np.int32)
        act = np.asarray(t.init_obj_active, dtype=bool)
        shp = np.asarray(t.init_obj_shape, dtype=np.int32)
        col = np.asarray(t.init_obj_color, dtype=np.int32)
        g = np.asarray(t.rules.goal, dtype=np.int32)

        init_list = [(int(shp[i]), int(col[i])) for i in np.flatnonzero(act)]
        init_set = set(init_list)
        goal_set = {(int(g[4]), int(g[5]))}
        if int(g[2]) != SHAPE_PLAYER:
            goal_set.add((int(g[2]), int(g[3])))

        # 1. Multi-spawns (1..3 outputs) & PRED_SEE rules
        crafted_types: set[tuple[int, int]] = set()
        chain_inputs: set[tuple[int, int]] = set()
        produced_by: dict[tuple[int, int], set[int]] = {}
        for r in range(cfg.max_rules):
            if not ra[r]:
                continue
            sp_list = [
                (int(rs[r, k, 0]), int(rs[r, k, 1]))
                for k in range(cfg.max_spawns_per_rule)
                if int(rs[r, k, 0]) != SHAPE_NONE
            ]
            # Never exceed 3 outputs per rule
            assert len(sp_list) <= min(3, cfg.max_spawns_per_rule)
            if len(sp_list) >= 2:
                saw_multi_spawn_2 = True
            if len(sp_list) >= 3:
                saw_multi_spawn_3 = True
            if int(rc[r, 1]) == PRED_SEE:
                saw_pred_see_rule = True
            if sp_list:
                for tp in sp_list:
                    crafted_types.add(tp)
                    produced_by.setdefault(tp, set()).add(r)
                chain_inputs.add((int(rc[r, 4]), int(rc[r, 5])))
                if int(rc[r, 2]) != SHAPE_PLAYER:
                    chain_inputs.add((int(rc[r, 2]), int(rc[r, 3])))

        # 2. Branching 2-subchain crafting DAG: two distinct sub-rules produce distinct X, Y combined into Z
        for r in range(cfg.max_rules):
            if not ra[r] or int(rs[r, 0, 0]) == SHAPE_NONE:
                continue
            if int(rc[r, 2]) != SHAPE_PLAYER:
                lhs = (int(rc[r, 2]), int(rc[r, 3]))
                rhs = (int(rc[r, 4]), int(rc[r, 5]))
                if lhs != rhs and lhs not in init_set and rhs not in init_set:
                    prods_l = produced_by.get(lhs, set()) - {r}
                    prods_r = produced_by.get(rhs, set()) - {r}
                    if prods_l and prods_r and any(pl != pr for pl in prods_l for pr in prods_r):
                        saw_branching_dag = True

        # 3. Intermediate-crafted dead-ends & PRED_SEE dead-end triggers
        for r in range(cfg.max_rules):
            if not ra[r]:
                continue
            sp_cnt = sum(
                1 for k in range(cfg.max_spawns_per_rule) if int(rs[r, k, 0]) != SHAPE_NONE
            )
            if sp_cnt == 0:
                rhs = (int(rc[r, 4]), int(rc[r, 5]))
                lhs = (int(rc[r, 2]), int(rc[r, 3])) if int(rc[r, 2]) != SHAPE_PLAYER else None
                if (rhs in crafted_types and rhs not in init_set) or (
                    lhs is not None and lhs in crafted_types and lhs not in init_set
                ):
                    saw_intermediate_dead_end = True
                if int(rc[r, 1]) == PRED_SEE:
                    saw_pred_see_dead_end = True

        # 4. Multi-copy initial ingredients (1-2 copies)
        for tp in chain_inputs & init_set:
            if tp not in goal_set:
                cnt = init_list.count(tp)
                assert 1 <= cnt <= 2
                if cnt == 2:
                    saw_multicopy_ingredient = True

        # 5. Forward reachability: all goal types must be reachable from init_set via active rules
        avail = set(init_set)
        changed = True
        while changed:
            changed = False
            for r in range(cfg.max_rules):
                if not ra[r]:
                    continue
                ok = (int(rc[r, 4]), int(rc[r, 5])) in avail and (
                    int(rc[r, 2]) == SHAPE_PLAYER or (int(rc[r, 2]), int(rc[r, 3])) in avail
                )
                if ok:
                    for k in range(cfg.max_spawns_per_rule):
                        sp_s = int(rs[r, k, 0])
                        if sp_s != SHAPE_NONE:
                            nt = (sp_s, int(rs[r, k, 1]))
                            if nt not in avail:
                                avail.add(nt)
                                changed = True
        for gt in goal_set:
            assert gt in avail, f"seed={5000 + seed} goal type {gt} unreachable via rules"

    assert saw_multi_spawn_2, "Expected at least one rule with >=2 spawns across 64 tasks"
    assert saw_multi_spawn_3, "Expected at least one rule with 3 spawns across 64 tasks"
    assert saw_branching_dag, "Expected at least one branching 2-subchain DAG across 64 tasks"
    assert saw_intermediate_dead_end, "Expected at least one intermediate-crafted dead-end rule"
    assert saw_pred_see_rule, "Expected at least one PRED_SEE rule across 64 tasks"
    assert saw_pred_see_dead_end, "Expected at least one PRED_SEE dead-end rule across 64 tasks"
    assert saw_multicopy_ingredient, "Expected at least one task with 2 copies of an initial ingredient"

    # Also verify explicit max_spawns_per_rule=3 pool config produces valid multi-spawns
    cfg3 = EnvConfig(pool=PoolConfig(max_spawns_per_rule=3))
    saw_multi_cfg3 = False
    for seed in range(16):
        t3 = generate_task(jax.random.PRNGKey(7000 + seed), "train", cfg3)
        _assert_task_pytree_finite(t3)
        assert t3.rules.rule_spawns.shape == (cfg3.max_rules, 3, 2)
        ra3 = np.asarray(t3.rules.rule_active, dtype=bool)
        rs3 = np.asarray(t3.rules.rule_spawns, dtype=np.int32)
        for r in range(cfg3.max_rules):
            if ra3[r] and int((rs3[r, :, 0] != SHAPE_NONE).sum()) >= 2:
                saw_multi_cfg3 = True
    assert saw_multi_cfg3, "Expected multi-spawn rules under max_spawns_per_rule=3"


def test_generator_no_dead_end_hold_cospawn_or_player_spawn_traps() -> None:
    """Dead-end rules must never block PRED_HOLD, self-destruct co-spawns, or vaporize player-spawns."""
    cfg = EnvConfig()
    for seed in range(64):
        task = generate_task(jax.random.PRNGKey(seed), "train", cfg)
        ra = np.asarray(task.rules.rule_active, dtype=bool)
        rc = np.asarray(task.rules.rule_cond, dtype=np.int32)
        rs = np.asarray(task.rules.rule_spawns, dtype=np.int32)
        g = np.asarray(task.rules.goal, dtype=np.int32)

        # Collect co-spawned pairs, player-proximal spawned types, and required hold targets
        cospawn_pairs: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        player_spawned: set[tuple[int, int]] = set()
        hold_targets: set[tuple[int, int]] = set()
        constructive_indices: set[int] = set()

        if int(g[0]) == 0 and int(g[1]) == PRED_HOLD:
            hold_targets.add((int(g[4]), int(g[5])))

        for ri in np.flatnonzero(ra):
            sp_list = [
                (int(rs[ri, k, 0]), int(rs[ri, k, 1]))
                for k in range(rs.shape[1])
                if int(rs[ri, k, 0]) != SHAPE_NONE
            ]
            if sp_list:
                constructive_indices.add(int(ri))
                for i in range(len(sp_list)):
                    for j in range(i + 1, len(sp_list)):
                        cospawn_pairs.add((sp_list[i], sp_list[j]))
                        cospawn_pairs.add((sp_list[j], sp_list[i]))
                if int(rc[ri, 2]) == SHAPE_PLAYER and int(rc[ri, 1]) in (
                    PRED_HOLD,
                    PRED_NEAR,
                    PRED_TOUCHING,
                ):
                    for sp in sp_list:
                        player_spawned.add(sp)
                if int(rc[ri, 2]) == SHAPE_PLAYER and int(rc[ri, 1]) == PRED_HOLD:
                    hold_targets.add((int(rc[ri, 4]), int(rc[ri, 5])))

        # Check all non-constructive (dead-end / distractor-spawn) rules
        for ri in np.flatnonzero(ra):
            if int(ri) in constructive_indices:
                continue
            dp = int(rc[ri, 1])
            s1, c1, s2, c2 = int(rc[ri, 2]), int(rc[ri, 3]), int(rc[ri, 4]), int(rc[ri, 5])
            if s1 == SHAPE_PLAYER and dp in (PRED_NEAR, PRED_TOUCHING):
                assert (s2, c2) not in hold_targets, (
                    f"seed={seed}: dead-end rule {ri} blocks required hold(Player, {(s2, c2)})"
                )
                assert (s2, c2) not in player_spawned, (
                    f"seed={seed}: dead-end rule {ri} vaporizes player-spawned {(s2, c2)}"
                )
            elif s1 != SHAPE_PLAYER and dp in (PRED_SEE, PRED_NEAR, PRED_TOUCHING):
                assert ((s1, c1), (s2, c2)) not in cospawn_pairs, (
                    f"seed={seed}: dead-end rule {ri} immediately self-destructs co-spawned pair"
                )
            # On negated goals with a multi-step catalyst chain, extra dead-end rules must not
            # directly consume a goal type (creating a 1-step winning shortcut).
            if int(g[0]) == 1 and len(constructive_indices) >= 1:
                goal_types = {(int(g[4]), int(g[5]))}
                if int(g[2]) != SHAPE_PLAYER:
                    goal_types.add((int(g[2]), int(g[3])))
                # Rule slot L-1 is the intentional catalyst annihilation rule; slots >= L are dead-ends
                if int(ri) > len(constructive_indices):
                    assert (s2, c2) not in goal_types and (
                        s1 == SHAPE_PLAYER or (s1, c1) not in goal_types
                    ), f"seed={seed}: dead-end rule {ri} creates 1-step shortcut on negated goal"


# =============================================================================
# Group 2: Table F.1 Probe Catalogue, Aliases & Static Contracts
# =============================================================================
def test_probe_catalogue_aliases_and_unknown_error() -> None:
    names = list_probe_tasks()
    assert len(names) == 30
    assert len(set(names)) == 30
    assert "3_spheres_jumbled" in names

    alias_pairs = [
        ("Don't act", "dont_act"),
        ("Don't peek", "dont_peek"),
        ("Push, don't lift", "push_dont_lift"),
        ("Wrong pair disappears", "wrong_pair_disappears"),
        ("Three spheres jumbled", "3_spheres_jumbled"),
        ("3 spheres jumbled", "3_spheres_jumbled"),
        ("Same signature: match colours", "same_signature_match_colours"),
        ("Object permanence: yellow cube", "object_permanence_yellow_cube"),
        ("Object permanence: black cube", "object_permanence_black_cube"),
    ]
    for raw, canonical in alias_pairs:
        assert normalize_probe_name(raw) == canonical
        t = get_probe_task(raw)
        assert isinstance(t, TaskSpec)

    with pytest.raises((KeyError, ValueError)):
        get_probe_task("nonexistent_probe_xyz_12345")


def test_all_30_probes_contracts_reachability_wall_color_and_t0_state() -> None:
    cfg = EnvConfig()
    expected_slot_shapes = np.asarray(cfg.pool.slot_shapes(), dtype=np.int32)
    id_quats = jnp.broadcast_to(
        jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (cfg.max_objects, 4)
    )
    zero_vel = jnp.zeros((cfg.max_objects, 3), dtype=jnp.float32)

    for name in PROBE_NAMES:
        t = get_probe_task(name, cfg)
        _assert_task_pytree_finite(t)
        assert t.trial_steps.ndim == 0 and t.trial_steps.dtype == jnp.int32
        assert t.num_trials.ndim == 0 and t.num_trials.dtype == jnp.int32
        assert np.array_equal(np.asarray(t.init_obj_shape, dtype=np.int32), expected_slot_shapes)

        act = np.asarray(t.init_obj_active, dtype=bool)
        pos = np.asarray(t.init_obj_pos, dtype=np.float32)
        shp = np.asarray(t.init_obj_shape, dtype=np.int32)[act]
        assert 1 <= int(act.sum()) <= 20
        assert int((shp == SHAPE_CUBE).sum()) <= cfg.pool.num_cubes
        assert int((shp == SHAPE_SPHERE).sum()) <= cfg.pool.num_spheres
        assert int((shp == SHAPE_PYRAMID).sum()) <= cfg.pool.num_pyramids
        assert int((shp == SHAPE_WALL).sum()) <= cfg.pool.num_walls
        assert np.allclose(pos[~act, 2], INACTIVE_Z_SENTINEL)

        # Verify wall boxes carry non-zero color (WALL_COLOR_RGB)
        box_act = np.asarray(t.topology.box_active, dtype=bool)
        box_col = np.asarray(t.topology.box_color, dtype=np.float32)
        for b in np.flatnonzero(box_act):
            if np.allclose(box_col[b], WALL_COLOR_RGB, atol=1e-4) or np.sum(np.abs(box_col[b])) > 1e-4:
                continue
            pytest.fail(f"Probe {name} box {b} has zero box_color")

        # Reachability from spawn_pos
        reach = np.asarray(compute_reachability(t.topology, cfg=cfg), dtype=bool)
        for i in np.flatnonzero(act):
            rc = np.asarray(world_pos_to_cell(pos[i], cfg=cfg), dtype=int)
            assert reach[rc[0], rc[1]], f"Probe {name} obj {i} at {rc} unreachable"

        # t=0 goal check
        phys0 = PhysicsState(
            player_pos=t.topology.spawn_pos[None, :],
            player_vel=jnp.zeros((1, 3), dtype=jnp.float32),
            obj_pos=t.init_obj_pos,
            obj_quat=id_quats,
            obj_vel=zero_vel,
            obj_angvel=zero_vel,
            backend_state=None,
        )
        sat0 = bool(
            evaluate_goal(
                t.rules,
                t.topology,
                phys0,
                t.init_obj_shape,
                t.init_obj_color,
                t.init_obj_active,
                jnp.float32(0.0),
                jnp.float32(0.0),
                jnp.int32(-1),
                cfg,
            )
        )
        if name in ("dont_act", "dont_peek"):
            assert sat0 is True, f"{name} must start pre-solved at t=0"
        else:
            assert sat0 is False, f"{name} must NOT start pre-solved at t=0"


def test_probe_specific_invariants() -> None:
    cfg = EnvConfig()
    id_quats = jnp.broadcast_to(
        jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (cfg.max_objects, 4)
    )
    zero_vel = jnp.zeros((cfg.max_objects, 3), dtype=jnp.float32)

    # 1. 4 same_signature_* probes share layout, goal, obs_rules_masked, trial metadata; distinct rules
    ss_names = [n for n in list_probe_tasks() if n.startswith("same_signature_")]
    assert len(ss_names) == 4
    ss_tasks = [get_probe_task(n, cfg) for n in ss_names]
    ref = ss_tasks[0]
    for other in ss_tasks[1:]:
        assert np.array_equal(np.asarray(ref.topology.grid_heights), np.asarray(other.topology.grid_heights))
        assert np.array_equal(np.asarray(ref.init_obj_shape), np.asarray(other.init_obj_shape))
        assert np.array_equal(np.asarray(ref.init_obj_color), np.asarray(other.init_obj_color))
        assert np.allclose(np.asarray(ref.init_obj_pos), np.asarray(other.init_obj_pos), atol=1e-5)
        assert np.array_equal(np.asarray(ref.rules.goal), np.asarray(other.rules.goal))
        assert np.array_equal(np.asarray(ref.rules.obs_rules_masked), np.asarray(other.rules.obs_rules_masked))
        assert int(ref.trial_steps) == int(other.trial_steps)
        assert int(ref.num_trials) == int(other.num_trials)
    gt_sigs = {
        np.asarray(t.rules.rule_cond).tobytes() + np.asarray(t.rules.rule_spawns).tobytes()
        for t in ss_tasks
    }
    assert len(gt_sigs) == 4

    # 2. 2 object_permanence_* probes share layout & initial objects; both cubes visible at t=0 yaw=0
    op_y = get_probe_task("object_permanence_yellow_cube", cfg)
    op_b = get_probe_task("object_permanence_black_cube", cfg)
    assert np.array_equal(np.asarray(op_y.init_obj_shape), np.asarray(op_b.init_obj_shape))
    assert np.array_equal(np.asarray(op_y.init_obj_color), np.asarray(op_b.init_obj_color))
    assert np.allclose(np.asarray(op_y.init_obj_pos), np.asarray(op_b.init_obj_pos), atol=1e-5)
    assert int(op_y.rules.goal[5]) == COLOR_YELLOW
    assert int(op_b.rules.goal[5]) == COLOR_BLACK
    # Yellow at -Y (right), Black at +Y (left)
    assert float(op_y.init_obj_pos[0, 1]) < float(op_y.topology.spawn_pos[1])
    assert float(op_y.init_obj_pos[1, 1]) > float(op_y.topology.spawn_pos[1])
    phys_op = PhysicsState(
        player_pos=op_y.topology.spawn_pos[None, :],
        player_vel=jnp.zeros((1, 3), dtype=jnp.float32),
        obj_pos=op_y.init_obj_pos,
        obj_quat=id_quats,
        obj_vel=zero_vel,
        obj_angvel=zero_vel,
        backend_state=None,
    )
    for c_tok in (COLOR_YELLOW, COLOR_BLACK):
        sat, _ = evaluate_predicate_matrix(
            jnp.array([0, PRED_SEE, SHAPE_PLAYER, 0, SHAPE_CUBE, c_tok], dtype=jnp.int32),
            op_y.topology,
            phys_op,
            op_y.init_obj_shape,
            op_y.init_obj_color,
            op_y.init_obj_active,
            jnp.float32(0.0),
            jnp.float32(0.0),
            jnp.int32(-1),
            cfg,
        )
        assert bool(sat)

    # 3. dont_peek pitch sign & t=0 FOV exclusion across all yaws
    dp = get_probe_task("dont_peek", cfg)
    phys_dp = PhysicsState(
        player_pos=dp.topology.spawn_pos[None, :],
        player_vel=jnp.zeros((1, 3), dtype=jnp.float32),
        obj_pos=dp.init_obj_pos,
        obj_quat=id_quats,
        obj_vel=zero_vel,
        obj_angvel=zero_vel,
        backend_state=None,
    )
    cond_see_yc = jnp.array([0, PRED_SEE, SHAPE_PLAYER, 0, SHAPE_CUBE, COLOR_YELLOW], dtype=jnp.int32)
    for yaw in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False):
        s0, _ = evaluate_predicate_matrix(
            cond_see_yc, dp.topology, phys_dp, dp.init_obj_shape, dp.init_obj_color, dp.init_obj_active,
            jnp.float32(yaw), jnp.float32(0.0), jnp.int32(-1), cfg,
        )
        assert not bool(s0)
        s_up, _ = evaluate_predicate_matrix(
            cond_see_yc, dp.topology, phys_dp, dp.init_obj_shape, dp.init_obj_color, dp.init_obj_active,
            jnp.float32(yaw), jnp.float32(math.radians(60.0)), jnp.int32(-1), cfg,
        )
        assert not bool(s_up)
    s_down, _ = evaluate_predicate_matrix(
        cond_see_yc, dp.topology, phys_dp, dp.init_obj_shape, dp.init_obj_color, dp.init_obj_active,
        jnp.float32(0.0), jnp.float32(math.radians(-45.0)), jnp.int32(-1), cfg,
    )
    assert bool(s_down)

    # 4. 3_spheres_jumbled duration & trials
    sj = get_probe_task("3_spheres_jumbled", cfg)
    assert int(sj.trial_steps) == cfg.min_trial_steps == 75
    assert int(sj.num_trials) == 6

    # 5. small_workstation plateau drop-off
    sw = get_probe_task("small_workstation", cfg)
    gh = np.asarray(sw.topology.grid_heights, dtype=np.int32)
    assert int(gh.min()) < int(gh.max())
    assert int(np.asarray(sw.init_obj_active).sum()) == 8

    # 6. wrong_pair_disappears dead-end + hiding; push_dont_lift PRED_HOLD rule
    wpd = get_probe_task("wrong_pair_disappears", cfg)
    assert int(np.asarray(wpd.rules.rule_active).sum()) >= 2
    assert np.any(np.asarray(wpd.rules.obs_rules_masked) == PRED_HIDDEN_RULE)
    pdl = get_probe_task("push_dont_lift", cfg)
    assert any(
        bool(pdl.rules.rule_active[r]) and int(pdl.rules.rule_cond[r, 1]) == PRED_HOLD
        for r in range(cfg.max_rules)
    )

    # 7. pyramid_in_a_haystack adaptive PoolConfig (default num_cubes=7 vs exact Fig. B.2 num_cubes=9, num_pyramids=6)
    pih_default = get_probe_task("pyramid_in_a_haystack", cfg)
    assert int(np.asarray(pih_default.init_obj_active).sum()) == 17
    cfg9 = EnvConfig(pool=PoolConfig(num_cubes=9, num_spheres=7, num_pyramids=6, num_walls=2))
    pih_9 = get_probe_task("pyramid_in_a_haystack", cfg9)
    act9 = np.asarray(pih_9.init_obj_active, dtype=bool)
    shp9 = np.asarray(pih_9.init_obj_shape, dtype=np.int32)[act9]
    assert int((shp9 == SHAPE_CUBE).sum()) == 9
    assert int((shp9 == SHAPE_SPHERE).sum()) == 7
    assert int((shp9 == SHAPE_PYRAMID).sum()) == 4


@pytest.fixture(scope="module")
def shared_backend() -> JAXPhysicsBackend:
    return JAXPhysicsBackend(cfg=EnvConfig())


# =============================================================================
# Group 3: Closed-Loop Scripted Mechanics Verification (All 30 + Anti-Oracles)
# =============================================================================
def test_all_30_probes_pass_scripted_mechanics_verification(
    shared_backend: JAXPhysicsBackend,
) -> None:
    cfg = EnvConfig()
    for name in PROBE_NAMES:
        res = verify_probe_task_mechanics(name, backend=shared_backend, cfg=cfg, rng_seed=0)
        assert isinstance(res, ProbeVerificationResult)
        assert res.solved, f"Probe {name} failed scripted verification: {res}"
        assert res.total_reward > 0.0
        if name in ("dont_act", "dont_peek"):
            assert res.total_reward >= 0.85 * int(get_probe_task(name, cfg).trial_steps) * cfg.dt_agent


def test_probe_negative_anti_oracle_checks(
    shared_backend: JAXPhysicsBackend,
) -> None:
    cfg = EnvConfig()
    backend = shared_backend
    step_jit, rules_jit, goal_jit = _get_verifier_fns(backend, cfg)

    # 1. dont_act: walking into yellow cube triggers touch(player, Y-Cube)->[] and breaks goal
    da_task = get_probe_task("dont_act", cfg)
    phys_da = backend.init_physics(da_task, cfg)
    act_da = da_task.init_obj_active
    col_da = da_task.init_obj_color
    frz_da = da_task.init_obj_frozen
    held_da = jnp.int32(-1)
    pol_da = ProbeScriptedPolicy("navigation_find_the_cube", cfg=cfg)
    yaw_da = 0.0
    for _ in range(30):
        a_da = pol_da._navigate_to_xy(
            da_task.topology,
            float(phys_da.player_pos[0, 0]),
            float(phys_da.player_pos[0, 1]),
            yaw_da,
            0.0,
            (float(phys_da.obj_pos[0, 0]), float(phys_da.obj_pos[0, 1])),
        )
        yaw_da = (yaw_da + [-0.22, -0.08, 0.0, 0.08, 0.22][int(a_da[2])] + math.pi) % (2.0 * math.pi) - math.pi
        phys_da, held_da, _, _, cmat_da = step_jit(
            da_task, phys_da, act_da, frz_da, jnp.float32(yaw_da), jnp.float32(0.0), a_da, held_da
        )
        phys_da, act_da, col_da, frz_da, held_da, _, _ = rules_jit(
            da_task, phys_da, da_task.init_obj_shape, col_da,
            act_da, frz_da, held_da, jnp.float32(yaw_da), jnp.float32(0.0), cmat_da,
        )
    assert not bool(
        goal_jit(
            da_task, phys_da, da_task.init_obj_shape, col_da,
            act_da, jnp.float32(yaw_da), jnp.float32(0.0), held_da, None,
        )
    )

    # 2. dont_peek: looking down (look_pitch=0) sees and destroys cubes -> final_goal_satisfied False
    # rng_seed=0 starts forward-facing toward (5, 6); also explicitly verify yaw=0, pitch=-0.8.
    res_dp_fail = verify_probe_task_mechanics(
        "dont_peek",
        backend=backend,
        cfg=cfg,
        rng_seed=0,
        action_override_fn=lambda *_: jnp.array([0, 0, 2, 0, 0, 0], dtype=jnp.int32),
    )
    assert res_dp_fail.final_goal_satisfied is False

    dp_task = get_probe_task("dont_peek", cfg)
    phys_dp_down = backend.init_physics(dp_task, cfg)
    see_dp_down, _ = evaluate_predicate_matrix(
        jnp.array([0, PRED_SEE, SHAPE_PLAYER, 0, SHAPE_CUBE, COLOR_YELLOW], dtype=jnp.int32),
        dp_task.topology,
        phys_dp_down,
        dp_task.init_obj_shape,
        dp_task.init_obj_color,
        dp_task.init_obj_active,
        jnp.float32(0.0),
        jnp.float32(-0.8),
        jnp.int32(-1),
        cfg,
    )
    assert bool(see_dp_down)
    _, act_dp_down, col_dp_down, _, held_dp_down, dm_dp_down, _ = apply_production_rules_with_masks(
        dp_task.rules,
        dp_task.topology,
        phys_dp_down,
        dp_task.init_obj_shape,
        dp_task.init_obj_color,
        dp_task.init_obj_active,
        dp_task.init_obj_frozen,
        jnp.int32(-1),
        jnp.float32(0.0),
        jnp.float32(-0.8),
        cfg=cfg,
    )
    assert bool(jnp.any(dm_dp_down))
    assert not bool(
        evaluate_goal(
            dp_task.rules,
            dp_task.topology,
            phys_dp_down,
            dp_task.init_obj_shape,
            col_dp_down,
            act_dp_down,
            jnp.float32(0.0),
            jnp.float32(-0.8),
            held_dp_down,
            cfg,
        )
    )

    # 3. wrong_pair_disappears: dead-end pair (Purple Pyramid + Yellow Sphere) destroys both without spawning
    wpd_task = get_probe_task("wrong_pair_disappears", cfg)
    phys = backend.init_physics(wpd_task, cfg)
    w_act = np.asarray(wpd_task.init_obj_active, dtype=bool)
    w_shp = np.asarray(wpd_task.init_obj_shape, dtype=np.int32)
    w_col = np.asarray(wpd_task.init_obj_color, dtype=np.int32)
    ys_idx = int(np.flatnonzero(w_act & (w_shp == SHAPE_SPHERE) & (w_col == COLOR_YELLOW))[0])
    up_idx = int(np.flatnonzero(w_act & (w_shp == SHAPE_PYRAMID) & (w_col == COLOR_PURPLE))[0])
    pos_dead = phys.obj_pos.at[up_idx].set(phys.obj_pos[ys_idx] + jnp.array([0.45, 0.0, 0.0]))
    phys = phys.replace(obj_pos=pos_dead)
    _, act1, _, _, _, dm1, sm1 = apply_production_rules_with_masks(
        wpd_task.rules,
        wpd_task.topology,
        phys,
        wpd_task.init_obj_shape,
        wpd_task.init_obj_color,
        wpd_task.init_obj_active,
        wpd_task.init_obj_frozen,
        jnp.int32(-1),
        jnp.float32(0.0),
        jnp.float32(0.0),
        cfg=cfg,
    )
    assert bool(dm1[ys_idx]) and bool(dm1[up_idx]) and not bool(jnp.any(sm1))
    assert not bool(act1[ys_idx])

    # 4. push_dont_lift: holding Purple Cube (slot 0) destroys it
    pdl_task = get_probe_task("push_dont_lift", cfg)
    phys_pdl = backend.init_physics(pdl_task, cfg)
    _, act_pdl, _, _, held_pdl, dm_pdl, _ = apply_production_rules_with_masks(
        pdl_task.rules,
        pdl_task.topology,
        phys_pdl,
        pdl_task.init_obj_shape,
        pdl_task.init_obj_color,
        pdl_task.init_obj_active,
        pdl_task.init_obj_frozen,
        jnp.int32(0),
        jnp.float32(0.0),
        jnp.float32(0.0),
        cfg=cfg,
    )
    assert bool(dm_pdl[0]) and not bool(act_pdl[0]) and int(held_pdl) == -1

    # 5. same_signature_destroy_to_protect: crafting Y-Cube before destroying B-Sph -> B-Sph destroys Y-Cube
    ss_task = get_probe_task("same_signature_destroy_to_protect", cfg)
    phys_ss = backend.init_physics(ss_task, cfg)
    s_act = np.asarray(ss_task.init_obj_active, dtype=bool)
    s_shp = np.asarray(ss_task.init_obj_shape, dtype=np.int32)
    s_col = np.asarray(ss_task.init_obj_color, dtype=np.int32)
    ys_s = int(np.flatnonzero(s_act & (s_shp == SHAPE_SPHERE) & (s_col == COLOR_YELLOW))[0])
    yp_s = int(np.flatnonzero(s_act & (s_shp == SHAPE_PYRAMID) & (s_col == COLOR_YELLOW))[0])
    bs_s = int(np.flatnonzero(s_act & (s_shp == SHAPE_SPHERE) & (s_col == COLOR_BLACK))[0])
    # Place Y-Sph near Y-Pyr on the plateau in open LOS of B-Sph
    pos_craft = phys_ss.obj_pos.at[ys_s].set(phys_ss.obj_pos[yp_s] + jnp.array([0.55, 0.0, 0.0]))
    pos_craft = pos_craft.at[bs_s].set(phys_ss.obj_pos[yp_s] + jnp.array([-2.0, 0.0, 0.0]))
    phys_ss = phys_ss.replace(obj_pos=pos_craft)
    phys_ss, act_s1, col_s1, frz_s1, held_s1, _, sm_s1 = apply_production_rules_with_masks(
        ss_task.rules, ss_task.topology, phys_ss, ss_task.init_obj_shape, ss_task.init_obj_color,
        ss_task.init_obj_active, ss_task.init_obj_frozen, jnp.int32(-1), jnp.float32(0.0), jnp.float32(0.0), cfg=cfg,
    )
    assert bool(jnp.any(sm_s1))  # Y-Cube spawned
    # Next step: see(B-Sph, Y-Cube) destroys newly spawned Y-Cube
    _, act_s2, _, _, _, dm_s2, _ = apply_production_rules_with_masks(
        ss_task.rules, ss_task.topology, phys_ss, ss_task.init_obj_shape, col_s1,
        act_s1, frz_s1, held_s1, jnp.float32(0.0), jnp.float32(0.0), cfg=cfg,
    )
    assert bool(jnp.any(dm_s2 & sm_s1))

    # 6. protect_the_egg: runaway duplication saturates sphere pool safely without NaNs
    egg_task = get_probe_task("protect_the_egg", cfg)
    phys_egg = backend.init_physics(egg_task, cfg)
    # Move player near B-Sph (slot 8) to trigger r3 duplication repeatedly
    phys_egg = phys_egg.replace(player_pos=phys_egg.obj_pos[8:9] + jnp.array([[0.5, 0.0, 0.3]], dtype=jnp.float32))
    act_e = egg_task.init_obj_active
    col_e = egg_task.init_obj_color
    frz_e = egg_task.init_obj_frozen
    for _ in range(10):
        phys_egg, act_e, col_e, frz_e, _, _, _ = apply_production_rules_with_masks(
            egg_task.rules, egg_task.topology, phys_egg, egg_task.init_obj_shape, col_e,
            act_e, frz_e, jnp.int32(-1), jnp.float32(0.0), jnp.float32(0.0), cfg=cfg,
        )
    assert int(np.asarray(act_e)[cfg.pool.sphere_slice].sum()) == cfg.pool.num_spheres
    assert np.all(np.isfinite(np.asarray(phys_egg.obj_pos)))


def test_verifier_jit_cache_separates_backend_configs() -> None:
    """Regression test for Challenger 2: _VERIFIER_JIT_CACHE shares identical defaults and separates differing configs."""
    from xland_jax.physics.mjx_backend import MJXPhysicsBackend

    cfg = EnvConfig()
    saved_cache = dict(_VERIFIER_JIT_CACHE)
    try:
        _VERIFIER_JIT_CACHE.clear()

        # (a) Two fresh default JAXPhysicsBackend instances share 1 cache entry
        jdef1 = JAXPhysicsBackend(cfg=cfg)
        jdef2 = JAXPhysicsBackend(cfg=cfg)
        js_d1, _, _ = _get_verifier_fns(jdef1, cfg)
        js_d2, _, _ = _get_verifier_fns(jdef2, cfg)
        assert js_d1 is js_d2
        assert len(_VERIFIER_JIT_CACHE) == 1

        # (b) Two fresh default MJXPhysicsBackend instances share 1 cache entry
        mdef1 = MJXPhysicsBackend(cfg=cfg)
        mdef2 = MJXPhysicsBackend(cfg=cfg)
        ms_d1, _, _ = _get_verifier_fns(mdef1, cfg)
        ms_d2, _, _ = _get_verifier_fns(mdef2, cfg)
        assert ms_d1 is ms_d2
        assert len(_VERIFIER_JIT_CACHE) == 2

        # (c) Differing JAXPhysicsBackend hyperparameters get distinct entries and 0.0 divergence
        jb1 = JAXPhysicsBackend(micro_substeps=1, pgs_iters=1, pos_iters=1, cfg=cfg)
        jb2 = JAXPhysicsBackend(micro_substeps=6, pgs_iters=10, pos_iters=4, cfg=cfg)
        js1, _, _ = _get_verifier_fns(jb1, cfg)
        js2, _, _ = _get_verifier_fns(jb2, cfg)
        assert js1 is not js2

        da = get_probe_task("dont_act", cfg)
        p0 = jb2.init_physics(da, cfg)
        jump_act = jnp.array([1, 0, 2, 1, 1, 0], dtype=jnp.int32)
        out_jit = js2(
            da, p0, da.init_obj_active, da.init_obj_frozen,
            jnp.float32(0.0), jnp.float32(0.0), jump_act, jnp.int32(-1),
        )[0]
        out_ref = jb2.step_physics(
            p0, da, da.init_obj_active, da.init_obj_frozen,
            jnp.float32(0.0), jnp.float32(0.0), jump_act, jnp.int32(-1), cfg,
        )[0]
        assert float(jnp.max(jnp.abs(out_jit.player_pos - out_ref.player_pos))) == 0.0

        # (d) Differing MJXPhysicsBackend hyperparameters get distinct entries
        mjx1 = MJXPhysicsBackend(solver="Newton", iterations=6, internal_substeps=4, cfg=cfg)
        mjx_cg = MJXPhysicsBackend(solver="CG", iterations=1, internal_substeps=1, cfg=cfg)
        ms1, _, _ = _get_verifier_fns(mjx1, cfg)
        ms_cg, _, _ = _get_verifier_fns(mjx_cg, cfg)
        assert ms1 is not ms_cg

        # (e) Custom/unknown backends do not collide across instances/parameters
        class DummyBackend:
            def __init__(self, delta: float) -> None:
                self.delta = delta

            def step_physics(self, ps, t, act_m, frz_m, y, p, a, h, _cfg):
                return (
                    ps.replace(player_pos=ps.player_pos + self.delta),
                    h,
                    jnp.float32(0.0),
                    jnp.float32(0.0),
                    None,
                )

        db1 = DummyBackend(1.0)
        db2 = DummyBackend(100.0)
        ds1, _, _ = _get_verifier_fns(db1, cfg)
        ds2, _, _ = _get_verifier_fns(db2, cfg)
        assert ds1 is not ds2
        p_d1 = ds1(
            da, p0, da.init_obj_active, da.init_obj_frozen,
            jnp.float32(0.0), jnp.float32(0.0), jump_act, jnp.int32(-1),
        )[0]
        p_d2 = ds2(
            da, p0, da.init_obj_active, da.init_obj_frozen,
            jnp.float32(0.0), jnp.float32(0.0), jump_act, jnp.int32(-1),
        )[0]
        assert float(p_d1.player_pos[0, 0] - p0.player_pos[0, 0]) == pytest.approx(1.0)
        assert float(p_d2.player_pos[0, 0] - p0.player_pos[0, 0]) == pytest.approx(100.0)

        class CacheKeyBackend:
            def __init__(self, val: float) -> None:
                self.val = val
                self._buf = [val]

            @property
            def cache_key(self) -> tuple[str, float]:
                return ("custom", self.val)

            def step_physics(self, ps, t, act_m, frz_m, y, p, a, h, _cfg):
                return (
                    ps.replace(player_pos=ps.player_pos + self.val),
                    h,
                    jnp.float32(0.0),
                    jnp.float32(0.0),
                    None,
                )

        ck1a = CacheKeyBackend(2.0)
        ck1b = CacheKeyBackend(2.0)
        ck2 = CacheKeyBackend(5.0)
        cs1a, _, _ = _get_verifier_fns(ck1a, cfg)
        cs1b, _, _ = _get_verifier_fns(ck1b, cfg)
        cs2, _, _ = _get_verifier_fns(ck2, cfg)
        assert cs1a is cs1b
        assert cs1a is not cs2
    finally:
        _VERIFIER_JIT_CACHE.clear()
        _VERIFIER_JIT_CACHE.update(saved_cache)


def test_navigation_teaser_no_reach_through_window_exploit() -> None:
    """Regression test: teaser cube is visible through (5,6) window but unreachable without taking the ramp."""
    from xland_jax.physics.geometry import gaze_raycast_grab

    cfg = EnvConfig()
    task = get_probe_task("navigation_find_the_cube_with_teaser", cfg)
    backend = JAXPhysicsBackend(cfg=cfg)
    phys = backend.init_physics(task, cfg)

    # 1. Teaser visibility from spawn (5, 1) facing +X toward the yellow cube at (5, 9)
    cube_pos = np.asarray(phys.obj_pos[0])
    spawn_pos = np.asarray(phys.player_pos[0])
    eye_spawn = spawn_pos + np.array([0.0, 0.0, cfg.render.eye_height_offset])
    to_cube = cube_pos - eye_spawn
    pitch_spawn = float(np.arctan2(to_cube[2], np.hypot(to_cube[0], to_cube[1])))
    see_spawn, _ = evaluate_predicate_matrix(
        jnp.array([0, PRED_SEE, SHAPE_PLAYER, 0, SHAPE_CUBE, COLOR_YELLOW], dtype=jnp.int32),
        task.topology,
        phys,
        task.init_obj_shape,
        task.init_obj_color,
        task.init_obj_active,
        jnp.float32(0.0),
        jnp.float32(pitch_spawn),
        jnp.int32(-1),
        cfg,
    )
    assert bool(see_spawn), "Yellow cube must remain visible through the teaser window from spawn"

    # 2. Standing pressed against the h=1 ledge in teaser window (5, 6), grounded & jumping,
    # the gaze grab ray must NOT be able to reach the cube through the window.
    ledge_x = 7.0 * cfg.tile_size - cfg.player_radius
    window_y = 5.5 * cfg.tile_size
    for z_player in (0.5 * cfg.player_height, 0.5 * cfg.player_height + 0.55):
        eye = jnp.array(
            [ledge_x, window_y, z_player + cfg.render.eye_height_offset],
            dtype=jnp.float32,
        )
        d = phys.obj_pos[0] - eye
        gaze = d / jnp.linalg.norm(d)
        hit = gaze_raycast_grab(
            eye,
            gaze,
            task.topology,
            phys.obj_pos,
            phys.obj_quat,
            task.init_obj_active,
            task.init_obj_frozen,
            cfg,
        )
        assert int(hit) == -1, f"Exploit: grabbed cube through teaser window at z={z_player:.2f}m"

    # 3. Intended ramp path still solves cleanly via scripted verifier.
    res = verify_probe_task_mechanics(
        "navigation_find_the_cube_with_teaser",
        backend=backend,
        cfg=cfg,
        rng_seed=0,
    )
    assert res.final_goal_satisfied, f"Scripted ramp solution failed: {res}"


def test_extra_exploit_probes_contracts_and_scripted_mechanics(
    shared_backend: JAXPhysicsBackend,
) -> None:
    """Validate TaskSpec contracts, layout invariants, and scripted mechanics for EXTRA_EXPLOIT_PROBES."""
    cfg = EnvConfig()
    assert EXTRA_EXPLOIT_PROBES == ("frozen_anchor_goal", "positive_see_goal")
    assert len(list_probe_tasks()) == 30

    expected_slot_shapes = np.asarray(cfg.pool.slot_shapes(), dtype=np.int32)
    id_quats = jnp.broadcast_to(
        jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (cfg.max_objects, 4)
    )
    zero_vel = jnp.zeros((cfg.max_objects, 3), dtype=jnp.float32)

    for name in EXTRA_EXPLOIT_PROBES:
        t = get_probe_task(name, cfg)
        _assert_task_pytree_finite(t)
        assert t.trial_steps.ndim == 0 and t.trial_steps.dtype == jnp.int32
        assert t.num_trials.ndim == 0 and t.num_trials.dtype == jnp.int32
        assert np.array_equal(np.asarray(t.init_obj_shape, dtype=np.int32), expected_slot_shapes)

        act = np.asarray(t.init_obj_active, dtype=bool)
        pos = np.asarray(t.init_obj_pos, dtype=np.float32)
        assert 1 <= int(act.sum()) <= cfg.max_objects
        assert np.allclose(pos[~act, 2], INACTIVE_Z_SENTINEL)

        box_act = np.asarray(t.topology.box_active, dtype=bool)
        box_col = np.asarray(t.topology.box_color, dtype=np.float32)
        for b in np.flatnonzero(box_act):
            if np.allclose(box_col[b], WALL_COLOR_RGB, atol=1e-4) or np.sum(np.abs(box_col[b])) > 1e-4:
                continue
            pytest.fail(f"Probe {name} box {b} has zero box_color")

        reach = np.asarray(compute_reachability(t.topology, cfg=cfg), dtype=bool)
        for i in np.flatnonzero(act):
            rc = np.asarray(world_pos_to_cell(pos[i], cfg=cfg), dtype=int)
            assert reach[rc[0], rc[1]], f"Probe {name} obj {i} at {rc} unreachable"

        phys0 = PhysicsState(
            player_pos=t.topology.spawn_pos[None, :],
            player_vel=jnp.zeros((1, 3), dtype=jnp.float32),
            obj_pos=t.init_obj_pos,
            obj_quat=id_quats,
            obj_vel=zero_vel,
            obj_angvel=zero_vel,
            backend_state=None,
        )
        sat0 = bool(
            evaluate_goal(
                t.rules,
                t.topology,
                phys0,
                t.init_obj_shape,
                t.init_obj_color,
                t.init_obj_active,
                jnp.float32(0.0),
                jnp.float32(0.0),
                jnp.int32(-1),
                cfg,
            )
        )
        assert sat0 is False, f"{name} must NOT start pre-solved at t=0"

        if name == "frozen_anchor_goal":
            frozen = np.asarray(t.init_obj_frozen, dtype=bool)
            frozen_active = np.flatnonzero(act & frozen)
            assert len(frozen_active) == 1
            idx0 = int(frozen_active[0])
            assert int(t.init_obj_shape[idx0]) == SHAPE_CUBE
            assert int(t.init_obj_color[idx0]) == COLOR_BLACK
            assert int(t.rules.goal[1]) == PRED_TOUCHING
        elif name == "positive_see_goal":
            assert int(t.rules.goal[1]) == PRED_SEE
            gh = np.asarray(t.topology.grid_heights, dtype=np.int32)
            assert np.all(gh[0:8, 5] == 3)

        res = verify_probe_task_mechanics(name, backend=shared_backend, cfg=cfg, rng_seed=0)
        assert isinstance(res, ProbeVerificationResult)
        assert res.solved is True, f"Probe {name} failed scripted verification: {res}"
        assert res.total_reward > 0.0
        if name == "positive_see_goal":
            assert res.final_goal_satisfied is True


