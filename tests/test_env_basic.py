"""Comprehensive CPU unit and integration tests for M5 (`xland_jax.env.XLandEnv`)."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xland_jax.config import EnvConfig
from xland_jax.env import XLandEnv
from xland_jax.physics import JAXPhysicsBackend, PhysicsBackend
from xland_jax.rules import (
    HIDING_FULL_RULE,
    HIDING_NONE,
    HIDING_OBJECT,
    HIDING_PREDICATE,
    apply_rule_hiding,
)
from xland_jax.tasks import generate_task, get_probe_task
from xland_jax.types import (
    COLOR_BLACK,
    COLOR_NONE,
    COLOR_PURPLE,
    COLOR_YELLOW,
    PRED_HOLD,
    PRED_NEAR,
    PRED_NONE,
    PRED_TOUCHING,
    SHAPE_CUBE,
    SHAPE_NONE,
    SHAPE_PLAYER,
    SHAPE_PYRAMID,
    SHAPE_SPHERE,
    EnvState,
    Observation,
    RuleSet,
    TaskSpec,
    WorldTopology,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_IDLE_ACTION = np.array([0, 0, 2, 1, 0, 0], dtype=np.int32)


def _flat_topology(cfg: EnvConfig, spawn_xy: tuple[float, float] = (8.25, 8.25)) -> WorldTopology:
    topo = WorldTopology.zeros(cfg)
    ax, ay = cfg.arena_size_xy
    box_pos = np.zeros((cfg.max_terrain_boxes, 3), dtype=np.float32)
    box_size = np.zeros((cfg.max_terrain_boxes, 3), dtype=np.float32)
    box_color = np.zeros((cfg.max_terrain_boxes, 3), dtype=np.float32)
    box_active = np.zeros((cfg.max_terrain_boxes,), dtype=bool)
    box_pos[0] = [ax * 0.5, ay * 0.5, -0.5]
    box_size[0] = [ax * 0.5, ay * 0.5, 0.5]
    box_color[0] = [0.75, 0.78, 0.82]
    box_active[0] = True
    return topo.replace(
        box_pos=jnp.asarray(box_pos),
        box_size=jnp.asarray(box_size),
        box_color=jnp.asarray(box_color),
        box_active=jnp.asarray(box_active),
        spawn_pos=jnp.array([spawn_xy[0], spawn_xy[1], 0.6], dtype=jnp.float32),
    )


def _make_task(
    cfg: EnvConfig,
    *,
    goal: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0),
    rules: list[tuple[tuple[int, int, int, int, int, int], list[tuple[int, int]]]] = (),
    objects: list[tuple[int, int, int, tuple[float, float, float], bool]] = (),
    trial_steps: int = 75,
    num_trials: int = 3,
    leave_inactive_shape_zero: bool = False,
    obs_rules_masked: jax.Array | None = None,
) -> TaskSpec:
    r_cond = np.zeros((cfg.max_rules, 6), dtype=np.int32)
    r_spawns = np.zeros((cfg.max_rules, cfg.max_spawns_per_rule, 2), dtype=np.int32)
    r_active = np.zeros((cfg.max_rules,), dtype=bool)
    r_cf = np.zeros((cfg.max_rules,), dtype=bool)
    masked = np.zeros((cfg.max_rules, 26), dtype=np.int32)

    for idx, (cond, sp) in enumerate(rules):
        r_cond[idx] = cond
        r_active[idx] = True
        masked[idx, :6] = cond
        for k, (ss, sc) in enumerate(sp[: cfg.max_spawns_per_rule]):
            r_spawns[idx, k] = [ss, sc]
            masked[idx, 18 + 2 * k] = ss
            masked[idx, 18 + 2 * k + 1] = sc

    init_pos = np.zeros((cfg.max_objects, 3), dtype=np.float32)
    init_shape = (
        np.zeros((cfg.max_objects,), dtype=np.int32)
        if leave_inactive_shape_zero
        else np.array(cfg.pool.slot_shapes(), dtype=np.int32)
    )
    init_color = np.zeros((cfg.max_objects,), dtype=np.int32)
    init_frozen = np.zeros((cfg.max_objects,), dtype=bool)
    init_active = np.zeros((cfg.max_objects,), dtype=bool)

    for slot, shp, col, pos, frz in objects:
        init_pos[slot] = pos
        init_shape[slot] = shp
        init_color[slot] = col
        init_frozen[slot] = frz
        init_active[slot] = True

    return TaskSpec(
        topology=_flat_topology(cfg),
        rules=RuleSet(
            goal=jnp.asarray(goal, dtype=jnp.int32),
            rule_cond=jnp.asarray(r_cond, dtype=jnp.int32),
            rule_spawns=jnp.asarray(r_spawns, dtype=jnp.int32),
            rule_active=jnp.asarray(r_active, dtype=jnp.bool_),
            rule_consume_frozen=jnp.asarray(r_cf, dtype=jnp.bool_),
            obs_rules_masked=jnp.asarray(masked, dtype=jnp.int32)
            if obs_rules_masked is None
            else jnp.asarray(obs_rules_masked, dtype=jnp.int32),
        ),
        init_obj_pos=jnp.asarray(init_pos, dtype=jnp.float32),
        init_obj_shape=jnp.asarray(init_shape, dtype=jnp.int32),
        init_obj_color=jnp.asarray(init_color, dtype=jnp.int32),
        init_obj_frozen=jnp.asarray(init_frozen, dtype=jnp.bool_),
        init_obj_active=jnp.asarray(init_active, dtype=jnp.bool_),
        trial_steps=jnp.int32(trial_steps),
        num_trials=jnp.int32(num_trials),
    )


@pytest.fixture(scope="module")
def env_suite():
    cfg = EnvConfig()
    env = XLandEnv(cfg)
    return {
        "cfg": cfg,
        "env": env,
        "reset_ep": jax.jit(env.reset_episode),
        "reset_tr": jax.jit(env.reset_trial),
        "step": jax.jit(env.step),
    }


def test_env_import_does_not_initialize_jax_backend() -> None:
    env_py = REPO_ROOT / "xland_jax" / "env.py"
    tree = ast.parse(env_py.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                if isinstance(sub.func.value, ast.Name) and sub.func.value.id in ("jax", "jnp"):
                    raise AssertionError(
                        f"Module-level JAX call in env.py line {sub.lineno}: {sub.func.value.id}.{sub.func.attr}"
                    )

    env_vars = dict(os.environ, JAX_PLATFORMS="nonexistent_invalid_backend", PYTHONPATH=str(REPO_ROOT))
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import jax._src.xla_bridge as xb, xland_jax, xland_jax.env; "
            "assert xb._backends == {}, xb._backends; print('OK')",
        ],
        cwd=str(REPO_ROOT),
        env=env_vars,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_xland_env_init_and_backend_selection() -> None:
    env_default = XLandEnv()
    assert isinstance(env_default.backend, JAXPhysicsBackend)
    assert isinstance(env_default.backend, PhysicsBackend)

    cfg = EnvConfig(default_trial_steps=100)
    custom_backend = JAXPhysicsBackend(cfg=cfg)
    env_custom = XLandEnv(cfg=cfg, backend=custom_backend)
    assert env_custom.cfg == cfg
    assert env_custom.backend is custom_backend

    with pytest.raises(TypeError):
        XLandEnv(backend=12345)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        XLandEnv(backend="unknown_backend")


def test_reset_episode_task_none_and_custom_task(env_suite) -> None:
    cfg: EnvConfig = env_suite["cfg"]
    env: XLandEnv = env_suite["env"]
    reset_ep = env_suite["reset_ep"]

    s_a, obs_a = env.reset_episode(jax.random.PRNGKey(11))
    s_b, _ = env.reset_episode(jax.random.PRNGKey(22))
    assert any(
        not np.array_equal(np.asarray(la), np.asarray(lb))
        for la, lb in zip(jax.tree_util.tree_leaves(s_a.task), jax.tree_util.tree_leaves(s_b.task))
    )
    assert int(s_a.trial_idx) == 0
    assert int(s_a.trial_step) == 0
    assert int(s_a.episode_step) == 0
    assert float(s_a.trial_score) == 0.0
    assert float(s_a.episode_score) == 0.0
    assert int(s_a.held_obj_idx) == -1
    assert np.allclose(np.asarray(obs_a.last_action), 0.0)

    custom_task = _make_task(cfg, leave_inactive_shape_zero=True)
    yaws = []
    for k in range(12):
        st, _ = reset_ep(jax.random.PRNGKey(500 + k), custom_task)
        assert np.array_equal(np.asarray(st.obj_shape), np.array(cfg.pool.slot_shapes(), dtype=np.int32))
        yaws.append(float(st.player_yaw))
    assert float(np.std(yaws)) > 0.5


def test_pytree_structure_and_dtypes_match_zeros(env_suite) -> None:
    cfg: EnvConfig = env_suite["cfg"]
    reset_ep = env_suite["reset_ep"]
    reset_tr = env_suite["reset_tr"]
    step_fn = env_suite["step"]

    ref_s = EnvState.zeros(cfg)
    ref_o = Observation.zeros(cfg)
    task = _make_task(
        cfg,
        objects=[(cfg.pool.cube_slice.start, SHAPE_CUBE, COLOR_YELLOW, (9.5, 8.25, 0.35), False)],
    )

    st0, obs0 = reset_ep(jax.random.PRNGKey(3), task)
    st1, obs1, _, _, _ = step_fn(st0, jnp.asarray(_IDLE_ACTION))
    st2, obs2 = reset_tr(st1, jax.random.PRNGKey(4))

    for st, obs in ((st0, obs0), (st1, obs1), (st2, obs2)):
        st_cmp = st.replace(physics_state=st.physics_state.replace(backend_state=None))
        assert jax.tree_util.tree_structure(st_cmp) == jax.tree_util.tree_structure(ref_s)
        for la, lr in zip(jax.tree_util.tree_leaves(st_cmp), jax.tree_util.tree_leaves(ref_s)):
            assert np.asarray(la).shape == np.asarray(lr).shape
            assert np.asarray(la).dtype == np.asarray(lr).dtype

        assert jax.tree_util.tree_structure(obs) == jax.tree_util.tree_structure(ref_o)
        for la, lr in zip(jax.tree_util.tree_leaves(obs), jax.tree_util.tree_leaves(ref_o)):
            assert np.asarray(la).shape == np.asarray(lr).shape
            assert np.asarray(la).dtype == np.asarray(lr).dtype


def test_observation_17_fields_and_trial_timing(env_suite) -> None:
    cfg: EnvConfig = env_suite["cfg"]
    reset_ep = env_suite["reset_ep"]
    reset_tr = env_suite["reset_tr"]
    step_fn = env_suite["step"]

    T = 75
    dt_trial = T * cfg.dt_agent
    for num_trials in (1, 5, 6, 8):
        task = _make_task(
            cfg,
            goal=(0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW),
            trial_steps=T,
            num_trials=num_trials,
        )
        st, obs = reset_ep(jax.random.PRNGKey(0), task)
        assert obs.rgb.shape == (cfg.render.obs_height, cfg.render.obs_width, 3)
        assert obs.rgb.dtype == jnp.uint8
        assert int(obs.goal_atoms[0, 1]) == PRED_HOLD
        assert int(obs.goal_sop_matrix[0, 0]) == 1
        assert float(obs.duration_of_last_trial) == pytest.approx(dt_trial, abs=1e-4)

        for idx in range(num_trials):
            rem = num_trials - idx
            if rem > 5:
                assert int(obs.more_than_5_trials) == 1
                assert np.allclose(np.asarray(obs.trials_remaining), 0.0)
            else:
                assert int(obs.more_than_5_trials) == 0
                expected_oh = np.zeros((5,), dtype=np.float32)
                expected_oh[rem - 1] = 1.0
                assert np.allclose(np.asarray(obs.trials_remaining), expected_oh, atol=1e-5)

            exp_next = dt_trial if (idx + 1 < num_trials) else 0.0
            assert float(obs.duration_of_next_trial) == pytest.approx(exp_next, abs=1e-4)
            exp_until = max(0.0, (num_trials - 2 - idx) * dt_trial + float(obs.time_left_in_current_trial)) if num_trials > 1 else 0.0
            assert float(obs.time_until_last_trial) == pytest.approx(exp_until, abs=1e-3)
            if idx + 1 < num_trials:
                st, obs = reset_tr(st, jax.random.PRNGKey(idx + 10))

    # Distinct last_action encodings across all 6 discrete groups
    vecs = set()
    st, _ = reset_ep(jax.random.PRNGKey(1), _make_task(cfg))
    for act in (
        [1, 0, 2, 1, 0, 0],
        [0, 2, 2, 1, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 2, 2, 0, 0],
        [0, 0, 2, 1, 1, 0],
        [0, 0, 2, 1, 0, 3],
    ):
        st, obs, _, _, _ = step_fn(st, jnp.array(act, dtype=jnp.int32))
        vecs.add(np.asarray(obs.last_action, dtype=np.float32).tobytes())
    assert len(vecs) == 6


def test_continuous_goal_reward_and_info_dict(env_suite) -> None:
    cfg: EnvConfig = env_suite["cfg"]
    reset_ep = env_suite["reset_ep"]
    reset_tr = env_suite["reset_tr"]
    step_fn = env_suite["step"]

    T = 75
    t_sat = _make_task(
        cfg,
        goal=(1, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW),
        trial_steps=T,
        num_trials=2,
    )
    st, _ = reset_ep(jax.random.PRNGKey(0), t_sat)
    for step_idx in range(T):
        st, obs, rew, done, info = step_fn(st, jnp.asarray(_IDLE_ACTION))
        assert float(rew) == pytest.approx(4.0 / 30.0, rel=1e-5)
        assert float(obs.reward) == pytest.approx(4.0 / 30.0, rel=1e-5)
        assert bool(info["goal_satisfied"]) is True
        assert bool(done) is (step_idx == T - 1)
        assert bool(info["episode_done"]) is False

    assert float(st.trial_score) == pytest.approx(T * (4.0 / 30.0), rel=1e-4)
    assert float(st.episode_score) == pytest.approx(T * (4.0 / 30.0), rel=1e-4)

    st, _ = reset_tr(st, jax.random.PRNGKey(1))
    assert float(st.trial_score) == pytest.approx(0.0, abs=1e-6)
    assert float(st.episode_score) == pytest.approx(T * (4.0 / 30.0), rel=1e-4)
    for step_idx in range(T):
        st, _, _, done, info = step_fn(st, jnp.asarray(_IDLE_ACTION))
        assert bool(done) is (step_idx == T - 1)
        assert bool(info["episode_done"]) is (step_idx == T - 1)


def test_reset_trial_and_lax_cond_compatibility(env_suite) -> None:
    cfg: EnvConfig = env_suite["cfg"]
    env: XLandEnv = env_suite["env"]
    reset_ep = env_suite["reset_ep"]
    step_fn = env_suite["step"]

    c_slot = cfg.pool.cube_slice.start
    task = _make_task(
        cfg,
        objects=[(c_slot, SHAPE_CUBE, COLOR_PURPLE, (9.2, 8.25, 0.35), False)],
    )
    st0, obs0 = reset_ep(jax.random.PRNGKey(7), task)
    st_moved, _, _, _, _ = step_fn(st0, jnp.array([1, 0, 4, 2, 0, 0], dtype=jnp.int32))

    # Mix legacy uint32 PRNGKey and typed jax.random.key in jax.lax.cond
    cond_fn = jax.jit(
        lambda flag, s, k: jax.lax.cond(
            flag,
            lambda: env.reset_trial(s, k)[0],
            lambda: s,
        )
    )
    res_leg = cond_fn(jnp.bool_(True), st0.replace(rng=jax.random.PRNGKey(0)), jax.random.key(5))
    assert int(res_leg.trial_idx) == 1
    res_typ = cond_fn(jnp.bool_(True), st0.replace(rng=jax.random.key(0)), jax.random.PRNGKey(5))
    assert int(res_typ.trial_idx) == 1

    yaws = []
    for i in range(10):
        rst, robs = env.reset_trial(st_moved, jax.random.PRNGKey(200 + i))
        assert int(rst.trial_idx) == 1
        assert int(rst.trial_step) == 0
        assert float(rst.player_pitch) == 0.0
        assert np.allclose(np.asarray(rst.physics_state.obj_pos), np.asarray(st0.physics_state.obj_pos), atol=1e-5)
        assert np.array_equal(np.asarray(robs.production_rules), np.asarray(obs0.production_rules))
        yaws.append(float(rst.player_yaw))
    assert float(np.std(yaws)) > 0.5


def test_six_group_actions_pitch_yaw_and_oob_safety(env_suite) -> None:
    cfg: EnvConfig = env_suite["cfg"]
    reset_ep = env_suite["reset_ep"]
    step_fn = env_suite["step"]

    task = _make_task(cfg)
    st, _ = reset_ep(jax.random.PRNGKey(0), task)

    s_up, _, _, _, _ = step_fn(st, jnp.array([0, 0, 2, 2, 0, 0], dtype=jnp.int32))
    s_down, _, _, _, _ = step_fn(st, jnp.array([0, 0, 2, 0, 0, 0], dtype=jnp.int32))
    assert float(s_up.player_pitch) > float(st.player_pitch)
    assert float(s_down.player_pitch) < float(st.player_pitch)

    # Reaches sky gaze within 10 steps
    s_sky = st
    for _ in range(10):
        s_sky, _, _, _, _ = step_fn(s_sky, jnp.array([0, 0, 2, 2, 0, 0], dtype=jnp.int32))
    assert float(s_sky.player_pitch) >= 1.35

    # Turn yaw left vs right
    s_y0, _, _, _, _ = step_fn(st, jnp.array([0, 0, 0, 1, 0, 0], dtype=jnp.int32))
    s_y4, _, _, _, _ = step_fn(st, jnp.array([0, 0, 4, 1, 0, 0], dtype=jnp.int32))
    assert float(s_y0.player_yaw) != pytest.approx(float(st.player_yaw), abs=1e-4)
    assert float(s_y4.player_yaw) != pytest.approx(float(st.player_yaw), abs=1e-4)

    # Out-of-bounds action indices clipped safely with zero NaNs
    s_oob, obs_oob, _, _, _ = step_fn(st, jnp.array([-1, -5, 99, 10, -2, 42], dtype=jnp.int32))
    for leaf in jax.tree_util.tree_leaves((s_oob, obs_oob)):
        arr = np.asarray(leaf)
        if np.issubdtype(arr.dtype, np.floating):
            assert np.all(np.isfinite(arr))


def test_production_rule_spawn_from_custom_task_and_hiding_parity(env_suite) -> None:
    cfg: EnvConfig = env_suite["cfg"]
    reset_ep = env_suite["reset_ep"]
    step_fn = env_suite["step"]

    c0 = cfg.pool.cube_slice.start
    c1 = c0 + 1
    rules = [
        ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_PURPLE, SHAPE_CUBE, COLOR_YELLOW), [(SHAPE_SPHERE, COLOR_BLACK)]),
    ]
    goal = (0, PRED_NEAR, SHAPE_PLAYER, COLOR_NONE, SHAPE_SPHERE, COLOR_BLACK)

    rewards_by_mode = []
    for mode in (HIDING_NONE, HIDING_FULL_RULE, HIDING_OBJECT, HIDING_PREDICATE):
        base = _make_task(
            cfg,
            goal=goal,
            rules=rules,
            objects=[
                (c0, SHAPE_CUBE, COLOR_PURPLE, (8.85, 8.25, 0.35), False),
                (c1, SHAPE_CUBE, COLOR_YELLOW, (9.45, 8.25, 0.35), False),
            ],
            leave_inactive_shape_zero=True,
        )
        masked = apply_rule_hiding(
            base.rules.rule_cond,
            base.rules.rule_spawns,
            base.rules.rule_active,
            jax.random.PRNGKey(7),
            cfg,
            mode=mode,
        )
        task = base.replace(rules=base.rules.replace(obs_rules_masked=masked))
        st, obs = reset_ep(jax.random.PRNGKey(0), task)
        assert np.array_equal(np.asarray(obs.production_rules), np.asarray(masked))
        st, obs, rew, _, info = step_fn(st, jnp.asarray(_IDLE_ACTION))
        assert bool(st.obj_active[cfg.pool.sphere_slice.start]) is True
        assert bool(info["goal_satisfied"]) is True
        assert float(rew) == pytest.approx(cfg.dt_agent, rel=1e-5)
        rewards_by_mode.append(float(rew))

    assert all(r == pytest.approx(rewards_by_mode[0], abs=1e-6) for r in rewards_by_mode)

    # Also verify held object consumed by a rule zeroes hand_distance / hand_force
    hold_rule = [((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_PURPLE), [])]
    task_consume = _make_task(
        cfg,
        rules=hold_rule,
        objects=[(c0, SHAPE_CUBE, COLOR_PURPLE, (9.25, 8.25, 0.35), False)],
    )
    st_h, _ = reset_ep(jax.random.PRNGKey(0), task_consume)
    st_h = st_h.replace(held_obj_idx=jnp.int32(c0))
    st_after, obs_after, _, _, _ = step_fn(st_h, jnp.asarray(_IDLE_ACTION))
    assert int(st_after.held_obj_idx) == -1
    assert int(obs_after.is_holding) == 0
    assert float(obs_after.hand_distance) == pytest.approx(0.0, abs=1e-6)
    assert float(obs_after.hand_force) == pytest.approx(0.0, abs=1e-6)


def test_jit_vmap_heterogeneous_320_steps_and_probes(env_suite) -> None:
    cfg: EnvConfig = env_suite["cfg"]
    env: XLandEnv = env_suite["env"]

    tasks = [
        generate_task(jax.random.PRNGKey(1), "train", cfg).replace(trial_steps=jnp.int32(80), num_trials=jnp.int32(4)),
        generate_task(jax.random.PRNGKey(2), "eval", cfg).replace(trial_steps=jnp.int32(100), num_trials=jnp.int32(4)),
        get_probe_task("dont_act", cfg).replace(trial_steps=jnp.int32(120), num_trials=jnp.int32(3)),
        get_probe_task("dont_peek", cfg).replace(trial_steps=jnp.int32(150), num_trials=jnp.int32(3)),
    ]
    stacked = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *tasks)
    B = len(tasks)
    ep_keys = jax.random.split(jax.random.PRNGKey(42), B)

    def _run_rollout(init_keys: jax.Array):
        states, _ = jax.vmap(env.reset_episode)(init_keys, stacked)
        actions = jnp.broadcast_to(jnp.asarray(_IDLE_ACTION), (B, 6))

        def _scan_fn(carry, step_rng):
            st = carry
            ns, obs, rew, done, _ = jax.vmap(env.step)(st, actions)
            rkeys = jax.random.split(step_rng, B)
            ns_reset = jax.vmap(
                lambda d, s, k: jax.lax.cond(
                    d,
                    lambda: env.reset_trial(s, k)[0],
                    lambda: s,
                )
            )(done, ns, rkeys)
            return ns_reset, (obs.rgb, rew)

        step_rngs = jax.random.split(jax.random.PRNGKey(77), 320)
        return jax.lax.scan(_scan_fn, states, step_rngs)

    compiled_rollout = jax.jit(_run_rollout)
    final1, (rgbs1, rews1) = compiled_rollout(ep_keys)
    final2, (rgbs2, rews2) = compiled_rollout(ep_keys)

    assert rgbs1.shape == (320, B, cfg.render.obs_height, cfg.render.obs_width, 3)
    assert rgbs1.dtype == jnp.uint8
    assert not np.isnan(np.asarray(rews1)).any()
    for leaf in jax.tree_util.tree_leaves(final1):
        arr = np.asarray(leaf)
        if np.issubdtype(arr.dtype, np.floating):
            assert np.all(np.isfinite(arr))

    for a, b in zip(jax.tree_util.tree_leaves((final1, rgbs1, rews1)), jax.tree_util.tree_leaves((final2, rgbs2, rews2))):
        assert np.array_equal(np.asarray(a), np.asarray(b))
