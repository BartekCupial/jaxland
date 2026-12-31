"""Tier 4 Opaque-Box E2E Tests: Real-World Application Workloads (6 tests / 5 workloads).

Collection-safe: top-level imports ONLY stdlib, jax, numpy, pytest, M1 contracts, and _helpers.
All M2-M5 modules are lazily imported inside fixtures or test bodies.
"""

from __future__ import annotations

import math
import urllib.request

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xland_jax.config import EnvConfig
from xland_jax.types import (
    PRED_HOLD,
    PRED_NEAR,
    PRED_SEE,
    PRED_TOUCHING,
    SHAPE_NONE,
    SHAPE_PLAYER,
    SHAPE_PLAYER_1,
    SHAPE_WALL,
)
from tests.e2e._helpers import (
    IDLE_ACTION,
    assert_observation_contract,
    assert_pytree_finite,
    assert_valid_rgb,
    calibrate_kinematics,
    decode_ws_frame,
    discover_ws_route,
    extract_hud,
    find_objects,
    get_compiled_env,
    http_to_ws_url,
    is_xy_reachable,
    make_action,
    navigate_and_grab,
    navigate_to_xy,
    plan_constructive_chain,
    resolve_probe_name,
    run_bring_pair_together,
    step_look_at,
    step_steer_toward,
    ws_recv_json,
    ws_send_and_recv,
)


# =============================================================================
# Workload 1: Long-Horizon 320-Step Heterogeneous vmap + jit Rollout
# =============================================================================


@pytest.mark.tier4
@pytest.mark.feature("F1")
@pytest.mark.feature("F2")
@pytest.mark.feature("F3")
@pytest.mark.feature("F4")
@pytest.mark.feature("F5")
@pytest.mark.feature("F6")
@pytest.mark.feature("F7")
@pytest.mark.feature("F8")
@pytest.mark.feature("F9")
def test_t4_long_horizon_heterogeneous_vmap_jit_rollout(xland_env, tasks_mod, env_cfg: EnvConfig) -> None:
    B = 8
    T = 320
    probe_names = tasks_mod.list_probe_tasks()
    task_list = [
        tasks_mod.generate_task(jax.random.PRNGKey(10), "train", env_cfg),
        tasks_mod.generate_task(jax.random.PRNGKey(11), "train", env_cfg),
        tasks_mod.generate_task(jax.random.PRNGKey(12), "train", env_cfg),
        tasks_mod.generate_task(jax.random.PRNGKey(20), "eval", env_cfg),
        tasks_mod.generate_task(jax.random.PRNGKey(21), "eval", env_cfg),
        tasks_mod.generate_task(jax.random.PRNGKey(22), "eval", env_cfg),
        tasks_mod.get_probe_task(probe_names[0], env_cfg),
        tasks_mod.get_probe_task(probe_names[min(1, len(probe_names) - 1)], env_cfg),
    ]
    task_list = [t.replace(trial_steps=jnp.int32(300), num_trials=jnp.int32(2)) for t in task_list]
    stacked = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *task_list)

    # Deterministic (T, B, 6) action schedule
    act_keys = jax.random.split(jax.random.PRNGKey(42), T * B).reshape(T, B, 2)
    dims = jnp.array(env_cfg.action_dims, dtype=jnp.int32)
    action_seq = jax.vmap(
        jax.vmap(
            lambda k: jax.random.randint(k, (6,), minval=0, maxval=dims, dtype=jnp.int32)
        )
    )(act_keys)

    def _run_rollout():
        ep_keys = jax.random.split(jax.random.PRNGKey(7), B)
        init_states, _ = jax.vmap(xland_env.reset_episode)(ep_keys, stacked)

        def _step_fn(carry, step_inputs):
            st = carry
            acts, rkeys = step_inputs
            ns, obs, rew, done, _ = jax.vmap(xland_env.step)(st, acts)
            ns = jax.vmap(
                lambda d, s, k: jax.lax.cond(
                    d, lambda: xland_env.reset_trial(s, k)[0], lambda: s
                )
            )(done, ns, rkeys)
            return ns, (obs.rgb, rew, ns.physics_state.player_pos[:, 0, :])

        reset_keys = jax.random.split(jax.random.PRNGKey(99), T * B).reshape(T, B, 2)
        final_st, (rgbs, rews, ppos) = jax.lax.scan(_step_fn, init_states, (action_seq, reset_keys))
        return final_st, rgbs, rews, ppos

    jit_rollout = jax.jit(_run_rollout)
    fs1, rgb1, rew1, pos1 = jit_rollout()
    fs2, rgb2, rew2, pos2 = jit_rollout()

    assert_pytree_finite(fs1)
    assert np.array_equal(np.asarray(rgb1), np.asarray(rgb2))
    assert np.allclose(np.asarray(rew1), np.asarray(rew2), atol=1e-6)
    assert np.allclose(np.asarray(pos1), np.asarray(pos2), atol=1e-6)

    rgb_np = np.asarray(rgb1)
    assert rgb_np.shape == (T, B, 72, 96, 3) and rgb_np.dtype == np.uint8
    assert np.all(rgb_np.astype(np.float32).std(axis=(2, 3, 4)) > 1.0)

    pos_np = np.asarray(pos1)
    assert not np.isnan(pos_np).any() and not np.isinf(pos_np).any()
    assert np.all((pos_np[..., 0] >= 0.0) & (pos_np[..., 0] <= 16.5))
    assert np.all((pos_np[..., 1] >= 0.0) & (pos_np[..., 1] <= 16.5))
    assert np.all((pos_np[..., 2] >= -0.5) & (pos_np[..., 2] <= 10.0))

    rew_np = np.asarray(rew1)
    assert np.all((rew_np >= 0.0) & (rew_np <= env_cfg.dt_agent + 1e-6))


# =============================================================================
# Workload 2: Multi-Trial Meta-Learning Episode Lifecycle (k=6 trials)
# =============================================================================


@pytest.mark.tier4
@pytest.mark.feature("F2")
@pytest.mark.feature("F6")
@pytest.mark.feature("F7")
@pytest.mark.feature("F9")
def test_t4_multitrial_meta_learning_episode_lifecycle(xland_env, tasks_mod, env_cfg: EnvConfig) -> None:
    T = 75
    K = 6
    dt_trial = T * env_cfg.dt_agent
    task = tasks_mod.generate_task(jax.random.PRNGKey(31), "train", env_cfg).replace(
        trial_steps=jnp.int32(T),
        num_trials=jnp.int32(K),
    )
    _, jit_reset_episode, jit_reset_trial, jit_step = get_compiled_env(env_cfg)

    st, obs = jit_reset_episode(jax.random.PRNGKey(10), task)
    ref_obj_pos = np.asarray(st.physics_state.obj_pos)
    ref_player_pos = np.asarray(st.physics_state.player_pos)
    ref_rules = np.asarray(obs.production_rules)
    ref_goal = np.asarray(obs.goal_atoms)

    yaws: list[float] = []
    seen_one_hots: list[int] = []
    total_steps = 0

    for t_idx in range(K):
        yaws.append(float(st.player_yaw))
        assert int(st.trial_idx) == t_idx
        assert int(st.trial_step) == 0
        assert float(st.trial_score) == pytest.approx(0.0, abs=1e-6)
        assert int(st.held_obj_idx) == -1
        assert np.allclose(np.asarray(st.physics_state.obj_pos), ref_obj_pos, atol=1e-5)
        assert np.allclose(np.asarray(st.physics_state.player_pos), ref_player_pos, atol=1e-5)
        assert np.array_equal(np.asarray(obs.production_rules), ref_rules)
        assert np.array_equal(np.asarray(obs.goal_atoms), ref_goal)

        rem = K - t_idx
        if rem > 5:
            assert int(obs.more_than_5_trials) == 1
        else:
            assert int(obs.more_than_5_trials) == 0
            seen_one_hots.append(int(np.argmax(np.asarray(obs.trials_remaining))))

        prev_until_last = float(obs.time_until_last_trial)
        for s_idx in range(T):
            act = make_action(move_fb=1, turn_yaw=(s_idx % 5), interact=1 if s_idx % 10 == 0 else 0)
            st, obs, _, done, info = jit_step(st, act)
            total_steps += 1
            assert int(st.episode_step) == total_steps
            cur_until_last = float(obs.time_until_last_trial)
            assert cur_until_last <= prev_until_last + 1e-5
            prev_until_last = cur_until_last
            if s_idx == T - 1:
                assert bool(done) is True
                assert bool(info["episode_done"]) is (t_idx == K - 1)
            else:
                assert bool(done) is False
                assert bool(info["episode_done"]) is False

        if t_idx + 1 < K:
            st, obs = jit_reset_trial(st, jax.random.PRNGKey(500 + t_idx))

    assert len({round(y, 4) for y in yaws}) >= 4
    assert len(set(seen_one_hots)) == 5
    assert float(obs.time_until_last_trial) == pytest.approx(0.0, abs=1e-4)

    # New episode reset loads new task and clears scores
    new_task = tasks_mod.generate_task(jax.random.PRNGKey(99), "eval", env_cfg)
    st_new, obs_new = jit_reset_episode(jax.random.PRNGKey(11), new_task)
    assert int(st_new.trial_idx) == 0
    assert int(st_new.episode_step) == 0
    assert float(st_new.episode_score) == pytest.approx(0.0, abs=1e-6)
    assert_observation_contract(obs_new, env_cfg)


# =============================================================================
# Workload 3: Table F.1 Probe Catalogue (15+) & Scripted-Agent Verification
# =============================================================================


@pytest.mark.tier4
@pytest.mark.feature("F3")
@pytest.mark.feature("F4")
@pytest.mark.feature("F5")
@pytest.mark.feature("F6")
@pytest.mark.feature("F8")
@pytest.mark.feature("F9")
def test_t4_probe_catalogue_15_plus_valid_and_runnable(tasks_mod, env_cfg: EnvConfig) -> None:
    names = tasks_mod.list_probe_tasks()
    assert len(names) >= 15
    assert len(set(names)) == len(names)

    _, jit_reset_episode, _, jit_step = get_compiled_env(env_cfg)
    for name in names:
        task = tasks_mod.get_probe_task(name, env_cfg)
        assert int(task.num_trials) >= 1
        assert int(task.trial_steps) > 0
        st, obs = jit_reset_episode(jax.random.PRNGKey(0), task)
        assert_observation_contract(obs, env_cfg)
        assert_valid_rgb(obs.rgb, (72, 96))
        for _ in range(5):
            st, obs, _, _, _ = jit_step(st, IDLE_ACTION)
        assert_pytree_finite(st)
        assert_observation_contract(obs, env_cfg)


def _solve_probe_dont_act(jit_reset_episode, jit_step, task, cfg: EnvConfig) -> None:
    st, _ = jit_reset_episode(jax.random.PRNGKey(0), task)
    T = int(task.trial_steps)
    for _ in range(T):
        st, _, _, done, _ = jit_step(st, IDLE_ACTION)
        if bool(done):
            break
    assert float(st.trial_score) >= 0.85 * T * cfg.dt_agent


def _solve_probe_dont_peek(jit_reset_episode, jit_step, task, cfg: EnvConfig) -> None:
    st, _ = jit_reset_episode(jax.random.PRNGKey(0), task)
    T = int(task.trial_steps)
    for step_idx in range(T):
        act = make_action(look_pitch=2) if step_idx < 10 else IDLE_ACTION
        st, _, _, done, _ = jit_step(st, act)
        if bool(done):
            break
    assert float(st.trial_score) >= 0.80 * T * cfg.dt_agent


def _solve_probe_chain_and_goal(
    jit_reset_episode,
    jit_step,
    task,
    kin: dict[str, float],
    cfg: EnvConfig,
    *,
    push_only: bool = False,
    avoid_dropoff: bool = False,
) -> None:
    st, obs = jit_reset_episode(jax.random.PRNGKey(0), task)
    chain = plan_constructive_chain(task)
    r_cond = np.asarray(task.rules.rule_cond, dtype=np.int32)
    r_spawns = np.asarray(task.rules.rule_spawns, dtype=np.int32)
    goal = np.asarray(task.rules.goal, dtype=np.int32)
    T = int(task.trial_steps)

    for r_idx in chain:
        sp_s, sp_c = int(r_spawns[r_idx, 0, 0]), int(r_spawns[r_idx, 0, 1])
        if int(goal[4]) == sp_s and int(goal[5]) == sp_c and find_objects(st, sp_s, sp_c):
            break
        c = r_cond[r_idx]
        s1, c1, s2, c2 = int(c[2]), int(c[3]), int(c[4]), int(c[5])
        base_sp = len(find_objects(st, sp_s, sp_c))
        for _attempt in range(3):
            if int(st.trial_step) >= T - 15 or len(find_objects(st, sp_s, sp_c)) > base_sp:
                break
            if s1 in (SHAPE_PLAYER, SHAPE_PLAYER_1, 6):
                targets = find_objects(st, s2, c2, unfrozen_only=True) or find_objects(st, s2, c2)
                if not targets:
                    break
                if int(c[1]) == PRED_HOLD and not push_only:
                    st, obs = navigate_and_grab(jit_step, st, obs, targets[0], kin, cfg, max_steps=80, avoid_dropoff=avoid_dropoff)
                else:
                    tx, ty = float(st.physics_state.obj_pos[targets[0], 0]), float(st.physics_state.obj_pos[targets[0], 1])
                    st, obs = navigate_to_xy(jit_step, st, obs, (tx, ty), kin, cfg, stop_dist=0.5, max_steps=80, avoid_dropoff=avoid_dropoff)
            else:
                a_list = find_objects(st, s1, c1, unfrozen_only=True) or find_objects(st, s1, c1)
                b_list = find_objects(st, s2, c2, unfrozen_only=True) or find_objects(st, s2, c2)
                if not a_list or not b_list or (s1 == s2 and c1 == c2 and len(a_list) < 2):
                    break
                idx_a = a_list[0]
                idx_b = b_list[1] if (a_list[0] == b_list[0] and len(b_list) > 1) else b_list[0]
                if idx_a != idx_b:
                    # Prefer carrying unfrozen object into frozen one
                    if bool(st.obj_frozen[idx_a]) and not bool(st.obj_frozen[idx_b]):
                        idx_a, idx_b = idx_b, idx_a
                    st, obs = run_bring_pair_together(
                        jit_step,
                        st,
                        obs,
                        idx_a,
                        idx_b,
                        kin,
                        cfg,
                        mode="push" if push_only else "carry",
                        max_steps=110,
                        avoid_dropoff=avoid_dropoff,
                    )
            for _ in range(4):
                if int(st.trial_step) >= T or len(find_objects(st, sp_s, sp_c)) > base_sp:
                    break
                st, obs, _, done, _ = jit_step(st, IDLE_ACTION)
                if bool(done):
                    break

    # Satisfy goal
    g_pred, gs1, gc1, gs2, gc2 = int(goal[1]), int(goal[2]), int(goal[3]), int(goal[4]), int(goal[5])
    if gs1 in (SHAPE_PLAYER, SHAPE_PLAYER_1, 6):
        targets = find_objects(st, gs2, gc2)
        if targets:
            t_idx = targets[0]
            if g_pred == PRED_HOLD and not push_only:
                st, obs = navigate_and_grab(jit_step, st, obs, t_idx, kin, cfg, max_steps=80, avoid_dropoff=avoid_dropoff)
            elif g_pred == PRED_SEE:
                tpos = tuple(map(float, st.physics_state.obj_pos[t_idx]))
                for _ in range(25):
                    st, obs, _, _, _ = jit_step(st, step_look_at(st, tpos, kin, cfg=cfg))
            else:
                tpos = st.physics_state.obj_pos[t_idx]
                st, obs = navigate_to_xy(jit_step, st, obs, (float(tpos[0]), float(tpos[1])), kin, cfg, stop_dist=0.55, max_steps=80, avoid_dropoff=avoid_dropoff)
    else:
        for _attempt in range(2):
            if float(st.trial_score) > 0.0 or int(st.trial_step) >= T - 5:
                break
            a_list = find_objects(st, gs1, gc1, unfrozen_only=True) or find_objects(st, gs1, gc1)
            b_list = find_objects(st, gs2, gc2, unfrozen_only=True) or find_objects(st, gs2, gc2)
            if not a_list or not b_list:
                break
            idx_a = a_list[0]
            idx_b = b_list[1] if (a_list[0] == b_list[0] and len(b_list) > 1) else b_list[0]
            if idx_a == idx_b:
                break
            if bool(st.obj_frozen[idx_a]) and not bool(st.obj_frozen[idx_b]):
                idx_a, idx_b = idx_b, idx_a
            st, obs = run_bring_pair_together(
                jit_step, st, obs, idx_a, idx_b, kin, cfg, mode="push" if push_only else "carry", max_steps=100, avoid_dropoff=avoid_dropoff
            )

    hold_act = make_action(interact=1) if (g_pred == PRED_HOLD and not push_only and int(st.held_obj_idx) >= 0) else IDLE_ACTION
    for _ in range(min(15, max(1, T - int(st.trial_step)))):
        st, obs, _, done, _ = jit_step(st, hold_act)
        if bool(done):
            break
    assert float(st.trial_score) > 0.0


def _solve_probe_spacer_tool(jit_reset_episode, jit_step, task, kin: dict[str, float], cfg: EnvConfig) -> None:
    st, obs = jit_reset_episode(jax.random.PRNGKey(0), task)
    goal = np.asarray(task.rules.goal, dtype=np.int32)
    r_cond = np.asarray(task.rules.rule_cond, dtype=np.int32)
    r_act = np.asarray(task.rules.rule_active, dtype=bool)
    r_spawns = np.asarray(task.rules.rule_spawns, dtype=np.int32)
    forbidden_types = set()
    for r in range(len(r_act)):
        if r_act[r] and np.all(r_spawns[r, :, 0] == SHAPE_NONE) and int(r_cond[r, 2]) in (SHAPE_PLAYER, SHAPE_PLAYER_1, 6):
            forbidden_types.add((int(r_cond[r, 4]), int(r_cond[r, 5])))

    a_list = find_objects(st, int(goal[2]), int(goal[3]))
    b_list = find_objects(st, int(goal[4]), int(goal[5]))
    spacers = [
        i for i in find_objects(st, unfrozen_only=True)
        if (int(st.obj_shape[i]), int(st.obj_color[i])) not in forbidden_types
        and i not in a_list and i not in b_list
    ]
    if spacers and a_list and b_list:
        sp = spacers[0]
        ta = a_list[0]
        tb = b_list[0]
        st, obs = navigate_and_grab(jit_step, st, obs, sp, kin, cfg, max_steps=70)
        for _ in range(90):
            pa = np.asarray(st.physics_state.obj_pos[ta], dtype=np.float32)
            pb = np.asarray(st.physics_state.obj_pos[tb], dtype=np.float32)
            px = float(st.physics_state.player_pos[0, 0])
            py = float(st.physics_state.player_pos[0, 1])
            vec = pb[:2] - pa[:2]
            dist = float(np.linalg.norm(vec))
            if float(st.trial_score) > 0.0 or dist <= 1.35:
                act = make_action(interact=1)
                st, obs, _, done, _ = jit_step(st, act)
                if bool(done):
                    break
                continue
            unit = vec / max(dist, 1e-6)
            d_pl_a = math.hypot(float(pa[0]) - px, float(pa[1]) - py)
            if d_pl_a < 0.95:
                act = step_look_at(
                    st, (float(pa[0]), float(pa[1]), float(pa[2])), kin, interact=1, move_fb=2, cfg=cfg
                )
            else:
                behind = (float(pa[0]) - 1.25 * float(unit[0]), float(pa[1]) - 1.25 * float(unit[1]))
                d_b = math.hypot(behind[0] - px, behind[1] - py)
                if d_b < 0.45:
                    act = step_look_at(
                        st, (float(pb[0]), float(pb[1]), float(pb[2])), kin, interact=1, move_fb=1, cfg=cfg
                    )
                else:
                    act = step_steer_toward(st, behind, kin, move_fb=1, interact=1, align_thresh=0.45)
            st, obs, _, done, _ = jit_step(st, act)
            if bool(done):
                break
    else:
        _solve_probe_chain_and_goal(jit_reset_episode, jit_step, task, kin, cfg, push_only=True)
        return
    for _ in range(10):
        st, obs, _, done, _ = jit_step(st, IDLE_ACTION)
        if bool(done):
            break
    assert float(st.trial_score) > 0.0


def _solve_probe_antimatter(jit_reset_episode, jit_step, task, kin: dict[str, float], cfg: EnvConfig) -> None:
    st, obs = jit_reset_episode(jax.random.PRNGKey(0), task)
    goal = np.asarray(task.rules.goal, dtype=np.int32)
    a_list = find_objects(st, int(goal[2]), int(goal[3]))
    b_list = find_objects(st, int(goal[4]), int(goal[5]))
    if a_list and b_list:
        pa = np.asarray(st.physics_state.obj_pos[a_list[0]], dtype=np.float32)
        pb = np.asarray(st.physics_state.obj_pos[b_list[0]], dtype=np.float32)
        mid = (0.5 * float(pa[0] + pb[0]), 0.5 * float(pa[1] + pb[1]))
        st, obs = navigate_to_xy(jit_step, st, obs, mid, kin, cfg, stop_dist=0.25, max_steps=80)
        if float(st.trial_score) == 0.0:
            st, obs = run_bring_pair_together(jit_step, st, obs, a_list[0], b_list[0], kin, cfg, mode="carry", max_steps=90)
    for _ in range(15):
        st, obs, _, done, _ = jit_step(st, IDLE_ACTION)
        if bool(done):
            break
    assert float(st.trial_score) > 0.0


def _solve_probe_protect_the_egg(jit_reset_episode, jit_step, task, kin: dict[str, float], cfg: EnvConfig) -> None:
    st, obs = jit_reset_episode(jax.random.PRNGKey(0), task)
    goal = np.asarray(task.rules.goal, dtype=np.int32)
    eggs = find_objects(st, int(goal[4]), int(goal[5]))
    assert eggs
    st, obs = navigate_and_grab(jit_step, st, obs, eggs[0], kin, cfg, max_steps=60)
    T = int(task.trial_steps)
    while int(st.trial_step) < T:
        st, obs, _, done, _ = jit_step(st, make_action(interact=1))
        if bool(done):
            break
    assert float(st.trial_score) >= 0.35 * T * cfg.dt_agent


def _solve_probe_two_doors(jit_reset_episode, jit_reset_trial, jit_step, task, kin: dict[str, float], cfg: EnvConfig) -> None:
    st, obs = jit_reset_episode(jax.random.PRNGKey(0), task)
    goal = np.asarray(task.rules.goal, dtype=np.int32)
    T = int(task.trial_steps)
    door_x = 8.5 * float(cfg.tile_size)
    door_y = 5.5 * float(cfg.tile_size)
    for trial in range(int(task.num_trials)):
        targets = find_objects(st, int(goal[4]), int(goal[5]))
        if targets:
            t_idx = targets[0]
            # Push East door shutter (5, 8) through if blocking doorway
            for _ in range(min(45, max(0, T - int(st.trial_step) - 10))):
                east_wall = [
                    i
                    for i in find_objects(st, SHAPE_WALL)
                    if abs(float(st.physics_state.obj_pos[i, 0]) - door_x) < 0.7
                    and abs(float(st.physics_state.obj_pos[i, 1]) - door_y) < 0.7
                ]
                px = float(st.physics_state.player_pos[0, 0])
                if not east_wall or px >= door_x + 0.55:
                    break
                act = step_steer_toward(st, (door_x + 1.2, door_y), kin, move_fb=1, interact=0, align_thresh=0.45)
                st, obs, _, done, _ = jit_step(st, act)
                if bool(done):
                    break
            tx, ty = float(st.physics_state.obj_pos[t_idx, 0]), float(st.physics_state.obj_pos[t_idx, 1])
            st, obs = navigate_and_grab(jit_step, st, obs, t_idx, kin, cfg, max_steps=max(1, min(90, T - int(st.trial_step) - 5)))
            if float(st.trial_score) == 0.0 and int(st.trial_step) < T:
                st, obs = navigate_to_xy(jit_step, st, obs, (tx, ty), kin, cfg, stop_dist=0.5, max_steps=max(1, min(40, T - int(st.trial_step))))
        while int(st.trial_step) < T:
            st, obs, _, done, _ = jit_step(st, IDLE_ACTION)
            if bool(done):
                break
        if float(st.episode_score) > 0.0:
            break
        if trial + 1 < int(task.num_trials):
            st, obs = jit_reset_trial(st, jax.random.PRNGKey(100 + trial))
    assert float(st.episode_score) > 0.0


@pytest.mark.tier4
@pytest.mark.feature("F3")
@pytest.mark.feature("F4")
@pytest.mark.feature("F5")
@pytest.mark.feature("F6")
@pytest.mark.feature("F8")
@pytest.mark.feature("F9")
def test_t4_probe_scripted_agent_verification(tasks_mod, env_cfg: EnvConfig) -> None:
    available = tasks_mod.list_probe_tasks()
    assert len(available) >= 15

    _, jit_reset_episode, jit_reset_trial, jit_step = get_compiled_env(env_cfg)
    kin = calibrate_kinematics(env_cfg)

    probe_specs = [
        ("dont_act", ["dont_act", "don't act"]),
        ("dont_peek", ["dont_peek", "don't peek"]),
        ("wrong_pair_disappears", ["wrong_pair_disappears", "wrong pair disappears"]),
        ("push_dont_lift", ["push_dont_lift", "push, don't lift"]),
        ("spacer_tool", ["spacer_tool", "spacer tool"]),
        ("crafting_pyramid", ["crafting_pyramid", "crafting pyramid"]),
        ("antimatter", ["antimatter"]),
        ("pyramid_in_a_haystack", ["pyramid_in_a_haystack", "pyramid in a haystack"]),
        ("protect_the_egg", ["protect_the_egg", "protect the egg"]),
        ("two_doors", ["two_doors", "two doors"]),
        ("object_permanence_yellow_cube", ["object_permanence_yellow_cube", "object permanence: yellow cube"]),
        ("object_permanence_black_cube", ["object_permanence_black_cube", "object permanence: black cube"]),
        ("irreversible_production", ["irreversible_production", "irreversible production"]),
        ("small_workstation", ["small_workstation", "small workstation"]),
    ]

    passed_count = 0
    for canonical, aliases in probe_specs:
        name = resolve_probe_name(aliases, available)
        task = tasks_mod.get_probe_task(name, env_cfg)
        if canonical == "dont_act":
            _solve_probe_dont_act(jit_reset_episode, jit_step, task, env_cfg)
        elif canonical == "dont_peek":
            _solve_probe_dont_peek(jit_reset_episode, jit_step, task, env_cfg)
        elif canonical == "push_dont_lift":
            _solve_probe_chain_and_goal(jit_reset_episode, jit_step, task, kin, env_cfg, push_only=True)
        elif canonical == "spacer_tool":
            _solve_probe_spacer_tool(jit_reset_episode, jit_step, task, kin, env_cfg)
        elif canonical == "antimatter":
            _solve_probe_antimatter(jit_reset_episode, jit_step, task, kin, env_cfg)
        elif canonical == "protect_the_egg":
            _solve_probe_protect_the_egg(jit_reset_episode, jit_step, task, kin, env_cfg)
        elif canonical == "two_doors":
            _solve_probe_two_doors(jit_reset_episode, jit_reset_trial, jit_step, task, kin, env_cfg)
        elif canonical == "small_workstation":
            _solve_probe_chain_and_goal(jit_reset_episode, jit_step, task, kin, env_cfg, avoid_dropoff=True)
        else:
            _solve_probe_chain_and_goal(jit_reset_episode, jit_step, task, kin, env_cfg)
        passed_count += 1

    assert passed_count >= 10


# =============================================================================
# Workload 4: Full WebSocket UI Gameplay Session Smoke Test
# =============================================================================


@pytest.mark.tier4
@pytest.mark.feature("F1")
@pytest.mark.feature("F4")
@pytest.mark.feature("F8")
@pytest.mark.feature("F9")
@pytest.mark.feature("F10")
def test_t4_webui_full_gameplay_session_smoke(live_webui_url: str, play_server_mod, tasks_mod) -> None:
    from websockets.sync.client import connect

    assert callable(play_server_mod.main)

    # 1. HTTP GET /
    with urllib.request.urlopen(f"{live_webui_url}/", timeout=10.0) as resp:
        assert resp.status == 200
        assert "text/html" in resp.headers.get("Content-Type", "").lower()
        html = resp.read().decode("utf-8", errors="replace")
    assert "<canvas" in html.lower()

    probes = tasks_mod.list_probe_tasks()
    probe_a = resolve_probe_name(["wrong_pair_disappears", "wrong pair disappears"], probes)
    ws_url = http_to_ws_url(live_webui_url, discover_ws_route(play_server_mod))

    # 2. First WS gameplay session
    with connect(ws_url, open_timeout=10.0) as ws:
        init_msg = ws_recv_json(ws, timeout=30.0)
        init_hud = extract_hud(init_msg)
        for key in ("goal", "rules", "trial_idx", "num_trials", "time_remaining", "score"):
            assert key in init_hud

        # Start trial
        m = ws_send_and_recv(ws, {"type": "start_trial"}, timeout=30.0) if init_hud.get("phase") == "pre_trial" else init_msg
        f_start = decode_ws_frame(m)
        assert_valid_rgb(f_start, expected_hw=f_start.shape[:2], min_std=1.0)
        assert f_start.shape[1] * 3 == f_start.shape[0] * 4

        # Select probe
        p_msg = ws_send_and_recv(ws, {"type": "select_probe", "name": probe_a}, timeout=30.0)
        if extract_hud(p_msg).get("phase") == "pre_trial":
            p_msg = ws_send_and_recv(ws, {"type": "start_trial"}, timeout=30.0)
        f_probe = decode_ws_frame(p_msg)
        t_start = float(extract_hud(p_msg)["time_remaining"])

        # Step gameplay inputs (WASD, turn, pitch, jump, grab/drop)
        actions = [
            [1, 0, 2, 1, 0, 0],
            [1, 1, 3, 1, 0, 0],
            [0, 0, 4, 2, 1, 1],
            [2, 2, 1, 0, 0, 2],
        ]
        last_msg = p_msg
        for act in actions:
            last_msg = ws_send_and_recv(ws, {"type": "step", "action": act}, timeout=30.0)
        hud_after = extract_hud(last_msg)
        f_after = decode_ws_frame(last_msg)
        assert float(hud_after["time_remaining"]) < t_start
        assert float(hud_after["score"]) >= 0.0 and math.isfinite(float(hud_after["score"]))
        assert float(hud_after.get("fps", 0.0)) >= 0.0
        assert float(np.abs(f_after.astype(np.float32) - f_probe.astype(np.float32)).mean()) > 0.1

        # Toggle reveal rules on and off
        rev_on = ws_send_and_recv(ws, {"type": "toggle_reveal"})
        assert extract_hud(rev_on).get("revealed") is True
        rev_off = ws_send_and_recv(ws, {"type": "toggle_reveal"})
        assert extract_hud(rev_off).get("revealed") is False

        # Reset trial
        rst = ws_send_and_recv(ws, {"type": "reset_trial"})
        if extract_hud(rst).get("phase") == "pre_trial":
            rst = ws_send_and_recv(ws, {"type": "start_trial"})
        assert float(extract_hud(rst)["time_remaining"]) >= t_start - 0.3
        assert float(extract_hud(rst)["score"]) == pytest.approx(0.0, abs=1e-5)

        # Select seed
        s_msg = ws_send_and_recv(ws, {"type": "select_seed", "seed": 123}, timeout=90.0)
        if extract_hud(s_msg).get("phase") == "pre_trial":
            s_msg = ws_send_and_recv(ws, {"type": "start_trial"}, timeout=30.0)
        decode_ws_frame(s_msg)

    # 3. Reconnect second WS session cleanly
    with connect(ws_url, open_timeout=10.0) as ws2:
        m2 = ws_recv_json(ws2, timeout=30.0)
        if "frame_b64" not in m2 and "frame" not in m2:
            m2 = ws_send_and_recv(ws2, {"type": "start_trial"}, timeout=30.0)
        decode_ws_frame(m2)


# =============================================================================
# Workload 5: Procedural Train / Eval Benchmark-Style Episode Simulation
# =============================================================================


@pytest.mark.tier4
@pytest.mark.feature("F2")
@pytest.mark.feature("F3")
@pytest.mark.feature("F4")
@pytest.mark.feature("F5")
@pytest.mark.feature("F6")
@pytest.mark.feature("F7")
@pytest.mark.feature("F9")
def test_t4_procedural_train_eval_benchmark_simulation(xland_env, tasks_mod, env_cfg: EnvConfig) -> None:
    B = 8
    T = 150
    train_tasks = [tasks_mod.generate_task(jax.random.PRNGKey(100 + i), "train", env_cfg) for i in range(B)]
    eval_tasks = [tasks_mod.generate_task(jax.random.PRNGKey(100 + i), "eval", env_cfg) for i in range(B)]

    def _topo_sigs(ts):
        return {
            np.asarray(t.topology.grid_heights).tobytes()
            + np.asarray(t.topology.ramp_pos).tobytes()
            + np.asarray(t.topology.ramp_active).tobytes()
            for t in ts
        }

    assert _topo_sigs(train_tasks).isdisjoint(_topo_sigs(eval_tasks))

    # Reachability of active initial objects from spawn
    for t in train_tasks + eval_tasks:
        act = np.asarray(t.init_obj_active, dtype=bool)
        pos = np.asarray(t.init_obj_pos, dtype=np.float32)
        for idx in np.flatnonzero(act):
            assert is_xy_reachable(t.topology, (float(pos[idx, 0]), float(pos[idx, 1])), env_cfg)

    jit_vmap_reset = jax.jit(jax.vmap(xland_env.reset_episode))
    jit_vmap_step = jax.jit(jax.vmap(xland_env.step))

    for split_tasks in (train_tasks, eval_tasks):
        stacked = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *split_tasks)
        states, obs0 = jit_vmap_reset(jax.random.split(jax.random.PRNGKey(55), B), stacked)
        init_pos = np.asarray(states.physics_state.player_pos[:, 0, :2])
        max_disp = np.zeros((B,), dtype=np.float32)

        for step_idx in range(T):
            act = make_action(
                move_fb=1,
                turn_yaw=3 if step_idx % 9 == 0 else 2,
                jump=1 if step_idx % 20 == 0 else 0,
                interact=1 if step_idx % 15 == 0 else 0,
            )
            batch_act = jnp.broadcast_to(act, (B, 6))
            states, obs, rews, dones, _ = jit_vmap_step(states, batch_act)
            assert_pytree_finite(states)
            rew_np = np.asarray(rews)
            assert np.all((rew_np >= 0.0) & (rew_np <= env_cfg.dt_agent + 1e-6))
            rgb_np = np.asarray(obs.rgb)
            assert rgb_np.shape == (B, 72, 96, 3) and rgb_np.dtype == np.uint8
            assert np.all(rgb_np.astype(np.float32).std(axis=(1, 2, 3)) > 1.0)
            cur_pos = np.asarray(states.physics_state.player_pos[:, 0, :2])
            max_disp = np.maximum(max_disp, np.linalg.norm(cur_pos - init_pos, axis=-1))

        assert float(max_disp.max()) > 0.5
        max_possible = np.array([float(t.trial_steps) * env_cfg.dt_agent + 1e-4 for t in split_tasks])
        scores = np.asarray(states.trial_score)
        assert np.all((scores >= 0.0) & (scores <= max_possible))
