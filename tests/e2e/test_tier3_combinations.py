"""Tier 3 Opaque-Box E2E Tests: Pairwise Cross-Feature Combinations (12 tests).

Collection-safe: top-level imports ONLY stdlib, jax, numpy, pytest, M1 contracts, and _helpers.
All M2-M5 modules are lazily imported inside fixtures or test bodies.
"""

from __future__ import annotations

import json
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xland_jax.config import EnvConfig
from xland_jax.physics import PhysicsBackend
from xland_jax.types import (
    COLOR_BLACK,
    COLOR_HIDDEN,
    COLOR_NONE,
    COLOR_PURPLE,
    COLOR_YELLOW,
    Observation,
    PRED_HIDDEN_RULE,
    PRED_HOLD,
    PRED_NEAR,
    PRED_SEE,
    PRED_TOUCHING,
    SHAPE_CUBE,
    SHAPE_HIDDEN_RULE,
    SHAPE_PLAYER,
    SHAPE_PYRAMID,
    SHAPE_SPHERE,
    SHAPE_WALL,
    WorldTopology,
    hidden_obj_token,
    hidden_pred_token,
)
from tests.e2e._helpers import (
    IDLE_ACTION,
    assert_observation_contract,
    assert_pytree_finite,
    assert_valid_rgb,
    bfs_reachable_tiles,
    calibrate_kinematics,
    calibrate_pair_surface_offset,
    decode_ws_frame,
    discover_ws_route,
    encode_rule_row,
    extract_hud,
    find_objects,
    get_compiled_topology_gen,
    http_to_ws_url,
    infer_grid_transpose,
    make_action,
    make_custom_task,
    make_flat_topology,
    navigate_and_grab,
    navigate_to_xy,
    run_bring_pair_together,
    select_ramp_axis,
    step_look_at,
    step_steer_toward,
    ws_recv_json,
    ws_send_and_recv,
)


@pytest.mark.tier3
@pytest.mark.feature("F2")
@pytest.mark.feature("F5")
@pytest.mark.feature("F7")
@pytest.mark.feature("F9")
def test_t3_heterogeneous_vmap_tasks_topologies_frozen_multitrial(xland_env, tasks_mod, env_cfg: EnvConfig) -> None:
    trial_lens = [75, 100, 120, 150, 200, 300]
    num_trials_list = [2, 2, 3, 4, 5, 6]
    tasks = []
    for i, (ts, nt) in enumerate(zip(trial_lens, num_trials_list)):
        t = tasks_mod.generate_task(jax.random.PRNGKey(10 + i), "train" if i % 2 == 0 else "eval", env_cfg)
        t = t.replace(trial_steps=jnp.int32(ts), num_trials=jnp.int32(nt))
        tasks.append(t)
    stacked = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *tasks)
    B = len(tasks)

    ep_keys = jax.random.split(jax.random.PRNGKey(42), B)
    states, obs = jax.jit(jax.vmap(xland_env.reset_episode))(ep_keys, stacked)
    init_obj_pos = np.asarray(states.physics_state.obj_pos)
    init_obs_rules = np.asarray(obs.production_rules)

    jit_step = jax.jit(jax.vmap(xland_env.step))
    jit_reset_cond = jax.jit(
        jax.vmap(
            lambda done, s, k: jax.lax.cond(
                done,
                lambda: xland_env.reset_trial(s, k)[0],
                lambda: s,
            )
        )
    )

    actions = jnp.broadcast_to(make_action(move_fb=1, turn_yaw=3), (B, 6))
    rng = jax.random.PRNGKey(99)
    done_steps = {i: [] for i in range(B)}

    for step_idx in range(1, 161):
        states, obs, _, dones, _ = jit_step(states, actions)
        assert_pytree_finite(states)
        for i in range(B):
            if bool(dones[i]):
                done_steps[i].append(step_idx)
        rng, sub = jax.random.split(rng)
        rkeys = jax.random.split(sub, B)
        states = jit_reset_cond(dones, states, rkeys)

        # Immediately after reset_trial on slots with trial_steps <= 150
        for i, ts in enumerate(trial_lens):
            if step_idx == ts:
                assert int(states.trial_idx[i]) == 1
                assert int(states.trial_step[i]) == 0
                assert float(states.trial_score[i]) == pytest.approx(0.0, abs=1e-6)
                assert np.allclose(np.asarray(states.physics_state.obj_pos[i]), init_obj_pos[i], atol=1e-5)
                assert np.array_equal(np.asarray(obs.production_rules[i]), init_obs_rules[i])
                assert np.array_equal(np.asarray(states.obj_frozen[i]), np.asarray(tasks[i].init_obj_frozen))

    for i, ts in enumerate(trial_lens):
        if ts <= 160:
            assert done_steps[i][0] == ts
        else:
            assert done_steps[i] == []
            assert int(states.trial_idx[i]) == 0


@pytest.mark.tier3
@pytest.mark.feature("F3")
@pytest.mark.feature("F4")
@pytest.mark.feature("F6")
def test_t3_see_avatar_occlusion_not_predicate_camera_pitch_yaw(xland_env, env_cfg: EnvConfig) -> None:
    kin = calibrate_kinematics(env_cfg)
    jit_step = jax.jit(xland_env.step)

    # (A) Object-to-object see occluded by player avatar: not(see(yellow_sphere, black_sphere))
    topo = make_flat_topology(env_cfg, spawn_xy=(8.25, 6.2))
    task_a = make_custom_task(
        env_cfg,
        topology=topo,
        goal=(1, PRED_SEE, SHAPE_SPHERE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_BLACK),
        objects=[
            {"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (6.0, 8.25, 0.4), "frozen": True},
            {"shape": SHAPE_SPHERE, "color": COLOR_BLACK, "pos": (10.5, 8.25, 0.4), "frozen": True},
        ],
    )
    st, obs = xland_env.reset_episode(jax.random.PRNGKey(0), task_a)
    st, obs, rew0, _, info0 = jit_step(st, IDLE_ACTION)
    assert float(rew0) == pytest.approx(0.0, abs=1e-6)
    if "goal_satisfied" in info0:
        assert bool(info0["goal_satisfied"]) is False

    st, obs = navigate_to_xy(jit_step, st, obs, (8.25, 8.25), kin, env_cfg, stop_dist=0.2, max_steps=60)
    st, obs, rew_occ, _, info_occ = jit_step(st, IDLE_ACTION)
    assert float(rew_occ) == pytest.approx(env_cfg.dt_agent, abs=1e-5)
    if "goal_satisfied" in info_occ:
        assert bool(info_occ["goal_satisfied"]) is True

    st, obs = navigate_to_xy(jit_step, st, obs, (8.25, 10.5), kin, env_cfg, stop_dist=0.25, max_steps=60)
    st, obs, rew_clear, _, _ = jit_step(st, IDLE_ACTION)
    assert float(rew_clear) == pytest.approx(0.0, abs=1e-6)

    # (B) Player see(player, yellow_cube) with yaw alignment + pitch up to sky
    task_b = make_custom_task(
        env_cfg,
        goal=(0, PRED_SEE, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW),
        objects=[{"shape": SHAPE_CUBE, "color": COLOR_YELLOW, "pos": (11.5, 8.25, 0.5), "frozen": True}],
    )
    stb, _ = xland_env.reset_episode(jax.random.PRNGKey(1), task_b)
    c_slot = env_cfg.pool.cube_slice.start
    cpos = tuple(map(float, stb.physics_state.obj_pos[c_slot]))
    # Turn toward cube until seen
    seen = False
    for _ in range(25):
        stb, _, rewb, _, _ = jit_step(stb, step_look_at(stb, cpos, kin))
        if float(rewb) > 0.0:
            seen = True
            break
    assert seen
    # Pitch straight up at sky -> no longer seen
    for _ in range(15):
        stb, _, rew_sky, _, _ = jit_step(stb, make_action(look_pitch=2))
    assert float(rew_sky) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.tier3
@pytest.mark.feature("F3")
@pytest.mark.feature("F6")
@pytest.mark.feature("F9")
def test_t3_grab_hold_drop_throw_production_rules_and_hand_obs(
    xland_env, physics_backend: PhysicsBackend, env_cfg: EnvConfig
) -> None:
    kin = calibrate_kinematics(env_cfg)
    jit_step = jax.jit(xland_env.step)
    task = make_custom_task(
        env_cfg,
        goal=(0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_BLACK),
        rules=[((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_PURPLE, SHAPE_CUBE, COLOR_YELLOW), [(SHAPE_CUBE, COLOR_BLACK)])],
        objects=[
            {"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (9.4, 8.25, 0.35)},
            {"shape": SHAPE_CUBE, "color": COLOR_YELLOW, "pos": (12.0, 8.25, 0.35), "frozen": True},
        ],
        rule_consume_frozen=[True],
    )
    st, obs = xland_env.reset_episode(jax.random.PRNGKey(0), task)
    p_slot = env_cfg.pool.cube_slice.start
    y_slot = p_slot + 1

    st, obs = navigate_and_grab(jit_step, st, obs, p_slot, kin, env_cfg, max_steps=40)
    assert int(obs.is_holding) == 1
    assert 0.0 < float(obs.hand_distance) <= 1.0
    assert float(obs.hand_force) >= 0.0
    assert float(obs.reward) == pytest.approx(0.0, abs=1e-6)

    # Drop
    st, obs, _, _, _ = jit_step(st, make_action(interact=2))
    assert int(obs.is_holding) == 0
    assert float(obs.hand_distance) == pytest.approx(0.0, abs=1e-6)
    assert float(obs.hand_force) == pytest.approx(0.0, abs=1e-6)

    # Bring purple cube into touching yellow cube -> spawns black cube
    st, obs = run_bring_pair_together(jit_step, st, obs, p_slot, y_slot, kin, env_cfg, mode="carry", max_steps=100)
    for _ in range(10):
        st, obs, _, _, _ = jit_step(st, IDLE_ACTION)
        if not bool(st.obj_active[p_slot]) and not bool(st.obj_active[y_slot]):
            break
    black_cubes = find_objects(st, SHAPE_CUBE, COLOR_BLACK)
    assert len(black_cubes) == 1

    # Grab spawned black cube -> earns continuous reward until dropped
    st, obs = navigate_and_grab(jit_step, st, obs, black_cubes[0], kin, env_cfg, max_steps=60)
    assert int(st.held_obj_idx) == black_cubes[0]
    assert float(obs.reward) == pytest.approx(env_cfg.dt_agent, abs=1e-5)

    st, obs, rew_drop, _, _ = jit_step(st, make_action(interact=2))
    assert int(obs.is_holding) == 0
    assert float(rew_drop) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.tier3
@pytest.mark.feature("F5")
@pytest.mark.feature("F6")
@pytest.mark.feature("F7")
def test_t3_procedural_split_disjointness_taskgen_frozen_hiding(xland_env, tasks_mod, env_cfg: EnvConfig) -> None:
    jit_step = jax.jit(xland_env.step)
    train_sigs = set()
    eval_sigs = set()
    for split, sigs in (("train", train_sigs), ("eval", eval_sigs)):
        for i in range(24):
            t = tasks_mod.generate_task(jax.random.PRNGKey(2000 + i), split, env_cfg)
            sigs.add(np.asarray(t.topology.grid_heights).tobytes() + np.asarray(t.topology.ramp_active).tobytes())
            st, obs = xland_env.reset_episode(jax.random.PRNGKey(i), t)
            assert np.array_equal(np.asarray(obs.production_rules), np.asarray(t.rules.obs_rules_masked))
            st, obs, rew, _, info = jit_step(st, IDLE_ACTION)
            assert float(rew) == pytest.approx(0.0, abs=1e-6)
            if "goal_satisfied" in info:
                assert bool(info["goal_satisfied"]) is False
            assert_observation_contract(obs, env_cfg)
    assert train_sigs.isdisjoint(eval_sigs)


@pytest.mark.tier3
@pytest.mark.feature("F4")
@pytest.mark.feature("F5")
@pytest.mark.feature("F6")
def test_t3_rendering_all_modes_with_spawning_despawning_and_elevation(
    xland_env, renderer_mod, worldgen_mod, env_cfg: EnvConfig
) -> None:
    kin = calibrate_kinematics(env_cfg)
    jit_step = jax.jit(xland_env.step)

    # Locate a worldgen topology with a ramp for elevation testing
    gen_train = get_compiled_topology_gen(worldgen_mod, "train", env_cfg)
    chosen = None
    for seed in range(64):
        topo = gen_train(jax.random.PRNGKey(seed))
        ract = np.asarray(topo.ramp_active, dtype=bool)
        if not ract.any():
            continue
        gh = np.asarray(topo.grid_heights, dtype=np.int32)
        transpose = infer_grid_transpose(topo, env_cfg)
        ts = env_cfg.tile_size
        for idx in np.flatnonzero(ract):
            rx, ry = float(topo.ramp_pos[idx, 0]), float(topo.ramp_pos[idx, 1])
            angle = select_ramp_axis(topo, int(idx), env_cfg, transpose=transpose)
            if angle is None:
                continue
            for sign in (1.0, -1.0):
                p_a = (rx - sign * math.cos(angle) * ts, ry - sign * math.sin(angle) * ts)
                p_b = (rx + sign * math.cos(angle) * ts, ry + sign * math.sin(angle) * ts)
                if not (1.0 < p_a[0] < 15.5 and 1.0 < p_a[1] < 15.5 and 1.0 < p_b[0] < 15.5 and 1.0 < p_b[1] < 15.5):
                    continue
                ix_a, iy_a = int(p_a[0] // ts), int(p_a[1] // ts)
                ix_b, iy_b = int(p_b[0] // ts), int(p_b[1] // ts)
                ha = int(gh[ix_a, iy_a] if transpose else gh[iy_a, ix_a])
                hb = int(gh[ix_b, iy_b] if transpose else gh[iy_b, ix_b])
                if hb == ha + 1:
                    chosen = (topo, p_a, p_b, ha)
                    break
            if chosen is not None:
                break
        if chosen is not None:
            break
    assert chosen is not None
    topo, low_xy, high_xy, ha = chosen
    z_low = ha * env_cfg.height_step
    topo = topo.replace(spawn_pos=jnp.array([low_xy[0], low_xy[1], z_low + 0.6], jnp.float32))

    task = make_custom_task(
        env_cfg,
        topology=topo,
        rules=[((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_PURPLE, SHAPE_CUBE, COLOR_YELLOW), [(SHAPE_PYRAMID, COLOR_BLACK)])],
        objects=[
            {"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (low_xy[0], low_xy[1], z_low + 0.4)},
            {"shape": SHAPE_CUBE, "color": COLOR_YELLOW, "pos": (low_xy[0], low_xy[1], z_low + 0.4)},
        ],
    )
    st, obs_pre = xland_env.reset_episode(jax.random.PRNGKey(0), task)
    assert_valid_rgb(obs_pre.rgb, (72, 96))
    hr_pre = renderer_mod.render_rgb(
        st.task.topology, st.physics_state.obj_pos, st.physics_state.obj_quat,
        st.obj_shape, st.obj_color, st.obj_active, st.physics_state.player_pos[0],
        float(st.player_yaw), float(st.player_pitch), 600, 800,
    )
    td_pre = renderer_mod.render_top_down(
        st.task.topology, st.physics_state.obj_pos, st.physics_state.obj_quat,
        st.obj_shape, st.obj_color, st.obj_active, st.physics_state.player_pos[0],
        float(st.player_yaw), 256, 256,
    )
    assert_valid_rgb(hr_pre, (600, 800))
    assert_valid_rgb(td_pre, (256, 256))

    # Walk up ramp to alter elevation & trigger rule / move player
    for _ in range(40):
        st, obs_post, _, _, _ = jit_step(st, step_steer_toward(st, high_xy, kin, move_fb=1))
    assert_valid_rgb(obs_post.rgb, (72, 96))
    td_post = renderer_mod.render_top_down(
        st.task.topology, st.physics_state.obj_pos, st.physics_state.obj_quat,
        st.obj_shape, st.obj_color, st.obj_active, st.physics_state.player_pos[0],
        float(st.player_yaw), 256, 256,
    )
    assert float(np.abs(np.asarray(obs_post.rgb, np.float32) - np.asarray(obs_pre.rgb, np.float32)).mean()) > 0.5
    assert float(np.abs(np.asarray(td_post, np.float32) - np.asarray(td_pre, np.float32)).mean()) > 0.1


@pytest.mark.tier3
@pytest.mark.feature("F1")
@pytest.mark.feature("F8")
@pytest.mark.feature("F9")
@pytest.mark.feature("F10")
def test_t3_webui_probe_switching_trial_reset_reveal_and_stepping(
    live_webui_url: str, play_server_mod, tasks_mod
) -> None:
    from websockets.sync.client import connect

    probes = tasks_mod.list_probe_tasks()
    assert len(probes) >= 2
    p1 = probes[0]
    p2 = probes[1]

    ws_url = http_to_ws_url(live_webui_url, discover_ws_route(play_server_mod))
    with connect(ws_url, open_timeout=10.0) as ws:
        init_msg = ws_recv_json(ws, timeout=30.0)
        assert "trial_idx" in extract_hud(init_msg)

        m1 = ws_send_and_recv(ws, {"type": "select_probe", "name": p1}, timeout=30.0)
        if extract_hud(m1).get("phase") == "pre_trial":
            m1 = ws_send_and_recv(ws, {"type": "start_trial"}, timeout=30.0)
        f1 = decode_ws_frame(m1)
        assert f1.shape[2] == 3 and float(f1.astype(np.float32).std()) > 1.0

        m2 = ws_send_and_recv(ws, {"type": "select_probe", "name": p2}, timeout=30.0)
        if extract_hud(m2).get("phase") == "pre_trial":
            m2 = ws_send_and_recv(ws, {"type": "start_trial"}, timeout=30.0)
        f2 = decode_ws_frame(m2)
        assert f2.shape[2] == 3

        t_before = float(extract_hud(m2)["time_remaining"])
        for _ in range(4):
            m2 = ws_send_and_recv(ws, {"type": "step", "action": [1, 0, 4, 1, 0, 0]}, timeout=30.0)
        assert float(extract_hud(m2)["time_remaining"]) < t_before

        rev = ws_send_and_recv(ws, {"type": "toggle_reveal"})
        assert extract_hud(rev).get("revealed") is True
        unrev = ws_send_and_recv(ws, {"type": "toggle_reveal"})
        assert extract_hud(unrev).get("revealed") is False

        rst = ws_send_and_recv(ws, {"type": "reset_trial"})
        if extract_hud(rst).get("phase") == "pre_trial":
            rst = ws_send_and_recv(ws, {"type": "start_trial"})
        assert float(extract_hud(rst)["time_remaining"]) >= t_before - 0.3
        assert float(extract_hud(rst)["score"]) == pytest.approx(0.0, abs=1e-5)


@pytest.mark.tier3
@pytest.mark.feature("F3")
@pytest.mark.feature("F5")
@pytest.mark.feature("F6")
def test_t3_ramp_navigation_and_one_way_dropoff_with_reachability(
    xland_env, worldgen_mod, env_cfg: EnvConfig
) -> None:
    kin = calibrate_kinematics(env_cfg)
    jit_step = jax.jit(xland_env.step)

    # 1. Ramp climb on worldgen ramp topology + reachability check
    gen_train = get_compiled_topology_gen(worldgen_mod, "train", env_cfg)
    chosen = None
    for seed in range(64):
        topo = gen_train(jax.random.PRNGKey(seed))
        ract = np.asarray(topo.ramp_active, dtype=bool)
        if not ract.any():
            continue
        gh = np.asarray(topo.grid_heights, dtype=np.int32)
        transpose = infer_grid_transpose(topo, env_cfg)
        ts = env_cfg.tile_size
        for idx in np.flatnonzero(ract):
            rx, ry = float(topo.ramp_pos[idx, 0]), float(topo.ramp_pos[idx, 1])
            angle = select_ramp_axis(topo, int(idx), env_cfg, transpose=transpose)
            if angle is None:
                continue
            for sign in (1.0, -1.0):
                p_a = (rx - sign * math.cos(angle) * ts, ry - sign * math.sin(angle) * ts)
                p_b = (rx + sign * math.cos(angle) * ts, ry + sign * math.sin(angle) * ts)
                if not (0.5 < p_a[0] < 16.0 and 0.5 < p_a[1] < 16.0 and 0.5 < p_b[0] < 16.0 and 0.5 < p_b[1] < 16.0):
                    continue
                ix_a, iy_a = int(p_a[0] // ts), int(p_a[1] // ts)
                ix_b, iy_b = int(p_b[0] // ts), int(p_b[1] // ts)
                ha = int(gh[ix_a, iy_a] if transpose else gh[iy_a, ix_a])
                hb = int(gh[ix_b, iy_b] if transpose else gh[iy_b, ix_b])
                if hb == ha + 1:
                    chosen = (topo, p_a, p_b, ha, hb)
                    break
            if chosen is not None:
                break
        if chosen is not None:
            break
    assert chosen is not None
    topo, low_xy, high_xy, ha, hb = chosen
    assert len(bfs_reachable_tiles(topo, env_cfg)) >= 4

    topo_climb = topo.replace(spawn_pos=jnp.array([low_xy[0], low_xy[1], ha * env_cfg.height_step + 0.6], jnp.float32))
    t_climb = make_custom_task(
        env_cfg,
        topology=topo_climb,
        goal=(0, PRED_NEAR, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW),
        objects=[{"shape": SHAPE_CUBE, "color": COLOR_YELLOW, "pos": (high_xy[0], high_xy[1], hb * env_cfg.height_step + 0.35), "frozen": True}],
    )
    st, _ = xland_env.reset_episode(jax.random.PRNGKey(0), t_climb)
    z0 = float(st.physics_state.player_pos[0, 2])
    max_z = z0
    reached_near = False
    for _ in range(45):
        st, _, rew, _, _ = jit_step(st, step_steer_toward(st, high_xy, kin, move_fb=1))
        max_z = max(max_z, float(st.physics_state.player_pos[0, 2]))
        if float(rew) > 0.0:
            reached_near = True
    assert max_z >= z0 + 0.6 * env_cfg.height_step
    assert reached_near

    # 2. One-way cliff drop-off h=1 -> h=0 (cannot climb back up)
    cliff = WorldTopology.zeros(env_cfg)
    gh_c = np.zeros((11, 11), dtype=np.int32)
    gh_c[:, :5] = 1
    bpos = np.zeros((env_cfg.max_terrain_boxes, 3), dtype=np.float32)
    bsize = np.zeros((env_cfg.max_terrain_boxes, 3), dtype=np.float32)
    bcol = np.zeros((env_cfg.max_terrain_boxes, 3), dtype=np.float32)
    bact = np.zeros((env_cfg.max_terrain_boxes,), dtype=bool)
    bpos[0], bsize[0], bcol[0], bact[0] = [3.75, 8.25, 0.0], [3.75, 8.25, 1.0], [0.7, 0.7, 0.7], True
    bpos[1], bsize[1], bcol[1], bact[1] = [12.0, 8.25, -0.5], [4.5, 8.25, 0.5], [0.7, 0.7, 0.7], True
    cliff = cliff.replace(
        grid_heights=jnp.asarray(gh_c),
        box_pos=jnp.asarray(bpos),
        box_size=jnp.asarray(bsize),
        box_color=jnp.asarray(bcol),
        box_active=jnp.asarray(bact),
        spawn_pos=jnp.array([6.0, 8.25, 1.6], jnp.float32),
    )
    st_c, _ = xland_env.reset_episode(jax.random.PRNGKey(0), make_custom_task(env_cfg, topology=cliff))
    for _ in range(30):
        st_c, _, _, _, _ = jit_step(st_c, step_steer_toward(st_c, (9.5, 8.25), kin, move_fb=1))
    assert float(st_c.physics_state.player_pos[0, 2]) < 1.0
    for _ in range(30):
        st_c, _, _, _, _ = jit_step(st_c, step_steer_toward(st_c, (5.5, 8.25), kin, move_fb=1))
    assert float(st_c.physics_state.player_pos[0, 2]) < 1.0


@pytest.mark.tier3
@pytest.mark.feature("F3")
@pytest.mark.feature("F6")
def test_t3_frozen_objects_vs_physics_grab_push_and_rule_consumption(
    xland_env, physics_backend: PhysicsBackend, env_cfg: EnvConfig
) -> None:
    kin = calibrate_kinematics(env_cfg)
    jit_step = jax.jit(xland_env.step)

    for consume_frozen in (False, True):
        task = make_custom_task(
            env_cfg,
            rules=[((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_PURPLE, SHAPE_CUBE, COLOR_YELLOW), [(SHAPE_SPHERE, COLOR_BLACK)])],
            objects=[
                {"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (9.4, 8.25, 0.35), "frozen": True},
                {"shape": SHAPE_CUBE, "color": COLOR_YELLOW, "pos": (7.0, 8.25, 0.35), "frozen": False},
            ],
            rule_consume_frozen=[consume_frozen],
        )
        st, obs = xland_env.reset_episode(jax.random.PRNGKey(0), task)
        frz_slot = env_cfg.pool.cube_slice.start
        mov_slot = frz_slot + 1
        frz_init = np.asarray(st.physics_state.obj_pos[frz_slot], dtype=np.float32)

        # Grabbing & pushing frozen cube fails
        for _ in range(10):
            st, obs, _, _, _ = jit_step(st, step_look_at(st, tuple(map(float, frz_init)), kin, interact=1, move_fb=1))
            assert int(obs.is_holding) == 0 and int(st.held_obj_idx) == -1
        assert float(np.linalg.norm(np.asarray(st.physics_state.obj_pos[frz_slot]) - frz_init)) < 1e-3

        # Bring movable yellow cube to frozen purple cube
        st, obs = run_bring_pair_together(jit_step, st, obs, mov_slot, frz_slot, kin, env_cfg, mode="carry", max_steps=90)
        for _ in range(8):
            st, obs, _, _, _ = jit_step(st, IDLE_ACTION)
        assert int(st.obj_active[env_cfg.pool.sphere_slice.start]) == 1
        assert bool(st.obj_active[mov_slot]) is False
        assert bool(st.obj_active[frz_slot]) is (not consume_frozen)


@pytest.mark.tier3
@pytest.mark.feature("F6")
@pytest.mark.feature("F9")
def test_t3_all_three_hiding_mechanisms_and_rule_execution_parity(
    xland_env, physics_backend: PhysicsBackend, env_cfg: EnvConfig
) -> None:
    offset = calibrate_pair_surface_offset(physics_backend, env_cfg, SHAPE_CUBE, SHAPE_CUBE)
    goal = (0, PRED_NEAR, SHAPE_PLAYER, COLOR_NONE, SHAPE_SPHERE, COLOR_BLACK)
    rules = [
        ((0, PRED_TOUCHING, SHAPE_CUBE, COLOR_PURPLE, SHAPE_CUBE, COLOR_YELLOW), [(SHAPE_SPHERE, COLOR_BLACK)]),
        ((0, PRED_NEAR, SHAPE_CUBE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_BLACK), [(SHAPE_SPHERE, COLOR_YELLOW)]),
    ]
    objs = [
        {"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (8.25, 8.25, 0.35), "frozen": True},
        {"shape": SHAPE_CUBE, "color": COLOR_YELLOW, "pos": (8.25 + offset + 0.0003, 8.25, 0.35), "frozen": True},
    ]

    m_full = np.zeros((16, 26), dtype=np.int32)
    m_full[0] = encode_rule_row([0, PRED_HIDDEN_RULE, SHAPE_HIDDEN_RULE, COLOR_HIDDEN, SHAPE_HIDDEN_RULE, COLOR_HIDDEN])
    m_full[1] = encode_rule_row([0, PRED_HIDDEN_RULE, SHAPE_HIDDEN_RULE, COLOR_HIDDEN, SHAPE_HIDDEN_RULE, COLOR_HIDDEN])

    h1, h2 = hidden_obj_token(1), hidden_obj_token(2)
    m_obj = np.zeros((16, 26), dtype=np.int32)
    m_obj[0] = encode_rule_row([0, PRED_TOUCHING, h1, COLOR_HIDDEN, SHAPE_CUBE, COLOR_YELLOW], [(h2, COLOR_HIDDEN)])
    m_obj[1] = encode_rule_row([0, PRED_NEAR, h1, COLOR_HIDDEN, h2, COLOR_HIDDEN], [(SHAPE_SPHERE, COLOR_YELLOW)])

    p1, p2 = hidden_pred_token(1), hidden_pred_token(2)
    m_pred = np.zeros((16, 26), dtype=np.int32)
    m_pred[0] = encode_rule_row([0, p1, SHAPE_CUBE, COLOR_PURPLE, SHAPE_CUBE, COLOR_YELLOW], [(SHAPE_SPHERE, COLOR_BLACK)])
    m_pred[1] = encode_rule_row([0, p2, SHAPE_CUBE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_BLACK], [(SHAPE_SPHERE, COLOR_YELLOW)])

    jit_step = jax.jit(xland_env.step)
    results = []
    for masked in (None, jnp.asarray(m_full), jnp.asarray(m_obj), jnp.asarray(m_pred)):
        t = make_custom_task(
            env_cfg,
            goal=goal,
            rules=rules,
            objects=objs,
            rule_consume_frozen=[True, True],
            obs_rules_masked=masked,
        )
        st, obs = xland_env.reset_episode(jax.random.PRNGKey(0), t)
        assert int(obs.goal_atoms[0, 1]) == PRED_NEAR
        assert int(obs.goal_atoms[0, 4]) == SHAPE_SPHERE
        rews = []
        for _ in range(10):
            st, obs, rew, _, _ = jit_step(st, IDLE_ACTION)
            rews.append(float(rew))
        results.append((rews, np.asarray(st.obj_active), obs))

    base_rews, base_act, _ = results[0]
    for rews, act, _ in results[1:]:
        assert np.allclose(rews, base_rews, atol=1e-6)
        assert np.array_equal(act, base_act)
    assert int(results[1][2].production_rules[0, 1]) == PRED_HIDDEN_RULE
    assert int(results[2][2].production_rules[0, 2]) == h1 and int(results[2][2].production_rules[1, 2]) == h1
    assert int(results[3][2].production_rules[0, 1]) == p1 and int(results[3][2].production_rules[1, 1]) == p2


@pytest.mark.tier3
@pytest.mark.feature("F2")
@pytest.mark.feature("F3")
@pytest.mark.feature("F4")
@pytest.mark.feature("F6")
def test_t3_pool_saturation_runaway_duplication_and_empty_spawn_destruction(xland_env, env_cfg: EnvConfig) -> None:
    kin = calibrate_kinematics(env_cfg)
    jit_step = jax.jit(xland_env.step)
    task = make_custom_task(
        env_cfg,
        rules=[
            ((0, PRED_NEAR, SHAPE_PLAYER, COLOR_NONE, SHAPE_SPHERE, COLOR_YELLOW), [(SHAPE_SPHERE, COLOR_YELLOW), (SHAPE_SPHERE, COLOR_YELLOW)]),
            ((0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW), []),
        ],
        objects=[
            {"shape": SHAPE_SPHERE, "color": COLOR_YELLOW, "pos": (8.5, 8.25, 0.35)},
            {"shape": SHAPE_CUBE, "color": COLOR_YELLOW, "pos": (9.4, 8.25, 0.35)},
        ],
    )
    st, obs = xland_env.reset_episode(jax.random.PRNGKey(0), task)
    for _ in range(10):
        st, obs, _, _, _ = jit_step(st, IDLE_ACTION)
    assert int(st.obj_active[env_cfg.pool.sphere_slice].sum()) <= env_cfg.pool.num_spheres
    assert_pytree_finite(st)
    assert_valid_rgb(obs.rgb, (72, 96))

    c_slot = env_cfg.pool.cube_slice.start
    st, obs = navigate_and_grab(jit_step, st, obs, c_slot, kin, env_cfg, max_steps=40)
    assert not bool(st.obj_active[c_slot])
    assert int(obs.is_holding) == 0
    # Player remains active and responsive
    p0 = np.asarray(st.physics_state.player_pos[0], dtype=np.float32)
    st, obs, _, _, _ = jit_step(st, make_action(move_fb=1))
    p1 = np.asarray(st.physics_state.player_pos[0], dtype=np.float32)
    assert float(np.linalg.norm(p1[:2] - p0[:2])) > 1e-3
    assert_valid_rgb(obs.rgb, (72, 96))


@pytest.mark.tier3
@pytest.mark.feature("F2")
@pytest.mark.feature("F9")
def test_t3_trial_timing_observations_across_boundary_k_values(xland_env, env_cfg: EnvConfig) -> None:
    T = 75
    num_trials = 7
    dt_trial = T * env_cfg.dt_agent
    task = make_custom_task(env_cfg, trial_steps=T, num_trials=num_trials)
    jit_step = jax.jit(xland_env.step)
    jit_reset_trial = jax.jit(xland_env.reset_trial)

    st, obs = xland_env.reset_episode(jax.random.PRNGKey(0), task)
    seen_one_hot = []
    for t_idx in range(num_trials):
        rem = num_trials - t_idx
        if rem > 5:
            assert int(obs.more_than_5_trials) == 1
            assert np.allclose(np.asarray(obs.trials_remaining), 0.0)
        else:
            assert int(obs.more_than_5_trials) == 0
            vec = np.asarray(obs.trials_remaining)
            assert float(vec.sum()) == pytest.approx(1.0, abs=1e-5)
            seen_one_hot.append(int(np.argmax(vec)))
        assert float(obs.duration_of_last_trial) == pytest.approx(dt_trial, abs=1e-3)
        exp_next = dt_trial if (t_idx + 1 < num_trials) else 0.0
        assert float(obs.duration_of_next_trial) == pytest.approx(exp_next, abs=1e-3)

        for s_idx in range(T):
            st, obs, _, done, info = jit_step(st, IDLE_ACTION)
            exp_left = (T - (s_idx + 1)) * env_cfg.dt_agent
            assert float(obs.time_left_in_current_trial) == pytest.approx(exp_left, abs=1e-3)
            exp_until = max(0.0, (num_trials - 2 - t_idx) * dt_trial + exp_left)
            assert float(obs.time_until_last_trial) == pytest.approx(exp_until, abs=1e-3)
            if s_idx == T - 1:
                assert bool(done) is True
                assert bool(info["episode_done"]) is (t_idx == num_trials - 1)
            else:
                assert bool(done) is False
                assert bool(info["episode_done"]) is False

        if t_idx + 1 < num_trials:
            st, obs = jit_reset_trial(st, jax.random.PRNGKey(t_idx + 1))

    assert len(set(seen_one_hot)) == 5


@pytest.mark.tier3
@pytest.mark.feature("F4")
@pytest.mark.feature("F6")
def test_t3_renderer_raycast_parity_with_see_predicate_and_los(
    xland_env, renderer_mod, env_cfg: EnvConfig
) -> None:
    kin = calibrate_kinematics(env_cfg)
    jit_step = jax.jit(xland_env.step)
    topo = make_flat_topology(env_cfg, spawn_xy=(6.0, 8.25))
    task = make_custom_task(
        env_cfg,
        topology=topo,
        goal=(0, PRED_SEE, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW),
        rules=[((0, PRED_SEE, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_PURPLE), [(SHAPE_SPHERE, COLOR_BLACK)])],
        objects=[
            {"shape": SHAPE_CUBE, "color": COLOR_YELLOW, "pos": (8.5, 8.25, 0.5), "frozen": True},
            {"shape": SHAPE_WALL, "color": COLOR_BLACK, "pos": (10.0, 8.25, 1.0), "frozen": True},
            {"shape": SHAPE_CUBE, "color": COLOR_PURPLE, "pos": (12.0, 8.25, 0.5), "frozen": True},
        ],
    )
    st, _ = xland_env.reset_episode(jax.random.PRNGKey(0), task)
    y_slot = env_cfg.pool.cube_slice.start
    p_slot = y_slot + 1
    ypos = tuple(map(float, st.physics_state.obj_pos[y_slot]))

    seen_yellow = False
    for _ in range(25):
        st, obs, rew, _, _ = jit_step(st, step_look_at(st, ypos, kin))
        if float(rew) > 0.0:
            seen_yellow = True
            break
    assert seen_yellow
    # Purple cube behind wall must NOT be seen, so black sphere does NOT spawn
    assert int(st.obj_active[env_cfg.pool.sphere_slice.start]) == 0

    eye = st.physics_state.player_pos[0] + jnp.array([0.0, 0.0, env_cfg.render.eye_height_offset], jnp.float32)
    los_yellow = renderer_mod.check_line_of_sight(
        st.task.topology, st.physics_state.obj_pos, st.physics_state.obj_quat,
        st.obj_shape, st.obj_active, st.physics_state.player_pos[0],
        eye, st.physics_state.obj_pos[y_slot], env_cfg.max_objects, y_slot,
    )
    los_purple = renderer_mod.check_line_of_sight(
        st.task.topology, st.physics_state.obj_pos, st.physics_state.obj_quat,
        st.obj_shape, st.obj_active, st.physics_state.player_pos[0],
        eye, st.physics_state.obj_pos[p_slot], env_cfg.max_objects, p_slot,
    )
    assert bool(los_yellow) is True
    assert bool(los_purple) is False
    assert_valid_rgb(obs.rgb, (72, 96))
