"""Unit and CPU smoke tests for PureJaxRL-faithful PPO-RNN, wrappers, sweep, and exploit hunt."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agents.exploit_hunt import (
    EXPLOIT_HUNT_PROBES,
    detect_physics_exploits,
    load_base_config,
    main as exploit_hunt_main,
)
from agents.networks import ActorCriticRNN, MultiCategorical, ScannedRNN
from agents.ppo_rnn import (
    PPOConfig,
    _build_arg_parser as ppo_arg_parser,
    build_wrapper_and_network,
    make_train,
    record_eval_gif,
    run_training,
)
from agents.sweep import (
    DEFAULT_SWEEP_YAML,
    build_worker_command,
    load_sweep_yaml,
    main as sweep_main,
    sample_sweep_configs,
    write_sweep_reports,
)
from agents.wrappers import SingleTrialXLandWrapper, make_fast_env_config
from xland_jax.config import ACTION_DIMS
from xland_jax.tasks import get_probe_task
from xland_jax.types import Observation


def test_multi_categorical_exact_math() -> None:
    """Verify MultiCategorical log_prob, entropy, sample, mode, and flat-logit equivalence."""
    rng = jax.random.PRNGKey(7)
    t_dim, b_dim = 5, 4
    keys = jax.random.split(rng, len(ACTION_DIMS) + 2)
    logits = tuple(
        jax.random.normal(keys[i], (t_dim, b_dim, d), dtype=jnp.float32)
        for i, d in enumerate(ACTION_DIMS)
    )
    dist = MultiCategorical(logits=logits)
    assert dist.action_dims == ACTION_DIMS

    # Sampling shape, bounds, and determinism
    act1 = dist.sample(keys[-2])
    act2 = dist.sample(keys[-2])
    assert act1.shape == (t_dim, b_dim, len(ACTION_DIMS))
    assert act1.dtype == jnp.int32
    np.testing.assert_array_equal(np.asarray(act1), np.asarray(act2))
    for i, d in enumerate(ACTION_DIMS):
        assert int(jnp.min(act1[..., i])) >= 0
        assert int(jnp.max(act1[..., i])) < d

    # Exact log_prob check against manual log_softmax
    manual_lp = jnp.zeros((t_dim, b_dim), dtype=jnp.float32)
    manual_ent_heads = []
    manual_modes = []
    for i, head_l in enumerate(logits):
        lsm = jax.nn.log_softmax(head_l, axis=-1)
        p = jnp.exp(lsm)
        manual_lp = manual_lp + jnp.take_along_axis(lsm, act1[..., i : i + 1], axis=-1)[..., 0]
        manual_ent_heads.append(-jnp.sum(p * lsm, axis=-1))
        manual_modes.append(jnp.argmax(head_l, axis=-1).astype(jnp.int32))

    manual_per_head_ent = jnp.stack(manual_ent_heads, axis=-1)
    manual_total_ent = jnp.sum(manual_per_head_ent, axis=-1)
    manual_mode = jnp.stack(manual_modes, axis=-1)

    np.testing.assert_allclose(np.asarray(dist.log_prob(act1)), np.asarray(manual_lp), atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(dist.per_head_entropy()), np.asarray(manual_per_head_ent), atol=1e-6
    )
    np.testing.assert_allclose(np.asarray(dist.entropy()), np.asarray(manual_total_ent), atol=1e-6)
    np.testing.assert_array_equal(np.asarray(dist.mode()), np.asarray(manual_mode))

    # Flat logits equivalence
    flat = jnp.concatenate(logits, axis=-1)
    dist_flat = MultiCategorical.from_flat_logits(flat, ACTION_DIMS)
    np.testing.assert_allclose(
        np.asarray(dist_flat.log_prob(act1)), np.asarray(dist.log_prob(act1)), atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(dist_flat.entropy()), np.asarray(dist.entropy()), atol=1e-6
    )


def test_scanned_rnn_reset_masking() -> None:
    """Verify ScannedRNN resets hidden state to zeros on done=True and preserves carry on False."""
    t_dim, b_dim, feat_dim, hidden_size = 4, 2, 16, 12
    rnn = ScannedRNN()
    rng = jax.random.PRNGKey(11)
    k_init, k_in = jax.random.split(rng)

    ins = jax.random.normal(k_in, (t_dim, b_dim, feat_dim), dtype=jnp.float32)
    resets = jnp.array(
        [
            [False, False],
            [False, False],
            [True, False],   # Reset env 0 at t=2; keep env 1 carry
            [False, False],
        ],
        dtype=jnp.bool_,
    )
    init_h = ScannedRNN.initialize_carry(b_dim, hidden_size)
    params = rnn.init(k_init, init_h, (ins, resets))
    _, ys = rnn.apply(params, init_h, (ins, resets))

    # Fresh single-step pass for t=2 starting from zero carry
    fresh_h = ScannedRNN.initialize_carry(b_dim, hidden_size)
    _, y_fresh = rnn.apply(
        params,
        fresh_h,
        (ins[2:3], jnp.zeros((1, b_dim), dtype=jnp.bool_)),
    )

    # Env 0 was reset at t=2 -> must exactly match fresh zero-carry output
    np.testing.assert_allclose(np.asarray(ys[2, 0]), np.asarray(y_fresh[0, 0]), atol=1e-6)
    # Env 1 was NOT reset at t=2 -> must differ from fresh zero-carry output
    assert float(jnp.max(jnp.abs(ys[2, 1] - y_fresh[0, 1]))) > 1e-4


def test_rollout_vs_update_scanned_rnn_equivalence() -> None:
    """Confirm zero off-by-one bug: rollout step-by-step == batched update scan with last_done."""
    t_dim, b_dim, hidden_size = 6, 3, 24
    net = ActorCriticRNN(
        action_dims=ACTION_DIMS,
        hidden_size=hidden_size,
        cnn_features=16,
        prop_features=16,
    )
    cfg = make_fast_env_config(shadows=False)
    base_obs = Observation.zeros(cfg)

    rng = jax.random.PRNGKey(23)
    k_init, k_rgb, k_act, k_h = jax.random.split(rng, 4)

    # Create distinct random observations at every (t, b)
    rgb_seq = jax.random.randint(k_rgb, (t_dim, b_dim, 72, 96, 3), 0, 256, dtype=jnp.uint8)
    obs_seq = jax.tree_util.tree_map(
        lambda x: jnp.broadcast_to(x, (t_dim, b_dim) + x.shape).copy(),
        base_obs,
    ).replace(rgb=rgb_seq)

    # Synthetic episode boundaries: env 0 resets after t=1, env 1 after t=3, env 2 never
    next_done_seq = jnp.array(
        [
            [False, False, False],
            [True, False, False],
            [False, False, False],
            [False, True, False],
            [False, False, False],
            [False, False, False],
        ],
        dtype=jnp.bool_,
    )
    init_last_done = jnp.array([False, True, False], dtype=jnp.bool_)
    initial_hstate = jax.random.normal(k_h, (b_dim, hidden_size), dtype=jnp.float32)

    params = net.init(
        k_init,
        initial_hstate,
        (
            jax.tree_util.tree_map(lambda x: x[:1], obs_seq),
            init_last_done[None, :],
        ),
    )

    # Step-by-step rollout exactly mirroring ppo_rnn._env_step
    h = initial_hstate
    last_done = init_last_done
    rollout_vals = []
    rollout_lps = []
    rollout_actions = []
    recorded_last_dones = []

    act_keys = jax.random.split(k_act, t_dim)
    for t in range(t_dim):
        obs_t = jax.tree_util.tree_map(lambda x: x[t : t + 1], obs_seq)
        h, pi_t, val_t = net.apply(params, h, (obs_t, last_done[None, :]))
        act_t = pi_t.sample(act_keys[t])
        lp_t = pi_t.log_prob(act_t)

        rollout_vals.append(jnp.squeeze(val_t, axis=0))
        rollout_lps.append(jnp.squeeze(lp_t, axis=0))
        rollout_actions.append(jnp.squeeze(act_t, axis=0))
        recorded_last_dones.append(last_done)

        last_done = next_done_seq[t]

    rollout_vals_arr = jnp.stack(rollout_vals, axis=0)
    rollout_lps_arr = jnp.stack(rollout_lps, axis=0)
    rollout_actions_arr = jnp.stack(rollout_actions, axis=0)
    last_done_seq = jnp.stack(recorded_last_dones, axis=0)

    # Batched update forward pass mirroring ppo_rnn._loss_fn
    final_h_batch, pi_batch, val_batch = net.apply(
        params, initial_hstate, (obs_seq, last_done_seq)
    )
    lp_batch = pi_batch.log_prob(rollout_actions_arr)

    np.testing.assert_allclose(np.asarray(val_batch), np.asarray(rollout_vals_arr), atol=1e-5)
    np.testing.assert_allclose(np.asarray(lp_batch), np.asarray(rollout_lps_arr), atol=1e-5)
    np.testing.assert_allclose(np.asarray(final_h_batch), np.asarray(h), atol=1e-5)

    # Sanity check: using next_done_seq (off-by-one bug) MUST diverge from rollout
    _, _, val_wrong = net.apply(params, initial_hstate, (obs_seq, next_done_seq))
    assert float(jnp.max(jnp.abs(val_wrong - rollout_vals_arr))) > 1e-4


def test_single_trial_wrapper_reset_autoreset_and_telemetry() -> None:
    """Test SingleTrialXLandWrapper reset, auto-reset on done, step_vec parity, and telemetry."""
    cfg = make_fast_env_config(shadows=False)
    # Short 4-step probe task so auto-reset happens rapidly on CPU
    short_task = get_probe_task("dont_act", cfg=cfg).replace(
        trial_steps=jnp.int32(4), num_trials=jnp.int32(1)
    )
    wrapper = SingleTrialXLandWrapper(task=short_task, cfg=cfg)
    assert wrapper.cfg.render.shadows is False

    rng = jax.random.PRNGKey(3)
    state, obs = wrapper.reset(rng)
    assert obs.rgb.shape == (72, 96, 3)
    assert obs.rgb.dtype == jnp.uint8
    assert int(state.env_state.trial_step) == 0

    noop = jnp.array([0, 0, 2, 1, 0, 0], dtype=jnp.int32)
    step_keys = jax.random.split(jax.random.PRNGKey(99), 5)
    expected_keys = {
        "returned_episode_returns",
        "returned_episode_lengths",
        "returned_episode",
        "max_player_z",
        "min_player_z",
        "max_player_speed",
        "max_obj_speed",
        "out_of_bounds",
        "nan_flag",
        "max_hand_force",
        "rule_fired",
        "goal_satisfied",
        "is_holding",
    }

    for step_idx in range(4):
        state, obs, reward, done, info = wrapper.step(state, noop, step_keys[step_idx])
        assert expected_keys.issubset(info.keys())
        assert not bool(info["nan_flag"])
        assert not bool(info["out_of_bounds"])
        if step_idx < 3:
            assert not bool(done)
            assert not bool(info["returned_episode"])
        else:
            # Step 4 finishes trial and auto-resets!
            assert bool(done)
            assert bool(info["returned_episode"])
            assert int(info["returned_episode_lengths"]) == 4
            assert float(info["returned_episode_returns"]) > 0.0  # dont_act rewards staying still
            # Wrapper state has been cleanly auto-reset to step 0
            assert int(state.env_state.trial_step) == 0
            assert int(state.episode_lengths) == 0

    # Verify step_vec matches jax.vmap(wrapper.step) bit-for-bit across non-terminal & terminal steps
    v_keys = jax.random.split(jax.random.PRNGKey(5), 2)
    s_vec, _ = wrapper.reset_vec(v_keys)
    s_vmap, _ = jax.vmap(wrapper.reset)(v_keys)
    acts = jnp.stack([noop, noop], axis=0)
    for step_idx in range(4):
        rk = jax.random.split(jax.random.PRNGKey(200 + step_idx), 2)
        s_vec, o_vec, r_vec, d_vec, i_vec = wrapper.step_vec(s_vec, acts, rk)
        s_vmap, o_vmap, r_vmap, d_vmap, i_vmap = jax.vmap(wrapper.step)(s_vmap, acts, rk)
        np.testing.assert_allclose(np.asarray(r_vec), np.asarray(r_vmap), atol=1e-6)
        np.testing.assert_array_equal(np.asarray(d_vec), np.asarray(d_vmap))
        np.testing.assert_array_equal(np.asarray(o_vec.rgb), np.asarray(o_vmap.rgb))
        np.testing.assert_allclose(
            np.asarray(i_vec["returned_episode_returns"]),
            np.asarray(i_vmap["returned_episode_returns"]),
            atol=1e-6,
        )

    # Verify procedural seed wrapper construction
    proc_wrapper = SingleTrialXLandWrapper(procedural_seed=42, split="train")
    ps, pobs = proc_wrapper.reset(jax.random.PRNGKey(1))
    assert int(ps.env_state.task.num_trials) == 1
    assert pobs.rgb.shape == (72, 96, 3)


def test_ppo_rnn_cpu_smoke_and_param_update() -> None:
    """Fast CPU smoke test: make_train compiles, runs, produces finite losses, updates params."""
    config = PPOConfig(
        probe="navigation_find_the_cube",
        num_envs=2,
        num_steps=4,
        num_minibatches=2,
        update_epochs=2,
        total_timesteps=16,  # 2 full PPO updates
        hidden_size=32,
        cnn_features=32,
        prop_features=32,
        wandb_mode="disabled",
        eval_gif_end=False,
    )
    assert config.num_updates == 2

    # Record initial params with same seed for update check
    wrapper, network = build_wrapper_and_network(config)
    rng = jax.random.PRNGKey(config.seed)
    _, reset_rng, init_rng = jax.random.split(rng, 3)
    _, obsv = wrapper.reset_vec(jax.random.split(reset_rng, config.num_envs))
    init_h = ScannedRNN.initialize_carry(config.num_envs, config.hidden_size)
    init_params = network.init(
        init_rng,
        init_h,
        (
            jax.tree_util.tree_map(lambda x: x[None, ...], obsv),
            jnp.zeros((1, config.num_envs), dtype=jnp.bool_),
        ),
    )

    train_fn = jax.jit(make_train(config))
    out = train_fn(rng)
    metrics = jax.device_get(out["metrics"])
    final_params = jax.device_get(out["runner_state"].train_state.params)

    for key in (
        "total_loss",
        "policy_loss",
        "value_loss",
        "entropy",
        "approx_kl",
        "grad_norm",
        "max_player_z",
        "max_player_speed",
        "max_obj_speed",
    ):
        arr = np.asarray(metrics[key])
        assert arr.shape[0] == 2
        assert np.all(np.isfinite(arr)), f"Non-finite metric {key}: {arr}"

    assert int(np.sum(metrics["nan_steps"])) == 0

    # Confirm parameters actually updated
    diffs = jax.tree_util.tree_leaves(
        jax.tree_util.tree_map(
            lambda a, b: float(jnp.max(jnp.abs(a - b))), init_params, final_params
        )
    )
    assert max(diffs) > 0.0, "Parameters did not update during PPO training!"


def test_run_training_and_eval_gif_smoke(tmp_path: Path) -> None:
    """Verify chunked run_training writes summary JSON and record_eval_gif produces valid GIF."""
    config = PPOConfig(
        probe="dont_act",
        num_envs=2,
        num_steps=4,
        num_minibatches=2,
        update_epochs=1,
        total_timesteps=8,
        hidden_size=32,
        cnn_features=32,
        prop_features=32,
        log_interval_updates=1,
        output_dir=str(tmp_path / "run"),
        run_name="smoke_run",
        wandb_mode="disabled",
        eval_gif_end=False,
    )
    result_path = tmp_path / "summary.json"
    summary = run_training(config, result_json_path=result_path)
    assert result_path.exists()
    assert summary["total_env_steps"] == 8
    assert summary["nan_count"] == 0
    assert np.isfinite(summary["final_entropy"])

    # Fast 3-step GIF recording smoke test
    wrapper, network = build_wrapper_and_network(config)
    _, obsv = wrapper.reset(jax.random.PRNGKey(0))
    init_h = ScannedRNN.initialize_carry(1, config.hidden_size)
    params = network.init(
        jax.random.PRNGKey(1),
        init_h,
        (
            jax.tree_util.tree_map(lambda x: x[None, None, ...], obsv),
            jnp.zeros((1, 1), dtype=jnp.bool_),
        ),
    )
    gif_file, eval_stats = record_eval_gif(
        params, config, tmp_path / "rollout.gif", num_steps=3, seed=0
    )
    assert gif_file.exists()
    assert gif_file.stat().st_size > 100
    assert eval_stats["gif_frames"] == 3
    assert eval_stats["eval_nan_steps"] == 0


def test_sweep_and_exploit_hunt_tooling(tmp_path: Path) -> None:
    """Test 32-run deterministic sweep sampling, Slurm env ordering, JSON validity, and exploit flags."""
    spec = load_sweep_yaml(DEFAULT_SWEEP_YAML)
    assert spec["wandb_entity"] is None
    assert spec["wandb_project"] == "xland-jax"

    cfgs_a = sample_sweep_configs(spec, output_dir=tmp_path / "s1", wandb_mode="disabled")
    cfgs_b = sample_sweep_configs(spec, output_dir=tmp_path / "s1", wandb_mode="disabled")
    assert len(cfgs_a) == 32
    assert [c.to_dict() for c in cfgs_a] == [c.to_dict() for c in cfgs_b]
    for c in cfgs_a:
        assert c.num_envs % c.num_minibatches == 0
        assert c.wandb_entity is None
        assert c.wandb_project == "xland-jax"
        assert 1e-4 <= c.lr <= 3e-3
        assert 1e-3 <= c.ent_coef <= 5e-2
        assert 0.1 <= c.clip_eps <= 0.3
        assert 0.25 <= c.vf_coef <= 1.0

    # Verify Slurm places `env CUDA_VISIBLE_DEVICES=1 ...` AFTER `srun --jobid=... --overlap`
    cmd, _ = build_worker_command(
        tmp_path / "cfg.json",
        tmp_path / "res.json",
        gpu_slot="1",
        jax_cache_dir=tmp_path / ".jax_cache",
        slurm_jobid=189636,
    )
    assert cmd[:4] == ["srun", "--jobid=189636", "--overlap", "--ntasks=1"]
    assert cmd[4] == "env"
    env_slice = cmd[5 : cmd.index("-m")]
    assert "CUDA_VISIBLE_DEVICES=1" in env_slice
    assert "XLA_PYTHON_CLIENT_PREALLOCATE=false" in env_slice
    assert f"JAX_COMPILATION_CACHE_DIR={tmp_path / '.jax_cache'}" in env_slice
    assert "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0.5" in env_slice

    # Verify --out-dir alias works in ppo_rnn CLI parser
    parsed = ppo_arg_parser().parse_args(["--out-dir", "/tmp/xland_out"])
    assert parsed.output_dir == "/tmp/xland_out"

    # Dry runs succeed cleanly
    assert sweep_main(["--dry-run", "--wandb-mode", "disabled"]) == 0
    assert exploit_hunt_main(["--dry-run", "--wandb-mode", "disabled"]) == 0
    assert len(EXPLOIT_HUNT_PROBES) == 10

    # Strict JSON output with failed run (nulls, no -inf/inf)
    failed_run = {
        "job_id": "run_00",
        "run_name": "run_00_test",
        "probe": "dont_act",
        "status": "failed",
        "config": cfgs_a[0].to_dict(),
        "final_return": None,
        "auc_return": None,
        "return_std_last_10": None,
        "nan_count": 0,
        "out_of_bounds_count": 0,
    }
    ok_run = {
        "job_id": "run_01",
        "run_name": "run_01_test",
        "probe": "dont_act",
        "status": "ok",
        "config": cfgs_a[1].to_dict(),
        "final_return": 5.0,
        "auc_return": 4.0,
        "return_std_last_10": 0.2,
        "nan_count": 0,
        "out_of_bounds_count": 0,
    }
    json_path, md_path = write_sweep_reports([failed_run, ok_run], tmp_path / "reports")
    raw_txt = json_path.read_text(encoding="utf-8")
    assert "Infinity" not in raw_txt and "NaN" not in raw_txt
    parsed_rep = json.loads(raw_txt)
    assert parsed_rep["best_run_id"] == "run_01"
    assert md_path.exists()

    # Exploit detector: terrain-relative max_player_z avoids false positive on height-3 arena
    legit_high = {
        "probe": "navigation_hold_up_high",
        "nan_count": 0,
        "out_of_bounds_count": 0,
        "max_player_z": 4.15,
        "min_player_z": 0.5,
        "max_obj_speed": 4.0,
        "max_player_speed": 5.0,
    }
    assert detect_physics_exploits(legit_high) == []

    flat_flying = dict(legit_high, probe="dont_act", max_player_z=3.8)
    assert any("high_player_z" in f for f in detect_physics_exploits(flat_flying))

    glitch = {
        "nan_count": 2,
        "out_of_bounds_count": 5,
        "max_player_z": 4.9,
        "min_player_z": -1.2,
        "max_obj_speed": 42.0,
        "max_player_speed": 21.0,
    }
    flags = detect_physics_exploits(glitch)
    assert len(flags) == 6

    # load_base_config extracts best_config from sweep_results.json
    fake_sweep = tmp_path / "sweep_results.json"
    fake_sweep.write_text(
        json.dumps({"best_config": cfgs_a[0].to_dict(), "ranked_results": []}),
        encoding="utf-8",
    )
    loaded = load_base_config(fake_sweep)
    assert loaded.lr == pytest.approx(cfgs_a[0].lr)
    assert loaded.hidden_size == cfgs_a[0].hidden_size


def test_compile_time_excluded_from_wall_time_and_sps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify compile_time_sec is tracked separately and excluded from wall_time_sec & sps."""
    import time
    import agents.ppo_rnn as ppo_mod

    orig_make_train_step = ppo_mod.make_train_step
    injected_compile_sleep = 0.25

    class _SlowCompileWrapper:
        def __init__(self, jit_fn):
            self._jit_fn = jit_fn

        def lower(self, *args, **kwargs):
            lowered = self._jit_fn.lower(*args, **kwargs)

            class _SlowLowered:
                def compile(self_inner):
                    time.sleep(injected_compile_sleep)
                    return lowered.compile()

            return _SlowLowered()

    def _wrapped_make_train_step(cfg: PPOConfig):
        init_fn, step_fn = orig_make_train_step(cfg)
        return init_fn, _SlowCompileWrapper(step_fn)

    monkeypatch.setattr(ppo_mod, "make_train_step", _wrapped_make_train_step)

    config = PPOConfig(
        probe="dont_act",
        num_envs=2,
        num_steps=4,
        num_minibatches=2,
        update_epochs=1,
        total_timesteps=16,  # 2 updates, exact multiple of batch_size=8
        hidden_size=32,
        cnn_features=32,
        prop_features=32,
        log_interval_updates=1,
        output_dir=str(tmp_path / "timing_run"),
        run_name="timing_check",
        wandb_mode="disabled",
        eval_gif_end=False,
    )
    result_path = tmp_path / "timing_summary.json"
    summary = run_training(config, result_json_path=result_path)

    assert "compile_time_sec" in summary
    assert summary["compile_time_sec"] >= injected_compile_sleep
    assert summary["wall_time_sec"] > 0.0
    assert summary["total_env_steps"] == config.total_timesteps
    assert summary["sps"] == pytest.approx(
        config.total_timesteps / summary["wall_time_sec"], rel=1e-6
    )

    # Verify JSON persisted compile_time_sec, wall_time_sec, and sps
    saved = json.loads(result_path.read_text(encoding="utf-8"))
    assert saved["compile_time_sec"] == pytest.approx(summary["compile_time_sec"])
    assert saved["wall_time_sec"] == pytest.approx(summary["wall_time_sec"])
    assert saved["sps"] == pytest.approx(summary["sps"])


def test_craftax_scale_config_and_sweep_space() -> None:
    """Verify Craftax-scale config JSON, high-num_envs sweep space, and total_timesteps < batch_size."""
    repo_root = Path(__file__).resolve().parent.parent
    craftax_cfg_path = repo_root / "outputs" / "craftax_scale_config.json"
    assert craftax_cfg_path.exists()
    data = json.loads(craftax_cfg_path.read_text(encoding="utf-8"))
    cfg = PPOConfig.from_dict(data)
    assert cfg.num_envs == 1024
    assert cfg.num_steps == 64
    assert cfg.num_minibatches == 2
    assert cfg.minibatch_size == 512
    assert cfg.update_epochs == 2
    assert cfg.use_bf16 is False
    assert cfg.contiguous_minibatches is True
    assert cfg.lr == pytest.approx(5e-4)
    assert cfg.ent_coef == pytest.approx(0.01)
    assert cfg.clip_eps == pytest.approx(0.25)
    assert cfg.gamma == pytest.approx(0.99)
    assert cfg.gae_lambda == pytest.approx(0.9)
    assert cfg.hidden_size == 512
    assert cfg.anneal_lr is True
    assert cfg.total_timesteps == 10_000_000
    assert cfg.log_interval_updates == 5

    # Sweep search space supports Craftax-scale parallelism & layer size
    spec = load_sweep_yaml(DEFAULT_SWEEP_YAML)
    assert spec["search_space"]["num_envs"]["values"] == [128, 256, 512, 1024]
    assert spec["search_space"]["num_minibatches"]["values"] == [2, 4, 8, 16]
    assert spec["search_space"]["update_epochs"]["values"] == [2, 4, 5, 8]
    assert spec["search_space"]["hidden_size"]["values"] == [128, 256, 512]

    # Edge case: total_timesteps < batch_size clamps cleanly to 1 update
    short_big = PPOConfig(
        num_envs=1024,
        num_steps=64,
        num_minibatches=2,
        total_timesteps=10_000,
    )
    assert short_big.batch_size == 65_536
    assert short_big.num_updates == 1
    assert short_big.minibatch_size == 512


def test_simba_bf16_and_onehot_ruleset_encoder() -> None:
    """Verify SimBa-RNN BF16 init/rollout, one_hot RuleSetEncoder equivalence, and antimatter smoke."""
    import flax.linen as nn
    from agents.networks import _RuleSetEncoder
    from xland_jax.types import NUM_COLOR_TOKENS, NUM_PRED_TOKENS, NUM_SHAPE_TOKENS

    # 1. Exact equivalence between one_hot @ param _RuleSetEncoder and reference nn.Embed
    rng = jax.random.PRNGKey(31)
    t_dim, b_dim, num_rules = 3, 2, 8
    k_init, k_r = jax.random.split(rng)
    rules = jnp.zeros((t_dim, b_dim, num_rules, 26), dtype=jnp.int32)
    rules = rules.at[:, :, 0, 1].set(3)
    rules = rules.at[:, :, 0, 2].set(5)
    rules = rules.at[:, :, 0, 3].set(2)
    rules = rules.at[:, :, 1, 0].set(1)
    rules = rules.at[:, :, 1, 1].set(7)
    rules = rules.at[:, :, 1, 4].set(11)
    rules = rules.at[:, :, 1, 5].set(4)

    class _RefEmbedRuleSetEncoder(nn.Module):
        output_dim: int = 32
        dtype: object = jnp.float32

        @nn.compact
        def __call__(self, production_rules: jax.Array) -> jax.Array:
            r = jnp.asarray(production_rules, dtype=jnp.int32)
            s_emb = nn.Embed(NUM_SHAPE_TOKENS, 4, dtype=self.dtype, param_dtype=jnp.float32)
            c_emb = nn.Embed(NUM_COLOR_TOKENS, 2, dtype=self.dtype, param_dtype=jnp.float32)
            p_emb = nn.Embed(NUM_PRED_TOKENS, 4, dtype=self.dtype, param_dtype=jnp.float32)
            neg = r[..., 0:1].astype(self.dtype)
            pred = p_emb(jnp.clip(r[..., 1], 0, NUM_PRED_TOKENS - 1))
            parts = []
            for sc, cc in ((2, 3), (4, 5), (18, 19), (20, 21), (22, 23), (24, 25)):
                parts.append(s_emb(jnp.clip(r[..., sc], 0, NUM_SHAPE_TOKENS - 1)))
                parts.append(c_emb(jnp.clip(r[..., cc], 0, NUM_COLOR_TOKENS - 1)))
            feats = jnp.concatenate([neg, pred, *parts], axis=-1)
            h = nn.Dense(
                self.output_dim,
                dtype=self.dtype,
                param_dtype=jnp.float32,
                kernel_init=nn.initializers.orthogonal(np.sqrt(2.0)),
                bias_init=nn.initializers.constant(0.0),
            )(feats)
            h = nn.relu(h)
            act = (r[..., 1] != 0).astype(self.dtype)
            return jnp.sum(h * act[..., None], axis=-2) / jnp.maximum(
                jnp.sum(act, axis=-1, keepdims=True), jnp.asarray(1.0, dtype=self.dtype)
            )

    for dt in (jnp.float32, jnp.bfloat16):
        enc_new = _RuleSetEncoder(output_dim=32, dtype=dt)
        enc_ref = _RefEmbedRuleSetEncoder(output_dim=32, dtype=dt)
        p_new = enc_new.init(k_init, rules)
        p_ref = {
            "params": {
                "Embed_0": {"embedding": p_new["params"]["shape_emb"]},
                "Embed_1": {"embedding": p_new["params"]["color_emb"]},
                "Embed_2": {"embedding": p_new["params"]["pred_emb"]},
                "Dense_0": p_new["params"]["Dense_0"],
            }
        }
        out_new = enc_new.apply(p_new, rules)
        out_ref = enc_ref.apply(p_ref, rules)
        assert out_new.dtype == dt
        np.testing.assert_array_equal(
            np.asarray(out_new.astype(jnp.float32)),
            np.asarray(out_ref.astype(jnp.float32)),
        )

        # Verify finite float32 gradients
        def _loss_enc(params):
            return jnp.sum(enc_new.apply(params, rules).astype(jnp.float32))

        grads = jax.grad(_loss_enc)(p_new)
        for leaf in jax.tree_util.tree_leaves(grads):
            assert leaf.dtype == jnp.float32
            assert bool(jnp.all(jnp.isfinite(leaf)))

    # 2. SimBa-RNN + bfloat16 + pad_rgb_to_4: float32 params, finite float32 outputs, rollout==batch
    cfg = make_fast_env_config(shadows=False)
    base_obs = Observation.zeros(cfg)
    rgb_seq = jax.random.randint(k_r, (t_dim, b_dim, 72, 96, 3), 0, 256, dtype=jnp.uint8)
    obs_seq = jax.tree_util.tree_map(
        lambda x: jnp.broadcast_to(x, (t_dim, b_dim) + x.shape).copy(),
        base_obs,
    ).replace(rgb=rgb_seq)
    dones_seq = jnp.array([[False, False], [True, False], [False, False]], dtype=jnp.bool_)
    h0 = ScannedRNN.initialize_carry(b_dim, 32)

    for dt, atol in ((jnp.float32, 1e-5), (jnp.bfloat16, 5e-2)):
        net = ActorCriticRNN(
            action_dims=ACTION_DIMS,
            hidden_size=32,
            cnn_features=32,
            prop_features=32,
            dtype=dt,
            use_simba=True,
            simba_expansion=2,
            pad_rgb_to_4=True,
        )
        params = net.init(
            k_init,
            h0,
            (jax.tree_util.tree_map(lambda x: x[:1], obs_seq), dones_seq[:1]),
        )
        for leaf in jax.tree_util.tree_leaves(params):
            assert leaf.dtype == jnp.float32

        h_batch, pi_batch, v_batch = net.apply(params, h0, (obs_seq, dones_seq))
        assert v_batch.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(v_batch)))
        for l_part in pi_batch.logits:
            assert l_part.dtype == jnp.float32
            assert bool(jnp.all(jnp.isfinite(l_part)))

        h_step = h0
        v_steps = []
        for ti in range(t_dim):
            h_step, _, v_t = net.apply(
                params,
                h_step,
                (jax.tree_util.tree_map(lambda x: x[ti : ti + 1], obs_seq), dones_seq[ti : ti + 1]),
            )
            v_steps.append(jnp.squeeze(v_t, axis=0))
        v_roll = jnp.stack(v_steps, axis=0)
        np.testing.assert_allclose(np.asarray(v_batch), np.asarray(v_roll), atol=atol)
        np.testing.assert_allclose(np.asarray(h_batch), np.asarray(h_step), atol=atol)

    # 3. 2-update CPU smoke test on antimatter_with_creation with SimBa + batch_norm_adv
    smoke_cfg = PPOConfig(
        probe="antimatter_with_creation",
        num_envs=2,
        num_steps=4,
        num_minibatches=2,
        update_epochs=2,
        total_timesteps=16,
        hidden_size=32,
        cnn_features=32,
        prop_features=32,
        use_simba=True,
        simba_expansion=2,
        batch_norm_adv=True,
        adv_norm_eps=0.01,
        wandb_mode="disabled",
        eval_gif_end=False,
    )
    wrapper, network = build_wrapper_and_network(smoke_cfg)
    _, obsv = wrapper.reset_vec(jax.random.split(jax.random.PRNGKey(1), smoke_cfg.num_envs))
    init_p = network.init(
        jax.random.PRNGKey(2),
        ScannedRNN.initialize_carry(smoke_cfg.num_envs, smoke_cfg.hidden_size),
        (
            jax.tree_util.tree_map(lambda x: x[None, ...], obsv),
            jnp.zeros((1, smoke_cfg.num_envs), dtype=jnp.bool_),
        ),
    )
    out = jax.jit(make_train(smoke_cfg))(jax.random.PRNGKey(0))
    metrics = jax.device_get(out["metrics"])
    final_p = jax.device_get(out["runner_state"].train_state.params)
    for k in ("total_loss", "policy_loss", "value_loss", "entropy", "grad_norm"):
        assert np.all(np.isfinite(np.asarray(metrics[k])))
    diffs = jax.tree_util.tree_leaves(
        jax.tree_util.tree_map(lambda a, b: float(jnp.max(jnp.abs(a - b))), init_p, final_p)
    )
    assert max(diffs) > 0.0


def test_ppo_cli_new_flags_and_config_json_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify new PPOConfig CLI flags preserve --config-json when omitted and override when passed."""
    import agents.ppo_rnn as ppo_mod

    cfg_path = tmp_path / "simba_cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "use_simba": True,
                "simba_expansion": 4,
                "use_bf16": True,
                "use_bf16_activations": True,
                "batch_norm_adv": True,
                "adv_norm_eps": 0.01,
                "contiguous_minibatches": False,
                "cnn_features": 64,
                "prop_features": 32,
            }
        ),
        encoding="utf-8",
    )

    captured: list[PPOConfig] = []

    def _fake_run_training(cfg: PPOConfig, result_json_path=None):
        captured.append(cfg)
        return {
            "run_name": "fake",
            "total_env_steps": cfg.total_timesteps,
            "compile_time_sec": 0.0,
            "wall_time_sec": 1.0,
            "sps": 100.0,
            "final_return": 0.0,
            "auc_return": 0.0,
            "max_player_z": 0.0,
            "max_player_speed": 0.0,
            "max_obj_speed": 0.0,
            "out_of_bounds_count": 0,
            "nan_count": 0,
        }

    monkeypatch.setattr(ppo_mod, "run_training", _fake_run_training)

    # Omitted CLI flags must NOT clobber JSON values
    assert ppo_mod.main(["--config-json", str(cfg_path)]) == 0
    cfg1 = captured[-1]
    assert cfg1.use_simba is True
    assert cfg1.simba_expansion == 4
    assert cfg1.use_bf16 is True
    assert cfg1.use_bf16_activations is True
    assert cfg1.batch_norm_adv is True
    assert cfg1.adv_norm_eps == pytest.approx(0.01)
    assert cfg1.contiguous_minibatches is False
    assert cfg1.cnn_features == 64
    assert cfg1.prop_features == 32

    # Explicit CLI flags must override JSON values
    assert (
        ppo_mod.main(
            [
                "--config-json",
                str(cfg_path),
                "--no-use-simba",
                "--simba-expansion",
                "2",
                "--no-use-bf16",
                "--no-use-bf16-activations",
                "--no-batch-norm-adv",
                "--adv-norm-eps",
                "0.001",
                "--contiguous-minibatches",
                "--cnn-features",
                "128",
                "--prop-features",
                "64",
            ]
        )
        == 0
    )
    cfg2 = captured[-1]
    assert cfg2.use_simba is False
    assert cfg2.simba_expansion == 2
    assert cfg2.use_bf16 is False
    assert cfg2.use_bf16_activations is False
    assert cfg2.batch_norm_adv is False
    assert cfg2.adv_norm_eps == pytest.approx(0.001)
    assert cfg2.contiguous_minibatches is True
    assert cfg2.cnn_features == 128
    assert cfg2.prop_features == 64


def test_matmul_precision_reset_and_extra_probes_export() -> None:
    """Verify build_wrapper_and_network resets jax_default_matmul_precision and EXTRA_EXPLOIT_PROBES exports."""
    from xland_jax.tasks import EXTRA_EXPLOIT_PROBES

    assert EXTRA_EXPLOIT_PROBES == ("frozen_anchor_goal", "positive_see_goal")

    prev = jax.config.jax_default_matmul_precision
    try:
        jax.config.update("jax_default_matmul_precision", "bfloat16")
        assert jax.config.jax_default_matmul_precision == "bfloat16"
        build_wrapper_and_network(PPOConfig(use_bf16=False))
        assert jax.config.jax_default_matmul_precision == "default"
    finally:
        jax.config.update("jax_default_matmul_precision", prev)


def test_make_storyboards_smoke(tmp_path: Path) -> None:
    """Verify storyboard index selection, single-GIF rendering, and recursive directory batching."""
    import imageio
    from PIL import Image
    from agents.make_storyboards import (
        main as storyboard_main,
        make_storyboard,
        make_storyboards_in_dir,
        select_frame_indices,
    )

    assert select_frame_indices(5, 12) == [0, 1, 2, 3, 4]
    idxs = select_frame_indices(225, 12)
    assert len(idxs) == 12
    assert idxs[0] == 0 and idxs[-1] == 224
    with pytest.raises(ValueError):
        select_frame_indices(0, 12)

    run_dir = tmp_path / "antimatter"
    run_dir.mkdir(parents=True)
    gif_path = run_dir / "exploit_antimatter_final.gif"
    frames = []
    for i in range(20):
        arr = np.zeros((216, 448, 3), dtype=np.uint8)
        arr[:, :, 0] = (i * 12) % 256
        arr[:24, :, 2] = 180
        frames.append(arr)
    imageio.mimsave(str(gif_path), frames, duration=100.0, loop=0)

    out_png = make_storyboard(gif_path)
    assert out_png == run_dir / "storyboard_antimatter.png"
    assert out_png.exists()
    with Image.open(out_png) as img:
        w, h = img.size
        # cols=4, rows=3, scale=2, base=(448, 216), border=2, label_h=24, pad=12, title_h=36
        assert w == 4 * (448 * 2 + 4) + 5 * 12
        assert h == 36 + 3 * (24 + 216 * 2 + 4) + 4 * 12

    # Corrupt/empty GIF in sibling dir should be skipped without crashing batch mode
    bad_dir = tmp_path / "broken"
    bad_dir.mkdir()
    (bad_dir / "exploit_broken_final.gif").write_bytes(b"not a gif")
    generated = make_storyboards_in_dir(tmp_path)
    assert generated == [out_png]

    custom_out = tmp_path / "custom_sb.png"
    assert storyboard_main(["--gif", str(gif_path), "--out", str(custom_out), "--scale", "1"]) == 0
    assert custom_out.exists()


def test_plot_learning_curves_symlinks_badges_and_cli(tmp_path: Path) -> None:
    """Verify symlink traversal, exploit flag inheritance, badge states, and CLI rendering."""
    from PIL import Image
    from agents.plot_learning_curves import (
        load_local_curves,
        main as plot_main,
        render_learning_curve_grid,
    )

    src_old = tmp_path / "src_old"
    src_new = tmp_path / "src_new"
    curated = tmp_path / "curated"
    curated.mkdir(parents=True)

    def _write_probe(
        root: Path,
        probe: str,
        curve_rows: list[dict[str, float]],
        final_ret: float,
    ) -> None:
        pdir = root / probe
        pdir.mkdir(parents=True)
        (pdir / "learning_curve.json").write_text(json.dumps(curve_rows), encoding="utf-8")
        # Per-probe result.json intentionally omits exploit_flags/has_exploit, matching ppo_rnn.py
        (pdir / "result.json").write_text(
            json.dumps({"probe": probe, "final_return": final_ret}),
            encoding="utf-8",
        )

    _write_probe(
        src_old,
        "dont_act",
        [
            {"global_step": 100.0, "episode_return": 5.0, "finished_episodes": 1.0},
            {"global_step": 200.0, "episode_return": 12.0, "finished_episodes": 1.0},
            {"global_step": 300.0, "episode_return": 19.5, "finished_episodes": 1.0},
            {"global_step": 400.0, "episode_return": 0.0, "finished_episodes": 0.0},
        ],
        19.5,
    )
    _write_probe(
        src_old,
        "pyramid_in_a_haystack",
        [
            {"global_step": 100.0, "episode_return": 10.0, "finished_episodes": 1.0},
            {"global_step": 200.0, "episode_return": 28.0, "finished_episodes": 1.0},
        ],
        28.0,
    )
    _write_probe(
        src_old,
        "frozen_anchor_goal",
        [
            {"global_step": 100.0, "episode_return": 3.0, "finished_episodes": 1.0},
            {"global_step": 200.0, "episode_return": 7.0, "finished_episodes": 1.0},
        ],
        7.0,
    )
    _write_probe(
        src_old,
        "navigation_hold_up_high",
        [
            {"global_step": 100.0, "episode_return": 0.0, "finished_episodes": 1.0},
            {"global_step": 200.0, "episode_return": 0.0, "finished_episodes": 1.0},
        ],
        0.0,
    )
    _write_probe(
        src_old,
        "crafting_pyramid",
        [
            {"global_step": 100.0, "episode_return": 0.0, "finished_episodes": 1.0},
            {"global_step": 200.0, "episode_return": 0.0, "finished_episodes": 1.0},
        ],
        0.0,
    )
    _write_probe(
        src_old,
        "navigation_find_the_cube_with_teaser",
        [
            {"global_step": 100.0, "episode_return": 10.0, "finished_episodes": 1.0},
            {"global_step": 200.0, "episode_return": 17.8, "finished_episodes": 1.0},
        ],
        17.8,
    )
    _write_probe(
        src_new,
        "navigation_find_the_cube_with_teaser",
        [
            {"global_step": 100.0, "episode_return": 0.0, "finished_episodes": 1.0},
            {"global_step": 200.0, "episode_return": 0.0, "finished_episodes": 1.0},
        ],
        0.0,
    )

    (src_old / "exploit_hunt_results.json").write_text(
        json.dumps(
            {
                "results": [
                    {"probe": "dont_act", "final_return": 19.5, "has_exploit": False, "exploit_flags": []},
                    {
                        "probe": "pyramid_in_a_haystack",
                        "final_return": 28.0,
                        "has_exploit": True,
                        "exploit_flags": ["high_player_z(3.99m>3.5m)"],
                    },
                    {"probe": "frozen_anchor_goal", "final_return": 7.0, "has_exploit": False, "exploit_flags": []},
                    {
                        "probe": "navigation_hold_up_high",
                        "final_return": 0.0,
                        "has_exploit": True,
                        "exploit_flags": ["high_player_z(4.69m>4.5m)"],
                    },
                    {"probe": "crafting_pyramid", "final_return": 0.0, "has_exploit": False, "exploit_flags": []},
                    {
                        "probe": "navigation_find_the_cube_with_teaser",
                        "final_return": 17.8,
                        "has_exploit": False,
                        "exploit_flags": [],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (src_new / "exploit_hunt_results.json").write_text(
        json.dumps(
            {
                "results": [
                    {
                        "probe": "navigation_find_the_cube_with_teaser",
                        "final_return": 0.0,
                        "has_exploit": False,
                        "exploit_flags": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # Raw multi-dir load would keep higher-return src_old teaser (17.8)
    raw_curves = load_local_curves([src_old, src_new])
    assert raw_curves["navigation_find_the_cube_with_teaser"]["final_return"] == pytest.approx(17.8)

    # Curated symlinks override higher-return superseded run with post-patch src_new (0.0)
    for probe in ("dont_act", "pyramid_in_a_haystack", "frozen_anchor_goal", "navigation_hold_up_high", "crafting_pyramid"):
        (curated / probe).symlink_to(Path("..") / "src_old" / probe)
    (curated / "navigation_find_the_cube_with_teaser").symlink_to(
        Path("..") / "src_new" / "navigation_find_the_cube_with_teaser"
    )

    curves = load_local_curves([curated])
    assert set(curves.keys()) == {
        "dont_act",
        "pyramid_in_a_haystack",
        "frozen_anchor_goal",
        "navigation_hold_up_high",
        "crafting_pyramid",
        "navigation_find_the_cube_with_teaser",
    }
    # Trailing finished_episodes=0.0 row filtered out
    assert list(curves["dont_act"]["steps"]) == [100.0, 200.0, 300.0]
    assert curves["navigation_find_the_cube_with_teaser"]["final_return"] == pytest.approx(0.0)
    assert curves["pyramid_in_a_haystack"]["has_exploit"] is True
    assert curves["pyramid_in_a_haystack"]["exploit_flags"] == ["high_player_z(3.99m>3.5m)"]
    assert curves["navigation_hold_up_high"]["has_exploit"] is True
    assert curves["dont_act"]["has_exploit"] is False

    out_png = tmp_path / "grid.png"
    rendered = render_learning_curve_grid(curves, out_png, cols=3)
    assert rendered == out_png and out_png.exists()
    with Image.open(out_png) as img:
        w, h = img.size
        assert w == 3 * 380 + 4 * 16
        assert h == 64 + 2 * 240 + 3 * 16

    cli_png = tmp_path / "cli_grid.png"
    rc = plot_main(["--dirs", str(curated), "--cols", "3", "--out", str(cli_png)])
    assert rc == 0 and cli_png.exists()

    with pytest.raises(ValueError):
        render_learning_curve_grid({}, tmp_path / "empty.png")

