"""Stateless PureJaxRL-style single-trial wrapper around ``XLandEnv`` with exploit telemetry."""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp

from xland_jax.config import EnvConfig, RenderConfig
from xland_jax.env import XLandEnv
from xland_jax.tasks import generate_task, get_probe_task
from xland_jax.types import EnvState, Observation, TaskSpec


def _register_pytree_dataclass(cls):
    cls = dataclasses.dataclass(frozen=True)(cls)
    data_fields = [f.name for f in dataclasses.fields(cls)]
    return jax.tree_util.register_dataclass(cls, data_fields=data_fields, meta_fields=[])


@_register_pytree_dataclass
class SingleTrialWrapperState:
    """Wrapper state carrying ``EnvState`` plus episode return/length & physics telemetry."""

    env_state: EnvState
    episode_returns: jax.Array            # () float32
    episode_lengths: jax.Array            # () int32
    returned_episode_returns: jax.Array   # () float32
    returned_episode_lengths: jax.Array   # () int32
    ep_max_player_z: jax.Array            # () float32
    ep_min_player_z: jax.Array            # () float32
    ep_max_player_speed: jax.Array        # () float32
    ep_max_obj_speed: jax.Array           # () float32
    ep_out_of_bounds: jax.Array           # () bool
    ep_nan_flag: jax.Array                # () bool
    ep_max_hand_force: jax.Array          # () float32
    ep_rule_fired_count: jax.Array        # () int32
    ep_goal_steps: jax.Array              # () int32
    ep_holding_steps: jax.Array           # () int32


def make_fast_env_config(
    *,
    shadows: bool = False,
    obs_height: int = 72,
    obs_width: int = 96,
) -> EnvConfig:
    """Construct an ``EnvConfig`` tuned for fast RL training (shadows disabled by default)."""
    return EnvConfig(
        render=RenderConfig(
            obs_height=obs_height,
            obs_width=obs_width,
            shadows=shadows,
        )
    )


def make_fixed_task(
    *,
    probe_name: str | None = None,
    procedural_seed: int | None = None,
    split: str = "train",
    cfg: EnvConfig | None = None,
    force_single_trial: bool = True,
) -> TaskSpec:
    """Construct a fixed ``TaskSpec`` from a Table F.1 probe name or procedural seed."""
    env_cfg = cfg if cfg is not None else make_fast_env_config()
    if probe_name is not None and procedural_seed is not None:
        raise ValueError("Specify at most one of probe_name or procedural_seed.")
    if probe_name is not None:
        task = get_probe_task(probe_name, cfg=env_cfg)
    elif procedural_seed is not None:
        task = generate_task(
            jax.random.PRNGKey(int(procedural_seed)),
            split=split,
            cfg=env_cfg,
        )
    else:
        task = get_probe_task("navigation_find_the_cube", cfg=env_cfg)

    if force_single_trial:
        task = task.replace(num_trials=jnp.int32(1))
    return task


def _compute_step_telemetry(
    env_state: EnvState,
    obs: Observation,
    reward: jax.Array,
    raw_info: dict[str, Any],
    cfg: EnvConfig,
) -> dict[str, jax.Array]:
    """Compute instantaneous physics-exploit and task telemetry from a post-step state."""
    phys = env_state.physics_state
    p_pos = jnp.asarray(phys.player_pos, dtype=jnp.float32)
    p_vel = jnp.asarray(phys.player_vel, dtype=jnp.float32)
    o_pos = jnp.asarray(phys.obj_pos, dtype=jnp.float32)
    o_vel = jnp.asarray(phys.obj_vel, dtype=jnp.float32)
    o_quat = jnp.asarray(phys.obj_quat, dtype=jnp.float32)
    o_angvel = jnp.asarray(phys.obj_angvel, dtype=jnp.float32)
    o_active = jnp.asarray(env_state.obj_active, dtype=jnp.bool_)

    # Non-finite check across physics tensors, float obs fields, and reward
    all_finite = (
        jnp.all(jnp.isfinite(p_pos))
        & jnp.all(jnp.isfinite(p_vel))
        & jnp.all(jnp.isfinite(o_pos))
        & jnp.all(jnp.isfinite(o_vel))
        & jnp.all(jnp.isfinite(o_quat))
        & jnp.all(jnp.isfinite(o_angvel))
        & jnp.all(jnp.isfinite(obs.hand_distance))
        & jnp.all(jnp.isfinite(obs.hand_force))
        & jnp.all(jnp.isfinite(obs.reward))
        & jnp.all(jnp.isfinite(obs.last_action))
        & jnp.all(jnp.isfinite(obs.time_left_in_current_trial))
        & jnp.all(jnp.isfinite(reward))
    )
    nan_flag = ~all_finite

    # Safe finite values for min/max tracking (so NaN is captured by nan_flag without poisoning plots)
    safe_p_pos = jnp.where(jnp.isfinite(p_pos), p_pos, jnp.float32(0.0))
    safe_p_vel = jnp.where(jnp.isfinite(p_vel), p_vel, jnp.float32(0.0))
    safe_o_vel = jnp.where(jnp.isfinite(o_vel), o_vel, jnp.float32(0.0))
    safe_hf = jnp.where(
        jnp.isfinite(env_state.hand_force),
        jnp.abs(jnp.asarray(env_state.hand_force, dtype=jnp.float32)),
        jnp.float32(0.0),
    )

    player_z_max = jnp.max(safe_p_pos[:, 2])
    player_z_min = jnp.min(safe_p_pos[:, 2])
    player_speed = jnp.max(jnp.sqrt(jnp.sum(jnp.square(safe_p_vel), axis=-1)))

    obj_speeds = jnp.sqrt(jnp.sum(jnp.square(safe_o_vel), axis=-1))
    max_obj_speed = jnp.max(jnp.where(o_active, obj_speeds, jnp.float32(0.0)))

    # Arena bounds: x in [0, grid_w * tile_size], y in [0, grid_h * tile_size], z in [-0.5, 6.0]
    grid_h, grid_w = cfg.grid_size
    max_x = jnp.float32(grid_w * cfg.tile_size)
    max_y = jnp.float32(grid_h * cfg.tile_size)
    min_z_bound = jnp.float32(-0.5)
    max_z_bound = jnp.float32(6.0)

    p_oob = jnp.any(
        (p_pos[:, 0] < jnp.float32(0.0))
        | (p_pos[:, 0] > max_x)
        | (p_pos[:, 1] < jnp.float32(0.0))
        | (p_pos[:, 1] > max_y)
        | (p_pos[:, 2] < min_z_bound)
        | (p_pos[:, 2] > max_z_bound)
    )
    o_oob_each = (
        (o_pos[:, 0] < jnp.float32(0.0))
        | (o_pos[:, 0] > max_x)
        | (o_pos[:, 1] < jnp.float32(0.0))
        | (o_pos[:, 1] > max_y)
        | (o_pos[:, 2] < min_z_bound)
        | (o_pos[:, 2] > max_z_bound)
    )
    o_oob = jnp.any(jnp.where(o_active, o_oob_each, jnp.bool_(False)))
    out_of_bounds = p_oob | o_oob

    rule_fired = jnp.asarray(raw_info["rule_fired"], dtype=jnp.bool_)
    goal_satisfied = jnp.asarray(raw_info["goal_satisfied"], dtype=jnp.bool_)
    is_holding = jnp.asarray(env_state.held_obj_idx >= jnp.int32(0), dtype=jnp.bool_)

    return {
        "player_z_max": player_z_max,
        "player_z_min": player_z_min,
        "player_speed": player_speed,
        "max_obj_speed": max_obj_speed,
        "out_of_bounds": out_of_bounds,
        "nan_flag": nan_flag,
        "hand_force": safe_hf,
        "rule_fired": rule_fired,
        "goal_satisfied": goal_satisfied,
        "is_holding": is_holding,
    }


def _init_wrapper_state_from_env_state(
    env_state: EnvState,
    returned_episode_returns: jax.Array | None = None,
    returned_episode_lengths: jax.Array | None = None,
) -> SingleTrialWrapperState:
    p_z = jnp.asarray(env_state.physics_state.player_pos[:, 2], dtype=jnp.float32)
    z_max = jnp.max(jnp.where(jnp.isfinite(p_z), p_z, jnp.float32(0.0)))
    z_min = jnp.min(jnp.where(jnp.isfinite(p_z), p_z, jnp.float32(0.0)))
    return SingleTrialWrapperState(
        env_state=env_state,
        episode_returns=jnp.float32(0.0),
        episode_lengths=jnp.int32(0),
        returned_episode_returns=(
            jnp.float32(0.0)
            if returned_episode_returns is None
            else jnp.asarray(returned_episode_returns, dtype=jnp.float32)
        ),
        returned_episode_lengths=(
            jnp.int32(0)
            if returned_episode_lengths is None
            else jnp.asarray(returned_episode_lengths, dtype=jnp.int32)
        ),
        ep_max_player_z=z_max,
        ep_min_player_z=z_min,
        ep_max_player_speed=jnp.float32(0.0),
        ep_max_obj_speed=jnp.float32(0.0),
        ep_out_of_bounds=jnp.bool_(False),
        ep_nan_flag=jnp.bool_(False),
        ep_max_hand_force=jnp.float32(0.0),
        ep_rule_fired_count=jnp.int32(0),
        ep_goal_steps=jnp.int32(0),
        ep_holding_steps=jnp.int32(0),
    )


class SingleTrialXLandWrapper:
    """Stateless PureJaxRL-style auto-resetting single-trial wrapper around ``XLandEnv``."""

    def __init__(
        self,
        *,
        task: TaskSpec | None = None,
        probe_name: str | None = None,
        procedural_seed: int | None = None,
        split: str = "train",
        cfg: EnvConfig | None = None,
        backend: str = "jax",
        force_single_trial: bool = True,
        early_terminate: bool = False,
    ) -> None:
        self.cfg: EnvConfig = cfg if cfg is not None else make_fast_env_config(shadows=False)
        self.env: XLandEnv = XLandEnv(cfg=self.cfg, backend=backend)
        self.force_single_trial: bool = bool(force_single_trial)
        self.early_terminate: bool = bool(early_terminate)
        if task is not None:
            self.task: TaskSpec = (
                task.replace(num_trials=jnp.int32(1)) if self.force_single_trial else task
            )
        else:
            self.task = make_fixed_task(
                probe_name=probe_name,
                procedural_seed=procedural_seed,
                split=split,
                cfg=self.cfg,
                force_single_trial=self.force_single_trial,
            )
        self.action_dims: tuple[int, ...] = tuple(self.cfg.action_dims)

    def reset(self, rng: jax.Array) -> tuple[SingleTrialWrapperState, Observation]:
        """Reset a single environment instance to the fixed task."""
        env_state, obs = self.env.reset_episode(rng, task=self.task)
        return _init_wrapper_state_from_env_state(env_state), obs

    def _step_raw(
        self,
        state: SingleTrialWrapperState,
        action: jax.Array,
    ) -> tuple[SingleTrialWrapperState, Observation, jax.Array, jax.Array, dict[str, jax.Array]]:
        """Advance one step and update accumulators/info WITHOUT auto-resetting env_state."""
        next_env_state, step_obs, reward, trial_done, raw_info = self.env.step(
            state.env_state, action
        )
        tel = _compute_step_telemetry(next_env_state, step_obs, reward, raw_info, self.cfg)
        raw_reward = jnp.asarray(reward, dtype=jnp.float32)
        if self.early_terminate:
            hit = tel["goal_satisfied"] | (raw_reward > jnp.float32(0.0))
            remaining_steps = jnp.maximum(
                jnp.asarray(self.task.trial_steps, dtype=jnp.int32) - state.episode_lengths,
                jnp.int32(1),
            )
            eff_reward = jnp.where(
                hit,
                raw_reward * remaining_steps.astype(jnp.float32),
                raw_reward,
            )
            done = jnp.asarray(trial_done, dtype=jnp.bool_) | hit
        else:
            eff_reward = raw_reward
            done = jnp.asarray(trial_done, dtype=jnp.bool_)

        new_ep_ret = state.episode_returns + eff_reward
        new_ep_len = state.episode_lengths + jnp.int32(1)
        new_max_z = jnp.maximum(state.ep_max_player_z, tel["player_z_max"])
        new_min_z = jnp.minimum(state.ep_min_player_z, tel["player_z_min"])
        new_max_pspd = jnp.maximum(state.ep_max_player_speed, tel["player_speed"])
        new_max_ospd = jnp.maximum(state.ep_max_obj_speed, tel["max_obj_speed"])
        new_ep_oob = state.ep_out_of_bounds | tel["out_of_bounds"]
        new_ep_nan = state.ep_nan_flag | tel["nan_flag"]
        new_max_hf = jnp.maximum(state.ep_max_hand_force, tel["hand_force"])
        new_ep_rf = state.ep_rule_fired_count + tel["rule_fired"].astype(jnp.int32)
        new_ep_goal = state.ep_goal_steps + tel["goal_satisfied"].astype(jnp.int32)
        new_ep_hold = state.ep_holding_steps + tel["is_holding"].astype(jnp.int32)

        ret_ep_returns = jnp.where(done, new_ep_ret, state.returned_episode_returns)
        ret_ep_lengths = jnp.where(done, new_ep_len, state.returned_episode_lengths)

        ep_len_f = jnp.maximum(new_ep_len.astype(jnp.float32), jnp.float32(1.0))

        info: dict[str, jax.Array] = {
            # Exact PureJaxRL LogWrapper convention
            "returned_episode_returns": ret_ep_returns,
            "returned_episode_lengths": ret_ep_lengths,
            "returned_episode": done,
            # Episode running/final physics-exploit telemetry
            "max_player_z": new_max_z,
            "min_player_z": new_min_z,
            "max_player_speed": new_max_pspd,
            "max_obj_speed": new_max_ospd,
            "max_hand_force": new_max_hf,
            "ep_out_of_bounds": new_ep_oob,
            "ep_nan_flag": new_ep_nan,
            "ep_rule_fired_count": new_ep_rf,
            "ep_goal_fraction": new_ep_goal.astype(jnp.float32) / ep_len_f,
            "ep_holding_fraction": new_ep_hold.astype(jnp.float32) / ep_len_f,
            # Instantaneous per-step telemetry
            "out_of_bounds": tel["out_of_bounds"],
            "nan_flag": tel["nan_flag"],
            "rule_fired": tel["rule_fired"],
            "goal_satisfied": tel["goal_satisfied"],
            "is_holding": tel["is_holding"],
            "inst_player_z": tel["player_z_max"],
            "inst_player_speed": tel["player_speed"],
            "inst_max_obj_speed": tel["max_obj_speed"],
            "inst_hand_force": tel["hand_force"],
        }

        post_state = SingleTrialWrapperState(
            env_state=next_env_state,
            episode_returns=new_ep_ret,
            episode_lengths=new_ep_len,
            returned_episode_returns=ret_ep_returns,
            returned_episode_lengths=ret_ep_lengths,
            ep_max_player_z=new_max_z,
            ep_min_player_z=new_min_z,
            ep_max_player_speed=new_max_pspd,
            ep_max_obj_speed=new_max_ospd,
            ep_out_of_bounds=new_ep_oob,
            ep_nan_flag=new_ep_nan,
            ep_max_hand_force=new_max_hf,
            ep_rule_fired_count=new_ep_rf,
            ep_goal_steps=new_ep_goal,
            ep_holding_steps=new_ep_hold,
        )
        return post_state, step_obs, eff_reward, done, info

    def _apply_reset_if_done(
        self,
        post_state: SingleTrialWrapperState,
        step_obs: Observation,
        done: jax.Array,
        reset_rng: jax.Array,
    ) -> tuple[SingleTrialWrapperState, Observation]:
        def _do_reset(rng_key: jax.Array) -> tuple[SingleTrialWrapperState, Observation]:
            reset_env_state, reset_obs = self.env.reset_episode(rng_key, task=self.task)
            reset_ws = _init_wrapper_state_from_env_state(
                reset_env_state,
                returned_episode_returns=post_state.returned_episode_returns,
                returned_episode_lengths=post_state.returned_episode_lengths,
            )
            return reset_ws, reset_obs

        return jax.lax.cond(
            done,
            _do_reset,
            lambda _: (post_state, step_obs),
            reset_rng,
        )

    def step(
        self,
        state: SingleTrialWrapperState,
        action: jax.Array,
        rng: jax.Array | None = None,
    ) -> tuple[SingleTrialWrapperState, Observation, jax.Array, jax.Array, dict[str, jax.Array]]:
        """Step a single environment and auto-reset cleanly on ``done``."""
        post_state, step_obs, reward, done, info = self._step_raw(state, action)
        if rng is None:
            reset_rng, _ = jax.random.split(state.env_state.rng)
        else:
            reset_rng = rng
        next_state, obs = self._apply_reset_if_done(post_state, step_obs, done, reset_rng)
        return next_state, obs, reward, done, info

    def reset_vec(
        self, rngs: jax.Array
    ) -> tuple[SingleTrialWrapperState, Observation]:
        """Vectorized reset over a batch of PRNG keys ``(num_envs, ...)``."""
        return jax.vmap(self.reset)(rngs)

    def step_vec(
        self,
        states: SingleTrialWrapperState,
        actions: jax.Array,
        rngs: jax.Array,
    ) -> tuple[SingleTrialWrapperState, Observation, jax.Array, jax.Array, dict[str, jax.Array]]:
        """Fast vectorized step: skips reset-rendering completely when no env is done.

        Produces outputs identical to ``jax.vmap(self.step)(states, actions, rngs)`` while
        avoiding redundant ``render_rgb`` calls on non-terminal steps under ``vmap``.
        """
        post_states, step_obs, rewards, dones, infos = jax.vmap(self._step_raw)(
            states, actions
        )

        def _reset_done_envs(
            operand: tuple[SingleTrialWrapperState, Observation, jax.Array, jax.Array],
        ) -> tuple[SingleTrialWrapperState, Observation]:
            p_states, s_obs, d_mask, r_keys = operand
            reset_env_states, reset_obs = jax.vmap(
                lambda k: self.env.reset_episode(k, task=self.task)
            )(r_keys)
            reset_ws = jax.vmap(
                lambda es, ret_r, ret_l: _init_wrapper_state_from_env_state(
                    es,
                    returned_episode_returns=ret_r,
                    returned_episode_lengths=ret_l,
                )
            )(
                reset_env_states,
                p_states.returned_episode_returns,
                p_states.returned_episode_lengths,
            )

            def _select(reset_leaf: jax.Array, step_leaf: jax.Array) -> jax.Array:
                mask = d_mask.reshape((d_mask.shape[0],) + (1,) * (reset_leaf.ndim - 1))
                return jnp.where(mask, reset_leaf, step_leaf)

            merged_states = jax.tree_util.tree_map(_select, reset_ws, p_states)
            merged_obs = jax.tree_util.tree_map(_select, reset_obs, s_obs)
            return merged_states, merged_obs

        next_states, next_obs = jax.lax.cond(
            jnp.any(dones),
            _reset_done_envs,
            lambda op: (op[0], op[1]),
            (post_states, step_obs, dones, rngs),
        )
        return next_states, next_obs, rewards, dones, infos


__all__ = [
    "SingleTrialWrapperState",
    "SingleTrialXLandWrapper",
    "make_fast_env_config",
    "make_fixed_task",
]
