"""Stateless GPU-vectorized XLand 2.0 Meta-RL environment (``XLandEnv``)."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp

from xland_jax.config import EnvConfig
from xland_jax.physics import PhysicsBackend, create_physics_backend
from xland_jax.renderer import (
    check_line_of_sight,
    check_line_of_sight_batch,
    render_rgb,
    render_top_down,
)
from xland_jax.rules import apply_production_rules_with_masks, evaluate_goal
from xland_jax.tasks import generate_task
from xland_jax.types import (
    PRED_NEAR,
    PRED_NONE,
    PRED_TOUCHING,
    SHAPE_NONE,
    EnvState,
    Observation,
    TaskSpec,
    WorldTopology,
)

_TURN_YAW_DELTAS: tuple[float, ...] = (-0.22, -0.08, 0.0, 0.08, 0.22)
_LOOK_PITCH_DELTAS: tuple[float, ...] = (-0.18, 0.0, 0.18)
_MIN_PITCH_RAD: float = -1.4
_MAX_PITCH_RAD: float = 1.4

_MOVE_FB_ENC: tuple[float, ...] = (0.0, 1.0, -1.0)
_MOVE_LR_ENC: tuple[float, ...] = (0.0, 1.0, -1.0)
_TURN_YAW_ENC: tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0)
_LOOK_PITCH_ENC: tuple[float, ...] = (-1.0, 0.0, 1.0)
_JUMP_ENC: tuple[float, ...] = (0.0, 1.0)


@dataclasses.dataclass(frozen=True)
class _BoundLOS:
    """Hashable, JIT-static line-of-sight callable bound to an ``EnvConfig``."""

    env_cfg: EnvConfig

    def __call__(
        self,
        topology: WorldTopology,
        obj_pos: jax.Array,
        obj_quat: jax.Array,
        obj_shape: jax.Array,
        obj_active: jax.Array,
        player_pos: jax.Array,
        origin: jax.Array,
        target: jax.Array,
        ignore_idx_a: int | jax.Array = -1,
        ignore_idx_b: int | jax.Array = -1,
    ) -> jax.Array:
        return check_line_of_sight(
            topology,
            obj_pos,
            obj_quat,
            obj_shape,
            obj_active,
            player_pos,
            origin,
            target,
            ignore_idx_a,
            ignore_idx_b,
            env_cfg=self.env_cfg,
        )


    def batch_call(
        self,
        topology: WorldTopology,
        obj_pos: jax.Array,
        obj_quat: jax.Array,
        obj_shape: jax.Array,
        obj_active: jax.Array,
        player_pos: jax.Array,
        origins: jax.Array,
        targets: jax.Array,
        ignore_idx_a: jax.Array,
        ignore_idx_b: jax.Array,
    ) -> jax.Array:
        return check_line_of_sight_batch(
            topology,
            obj_pos,
            obj_quat,
            obj_shape,
            obj_active,
            player_pos,
            origins,
            targets,
            ignore_idx_a,
            ignore_idx_b,
            env_cfg=self.env_cfg,
        )

    def see_matrix_call(
        self,
        topology: WorldTopology,
        physics_state: Any,
        obj_shape: jax.Array,
        obj_active: jax.Array,
        player_yaw: jax.Array,
        player_pitch: jax.Array,
    ) -> jax.Array | None:
        from xland_jax.renderer.cuda_ffi import can_use_cuda_los, compute_see_matrix_cuda

        if not can_use_cuda_los(topology, physics_state.obj_pos):
            return None
        return compute_see_matrix_cuda(
            topology,
            physics_state.obj_pos,
            physics_state.obj_quat,
            obj_shape,
            obj_active,
            physics_state.player_pos,
            player_yaw,
            player_pitch,
            cfg=self.env_cfg,
        )


def _wrap_angle(angle: jax.Array) -> jax.Array:
    """Wrap angle in radians into ``[-pi, pi)`` preserving ``float32``."""
    pi = jnp.float32(math.pi)
    two_pi = jnp.float32(2.0 * math.pi)
    return ((angle + pi) % two_pi) - pi


def _match_rng_format(next_rng: jax.Array, target_rng: jax.Array) -> jax.Array:
    """Match PRNGKey format (legacy uint32 vs typed key) to ``target_rng``."""
    target_is_typed = jnp.issubdtype(target_rng.dtype, jax.dtypes.prng_key)
    next_is_typed = jnp.issubdtype(next_rng.dtype, jax.dtypes.prng_key)
    if target_is_typed and not next_is_typed:
        return jax.random.wrap_key_data(
            jnp.asarray(next_rng, dtype=jnp.uint32),
            impl=jax.random.key_impl(target_rng),
        )
    if not target_is_typed and next_is_typed:
        return jnp.asarray(jax.random.key_data(next_rng), dtype=target_rng.dtype)
    if not target_is_typed and not next_is_typed:
        return jnp.asarray(next_rng, dtype=target_rng.dtype)
    return next_rng


def encode_last_action(action: jax.Array, last_action_dim: int = 10) -> jax.Array:
    """Encode 6-group discrete action ``(6,) int32`` into ``(last_action_dim,) float32``."""
    act = jnp.asarray(action, dtype=jnp.int32).reshape((6,))
    fb_tbl = jnp.asarray(_MOVE_FB_ENC, dtype=jnp.float32)
    lr_tbl = jnp.asarray(_MOVE_LR_ENC, dtype=jnp.float32)
    yaw_tbl = jnp.asarray(_TURN_YAW_ENC, dtype=jnp.float32)
    pitch_tbl = jnp.asarray(_LOOK_PITCH_ENC, dtype=jnp.float32)
    jump_tbl = jnp.asarray(_JUMP_ENC, dtype=jnp.float32)

    fb = fb_tbl[jnp.clip(act[0], 0, len(_MOVE_FB_ENC) - 1)]
    lr = lr_tbl[jnp.clip(act[1], 0, len(_MOVE_LR_ENC) - 1)]
    yaw = yaw_tbl[jnp.clip(act[2], 0, len(_TURN_YAW_ENC) - 1)]
    pitch = pitch_tbl[jnp.clip(act[3], 0, len(_LOOK_PITCH_ENC) - 1)]
    jmp = jump_tbl[jnp.clip(act[4], 0, len(_JUMP_ENC) - 1)]
    interact_oh = jax.nn.one_hot(jnp.clip(act[5], 0, 3), 4, dtype=jnp.float32)

    vec10 = jnp.concatenate(
        [
            jnp.stack([fb, lr, yaw, pitch, jmp], axis=0),
            interact_oh,
            jnp.zeros((1,), dtype=jnp.float32),
        ],
        axis=0,
    )
    if last_action_dim == 10:
        return vec10
    if last_action_dim < 10:
        return vec10[:last_action_dim]
    pad = jnp.zeros((last_action_dim - 10,), dtype=jnp.float32)
    return jnp.concatenate([vec10, pad], axis=0)


class XLandEnv:
    """Stateless, ``jax.jit``- and ``jax.vmap``-compatible XLand 2.0 Meta-RL environment."""

    def __init__(
        self,
        cfg: EnvConfig | None = None,
        backend: PhysicsBackend | str | None = None,
    ) -> None:
        self.cfg: EnvConfig = cfg if cfg is not None else EnvConfig()
        if len(self.cfg.action_dims) != 6:
            raise ValueError(
                f"Expected 6 action dimensions, got {len(self.cfg.action_dims)}"
            )
        if backend is None:
            self.backend: PhysicsBackend = create_physics_backend("jax", cfg=self.cfg)
        elif isinstance(backend, str):
            self.backend = create_physics_backend(backend, cfg=self.cfg)
        elif isinstance(backend, PhysicsBackend):
            self.backend = backend
        else:
            raise TypeError(
                f"backend must be None, str ('jax'|'mjx'), or PhysicsBackend, got {type(backend)!r}"
            )
        self._los_fn = _BoundLOS(self.cfg)

    def _init_obj_shapes(self, task: TaskSpec) -> jax.Array:
        """Populate pool slot shapes so inactive slots remain valid for rule spawns."""
        slot_shapes = jnp.asarray(self.cfg.pool.slot_shapes(), dtype=jnp.int32)
        active = jnp.asarray(task.init_obj_active, dtype=jnp.bool_)
        task_shapes = jnp.asarray(task.init_obj_shape, dtype=jnp.int32)
        return jnp.where(active & (task_shapes != SHAPE_NONE), task_shapes, slot_shapes)

    def build_observation(self, state: EnvState) -> Observation:
        """Construct the full 17-field Table C.1 ``Observation`` from ``EnvState``."""
        cfg = self.cfg
        rgb = render_rgb(
            state.task.topology,
            state.physics_state.obj_pos,
            state.physics_state.obj_quat,
            state.obj_shape,
            state.obj_color,
            state.obj_active,
            state.physics_state.player_pos,
            state.player_yaw,
            state.player_pitch,
            height=cfg.render.obs_height,
            width=cfg.render.obs_width,
            shadows=cfg.render.shadows,
            held_obj_idx=state.held_obj_idx,
            show_crosshair=False,
            cfg=cfg.render,
            env_cfg=cfg,
        )

        held = jnp.asarray(state.held_obj_idx, dtype=jnp.int32) >= jnp.int32(0)
        is_holding = jnp.where(held, jnp.int32(1), jnp.int32(0))
        hand_distance = jnp.where(
            held,
            jnp.asarray(state.hand_distance, dtype=jnp.float32),
            jnp.float32(0.0),
        )
        hand_force = jnp.where(
            held,
            jnp.asarray(state.hand_force, dtype=jnp.float32),
            jnp.float32(0.0),
        )
        last_action = jnp.asarray(state.last_action, dtype=jnp.float32)

        goal_vec = jnp.asarray(state.task.rules.goal, dtype=jnp.int32)
        goal_atoms = jnp.zeros((6, 6), dtype=jnp.int32).at[0].set(goal_vec)
        has_goal = jnp.asarray(goal_vec[1] != PRED_NONE, dtype=jnp.int32)
        goal_sop_matrix = jnp.zeros((6, 6), dtype=jnp.int32).at[0, 0].set(has_goal)

        last_rew = jnp.asarray(state.last_reward, dtype=jnp.float32)
        atom_rewards = jnp.zeros((6,), dtype=jnp.float32).at[0].set(last_rew)
        option_rewards = jnp.zeros((6,), dtype=jnp.float32).at[0].set(last_rew)
        production_rules = jnp.asarray(state.task.rules.obs_rules_masked, dtype=jnp.int32)

        num_trials = jnp.asarray(state.task.num_trials, dtype=jnp.int32)
        trial_idx = jnp.asarray(state.trial_idx, dtype=jnp.int32)
        trial_steps = jnp.asarray(state.task.trial_steps, dtype=jnp.int32)
        trial_step = jnp.asarray(state.trial_step, dtype=jnp.int32)

        rem = num_trials - trial_idx
        trials_remaining = jnp.where(
            (rem >= jnp.int32(1)) & (rem <= jnp.int32(5)),
            jax.nn.one_hot(jnp.clip(rem - jnp.int32(1), 0, 4), 5, dtype=jnp.float32),
            jnp.zeros((5,), dtype=jnp.float32),
        )
        more_than_5_trials = jnp.where(rem > jnp.int32(5), jnp.int32(1), jnp.int32(0))

        dt_agent = jnp.float32(cfg.dt_agent)
        trial_dur = trial_steps.astype(jnp.float32) * dt_agent
        time_left = jnp.maximum(
            jnp.float32(0.0),
            (trial_steps - trial_step).astype(jnp.float32) * dt_agent,
        )
        time_until_last = jnp.where(
            num_trials > jnp.int32(1),
            jnp.maximum(
                jnp.float32(0.0),
                (num_trials - jnp.int32(2) - trial_idx).astype(jnp.float32) * trial_dur
                + time_left,
            ),
            jnp.float32(0.0),
        )
        duration_next = jnp.where(
            trial_idx + jnp.int32(1) < num_trials,
            trial_dur,
            jnp.float32(0.0),
        )

        return Observation(
            rgb=jnp.asarray(rgb, dtype=jnp.uint8),
            is_holding=is_holding,
            hand_distance=hand_distance,
            hand_force=hand_force,
            last_action=last_action,
            goal_atoms=goal_atoms,
            goal_sop_matrix=goal_sop_matrix,
            atom_rewards=atom_rewards,
            option_rewards=option_rewards,
            production_rules=production_rules,
            reward=last_rew,
            trials_remaining=trials_remaining,
            more_than_5_trials=more_than_5_trials,
            time_until_last_trial=time_until_last,
            time_left_in_current_trial=time_left,
            duration_of_last_trial=trial_dur,
            duration_of_next_trial=duration_next,
        )

    def reset_episode_state(
        self,
        rng: jax.Array,
        task: TaskSpec | None = None,
        split: str = "train",
    ) -> EnvState:
        """Reset episode returning only ``EnvState`` (defers RGB rendering for fast batched resets)."""
        if task is None:
            k_task, k_yaw, next_rng = jax.random.split(rng, 3)
            task = generate_task(k_task, split=split, cfg=self.cfg)
        else:
            k_yaw, next_rng = jax.random.split(rng, 2)

        pi = jnp.float32(math.pi)
        player_yaw = jax.random.uniform(
            k_yaw,
            shape=(),
            minval=-pi,
            maxval=pi,
            dtype=jnp.float32,
        )
        physics_state = self.backend.init_physics(task, self.cfg)
        obj_shape = self._init_obj_shapes(task)

        return EnvState(
            task=task,
            physics_state=physics_state,
            obj_shape=obj_shape,
            obj_active=jnp.asarray(task.init_obj_active, dtype=jnp.bool_),
            obj_color=jnp.asarray(task.init_obj_color, dtype=jnp.int32),
            obj_frozen=jnp.asarray(task.init_obj_frozen, dtype=jnp.bool_),
            player_yaw=jnp.asarray(player_yaw, dtype=jnp.float32),
            player_pitch=jnp.float32(0.0),
            held_obj_idx=jnp.int32(-1),
            hand_distance=jnp.float32(0.0),
            hand_force=jnp.float32(0.0),
            last_action=jnp.zeros((self.cfg.last_action_dim,), dtype=jnp.float32),
            last_reward=jnp.float32(0.0),
            trial_step=jnp.int32(0),
            trial_idx=jnp.int32(0),
            episode_step=jnp.int32(0),
            trial_score=jnp.float32(0.0),
            episode_score=jnp.float32(0.0),
            rng=next_rng,
        )

    def reset_episode(
        self,
        rng: jax.Array,
        task: TaskSpec | None = None,
        split: str = "train",
    ) -> tuple[EnvState, Observation]:
        """Reset episode, optionally sampling a procedural task when ``task is None``."""
        state = self.reset_episode_state(rng, task=task, split=split)
        return state, self.build_observation(state)

    def reset_trial_state(
        self,
        state: EnvState,
        rng: jax.Array,
    ) -> EnvState:
        """Reset trial within an episode returning only ``EnvState`` (defers RGB rendering)."""
        k_yaw, raw_next_rng = jax.random.split(rng, 2)
        next_rng = _match_rng_format(raw_next_rng, state.rng)

        pi = jnp.float32(math.pi)
        player_yaw = jax.random.uniform(
            k_yaw,
            shape=(),
            minval=-pi,
            maxval=pi,
            dtype=jnp.float32,
        )
        task = state.task
        physics_state = self.backend.init_physics(task, self.cfg)
        obj_shape = self._init_obj_shapes(task)

        return EnvState(
            task=task,
            physics_state=physics_state,
            obj_shape=obj_shape,
            obj_active=jnp.asarray(task.init_obj_active, dtype=jnp.bool_),
            obj_color=jnp.asarray(task.init_obj_color, dtype=jnp.int32),
            obj_frozen=jnp.asarray(task.init_obj_frozen, dtype=jnp.bool_),
            player_yaw=jnp.asarray(player_yaw, dtype=jnp.float32),
            player_pitch=jnp.float32(0.0),
            held_obj_idx=jnp.int32(-1),
            hand_distance=jnp.float32(0.0),
            hand_force=jnp.float32(0.0),
            last_action=jnp.asarray(state.last_action, dtype=jnp.float32),
            last_reward=jnp.asarray(state.last_reward, dtype=jnp.float32),
            trial_step=jnp.int32(0),
            trial_idx=jnp.asarray(state.trial_idx, dtype=jnp.int32) + jnp.int32(1),
            episode_step=jnp.asarray(state.episode_step, dtype=jnp.int32),
            trial_score=jnp.float32(0.0),
            episode_score=jnp.asarray(state.episode_score, dtype=jnp.float32),
            rng=next_rng,
        )

    def reset_trial(
        self,
        state: EnvState,
        rng: jax.Array,
    ) -> tuple[EnvState, Observation]:
        """Reset trial within an episode: preserve rules/task/episode score, randomize yaw."""
        next_state = self.reset_trial_state(state, rng)
        return next_state, self.build_observation(next_state)

    def step_state(
        self,
        state: EnvState,
        action: jax.Array,
    ) -> tuple[EnvState, jax.Array, jax.Array, dict[str, Any]]:
        """Advance environment by one agent step returning state without rendering RGB."""
        cfg = self.cfg
        act_raw = jnp.asarray(action, dtype=jnp.int32).reshape((6,))
        max_indices = jnp.asarray([d - 1 for d in cfg.action_dims], dtype=jnp.int32)
        act = jnp.clip(act_raw, jnp.int32(0), max_indices)

        yaw_table = jnp.asarray(_TURN_YAW_DELTAS, dtype=jnp.float32)
        pitch_table = jnp.asarray(_LOOK_PITCH_DELTAS, dtype=jnp.float32)
        dyaw = yaw_table[jnp.minimum(act[2], jnp.int32(len(_TURN_YAW_DELTAS) - 1))]
        dpitch = pitch_table[jnp.minimum(act[3], jnp.int32(len(_LOOK_PITCH_DELTAS) - 1))]

        new_yaw = _wrap_angle(jnp.asarray(state.player_yaw, dtype=jnp.float32) + dyaw)
        new_pitch = jnp.clip(
            jnp.asarray(state.player_pitch, dtype=jnp.float32) + dpitch,
            jnp.float32(_MIN_PITCH_RAD),
            jnp.float32(_MAX_PITCH_RAD),
        )

        phys1, held1, hand_dist1, hand_force1, contact_dist_mat = (
            self.backend.step_physics(
                state.physics_state,
                state.task,
                state.obj_active,
                state.obj_frozen,
                new_yaw,
                new_pitch,
                act,
                state.held_obj_idx,
                cfg,
            )
        )

        phys2, active2, color2, frozen2, held2, despawn_mask, spawn_mask = (
            apply_production_rules_with_masks(
                rules=state.task.rules,
                topology=state.task.topology,
                physics_state=phys1,
                obj_shape=state.obj_shape,
                obj_color=state.obj_color,
                obj_active=state.obj_active,
                obj_frozen=state.obj_frozen,
                held_obj_idx=held1,
                player_yaw=new_yaw,
                player_pitch=new_pitch,
                cfg=cfg,
                contact_dist_matrix=contact_dist_mat,
                los_fn=self._los_fn,
            )
        )

        phys3 = self.backend.spawn_despawn_objects(
            phys2,
            despawn_mask,
            spawn_mask,
            phys2.obj_pos,
            phys2.obj_quat,
        )

        held2_i32 = jnp.asarray(held2, dtype=jnp.int32).reshape(())
        still_holding = held2_i32 >= jnp.int32(0)
        hand_dist2 = jnp.where(
            still_holding,
            jnp.asarray(hand_dist1, dtype=jnp.float32),
            jnp.float32(0.0),
        )
        hand_force2 = jnp.where(
            still_holding,
            jnp.asarray(hand_force1, dtype=jnp.float32),
            jnp.float32(0.0),
        )

        any_rule_change = jnp.any(despawn_mask) | jnp.any(spawn_mask)
        goal_pred = state.task.rules.goal[1]
        goal_needs_dist = (goal_pred == PRED_TOUCHING) | (goal_pred == PRED_NEAR)
        if hasattr(self.backend, "update_object_distances_for_mask"):
            goal_dist_mat = jax.lax.cond(
                any_rule_change & goal_needs_dist,
                lambda _: jnp.asarray(
                    self.backend.update_object_distances_for_mask(
                        contact_dist_mat, phys3, active2, spawn_mask
                    ),
                    dtype=jnp.float32,
                ),
                lambda _: jnp.asarray(contact_dist_mat, dtype=jnp.float32),
                None,
            )
        else:
            goal_dist_mat = jax.lax.cond(
                any_rule_change & goal_needs_dist,
                lambda _: jnp.asarray(
                    self.backend.get_object_distances(phys3, active2)[0],
                    dtype=jnp.float32,
                ),
                lambda _: jnp.asarray(contact_dist_mat, dtype=jnp.float32),
                None,
            )

        goal_satisfied = jnp.asarray(
            evaluate_goal(
                rules=state.task.rules,
                topology=state.task.topology,
                physics_state=phys3,
                obj_shape=state.obj_shape,
                obj_color=color2,
                obj_active=active2,
                player_yaw=new_yaw,
                player_pitch=new_pitch,
                held_obj_idx=held2_i32,
                cfg=cfg,
                contact_dist_matrix=goal_dist_mat,
                los_fn=self._los_fn,
            ),
            dtype=jnp.bool_,
        )

        reward = jnp.where(
            goal_satisfied,
            jnp.float32(cfg.dt_agent * cfg.reward_per_second),
            jnp.float32(0.0),
        )
        next_trial_step = jnp.asarray(state.trial_step, dtype=jnp.int32) + jnp.int32(1)
        next_episode_step = (
            jnp.asarray(state.episode_step, dtype=jnp.int32) + jnp.int32(1)
        )
        next_trial_score = (
            jnp.asarray(state.trial_score, dtype=jnp.float32) + reward
        )
        next_episode_score = (
            jnp.asarray(state.episode_score, dtype=jnp.float32) + reward
        )
        last_action = encode_last_action(act, cfg.last_action_dim)

        next_state = EnvState(
            task=state.task,
            physics_state=phys3,
            obj_shape=state.obj_shape,
            obj_active=jnp.asarray(active2, dtype=jnp.bool_),
            obj_color=jnp.asarray(color2, dtype=jnp.int32),
            obj_frozen=jnp.asarray(frozen2, dtype=jnp.bool_),
            player_yaw=new_yaw,
            player_pitch=new_pitch,
            held_obj_idx=held2_i32,
            hand_distance=hand_dist2,
            hand_force=hand_force2,
            last_action=last_action,
            last_reward=reward,
            trial_step=next_trial_step,
            trial_idx=jnp.asarray(state.trial_idx, dtype=jnp.int32),
            episode_step=next_episode_step,
            trial_score=next_trial_score,
            episode_score=next_episode_score,
            rng=state.rng,
        )

        trial_done = jnp.asarray(
            next_trial_step >= state.task.trial_steps, dtype=jnp.bool_
        )
        episode_done = jnp.asarray(
            trial_done
            & (
                jnp.asarray(state.trial_idx, dtype=jnp.int32) + jnp.int32(1)
                >= state.task.num_trials
            ),
            dtype=jnp.bool_,
        )

        info = {
            "episode_done": episode_done,
            "goal_satisfied": goal_satisfied,
            "trial_step": next_trial_step,
            "trial_idx": next_state.trial_idx,
            "trial_score": next_trial_score,
            "episode_score": next_episode_score,
            "rule_fired": any_rule_change,
        }
        return next_state, reward, trial_done, info

    def step(
        self,
        state: EnvState,
        action: jax.Array,
    ) -> tuple[EnvState, Observation, jax.Array, jax.Array, dict[str, Any]]:
        """Advance environment by one agent step (4 physics substeps at 30 Hz = 7.5 Hz)."""
        next_state, reward, trial_done, info = self.step_state(state, action)
        obs = self.build_observation(next_state)
        return next_state, obs, reward, trial_done, info

    def render_human(
        self,
        state: EnvState,
        height: int | None = None,
        width: int | None = None,
        shadows: bool | None = None,
        show_crosshair: bool = True,
    ) -> jax.Array:
        """Render higher-resolution first-person RGB frame for human gameplay."""
        cfg = self.cfg
        return render_rgb(
            state.task.topology,
            state.physics_state.obj_pos,
            state.physics_state.obj_quat,
            state.obj_shape,
            state.obj_color,
            state.obj_active,
            state.physics_state.player_pos,
            state.player_yaw,
            state.player_pitch,
            height=cfg.render.human_height if height is None else int(height),
            width=cfg.render.human_width if width is None else int(width),
            shadows=cfg.render.shadows if shadows is None else shadows,
            held_obj_idx=state.held_obj_idx,
            show_crosshair=show_crosshair,
            cfg=cfg.render,
            env_cfg=cfg,
        )

    def render_top_down(
        self,
        state: EnvState,
        height: int | None = None,
        width: int | None = None,
        shadows: bool | None = None,
    ) -> jax.Array:
        """Render top-down orthographic overview map for the Web UI minimap."""
        cfg = self.cfg
        return render_top_down(
            state.task.topology,
            state.physics_state.obj_pos,
            state.physics_state.obj_quat,
            state.obj_shape,
            state.obj_color,
            state.obj_active,
            state.physics_state.player_pos,
            state.player_yaw,
            height=cfg.render.topdown_height if height is None else int(height),
            width=cfg.render.topdown_width if width is None else int(width),
            shadows=cfg.render.shadows if shadows is None else shadows,
            cfg=cfg.render,
            env_cfg=cfg,
        )


__all__ = ["XLandEnv", "encode_last_action"]
