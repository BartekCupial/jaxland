"""PureJaxRL-faithful PPO-RNN training, W&B logging, and rollout GIF recording for XLandEnv."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import time
from typing import Any

from flax.training.train_state import TrainState
import imageio
import jax
import jax.numpy as jnp
import numpy as np
import optax
from PIL import Image, ImageDraw

from agents.networks import ACTION_HEAD_NAMES, ActorCriticRNN, MemoryCarry, ScannedRNN
from agents.wrappers import (
    SingleTrialWrapperState,
    SingleTrialXLandWrapper,
    make_fast_env_config,
)
from xland_jax.types import Observation


@dataclasses.dataclass
class PPOConfig:
    """Hyperparameters and runtime settings for PureJaxRL-faithful PPO-RNN."""

    # Environment & task
    probe: str | None = "navigation_find_the_cube"
    procedural_seed: int | None = None
    split: str = "train"
    shadows: bool = False
    backend: str = "jax"
    force_single_trial: bool = True
    early_terminate: bool = False

    # PureJaxRL PPO-RNN hyperparameters
    lr: float = 5e-4
    num_envs: int = 64
    num_steps: int = 64
    total_timesteps: int = 500_000
    min_env_steps: int = 0
    max_wall_seconds: float = 0.0
    update_epochs: int = 4
    num_minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    weight_decay: float = 0.0
    anneal_lr: bool = True
    batch_norm_adv: bool = False
    adv_norm_eps: float = 1e-8

    # Network architecture & precision / memory optimizations
    hidden_size: int = 128
    cnn_features: int = 128
    prop_features: int = 64
    visual_encoder: str = "nature"
    rule_encoder: str = "mean"
    memory_type: str = "gru"
    gate_type: str = "gru"
    num_memory_layers: int = 1
    memory_heads: int = 4
    memory_ffn_mult: int = 2
    mem_len: int = 320
    use_rmsnorm: bool = False
    use_bias: bool = True
    use_flash_attn: bool = False
    use_relative_time: bool = False
    use_simba: bool = False
    simba_expansion: int = 2
    use_bf16: bool = False
    use_bf16_activations: bool = False
    contiguous_minibatches: bool = True

    # Runtime, logging, evaluation
    seed: int = 0
    log_interval_updates: int = 5
    eval_interval_updates: int = 0
    num_eval_envs: int = 64
    eval_gif_mid: bool = False
    eval_gif_end: bool = True
    eval_gif_fps: int = 8
    eval_gif_stride: int = 1
    eval_deterministic: bool = False
    output_dir: str = "outputs/ppo_rnn"
    run_name: str | None = None
    wandb_mode: str = "disabled"
    wandb_entity: str | None = None
    wandb_project: str = "xland-jax"
    wandb_group: str | None = None
    wandb_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.num_envs <= 0 or self.num_steps <= 0:
            raise ValueError("num_envs and num_steps must be positive.")
        if self.num_minibatches <= 0 or (self.num_envs % self.num_minibatches) != 0:
            raise ValueError(
                f"num_envs ({self.num_envs}) must be divisible by "
                f"num_minibatches ({self.num_minibatches})."
            )
        if self.update_epochs <= 0:
            raise ValueError("update_epochs must be positive.")
        if self.total_timesteps <= 0:
            raise ValueError("total_timesteps must be positive.")
        if isinstance(self.wandb_tags, list):
            self.wandb_tags = tuple(self.wandb_tags)

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.num_steps

    @property
    def num_updates(self) -> int:
        return max(1, int(self.total_timesteps // self.batch_size))

    @property
    def minibatch_size(self) -> int:
        return self.num_envs // self.num_minibatches

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["wandb_tags"] = list(self.wandb_tags)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PPOConfig:
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        if "wandb_tags" in filtered and isinstance(filtered["wandb_tags"], list):
            filtered["wandb_tags"] = tuple(filtered["wandb_tags"])
        return cls(**filtered)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Transition:
    """Single rollout transition preserving exact ``done`` (GAE) and ``last_done`` (RNN reset)."""

    done: jax.Array            # d_t returned by env.step (cuts GAE bootstrap)
    last_done: jax.Array       # d_{t-1} passed into ScannedRNN before obs_t
    action: jax.Array          # (B, 6) int32
    value: jax.Array           # (B,) float32
    reward: jax.Array          # (B,) float32
    log_prob: jax.Array        # (B,) float32
    obs: Observation           # o_t
    info: dict[str, jax.Array]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RunnerState:
    """Carry state across PPO rollout & update iterations."""

    train_state: TrainState
    env_state: SingleTrialWrapperState
    last_obs: Observation
    last_done: jax.Array       # (num_envs,) bool
    hstate: jax.Array | MemoryCarry
    rng: jax.Array


def _slice_hstate(
    hstate: jax.Array | MemoryCarry,
    selector: jax.Array,
    mb_size: int,
    *,
    contiguous: bool,
) -> jax.Array | MemoryCarry:
    """Slice GRU carry or Transformer ``MemoryCarry`` for a PPO minibatch."""
    if not isinstance(hstate, MemoryCarry):
        if contiguous:
            start = selector * jnp.int32(mb_size)
            return jax.lax.dynamic_slice_in_dim(hstate, start, mb_size, axis=0)
        return jnp.take(hstate, selector, axis=0)

    if contiguous:
        start = selector * jnp.int32(mb_size)
        s0 = lambda x: jax.lax.dynamic_slice_in_dim(x, start, mb_size, axis=0)
        s1 = lambda x: jax.lax.dynamic_slice_in_dim(x, start, mb_size, axis=1)
    else:
        s0 = lambda x: jnp.take(x, selector, axis=0)
        s1 = lambda x: jnp.take(x, selector, axis=1)

    return MemoryCarry(
        rnn_h=s0(hstate.rnn_h),
        k_cache=s1(hstate.k_cache),
        v_cache=s1(hstate.v_cache),
        ep_id_cache=s0(hstate.ep_id_cache),
        step_cache=s0(hstate.step_cache),
        valid_cache=s0(hstate.valid_cache),
        cur_ep_id=s0(hstate.cur_ep_id),
        cur_step=s0(hstate.cur_step),
        write_ptr=hstate.write_ptr,
    )


def build_wrapper_and_network(
    config: PPOConfig,
) -> tuple[SingleTrialXLandWrapper, ActorCriticRNN]:
    """Instantiate ``SingleTrialXLandWrapper`` and ``ActorCriticRNN`` for ``config``."""
    env_cfg = make_fast_env_config(shadows=config.shadows)
    wrapper = SingleTrialXLandWrapper(
        probe_name=config.probe,
        procedural_seed=config.procedural_seed,
        split=config.split,
        cfg=env_cfg,
        backend=config.backend,
        force_single_trial=config.force_single_trial,
        early_terminate=config.early_terminate,
    )
    # When use_bf16=True on GPU, enable BF16 matmul precision for Tensor Cores.
    # If use_bf16_activations=True, pad RGB C_in=3 -> 4 inside _VisualEncoder so
    # cuDNN hits BF16 Tensor Core Conv2D instead of the slow C_in=3 scalar fallback.
    is_gpu = jax.default_backend() == "gpu"
    jax.config.update(
        "jax_default_matmul_precision",
        "bfloat16" if (config.use_bf16 and is_gpu) else "default",
    )
    act_dtype = jnp.bfloat16 if (config.use_bf16_activations and is_gpu) else jnp.float32
    network = ActorCriticRNN(
        action_dims=wrapper.action_dims,
        hidden_size=config.hidden_size,
        cnn_features=config.cnn_features,
        prop_features=config.prop_features,
        dtype=act_dtype,
        use_simba=config.use_simba,
        simba_expansion=config.simba_expansion,
        pad_rgb_to_4=bool(config.use_bf16_activations and is_gpu),
        visual_encoder=config.visual_encoder,
        rule_encoder=config.rule_encoder,
        use_relative_time=config.use_relative_time,
        memory_type=config.memory_type,
        gate_type=config.gate_type,
        num_memory_layers=config.num_memory_layers,
        memory_heads=config.memory_heads,
        memory_ffn_mult=config.memory_ffn_mult,
        mem_len=config.mem_len,
        use_rmsnorm=config.use_rmsnorm,
        use_bias=config.use_bias,
        use_flash_attn=config.use_flash_attn,
    )
    return wrapper, network


def _make_lr_schedule(config: PPOConfig):
    num_updates = config.num_updates
    steps_per_update = config.num_minibatches * config.update_epochs

    def linear_schedule(count: jax.Array) -> jax.Array:
        frac = 1.0 - (count // steps_per_update) / jnp.float32(max(num_updates, 1))
        return jnp.float32(config.lr) * jnp.maximum(frac, jnp.float32(0.0))

    return linear_schedule


def _make_init_and_update_fns(
    config: PPOConfig,
    wrapper: SingleTrialXLandWrapper,
    network: ActorCriticRNN,
):
    """Build pure-JAX ``init_runner_state(rng)`` and ``update_step(runner_state, _)``."""

    def init_runner_state(rng: jax.Array) -> RunnerState:
        rng, reset_rng, init_rng = jax.random.split(rng, 3)
        reset_keys = jax.random.split(reset_rng, config.num_envs)
        env_state, obsv = wrapper.reset_vec(reset_keys)

        init_hstate = network.initialize_memory(config.num_envs)
        init_obs_seq = jax.tree_util.tree_map(lambda x: x[None, ...], obsv)
        init_done_seq = jnp.zeros((1, config.num_envs), dtype=jnp.bool_)
        network_params = network.init(init_rng, init_hstate, (init_obs_seq, init_done_seq))

        lr_arg = _make_lr_schedule(config) if config.anneal_lr else config.lr
        if config.weight_decay > 0.0:
            opt = optax.adamw(
                learning_rate=lr_arg,
                eps=1e-5,
                weight_decay=config.weight_decay,
            )
        else:
            opt = optax.adam(learning_rate=lr_arg, eps=1e-5)
        tx = optax.chain(optax.clip_by_global_norm(config.max_grad_norm), opt)

        train_state = TrainState.create(
            apply_fn=network.apply,
            params=network_params,
            tx=tx,
        )

        return RunnerState(
            train_state=train_state,
            env_state=env_state,
            last_obs=obsv,
            last_done=jnp.zeros((config.num_envs,), dtype=jnp.bool_),
            hstate=init_hstate,
            rng=rng,
        )

    def update_step(
        runner_state: RunnerState,
        _unused: Any,
    ) -> tuple[RunnerState, dict[str, jax.Array]]:
        # 1. COLLECT TRAJECTORIES
        initial_hstate = runner_state.hstate

        def _env_step(
            r_state: RunnerState, _u: Any
        ) -> tuple[RunnerState, Transition]:
            rng, act_rng, step_rng = jax.random.split(r_state.rng, 3)

            # SELECT ACTION: (1, num_envs, ...)
            ac_in = (
                jax.tree_util.tree_map(lambda x: x[None, ...], r_state.last_obs),
                r_state.last_done[None, ...],
            )
            next_hstate, pi, value = network.apply(
                r_state.train_state.params, r_state.hstate, ac_in, static_rules=True
            )
            action = pi.sample(act_rng)
            log_prob = pi.log_prob(action)
            action = jnp.squeeze(action, axis=0)
            log_prob = jnp.squeeze(log_prob, axis=0)
            value = jnp.squeeze(value, axis=0)

            # STEP ENV
            step_keys = jax.random.split(step_rng, config.num_envs)
            next_env_state, next_obs, reward, next_done, info = wrapper.step_vec(
                r_state.env_state, action, step_keys
            )

            transition = Transition(
                done=next_done,
                last_done=r_state.last_done,
                action=action,
                value=value,
                reward=reward,
                log_prob=log_prob,
                obs=r_state.last_obs,
                info=info,
            )
            next_runner = RunnerState(
                train_state=r_state.train_state,
                env_state=next_env_state,
                last_obs=next_obs,
                last_done=next_done,
                hstate=next_hstate,
                rng=rng,
            )
            return next_runner, transition

        runner_state, traj_batch = jax.lax.scan(
            _env_step, runner_state, None, config.num_steps
        )

        # 2. CALCULATE ADVANTAGES (PureJaxRL exact reverse-scan GAE)
        ac_in_last = (
            jax.tree_util.tree_map(lambda x: x[None, ...], runner_state.last_obs),
            runner_state.last_done[None, ...],
        )
        _, _, last_val = network.apply(
            runner_state.train_state.params, runner_state.hstate, ac_in_last, static_rules=True
        )
        last_val = jnp.squeeze(last_val, axis=0)

        def _get_advantages(
            gae_and_next_value: tuple[jax.Array, jax.Array],
            transition: Transition,
        ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
            gae, next_value = gae_and_next_value
            done = transition.done.astype(jnp.float32)
            value = transition.value
            reward = transition.reward
            delta = reward + jnp.float32(config.gamma) * next_value * (1.0 - done) - value
            gae = (
                delta
                + jnp.float32(config.gamma * config.gae_lambda) * (1.0 - done) * gae
            )
            return (gae, value), gae

        _, advantages = jax.lax.scan(
            _get_advantages,
            (jnp.zeros_like(last_val), last_val),
            traj_batch,
            reverse=True,
            unroll=16,
        )
        targets = advantages + traj_batch.value
        if config.batch_norm_adv:
            adv_for_policy = (advantages - advantages.mean()) / (
                advantages.std() + jnp.float32(config.adv_norm_eps)
            )
        else:
            adv_for_policy = advantages

        # 3. UPDATE NETWORK (minibatch along env axis, preserving time chunks)
        # Contiguous slicing avoids random-gather HBM copies of the 1.36 GB RGB rollout
        # buffer across epochs (statistically equivalent for i.i.d. parallel environments).
        mb_size = config.minibatch_size

        def _update_epoch(
            update_state: tuple[
                TrainState,
                jax.Array,
                tuple[Observation, jax.Array, jax.Array, jax.Array, jax.Array],
                jax.Array,
                jax.Array,
                jax.Array,
            ],
            _u: Any,
        ):
            train_state, init_hstate, traj_data, advs, tgts, rng = update_state
            obs_batch, last_done_batch, action_batch, value_batch, log_prob_batch = traj_data

            def _update_minibatch(
                t_state: TrainState,
                mb_selector: jax.Array,
            ):
                if config.contiguous_minibatches:
                    if config.num_minibatches == 1:
                        mb_init_hstate = init_hstate
                        mb_obs = obs_batch
                        mb_last_done = last_done_batch
                        mb_action = action_batch
                        mb_value = value_batch
                        mb_log_prob = log_prob_batch
                        mb_adv = advs
                        mb_targets = tgts
                    else:
                        start = mb_selector * jnp.int32(mb_size)
                        mb_init_hstate = _slice_hstate(
                            init_hstate, mb_selector, mb_size, contiguous=True
                        )
                        mb_obs = jax.tree_util.tree_map(
                            lambda x: jax.lax.dynamic_slice_in_dim(x, start, mb_size, axis=1),
                            obs_batch,
                        )
                        mb_last_done = jax.lax.dynamic_slice_in_dim(
                            last_done_batch, start, mb_size, axis=1
                        )
                        mb_action = jax.lax.dynamic_slice_in_dim(
                            action_batch, start, mb_size, axis=1
                        )
                        mb_value = jax.lax.dynamic_slice_in_dim(
                            value_batch, start, mb_size, axis=1
                        )
                        mb_log_prob = jax.lax.dynamic_slice_in_dim(
                            log_prob_batch, start, mb_size, axis=1
                        )
                        mb_adv = jax.lax.dynamic_slice_in_dim(advs, start, mb_size, axis=1)
                        mb_targets = jax.lax.dynamic_slice_in_dim(tgts, start, mb_size, axis=1)
                else:
                    mb_init_hstate = _slice_hstate(
                        init_hstate, mb_selector, mb_size, contiguous=False
                    )
                    mb_obs = jax.tree_util.tree_map(
                        lambda x: jnp.take(x, mb_selector, axis=1), obs_batch
                    )
                    mb_last_done = jnp.take(last_done_batch, mb_selector, axis=1)
                    mb_action = jnp.take(action_batch, mb_selector, axis=1)
                    mb_value = jnp.take(value_batch, mb_selector, axis=1)
                    mb_log_prob = jnp.take(log_prob_batch, mb_selector, axis=1)
                    mb_adv = jnp.take(advs, mb_selector, axis=1)
                    mb_targets = jnp.take(tgts, mb_selector, axis=1)

                def _loss_fn(params):
                    # Exact alignment: mb_last_done[t] == d_{t-1}, matching rollout
                    _, pi, value = network.apply(
                        params, mb_init_hstate, (mb_obs, mb_last_done), static_rules=True
                    )
                    log_prob = pi.log_prob(mb_action)

                    # Clipped value loss
                    value_pred_clipped = mb_value + jnp.clip(
                        value - mb_value, -config.clip_eps, config.clip_eps
                    )
                    value_losses = jnp.square(value - mb_targets)
                    value_losses_clipped = jnp.square(value_pred_clipped - mb_targets)
                    value_loss = (
                        jnp.float32(0.5)
                        * jnp.maximum(value_losses, value_losses_clipped).mean()
                    )

                    # Clipped surrogate policy loss with advantage normalization
                    log_ratio = log_prob - mb_log_prob
                    ratio = jnp.exp(log_ratio)
                    if config.batch_norm_adv:
                        gae_norm = mb_adv
                    else:
                        gae_norm = (mb_adv - mb_adv.mean()) / (
                            mb_adv.std() + jnp.float32(config.adv_norm_eps)
                        )
                    loss_actor1 = ratio * gae_norm
                    loss_actor2 = (
                        jnp.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps)
                        * gae_norm
                    )
                    loss_actor = -jnp.minimum(loss_actor1, loss_actor2).mean()

                    per_head_ent = pi.per_head_entropy().mean(axis=(0, 1))
                    entropy = jnp.sum(per_head_ent)

                    total_loss = (
                        loss_actor
                        + jnp.float32(config.vf_coef) * value_loss
                        - jnp.float32(config.ent_coef) * entropy
                    )
                    approx_kl = ((ratio - jnp.float32(1.0)) - log_ratio).mean()
                    clip_frac = (
                        jnp.abs(ratio - jnp.float32(1.0)) > jnp.float32(config.clip_eps)
                    ).astype(jnp.float32).mean()
                    aux = {
                        "total_loss": total_loss,
                        "policy_loss": loss_actor,
                        "value_loss": value_loss,
                        "entropy": entropy,
                        "per_head_entropy": per_head_ent,
                        "approx_kl": approx_kl,
                        "clip_frac": clip_frac,
                    }
                    return total_loss, aux

                grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                (_, aux), grads = grad_fn(t_state.params)
                grad_norm = optax.tree.norm(grads)
                t_state = t_state.apply_gradients(grads=grads)
                aux["grad_norm"] = grad_norm
                return t_state, aux

            rng, perm_rng = jax.random.split(rng)
            if config.contiguous_minibatches:
                mb_selectors = jax.random.permutation(perm_rng, config.num_minibatches)
            else:
                permutation = jax.random.permutation(perm_rng, config.num_envs)
                mb_selectors = jnp.reshape(
                    permutation, (config.num_minibatches, config.minibatch_size)
                )
            train_state, mb_metrics = jax.lax.scan(
                _update_minibatch, train_state, mb_selectors
            )
            return (train_state, init_hstate, traj_data, advs, tgts, rng), mb_metrics

        rng, update_rng = jax.random.split(runner_state.rng)
        traj_update_data = (
            traj_batch.obs,
            traj_batch.last_done,
            traj_batch.action,
            traj_batch.value,
            traj_batch.log_prob,
        )
        update_state, loss_metrics = jax.lax.scan(
            _update_epoch,
            (
                runner_state.train_state,
                initial_hstate,
                traj_update_data,
                adv_for_policy,
                targets,
                update_rng,
            ),
            None,
            config.update_epochs,
        )
        new_train_state = update_state[0]
        next_rng = update_state[-1]

        # 4. AGGREGATE COMPACT PER-UPDATE METRICS & PHYSICS EXPLOIT TELEMETRY
        info = traj_batch.info
        done_mask = info["returned_episode"].astype(jnp.float32)
        finished_episodes = jnp.sum(done_mask)
        ep_return = jnp.sum(info["returned_episode_returns"] * done_mask) / jnp.maximum(
            finished_episodes, jnp.float32(1.0)
        )
        ep_length = jnp.sum(info["returned_episode_lengths"] * done_mask) / jnp.maximum(
            finished_episodes, jnp.float32(1.0)
        )

        # Current learning rate
        if config.anneal_lr:
            cur_lr = _make_lr_schedule(config)(new_train_state.step)
        else:
            cur_lr = jnp.float32(config.lr)

        metrics: dict[str, jax.Array] = {
            "finished_episodes": finished_episodes,
            "episode_return": ep_return,
            "episode_length": ep_length,
            "step_reward_mean": jnp.mean(traj_batch.reward),
            "learning_rate": cur_lr,
            "total_loss": jnp.mean(loss_metrics["total_loss"]),
            "policy_loss": jnp.mean(loss_metrics["policy_loss"]),
            "value_loss": jnp.mean(loss_metrics["value_loss"]),
            "entropy": jnp.mean(loss_metrics["entropy"]),
            "per_head_entropy": jnp.mean(loss_metrics["per_head_entropy"], axis=(0, 1)),
            "approx_kl": jnp.mean(loss_metrics["approx_kl"]),
            "clip_frac": jnp.mean(loss_metrics["clip_frac"]),
            "grad_norm": jnp.mean(loss_metrics["grad_norm"]),
            # Physics-exploit telemetry
            "max_player_z": jnp.max(info["max_player_z"]),
            "min_player_z": jnp.min(info["min_player_z"]),
            "max_player_speed": jnp.max(info["max_player_speed"]),
            "max_obj_speed": jnp.max(info["max_obj_speed"]),
            "out_of_bounds_steps": jnp.sum(info["out_of_bounds"].astype(jnp.int32)),
            "nan_steps": jnp.sum(info["nan_flag"].astype(jnp.int32)),
            "max_hand_force": jnp.max(info["max_hand_force"]),
            "rule_fired_rate": jnp.mean(info["rule_fired"].astype(jnp.float32)),
            "goal_satisfied_rate": jnp.mean(info["goal_satisfied"].astype(jnp.float32)),
            "is_holding_rate": jnp.mean(info["is_holding"].astype(jnp.float32)),
        }

        next_runner = RunnerState(
            train_state=new_train_state,
            env_state=runner_state.env_state,
            last_obs=runner_state.last_obs,
            last_done=runner_state.last_done,
            hstate=runner_state.hstate,
            rng=next_rng,
        )
        return next_runner, metrics

    return init_runner_state, update_step


def make_train(config: PPOConfig):
    """Return PureJaxRL-style pure-JAX ``train(rng)`` function running all updates in one scan."""
    wrapper, network = build_wrapper_and_network(config)
    init_runner_state, update_step = _make_init_and_update_fns(config, wrapper, network)

    def train(rng: jax.Array) -> dict[str, Any]:
        runner_state = init_runner_state(rng)
        runner_state, metrics = jax.lax.scan(
            update_step, runner_state, None, config.num_updates
        )
        return {"runner_state": runner_state, "metrics": metrics}

    return train


def make_train_step(config: PPOConfig):
    """Return ``(init_fn, step_fn)`` compiled once for a single PPO update (zero remainder recompile)."""
    wrapper, network = build_wrapper_and_network(config)
    init_runner_state, update_step = _make_init_and_update_fns(config, wrapper, network)

    @jax.jit
    def init_fn(rng: jax.Array) -> RunnerState:
        return init_runner_state(rng)

    @jax.jit
    def step_fn(runner_state: RunnerState) -> tuple[RunnerState, dict[str, jax.Array]]:
        return update_step(runner_state, None)

    return init_fn, step_fn


def make_train_chunked(config: PPOConfig, chunk_size: int):
    """Return ``(init_fn, chunk_fn, make_chunk_runner)`` for fixed-size scanned chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    wrapper, network = build_wrapper_and_network(config)
    init_runner_state, update_step = _make_init_and_update_fns(config, wrapper, network)

    @jax.jit
    def init_fn(rng: jax.Array) -> RunnerState:
        return init_runner_state(rng)

    def make_chunk_runner(n_updates: int):
        @jax.jit
        def _run_chunk(runner_state: RunnerState):
            return jax.lax.scan(update_step, runner_state, None, n_updates)

        return _run_chunk

    return init_fn, make_chunk_runner(chunk_size), make_chunk_runner


def _compose_eval_frame(
    fp_rgb: np.ndarray,
    topdown_rgb: np.ndarray,
    header_text: str,
    target_h: int = 192,
    fp_w: int = 256,
    td_w: int = 192,
) -> np.ndarray:
    """Compose side-by-side first-person + top-down frame with a compact status header."""
    fp_img = Image.fromarray(fp_rgb.astype(np.uint8)).resize(
        (fp_w, target_h), resample=Image.Resampling.NEAREST
    )
    td_img = Image.fromarray(topdown_rgb.astype(np.uint8)).resize(
        (td_w, target_h), resample=Image.Resampling.NEAREST
    )
    bar_h = 24
    canvas = Image.new("RGB", (fp_w + td_w, target_h + bar_h), color=(20, 22, 28))
    canvas.paste(fp_img, (0, bar_h))
    canvas.paste(td_img, (fp_w, bar_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), header_text, fill=(235, 240, 245))
    return np.asarray(canvas, dtype=np.uint8)


def record_eval_gif(
    params: Any,
    config: PPOConfig,
    out_path: str | Path,
    *,
    num_steps: int | None = None,
    seed: int = 0,
    deterministic: bool | None = None,
    fps: int | None = None,
    frame_stride: int | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Roll out trained policy for one trial and save side-by-side RGB + minimap GIF."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    use_det = config.eval_deterministic if deterministic is None else bool(deterministic)
    gif_fps = config.eval_gif_fps if fps is None else int(fps)
    stride = max(1, config.eval_gif_stride if frame_stride is None else int(frame_stride))

    wrapper, network = build_wrapper_and_network(config)
    max_steps = int(wrapper.task.trial_steps) if num_steps is None else int(num_steps)

    @jax.jit
    def _policy_and_step(p, hstate, obs, last_done, w_state, rng):
        rng, act_rng, step_rng = jax.random.split(rng, 3)
        ac_in = (
            jax.tree_util.tree_map(lambda x: x[None, None, ...], obs),
            last_done[None, None],
        )
        next_h, pi, _ = network.apply(p, hstate, ac_in)
        action = pi.mode() if use_det else pi.sample(act_rng)
        action = jnp.squeeze(action, axis=(0, 1))
        next_ws, next_obs, reward, done, info = wrapper.step(w_state, action, step_rng)
        return next_h, next_ws, next_obs, reward, done, info, rng

    @jax.jit
    def _render_td(env_state):
        return wrapper.env.render_top_down(
            env_state, height=192, width=192, shadows=False
        )

    rng = jax.random.PRNGKey(int(seed))
    rng, reset_rng = jax.random.split(rng)
    w_state, obs = wrapper.reset(reset_rng)
    hstate = network.initialize_memory(1, mem_len=max(config.mem_len, max_steps + 2))
    last_done = jnp.bool_(False)

    frames: list[np.ndarray] = []
    ep_return = 0.0
    ep_goal_steps = 0
    max_z = float(w_state.ep_max_player_z)
    min_z = float(w_state.ep_min_player_z)
    max_pspd = 0.0
    max_ospd = 0.0
    oob_steps = 0
    nan_steps = 0
    steps_taken = 0

    for step_idx in range(max_steps):
        if (step_idx % stride) == 0:
            fp_np = np.asarray(obs.rgb)
            td_np = np.asarray(_render_td(w_state.env_state))
            header = (
                f"t={step_idx:03d} ret={ep_return:.2f} "
                f"hold={int(obs.is_holding)} z={float(w_state.env_state.physics_state.player_pos[0, 2]):.2f} "
                f"v={max_pspd:.1f}"
            )
            frames.append(_compose_eval_frame(fp_np, td_np, header))

        hstate, next_ws, next_obs, reward, done, info, rng = _policy_and_step(
            params, hstate, obs, last_done, w_state, rng
        )
        ep_return += float(reward)
        ep_goal_steps += int(bool(info["goal_satisfied"]))
        max_z = max(max_z, float(info["max_player_z"]))
        min_z = min(min_z, float(info["min_player_z"]))
        max_pspd = max(max_pspd, float(info["max_player_speed"]))
        max_ospd = max(max_ospd, float(info["max_obj_speed"]))
        oob_steps += int(bool(info["out_of_bounds"]))
        nan_steps += int(bool(info["nan_flag"]))
        steps_taken = step_idx + 1

        w_state = next_ws
        obs = next_obs
        last_done = done
        if bool(done):
            break

    if frames:
        duration_ms = 1000.0 / max(gif_fps, 1)
        imageio.mimsave(str(out_file), frames, duration=duration_ms, loop=0)

    eval_stats = {
        "eval_return": ep_return,
        "eval_length": steps_taken,
        "eval_goal_steps": ep_goal_steps,
        "eval_goal_rate": ep_goal_steps / max(steps_taken, 1),
        "eval_max_player_z": max_z,
        "eval_min_player_z": min_z,
        "eval_max_player_speed": max_pspd,
        "eval_max_obj_speed": max_ospd,
        "eval_oob_steps": oob_steps,
        "eval_nan_steps": nan_steps,
        "gif_frames": len(frames),
    }
    return out_file, eval_stats


def _summarize_training_history(
    history: list[dict[str, Any]],
    config: PPOConfig,
    wall_time_sec: float,
    compile_time_sec: float = 0.0,
) -> dict[str, Any]:
    """Compute final return, AUC, stability, and physics-exploit summary across updates."""
    finished_returns = [
        float(h["episode_return"])
        for h in history
        if float(h["finished_episodes"]) > 0.0
    ]
    step_rewards = [float(h["step_reward_mean"]) for h in history]
    goal_rates = [float(h["goal_satisfied_rate"]) for h in history]

    if finished_returns:
        tail_n = max(1, int(np.ceil(0.1 * len(finished_returns))))
        last10_n = min(10, len(finished_returns))
        final_return = float(np.mean(finished_returns[-tail_n:]))
        mean_last_10 = float(np.mean(finished_returns[-last10_n:]))
        std_last_10 = float(np.std(finished_returns[-last10_n:]))
        max_return = float(np.max(finished_returns))
        auc_return = float(np.mean(finished_returns))
    else:
        final_return = 0.0
        mean_last_10 = 0.0
        std_last_10 = 0.0
        max_return = 0.0
        auc_return = 0.0

    tail_u = max(1, int(np.ceil(0.1 * len(history)))) if history else 1
    total_env_steps = len(history) * config.batch_size
    sps = total_env_steps / max(wall_time_sec, 1e-6)

    return {
        "probe": config.probe,
        "procedural_seed": config.procedural_seed,
        "num_updates": len(history),
        "total_env_steps": total_env_steps,
        "compile_time_sec": float(compile_time_sec),
        "wall_time_sec": float(wall_time_sec),
        "sps": float(sps),
        "num_finished_episode_updates": len(finished_returns),
        "final_return": final_return,
        "mean_last_10_return": mean_last_10,
        "return_std_last_10": std_last_10,
        "max_return": max_return,
        "auc_return": auc_return,
        "final_goal_rate": float(np.mean(goal_rates[-tail_u:])) if goal_rates else 0.0,
        "final_step_reward_mean": float(np.mean(step_rewards[-tail_u:])) if step_rewards else 0.0,
        "max_player_z": float(max((h["max_player_z"] for h in history), default=0.0)),
        "min_player_z": float(min((h["min_player_z"] for h in history), default=0.0)),
        "max_player_speed": float(max((h["max_player_speed"] for h in history), default=0.0)),
        "max_obj_speed": float(max((h["max_obj_speed"] for h in history), default=0.0)),
        "max_hand_force": float(max((h["max_hand_force"] for h in history), default=0.0)),
        "out_of_bounds_count": int(sum(int(h["out_of_bounds_steps"]) for h in history)),
        "nan_count": int(sum(int(h["nan_steps"]) for h in history)),
        "mean_rule_fired_rate": float(np.mean([h["rule_fired_rate"] for h in history])) if history else 0.0,
        "mean_is_holding_rate": float(np.mean([h["is_holding_rate"] for h in history])) if history else 0.0,
        "mean_approx_kl": float(np.mean([h["approx_kl"] for h in history])) if history else 0.0,
        "mean_clip_frac": float(np.mean([h["clip_frac"] for h in history])) if history else 0.0,
        "final_entropy": float(history[-1]["entropy"]) if history else 0.0,
        "final_value_loss": float(history[-1]["value_loss"]) if history else 0.0,
    }


def make_eval_fn(
    config: PPOConfig,
    wrapper: SingleTrialXLandWrapper,
    network: ActorCriticRNN,
):
    """Build JIT-compiled N-env evaluator returning standardized return/success metrics."""
    trial_steps = int(wrapper.task.trial_steps)
    num_eval = int(config.num_eval_envs)
    eval_step_vmap = jax.vmap(wrapper._step_raw, in_axes=(0, 0))
    eval_mem_len = max(int(config.mem_len), trial_steps + 2)

    @jax.jit
    def evaluate_policy(params: Any, eval_key: jax.Array) -> dict[str, jax.Array]:
        k_rst, k_loop = jax.random.split(eval_key)
        ws, obs = wrapper.reset_vec(jax.random.split(k_rst, num_eval))
        hstate = network.initialize_memory(num_eval, mem_len=eval_mem_len)
        last_done = jnp.zeros((num_eval,), dtype=jnp.bool_)

        def _eval_step(carry, step_in):
            ws_c, obs_c, done_c, h_c, ever_solved, first_step, tot_ret, goal_steps = carry
            t_idx, s_key = step_in
            ac_in = (
                jax.tree_util.tree_map(lambda x: x[None, ...], obs_c),
                done_c[None, ...],
            )
            next_h, pi, _ = network.apply(params, h_c, ac_in, static_rules=True)
            act = pi.mode() if config.eval_deterministic else pi.sample(s_key)
            act = jnp.squeeze(act, axis=0)
            next_ws, next_obs, reward, _, info = eval_step_vmap(ws_c, act)
            hit = jnp.asarray(info["goal_satisfied"], dtype=jnp.bool_) | (
                reward > jnp.float32(0.0)
            )
            first_hit = (~ever_solved) & hit
            new_first = jnp.where(first_hit, t_idx + jnp.int32(1), first_step)
            new_solved = ever_solved | hit
            if config.early_terminate:
                # wrapper._step_raw already multiplies reward by remaining_steps on hit
                rem_steps = jnp.maximum(jnp.int32(trial_steps) - t_idx, jnp.int32(1))
                step_ret = jnp.where(ever_solved, jnp.float32(0.0), reward.astype(jnp.float32))
                step_g = jnp.where(
                    ever_solved,
                    jnp.int32(0),
                    jnp.where(first_hit, rem_steps, jnp.int32(0)),
                )
            else:
                step_ret = reward.astype(jnp.float32)
                step_g = hit.astype(jnp.int32)
            return (
                next_ws,
                next_obs,
                jnp.zeros((num_eval,), dtype=jnp.bool_),
                next_h,
                new_solved,
                new_first,
                tot_ret + step_ret,
                goal_steps + step_g,
            ), None

        step_keys = jax.random.split(k_loop, trial_steps)
        init_carry = (
            ws,
            obs,
            last_done,
            hstate,
            jnp.zeros((num_eval,), dtype=jnp.bool_),
            jnp.full((num_eval,), trial_steps, dtype=jnp.int32),
            jnp.zeros((num_eval,), dtype=jnp.float32),
            jnp.zeros((num_eval,), dtype=jnp.int32),
        )
        final_carry, _ = jax.lax.scan(
            _eval_step,
            init_carry,
            (jnp.arange(trial_steps, dtype=jnp.int32), step_keys),
        )
        _, _, _, _, ever_solved, first_step, tot_ret, goal_steps = final_carry
        n_solved = jnp.maximum(jnp.sum(ever_solved.astype(jnp.float32)), jnp.float32(1.0))
        return {
            "eval_success_rate": jnp.mean(ever_solved.astype(jnp.float32)),
            "eval_mean_return": jnp.mean(tot_ret),
            "eval_goal_fraction": jnp.mean(goal_steps.astype(jnp.float32) / float(trial_steps)),
            "eval_mean_solve_step": jnp.sum(
                jnp.where(ever_solved, first_step.astype(jnp.float32), jnp.float32(0.0))
            )
            / n_solved,
        }

    return evaluate_policy


def run_training(
    config: PPOConfig,
    *,
    result_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run JIT-compiled PPO-RNN training with live W&B logging & rollout GIFs.

    Cold XLA compilation of ``init_fn`` and ``step_fn`` is timed explicitly via
    ``.lower(...).compile()`` and reported in ``compile_time_sec``; ``wall_time_sec``
    and ``sps`` measure pure steady-state RL training execution excluding both
    compilation and evaluation GIF rendering.
    """
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_name = config.run_name or (
        f"ppo_{config.probe or f'proc{config.procedural_seed}'}_s{config.seed}"
    )

    wb_run = None
    wandb_mod = None
    if config.wandb_mode != "disabled":
        import wandb as _wandb

        wandb_mod = _wandb
        wb_run = _wandb.init(
            entity=config.wandb_entity,
            project=config.wandb_project,
            group=config.wandb_group,
            name=run_name,
            config=config.to_dict(),
            mode=config.wandb_mode,
            tags=list(config.wandb_tags) if config.wandb_tags else None,
            dir=str(out_dir),
            reinit="finish_previous",
        )

    try:
        total_updates = config.num_updates
        wrapper, network = build_wrapper_and_network(config)
        init_runner_state, update_step = _make_init_and_update_fns(config, wrapper, network)
        init_fn = jax.jit(init_runner_state)
        step_fn = jax.jit(lambda rs: update_step(rs, None))
        eval_fn = make_eval_fn(config, wrapper, network) if config.eval_interval_updates > 0 else None

        rng = jax.random.PRNGKey(int(config.seed))

        # Lower & compile init_fn and step_fn explicitly before starting training timer
        t_compile_init_start = time.perf_counter()
        compiled_init_fn = init_fn.lower(rng).compile()
        compile_init_sec = time.perf_counter() - t_compile_init_start

        runner_state = compiled_init_fn(rng)
        jax.block_until_ready(runner_state.hstate)

        t_compile_step_start = time.perf_counter()
        compiled_step_fn = step_fn.lower(runner_state).compile()
        compile_step_sec = time.perf_counter() - t_compile_step_start

        compile_eval_sec = 0.0
        if eval_fn is not None:
            t_ce = time.perf_counter()
            eval_fn = eval_fn.lower(runner_state.train_state.params, jax.random.PRNGKey(int(config.seed) + 777)).compile()
            compile_eval_sec = time.perf_counter() - t_ce

        compile_time_sec = compile_init_sec + compile_step_sec + compile_eval_sec

        history: list[dict[str, Any]] = []
        eval_history: list[dict[str, float]] = []
        best_eval_succ = 0.0
        best_eval_ret = 0.0
        mid_gif_recorded = False
        mid_gif_path: str | None = None
        eval_gif_time_sec = 0.0
        t_train_start = time.perf_counter()

        for u_idx in range(total_updates):
            t_step_start = time.perf_counter()
            runner_state, step_metrics = compiled_step_fn(runner_state)
            step_metrics_np = jax.device_get(step_metrics)
            t_step_end = time.perf_counter()
            t_step_elapsed = max(t_step_end - t_step_start, 1e-6)
            step_sps = config.batch_size / t_step_elapsed

            global_step = (u_idx + 1) * config.batch_size
            train_elapsed_sec = max(
                (t_step_end - t_train_start) - eval_gif_time_sec, 1e-6
            )
            wall_done = (
                config.max_wall_seconds > 0.0
                and train_elapsed_sec >= config.max_wall_seconds
                and global_step >= config.min_env_steps
            )
            is_last_update = (u_idx + 1 >= total_updates) or wall_done
            cum_sps = global_step / train_elapsed_sec
            per_head = np.asarray(step_metrics_np["per_head_entropy"], dtype=np.float64)
            rec: dict[str, Any] = {
                "update": u_idx + 1,
                "global_step": global_step,
                "sps": cum_sps,
                "step_sps": step_sps,
                "finished_episodes": float(step_metrics_np["finished_episodes"]),
                "episode_return": float(step_metrics_np["episode_return"]),
                "episode_length": float(step_metrics_np["episode_length"]),
                "step_reward_mean": float(step_metrics_np["step_reward_mean"]),
                "learning_rate": float(step_metrics_np["learning_rate"]),
                "total_loss": float(step_metrics_np["total_loss"]),
                "policy_loss": float(step_metrics_np["policy_loss"]),
                "value_loss": float(step_metrics_np["value_loss"]),
                "entropy": float(step_metrics_np["entropy"]),
                "approx_kl": float(step_metrics_np["approx_kl"]),
                "clip_frac": float(step_metrics_np["clip_frac"]),
                "grad_norm": float(step_metrics_np["grad_norm"]),
                "max_player_z": float(step_metrics_np["max_player_z"]),
                "min_player_z": float(step_metrics_np["min_player_z"]),
                "max_player_speed": float(step_metrics_np["max_player_speed"]),
                "max_obj_speed": float(step_metrics_np["max_obj_speed"]),
                "out_of_bounds_steps": int(step_metrics_np["out_of_bounds_steps"]),
                "nan_steps": int(step_metrics_np["nan_steps"]),
                "max_hand_force": float(step_metrics_np["max_hand_force"]),
                "rule_fired_rate": float(step_metrics_np["rule_fired_rate"]),
                "goal_satisfied_rate": float(step_metrics_np["goal_satisfied_rate"]),
                "is_holding_rate": float(step_metrics_np["is_holding_rate"]),
            }
            history.append(rec)

            if wb_run is not None and wandb_mod is not None:
                log_payload: dict[str, Any] = {
                    "perf/sps": rec["sps"],
                    "perf/step_sps": rec["step_sps"],
                    "charts/sps": rec["sps"],
                    "charts/step_reward_mean": rec["step_reward_mean"],
                    "charts/learning_rate": rec["learning_rate"],
                    "losses/total_loss": rec["total_loss"],
                    "losses/policy_loss": rec["policy_loss"],
                    "losses/value_loss": rec["value_loss"],
                    "losses/entropy": rec["entropy"],
                    "losses/approx_kl": rec["approx_kl"],
                    "losses/clip_frac": rec["clip_frac"],
                    "losses/grad_norm": rec["grad_norm"],
                    "physics/max_player_z": rec["max_player_z"],
                    "physics/min_player_z": rec["min_player_z"],
                    "physics/max_player_speed": rec["max_player_speed"],
                    "physics/max_obj_speed": rec["max_obj_speed"],
                    "physics/out_of_bounds_steps": rec["out_of_bounds_steps"],
                    "physics/nan_steps": rec["nan_steps"],
                    "physics/max_hand_force": rec["max_hand_force"],
                    "physics/rule_fired_rate": rec["rule_fired_rate"],
                    "physics/goal_satisfied_rate": rec["goal_satisfied_rate"],
                    "physics/is_holding_rate": rec["is_holding_rate"],
                }
                if rec["finished_episodes"] > 0.0:
                    log_payload["charts/episode_return"] = rec["episode_return"]
                    log_payload["charts/episode_length"] = rec["episode_length"]
                for h_i, h_name in enumerate(ACTION_HEAD_NAMES):
                    if h_i < len(per_head):
                        log_payload[f"entropy/{h_name}"] = float(per_head[h_i])
                wandb_mod.log(log_payload, step=global_step)

            updates_done = u_idx + 1
            if eval_fn is not None and (
                updates_done == 1
                or (updates_done % config.eval_interval_updates == 0)
                or is_last_update
            ):
                t_ev0 = time.perf_counter()
                ev_raw = jax.device_get(
                    eval_fn(
                        runner_state.train_state.params,
                        jax.random.PRNGKey(int(config.seed) + 10_000 + updates_done),
                    )
                )
                eval_gif_time_sec += time.perf_counter() - t_ev0
                ev_rec = {
                    "iter": float(updates_done),
                    "env_steps": float(global_step),
                    "wall_s": float(time.perf_counter() - t_train_start + compile_time_sec),
                    "train_wall_s": float(train_elapsed_sec),
                    "eval_success_rate": float(ev_raw["eval_success_rate"]),
                    "eval_mean_return": float(ev_raw["eval_mean_return"]),
                    "eval_goal_fraction": float(ev_raw["eval_goal_fraction"]),
                    "eval_mean_solve_step": float(ev_raw["eval_mean_solve_step"]),
                }
                eval_history.append(ev_rec)
                best_eval_succ = max(best_eval_succ, ev_rec["eval_success_rate"])
                best_eval_ret = max(best_eval_ret, ev_rec["eval_mean_return"])
                print(
                    f"[PPO] u={updates_done:4d} t={train_elapsed_sec:6.0f}s step={global_step:10,d} "
                    f"| sps={cum_sps:7.0f} | ent={rec['entropy']:.2f} "
                    f"| EVAL succ={100.0 * ev_rec['eval_success_rate']:5.1f}% "
                    f"ret={ev_rec['eval_mean_return']:5.2f} "
                    f"gfrac={100.0 * ev_rec['eval_goal_fraction']:4.1f}% "
                    f"solve_t={ev_rec['eval_mean_solve_step']:5.1f}",
                    flush=True,
                )
                if wb_run is not None and wandb_mod is not None:
                    wandb_mod.log(
                        {
                            "eval/success_rate": ev_rec["eval_success_rate"],
                            "eval/mean_return": ev_rec["eval_mean_return"],
                            "eval/goal_fraction": ev_rec["eval_goal_fraction"],
                            "eval/mean_solve_step": ev_rec["eval_mean_solve_step"],
                            "eval/train_wall_s": ev_rec["train_wall_s"],
                        },
                        step=global_step,
                    )

            if (
                config.eval_gif_mid
                and not mid_gif_recorded
                and updates_done >= max(1, total_updates // 2)
                and updates_done < total_updates
            ):
                t_gif_start = time.perf_counter()
                mid_file = out_dir / f"{run_name}_mid.gif"
                mid_path, _ = record_eval_gif(
                    runner_state.train_state.params,
                    config,
                    mid_file,
                    seed=config.seed + 101,
                )
                mid_gif_recorded = True
                mid_gif_path = str(mid_path)
                if wb_run is not None and wandb_mod is not None and mid_path.exists():
                    wandb_mod.log(
                        {"eval/mid_rollout": wandb_mod.Video(str(mid_path), format="gif")},
                        step=global_step,
                    )
                eval_gif_time_sec += time.perf_counter() - t_gif_start

            if wall_done:
                break

        jax.block_until_ready(runner_state.hstate)
        wall_time_sec = max(
            (time.perf_counter() - t_train_start) - eval_gif_time_sec, 1e-6
        )
        summary = _summarize_training_history(
            history, config, wall_time_sec, compile_time_sec=compile_time_sec
        )
        summary["run_name"] = run_name
        summary["config"] = config.to_dict()
        summary["mid_gif_path"] = mid_gif_path
        summary["num_params"] = int(
            sum(x.size for x in jax.tree_util.tree_leaves(runner_state.train_state.params))
        )
        if eval_history:
            summary["best_eval_success_rate"] = float(best_eval_succ)
            summary["best_eval_mean_return"] = float(best_eval_ret)
            summary["final_eval"] = eval_history[-1]
            with (out_dir / "eval_history.json").open("w", encoding="utf-8") as ef:
                json.dump(eval_history, ef, indent=2)

        end_gif_path: str | None = None
        eval_stats: dict[str, Any] | None = None
        if config.eval_gif_end:
            end_file = out_dir / f"{run_name}_final.gif"
            gif_path, eval_stats = record_eval_gif(
                runner_state.train_state.params,
                config,
                end_file,
                seed=config.seed + 202,
            )
            end_gif_path = str(gif_path)
            if wb_run is not None and wandb_mod is not None and gif_path.exists():
                wandb_mod.log(
                    {
                        "eval/final_rollout": wandb_mod.Video(str(gif_path), format="gif"),
                        "eval/return": eval_stats["eval_return"],
                        "eval/goal_rate": eval_stats["eval_goal_rate"],
                    },
                    step=summary["total_env_steps"],
                )

        summary["gif_path"] = end_gif_path
        summary["eval_stats"] = eval_stats

        if wb_run is not None:
            for k in (
                "final_return",
                "mean_last_10_return",
                "return_std_last_10",
                "max_return",
                "auc_return",
                "final_goal_rate",
                "max_player_z",
                "min_player_z",
                "max_player_speed",
                "max_obj_speed",
                "out_of_bounds_count",
                "nan_count",
                "compile_time_sec",
                "wall_time_sec",
                "sps",
            ):
                wb_run.summary[k] = summary[k]

        target_json = (
            Path(result_json_path)
            if result_json_path is not None
            else out_dir / f"{run_name}_result.json"
        )
        target_json.parent.mkdir(parents=True, exist_ok=True)
        with target_json.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # Persist compact per-update learning curve for grid plotting
        curve_path = out_dir / "learning_curve.json"
        curve_records = [
            {
                "global_step": int(h["global_step"]),
                "episode_return": float(h["episode_return"]),
                "finished_episodes": float(h["finished_episodes"]),
                "goal_satisfied_rate": float(h["goal_satisfied_rate"]),
                "entropy": float(h["entropy"]),
            }
            for h in history
        ]
        with curve_path.open("w", encoding="utf-8") as f:
            json.dump(curve_records, f)

        return summary
    finally:
        if wb_run is not None and wandb_mod is not None:
            wandb_mod.finish()


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PureJaxRL-faithful PPO-RNN trainer for XLandEnv.")
    p.add_argument("--config-json", type=str, default=None, help="Optional JSON file with PPOConfig fields.")
    p.add_argument("--result-json", type=str, default=None, help="Optional output path for result summary JSON.")
    p.add_argument("--probe", type=str, default=None, help="Table F.1 probe name.")
    p.add_argument("--procedural-seed", type=int, default=None, help="Procedural task seed (mutually exclusive with --probe).")
    p.add_argument("--split", type=str, default=None, choices=("train", "eval"))
    p.add_argument("--shadows", action="store_true", default=None)
    p.add_argument("--backend", type=str, default=None, choices=("jax", "mjx"))
    p.add_argument("--early-terminate", action=argparse.BooleanOptionalAction, default=None)

    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--num-steps", type=int, default=None)
    p.add_argument("--total-timesteps", type=int, default=None)
    p.add_argument("--min-env-steps", type=int, default=None)
    p.add_argument("--max-wall-seconds", type=float, default=None)
    p.add_argument("--update-epochs", type=int, default=None)
    p.add_argument("--num-minibatches", type=int, default=None)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--gae-lambda", type=float, default=None)
    p.add_argument("--clip-eps", type=float, default=None)
    p.add_argument("--ent-coef", type=float, default=None)
    p.add_argument("--vf-coef", type=float, default=None)
    p.add_argument("--max-grad-norm", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--anneal-lr", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--batch-norm-adv", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--adv-norm-eps", type=float, default=None)
    p.add_argument("--hidden-size", type=int, default=None)
    p.add_argument("--cnn-features", type=int, default=None)
    p.add_argument("--prop-features", type=int, default=None)
    p.add_argument("--visual-encoder", type=str, default=None, choices=("simba_cnn_v2", "simba_cnn", "impala", "nature"))
    p.add_argument("--rule-encoder", type=str, default=None, choices=("attn", "mean"))
    p.add_argument("--memory-type", type=str, default=None, choices=("gru", "gru_attn", "transformer"))
    p.add_argument("--gate-type", type=str, default=None, choices=("gru", "residual", "highway"))
    p.add_argument("--num-memory-layers", type=int, default=None)
    p.add_argument("--memory-heads", type=int, default=None)
    p.add_argument("--memory-ffn-mult", type=int, default=None)
    p.add_argument("--mem-len", type=int, default=None)
    p.add_argument("--rmsnorm", dest="use_rmsnorm", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--bias", dest="use_bias", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--flash-attn", dest="use_flash_attn", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--use-relative-time", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--use-simba", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--simba-expansion", type=int, default=None)
    p.add_argument("--use-bf16", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--use-bf16-activations", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--contiguous-minibatches", action=argparse.BooleanOptionalAction, default=None)

    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--log-interval-updates", type=int, default=None)
    p.add_argument("--eval-interval-updates", type=int, default=None)
    p.add_argument("--num-eval-envs", type=int, default=None)
    p.add_argument("--output-dir", "--out-dir", dest="output_dir", type=str, default=None)
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--wandb-mode", type=str, default=None, choices=("online", "offline", "disabled"))
    p.add_argument("--wandb-entity", type=str, default=None)
    p.add_argument("--wandb-project", type=str, default=None)
    p.add_argument("--wandb-group", type=str, default=None)
    p.add_argument("--no-gif", action="store_true", help="Disable end-of-training GIF recording.")
    p.add_argument("--mid-gif", action="store_true", help="Enable mid-training GIF recording.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.config_json is not None:
        with Path(args.config_json).open("r", encoding="utf-8") as f:
            base_dict = json.load(f)
        config = PPOConfig.from_dict(base_dict)
    else:
        config = PPOConfig()

    overrides = {
        "probe": args.probe,
        "procedural_seed": args.procedural_seed,
        "split": args.split,
        "shadows": args.shadows,
        "backend": args.backend,
        "early_terminate": args.early_terminate,
        "lr": args.lr,
        "num_envs": args.num_envs,
        "num_steps": args.num_steps,
        "total_timesteps": args.total_timesteps,
        "min_env_steps": args.min_env_steps,
        "max_wall_seconds": args.max_wall_seconds,
        "update_epochs": args.update_epochs,
        "num_minibatches": args.num_minibatches,
        "gamma": args.gamma,
        "gae_lambda": args.gae_lambda,
        "clip_eps": args.clip_eps,
        "ent_coef": args.ent_coef,
        "vf_coef": args.vf_coef,
        "max_grad_norm": args.max_grad_norm,
        "weight_decay": args.weight_decay,
        "anneal_lr": args.anneal_lr,
        "batch_norm_adv": args.batch_norm_adv,
        "adv_norm_eps": args.adv_norm_eps,
        "hidden_size": args.hidden_size,
        "cnn_features": args.cnn_features,
        "prop_features": args.prop_features,
        "visual_encoder": args.visual_encoder,
        "rule_encoder": args.rule_encoder,
        "memory_type": args.memory_type,
        "gate_type": args.gate_type,
        "num_memory_layers": args.num_memory_layers,
        "memory_heads": args.memory_heads,
        "memory_ffn_mult": args.memory_ffn_mult,
        "mem_len": args.mem_len,
        "use_rmsnorm": args.use_rmsnorm,
        "use_bias": args.use_bias,
        "use_flash_attn": args.use_flash_attn,
        "use_relative_time": args.use_relative_time,
        "use_simba": args.use_simba,
        "simba_expansion": args.simba_expansion,
        "use_bf16": args.use_bf16,
        "use_bf16_activations": args.use_bf16_activations,
        "contiguous_minibatches": args.contiguous_minibatches,
        "seed": args.seed,
        "log_interval_updates": args.log_interval_updates,
        "eval_interval_updates": args.eval_interval_updates,
        "num_eval_envs": args.num_eval_envs,
        "output_dir": args.output_dir,
        "run_name": args.run_name,
        "wandb_mode": args.wandb_mode,
        "wandb_entity": args.wandb_entity,
        "wandb_project": args.wandb_project,
        "wandb_group": args.wandb_group,
    }
    if args.procedural_seed is not None and args.probe is None:
        config.probe = None
    for k, v in overrides.items():
        if v is not None:
            setattr(config, k, v)
    if args.no_gif:
        config.eval_gif_end = False
    if args.mid_gif:
        config.eval_gif_mid = True

    # Re-validate after CLI overrides
    config = PPOConfig.from_dict(config.to_dict())
    summary = run_training(config, result_json_path=args.result_json)
    print(
        f"[{summary['run_name']}] steps={summary['total_env_steps']} "
        f"compile={summary['compile_time_sec']:.2f}s wall={summary['wall_time_sec']:.2f}s "
        f"sps={summary['sps']:.0f} final_ret={summary['final_return']:.3f} "
        f"auc={summary['auc_return']:.3f} max_z={summary['max_player_z']:.2f} "
        f"max_v={summary['max_player_speed']:.2f} max_ov={summary['max_obj_speed']:.2f} "
        f"oob={summary['out_of_bounds_count']} nan={summary['nan_count']}"
    )
    return 0


__all__ = [
    "PPOConfig",
    "RunnerState",
    "Transition",
    "build_wrapper_and_network",
    "make_train",
    "make_train_chunked",
    "make_train_step",
    "record_eval_gif",
    "run_training",
]

if __name__ == "__main__":
    raise SystemExit(main())
