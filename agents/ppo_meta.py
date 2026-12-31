"""Modern CompleteP/muP/SwiGLU Multi-Trial Meta-PPO (RL^2) for JaxLand (`xland-jax`).

Features:
  - Canonical procedural task pools (`TIER_PRESETS` D1--D4, DE-hazard filter, rolling refresh)
  - `early_terminate=True` cumulative reward (`step_rew * rem_steps`, max 13.33/trial)
  - `XLandObsEncoder` (`simba_cnn_v2` + `attn` rule encoder) & `CausalTransformerBlock`
    (Pre-LN RMSNorm, SwiGLU 8/3, bias=False, FlashAttention, CompleteP residual scaling)
  - `SIZE_PRESETS` (width/depth/heads) + `1/d` muP + `cnn_mup` + WSD LR schedule
  - Full-lifetime rollouts (`num_steps = 600` = 6 trials) with O(1) KV-cache decode during
    rollout/eval and parallel FlashAttention over full 600-step context during PPO updates
  - Scaling levers:
      * `--arch-mode`: `shared` | `separate_trunks` | `separate_all`
      * `--gate-type`: `residual` | `highway` | `gru`
      * `--value-loss-type`: `mse` | `symlog_mse` | `hl_gauss` (Farebrother et al., ICML 2024)
  - Exact XLA training FLOPs/token probe & effective feature rank (`rep_srank`) diagnostics.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
import time
from typing import Any

import flax.linen as nn
from flax.linen.initializers import constant, orthogonal
from flax.serialization import from_bytes, to_bytes
import jax
import jax.numpy as jnp
import numpy as np
import optax

from agents.meta_rl import MetaWrapperState, generate_task_pool
from agents.networks import symexp, symlog
from agents.transformer import (
    ACTION_DIMS_TUPLE,
    ACTION_VEC_DIM,
    SIZE_PRESETS,
    ActorRolloutCache,
    CausalTransformerBlock,
    CompactObs,
    EarlyTerminateMetaWrapper,
    XLandObsEncoder,
    _RMSNorm,
    action_indices_to_onehot,
    causal_segment_mask,
    init_actor_rollout_cache,
    make_optimizer as _make_opt,
    multicategorical_act,
    multicategorical_entropy,
    multicategorical_log_prob,
    pack_obs,
)
from agents.wrappers import make_fast_env_config
from xland_jax.presets import TIER_PRESETS, resolve_tier_name


# =============================================================================
# Configuration
# =============================================================================
@dataclasses.dataclass
class PPOMetaConfig:
    """Configuration for modern scaled Meta-PPO on XLand 2.0."""

    # Environment & task distribution
    tier: str = "d3_hard"
    train_pool_size: int = 32768
    eval_pool_size: int = 256
    pool_refresh_steps: int = 25_000_000
    pool_refresh_size: int = 2048
    num_trials: int = 6
    num_trials_min: int = 1
    num_trials_max: int = 6
    trial_steps: int = 100
    include_trial_info: bool = True
    early_terminate: bool = True
    shadows: bool = False
    backend: str = "jax"

    # Architecture & scaling presets
    size: str | None = "5m"
    arch_mode: str = "separate_trunks"      # shared | separate_trunks | separate_all
    memory_type: str = "transformer"        # transformer | rnn | rnn_attn
    encoder_grad_mode: str = "both"         # both | critic_only | actor_only (for separate_trunks)
    hidden_size: int = 256
    cnn_features: int = 128
    prop_features: int = 64
    num_memory_layers: int = 3
    memory_heads: int = 4
    memory_kv_heads: int = -4               # 0=MHA; >0=explicit; -4=auto GQA (4:1)
    memory_ffn_mult: int = 4                # SwiGLU -> 8/3 * d_model
    visual_encoder: str = "simba_cnn_v2"
    rule_encoder: str = "attn"
    gate_type: str = "residual"             # residual | highway | gru
    ffn_type: str = "swiglu"                # swiglu | gelu
    pos_emb: str = "rope"                   # rope | sinusoidal | none
    norm_pos: str = "pre"                   # pre | post
    use_simba: bool = True
    simba_expansion: int = 2
    use_rmsnorm: bool = True
    use_bias: bool = False
    use_flash_attn: bool = True
    use_relative_time: bool = True
    use_bf16: bool = True
    depth_scale_residual: str = "completep" # none | sqrt | completep

    # PPO algorithm & value learning
    num_envs: int = 256
    num_steps: int = 600                    # Full 6-trial lifetime rollout!
    num_minibatches: int = 16               # Envs per minibatch = num_envs // num_minibatches
    grad_accum_steps: int = 1               # Microbatch splits inside each minibatch (keeps eff batch constant at 1/K VRAM)
    update_epochs: int = 2
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    vf_clip_eps: float = 0.20               # Used for mse / symlog_mse (<=0 disables vf clipping)
    vf_coef: float = 0.5
    ent_coef: float = 0.005
    value_loss_type: str = "hl_gauss"       # mse | symlog_mse | hl_gauss
    hl_gauss_bins: int = 51
    hl_gauss_vmin: float = -0.5             # In symlog return space
    hl_gauss_vmax: float = 5.0              # symexp(5.0) = 147.4 (> 80.0 max 6-trial return)
    hl_gauss_sigma_ratio: float = 0.75      # Farebrother et al. ICML 2024 default
    norm_adv: bool = True
    adv_norm_eps: float = 1e-6

    # Optimization (CompleteP / muP / WSD)
    total_timesteps: int = 200_000_000
    max_wall_seconds: float = 0.0
    lr: float = -1.0                        # <= 0: auto via lr_scale_rule from base_lr
    base_lr: float = 3.0e-4                 # Reference LR at hidden_size=256
    lr_scale_rule: str = "mup"              # mup (1/d) | sqrt | none
    encoder_lr_mode: str = "cnn_mup"        # tied | base | cnn_mup
    critic_lr_mult: float = 1.0             # Optional separate LR multiplier on critic trunk
    lr_schedule: str = "wsd"                # constant | cosine | wsd
    lr_warmup_frac: float = 0.05
    lr_decay_frac: float = 0.15
    lr_min_ratio: float = 0.05
    adam_b2: float = 0.999
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0

    # Runtime, eval & logging
    seed: int = 0
    eval_test_trials: int = 13              # Extended OOD trial count evaluated at end of training
    eval_interval_updates: int = 40
    log_interval_updates: int = 10
    save_every_steps: int = 0
    eval_deterministic: bool = False
    output_dir: str = "outputs/ppo_meta"
    run_name: str | None = None
    init_from: str | None = None
    wandb_mode: str = "disabled"
    wandb_entity: str | None = None
    wandb_project: str = "xland-jax"
    wandb_group: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# =============================================================================
# Cumulative Early-Termination Meta-RL Wrapper
# =============================================================================
class _PPOMetaWrapper(EarlyTerminateMetaWrapper):
    """``EarlyTerminateMetaWrapper`` awarding exact cumulative reward ``step_rew * rem_steps`` on early solve."""

    def _step_raw(self, ws: MetaWrapperState, action: jax.Array):
        prev_step = ws.env_state.trial_step
        trial_cap = ws.env_state.task.trial_steps
        post_ws, reward, rl_done, t_done, ep_done, info = super()._step_raw(ws, action)
        if self.early_terminate:
            rew_f = jnp.asarray(reward, dtype=jnp.float32)
            hit = rew_f > jnp.float32(0.0)
            rem_steps = jnp.maximum(jnp.int32(trial_cap) - prev_step, jnp.int32(1)).astype(jnp.float32)
            cum_rew = jnp.where(hit, rew_f * rem_steps, jnp.float32(0.0))
            # Recompute trial/lifetime return accumulators directly from pre-step ``ws`` using
            # the early-termination-aware ``t_done``/``ep_done`` flags so both ``post_ws`` and
            # ``info`` carry exact cumulative returns even when solved mid-trial.
            cur_t_idx = jnp.clip(ws.env_state.trial_idx, 0, self.num_trials - 1)
            new_cur_ret = ws.cur_trial_return + cum_rew
            new_life_ret = ws.lifetime_return + cum_rew
            updated_t_rets = jnp.where(
                t_done,
                ws.trial_returns.at[cur_t_idx].set(new_cur_ret),
                ws.trial_returns,
            )
            ret_t_rets = jnp.where(ep_done, updated_t_rets, ws.returned_trial_returns)
            ret_life = jnp.where(ep_done, new_life_ret, ws.returned_lifetime_return)
            post_ws = dataclasses.replace(
                post_ws,
                cur_trial_return=jnp.where(t_done, jnp.float32(0.0), new_cur_ret),
                trial_returns=updated_t_rets,
                returned_trial_returns=ret_t_rets,
                lifetime_return=jnp.where(ep_done, jnp.float32(0.0), new_life_ret),
                returned_lifetime_return=ret_life,
            )
            info = {
                **info,
                "returned_lifetime_return": ret_life,
                "returned_trial_returns": ret_t_rets,
            }
            reward = cum_rew
        return post_ws, reward, rl_done, t_done, ep_done, info


# =============================================================================
# HL-Gauss Distributional Value Helpers (Farebrother et al., ICML 2024)
# =============================================================================
def hl_gauss_bin_edges_and_centers(
    num_bins: int, vmin: float, vmax: float
) -> tuple[jax.Array, jax.Array, float]:
    edges = jnp.linspace(vmin, vmax, num_bins + 1, dtype=jnp.float32)
    centers = jnp.float32(0.5) * (edges[:-1] + edges[1:])
    width = float((vmax - vmin) / float(num_bins))
    return edges, centers, width


def hl_gauss_target_probs(
    targets_symlog: jax.Array,
    edges: jax.Array,
    sigma: float,
) -> jax.Array:
    """Exact Gaussian CDF bin probabilities for HL-Gauss classification loss."""
    y = jnp.clip(targets_symlog.astype(jnp.float32), edges[0], edges[-1])[..., None]  # (..., 1)
    denom = jnp.float32(math.sqrt(2.0) * max(sigma, 1e-6))
    cdf = jnp.float32(0.5) * (jnp.float32(1.0) + jax.lax.erf((edges - y) / denom))  # (..., B+1)
    probs = jnp.maximum(cdf[..., 1:] - cdf[..., :-1], jnp.float32(0.0))
    return probs / jnp.maximum(jnp.sum(probs, axis=-1, keepdims=True), jnp.float32(1e-8))


def hl_gauss_logits_to_value(logits: jax.Array, centers: jax.Array) -> jax.Array:
    """Convert categorical value logits (..., B) -> scalar return estimate in raw reward space."""
    probs = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
    val_symlog = jnp.sum(probs * centers, axis=-1)
    return symexp(val_symlog)


# =============================================================================
# Modern Causal Transformer Trunk for PPO (Parallel Training + O(1) KV-Cache)
# =============================================================================
def _sinusoidal_pos_emb(positions: jax.Array, d_model: int, base: float = 10000.0) -> jax.Array:
    """Standard Vaswani sinusoidal positional encoding ``(B, T, d_model)`` in float32."""
    half = d_model // 2
    freqs = jnp.exp(-jnp.arange(half, dtype=jnp.float32) * (math.log(base) / max(half, 1)))
    angles = positions.astype(jnp.float32)[..., None] * freqs[None, None, :]
    emb = jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], axis=-1)
    if emb.shape[-1] < d_model:
        emb = jnp.pad(emb, ((0, 0), (0, 0), (0, d_model - emb.shape[-1])))
    return emb


class PPOTransformerHead(nn.Module):
    """Causal sequence trunk (``transformer`` | ``rnn`` | ``rnn_attn``) + optional policy/value heads."""

    hidden_size: int = 256
    num_layers: int = 3
    num_heads: int = 4
    num_kv_heads: int = 0
    ffn_mult: int = 4
    memory_type: str = "transformer"
    gate_type: str = "residual"
    ffn_type: str = "swiglu"
    pos_emb: str = "rope"
    norm_pos: str = "pre"
    use_rmsnorm: bool = True
    use_bias: bool = False
    use_flash_attn: bool = True
    residual_scale: float = 1.0
    out_init_scale: float = 1.0
    has_policy: bool = True
    has_value: bool = True
    value_dim: int = 1
    dtype: Any = jnp.float32

    def setup(self) -> None:
        dt = self.dtype
        self.in_proj = nn.Dense(
            self.hidden_size,
            use_bias=self.use_bias,
            dtype=dt,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)),
            bias_init=constant(0.0),
        )
        self.in_ln = _RMSNorm(dtype=dt) if self.use_rmsnorm else nn.LayerNorm(dtype=jnp.float32, param_dtype=jnp.float32)
        if self.memory_type == "rnn":
            self.rnn_cells = [nn.GRUCell(features=self.hidden_size, dtype=jnp.float32, param_dtype=jnp.float32, name=f"gru_{i}") for i in range(self.num_layers)]
            self.rnn_lns = [
                (_RMSNorm(dtype=dt, name=f"rnn_ln_{i}") if self.use_rmsnorm else nn.LayerNorm(dtype=jnp.float32, param_dtype=jnp.float32, name=f"rnn_ln_{i}"))
                for i in range(self.num_layers)
            ]
            self.blocks = []
        elif self.memory_type == "rnn_attn":
            self.rnn_cells = [nn.GRUCell(features=self.hidden_size, dtype=jnp.float32, param_dtype=jnp.float32, name="gru_0")]
            self.rnn_lns = [
                _RMSNorm(dtype=dt, name="rnn_ln_0") if self.use_rmsnorm else nn.LayerNorm(dtype=jnp.float32, param_dtype=jnp.float32, name="rnn_ln_0")
            ]
            n_attn = max(1, self.num_layers - 1)
            self.blocks = [
                CausalTransformerBlock(
                    d_model=self.hidden_size,
                    num_heads=self.num_heads,
                    num_kv_heads=self.num_kv_heads,
                    ffn_mult=self.ffn_mult,
                    gate_type=self.gate_type,
                    ffn_type=self.ffn_type,
                    pos_emb=self.pos_emb,
                    norm_pos=self.norm_pos,
                    dtype=dt,
                    use_rmsnorm=self.use_rmsnorm,
                    use_bias=self.use_bias,
                    use_flash_attn=self.use_flash_attn,
                    residual_scale=self.residual_scale,
                    out_init_scale=self.out_init_scale,
                    name=f"block_{i}",
                )
                for i in range(n_attn)
            ]
        else:
            self.rnn_cells = []
            self.rnn_lns = []
            self.blocks = [
                CausalTransformerBlock(
                    d_model=self.hidden_size,
                    num_heads=self.num_heads,
                    num_kv_heads=self.num_kv_heads,
                    ffn_mult=self.ffn_mult,
                    gate_type=self.gate_type,
                    ffn_type=self.ffn_type,
                    pos_emb=self.pos_emb,
                    norm_pos=self.norm_pos,
                    dtype=dt,
                    use_rmsnorm=self.use_rmsnorm,
                    use_bias=self.use_bias,
                    use_flash_attn=self.use_flash_attn,
                    residual_scale=self.residual_scale,
                    out_init_scale=self.out_init_scale,
                    name=f"block_{i}",
                )
                for i in range(self.num_layers)
            ]
        self.out_ln = _RMSNorm(dtype=dt) if self.use_rmsnorm else nn.LayerNorm(dtype=jnp.float32, param_dtype=jnp.float32)
        if self.has_policy:
            self.logits_head = nn.Dense(
                ACTION_VEC_DIM,
                use_bias=True,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                kernel_init=orthogonal(0.01),
                bias_init=constant(0.0),
            )
        if self.has_value:
            self.value_head = nn.Dense(
                self.value_dim,
                use_bias=True,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                kernel_init=orthogonal(1.0 if self.value_dim == 1 else 0.01),
                bias_init=constant(0.0),
            )

    def _norm(self, layer: nn.Module, x: jax.Array) -> jax.Array:
        if self.use_rmsnorm:
            return layer(x)
        return layer(x.astype(jnp.float32)).astype(self.dtype)

    def _embed(self, obs_emb: jax.Array, prev_actions_19: jax.Array, positions: jax.Array) -> jax.Array:
        dt = self.dtype
        u = jnp.concatenate([obs_emb.astype(dt), prev_actions_19.astype(dt)], axis=-1)
        x = self._norm(self.in_ln, self.in_proj(u))
        if self.pos_emb == "sinusoidal" and self.memory_type != "rnn":
            x = x + _sinusoidal_pos_emb(positions, self.hidden_size).astype(dt)
        return x

    def _readout(self, h: jax.Array) -> tuple[jax.Array | None, jax.Array | None, jax.Array]:
        out = self._norm(self.out_ln, h).astype(jnp.float32)
        pol = self.logits_head(out) if self.has_policy else None
        val = self.value_head(out) if self.has_value else None
        return pol, val, out

    def _scan_rnn_layer(
        self, cell: nn.GRUCell, x: jax.Array, seg_reset: jax.Array
    ) -> jax.Array:
        """Run GRUCell over ``(B, T, D)`` resetting hidden state whenever ``seg_reset`` is True."""
        b_dim = x.shape[0]
        x_tb = jnp.swapaxes(x.astype(jnp.float32), 0, 1)        # (T, B, D)
        r_tb = jnp.swapaxes(seg_reset, 0, 1)                    # (T, B)
        h0 = jnp.zeros((b_dim, self.hidden_size), dtype=jnp.float32)
        if self.is_initializing():
            _, _ = cell(h0, x_tb[0])

        def _step(h_prev, inp):
            x_t, rst_t = inp
            h_in = jnp.where(rst_t[:, None], jnp.zeros_like(h_prev), h_prev)
            h_new, y_t = cell(h_in, x_t)
            return h_new, y_t

        _, y_tb = jax.lax.scan(_step, h0, (x_tb, r_tb))
        return jnp.swapaxes(y_tb, 0, 1).astype(self.dtype)

    def __call__(
        self,
        obs_emb: jax.Array,         # (B, T, D)
        prev_actions_19: jax.Array, # (B, T, 19)
        segment_ids: jax.Array,     # (B, T) int32
        positions: jax.Array,       # (B, T) int32
    ) -> tuple[jax.Array | None, jax.Array | None, jax.Array]:
        """Parallel full-lifetime causal forward -> ``(logits, value_out, trunk_feat)``."""
        x = self._embed(obs_emb, prev_actions_19, positions)
        if self.rnn_cells:
            seg_reset = jnp.concatenate(
                [jnp.ones((segment_ids.shape[0], 1), dtype=jnp.bool_), segment_ids[:, 1:] != segment_ids[:, :-1]],
                axis=1,
            )
            for cell, ln in zip(self.rnn_cells, self.rnn_lns):
                h_in = self._norm(ln, x)
                y = self._scan_rnn_layer(cell, h_in, seg_reset)
                x = x + y * jnp.asarray(self.residual_scale, dtype=self.dtype)
        if self.blocks:
            mask = causal_segment_mask(segment_ids)
            for blk in self.blocks:
                x, _, _ = blk(x, positions, mask)
        return self._readout(x)

    def step_decode(
        self,
        obs_emb: jax.Array,         # (B, 1, D)
        prev_action_19: jax.Array,  # (B, 1, 19)
        segment_id: jax.Array,      # (B,) int32
        position: jax.Array,        # (B,) int32
        cache: ActorRolloutCache,
    ) -> tuple[jax.Array | None, jax.Array | None, ActorRolloutCache]:
        """O(1) single-step online rollout decode with persistent KV/RNN cache."""
        pos_q = position[:, None]
        x = self._embed(obs_emb, prev_action_19, pos_q)
        new_rnn_h = cache.rnn_h
        if self.rnn_cells:
            rst = position == jnp.int32(0)
            h_list = []
            for i, (cell, ln) in enumerate(zip(self.rnn_cells, self.rnn_lns)):
                h_prev = jnp.where(rst[:, None], jnp.zeros_like(cache.rnn_h[i]), cache.rnn_h[i])
                h_in = self._norm(ln, x)[:, 0, :].astype(jnp.float32)
                h_new, y_t = cell(h_prev, h_in)
                x = x + (y_t[:, None, :].astype(self.dtype)) * jnp.asarray(self.residual_scale, dtype=self.dtype)
                h_list.append(h_new)
            for i in range(len(h_list), cache.rnn_h.shape[0]):
                h_list.append(cache.rnn_h[i])
            new_rnn_h = jnp.stack(h_list, axis=0)

        if self.blocks:
            m_len = cache.k_cache.shape[2]
            ptr = cache.write_ptr
            seg_k = jnp.concatenate([cache.seg_cache, segment_id[:, None]], axis=1)
            val_k = jnp.concatenate(
                [cache.valid_cache, jnp.ones((segment_id.shape[0], 1), dtype=jnp.bool_)], axis=1
            )
            attn_mask = (val_k & (segment_id[:, None] == seg_k))[:, None, None, :]

            k_news, v_news = [], []
            for i, blk in enumerate(self.blocks):
                x, k_rot, v = blk(
                    x, pos_q, attn_mask, k_cache=cache.k_cache[i], v_cache=cache.v_cache[i]
                )
                k_news.append(k_rot[:, 0])
                v_news.append(v[:, 0])
            for i in range(len(k_news), cache.k_cache.shape[0]):
                k_news.append(jnp.zeros_like(k_news[0]))
                v_news.append(jnp.zeros_like(v_news[0]))

            k_stack = jnp.stack(k_news, axis=0).astype(cache.k_cache.dtype)
            v_stack = jnp.stack(v_news, axis=0).astype(cache.v_cache.dtype)
            new_cache = ActorRolloutCache(
                k_cache=cache.k_cache.at[:, :, ptr].set(k_stack),
                v_cache=cache.v_cache.at[:, :, ptr].set(v_stack),
                seg_cache=cache.seg_cache.at[:, ptr].set(segment_id),
                pos_cache=cache.pos_cache.at[:, ptr].set(position),
                valid_cache=cache.valid_cache.at[:, ptr].set(jnp.bool_(True)),
                write_ptr=(ptr + jnp.int32(1)) % jnp.int32(m_len),
                rnn_h=new_rnn_h,
            )
        else:
            new_cache = dataclasses.replace(cache, rnn_h=new_rnn_h)
        pol, val, _ = self._readout(x[:, 0, :])
        return pol, val, new_cache


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class PPOMetaRolloutState:
    ws: MetaWrapperState
    cur_obs: CompactObs
    lifetime_ids: jax.Array     # (E,) int32
    lifetime_steps: jax.Array   # (E,) int32
    prev_actions: jax.Array     # (E, 6) int8
    actor_cache: ActorRolloutCache
    critic_cache: ActorRolloutCache | None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class PPOMetaBatch:
    obs: CompactObs             # (E, T, ...)
    actions_idx: jax.Array      # (E, T, 6) int8
    prev_actions_idx: jax.Array # (E, T, 6) int8
    log_probs: jax.Array        # (E, T) fp32
    values: jax.Array           # (E, T) fp32 (scalar raw-return estimate)
    rewards: jax.Array          # (E, T) fp32
    dones: jax.Array            # (E, T) bool (lifetime done ONLY -> GAE flows across trials!)
    segment_ids: jax.Array      # (E, T) int32
    positions: jax.Array        # (E, T) int32
    advantages: jax.Array       # (E, T) fp32
    returns: jax.Array          # (E, T) fp32


def _resolve_ppo_kv_heads(cfg: PPOMetaConfig) -> int:
    n_h = int(cfg.memory_heads)
    req = int(getattr(cfg, "memory_kv_heads", 0))
    if req == 0:
        return n_h
    if req > 0:
        return min(n_h, req)
    target = max(2, n_h // 4) if n_h >= 2 else 1
    while target > 1 and (n_h % target != 0):
        target -= 1
    return max(1, target)


def build_ppo_models(
    cfg: PPOMetaConfig, *, is_gpu: bool
) -> tuple[XLandObsEncoder, PPOTransformerHead, PPOTransformerHead | None]:
    act_dtype = jnp.bfloat16 if (cfg.use_bf16 and is_gpu) else jnp.float32
    obs_enc = XLandObsEncoder(
        hidden_size=cfg.hidden_size,
        cnn_features=cfg.cnn_features,
        prop_features=cfg.prop_features,
        visual_encoder=cfg.visual_encoder,
        rule_encoder=cfg.rule_encoder,
        use_simba=cfg.use_simba,
        simba_expansion=cfg.simba_expansion,
        use_rmsnorm=cfg.use_rmsnorm,
        use_bias=cfg.use_bias,
        use_relative_time=cfg.use_relative_time,
        dtype=act_dtype,
    )
    if cfg.depth_scale_residual == "sqrt":
        res_scale = math.sqrt(3.0 / max(1, int(cfg.num_memory_layers)))
        out_init_scale = 1.0 / math.sqrt(2.0 * max(1, int(cfg.num_memory_layers)))
    elif cfg.depth_scale_residual == "completep":
        res_scale = 3.0 / max(1, int(cfg.num_memory_layers))
        out_init_scale = 1.0 / math.sqrt(2.0 * max(1, int(cfg.num_memory_layers)))
    else:
        res_scale = 1.0
        out_init_scale = 1.0

    val_dim = int(cfg.hl_gauss_bins) if cfg.value_loss_type == "hl_gauss" else 1
    common = dict(
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_memory_layers,
        num_heads=cfg.memory_heads,
        num_kv_heads=_resolve_ppo_kv_heads(cfg),
        ffn_mult=cfg.memory_ffn_mult,
        memory_type=cfg.memory_type,
        gate_type=cfg.gate_type,
        ffn_type=cfg.ffn_type,
        pos_emb=cfg.pos_emb,
        norm_pos=cfg.norm_pos,
        use_rmsnorm=cfg.use_rmsnorm,
        use_bias=cfg.use_bias,
        use_flash_attn=cfg.use_flash_attn,
        residual_scale=res_scale,
        out_init_scale=out_init_scale,
        dtype=act_dtype,
    )
    if cfg.arch_mode == "shared":
        shared_net = PPOTransformerHead(**common, has_policy=True, has_value=True, value_dim=val_dim)
        return obs_enc, shared_net, None
    actor_net = PPOTransformerHead(**common, has_policy=True, has_value=False, value_dim=1)
    critic_net = PPOTransformerHead(**common, has_policy=False, has_value=True, value_dim=val_dim)
    return obs_enc, actor_net, critic_net


def _effective_rank(feats: jax.Array) -> jax.Array:
    """Compute effective feature rank (exp of singular-value entropy) on (N, D) fp32 features."""
    x = feats.astype(jnp.float32)
    x = x - jnp.mean(x, axis=0, keepdims=True)
    # Gram matrix (D, D) is tiny (<= 1024x1024) and much faster than full (N, D) SVD
    cov = (x.T @ x) / jnp.maximum(jnp.float32(x.shape[0]), jnp.float32(1.0))
    evals = jnp.maximum(jnp.linalg.eigvalsh(cov), jnp.float32(0.0))
    s = jnp.sqrt(evals)
    p = s / jnp.maximum(jnp.sum(s), jnp.float32(1e-8))
    ent = -jnp.sum(jnp.where(p > jnp.float32(1e-8), p * jnp.log(jnp.maximum(p, jnp.float32(1e-8))), jnp.float32(0.0)))
    return jnp.exp(ent)


# =============================================================================
# Main Training Loop
# =============================================================================
def run_ppo_meta_training(cfg: PPOMetaConfig) -> dict[str, Any]:
    t_start = time.perf_counter()
    if cfg.size is not None and cfg.size in SIZE_PRESETS:
        for k, v in SIZE_PRESETS[cfg.size].items():
            if k == "memory_ffn_mult" and cfg.memory_ffn_mult != 4:
                continue
            setattr(cfg, k, v)
    if cfg.lr <= 0.0:
        if cfg.lr_scale_rule == "mup":
            cfg.lr = float(cfg.base_lr * (256.0 / float(cfg.hidden_size)))
        elif cfg.lr_scale_rule == "sqrt":
            cfg.lr = float(cfg.base_lr * math.sqrt(256.0 / float(cfg.hidden_size)))
        else:
            cfg.lr = float(cfg.base_lr)

    assert cfg.num_envs % cfg.num_minibatches == 0, (
        f"num_envs ({cfg.num_envs}) must be divisible by num_minibatches ({cfg.num_minibatches})"
    )
    mb_envs_check = cfg.num_envs // cfg.num_minibatches
    assert cfg.grad_accum_steps >= 1 and (mb_envs_check % cfg.grad_accum_steps == 0), (
        f"mb_envs ({mb_envs_check}) must be divisible by grad_accum_steps ({cfg.grad_accum_steps})"
    )

    cfg.tier = resolve_tier_name(cfg.tier)
    tier_kw = dict(TIER_PRESETS[cfg.tier])
    if cfg.trial_steps <= 0:
        cfg.trial_steps = int(tier_kw["trial_steps"])
    tier_kw["num_trials"] = cfg.num_trials
    tier_kw["num_trials_min"] = cfg.num_trials_min
    tier_kw["num_trials_max"] = cfg.num_trials_max
    tier_kw["trial_steps"] = cfg.trial_steps

    is_gpu = jax.default_backend() == "gpu"
    jax.config.update(
        "jax_default_matmul_precision",
        "bfloat16" if (cfg.use_bf16 and is_gpu) else "default",
    )
    act_dtype = jnp.bfloat16 if (cfg.use_bf16 and is_gpu) else jnp.float32
    env_cfg = make_fast_env_config(shadows=cfg.shadows)
    lifetime_steps = int(cfg.num_trials * cfg.trial_steps)
    num_steps = int(cfg.num_steps) if cfg.num_steps > 0 else lifetime_steps

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = cfg.run_name or f"ppo_meta_{cfg.tier}_{cfg.size or 'custom'}_s{cfg.seed}"
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    # Deterministic 3-way RNG split for reproducible train/eval task pools per seed.
    rng = jax.random.PRNGKey(int(cfg.seed))
    rng, k_tr_pool, k_ev_pool = jax.random.split(rng, 3)
    rng, k_init_e, k_init_a, k_init_c, k_rst0 = jax.random.split(rng, 5)

    t_pool0 = time.perf_counter()
    print(f"[PPO^2] Generating train pool ({cfg.train_pool_size}) & eval pool ({cfg.eval_pool_size}) for tier={cfg.tier}...", flush=True)
    train_pool = generate_task_pool(k_tr_pool, cfg.train_pool_size, split="train", cfg=env_cfg, **tier_kw)
    eval_kw = dict(tier_kw)
    eval_kw["num_trials_min"] = cfg.num_trials
    eval_kw["num_trials_max"] = cfg.num_trials
    eval_pool = generate_task_pool(k_ev_pool, cfg.eval_pool_size, split="eval", cfg=env_cfg, **eval_kw)
    print(f"[PPO^2] Pools generated in {time.perf_counter() - t_pool0:.1f}s.", flush=True)

    term_de = tier_kw.get("meta_suite") == "meta_bandit"
    wrapper = _PPOMetaWrapper(
        train_pool, cfg=env_cfg, num_trials=cfg.num_trials, backend=cfg.backend,
        reset_rnn_on_trial=False, terminate_trial_on_deadend=term_de,
        early_terminate=cfg.early_terminate,
    )
    eval_wrapper = _PPOMetaWrapper(
        eval_pool, cfg=env_cfg, num_trials=cfg.num_trials, backend=cfg.backend,
        reset_rnn_on_trial=False, terminate_trial_on_deadend=term_de,
        early_terminate=cfg.early_terminate,
    )

    obs_enc, actor_net, critic_net = build_ppo_models(cfg, is_gpu=is_gpu)
    is_shared = cfg.arch_mode == "shared"
    is_sep_all = cfg.arch_mode == "separate_all"

    init_ws, init_raw_obs = wrapper.reset_vec(jax.random.split(k_rst0, cfg.num_envs), task_pool=train_pool)
    init_obs = pack_obs(init_raw_obs, include_trial_info=cfg.include_trial_info)
    dummy_obs_bt = jax.tree_util.tree_map(lambda x: x[:2, None], init_obs)

    if is_sep_all:
        ke1, ke2 = jax.random.split(k_init_e, 2)
        enc_params: Any = {
            "actor": obs_enc.init(ke1, dummy_obs_bt),
            "critic": obs_enc.init(ke2, dummy_obs_bt),
        }
    else:
        enc_params = obs_enc.init(k_init_e, dummy_obs_bt)

    dummy_emb = jnp.zeros((2, 4, cfg.hidden_size), dtype=act_dtype)
    dummy_act = jnp.zeros((2, 4, ACTION_VEC_DIM), dtype=act_dtype)
    dummy_seg = jnp.ones((2, 4), dtype=jnp.int32)
    dummy_pos = jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32)[None, :], (2, 4))

    actor_params = actor_net.init(k_init_a, dummy_emb, dummy_act, dummy_seg, dummy_pos)
    critic_params = (
        critic_net.init(k_init_c, dummy_emb, dummy_act, dummy_seg, dummy_pos)
        if critic_net is not None
        else None
    )

    n_enc = sum(x.size for x in jax.tree_util.tree_leaves(enc_params))
    n_act = sum(x.size for x in jax.tree_util.tree_leaves(actor_params))
    n_crit = sum(x.size for x in jax.tree_util.tree_leaves(critic_params)) if critic_params is not None else 0
    num_params = int(n_enc + n_act + n_crit)

    if cfg.init_from:
        ckpt_p = Path(cfg.init_from)
        if ckpt_p.is_dir():
            ckpt_p = ckpt_p / "params.msgpack"
        restored = from_bytes({"enc_params": enc_params, "actor_params": actor_params, "critic_params": critic_params}, ckpt_p.read_bytes())
        enc_params = jax.device_put(restored["enc_params"])
        actor_params = jax.device_put(restored["actor_params"])
        if critic_params is not None:
            critic_params = jax.device_put(restored["critic_params"])

    steps_per_rollout = int(cfg.num_envs * num_steps)
    est_total_updates = max(1, int(math.ceil(float(cfg.total_timesteps) / float(steps_per_rollout))))
    est_total_grad_steps = est_total_updates * int(cfg.update_epochs * cfg.num_minibatches)

    if cfg.encoder_lr_mode == "base":
        enc_lr = float(cfg.base_lr)
    elif cfg.encoder_lr_mode == "cnn_mup":
        enc_lr = float(cfg.base_lr * (128.0 / float(cfg.cnn_features)))
    else:
        enc_lr = float(cfg.lr)

    opt_enc, _ = _make_opt(enc_lr, cfg, est_total_grad_steps)
    opt_actor, lr_sched_fn = _make_opt(cfg.lr, cfg, est_total_grad_steps)
    opt_critic, _ = (
        _make_opt(cfg.lr * float(cfg.critic_lr_mult), cfg, est_total_grad_steps)
        if critic_net is not None
        else (None, None)
    )

    # Exact XLA training FLOPs per token probe
    flops_per_token = 6.0 * float(num_params)
    try:
        _fb, _fw = 2, min(16, num_steps)
        _enc_f, _act_f, _crit_f = build_ppo_models(dataclasses.replace(cfg, use_flash_attn=False), is_gpu=False)
        _f_obs = jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct((_fb, _fw) + x.shape[1:], x.dtype), init_obs)
        _f_act = jax.ShapeDtypeStruct((_fb, _fw, ACTION_VEC_DIM), jnp.float32)
        _f_seg = jax.ShapeDtypeStruct((_fb, _fw), jnp.int32)
        _f_pos = jax.ShapeDtypeStruct((_fb, _fw), jnp.int32)
        _ep_s = jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), enc_params)
        _ap_s = jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), actor_params)
        _cp_s = jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), critic_params) if critic_params is not None else None

        def _flops_probe(ep_, ap_, cp_, o_, a_, s_, p_):
            if is_sep_all:
                ea = _enc_f.apply(ep_["actor"], o_)
                ec = _enc_f.apply(ep_["critic"], o_)
            else:
                ea = _enc_f.apply(ep_, o_)
                ec = ea
            pa, va, _ = _act_f.apply(ap_, ea, a_, s_, p_)
            tot = pa.sum() + (va.sum() if va is not None else jnp.float32(0.0))
            if _crit_f is not None:
                _, vc, _ = _crit_f.apply(cp_, ec, a_, s_, p_)
                tot = tot + vc.sum()
            return tot

        _ca = jax.jit(_flops_probe, backend="cpu").lower(_ep_s, _ap_s, _cp_s, _f_obs, _f_act, _f_seg, _f_pos).cost_analysis()
        if isinstance(_ca, list):
            _ca = _ca[0]
        _fwd_tok = float(_ca.get("flops", 0.0)) / float(_fb * _fw)
        n_trunks = 1.0 if is_shared else 2.0
        _attn_delta_fwd = n_trunks * float(cfg.num_memory_layers) * 4.0 * float(max(0, num_steps - _fw)) * float(cfg.hidden_size)
        if _fwd_tok > 0.0:
            flops_per_token = 3.0 * (_fwd_tok + _attn_delta_fwd)
    except Exception as _fe:
        print(f"[PPO^2] FLOP probe fallback ({_fe}); using 6*N.", flush=True)

    print(
        f"[PPO^2] {run_name} | tier={cfg.tier} size={cfg.size} arch={cfg.arch_mode} gate={cfg.gate_type} "
        f"vloss={cfg.value_loss_type} params={num_params:,} (enc={n_enc:,} act={n_act:,} crit={n_crit:,}) | "
        f"XLA train FLOP/tok={flops_per_token/1e6:.1f}M (x{cfg.update_epochs} ep = {flops_per_token*cfg.update_epochs/1e6:.1f}M/env-step) | "
        f"lr={cfg.lr:.2e} ({cfg.lr_scale_rule}) enc_lr={enc_lr:.2e} sched={cfg.lr_schedule} E={cfg.num_envs} T={num_steps} MB={cfg.num_minibatches}",
        flush=True,
    )

    os_e = opt_enc.init(enc_params)
    os_a = opt_actor.init(actor_params)
    os_c = opt_critic.init(critic_params) if opt_critic is not None else None

    hl_edges, hl_centers, hl_width = hl_gauss_bin_edges_and_centers(
        cfg.hl_gauss_bins, cfg.hl_gauss_vmin, cfg.hl_gauss_vmax
    )
    hl_sigma = float(cfg.hl_gauss_sigma_ratio * hl_width)

    def _val_out_to_scalar(v_out: jax.Array) -> jax.Array:
        if cfg.value_loss_type == "hl_gauss":
            return hl_gauss_logits_to_value(v_out, hl_centers)
        if cfg.value_loss_type == "symlog_mse":
            return symexp(v_out[..., 0].astype(jnp.float32))
        return v_out[..., 0].astype(jnp.float32)

    cache_max_len = max(lifetime_steps, num_steps) + 8
    n_kv_heads = _resolve_ppo_kv_heads(cfg)
    init_a_cache = init_actor_rollout_cache(
        cfg.num_envs, num_layers=cfg.num_memory_layers, hidden_size=cfg.hidden_size,
        num_heads=cfg.memory_heads, num_kv_heads=n_kv_heads, max_len=cache_max_len, dtype=act_dtype,
    )
    init_c_cache = (
        init_actor_rollout_cache(
            cfg.num_envs, num_layers=cfg.num_memory_layers, hidden_size=cfg.hidden_size,
            num_heads=cfg.memory_heads, num_kv_heads=n_kv_heads, max_len=cache_max_len, dtype=act_dtype,
        )
        if critic_net is not None
        else None
    )
    rollout_state = PPOMetaRolloutState(
        ws=init_ws,
        cur_obs=init_obs,
        lifetime_ids=jnp.arange(cfg.num_envs, dtype=jnp.int32) * jnp.int32(100_000),
        lifetime_steps=jnp.zeros((cfg.num_envs,), dtype=jnp.int32),
        prev_actions=jnp.zeros((cfg.num_envs, 6), dtype=jnp.int8),
        actor_cache=init_a_cache,
        critic_cache=init_c_cache,
    )
    max_rule_segs = min(num_steps, max(32, cfg.num_trials + 2))

    # -------------------------------------------------------------------------
    # 1. Full-Lifetime On-Policy Rollout Collection + GAE
    #    Starts every num_steps=600 rollout cleanly from fresh reset tasks & empty
    #    KV-cache so step_decode matches parallel Transformer __call__ BIT-EXACTLY!
    # -------------------------------------------------------------------------
    @jax.jit
    def collect_rollout(
        e_p: Any, a_p: Any, c_p: Any, t_pool: Any, roll_key: jax.Array
    ):
        k_rst, k_loop = jax.random.split(roll_key)
        ws0, raw_obs0 = wrapper.reset_vec(jax.random.split(k_rst, cfg.num_envs), task_pool=t_pool)
        obs0 = pack_obs(raw_obs0, include_trial_info=cfg.include_trial_info)
        rs0 = PPOMetaRolloutState(
            ws=ws0,
            cur_obs=obs0,
            lifetime_ids=jnp.arange(cfg.num_envs, dtype=jnp.int32) * jnp.int32(100_000),
            lifetime_steps=jnp.zeros((cfg.num_envs,), dtype=jnp.int32),
            prev_actions=jnp.zeros((cfg.num_envs, 6), dtype=jnp.int8),
            actor_cache=init_a_cache,
            critic_cache=init_c_cache,
        )
        step_keys = jax.random.split(k_loop, num_steps)

        def _one_step(carry: PPOMetaRolloutState, s_key: jax.Array):
            k_act, k_env = jax.random.split(s_key)
            obs_e1 = jax.tree_util.tree_map(lambda x: x[:, None], carry.cur_obs)
            if is_sep_all:
                ea = obs_enc.apply(e_p["actor"], obs_e1)
                ec = obs_enc.apply(e_p["critic"], obs_e1)
            else:
                ea = obs_enc.apply(e_p, obs_e1)
                ec = ea
            prev_oh = action_indices_to_onehot(carry.prev_actions, dtype=act_dtype)[:, None, :]

            logits, val_out_a, next_a_cache = actor_net.apply(
                a_p, ea, prev_oh, carry.lifetime_ids, carry.lifetime_steps, carry.actor_cache,
                method=PPOTransformerHead.step_decode,
            )
            if critic_net is not None:
                _, val_out_c, next_c_cache = critic_net.apply(
                    c_p, ec, prev_oh, carry.lifetime_ids, carry.lifetime_steps, carry.critic_cache,
                    method=PPOTransformerHead.step_decode,
                )
                val_scalar = _val_out_to_scalar(val_out_c)
            else:
                next_c_cache = None
                val_scalar = _val_out_to_scalar(val_out_a)

            act_idx, act_oh = multicategorical_act(logits, k_act, temperature=1.0)
            lp = multicategorical_log_prob(logits, act_oh)
            act_i8 = act_idx.astype(jnp.int8)

            env_keys = jax.random.split(k_env, cfg.num_envs)
            next_ws, next_raw_obs, rewards, _, infos = wrapper.step_vec(
                carry.ws, act_idx, env_keys, task_pool=t_pool
            )
            ep_dones = infos["returned_episode"]
            t_dones = infos["trial_done"]
            next_obs = pack_obs(next_raw_obs, include_trial_info=cfg.include_trial_info)

            next_life_ids = carry.lifetime_ids + ep_dones.astype(jnp.int32)
            next_life_steps = jnp.where(ep_dones, jnp.int32(0), carry.lifetime_steps + jnp.int32(1))
            # Zero prev_action on lifetime end (and on trial reset if desired? Keep act_i8 across trials so actor knows last action, zero at lifetime start)
            next_prev_act = jnp.where(ep_dones[:, None], jnp.zeros_like(act_i8), act_i8)

            rec = (
                carry.cur_obs,
                act_i8,
                carry.prev_actions,
                lp,
                val_scalar,
                rewards.astype(jnp.float32),
                ep_dones,
                carry.lifetime_ids,
                carry.lifetime_steps,
                infos["returned_lifetime_return"],
                ep_dones.astype(jnp.float32),
                infos["returned_trial_returns"][:, 0],
                infos["returned_trial_returns"][:, -1],
                (ep_dones & infos["returned_trial_mask"][:, -1]).astype(jnp.float32),
            )
            next_carry = PPOMetaRolloutState(
                ws=next_ws,
                cur_obs=next_obs,
                lifetime_ids=next_life_ids,
                lifetime_steps=next_life_steps,
                prev_actions=next_prev_act,
                actor_cache=next_a_cache,
                critic_cache=next_c_cache,
            )
            return next_carry, rec

        final_rs, traj = jax.lax.scan(_one_step, rs0, step_keys)
        (obs_t, act_t, prev_a_t, lp_t, val_t, rew_t, done_t, seg_t, pos_t, ret_l, fin_f, ret_t1, ret_tk, kfull_f) = traj

        # Bootstrap value at final_rs
        obs_last = jax.tree_util.tree_map(lambda x: x[:, None], final_rs.cur_obs)
        if is_sep_all:
            ec_last = obs_enc.apply(e_p["critic"], obs_last)
        else:
            ec_last = obs_enc.apply(e_p, obs_last)
        prev_oh_last = action_indices_to_onehot(final_rs.prev_actions, dtype=act_dtype)[:, None, :]
        if critic_net is not None:
            _, v_last_out, _ = critic_net.apply(
                c_p, ec_last, prev_oh_last, final_rs.lifetime_ids, final_rs.lifetime_steps, final_rs.critic_cache,
                method=PPOTransformerHead.step_decode,
            )
        else:
            _, v_last_out, _ = actor_net.apply(
                a_p, ec_last, prev_oh_last, final_rs.lifetime_ids, final_rs.lifetime_steps, final_rs.actor_cache,
                method=PPOTransformerHead.step_decode,
            )
        last_val = _val_out_to_scalar(v_last_out)

        # Reverse-scan GAE (cuts ONLY on lifetime done -> credit flows across trials!)
        def _gae_step(carry, inp):
            gae, next_v = carry
            r_t, v_t, d_t = inp
            nd = jnp.float32(1.0) - d_t.astype(jnp.float32)
            delta = r_t + jnp.float32(cfg.gamma) * next_v * nd - v_t
            gae = delta + jnp.float32(cfg.gamma * cfg.gae_lambda) * nd * gae
            return (gae, v_t), gae

        _, adv_t = jax.lax.scan(
            _gae_step, (jnp.zeros_like(last_val), last_val), (rew_t, val_t, done_t), reverse=True
        )
        ret_t = adv_t + val_t

        # Transpose (T, E, ...) -> (E, T, ...) for parallel Transformer minibatches!
        def _et(x):
            return jnp.swapaxes(x, 0, 1)

        batch = PPOMetaBatch(
            obs=jax.tree_util.tree_map(_et, obs_t),
            actions_idx=_et(act_t),
            prev_actions_idx=_et(prev_a_t),
            log_probs=_et(lp_t),
            values=_et(val_t),
            rewards=_et(rew_t),
            dones=_et(done_t),
            segment_ids=_et(seg_t),
            positions=_et(pos_t),
            advantages=_et(adv_t),
            returns=_et(ret_t),
        )
        col_m = {
            "unroll_lifetimes": jnp.sum(fin_f),
            "unroll_ret_sum": jnp.sum(jnp.where(fin_f > 0, ret_l, 0.0)),
            "unroll_kfull_cnt": jnp.sum(kfull_f),
            "unroll_t1_sum": jnp.sum(jnp.where(kfull_f > 0, ret_t1, 0.0)),
            "unroll_tlast_sum": jnp.sum(jnp.where(kfull_f > 0, ret_tk, 0.0)),
        }
        return batch, col_m

    # -------------------------------------------------------------------------
    # 2. Parallel Full-Context PPO Update
    # -------------------------------------------------------------------------
    mb_envs = cfg.num_envs // cfg.num_minibatches
    ga_steps = int(cfg.grad_accum_steps)
    micro_envs = mb_envs // ga_steps

    def _mb_loss(e_p: Any, a_p: Any, c_p: Any, mb: PPOMetaBatch, adv_mean: jax.Array, adv_std: jax.Array):
        if is_sep_all:
            obs_emb_a = obs_enc.apply(e_p["actor"], mb.obs, segment_ids=mb.segment_ids, max_rule_segments=max_rule_segs)
            obs_emb_c = obs_enc.apply(e_p["critic"], mb.obs, segment_ids=mb.segment_ids, max_rule_segments=max_rule_segs)
        else:
            obs_emb = obs_enc.apply(e_p, mb.obs, segment_ids=mb.segment_ids, max_rule_segments=max_rule_segs)
            if not is_shared and cfg.encoder_grad_mode == "critic_only":
                obs_emb_a = jax.lax.stop_gradient(obs_emb)
                obs_emb_c = obs_emb
            elif not is_shared and cfg.encoder_grad_mode == "actor_only":
                obs_emb_a = obs_emb
                obs_emb_c = jax.lax.stop_gradient(obs_emb)
            else:
                obs_emb_a = obs_emb
                obs_emb_c = obs_emb

        prev_oh = action_indices_to_onehot(mb.prev_actions_idx, dtype=act_dtype)
        act_oh = action_indices_to_onehot(mb.actions_idx, dtype=jnp.float32)

        logits, val_out_a, feat_a = actor_net.apply(a_p, obs_emb_a, prev_oh, mb.segment_ids, mb.positions)
        if critic_net is not None:
            _, val_out, feat_c = critic_net.apply(c_p, obs_emb_c, prev_oh, mb.segment_ids, mb.positions)
        else:
            val_out = val_out_a
            feat_c = feat_a

        new_lp = multicategorical_log_prob(logits, act_oh)
        ent = jnp.mean(multicategorical_entropy(logits))
        log_ratio = new_lp - mb.log_probs
        ratio = jnp.exp(log_ratio)
        approx_kl = jnp.mean((ratio - jnp.float32(1.0)) - log_ratio)
        clip_frac = jnp.mean((jnp.abs(ratio - jnp.float32(1.0)) > jnp.float32(cfg.clip_eps)).astype(jnp.float32))

        adv = mb.advantages
        if cfg.norm_adv:
            adv = (adv - adv_mean) / (adv_std + jnp.float32(cfg.adv_norm_eps))
        pg1 = ratio * adv
        pg2 = jnp.clip(ratio, jnp.float32(1.0 - cfg.clip_eps), jnp.float32(1.0 + cfg.clip_eps)) * adv
        pg_loss = -jnp.mean(jnp.minimum(pg1, pg2))

        # Value loss (mse | symlog_mse | hl_gauss)
        if cfg.value_loss_type == "hl_gauss":
            target_probs = hl_gauss_target_probs(symlog(mb.returns), hl_edges, hl_sigma)
            log_q = jax.nn.log_softmax(val_out.astype(jnp.float32), axis=-1)
            v_loss = -jnp.mean(jnp.sum(target_probs * log_q, axis=-1))
            v_pred_scalar = hl_gauss_logits_to_value(val_out, hl_centers)
        elif cfg.value_loss_type == "symlog_mse":
            v_pred = val_out[..., 0].astype(jnp.float32)
            v_old = symlog(mb.values)
            v_targ = symlog(mb.returns)
            if cfg.vf_clip_eps > 0.0:
                v_clip = v_old + jnp.clip(v_pred - v_old, -jnp.float32(cfg.vf_clip_eps), jnp.float32(cfg.vf_clip_eps))
                v_loss = jnp.float32(0.5) * jnp.mean(jnp.maximum(jnp.square(v_pred - v_targ), jnp.square(v_clip - v_targ)))
            else:
                v_loss = jnp.float32(0.5) * jnp.mean(jnp.square(v_pred - v_targ))
            v_pred_scalar = symexp(v_pred)
        else:
            v_pred = val_out[..., 0].astype(jnp.float32)
            v_old = mb.values
            v_targ = mb.returns
            if cfg.vf_clip_eps > 0.0:
                v_clip = v_old + jnp.clip(v_pred - v_old, -jnp.float32(cfg.vf_clip_eps), jnp.float32(cfg.vf_clip_eps))
                v_loss = jnp.float32(0.5) * jnp.mean(jnp.maximum(jnp.square(v_pred - v_targ), jnp.square(v_clip - v_targ)))
            else:
                v_loss = jnp.float32(0.5) * jnp.mean(jnp.square(v_pred - v_targ))
            v_pred_scalar = v_pred

        ret_var = jnp.var(mb.returns)
        explained_var = jnp.where(
            ret_var > jnp.float32(1e-6),
            jnp.float32(1.0) - jnp.var(mb.returns - v_pred_scalar) / (ret_var + jnp.float32(1e-6)),
            jnp.float32(0.0),
        )

        # Effective feature rank on a strided subsample (cheap, zero extra forward pass)
        srank_a = _effective_rank(jax.lax.stop_gradient(feat_a[:, ::8, :].reshape((-1, feat_a.shape[-1]))))
        srank_c = _effective_rank(jax.lax.stop_gradient(feat_c[:, ::8, :].reshape((-1, feat_c.shape[-1]))))

        total_loss = pg_loss + jnp.float32(cfg.vf_coef) * v_loss - jnp.float32(cfg.ent_coef) * ent
        metrics = {
            "total_loss": total_loss,
            "policy_loss": pg_loss,
            "value_loss": v_loss,
            "actor_entropy": ent,
            "approx_kl": approx_kl,
            "clip_frac": clip_frac,
            "explained_var": explained_var,
            "value_mean": jnp.mean(v_pred_scalar),
            "return_mean": jnp.mean(mb.returns),
            "rep_srank_actor": srank_a,
            "rep_srank_critic": srank_c,
        }
        return total_loss, metrics

    @jax.jit
    def run_ppo_update(e_p: Any, a_p: Any, c_p: Any, ose: Any, osa: Any, osc: Any, batch: PPOMetaBatch, upd_key: jax.Array):
        ep_keys = jax.random.split(upd_key, cfg.update_epochs)

        def _one_epoch(carry, ek):
            perm = jax.random.permutation(ek, cfg.num_envs)
            shuffled = jax.tree_util.tree_map(
                lambda x: jnp.take(x, perm, axis=0).reshape((cfg.num_minibatches, mb_envs) + x.shape[1:]),
                batch,
            )

            def _one_mb(c_in, mb):
                ep, ap, cp, oe, oa, oc = c_in
                adv_mean = jnp.mean(mb.advantages)
                adv_std = jnp.std(mb.advantages)
                if ga_steps == 1:
                    (_, m), (ge, ga, gc) = jax.value_and_grad(_mb_loss, argnums=(0, 1, 2), has_aux=True)(
                        ep, ap, cp, mb, adv_mean, adv_std
                    )
                else:
                    micro_mbs = jax.tree_util.tree_map(
                        lambda x: x.reshape((ga_steps, micro_envs) + x.shape[1:]), mb
                    )
                    zero_g = jax.tree_util.tree_map(jnp.zeros_like, (ep, ap, cp))

                    def _accum_step(g_acc, micro):
                        (_, m_i), g_i = jax.value_and_grad(_mb_loss, argnums=(0, 1, 2), has_aux=True)(
                            ep, ap, cp, micro, adv_mean, adv_std
                        )
                        g_new = jax.tree_util.tree_map(lambda a, b: a + b, g_acc, g_i)
                        return g_new, m_i

                    g_sum, m_all = jax.lax.scan(_accum_step, zero_g, micro_mbs)
                    inv_ga = jnp.float32(1.0 / float(ga_steps))
                    ge, ga, gc = jax.tree_util.tree_map(lambda x: x * inv_ga, g_sum)
                    m = jax.tree_util.tree_map(jnp.mean, m_all)
                ue, new_oe = opt_enc.update(ge, oe, ep)
                new_ep = optax.apply_updates(ep, ue)
                ua, new_oa = opt_actor.update(ga, oa, ap)
                new_ap = optax.apply_updates(ap, ua)
                if opt_critic is not None:
                    uc, new_oc = opt_critic.update(gc, oc, cp)
                    new_cp = optax.apply_updates(cp, uc)
                    c_gn = optax.global_norm(gc)
                else:
                    new_cp, new_oc, c_gn = cp, oc, jnp.float32(0.0)
                m = {
                    **m,
                    "enc_grad_norm": optax.global_norm(ge),
                    "actor_grad_norm": optax.global_norm(ga),
                    "critic_grad_norm": c_gn,
                }
                return (new_ep, new_ap, new_cp, new_oe, new_oa, new_oc), m

            return jax.lax.scan(_one_mb, carry, shuffled)

        final_carry, all_m = jax.lax.scan(_one_epoch, (e_p, a_p, c_p, ose, osa, osc), ep_keys)
        return final_carry, jax.tree_util.tree_map(jnp.mean, all_m)

    # -------------------------------------------------------------------------
    # 3. Apples-to-Apples Held-Out N=256 Meta-RL 6-Trial Evaluation
    # -------------------------------------------------------------------------
    @jax.jit
    def evaluate_meta_policy(e_p: Any, a_p: Any, eval_key: jax.Array):
        n_eval = int(cfg.eval_pool_size)
        ev_max_steps = lifetime_steps
        k_rst, k_loop = jax.random.split(eval_key)
        ws, raw_obs = eval_wrapper.reset_exact_tasks(eval_pool, jax.random.split(k_rst, n_eval))
        obs = pack_obs(raw_obs, include_trial_info=cfg.include_trial_info)
        cache = init_actor_rollout_cache(
            n_eval, num_layers=cfg.num_memory_layers, hidden_size=cfg.hidden_size,
            num_heads=cfg.memory_heads, num_kv_heads=n_kv_heads, max_len=ev_max_steps + 4, dtype=act_dtype,
        )
        seg_ids = jnp.ones((n_eval,), dtype=jnp.int32)

        def _ev_step(carry, step_in):
            ws_c, obs_c, prev_a, c_cache, trial_rets, trial_succ, ep_done_c = carry
            t_idx, s_key = step_in
            k_act, k_env = jax.random.split(s_key)
            obs_e1 = jax.tree_util.tree_map(lambda x: x[:, None], obs_c)
            ea = obs_enc.apply(e_p["actor"] if is_sep_all else e_p, obs_e1)
            prev_oh = action_indices_to_onehot(prev_a, dtype=act_dtype)[:, None, :]
            pos = jnp.full((n_eval,), t_idx, dtype=jnp.int32)
            logits, _, next_cache = actor_net.apply(
                a_p, ea, prev_oh, seg_ids, pos, c_cache, method=PPOTransformerHead.step_decode
            )
            act_idx, _ = multicategorical_act(logits, None if cfg.eval_deterministic else k_act, temperature=1.0)
            act_i8 = act_idx.astype(jnp.int8)
            active = ~ep_done_c
            tr_idx = jnp.clip(ws_c.env_state.trial_idx, 0, cfg.num_trials - 1)
            ev_b_idx = jnp.arange(n_eval, dtype=jnp.int32)

            next_ws, next_raw_obs, rewards, _, ev_infos = eval_wrapper.step_vec(
                ws_c, act_idx, jax.random.split(k_env, n_eval), task_pool=eval_pool
            )
            hit = active & (rewards > jnp.float32(0.0))
            r_add = jnp.where(active, rewards.astype(jnp.float32), jnp.float32(0.0))
            next_ep_done = ep_done_c | ev_infos["returned_episode"]

            trial_rets = trial_rets.at[ev_b_idx, tr_idx].add(r_add)
            trial_succ = trial_succ.at[ev_b_idx, tr_idx].set(trial_succ[ev_b_idx, tr_idx] | hit)
            next_obs = pack_obs(next_raw_obs, include_trial_info=cfg.include_trial_info)
            return (next_ws, next_obs, act_i8, next_cache, trial_rets, trial_succ, next_ep_done), None

        init_ev = (
            ws, obs, jnp.zeros((n_eval, 6), dtype=jnp.int8), cache,
            jnp.zeros((n_eval, cfg.num_trials), dtype=jnp.float32),
            jnp.zeros((n_eval, cfg.num_trials), dtype=jnp.bool_),
            jnp.zeros((n_eval,), dtype=jnp.bool_),
        )
        (_, _, _, _, tr_rets, tr_succ, _), _ = jax.lax.scan(
            _ev_step, init_ev, (jnp.arange(ev_max_steps, dtype=jnp.int32), jax.random.split(k_loop, ev_max_steps))
        )
        return tr_rets, tr_succ

    # Optional W&B logging
    wb_run = None
    if cfg.wandb_mode != "disabled":
        try:
            import wandb

            wb_run = wandb.init(
                project=cfg.wandb_project, entity=cfg.wandb_entity, group=cfg.wandb_group,
                name=run_name, mode=cfg.wandb_mode, config={**cfg.to_dict(), "num_params": num_params, "flops_per_token": flops_per_token},
                dir=str(out_dir),
            )
        except Exception as exc:
            print(f"[PPO^2] W&B init failed ({exc}); continuing without W&B.", flush=True)

    train_history: list[dict[str, float]] = []
    eval_history: list[dict[str, Any]] = []
    total_env_steps = 0
    total_grad_steps = 0
    t_post_compile: float | None = None
    steps_at_compile = 0
    best_lifetime_mean = 0.0
    nan_count = 0
    upd = 0
    next_refresh_step = int(cfg.pool_refresh_steps) if cfg.pool_refresh_steps > 0 else (1 << 60)
    next_save_step = int(cfg.save_every_steps) if cfg.save_every_steps > 0 else (1 << 60)
    refresh_ptr = 0

    try:
        while total_env_steps < cfg.total_timesteps:
            upd += 1
            rng, k_col, k_upd, k_ev, k_ref = jax.random.split(rng, 5)
            batch, col_m = collect_rollout(
                enc_params, actor_params, critic_params, train_pool, k_col
            )
            total_env_steps += steps_per_rollout
            (enc_params, actor_params, critic_params, os_e, os_a, os_c), upd_m = run_ppo_update(
                enc_params, actor_params, critic_params, os_e, os_a, os_c, batch, k_upd
            )
            total_grad_steps += int(cfg.update_epochs * cfg.num_minibatches)
            if t_post_compile is None:
                jax.block_until_ready(upd_m["total_loss"])
                t_post_compile = time.perf_counter()
                steps_at_compile = total_env_steps

            if total_env_steps >= next_refresh_step and cfg.pool_refresh_size > 0:
                n_ref = min(int(cfg.pool_refresh_size), int(cfg.train_pool_size))
                new_slice = generate_task_pool(k_ref, n_ref, split="train", cfg=env_cfg, **tier_kw)
                end_p = refresh_ptr + n_ref
                if end_p <= int(cfg.train_pool_size):
                    train_pool = jax.tree_util.tree_map(lambda p, s: p.at[refresh_ptr:end_p].set(s), train_pool, new_slice)
                else:
                    n1 = int(cfg.train_pool_size) - refresh_ptr
                    train_pool = jax.tree_util.tree_map(
                        lambda p, s: p.at[refresh_ptr:].set(s[:n1]).at[: n_ref - n1].set(s[n1:]), train_pool, new_slice
                    )
                refresh_ptr = (refresh_ptr + n_ref) % int(cfg.train_pool_size)
                next_refresh_step += int(cfg.pool_refresh_steps)

            if total_env_steps >= next_save_step:
                next_save_step += int(cfg.save_every_steps)
                (out_dir / "params_latest.msgpack").write_bytes(
                    to_bytes({"enc_params": jax.device_get(enc_params), "actor_params": jax.device_get(actor_params), "critic_params": jax.device_get(critic_params)})
                )

            now = time.perf_counter()
            elapsed = now - t_start
            train_wall_s = (now - t_post_compile) if t_post_compile is not None else 0.0
            steady_sps = (
                (total_env_steps - steps_at_compile) / max(train_wall_s, 1e-6)
                if (t_post_compile is not None and total_env_steps > steps_at_compile)
                else total_env_steps / max(elapsed, 1e-6)
            )
            wall_done = cfg.max_wall_seconds > 0.0 and t_post_compile is not None and train_wall_s >= cfg.max_wall_seconds
            is_last = (total_env_steps >= cfg.total_timesteps) or wall_done

            if not (math.isfinite(float(upd_m["policy_loss"])) and math.isfinite(float(upd_m["value_loss"]))):
                nan_count += 1

            do_log = (upd == 1) or (upd % cfg.log_interval_updates == 0) or is_last
            do_eval = (upd == 1) or (upd % cfg.eval_interval_updates == 0) or is_last

            cur_total_flops = float(total_env_steps) * float(cfg.update_epochs) * float(flops_per_token)
            u_life = max(float(col_m["unroll_lifetimes"]), 1.0)
            u_kfull = max(float(col_m["unroll_kfull_cnt"]), 1.0)
            tr_lm = float(col_m["unroll_ret_sum"]) / u_life
            tr_t1 = float(col_m["unroll_t1_sum"]) / u_kfull
            tr_tlast = float(col_m["unroll_tlast_sum"]) / u_kfull

            rec: dict[str, float] = {
                "update": float(upd),
                "global_step": float(total_env_steps),
                "grad_steps": float(total_grad_steps),
                "total_flops": cur_total_flops,
                "wall_s": float(elapsed),
                "train_wall_s": float(train_wall_s),
                "steady_sps": float(steady_sps),
                "train_lifetime_mean": tr_lm,
                "train_trial_gain": tr_tlast - tr_t1,
                **{k: float(v) for k, v in upd_m.items()},
            }
            if do_log:
                train_history.append(rec)

            ev_rec = None
            if do_eval:
                tr_rets_j, tr_succ_j = evaluate_meta_policy(enc_params, actor_params, k_ev)
                tr_rets = np.asarray(jax.device_get(tr_rets_j), dtype=np.float64)
                tr_succ = np.asarray(jax.device_get(tr_succ_j), dtype=np.float64)
                per_mean = tr_rets.mean(axis=0)
                per_ci95 = 1.96 * tr_rets.std(axis=0) / max(math.sqrt(tr_rets.shape[0]), 1.0)
                per_succ = tr_succ.mean(axis=0)
                life_mean = float(per_mean.sum())
                gain = float(per_mean[-1] - per_mean[0])
                best_lifetime_mean = max(best_lifetime_mean, life_mean)
                ev_rec = {
                    "global_step": int(total_env_steps),
                    "grad_steps": int(total_grad_steps),
                    "total_flops": cur_total_flops,
                    "cur_lr": float(lr_sched_fn(total_grad_steps)),
                    "wall_s": float(elapsed),
                    "train_wall_s": float(train_wall_s),
                    "n_eval": int(tr_rets.shape[0]),
                    "lifetime_mean": life_mean,
                    "per_trial_mean": [round(float(x), 4) for x in per_mean],
                    "per_trial_ci95": [round(float(x), 4) for x in per_ci95],
                    "per_trial_success_rate": [round(float(x), 4) for x in per_succ],
                    "trial_gain": gain,
                }
                eval_history.append(ev_rec)

            if do_log or do_eval:
                ev_str = ""
                if ev_rec is not None:
                    ev_str = (
                        f" | EVAL lm={ev_rec['lifetime_mean']:5.2f} "
                        f"T1={ev_rec['per_trial_mean'][0]:.2f}->T{cfg.num_trials}={ev_rec['per_trial_mean'][-1]:.2f} "
                        f"gain={ev_rec['trial_gain']:+.2f} succ={ev_rec['per_trial_success_rate'][0]*100:.0f}%->{ev_rec['per_trial_success_rate'][-1]*100:.0f}%"
                    )
                print(
                    f"[PPO^2] upd={upd:4d} t={train_wall_s:6.0f}s step={total_env_steps:11,d} | sps={steady_sps:7.0f} | "
                    f"pg={rec['policy_loss']:+.3f} vf={rec['value_loss']:.3f} ev={rec['explained_var']:+.2f} "
                    f"kl={rec['approx_kl']:.4f} ent={rec['actor_entropy']:.2f} srank={rec['rep_srank_actor']:.1f}{ev_str}",
                    flush=True,
                )
                if wb_run is not None:
                    wb_d = {f"train/{k}": v for k, v in rec.items() if k not in ("update", "global_step", "grad_steps", "wall_s", "train_wall_s", "steady_sps", "total_flops")}
                    wb_d.update({"perf/steady_sps": steady_sps, "perf/train_wall_s": train_wall_s, "perf/total_flops": cur_total_flops})
                    if ev_rec is not None:
                        wb_d.update({
                            "eval/lifetime_mean": ev_rec["lifetime_mean"],
                            "eval/trial_gain": ev_rec["trial_gain"],
                            "eval/t1_mean": ev_rec["per_trial_mean"][0],
                            "eval/tlast_mean": ev_rec["per_trial_mean"][-1],
                            "eval/t1_succ": ev_rec["per_trial_success_rate"][0],
                            "eval/tlast_succ": ev_rec["per_trial_success_rate"][-1],
                        })
                    wb_run.log(wb_d, step=total_env_steps)

            if wall_done:
                break
    finally:
        if wb_run is not None:
            wb_run.finish()

    (out_dir / "train_history.json").write_text(json.dumps(train_history, indent=2), encoding="utf-8")
    (out_dir / "eval_history.json").write_text(json.dumps(eval_history, indent=2), encoding="utf-8")
    (out_dir / "params.msgpack").write_bytes(
        to_bytes({"enc_params": jax.device_get(enc_params), "actor_params": jax.device_get(actor_params), "critic_params": jax.device_get(critic_params)})
    )

    # Save final per-task trial matrix (for performance profiles) + optional extended OOD K=13 eval
    rng, k_ev_fin, k_ev_ood = jax.random.split(rng, 3)
    fin_rets_j, fin_succ_j = evaluate_meta_policy(enc_params, actor_params, k_ev_fin)
    fin_rets_np = np.asarray(jax.device_get(fin_rets_j), dtype=np.float32)
    fin_succ_np = np.asarray(jax.device_get(fin_succ_j), dtype=np.float32)
    np.savez_compressed(out_dir / "eval_per_task_trials.npz", returns=fin_rets_np, success=fin_succ_np)

    extended_eval: dict[str, Any] = {}
    k_ood = int(cfg.eval_test_trials)
    if k_ood > int(cfg.num_trials):
        n_eval = int(cfg.eval_pool_size)
        ev_ood_steps = int(k_ood * cfg.trial_steps)
        eval_pool_ood = eval_pool.replace(num_trials=jnp.full_like(eval_pool.num_trials, k_ood))
        eval_wrapper_ood = _PPOMetaWrapper(
            eval_pool_ood, cfg=env_cfg, num_trials=k_ood, backend=cfg.backend,
            reset_rnn_on_trial=False, terminate_trial_on_deadend=term_de,
            early_terminate=cfg.early_terminate,
        )

        @jax.jit
        def _eval_ood_k(e_p: Any, a_p: Any, eval_key: jax.Array):
            k_rst, k_loop = jax.random.split(eval_key)
            ws, raw_obs = eval_wrapper_ood.reset_exact_tasks(eval_pool_ood, jax.random.split(k_rst, n_eval))
            obs = pack_obs(raw_obs, include_trial_info=cfg.include_trial_info)
            cache = init_actor_rollout_cache(
                n_eval, num_layers=cfg.num_memory_layers, hidden_size=cfg.hidden_size,
                num_heads=cfg.memory_heads, num_kv_heads=n_kv_heads, max_len=ev_ood_steps + 4, dtype=act_dtype,
            )
            seg_ids = jnp.ones((n_eval,), dtype=jnp.int32)

            def _step(carry, step_in):
                ws_c, obs_c, prev_a, c_cache, trial_rets, trial_succ, ep_done_c = carry
                t_idx, s_key = step_in
                k_act, k_env = jax.random.split(s_key)
                obs_e1 = jax.tree_util.tree_map(lambda x: x[:, None], obs_c)
                ea = obs_enc.apply(e_p["actor"] if is_sep_all else e_p, obs_e1)
                prev_oh = action_indices_to_onehot(prev_a, dtype=act_dtype)[:, None, :]
                pos = jnp.full((n_eval,), t_idx, dtype=jnp.int32)
                logits, _, next_cache = actor_net.apply(
                    a_p, ea, prev_oh, seg_ids, pos, c_cache, method=PPOTransformerHead.step_decode
                )
                act_idx, _ = multicategorical_act(logits, None if cfg.eval_deterministic else k_act, temperature=1.0)
                act_i8 = act_idx.astype(jnp.int8)
                active = ~ep_done_c
                tr_idx = jnp.clip(ws_c.env_state.trial_idx, 0, k_ood - 1)
                ev_b_idx = jnp.arange(n_eval, dtype=jnp.int32)
                next_ws, next_raw_obs, rewards, _, ev_infos = eval_wrapper_ood.step_vec(
                    ws_c, act_idx, jax.random.split(k_env, n_eval), task_pool=eval_pool_ood
                )
                hit = active & (rewards > jnp.float32(0.0))
                r_add = jnp.where(active, rewards.astype(jnp.float32), jnp.float32(0.0))
                next_ep_done = ep_done_c | ev_infos["returned_episode"]
                trial_rets = trial_rets.at[ev_b_idx, tr_idx].add(r_add)
                trial_succ = trial_succ.at[ev_b_idx, tr_idx].set(trial_succ[ev_b_idx, tr_idx] | hit)
                next_obs = pack_obs(next_raw_obs, include_trial_info=cfg.include_trial_info)
                return (next_ws, next_obs, act_i8, next_cache, trial_rets, trial_succ, next_ep_done), None

            init_c = (
                ws, obs, jnp.zeros((n_eval, 6), dtype=jnp.int8), cache,
                jnp.zeros((n_eval, k_ood), dtype=jnp.float32),
                jnp.zeros((n_eval, k_ood), dtype=jnp.bool_),
                jnp.zeros((n_eval,), dtype=jnp.bool_),
            )
            (_, _, _, _, tr_r, tr_s, _), _ = jax.lax.scan(
                _step, init_c, (jnp.arange(ev_ood_steps, dtype=jnp.int32), jax.random.split(k_loop, ev_ood_steps))
            )
            return tr_r, tr_s

        ood_r_j, ood_s_j = _eval_ood_k(enc_params, actor_params, k_ev_ood)
        ood_r = np.asarray(jax.device_get(ood_r_j), dtype=np.float32)
        ood_s = np.asarray(jax.device_get(ood_s_j), dtype=np.float32)
        np.savez_compressed(out_dir / f"eval_ood_k{k_ood}.npz", returns=ood_r, success=ood_s)
        extended_eval = {
            "k_test": k_ood,
            "n_eval": int(ood_r.shape[0]),
            "per_trial_mean": [round(float(x), 4) for x in ood_r.mean(axis=0)],
            "per_trial_success_rate": [round(float(x), 4) for x in ood_s.mean(axis=0)],
        }

    summary = {
        "run_name": run_name,
        "tier": cfg.tier,
        "size": cfg.size,
        "arch_mode": cfg.arch_mode,
        "memory_type": cfg.memory_type,
        "gate_type": cfg.gate_type,
        "ffn_type": cfg.ffn_type,
        "pos_emb": cfg.pos_emb,
        "norm_pos": cfg.norm_pos,
        "use_rmsnorm": cfg.use_rmsnorm,
        "use_bias": cfg.use_bias,
        "depth_scale_residual": cfg.depth_scale_residual,
        "value_loss_type": cfg.value_loss_type,
        "num_params": num_params,
        "num_params_inference": int((n_enc // 2 if is_sep_all else n_enc) + n_act),
        "flops_per_token": flops_per_token,
        "total_flops": float(total_env_steps) * float(cfg.update_epochs) * float(flops_per_token),
        "env_steps": int(total_env_steps),
        "grad_steps": int(total_grad_steps),
        "elapsed_s": float(time.perf_counter() - t_start),
        "train_wall_s": float((time.perf_counter() - t_post_compile) if t_post_compile is not None else 0.0),
        "nan_count": int(nan_count),
        "best_lifetime_mean": float(best_lifetime_mean),
        "final_eval": eval_history[-1] if eval_history else {},
        "extended_eval": extended_eval,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[PPO^2] DONE {run_name}: steps={total_env_steps:,} best_lm={best_lifetime_mean:.2f} nans={nan_count}", flush=True)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Transformer Meta-PPO baseline for JaxLand")
    p.add_argument("--tier", type=str, default="XLand-Hard")
    p.add_argument("--size", type=str, default="5m", choices=tuple(SIZE_PRESETS.keys()))
    p.add_argument("--memory-kv-heads", type=int, default=-4, help="KV heads for GQA (-4=auto 4:1 GQA, 0=MHA, >0=explicit)")
    p.add_argument("--num-trials", type=int, default=6)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--num-steps", type=int, default=600)
    p.add_argument("--num-minibatches", type=int, default=16)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--update-epochs", type=int, default=2)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--gae-lambda", type=float, default=0.85)
    p.add_argument("--clip-eps", type=float, default=0.20)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.002)
    p.add_argument("--total-timesteps", type=int, default=2_000_000_000)
    p.add_argument("--lr", type=float, default=-1.0)
    p.add_argument("--base-lr", type=float, default=3.0e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-interval-updates", type=int, default=40)
    p.add_argument("--log-interval-updates", type=int, default=10)
    p.add_argument("--save-every-steps", type=int, default=0)
    p.add_argument("--output-dir", type=str, default="outputs/ppo_meta")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--init-from", type=str, default=None)
    p.add_argument("--wandb-mode", type=str, default="disabled", choices=("online", "offline", "disabled"))
    p.add_argument("--wandb-project", type=str, default="jaxland")
    return p


def main(argv: list[str] | None = None) -> int:
    ns = _build_parser().parse_args(argv)
    canonical_tier = resolve_tier_name(ns.tier)
    cfg = PPOMetaConfig(
        tier=canonical_tier,
        size=ns.size,
        memory_kv_heads=ns.memory_kv_heads,
        num_trials=ns.num_trials,
        num_trials_min=1,
        num_trials_max=ns.num_trials,
        trial_steps=int(TIER_PRESETS[canonical_tier]["trial_steps"]),
        arch_mode="separate_trunks",
        memory_type="transformer",
        gate_type="residual",
        ffn_type="swiglu",
        pos_emb="rope",
        norm_pos="pre",
        use_rmsnorm=True,
        use_bias=False,
        depth_scale_residual="completep",
        value_loss_type="mse",
        lr_schedule="wsd",
        num_envs=ns.num_envs,
        num_steps=ns.num_steps,
        num_minibatches=ns.num_minibatches,
        grad_accum_steps=ns.grad_accum_steps,
        update_epochs=ns.update_epochs,
        gamma=ns.gamma,
        gae_lambda=ns.gae_lambda,
        clip_eps=ns.clip_eps,
        vf_coef=ns.vf_coef,
        ent_coef=ns.ent_coef,
        total_timesteps=ns.total_timesteps,
        lr=ns.lr,
        base_lr=ns.base_lr,
        seed=ns.seed,
        eval_interval_updates=ns.eval_interval_updates,
        log_interval_updates=ns.log_interval_updates,
        save_every_steps=ns.save_every_steps,
        output_dir=ns.output_dir,
        run_name=ns.run_name,
        init_from=ns.init_from,
        wandb_mode=ns.wandb_mode,
        wandb_project=ns.wandb_project,
    )
    run_ppo_meta_training(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
