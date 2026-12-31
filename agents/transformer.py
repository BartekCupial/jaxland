"""Shared Transformer, observation encoder, MultiCategorical, and Meta-RL utilities for PPO."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

from flax import linen as nn
from flax.linen.initializers import constant, normal, orthogonal
import jax
import jax.numpy as jnp
import numpy as np
import optax

from agents.meta_rl import MetaRLXLandWrapper, MetaWrapperState
from agents.networks import (
    _GatedResidual,
    _ImpalaVisualEncoder,
    _RMSNorm,
    _RuleSetEncoder,
    _RuleTransformerEncoder,
    _SimBaResidualBlock,
    _SimBaVisualEncoder,
    _VisualEncoder,
    _apply_rope,
    _norm,
)
from xland_jax.config import ACTION_DIMS
from xland_jax.types import (
    NUM_COLOR_TOKENS,
    NUM_PRED_TOKENS,
    NUM_SHAPE_TOKENS,
    Observation,
)

ACTION_DIMS_TUPLE: tuple[int, ...] = tuple(int(d) for d in ACTION_DIMS)
ACTION_VEC_DIM: int = sum(ACTION_DIMS_TUPLE)  # 3 + 3 + 5 + 3 + 2 + 3 = 19
NUM_ACTION_HEADS: int = len(ACTION_DIMS_TUPLE)  # 6
MAX_UNIFORM_ENTROPY: float = float(sum(math.log(d) for d in ACTION_DIMS_TUPLE))

SIZE_PRESETS: dict[str, dict[str, int]] = {
    "1m":   {"hidden_size": 128,  "cnn_features": 64,  "num_memory_layers": 1, "memory_heads": 2,  "memory_ffn_mult": 4},
    "2.5m": {"hidden_size": 192,  "cnn_features": 96,  "num_memory_layers": 2, "memory_heads": 3,  "memory_ffn_mult": 4},
    "5m":   {"hidden_size": 256,  "cnn_features": 128, "num_memory_layers": 3, "memory_heads": 4,  "memory_ffn_mult": 4},
    "11m":  {"hidden_size": 384,  "cnn_features": 128, "num_memory_layers": 3, "memory_heads": 6,  "memory_ffn_mult": 4},
    "25m":  {"hidden_size": 512,  "cnn_features": 128, "num_memory_layers": 4, "memory_heads": 8,  "memory_ffn_mult": 4},
    "50m":  {"hidden_size": 768,  "cnn_features": 256, "num_memory_layers": 6, "memory_heads": 12, "memory_ffn_mult": 4},
    "100m": {"hidden_size": 1024, "cnn_features": 256, "num_memory_layers": 8, "memory_heads": 16, "memory_ffn_mult": 4},
}


# =============================================================================
# Compact Observation PyTree
# =============================================================================
@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class CompactObs:
    """Compact observation container storing RGB, proprio, goal0, and production rules."""

    rgb: jax.Array               # (..., 72, 96, 3) uint8
    proprio: jax.Array           # (..., 16 or 22) float16/float32
    goal0: jax.Array             # (..., 6) int8
    production_rules: jax.Array  # (..., 16, 26) int8


def pack_obs(
    obs: Observation,
    proprio_dtype: Any = jnp.float16,
    *,
    include_trial_info: bool = False,
) -> CompactObs:
    """Pack a full ``Observation`` into a compact ``CompactObs``."""
    is_holding = obs.is_holding.astype(jnp.float32)[..., None]
    hand_dist = obs.hand_distance.astype(jnp.float32)[..., None]
    hand_force = obs.hand_force.astype(jnp.float32)[..., None]
    last_action = obs.last_action.astype(jnp.float32)  # (..., 10)
    reward = obs.reward.astype(jnp.float32)[..., None]
    time_left = obs.time_left_in_current_trial.astype(jnp.float32)[..., None]
    dur_last = obs.duration_of_last_trial.astype(jnp.float32)[..., None]
    parts = [is_holding, hand_dist, hand_force, last_action, reward, time_left, dur_last]
    if include_trial_info:
        trials_rem = obs.trials_remaining.astype(jnp.float32)  # (..., 5)
        time_until_last = (
            obs.time_until_last_trial.astype(jnp.float32) / jnp.float32(120.0)
        )[..., None]
        parts.extend([trials_rem, time_until_last])
    proprio = jnp.concatenate(parts, axis=-1).astype(proprio_dtype)
    return CompactObs(
        rgb=obs.rgb.astype(jnp.uint8),
        proprio=proprio,
        goal0=obs.goal_atoms[..., 0, :].astype(jnp.int8),
        production_rules=obs.production_rules.astype(jnp.int8),
    )


# =============================================================================
# 6-Head MultiCategorical Action Helpers
# =============================================================================
def action_indices_to_onehot(
    action_indices: jax.Array, dtype: Any = jnp.float32
) -> jax.Array:
    """Convert ``(..., 6)`` discrete action indices to ``(..., 19)`` concatenated one-hot."""
    parts = [
        jax.nn.one_hot(
            jnp.clip(action_indices[..., h].astype(jnp.int32), 0, dim - 1),
            dim,
            dtype=dtype,
        )
        for h, dim in enumerate(ACTION_DIMS_TUPLE)
    ]
    return jnp.concatenate(parts, axis=-1)


def _split_action_logits(logits: jax.Array) -> list[jax.Array]:
    splits: list[jax.Array] = []
    offset = 0
    for dim in ACTION_DIMS_TUPLE:
        splits.append(logits[..., offset : offset + dim])
        offset += dim
    return splits


def multicategorical_entropy(logits: jax.Array) -> jax.Array:
    """Closed-form summed categorical entropy across the 6 discrete heads (float32)."""
    logits32 = logits.astype(jnp.float32)
    ent = jnp.zeros(logits.shape[:-1], dtype=jnp.float32)
    for h_logits in _split_action_logits(logits32):
        log_p = jax.nn.log_softmax(h_logits, axis=-1)
        p = jnp.exp(log_p)
        ent = ent - jnp.sum(p * log_p, axis=-1)
    return ent


def multicategorical_log_prob(logits: jax.Array, actions_oh: jax.Array) -> jax.Array:
    """Exact summed log-probability of 19-d multi-one-hot actions under 6-head logits (float32)."""
    logits32 = logits.astype(jnp.float32)
    oh32 = actions_oh.astype(jnp.float32)
    lp = jnp.zeros(logits.shape[:-1], dtype=jnp.float32)
    offset = 0
    for dim in ACTION_DIMS_TUPLE:
        h_log_p = jax.nn.log_softmax(logits32[..., offset : offset + dim], axis=-1)
        h_oh = oh32[..., offset : offset + dim]
        lp = lp + jnp.sum(h_oh * h_log_p, axis=-1)
        offset += dim
    return lp


def multicategorical_act(
    logits: jax.Array,
    key: jax.Array | None,
    *,
    temperature: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    """Sample env action indices ``(..., 6) int32`` and ``(..., 19)`` one-hot."""
    logits32 = logits.astype(jnp.float32)
    if key is not None and temperature != 1.0:
        logits32 = logits32 / float(temperature)
    head_logits = _split_action_logits(logits32)
    keys = (
        [None] * NUM_ACTION_HEADS
        if key is None
        else list(jax.random.split(key, NUM_ACTION_HEADS))
    )
    idxs: list[jax.Array] = []
    ohs: list[jax.Array] = []
    for h_logits, h_key, dim in zip(head_logits, keys, ACTION_DIMS_TUPLE):
        idx = (
            jnp.argmax(h_logits, axis=-1)
            if h_key is None
            else jax.random.categorical(h_key, h_logits, axis=-1)
        ).astype(jnp.int32)
        idxs.append(idx)
        ohs.append(jax.nn.one_hot(idx, dim, dtype=logits.dtype))
    return jnp.stack(idxs, axis=-1), jnp.concatenate(ohs, axis=-1)


# =============================================================================
# Optional Pure-GEMM Vision Stems
# =============================================================================
class _PatchifyVisualEncoder(nn.Module):
    """Pure-GEMM Patchify + Spatial-Channel MLP-Mixer vision encoder."""

    patch_size: int = 12
    output_dim: int = 128
    num_readout_queries: int = 4
    dtype: Any = jnp.float32
    use_rmsnorm: bool = True
    use_bias: bool = False

    def _norm(self, x: jax.Array, name: str) -> jax.Array:
        if self.use_rmsnorm:
            return _RMSNorm(dtype=self.dtype, name=name)(x)
        return nn.LayerNorm(dtype=jnp.float32, param_dtype=jnp.float32, name=name)(
            x.astype(jnp.float32)
        ).astype(self.dtype)

    @nn.compact
    def __call__(self, rgb: jax.Array) -> jax.Array:
        b_dim, t_dim, h_dim, w_dim, c_dim = rgb.shape
        p = self.patch_size
        assert h_dim % p == 0 and w_dim % p == 0, f"RGB {(h_dim, w_dim)} not divisible by patch_size={p}"
        gh, gw = h_dim // p, w_dim // p
        n_patches = gh * gw
        n_frames = b_dim * t_dim
        dt = self.dtype
        d = int(self.output_dim)

        x = rgb.astype(dt) * jnp.asarray(1.0 / 255.0, dtype=dt)
        x = x.reshape((n_frames, gh, p, gw, p, c_dim))
        x = jnp.transpose(x, (0, 1, 3, 2, 4, 5)).reshape((n_frames, n_patches, p * p * c_dim))

        x = nn.Dense(
            d, use_bias=self.use_bias, dtype=dt, param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)), bias_init=constant(0.0), name="patch_proj",
        )(x)
        pos = self.param("pos_emb", normal(0.02), (1, n_patches, d), jnp.float32).astype(dt)
        x = x + pos

        h = self._norm(x, "tok_ln")
        h_t = jnp.swapaxes(h, -1, -2)
        h_t = nn.Dense(
            n_patches * 2, use_bias=self.use_bias, dtype=dt, param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)), bias_init=constant(0.0), name="tok_fc1",
        )(h_t)
        h_t = jax.nn.gelu(h_t)
        h_t = nn.Dense(
            n_patches, use_bias=self.use_bias, dtype=dt, param_dtype=jnp.float32,
            kernel_init=orthogonal(0.5), bias_init=constant(0.0), name="tok_fc2",
        )(h_t)
        x = x + jnp.swapaxes(h_t, -1, -2)

        x = _SimBaResidualBlock(
            features=d, expansion=2, dtype=dt, use_rmsnorm=self.use_rmsnorm,
            use_bias=self.use_bias, name="chan_block",
        )(x)
        x = self._norm(x, "out_ln")

        q_w = self.param(
            "spatial_readout_w", normal(1.0 / np.sqrt(n_patches)),
            (n_patches, self.num_readout_queries), jnp.float32,
        ).astype(dt)
        pooled = jnp.einsum("npd,pq->nqd", x, q_w).reshape((n_frames, self.num_readout_queries * d))
        out = nn.Dense(
            d, use_bias=self.use_bias, dtype=dt, param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)), bias_init=constant(0.0), name="out_proj",
        )(pooled)
        out = self._norm(out, "final_ln")
        return out.reshape((b_dim, t_dim, d))


class _ViTVisualEncoder(nn.Module):
    """Patchify stem + Pre-LN FlashAttention Mini-ViT."""

    patch_size: int = 12
    output_dim: int = 128
    num_layers: int = 2
    num_heads: int = 4
    ffn_mult: int = 2
    dtype: Any = jnp.float32
    use_rmsnorm: bool = True
    use_bias: bool = False

    def _norm(self, x: jax.Array, name: str) -> jax.Array:
        if self.use_rmsnorm:
            return _RMSNorm(dtype=self.dtype, name=name)(x)
        return nn.LayerNorm(dtype=jnp.float32, param_dtype=jnp.float32, name=name)(
            x.astype(jnp.float32)
        ).astype(self.dtype)

    @nn.compact
    def __call__(self, rgb: jax.Array) -> jax.Array:
        b_dim, t_dim, h_dim, w_dim, c_dim = rgb.shape
        p = self.patch_size
        assert h_dim % p == 0 and w_dim % p == 0, f"RGB {(h_dim, w_dim)} not divisible by patch_size={p}"
        gh, gw = h_dim // p, w_dim // p
        n_patches = gh * gw
        n_frames = b_dim * t_dim
        dt = self.dtype
        d = int(self.output_dim)
        n_heads = self.num_heads if (d % self.num_heads == 0 and (d // self.num_heads) >= 32) else max(1, d // 32)
        head_dim = d // n_heads

        x = rgb.astype(dt) * jnp.asarray(1.0 / 255.0, dtype=dt)
        x = x.reshape((n_frames, gh, p, gw, p, c_dim))
        x = jnp.transpose(x, (0, 1, 3, 2, 4, 5)).reshape((n_frames, n_patches, p * p * c_dim))

        x = nn.Dense(
            d, use_bias=self.use_bias, dtype=dt, param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)), bias_init=constant(0.0), name="patch_proj",
        )(x)
        pos = self.param("pos_emb", normal(0.02), (1, n_patches, d), jnp.float32).astype(dt)
        x = x + pos

        for i in range(self.num_layers):
            h = self._norm(x, f"blk{i}_ln1")
            qkv = nn.Dense(
                3 * d, use_bias=self.use_bias, dtype=dt, param_dtype=jnp.float32,
                kernel_init=orthogonal(1.0), bias_init=constant(0.0), name=f"blk{i}_qkv",
            )(h).reshape((n_frames, n_patches, 3, n_heads, head_dim))
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            attn = jax.nn.dot_product_attention(q, k, v, is_causal=False)
            attn = attn.reshape((n_frames, n_patches, d))
            attn = nn.Dense(
                d, use_bias=self.use_bias, dtype=dt, param_dtype=jnp.float32,
                kernel_init=orthogonal(0.5), bias_init=constant(0.0), name=f"blk{i}_out",
            )(attn)
            x = x + attn

            h2 = self._norm(x, f"blk{i}_ln2")
            ff = nn.Dense(
                d * self.ffn_mult, use_bias=self.use_bias, dtype=dt, param_dtype=jnp.float32,
                kernel_init=orthogonal(np.sqrt(2.0)), bias_init=constant(0.0), name=f"blk{i}_fc1",
            )(h2)
            ff = jax.nn.gelu(ff)
            ff = nn.Dense(
                d, use_bias=self.use_bias, dtype=dt, param_dtype=jnp.float32,
                kernel_init=orthogonal(0.5), bias_init=constant(0.0), name=f"blk{i}_fc2",
            )(ff)
            x = x + ff

        out = self._norm(jnp.mean(x, axis=1), "out_ln")
        return out.reshape((b_dim, t_dim, d))


# =============================================================================
# Multimodal XLand Observation Encoder
# =============================================================================
class XLandObsEncoder(nn.Module):
    """Encodes ``CompactObs`` (RGB, Goal, Rules, Proprio, RelT, Reward) -> ``(B, T, D)``."""

    hidden_size: int = 128
    cnn_features: int = 64
    prop_features: int = 64
    visual_encoder: str = "simba_cnn_v2"
    rule_encoder: str = "attn"
    use_simba: bool = True
    simba_expansion: int = 2
    use_rmsnorm: bool = True
    use_bias: bool = False
    use_relative_time: bool = True
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(
        self,
        obs: CompactObs,
        *,
        static_rules: bool = False,
        segment_ids: jax.Array | None = None,
        max_rule_segments: int = 8,
        precomputed_rules_emb: jax.Array | None = None,
        return_rules_emb: bool = False,
    ) -> jax.Array | tuple[jax.Array, jax.Array]:
        dt = self.dtype
        if self.visual_encoder == "simba_cnn_v2":
            vis_emb = _SimBaVisualEncoder(
                channels=32,
                num_blocks=2,
                stem_pool=True,
                output_dim=self.cnn_features,
                dtype=dt,
                pad_rgb_to_4=(dt == jnp.bfloat16),
                use_simba=self.use_simba,
                use_rmsnorm=self.use_rmsnorm,
                use_bias=self.use_bias,
                name="vis_enc",
            )(obs.rgb)
        elif self.visual_encoder == "simba_cnn":
            vis_emb = _SimBaVisualEncoder(
                output_dim=self.cnn_features,
                dtype=dt,
                pad_rgb_to_4=(dt == jnp.bfloat16),
                use_simba=self.use_simba,
                use_rmsnorm=self.use_rmsnorm,
                use_bias=self.use_bias,
                name="vis_enc",
            )(obs.rgb)
        elif self.visual_encoder == "patchify_12":
            vis_emb = _PatchifyVisualEncoder(
                patch_size=12,
                output_dim=self.cnn_features,
                dtype=dt,
                use_rmsnorm=self.use_rmsnorm,
                use_bias=self.use_bias,
                name="vis_enc",
            )(obs.rgb)
        elif self.visual_encoder == "patchify_8":
            vis_emb = _PatchifyVisualEncoder(
                patch_size=8,
                output_dim=self.cnn_features,
                dtype=dt,
                use_rmsnorm=self.use_rmsnorm,
                use_bias=self.use_bias,
                name="vis_enc",
            )(obs.rgb)
        elif self.visual_encoder == "vit_12":
            vis_emb = _ViTVisualEncoder(
                patch_size=12,
                output_dim=self.cnn_features,
                num_layers=2,
                dtype=dt,
                use_rmsnorm=self.use_rmsnorm,
                use_bias=self.use_bias,
                name="vis_enc",
            )(obs.rgb)
        elif self.visual_encoder == "vit_8":
            vis_emb = _ViTVisualEncoder(
                patch_size=8,
                output_dim=self.cnn_features,
                num_layers=2,
                dtype=dt,
                use_rmsnorm=self.use_rmsnorm,
                use_bias=self.use_bias,
                name="vis_enc",
            )(obs.rgb)
        elif self.visual_encoder == "impala":
            vis_emb = _ImpalaVisualEncoder(
                output_dim=self.cnn_features,
                dtype=dt,
                pad_rgb_to_4=(dt == jnp.bfloat16),
                use_simba=self.use_simba,
                name="vis_enc",
            )(obs.rgb)
        else:
            vis_emb = _VisualEncoder(
                output_dim=self.cnn_features,
                dtype=dt,
                pad_rgb_to_4=(dt == jnp.bfloat16),
                use_simba=self.use_simba,
                name="vis_enc",
            )(obs.rgb)

        p32 = obs.proprio.astype(jnp.float32)
        is_holding = p32[..., 0:1].astype(dt)
        hand_dist = p32[..., 1:2].astype(dt)
        hand_force = p32[..., 2:3].astype(dt)
        last_action = p32[..., 3:13].astype(dt)
        reward = p32[..., 13:14].astype(dt)
        time_left = p32[..., 14:15]
        dur_last = p32[..., 15:16]

        if self.use_relative_time:
            dur = jnp.maximum(dur_last, jnp.float32(1.0))
            time_frac = jnp.clip(time_left / dur, 0.0, 1.0).astype(dt)
            is_trial_start = (time_left >= dur_last - 1e-3).astype(dt)
            trial_dur_norm = jnp.clip(dur_last / jnp.float32(40.0), 0.0, 1.5).astype(dt)
            time_parts = [time_frac, is_trial_start, trial_dur_norm]
        else:
            time_parts = [(time_left / jnp.float32(30.0)).astype(dt)]

        goal0 = obs.goal0.astype(jnp.int32)
        goal_neg = goal0[..., 0:1].astype(dt)
        goal_pred = jax.nn.one_hot(
            jnp.clip(goal0[..., 1], 0, NUM_PRED_TOKENS - 1), NUM_PRED_TOKENS, dtype=dt
        )
        goal_s1 = jax.nn.one_hot(
            jnp.clip(goal0[..., 2], 0, NUM_SHAPE_TOKENS - 1), NUM_SHAPE_TOKENS, dtype=dt
        )
        goal_c1 = jax.nn.one_hot(
            jnp.clip(goal0[..., 3], 0, NUM_COLOR_TOKENS - 1), NUM_COLOR_TOKENS, dtype=dt
        )
        goal_s2 = jax.nn.one_hot(
            jnp.clip(goal0[..., 4], 0, NUM_SHAPE_TOKENS - 1), NUM_SHAPE_TOKENS, dtype=dt
        )
        goal_c2 = jax.nn.one_hot(
            jnp.clip(goal0[..., 5], 0, NUM_COLOR_TOKENS - 1), NUM_COLOR_TOKENS, dtype=dt
        )

        if self.rule_encoder == "attn":
            if precomputed_rules_emb is not None and not self.is_initializing():
                rules_emb = precomputed_rules_emb
            else:
                rule_enc = _RuleTransformerEncoder(
                    output_dim=256,
                    dtype=dt,
                    use_rmsnorm=self.use_rmsnorm,
                    use_bias=self.use_bias,
                    name="rule_enc",
                )
                b_dim, t_dim = goal0.shape[0], goal0.shape[1]
                if static_rules:
                    r0 = rule_enc(goal0[0:1, 0:1], obs.production_rules[0:1, 0:1])
                    rules_emb = jnp.broadcast_to(r0, (b_dim, t_dim, r0.shape[-1]))
                elif segment_ids is not None and t_dim > 1:
                    k_seg = min(int(max_rule_segments), t_dim)
                    is_start = jnp.concatenate(
                        [
                            jnp.ones((b_dim, 1), dtype=jnp.bool_),
                            segment_ids[:, 1:] != segment_ids[:, :-1],
                        ],
                        axis=1,
                    )
                    seg_idx = jnp.cumsum(is_start.astype(jnp.int32), axis=1) - jnp.int32(1)
                    slot_ids = jnp.arange(k_seg, dtype=jnp.int32)[None, :, None]
                    rep_t = jnp.argmax(seg_idx[:, None, :] == slot_ids, axis=-1)
                    b_idx = jnp.arange(b_dim, dtype=jnp.int32)[:, None]
                    g_rep = goal0[b_idx, rep_t]
                    r_rep = obs.production_rules[b_idx, rep_t]
                    re_rep = rule_enc(g_rep, r_rep)
                    rules_emb = re_rep[b_idx, jnp.minimum(seg_idx, jnp.int32(k_seg - 1))]
                else:
                    rules_emb = rule_enc(goal0, obs.production_rules)
            prop_parts = [
                is_holding, hand_dist, hand_force, last_action, reward,
                *time_parts,
                goal_neg, goal_pred, goal_s1, goal_c1, goal_s2, goal_c2,
            ]
        else:
            rules_emb = _RuleSetEncoder(output_dim=32, dtype=dt, name="rule_enc")(
                obs.production_rules
            )
            prop_parts = [
                is_holding, hand_dist, hand_force, last_action, reward,
                *time_parts,
                goal_neg, goal_pred, goal_s1, goal_c1, goal_s2, goal_c2,
                rules_emb,
            ]

        if p32.shape[-1] > 16:
            prop_parts.append(p32[..., 16:].astype(dt))

        prop_in = jnp.concatenate(prop_parts, axis=-1)
        prop_emb = nn.Dense(
            self.prop_features,
            use_bias=self.use_bias,
            dtype=dt,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)),
            bias_init=constant(0.0),
            name="prop_proj",
        )(prop_in)
        prop_emb = (
            _norm(prop_emb, dtype=dt, use_rmsnorm=self.use_rmsnorm, name="prop_ln")
            if self.use_simba
            else nn.relu(prop_emb)
        )

        fused = (
            jnp.concatenate([vis_emb, rules_emb, prop_emb], axis=-1)
            if self.rule_encoder == "attn"
            else jnp.concatenate([vis_emb, prop_emb], axis=-1)
        )
        emb = nn.Dense(
            self.hidden_size,
            use_bias=self.use_bias,
            dtype=dt,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)),
            bias_init=constant(0.0),
            name="fuse_proj",
        )(fused)
        if self.use_simba:
            emb = _SimBaResidualBlock(
                features=self.hidden_size,
                expansion=self.simba_expansion,
                dtype=dt,
                use_rmsnorm=self.use_rmsnorm,
                use_bias=self.use_bias,
                name="simba_fuse",
            )(emb)
            emb = _norm(emb, dtype=dt, use_rmsnorm=self.use_rmsnorm, name="fuse_ln")
        else:
            emb = nn.relu(emb)
        if return_rules_emb:
            return emb, rules_emb
        return emb


# =============================================================================
# Causal Transformer Block & Ring-Buffer Rollout KV Cache
# =============================================================================
@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ActorRolloutCache:
    """O(1) ring-buffer KV-cache (or GRU carry) for online rollout."""

    k_cache: jax.Array      # (L, B, M, H, Dh)
    v_cache: jax.Array      # (L, B, M, H, Dh)
    seg_cache: jax.Array    # (B, M) int32
    pos_cache: jax.Array    # (B, M) int32
    valid_cache: jax.Array  # (B, M) bool
    write_ptr: jax.Array    # () int32
    rnn_h: jax.Array        # (L, B, D) float32


def init_actor_rollout_cache(
    batch_size: int,
    *,
    num_layers: int,
    hidden_size: int,
    num_heads: int,
    num_kv_heads: int = 0,
    max_len: int,
    dtype: Any = jnp.float32,
    memory_type: str = "transformer",
) -> ActorRolloutCache:
    head_dim = hidden_size // num_heads
    n_kv = int(num_kv_heads) if (0 < int(num_kv_heads) < int(num_heads)) else int(num_heads)
    if memory_type != "transformer":
        return ActorRolloutCache(
            k_cache=jnp.zeros((1, 1, 1, 1, 1), dtype=dtype),
            v_cache=jnp.zeros((1, 1, 1, 1, 1), dtype=dtype),
            seg_cache=jnp.full((1, 1), -1, dtype=jnp.int32),
            pos_cache=jnp.zeros((1, 1), dtype=jnp.int32),
            valid_cache=jnp.zeros((1, 1), dtype=jnp.bool_),
            write_ptr=jnp.int32(0),
            rnn_h=jnp.zeros((num_layers, batch_size, hidden_size), dtype=jnp.float32),
        )
    return ActorRolloutCache(
        k_cache=jnp.zeros((num_layers, batch_size, max_len, n_kv, head_dim), dtype=dtype),
        v_cache=jnp.zeros((num_layers, batch_size, max_len, n_kv, head_dim), dtype=dtype),
        seg_cache=jnp.full((batch_size, max_len), -1, dtype=jnp.int32),
        pos_cache=jnp.zeros((batch_size, max_len), dtype=jnp.int32),
        valid_cache=jnp.zeros((batch_size, max_len), dtype=jnp.bool_),
        write_ptr=jnp.int32(0),
        rnn_h=jnp.zeros((num_layers, batch_size, hidden_size), dtype=jnp.float32),
    )


class CausalTransformerBlock(nn.Module):
    """Causal Attention + FFN block with configurable norm placement, positional encoding, and gating."""

    d_model: int
    num_heads: int = 4
    num_kv_heads: int = 0        # 0 or >= num_heads -> MHA; else GQA (num_heads % num_kv_heads == 0)
    ffn_mult: int = 4
    gate_type: str = "residual"
    ffn_type: str = "swiglu"
    pos_emb: str = "rope"        # rope | sinusoidal | none
    norm_pos: str = "pre"        # pre | post
    dtype: Any = jnp.float32
    use_rmsnorm: bool = True
    use_bias: bool = False
    use_flash_attn: bool = True
    rope_base: float = 50000.0
    residual_scale: float = 1.0
    out_init_scale: float = 1.0

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        pos_q: jax.Array,
        attn_mask: jax.Array,
        k_cache: jax.Array | None = None,
        v_cache: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        dt = self.dtype
        b_dim, q_dim, _ = x.shape
        head_dim = self.d_model // self.num_heads
        n_kv = int(self.num_kv_heads) if (0 < int(self.num_kv_heads) < int(self.num_heads)) else int(self.num_heads)
        if int(self.num_heads) % n_kv != 0:
            raise ValueError(f"num_heads={self.num_heads} must be divisible by num_kv_heads={n_kv}")
        kv_dim = n_kv * head_dim
        inv_sqrt_d = np.float32(1.0 / np.sqrt(head_dim))

        h = _norm(x, dtype=dt, use_rmsnorm=self.use_rmsnorm, name="attn_ln") if self.norm_pos == "pre" else x
        qkv = nn.Dense(
            self.d_model + 2 * kv_dim,
            use_bias=self.use_bias,
            dtype=dt,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
            name="qkv",
        )(h)
        q, k, v = jnp.split(qkv, [self.d_model, self.d_model + kv_dim], axis=-1)
        q = q.reshape((b_dim, q_dim, self.num_heads, head_dim))
        k = k.reshape((b_dim, q_dim, n_kv, head_dim))
        v = v.reshape((b_dim, q_dim, n_kv, head_dim))

        q = _RMSNorm(dtype=dt, name="q_norm")(q)
        k = _RMSNorm(dtype=dt, name="k_norm")(k)
        if self.pos_emb == "rope":
            q = _apply_rope(q, pos_q, base=self.rope_base)
            k_rot = _apply_rope(k, pos_q, base=self.rope_base)
        else:
            k_rot = k

        if k_cache is not None and v_cache is not None:
            k_all = jnp.concatenate([k_cache.astype(dt), k_rot], axis=1)
            v_all = jnp.concatenate([v_cache.astype(dt), v], axis=1)
        else:
            k_all = k_rot
            v_all = v

        k_dim = k_all.shape[1]
        if self.use_flash_attn and dt == jnp.bfloat16 and q_dim > 1 and jax.default_backend() == "gpu":
            pad_q = q_dim % 2
            pad_k = k_dim % 2
            q_in = q.astype(dt)
            k_in = k_all.astype(dt)
            v_in = v_all.astype(dt)
            m_in = attn_mask
            if pad_q or pad_k:
                if pad_q:
                    q_in = jnp.pad(q_in, ((0, 0), (0, pad_q), (0, 0), (0, 0)))
                if pad_k:
                    k_in = jnp.pad(k_in, ((0, 0), (0, pad_k), (0, 0), (0, 0)))
                    v_in = jnp.pad(v_in, ((0, 0), (0, pad_k), (0, 0), (0, 0)))
                m_in = jnp.pad(
                    m_in,
                    ((0, 0), (0, 0), (0, pad_q), (0, pad_k)),
                    constant_values=False,
                )
                if pad_q:
                    m_in = m_in.at[:, :, -1, -1 if pad_k else 0].set(True)
            attn_out = jax.nn.dot_product_attention(
                q_in, k_in, v_in, mask=m_in, implementation="cudnn",
            )
            if pad_q:
                attn_out = attn_out[:, :q_dim]
            attn_out = attn_out.reshape((b_dim, q_dim, self.d_model))
        else:
            if n_kv != int(self.num_heads):
                rep = int(self.num_heads) // n_kv
                q_g = q.reshape((b_dim, q_dim, n_kv, rep, head_dim))
                logits = (
                    jnp.einsum(
                        "btngd,bknd->bngtk",
                        q_g.astype(jnp.float32),
                        k_all.astype(jnp.float32),
                    )
                    * inv_sqrt_d
                )
                logits = jnp.where(attn_mask[:, :, None, :, :], logits, jnp.float32(-1e9))
                attn_w = jax.nn.softmax(logits, axis=-1).astype(dt)
                attn_out = jnp.einsum("bngtk,bknd->btngd", attn_w, v_all).reshape(
                    (b_dim, q_dim, self.d_model)
                )
            else:
                logits = (
                    jnp.einsum("bthd,bkhd->bhtk", q.astype(jnp.float32), k_all.astype(jnp.float32))
                    * inv_sqrt_d
                )
                logits = jnp.where(attn_mask, logits, jnp.float32(-1e9))
                attn_w = jax.nn.softmax(logits, axis=-1).astype(dt)
                attn_out = jnp.einsum("bhtk,bkhd->bthd", attn_w, v_all).reshape(
                    (b_dim, q_dim, self.d_model)
                )

        attn_out = nn.Dense(
            self.d_model,
            use_bias=self.use_bias,
            dtype=dt,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(float(self.out_init_scale)),
            bias_init=constant(0.0),
            name="out_proj",
        )(attn_out)
        if self.residual_scale != 1.0:
            attn_out = attn_out * jnp.asarray(self.residual_scale, dtype=dt)
        x = _GatedResidual(
            features=self.d_model, gate_type=self.gate_type, dtype=dt, name="attn_gate"
        )(x, attn_out)
        if self.norm_pos == "post":
            x = _norm(x, dtype=dt, use_rmsnorm=self.use_rmsnorm, name="attn_ln")

        f = _norm(x, dtype=dt, use_rmsnorm=self.use_rmsnorm, name="ffn_ln") if self.norm_pos == "pre" else x
        if self.ffn_type == "swiglu":
            ffn_dim = max(64, int(round((self.d_model * self.ffn_mult * 2.0 / 3.0) / 64.0)) * 64)
            gate_up = nn.Dense(
                2 * ffn_dim,
                use_bias=self.use_bias,
                dtype=dt,
                param_dtype=jnp.float32,
                kernel_init=orthogonal(np.sqrt(2.0)),
                bias_init=constant(0.0),
                name="ffn_gate_up",
            )(f)
            gate, up = jnp.split(gate_up, 2, axis=-1)
            f = nn.swish(gate) * up
            f = nn.Dense(
                self.d_model,
                use_bias=self.use_bias,
                dtype=dt,
                param_dtype=jnp.float32,
                kernel_init=orthogonal(float(self.out_init_scale)),
                bias_init=constant(0.0),
                name="ffn_down",
            )(f)
        else:
            f = nn.Dense(
                self.d_model * self.ffn_mult,
                use_bias=self.use_bias,
                dtype=dt,
                param_dtype=jnp.float32,
                kernel_init=orthogonal(np.sqrt(2.0)),
                bias_init=constant(0.0),
                name="ffn_up",
            )(f)
            f = nn.gelu(f)
            f = nn.Dense(
                self.d_model,
                use_bias=self.use_bias,
                dtype=dt,
                param_dtype=jnp.float32,
                kernel_init=orthogonal(float(self.out_init_scale)),
                bias_init=constant(0.0),
                name="ffn_down",
            )(f)
        if self.residual_scale != 1.0:
            f = f * jnp.asarray(self.residual_scale, dtype=dt)
        x = _GatedResidual(
            features=self.d_model, gate_type=self.gate_type, dtype=dt, name="ffn_gate"
        )(x, f)
        if self.norm_pos == "post":
            x = _norm(x, dtype=dt, use_rmsnorm=self.use_rmsnorm, name="ffn_ln")
        return x, k_rot, v


def causal_segment_mask(segment_ids: jax.Array) -> jax.Array:
    """Standard causal mask inside each segment: ``(B, 1, T, T)`` bool."""
    t_dim = segment_ids.shape[1]
    pos = jnp.arange(t_dim, dtype=jnp.int32)
    same_seg = segment_ids[:, :, None] == segment_ids[:, None, :]
    causal = pos[None, :, None] >= pos[None, None, :]
    return (same_seg & causal)[:, None, :, :]


# =============================================================================
# Optimizer (WSD / Cosine + muP Parameter Groups) & Early-Terminate Wrapper
# =============================================================================
def make_lr_schedule(
    lr: float,
    cfg: Any,
    total_grad_steps: int,
    min_ratio_override: float | None = None,
) -> optax.Schedule:
    sched = str(cfg.lr_schedule)
    peak = float(lr)
    if sched == "constant" or total_grad_steps <= 1:
        return optax.constant_schedule(peak)
    min_ratio = float(cfg.lr_min_ratio) if min_ratio_override is None else float(min_ratio_override)
    min_lr = peak * min_ratio
    warmup = max(1, int(round(float(cfg.lr_warmup_frac) * total_grad_steps)))
    warmup = min(warmup, max(1, total_grad_steps // 4))
    if sched == "cosine":
        return optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=peak,
            warmup_steps=warmup,
            decay_steps=max(warmup + 1, int(total_grad_steps)),
            end_value=min_lr,
        )
    if sched == "wsd":
        decay = max(1, int(round(float(cfg.lr_decay_frac) * total_grad_steps)))
        stable = max(1, int(total_grad_steps) - warmup - decay)
        return optax.join_schedules(
            schedules=[
                optax.linear_schedule(0.0, peak, warmup),
                optax.constant_schedule(peak),
                optax.linear_schedule(peak, min_lr, decay),
            ],
            boundaries=[warmup, warmup + stable],
        )
    raise ValueError(f"Unknown lr_schedule={sched!r}")


def make_optimizer(
    lr: float,
    cfg: Any,
    total_grad_steps: int = 0,
    min_ratio_override: float | None = None,
    lr_1d: float | None = None,
    encoder_mup_base_lr: float | None = None,
) -> tuple[optax.GradientTransformation, optax.Schedule]:
    sched = make_lr_schedule(lr, cfg, total_grad_steps, min_ratio_override=min_ratio_override)
    use_1d_split = (lr_1d is not None and abs(float(lr_1d) - float(lr)) > 1e-12) or (cfg.weight_decay > 0.0)
    use_enc_split = encoder_mup_base_lr is not None and abs(float(encoder_mup_base_lr) - float(lr)) > 1e-12
    if use_1d_split or use_enc_split:
        eff_lr_1d = float(lr_1d) if lr_1d is not None else float(lr)
        sched_1d = make_lr_schedule(
            eff_lr_1d, cfg, total_grad_steps, min_ratio_override=min_ratio_override
        )
        transforms: dict[str, optax.GradientTransformation] = {
            "mat2d": optax.adamw(
                learning_rate=sched,
                b2=float(cfg.adam_b2),
                weight_decay=cfg.weight_decay,
                eps=1e-5,
            ),
            "vec1d": optax.adamw(
                learning_rate=sched_1d,
                b2=float(cfg.adam_b2),
                weight_decay=0.0,
                eps=1e-5,
            ),
        }
        if use_enc_split:
            sched_fixed = make_lr_schedule(
                float(encoder_mup_base_lr), cfg, total_grad_steps, min_ratio_override=min_ratio_override
            )
            transforms["fixed2d"] = optax.adamw(
                learning_rate=sched_fixed,
                b2=float(cfg.adam_b2),
                weight_decay=cfg.weight_decay,
                eps=1e-5,
            )

        def _param_labels(params):
            def _lbl(path, x):
                if getattr(x, "ndim", 2) <= 1:
                    return "vec1d"
                if use_enc_split:
                    p_str = "/".join(str(getattr(k, "key", k)) for k in path)
                    if any(tok in p_str for tok in ("vis_enc", "rule_enc", "prop_proj")):
                        return "fixed2d"
                return "mat2d"

            return jax.tree_util.tree_map_with_path(_lbl, params)

        opt = optax.chain(
            optax.clip_by_global_norm(cfg.max_grad_norm),
            optax.multi_transform(transforms, _param_labels),
        )
    else:
        opt = optax.chain(
            optax.clip_by_global_norm(cfg.max_grad_norm),
            optax.adamw(learning_rate=sched, b2=float(cfg.adam_b2), weight_decay=cfg.weight_decay, eps=1e-5),
        )
    return opt, sched


class EarlyTerminateMetaWrapper(MetaRLXLandWrapper):
    """``MetaRLXLandWrapper`` with optional trial-level early termination & deferred-reset rendering."""

    def __init__(self, *args, early_terminate: bool = False, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.early_terminate = bool(early_terminate)

    def _step_raw(self, ws: MetaWrapperState, action: jax.Array):
        post_ws, reward, rl_done, t_done, ep_done, info = super()._step_raw(ws, action)
        if self.early_terminate:
            rew_f = jnp.asarray(reward, dtype=jnp.float32)
            hit = rew_f > jnp.float32(0.0)
            t_done = t_done | hit
            ep_done = ep_done | (
                hit & (ws.env_state.trial_idx + jnp.int32(1) >= ws.env_state.task.num_trials)
            )
            cur_t_idx = jnp.clip(ws.env_state.trial_idx, 0, self.num_trials - 1)
            rem_steps = jnp.maximum(
                ws.env_state.task.trial_steps - ws.env_state.trial_step, jnp.int32(1)
            ).astype(jnp.float32)
            add_r = jnp.where(hit, rew_f * rem_steps, rew_f)
            new_cur_ret = ws.cur_trial_return + add_r
            new_life_ret = ws.lifetime_return + add_r
            updated_t_rets = jnp.where(
                t_done, ws.trial_returns.at[cur_t_idx].set(new_cur_ret), ws.trial_returns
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
            rl_done = t_done if self.reset_rnn_on_trial else ep_done
            info = {
                **info,
                "trial_done": t_done,
                "returned_episode": ep_done,
                "returned_lifetime_return": ret_life,
                "returned_trial_returns": ret_t_rets,
            }
        return post_ws, reward, rl_done, t_done, ep_done, info

    def step_or_reset_vec(
        self,
        states: MetaWrapperState,
        actions: jax.Array,
        pending_trial_reset: jax.Array,
        pending_ep_reset: jax.Array,
        rngs: jax.Array,
        task_pool: Any | None = None,
        task_indices: jax.Array | None = None,
    ):
        """Deferred-reset single-render step preserving terminal ``o_T`` on early termination."""
        pool_sz = self.pool_size if task_pool is None else int(task_pool.trial_steps.shape[0])
        post_ws, rewards, _, t_dones, ep_dones, _ = jax.vmap(self._step_raw)(states, actions)

        def _do_resets(operand):
            s_cur, p_ws, ptr, per, r_keys = operand
            k_split = jax.vmap(jax.random.split)(r_keys)
            k_tr, k_ep = k_split[:, 0], k_split[:, 1]
            tr_env_states = jax.vmap(self.env.reset_trial_state)(s_cur.env_state, k_tr)
            tr_ws = dataclasses.replace(s_cur, env_state=tr_env_states)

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

            def _merge_ep(op2):
                tws, em, ke, sc = op2
                in_ax = (0, 0, 0, None) if task_indices is None else (0, 0, 0, 0)
                ep_ws = jax.vmap(_ep_reset_one, in_axes=in_ax)(
                    ke, sc.returned_trial_returns, sc.returned_lifetime_return, task_indices
                )

                def _sel(a, b):
                    m = em.reshape((em.shape[0],) + (1,) * (a.ndim - 1))
                    return jnp.where(m, a, b)

                return jax.tree_util.tree_map(_sel, ep_ws, tws)

            reset_ws = jax.lax.cond(
                jnp.any(per),
                _merge_ep,
                lambda op2: op2[0],
                (tr_ws, per, k_ep, s_cur),
            )

            def _sel_ptr(a, b):
                m = ptr.reshape((ptr.shape[0],) + (1,) * (a.ndim - 1))
                return jnp.where(m, a, b)

            return jax.tree_util.tree_map(_sel_ptr, reset_ws, p_ws)

        final_ws = jax.lax.cond(
            jnp.any(pending_trial_reset),
            _do_resets,
            lambda op: op[1],
            (states, post_ws, pending_trial_reset, pending_ep_reset, rngs),
        )
        next_obs = jax.vmap(self.env.build_observation)(final_ws.env_state)
        stepped = ~pending_trial_reset
        next_ptr = jnp.where(stepped, t_dones, jnp.bool_(False))
        next_per = jnp.where(stepped, ep_dones, jnp.bool_(False))
        step_rew = jnp.where(stepped, rewards.astype(jnp.float32), jnp.float32(0.0))
        hit = stepped & (rewards > jnp.float32(0.0))
        return final_ws, next_obs, hit, next_ptr, next_per, stepped, step_rew
