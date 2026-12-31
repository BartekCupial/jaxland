"""Pure-JAX MultiCategorical, PureJaxRL ScannedRNN, and ActorCriticRNN for XLand 2.0."""

from __future__ import annotations

import dataclasses
import functools
from typing import Sequence

import flax.linen as nn
from flax.linen.initializers import constant, orthogonal
import jax
import jax.numpy as jnp
import numpy as np

from xland_jax.config import ACTION_DIMS
from xland_jax.types import (
    NUM_COLOR_TOKENS,
    NUM_PRED_TOKENS,
    NUM_SHAPE_TOKENS,
    Observation,
)

ACTION_HEAD_NAMES: tuple[str, ...] = (
    "move_fb",
    "move_lr",
    "turn_yaw",
    "look_pitch",
    "jump",
    "interact",
)


def symlog(x: jax.Array) -> jax.Array:
    """Symmetric logarithm ``sign(x) * ln(1 + |x|)`` for scale-invariant value targets."""
    x32 = jnp.asarray(x, dtype=jnp.float32)
    return jnp.sign(x32) * jnp.log1p(jnp.abs(x32))


def symexp(x: jax.Array) -> jax.Array:
    """Inverse of ``symlog``: ``sign(x) * (exp(|x|) - 1)`` (clamped for fp32 safety)."""
    x32 = jnp.clip(jnp.asarray(x, dtype=jnp.float32), -20.0, 20.0)
    return jnp.sign(x32) * jnp.expm1(jnp.abs(x32))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MemoryCarry:
    """Ring-buffer KV-cache + optional GRU carry for ``gru_attn`` and ``transformer`` backbones."""

    rnn_h: jax.Array        # (B, H_rnn) float32
    k_cache: jax.Array      # (L, B, M, num_heads, head_dim) bf16/fp32
    v_cache: jax.Array      # (L, B, M, num_heads, head_dim) bf16/fp32
    ep_id_cache: jax.Array  # (B, M) int32
    step_cache: jax.Array   # (B, M) int32
    valid_cache: jax.Array  # (B, M) bool
    cur_ep_id: jax.Array    # (B,) int32
    cur_step: jax.Array     # (B,) int32
    write_ptr: jax.Array    # () int32


def _autocast_ln(x: jax.Array, *, dtype: Any, name: str | None = None) -> jax.Array:
    """Torch-autocast-style LayerNorm: fp32 mean/var/scale, cast back to ``dtype``."""
    y = nn.LayerNorm(dtype=jnp.float32, param_dtype=jnp.float32, name=name)(
        x.astype(jnp.float32)
    )
    return y.astype(dtype)


class _RMSNorm(nn.Module):
    """Autocast-style RMSNorm (computed in fp32, output cast to ``dtype``) for QK-Norm."""

    eps: float = 1e-6
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        x32 = x.astype(jnp.float32)
        scale = self.param("scale", nn.initializers.ones, (x.shape[-1],), jnp.float32)
        rms = jax.lax.rsqrt(jnp.mean(jnp.square(x32), axis=-1, keepdims=True) + jnp.float32(self.eps))
        return (x32 * rms * scale).astype(self.dtype)


def _apply_rope(x: jax.Array, positions: jax.Array, base: float = 50000.0) -> jax.Array:
    """Apply RoPE in fp32 to ``x: (B, T, H, Dh)`` using per-env ``positions: (B, T)``."""
    dh = x.shape[-1]
    half = dh // 2
    x32 = x.astype(jnp.float32)
    inv_freq = 1.0 / (jnp.float32(base) ** (jnp.arange(0, half, dtype=jnp.float32) / jnp.float32(half)))
    # angles: (B, T, 1, half)
    angles = positions.astype(jnp.float32)[..., None, None] * inv_freq[None, None, None, :]
    cos = jnp.cos(angles)
    sin = jnp.sin(angles)
    x1 = x32[..., :half]
    x2 = x32[..., half:]
    rot = jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
    return rot.astype(x.dtype)


class _GatedResidual(nn.Module):
    """Configurable GTrXL residual connection: ``gru`` (Parisotto), ``highway``, or ``residual``."""

    features: int
    gate_type: str = "gru"
    bias_init_val: float = 2.0
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array, y: jax.Array) -> jax.Array:
        dt = self.dtype
        if self.gate_type == "residual":
            return (x.astype(jnp.float32) + y.astype(jnp.float32)).astype(dt)
        if self.gate_type == "highway":
            z_lin = nn.Dense(
                self.features,
                dtype=dt,
                param_dtype=jnp.float32,
                kernel_init=orthogonal(1.0),
                bias_init=constant(-self.bias_init_val),
                name="hw_z",
            )(jnp.concatenate([x, y], axis=-1))
            z = jax.nn.sigmoid(z_lin.astype(jnp.float32))
            return (x.astype(jnp.float32) + z * y.astype(jnp.float32)).astype(dt)
        # Parisotto et al. (GTrXL, 2020) GRU-type gate: starts near identity (b_g = +2.0)
        xy = jnp.concatenate([x, y], axis=-1)
        r_lin = nn.Dense(
            self.features,
            dtype=dt,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
            name="gate_r",
        )(xy)
        z_lin = nn.Dense(
            self.features,
            dtype=dt,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(1.0),
            bias_init=constant(-self.bias_init_val),
            name="gate_z",
        )(xy)
        r = jax.nn.sigmoid(r_lin.astype(jnp.float32))
        z = jax.nn.sigmoid(z_lin.astype(jnp.float32))
        rx = (r * x.astype(jnp.float32)).astype(dt)
        h_lin = nn.Dense(
            self.features,
            dtype=dt,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
            name="gate_h",
        )(jnp.concatenate([rx, y], axis=-1))
        h = jnp.tanh(h_lin.astype(jnp.float32))
        out = (1.0 - z) * x.astype(jnp.float32) + z * h
        return out.astype(dt)


def _norm(
    x: jax.Array, *, dtype: Any, use_rmsnorm: bool = False, name: str | None = None
) -> jax.Array:
    """Autocast-safe norm: RMSNorm (fast, no mean/bias) or FP32 LayerNorm."""
    if use_rmsnorm:
        return _RMSNorm(dtype=dtype, name=name)(x)
    return _autocast_ln(x, dtype=dtype, name=name)


class _CausalMemoryBlock(nn.Module):
    """Pre-Norm Causal Self-Attention + FFN block with QK-Norm, RoPE, KV-cache & gating/residual."""

    d_model: int
    num_heads: int = 8
    ffn_mult: int = 2
    gate_type: str = "gru"
    dtype: Any = jnp.float32
    use_rmsnorm: bool = False
    use_bias: bool = True
    use_flash_attn: bool = False

    @nn.compact
    def __call__(
        self,
        x: jax.Array,           # (B, T, D)
        k_cache: jax.Array,     # (B, M, H, Dh)
        v_cache: jax.Array,     # (B, M, H, Dh)
        steps_q: jax.Array,     # (B, T) int32
        attn_mask: jax.Array,   # (B, 1, T, M + T) bool
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        dt = self.dtype
        b_dim, t_dim, _ = x.shape
        head_dim = self.d_model // self.num_heads
        inv_sqrt_d = np.float32(1.0 / np.sqrt(head_dim))

        # 1. Pre-Norm (fp32 autocast) -> QKV (bf16 Tensor Cores)
        h = _norm(x, dtype=dt, use_rmsnorm=self.use_rmsnorm, name="attn_ln")
        qkv = nn.Dense(
            3 * self.d_model,
            use_bias=self.use_bias,
            dtype=dt,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
            name="qkv",
        )(h)
        q, k, v = jnp.split(qkv, 3, axis=-1)
        q = q.reshape((b_dim, t_dim, self.num_heads, head_dim))
        k = k.reshape((b_dim, t_dim, self.num_heads, head_dim))
        v = v.reshape((b_dim, t_dim, self.num_heads, head_dim))

        # QK-Norm (fp32) + RoPE (fp32) -> prevents bf16 logit overflow & enables length extrapolation
        q = _RMSNorm(dtype=dt, name="q_norm")(q)
        k = _RMSNorm(dtype=dt, name="k_norm")(k)
        q = _apply_rope(q, steps_q)
        k_rot = _apply_rope(k, steps_q)

        # Concatenate cached past KV with current chunk KV: (B, M + T, H, Dh)
        k_all = jnp.concatenate([k_cache.astype(dt), k_rot], axis=1)
        v_all = jnp.concatenate([v_cache.astype(dt), v], axis=1)

        if self.use_flash_attn and dt == jnp.bfloat16:
            impl = "cudnn" if (t_dim > 1 and jax.default_backend() == "gpu") else "xla"
            attn_out = jax.nn.dot_product_attention(
                q.astype(dt),
                k_all.astype(dt),
                v_all.astype(dt),
                mask=attn_mask,
                implementation=impl,
            ).reshape((b_dim, t_dim, self.d_model))
        else:
            # Exact float32 attention logits & softmax (autocast semantics), bf16 @ V
            logits = (
                jnp.einsum("bthd,bkhd->bhtk", q.astype(jnp.float32), k_all.astype(jnp.float32))
                * inv_sqrt_d
            )
            logits = jnp.where(attn_mask, logits, jnp.float32(-1e9))
            attn_w = jax.nn.softmax(logits, axis=-1).astype(dt)
            attn_out = jnp.einsum("bhtk,bkhd->bthd", attn_w, v_all).reshape(
                (b_dim, t_dim, self.d_model)
            )
        attn_out = nn.Dense(
            self.d_model,
            use_bias=self.use_bias,
            dtype=dt,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
            name="out_proj",
        )(attn_out)
        x = _GatedResidual(
            features=self.d_model, gate_type=self.gate_type, dtype=dt, name="attn_gate"
        )(x, attn_out)

        # 2. Pre-Norm (fp32 autocast) -> FFN (bf16 Tensor Cores) -> Gated/Clean Residual
        f = _norm(x, dtype=dt, use_rmsnorm=self.use_rmsnorm, name="ffn_ln")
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
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
            name="ffn_down",
        )(f)
        x = _GatedResidual(
            features=self.d_model, gate_type=self.gate_type, dtype=dt, name="ffn_gate"
        )(x, f)
        return x, k_rot, v


def _advance_ep_positions(
    cur_ep_id: jax.Array,  # (B,) int32
    cur_step: jax.Array,   # (B,) int32
    dones: jax.Array,      # (T, B) bool
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Advance per-env ``(ep_id, step)`` over ``(T, B)`` reset flags (exact T=1 & T>1 parity)."""
    if dones.shape[0] == 1:
        d0 = jnp.asarray(dones[0], dtype=jnp.bool_)
        ep0 = jnp.where(d0, cur_ep_id + jnp.int32(1), cur_ep_id)
        st0 = jnp.where(d0, jnp.int32(0), cur_step)
        return ep0[None, :], st0[None, :], ep0, st0 + jnp.int32(1)

    def _scan_step(carry, d_t):
        ep, st = carry
        d_b = jnp.asarray(d_t, dtype=jnp.bool_)
        ep_cur = jnp.where(d_b, ep + jnp.int32(1), ep)
        st_cur = jnp.where(d_b, jnp.int32(0), st)
        return (ep_cur, st_cur + jnp.int32(1)), (ep_cur, st_cur)

    (final_ep, final_st), (ep_seq, st_seq) = jax.lax.scan(
        _scan_step, (cur_ep_id, cur_step), dones
    )
    return ep_seq, st_seq, final_ep, final_st


def _update_ring_cache(
    carry: MemoryCarry,
    new_rnn_h: jax.Array,
    k_new: jax.Array,       # (L, B, T, H, Dh)
    v_new: jax.Array,       # (L, B, T, H, Dh)
    ep_ids_bt: jax.Array,   # (B, T) int32
    steps_bt: jax.Array,    # (B, T) int32
    final_ep: jax.Array,    # (B,) int32
    final_st: jax.Array,    # (B,) int32
) -> MemoryCarry:
    """Update ring-buffer KV-cache in O(1) for T=1 rollout or exact bulk write for T>1."""
    m_len = carry.k_cache.shape[2]
    t_dim = k_new.shape[2]
    ptr = carry.write_ptr

    if t_dim == 1:
        # O(1) single-slot write — zero full-cache shift copy during online rollout!
        k_next = carry.k_cache.at[:, :, ptr].set(k_new[:, :, 0])
        v_next = carry.v_cache.at[:, :, ptr].set(v_new[:, :, 0])
        ep_next = carry.ep_id_cache.at[:, ptr].set(ep_ids_bt[:, 0])
        st_next = carry.step_cache.at[:, ptr].set(steps_bt[:, 0])
        val_next = carry.valid_cache.at[:, ptr].set(jnp.bool_(True))
        ptr_next = (ptr + jnp.int32(1)) % jnp.int32(m_len)
    elif t_dim >= m_len:
        k_next = k_new[:, :, -m_len:]
        v_next = v_new[:, :, -m_len:]
        ep_next = ep_ids_bt[:, -m_len:]
        st_next = steps_bt[:, -m_len:]
        val_next = jnp.ones_like(carry.valid_cache)
        ptr_next = jnp.int32(0)
    else:
        idxs = (ptr + jnp.arange(t_dim, dtype=jnp.int32)) % jnp.int32(m_len)
        k_next = carry.k_cache.at[:, :, idxs].set(k_new)
        v_next = carry.v_cache.at[:, :, idxs].set(v_new)
        ep_next = carry.ep_id_cache.at[:, idxs].set(ep_ids_bt)
        st_next = carry.step_cache.at[:, idxs].set(steps_bt)
        val_next = carry.valid_cache.at[:, idxs].set(jnp.bool_(True))
        ptr_next = (ptr + jnp.int32(t_dim)) % jnp.int32(m_len)

    return MemoryCarry(
        rnn_h=new_rnn_h,
        k_cache=k_next,
        v_cache=v_next,
        ep_id_cache=ep_next,
        step_cache=st_next,
        valid_cache=val_next,
        cur_ep_id=final_ep,
        cur_step=final_st,
        write_ptr=ptr_next,
    )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MultiCategorical:
    """Factorized categorical distribution over independent discrete action heads.

    Pure-JAX replacement for ``distrax`` over XLand's 6-head action space
    ``(3, 3, 5, 3, 2, 4)``, summing ``log_prob`` and ``entropy`` across heads.
    """

    logits: tuple[jax.Array, ...]

    @classmethod
    def from_flat_logits(
        cls,
        flat_logits: jax.Array,
        action_dims: Sequence[int] = ACTION_DIMS,
    ) -> MultiCategorical:
        """Split a concatenated ``(..., sum(action_dims))`` logits tensor into heads."""
        splits = np.cumsum(action_dims)[:-1].tolist()
        parts = tuple(jnp.split(flat_logits, splits, axis=-1))
        return cls(logits=parts)

    @property
    def action_dims(self) -> tuple[int, ...]:
        return tuple(int(l.shape[-1]) for l in self.logits)

    def sample(self, rng: jax.Array) -> jax.Array:
        """Sample independent discrete actions, returning ``(..., num_heads) int32``."""
        keys = jax.random.split(rng, len(self.logits))
        samples = [
            jax.random.categorical(k, head_logits, axis=-1).astype(jnp.int32)
            for k, head_logits in zip(keys, self.logits)
        ]
        return jnp.stack(samples, axis=-1)

    def log_prob(self, action: jax.Array) -> jax.Array:
        """Compute summed log-probability across all heads, returning ``(...,) float32``."""
        act = jnp.asarray(action, dtype=jnp.int32)
        total = jnp.zeros(act.shape[:-1], dtype=jnp.float32)
        for i, head_logits in enumerate(self.logits):
            log_probs = jax.nn.log_softmax(head_logits.astype(jnp.float32), axis=-1)
            idx = jnp.clip(act[..., i], 0, head_logits.shape[-1] - 1)
            selected = jnp.take_along_axis(log_probs, idx[..., None], axis=-1)[..., 0]
            total = total + selected
        return total

    def per_head_entropy(self) -> jax.Array:
        """Compute entropy of each head independently, returning ``(..., num_heads) float32``."""
        entropies = []
        for head_logits in self.logits:
            log_p = jax.nn.log_softmax(head_logits.astype(jnp.float32), axis=-1)
            p = jnp.exp(log_p)
            # Safe 0 * -inf avoidance
            term = jnp.where(p > jnp.float32(0.0), p * log_p, jnp.float32(0.0))
            entropies.append(-jnp.sum(term, axis=-1))
        return jnp.stack(entropies, axis=-1)

    def entropy(self) -> jax.Array:
        """Compute total factorized entropy (sum across heads), returning ``(...,) float32``."""
        return jnp.sum(self.per_head_entropy(), axis=-1)

    def mode(self) -> jax.Array:
        """Return greedy argmax action per head, shape ``(..., num_heads) int32``."""
        modes = [
            jnp.argmax(head_logits, axis=-1).astype(jnp.int32)
            for head_logits in self.logits
        ]
        return jnp.stack(modes, axis=-1)


class ScannedRNN(nn.Module):
    """PureJaxRL-faithful scanned GRU with exact per-step reset masking on ``done``."""

    dtype: Any = jnp.float32
    fp32_rnn: bool = False

    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(
        self,
        carry: jax.Array,
        x: tuple[jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        """Scan over time axis 0: ``x = (ins, resets)`` with shapes ``(B, D)`` and ``(B,)``."""
        rnn_state = carry
        ins, resets = x
        init_h = self.initialize_carry(ins.shape[0], rnn_state.shape[-1])
        rnn_state = jnp.where(
            jnp.asarray(resets, dtype=jnp.bool_)[:, None],
            init_h,
            rnn_state,
        )
        cell_dtype = jnp.float32 if self.fp32_rnn else self.dtype
        new_rnn_state, y = nn.GRUCell(
            features=rnn_state.shape[-1],
            dtype=cell_dtype,
            param_dtype=jnp.float32,
        )(rnn_state.astype(cell_dtype), ins.astype(cell_dtype))
        return new_rnn_state.astype(jnp.float32), y.astype(self.dtype)

    @staticmethod
    def initialize_carry(batch_size: int, hidden_size: int) -> jax.Array:
        """Return zero-initialized GRU hidden state ``(batch_size, hidden_size)``."""
        cell = nn.GRUCell(features=hidden_size)
        return cell.initialize_carry(jax.random.PRNGKey(0), (batch_size, hidden_size))


class _SimBaResidualBlock(nn.Module):
    """Pre-Norm Residual Feedforward Block from SimBa (arXiv:2410.09754)."""

    features: int
    expansion: int = 2
    dtype: Any = jnp.float32
    use_rmsnorm: bool = False
    use_bias: bool = True

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        if self.use_rmsnorm:
            h = _RMSNorm(dtype=self.dtype)(x)
        else:
            h = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32)(x)
        h = nn.Dense(
            self.features * self.expansion,
            use_bias=self.use_bias,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)),
            bias_init=constant(0.0),
        )(h)
        h = nn.relu(h)
        h = nn.Dense(
            self.features,
            use_bias=self.use_bias,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
        )(h)
        return (x.astype(jnp.float32) + h.astype(jnp.float32)).astype(self.dtype) if self.use_rmsnorm else (x + h)


class _VisualEncoder(nn.Module):
    """Compact 3-layer Nature-style CNN encoder for ``(72, 96, 3)`` RGB frames."""

    output_dim: int = 128
    dtype: Any = jnp.float32
    pad_rgb_to_4: bool = False
    use_simba: bool = False

    @nn.compact
    def __call__(self, rgb: jax.Array) -> jax.Array:
        # rgb: (T, B, H, W, 3) uint8 or float32
        t_dim, b_dim = rgb.shape[0], rgb.shape[1]
        h_dim, w_dim, c_dim = rgb.shape[2], rgb.shape[3], rgb.shape[4]
        x = rgb.astype(self.dtype) * jnp.asarray(1.0 / 255.0, dtype=self.dtype)
        # Pad C_in=3 -> 4 when using BF16 activations so cuDNN uses BF16 Tensor Core Conv2D
        if (self.pad_rgb_to_4 or self.dtype == jnp.bfloat16) and c_dim == 3:
            zeros = jnp.zeros((t_dim, b_dim, h_dim, w_dim, 1), dtype=self.dtype)
            x = jnp.concatenate([x, zeros], axis=-1)
            c_dim = 4
        x = x.reshape((t_dim * b_dim, h_dim, w_dim, c_dim))

        x = nn.Conv(
            features=16,
            kernel_size=(8, 8),
            strides=(4, 4),
            padding="VALID",
            dtype=self.dtype,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)),
            bias_init=constant(0.0),
        )(x)
        x = nn.relu(x)
        x = nn.Conv(
            features=32,
            kernel_size=(4, 4),
            strides=(2, 2),
            padding="VALID",
            dtype=self.dtype,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)),
            bias_init=constant(0.0),
        )(x)
        x = nn.relu(x)
        x = nn.Conv(
            features=32,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding="VALID",
            dtype=self.dtype,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)),
            bias_init=constant(0.0),
        )(x)
        x = nn.relu(x)

        x = x.reshape((t_dim, b_dim, -1))
        x = nn.Dense(
            self.output_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)),
            bias_init=constant(0.0),
        )(x)
        if self.use_simba:
            x = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32)(x)
        else:
            x = nn.relu(x)
        return x


class _SimBaDownConvBlock(nn.Module):
    """Uniform SimBa-principle 3x3 downsampling residual conv block (Pre-Norm + AvgPool skip)."""

    channels: int = 32
    dtype: Any = jnp.float32
    use_rmsnorm: bool = False
    use_bias: bool = True

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        dt = self.dtype
        skip = nn.avg_pool(x.astype(jnp.float32), window_shape=(2, 2), strides=(2, 2), padding="SAME")
        h = _norm(x, dtype=dt, use_rmsnorm=self.use_rmsnorm, name="pre_ln")
        h = nn.Conv(
            features=self.channels, kernel_size=(3, 3), strides=(2, 2), padding="SAME",
            use_bias=self.use_bias,
            dtype=dt, param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)), bias_init=constant(0.0),
        )(h)
        h = nn.relu(h)
        h = nn.Conv(
            features=self.channels, kernel_size=(3, 3), strides=(1, 1), padding="SAME",
            use_bias=self.use_bias,
            dtype=dt, param_dtype=jnp.float32,
            kernel_init=orthogonal(1.0), bias_init=constant(0.0),
        )(h)
        return (skip + h.astype(jnp.float32)).astype(dt)


class _FusedStemConv(nn.Module):
    """Algebraically fused ``Conv(3x3, s=2, SAME) -> AvgPool(2x2, s=2, SAME)`` as ``Conv(5x5, s=4)``.

    Stores the exact same ``kernel (3, 3, C_in, C_out)`` and optional ``bias (C_out,)``
    parameters as ``nn.Conv(..., name="stem_conv")`` for 100% checkpoint compatibility and
    bit-equivalent forward/backward math (eliminating the intermediate 36x48 feature map).
    """

    features: int = 32
    use_bias: bool = True
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        c_in = x.shape[-1]
        kernel = self.param(
            "kernel",
            orthogonal(np.sqrt(2.0)),
            (3, 3, c_in, self.features),
            jnp.float32,
        ).astype(self.dtype)
        q = jnp.asarray(0.25, dtype=self.dtype) * kernel
        w_fused = jnp.zeros((5, 5, c_in, self.features), dtype=self.dtype)
        w_fused = (
            w_fused.at[0:3, 0:3].add(q)
            .at[0:3, 2:5].add(q)
            .at[2:5, 0:3].add(q)
            .at[2:5, 2:5].add(q)
        )
        y = jax.lax.conv_general_dilated(
            x,
            w_fused,
            window_strides=(4, 4),
            padding=((0, 1), (0, 1)),
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )
        if self.use_bias:
            bias = self.param(
                "bias", constant(0.0), (self.features,), jnp.float32
            ).astype(self.dtype)
            y = y + bias.reshape((1, 1, 1, self.features))
        return y


class _SimBaVisualEncoder(nn.Module):
    """Uniform SimBa 3x3 Stride-2 Residual CNN: Stem(3x3 s2) -> [AvgPool] -> N x SimBaDownConvBlock -> Norm -> Dense."""

    channels: int = 32
    num_blocks: int = 3
    stem_pool: bool = False
    output_dim: int = 128
    dtype: Any = jnp.float32
    pad_rgb_to_4: bool = False
    use_simba: bool = True
    use_rmsnorm: bool = False
    use_bias: bool = True

    @nn.compact
    def __call__(self, rgb: jax.Array) -> jax.Array:
        t_dim, b_dim = rgb.shape[0], rgb.shape[1]
        h_dim, w_dim, c_dim = rgb.shape[2], rgb.shape[3], rgb.shape[4]
        dt = self.dtype
        x = rgb.astype(dt) * jnp.asarray(1.0 / 255.0, dtype=dt)
        if (self.pad_rgb_to_4 or dt == jnp.bfloat16) and c_dim == 3:
            zeros = jnp.zeros((t_dim, b_dim, h_dim, w_dim, 1), dtype=dt)
            x = jnp.concatenate([x, zeros], axis=-1)
            c_dim = 4
        x = x.reshape((t_dim * b_dim, h_dim, w_dim, c_dim))

        # 3x3 stride-2 stem -> optional 2x2 avg_pool:
        # When H, W are divisible by 4 (e.g. 72x96 -> 18x24), algebraically fuse into a single
        # 5x5 stride-4 conv using the exact same (3, 3) kernel parameter (zero checkpoint diff).
        if self.stem_pool and (h_dim % 4 == 0) and (w_dim % 4 == 0):
            x = _FusedStemConv(
                features=self.channels,
                use_bias=self.use_bias,
                dtype=dt,
                name="stem_conv",
            )(x)
        else:
            x = nn.Conv(
                features=self.channels, kernel_size=(3, 3), strides=(2, 2), padding="SAME",
                use_bias=self.use_bias,
                dtype=dt, param_dtype=jnp.float32,
                kernel_init=orthogonal(np.sqrt(2.0)), bias_init=constant(0.0),
                name="stem_conv",
            )(x)
            if self.stem_pool:
                x = nn.avg_pool(x, window_shape=(2, 2), strides=(2, 2), padding="SAME")

        # Uniform Pre-Norm residual 3x3 stride-2 blocks down to 5x6
        for i in range(self.num_blocks):
            x = _SimBaDownConvBlock(
                channels=self.channels,
                dtype=dt,
                use_rmsnorm=self.use_rmsnorm,
                use_bias=self.use_bias,
                name=f"conv_block_{i}",
            )(x)

        x = _norm(x, dtype=dt, use_rmsnorm=self.use_rmsnorm, name="conv_post_ln")
        x = x.reshape((t_dim, b_dim, -1))
        x = nn.Dense(
            self.output_dim, use_bias=self.use_bias, dtype=dt, param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)), bias_init=constant(0.0),
        )(x)
        x = _norm(x, dtype=dt, use_rmsnorm=self.use_rmsnorm, name="vis_out_ln")
        return x


class _ImpalaVisualEncoder(nn.Module):
    """AdA-style IMPALA ResNet ``[16, 32, 32]`` preserving 2-4px distant objects on 72x96 RGB."""

    channels: tuple[int, ...] = (16, 32, 32)
    output_dim: int = 256
    dtype: Any = jnp.float32
    pad_rgb_to_4: bool = False
    use_simba: bool = False

    @nn.compact
    def __call__(self, rgb: jax.Array) -> jax.Array:
        t_dim, b_dim = rgb.shape[0], rgb.shape[1]
        h_dim, w_dim, c_dim = rgb.shape[2], rgb.shape[3], rgb.shape[4]
        x = rgb.astype(self.dtype) * jnp.asarray(1.0 / 255.0, dtype=self.dtype)
        if (self.pad_rgb_to_4 or self.dtype == jnp.bfloat16) and c_dim == 3:
            zeros = jnp.zeros((t_dim, b_dim, h_dim, w_dim, 1), dtype=self.dtype)
            x = jnp.concatenate([x, zeros], axis=-1)
            c_dim = 4
        x = x.reshape((t_dim * b_dim, h_dim, w_dim, c_dim))

        for ch in self.channels:
            x = nn.Conv(
                features=ch,
                kernel_size=(3, 3),
                strides=(1, 1),
                padding="SAME",
                dtype=self.dtype,
                param_dtype=jnp.float32,
                kernel_init=orthogonal(np.sqrt(2.0)),
                bias_init=constant(0.0),
            )(x)
            x = nn.max_pool(x, window_shape=(3, 3), strides=(2, 2), padding="SAME")
            for _ in range(2):
                h = nn.relu(x)
                h = nn.Conv(
                    features=ch,
                    kernel_size=(3, 3),
                    strides=(1, 1),
                    padding="SAME",
                    dtype=self.dtype,
                    param_dtype=jnp.float32,
                    kernel_init=orthogonal(np.sqrt(2.0)),
                    bias_init=constant(0.0),
                )(h)
                h = nn.relu(h)
                h = nn.Conv(
                    features=ch,
                    kernel_size=(3, 3),
                    strides=(1, 1),
                    padding="SAME",
                    dtype=self.dtype,
                    param_dtype=jnp.float32,
                    kernel_init=orthogonal(1.0),
                    bias_init=constant(0.0),
                )(h)
                x = x + h

        x = nn.relu(x)
        x = x.reshape((t_dim, b_dim, -1))
        x = nn.Dense(
            self.output_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)),
            bias_init=constant(0.0),
        )(x)
        if self.use_simba:
            x = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32)(x)
        else:
            x = nn.relu(x)
        return x


class _RuleSetEncoder(nn.Module):
    """Masked mean-pooling encoder for Table C.1 ``production_rules (T, B, M, 26)``."""

    output_dim: int = 32
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, production_rules: jax.Array) -> jax.Array:
        # Columns: 0=neg, 1=pred, (2,3)=s1,c1, (4,5)=s2,c2, 6..17=pad, (18..25)=4x(s,c)
        dt = self.dtype
        rules = jnp.asarray(production_rules, dtype=jnp.int32)
        # Match Flax nn.Embed.default_embed_init with float32 master weights, but use
        # dense one_hot @ table instead of nn.Embed (jnp.take) to avoid slow bf16
        # scatter-add atomics in the backward pass on A100.
        embed_init = nn.initializers.variance_scaling(1.0, "fan_in", "normal", out_axis=0)
        shape_table = self.param(
            "shape_emb", embed_init, (NUM_SHAPE_TOKENS, 4), jnp.float32
        ).astype(dt)
        color_table = self.param(
            "color_emb", embed_init, (NUM_COLOR_TOKENS, 2), jnp.float32
        ).astype(dt)
        pred_table = self.param(
            "pred_emb", embed_init, (NUM_PRED_TOKENS, 4), jnp.float32
        ).astype(dt)

        neg = rules[..., 0:1].astype(dt)
        pred_tok = jnp.clip(rules[..., 1], 0, NUM_PRED_TOKENS - 1)
        pred = jax.nn.one_hot(pred_tok, NUM_PRED_TOKENS, dtype=dt) @ pred_table

        entity_parts = []
        for s_col, c_col in ((2, 3), (4, 5), (18, 19), (20, 21), (22, 23), (24, 25)):
            s_tok = jnp.clip(rules[..., s_col], 0, NUM_SHAPE_TOKENS - 1)
            c_tok = jnp.clip(rules[..., c_col], 0, NUM_COLOR_TOKENS - 1)
            entity_parts.append(
                jax.nn.one_hot(s_tok, NUM_SHAPE_TOKENS, dtype=dt) @ shape_table
            )
            entity_parts.append(
                jax.nn.one_hot(c_tok, NUM_COLOR_TOKENS, dtype=dt) @ color_table
            )

        rule_feats = jnp.concatenate([neg, pred, *entity_parts], axis=-1)
        h = nn.Dense(
            self.output_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)),
            bias_init=constant(0.0),
        )(rule_feats)
        h = nn.relu(h)

        # Active rule mask: pred token != PRED_NONE (0)
        active = (rules[..., 1] != 0).astype(self.dtype)  # (T, B, M)
        masked_sum = jnp.sum(h * active[..., None], axis=-2)  # (T, B, D)
        denom = jnp.maximum(jnp.sum(active, axis=-1, keepdims=True), jnp.asarray(1.0, dtype=self.dtype))
        return masked_sum / denom


class _RuleTransformerEncoder(nn.Module):
    """Permutation-invariant 2-layer Transformer over ``[Goal, Rule_0..Rule_15]`` tokens.

    Shares 8D symbol embeddings across goal and production rules so Layer 1 matches
    ``Goal <-> R_last`` and ``R_k <-> R_{k-1}``, and Layer 2 propagates multi-hop DAG
    chains and resolves numbered ``HIDDEN_OBJ_k`` / ``HIDDEN_PRED_k`` co-references.
    """

    embed_dim: int = 8
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 2
    output_dim: int = 256
    dtype: Any = jnp.float32
    use_rmsnorm: bool = False
    use_bias: bool = True

    @nn.compact
    def __call__(self, goal0: jax.Array, production_rules: jax.Array) -> jax.Array:
        # goal0: (T, B, 6) int32, production_rules: (T, B, M, 26) int32
        dt = self.dtype
        rules = jnp.asarray(production_rules, dtype=jnp.int32)
        t_dim, b_dim, m_dim = rules.shape[0], rules.shape[1], rules.shape[2]

        # Build unified (T, B, 1 + M, 26) token tensor with token 0 = goal (0-padded spawns)
        goal_pad = jnp.zeros((t_dim, b_dim, 20), dtype=jnp.int32)
        goal_row = jnp.concatenate([jnp.asarray(goal0, dtype=jnp.int32), goal_pad], axis=-1)[
            ..., None, :
        ]
        all_rows = jnp.concatenate([goal_row, rules], axis=-2)  # (T, B, 1+M, 26)
        seq_len = 1 + m_dim

        embed_init = nn.initializers.variance_scaling(1.0, "fan_in", "normal", out_axis=0)
        shape_table = self.param(
            "shape_emb", embed_init, (NUM_SHAPE_TOKENS, self.embed_dim), jnp.float32
        ).astype(dt)
        color_table = self.param(
            "color_emb", embed_init, (NUM_COLOR_TOKENS, self.embed_dim), jnp.float32
        ).astype(dt)
        pred_table = self.param(
            "pred_emb", embed_init, (NUM_PRED_TOKENS, self.embed_dim), jnp.float32
        ).astype(dt)

        neg = all_rows[..., 0:1].astype(dt)
        pred_tok = jnp.clip(all_rows[..., 1], 0, NUM_PRED_TOKENS - 1)
        pred = jax.nn.one_hot(pred_tok, NUM_PRED_TOKENS, dtype=dt) @ pred_table

        entity_parts = []
        for s_col, c_col in ((2, 3), (4, 5), (18, 19), (20, 21), (22, 23), (24, 25)):
            s_tok = jnp.clip(all_rows[..., s_col], 0, NUM_SHAPE_TOKENS - 1)
            c_tok = jnp.clip(all_rows[..., c_col], 0, NUM_COLOR_TOKENS - 1)
            entity_parts.append(jax.nn.one_hot(s_tok, NUM_SHAPE_TOKENS, dtype=dt) @ shape_table)
            entity_parts.append(jax.nn.one_hot(c_tok, NUM_COLOR_TOKENS, dtype=dt) @ color_table)

        is_goal_flag = jnp.zeros((seq_len, 1), dtype=dt).at[0, 0].set(jnp.asarray(1.0, dtype=dt))
        is_goal_flag = jnp.broadcast_to(is_goal_flag[None, None, :, :], (t_dim, b_dim, seq_len, 1))

        tok_in = jnp.concatenate([neg, pred, *entity_parts, is_goal_flag], axis=-1)
        n_batch = t_dim * b_dim
        x = tok_in.reshape((n_batch, seq_len, tok_in.shape[-1]))
        x = nn.Dense(
            self.d_model,
            use_bias=self.use_bias,
            dtype=dt,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)),
            bias_init=constant(0.0),
        )(x)
        x = _RMSNorm(dtype=dt)(x) if self.use_rmsnorm else nn.LayerNorm(dtype=dt, param_dtype=jnp.float32)(x)

        # Active mask: goal token always active; rule tokens active iff pred != 0
        rule_act = (rules[..., 1] != 0).reshape((n_batch, m_dim))
        goal_act = jnp.ones((n_batch, 1), dtype=jnp.bool_)
        tok_mask = jnp.concatenate([goal_act, rule_act], axis=-1)  # (N, 1+M) bool

        head_dim = self.d_model // self.num_heads
        inv_sqrt_d = np.float32(1.0 / np.sqrt(head_dim))
        # Mask keys that are inactive: (N, 1, 1, seq_len)
        key_bias = jnp.where(tok_mask[:, None, None, :], jnp.float32(0.0), jnp.float32(-1e9))

        for layer_i in range(self.num_layers):
            h = (
                _RMSNorm(dtype=dt, name=f"attn_ln_{layer_i}")(x)
                if self.use_rmsnorm
                else nn.LayerNorm(dtype=dt, param_dtype=jnp.float32, name=f"attn_ln_{layer_i}")(x)
            )
            qkv = nn.Dense(
                3 * self.d_model,
                use_bias=self.use_bias,
                dtype=dt,
                param_dtype=jnp.float32,
                kernel_init=orthogonal(1.0),
                bias_init=constant(0.0),
                name=f"qkv_{layer_i}",
            )(h)
            q, k, v = jnp.split(qkv, 3, axis=-1)
            q = q.reshape((n_batch, seq_len, self.num_heads, head_dim))
            k = k.reshape((n_batch, seq_len, self.num_heads, head_dim))
            v = v.reshape((n_batch, seq_len, self.num_heads, head_dim))

            # Exact float32 attention weights over 17 tokens
            attn_logits = (
                jnp.einsum("nqhd,nkhd->nhqk", q.astype(jnp.float32), k.astype(jnp.float32))
                * inv_sqrt_d
                + key_bias
            )
            attn_w = jax.nn.softmax(attn_logits, axis=-1).astype(dt)
            attn_out = jnp.einsum("nhqk,nkhd->nqhd", attn_w, v).reshape(
                (n_batch, seq_len, self.d_model)
            )
            attn_out = nn.Dense(
                self.d_model,
                use_bias=self.use_bias,
                dtype=dt,
                param_dtype=jnp.float32,
                kernel_init=orthogonal(1.0),
                bias_init=constant(0.0),
                name=f"out_proj_{layer_i}",
            )(attn_out)
            x = x + attn_out

            f = (
                _RMSNorm(dtype=dt, name=f"ffn_ln_{layer_i}")(x)
                if self.use_rmsnorm
                else nn.LayerNorm(dtype=dt, param_dtype=jnp.float32, name=f"ffn_ln_{layer_i}")(x)
            )
            f = nn.Dense(
                self.d_model * 2,
                use_bias=self.use_bias,
                dtype=dt,
                param_dtype=jnp.float32,
                kernel_init=orthogonal(np.sqrt(2.0)),
                bias_init=constant(0.0),
                name=f"ffn_up_{layer_i}",
            )(f)
            f = nn.gelu(f)
            f = nn.Dense(
                self.d_model,
                use_bias=self.use_bias,
                dtype=dt,
                param_dtype=jnp.float32,
                kernel_init=orthogonal(1.0),
                bias_init=constant(0.0),
                name=f"ffn_down_{layer_i}",
            )(f)
            x = x + f

        x = (
            _RMSNorm(dtype=dt, name="final_ln")(x)
            if self.use_rmsnorm
            else nn.LayerNorm(dtype=dt, param_dtype=jnp.float32, name="final_ln")(x)
        )
        goal_out = x[:, 0, :]  # (N, d_model)
        rule_outs = x[:, 1:, :]  # (N, M, d_model)

        r_mask_f = rule_act.astype(dt)[..., None]
        has_any_rule = jnp.any(rule_act, axis=-1, keepdims=True)
        r_denom = jnp.maximum(jnp.sum(r_mask_f, axis=-2), jnp.asarray(1.0, dtype=dt))
        r_mean = jnp.sum(rule_outs * r_mask_f, axis=-2) / r_denom
        r_max_raw = jnp.max(
            jnp.where(rule_act[..., None], rule_outs, jnp.asarray(-1e4, dtype=dt)),
            axis=-2,
        )
        r_max = jnp.where(has_any_rule, r_max_raw, jnp.zeros_like(r_max_raw))

        pooled = jnp.concatenate([goal_out, r_max, r_mean], axis=-1)  # (N, 3*d_model)
        out = nn.Dense(
            self.output_dim,
            use_bias=self.use_bias,
            dtype=dt,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)),
            bias_init=constant(0.0),
            name="readout",
        )(pooled)
        out = (
            _RMSNorm(dtype=dt, name="readout_ln")(out)
            if self.use_rmsnorm
            else nn.LayerNorm(dtype=dt, param_dtype=jnp.float32, name="readout_ln")(out)
        )
        return out.reshape((t_dim, b_dim, self.output_dim))


class ActorCriticRNN(nn.Module):
    """PureJaxRL-faithful Actor-Critic with GRU, GRU+CausalAttn, or Causal Transformer memory."""

    action_dims: tuple[int, ...] = ACTION_DIMS
    hidden_size: int = 128
    cnn_features: int = 128
    prop_features: int = 64
    dtype: Any = jnp.float32
    use_simba: bool = False
    simba_expansion: int = 2
    pad_rgb_to_4: bool = False
    include_trial_info: bool = False
    visual_encoder: str = "nature"
    rule_encoder: str = "mean"
    fp32_rnn: bool = False
    use_relative_time: bool = False
    value_mode: str = "linear"
    memory_type: str = "gru"
    gate_type: str = "gru"
    num_memory_layers: int = 2
    memory_heads: int = 8
    memory_ffn_mult: int = 2
    mem_len: int = 400
    use_rmsnorm: bool = False
    use_bias: bool = True
    use_flash_attn: bool = False

    @nn.nowrap
    def initialize_memory(
        self, batch_size: int, mem_len: int | None = None
    ) -> jax.Array | MemoryCarry:
        """Initialize recurrent carry or KV-cache ``MemoryCarry`` for ``batch_size`` envs."""
        rnn_h = jnp.zeros((batch_size, self.hidden_size), dtype=jnp.float32)
        if self.memory_type == "gru":
            return rnn_h
        m_len = self.mem_len if mem_len is None else int(mem_len)
        head_dim = self.hidden_size // self.memory_heads
        cache_dt = self.dtype
        return MemoryCarry(
            rnn_h=rnn_h,
            k_cache=jnp.zeros(
                (self.num_memory_layers, batch_size, m_len, self.memory_heads, head_dim),
                dtype=cache_dt,
            ),
            v_cache=jnp.zeros(
                (self.num_memory_layers, batch_size, m_len, self.memory_heads, head_dim),
                dtype=cache_dt,
            ),
            ep_id_cache=jnp.zeros((batch_size, m_len), dtype=jnp.int32),
            step_cache=jnp.zeros((batch_size, m_len), dtype=jnp.int32),
            valid_cache=jnp.zeros((batch_size, m_len), dtype=jnp.bool_),
            cur_ep_id=jnp.zeros((batch_size,), dtype=jnp.int32),
            cur_step=jnp.zeros((batch_size,), dtype=jnp.int32),
            write_ptr=jnp.int32(0),
        )

    @nn.compact
    def __call__(
        self,
        hidden: jax.Array | MemoryCarry,
        x: tuple[Observation, jax.Array],
        *,
        static_rules: bool = False,
    ) -> tuple[jax.Array | MemoryCarry, MultiCategorical, jax.Array]:
        """Forward pass over ``(T, B, ...)`` observations and ``(T, B)`` reset flags."""
        obs, dones = x
        dt = self.dtype

        # 1. Visual encoder (SimBa 3x3 stride-2 ResNet v2/v1, IMPALA, or legacy Nature CNN)
        if self.visual_encoder == "simba_cnn_v2":
            vis_emb = _SimBaVisualEncoder(
                channels=32,
                num_blocks=2,
                stem_pool=True,
                output_dim=self.cnn_features,
                dtype=dt,
                pad_rgb_to_4=self.pad_rgb_to_4,
                use_simba=self.use_simba,
                use_rmsnorm=self.use_rmsnorm,
                use_bias=self.use_bias,
            )(obs.rgb)
        elif self.visual_encoder == "simba_cnn":
            vis_emb = _SimBaVisualEncoder(
                output_dim=self.cnn_features,
                dtype=dt,
                pad_rgb_to_4=self.pad_rgb_to_4,
                use_simba=self.use_simba,
                use_rmsnorm=self.use_rmsnorm,
                use_bias=self.use_bias,
            )(obs.rgb)
        elif self.visual_encoder == "impala":
            vis_emb = _ImpalaVisualEncoder(
                output_dim=self.cnn_features,
                dtype=dt,
                pad_rgb_to_4=self.pad_rgb_to_4,
                use_simba=self.use_simba,
            )(obs.rgb)
        else:
            vis_emb = _VisualEncoder(
                output_dim=self.cnn_features,
                dtype=dt,
                pad_rgb_to_4=self.pad_rgb_to_4,
                use_simba=self.use_simba,
            )(obs.rgb)

        # 2. Proprioceptive scalars + last_action
        is_holding = obs.is_holding.astype(dt)[..., None]
        # obs.hand_distance and obs.hand_force are already normalized to [0, 1] by PhysicsBackend
        hand_dist = obs.hand_distance.astype(dt)[..., None]
        hand_force = obs.hand_force.astype(dt)[..., None]
        last_action = obs.last_action.astype(dt)
        reward = obs.reward.astype(dt)[..., None]
        if self.use_relative_time:
            dur = jnp.maximum(
                obs.duration_of_last_trial.astype(jnp.float32), jnp.float32(1.0)
            )
            time_frac = jnp.clip(
                obs.time_left_in_current_trial.astype(jnp.float32) / dur, 0.0, 1.0
            ).astype(dt)[..., None]
            is_trial_start = (
                obs.time_left_in_current_trial >= obs.duration_of_last_trial - 1e-3
            ).astype(dt)[..., None]
            trial_dur_norm = jnp.clip(
                obs.duration_of_last_trial.astype(jnp.float32) / jnp.float32(40.0), 0.0, 1.5
            ).astype(dt)[..., None]
            time_parts = [time_frac, is_trial_start, trial_dur_norm]
        else:
            time_left = (
                obs.time_left_in_current_trial.astype(dt) / jnp.asarray(30.0, dtype=dt)
            )[..., None]
            time_parts = [time_left]

        # 3. Goal atom encoding (goal_atoms[..., 0, :] -> [neg, pred, s1, c1, s2, c2])
        goal0 = jnp.asarray(obs.goal_atoms[..., 0, :], dtype=jnp.int32)
        goal_neg = goal0[..., 0:1].astype(dt)
        goal_pred = jax.nn.one_hot(
            jnp.clip(goal0[..., 1], 0, NUM_PRED_TOKENS - 1),
            NUM_PRED_TOKENS,
            dtype=dt,
        )
        goal_s1 = jax.nn.one_hot(
            jnp.clip(goal0[..., 2], 0, NUM_SHAPE_TOKENS - 1),
            NUM_SHAPE_TOKENS,
            dtype=dt,
        )
        goal_c1 = jax.nn.one_hot(
            jnp.clip(goal0[..., 3], 0, NUM_COLOR_TOKENS - 1),
            NUM_COLOR_TOKENS,
            dtype=dt,
        )
        goal_s2 = jax.nn.one_hot(
            jnp.clip(goal0[..., 4], 0, NUM_SHAPE_TOKENS - 1),
            NUM_SHAPE_TOKENS,
            dtype=dt,
        )
        goal_c2 = jax.nn.one_hot(
            jnp.clip(goal0[..., 5], 0, NUM_COLOR_TOKENS - 1),
            NUM_COLOR_TOKENS,
            dtype=dt,
        )

        # 4. Production rules encoding (mean-pool legacy vs goal-conditioned Transformer)
        if self.rule_encoder == "attn":
            rule_enc = _RuleTransformerEncoder(
                output_dim=256,
                dtype=dt,
                use_rmsnorm=self.use_rmsnorm,
                use_bias=self.use_bias,
            )
            if static_rules:
                r0 = rule_enc(goal0[0:1, 0:1], obs.production_rules[0:1, 0:1])
                rules_emb = jnp.broadcast_to(r0, (goal0.shape[0], goal0.shape[1], r0.shape[-1]))
            else:
                rules_emb = rule_enc(goal0, obs.production_rules)
            prop_parts = [
                is_holding,
                hand_dist,
                hand_force,
                last_action,
                reward,
                *time_parts,
                goal_neg,
                goal_pred,
                goal_s1,
                goal_c1,
                goal_s2,
                goal_c2,
            ]
        else:
            rules_emb = _RuleSetEncoder(output_dim=32, dtype=dt)(obs.production_rules)
            prop_parts = [
                is_holding,
                hand_dist,
                hand_force,
                last_action,
                reward,
                *time_parts,
                goal_neg,
                goal_pred,
                goal_s1,
                goal_c1,
                goal_s2,
                goal_c2,
                rules_emb,
            ]
        if self.include_trial_info:
            trials_rem = obs.trials_remaining.astype(dt)
            time_until_last = (
                obs.time_until_last_trial.astype(dt) / jnp.asarray(120.0, dtype=dt)
            )[..., None]
            prop_parts.extend([trials_rem, time_until_last])
        prop_in = jnp.concatenate(prop_parts, axis=-1)
        prop_emb = nn.Dense(
            self.prop_features,
            use_bias=self.use_bias,
            dtype=dt,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)),
            bias_init=constant(0.0),
        )(prop_in)
        if self.use_simba:
            prop_emb = _RMSNorm(dtype=dt)(prop_emb) if self.use_rmsnorm else nn.LayerNorm(dtype=dt, param_dtype=jnp.float32)(prop_emb)
        else:
            prop_emb = nn.relu(prop_emb)

        # 5. Fuse modalities -> GRU / Transformer (with SimBa pre-norm residual block)
        if self.rule_encoder == "attn":
            embedding = jnp.concatenate([vis_emb, rules_emb, prop_emb], axis=-1)
        else:
            embedding = jnp.concatenate([vis_emb, prop_emb], axis=-1)
        embedding = nn.Dense(
            self.hidden_size,
            use_bias=self.use_bias,
            dtype=dt,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(np.sqrt(2.0)),
            bias_init=constant(0.0),
        )(embedding)
        if self.use_simba:
            embedding = _SimBaResidualBlock(
                features=self.hidden_size,
                expansion=self.simba_expansion,
                dtype=dt,
                use_rmsnorm=self.use_rmsnorm,
                use_bias=self.use_bias,
                name="simba_fuse_block",
            )(embedding)
            embedding = _RMSNorm(dtype=dt)(embedding) if self.use_rmsnorm else nn.LayerNorm(dtype=dt, param_dtype=jnp.float32)(embedding)
        else:
            embedding = nn.relu(embedding)

        if self.memory_type == "gru":
            new_hidden, rnn_out = ScannedRNN(dtype=dt, fp32_rnn=self.fp32_rnn)(
                hidden, (embedding, dones)
            )
            if self.use_simba:
                rnn_out = _RMSNorm(dtype=dt)(rnn_out + embedding) if self.use_rmsnorm else nn.LayerNorm(dtype=dt, param_dtype=jnp.float32)(rnn_out + embedding)
        else:
            carry: MemoryCarry = hidden
            if self.memory_type == "gru_attn":
                new_rnn_h, seq_h = ScannedRNN(dtype=dt, fp32_rnn=self.fp32_rnn)(
                    carry.rnn_h, (embedding, dones)
                )
                mem_in = _norm(
                    seq_h.astype(jnp.float32) + embedding.astype(jnp.float32),
                    dtype=dt,
                    use_rmsnorm=self.use_rmsnorm,
                    name="gru_attn_ln",
                )
            elif self.memory_type == "transformer":
                new_rnn_h = carry.rnn_h
                mem_in = embedding
            else:
                raise ValueError(f"Unknown memory_type: {self.memory_type!r}")

            # Advance per-env (ep_id, step) with exact T=1 vs T>1 parity
            ep_seq, st_seq, final_ep, final_st = _advance_ep_positions(
                carry.cur_ep_id, carry.cur_step, dones
            )  # (T, B) int32
            ep_bt = jnp.swapaxes(ep_seq, 0, 1)  # (B, T)
            st_bt = jnp.swapaxes(st_seq, 0, 1)  # (B, T)

            # Build exact sliding-window + same-episode causal mask: (B, 1, T, M + T)
            m_len = carry.k_cache.shape[2]
            ep_k = jnp.concatenate([carry.ep_id_cache, ep_bt], axis=1)      # (B, M + T)
            st_k = jnp.concatenate([carry.step_cache, st_bt], axis=1)       # (B, M + T)
            val_k = jnp.concatenate(
                [carry.valid_cache, jnp.ones_like(ep_bt, dtype=jnp.bool_)], axis=1
            )
            delta = st_bt[:, :, None] - st_k[:, None, :]                    # (B, T, M + T)
            same_ep = ep_bt[:, :, None] == ep_k[:, None, :]
            in_win = (delta >= jnp.int32(0)) & (delta <= jnp.int32(m_len))
            attn_mask = (val_k[:, None, :] & same_ep & in_win)[:, None, :, :]

            x_bt = jnp.swapaxes(mem_in, 0, 1)  # (B, T, D)
            k_news = []
            v_news = []
            for li in range(self.num_memory_layers):
                x_bt, k_l, v_l = _CausalMemoryBlock(
                    d_model=self.hidden_size,
                    num_heads=self.memory_heads,
                    ffn_mult=self.memory_ffn_mult,
                    gate_type=self.gate_type,
                    dtype=dt,
                    use_rmsnorm=self.use_rmsnorm,
                    use_bias=self.use_bias,
                    use_flash_attn=self.use_flash_attn,
                    name=f"mem_block_{li}",
                )(x_bt, carry.k_cache[li], carry.v_cache[li], st_bt, attn_mask)
                k_news.append(k_l)
                v_news.append(v_l)

            x_bt = _norm(x_bt, dtype=dt, use_rmsnorm=self.use_rmsnorm, name="mem_final_ln")
            rnn_out = jnp.swapaxes(x_bt, 0, 1)  # (T, B, D)
            new_hidden = _update_ring_cache(
                carry,
                new_rnn_h,
                jnp.stack(k_news, axis=0),
                jnp.stack(v_news, axis=0),
                ep_bt,
                st_bt,
                final_ep,
                final_st,
            )

        # 6. Policy heads (orthogonal 0.01 per head; output logits strictly float32)
        if self.use_simba:
            actor_hidden = _SimBaResidualBlock(
                features=self.hidden_size,
                expansion=self.simba_expansion,
                dtype=dt,
                use_rmsnorm=self.use_rmsnorm,
                use_bias=self.use_bias,
                name="simba_actor_block",
            )(rnn_out)
            actor_hidden = (
                _RMSNorm(dtype=dt)(actor_hidden)
                if self.use_rmsnorm
                else nn.LayerNorm(dtype=dt, param_dtype=jnp.float32)(actor_hidden)
            ).astype(jnp.float32)
        else:
            actor_hidden = nn.Dense(
                self.hidden_size,
                use_bias=self.use_bias,
                dtype=dt,
                param_dtype=jnp.float32,
                kernel_init=orthogonal(np.sqrt(2.0)),
                bias_init=constant(0.0),
            )(rnn_out)
            actor_hidden = nn.relu(actor_hidden).astype(jnp.float32)
        head_logits = tuple(
            nn.Dense(
                dim,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                kernel_init=orthogonal(0.01),
                bias_init=constant(0.0),
                name=f"policy_head_{i}",
            )(actor_hidden)
            for i, dim in enumerate(self.action_dims)
        )
        pi = MultiCategorical(logits=head_logits)

        # 7. Value head (orthogonal 1.0; output strictly float32)
        if self.use_simba:
            critic_hidden = _SimBaResidualBlock(
                features=self.hidden_size,
                expansion=self.simba_expansion,
                dtype=dt,
                use_rmsnorm=self.use_rmsnorm,
                use_bias=self.use_bias,
                name="simba_critic_block",
            )(rnn_out)
            critic_hidden = (
                _RMSNorm(dtype=dt)(critic_hidden)
                if self.use_rmsnorm
                else nn.LayerNorm(dtype=dt, param_dtype=jnp.float32)(critic_hidden)
            ).astype(jnp.float32)
        else:
            critic_hidden = nn.Dense(
                self.hidden_size,
                dtype=dt,
                param_dtype=jnp.float32,
                kernel_init=orthogonal(np.sqrt(2.0)),
                bias_init=constant(0.0),
            )(rnn_out)
            critic_hidden = nn.relu(critic_hidden).astype(jnp.float32)
        critic = nn.Dense(
            1,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
            name="value_head",
        )(critic_hidden)
        value = jnp.squeeze(critic, axis=-1)

        return new_hidden, pi, value


__all__ = [
    "ACTION_HEAD_NAMES",
    "ActorCriticRNN",
    "MemoryCarry",
    "MultiCategorical",
    "ScannedRNN",
    "symexp",
    "symlog",
]
