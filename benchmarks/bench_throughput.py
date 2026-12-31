#!/usr/bin/env python3
"""Unified single-node GH200 throughput benchmark for the JaxLand blogpost.

Measures all 5 apples-to-apples curves on the EXACT SAME Grace Hopper node
(72-core NVIDIA Grace CPU + 1x NVIDIA GH200 96GB GPU):
  1. env_cpu           : Environment (JAX CPU, 72-core Grace CPU, no CUDA FFI)
  2. env_pure_jax_gpu  : Environment (Pure JAX GPU, no CUDA FFI)
  3. env_cuda          : Environment (JAX + CUDA FFI, full 16-obj capacity)
  4. ppo_rnn           : RNN PPO (SimBa-RNN BF16 ep=2, B=64 up to VRAM limit)
  5. ppo_transformer   : Transformer PPO (5M, GQA, B=64 up to VRAM limit)

Every batch size runs in a clean isolated subprocess so OOM at the top end never
corrupts VRAM or aborts subsequent curves. Writes incremental JSON after each point.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


OUT_JSON = Path(os.environ.get("BENCH_OUT_JSON", "outputs/bench_gh200_blog_sps.json"))
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)


def _save(data: dict[str, Any]) -> None:
    OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _run_subproc(code: str, env_overrides: dict[str, str], timeout_s: int = 300) -> dict[str, Any] | None:
    env = dict(os.environ)
    env.update(env_overrides)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        print(f"    TIMEOUT ({timeout_s}s)", flush=True)
        return None
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-4:]
        print(f"    FAILED rc={proc.returncode}: {' | '.join(err_tail)}", flush=True)
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    print(f"    NO RESULT_JSON in stdout", flush=True)
    return None


def bench_env_one(b: int, n_steps: int, repeats: int, mode: str) -> float | None:
    """mode in {'cpu', 'pure_jax_gpu', 'cuda'}."""
    env_ov: dict[str, str] = {}
    if mode == "cpu":
        env_ov["JAX_PLATFORMS"] = "cpu"
        env_ov["XLAND_USE_CUDA_PHYSICS"] = "0"
        env_ov["XLAND_USE_CUDA_RENDERER"] = "0"
        env_ov["XLAND_USE_CUDA_LOS"] = "0"
        env_ov["XLA_FLAGS"] = "--xla_force_host_platform_device_count=1"
    elif mode == "pure_jax_gpu":
        env_ov["JAX_PLATFORMS"] = "cuda"
        env_ov["XLAND_USE_CUDA_PHYSICS"] = "0"
        env_ov["XLAND_USE_CUDA_RENDERER"] = "0"
        env_ov["XLAND_USE_CUDA_LOS"] = "0"
    elif mode == "cuda":
        env_ov["JAX_PLATFORMS"] = "cuda"
        env_ov["XLAND_USE_CUDA_PHYSICS"] = "1"
        env_ov["XLAND_USE_CUDA_RENDERER"] = "1"
        env_ov["XLAND_USE_CUDA_LOS"] = "1"

    code = f"""
import json, time
import jax, jax.numpy as jnp
from xland_jax.config import EnvConfig, RenderConfig
from xland_jax.env import XLandEnv
from xland_jax.tasks import get_probe_task

b = {b}
n_steps = {n_steps}
repeats = {repeats}
cfg = EnvConfig(render=RenderConfig(shadows=False))
env = XLandEnv(cfg, backend="jax")
task = get_probe_task("antimatter", cfg=cfg)
v_reset = jax.jit(jax.vmap(lambda r, t: env.reset_episode(r, task=t)))
v_step = jax.jit(jax.vmap(env.step))
v_reset_trial = jax.jit(jax.vmap(env.reset_trial))

def _scan_fn(state0, actions, rng_steps):
    def _body(st, inp):
        act, k_step = inp
        nst, obs, rew, done, _ = v_step(st, act)
        rst, _ = v_reset_trial(nst, k_step)
        st_out = jax.tree_util.tree_map(
            lambda r, n: jnp.where(done.reshape((done.shape[0],) + (1,) * (r.ndim - 1)), r, n),
            rst, nst
        )
        return st_out, (obs.rgb[:, 0, 0, 0], rew)
    return jax.lax.scan(_body, state0, (actions, rng_steps))

j_scan = jax.jit(_scan_fn)
tasks_b = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x[None, ...], (b,) + x.shape), task)
st0, _ = v_reset(jax.random.split(jax.random.PRNGKey(100 + b), b), tasks_b)
jax.block_until_ready(st0)
k_act = jax.random.split(jax.random.PRNGKey(200 + b), 6)
acts = jnp.stack([jax.random.randint(k_act[i], (n_steps, b), 0, cfg.action_dims[i], dtype=jnp.int32) for i in range(6)], axis=-1)
rng_s = jax.random.split(jax.random.PRNGKey(300 + b), n_steps * b).reshape((n_steps, b, 2))
jax.block_until_ready((acts, rng_s))

st_w, _ = j_scan(st0, acts, rng_s)
jax.block_until_ready(st_w)
times = []
for _ in range(repeats):
    t0 = time.perf_counter()
    st_w, _ = j_scan(st_w, acts, rng_s)
    jax.block_until_ready(st_w)
    times.append(time.perf_counter() - t0)
sps = (b * n_steps) / max(times)
print("RESULT_JSON:" + json.dumps({{"sps": round(float(sps), 1), "dt_max": round(float(max(times)), 4), "dev": str(jax.devices()[0])}}))
"""
    res = _run_subproc(code, env_ov, timeout_s=240)
    return float(res["sps"]) if res else None


def bench_ppo_rnn_one(b: int) -> float | None:
    chunk_u = 4 if b <= 1024 else 2
    code = f"""
import json, time
import jax
from agents.ppo_rnn import PPOConfig, make_train_chunked

b = {b}
num_steps = 64
chunk_u = {chunk_u}
cfg = PPOConfig(
    probe="antimatter",
    shadows=False,
    force_single_trial=True,
    num_envs=b,
    num_steps=num_steps,
    total_timesteps=b * num_steps * (chunk_u * 4),
    hidden_size=256,
    cnn_features=128,
    prop_features=64,
    use_simba=True,
    simba_expansion=2,
    contiguous_minibatches=True,
    batch_norm_adv=True,
    adv_norm_eps=0.001,
    update_epochs=2,
    num_minibatches=4,
    use_bf16=True,
    use_bf16_activations=True,
    wandb_mode="disabled",
    eval_gif_end=False,
)
init_fn, chunk_fn, _ = make_train_chunked(cfg, chunk_size=chunk_u)
rs = init_fn(jax.random.PRNGKey(0))
jax.block_until_ready(rs)
rs, _ = chunk_fn(rs)
jax.block_until_ready(rs)
times = []
for _ in range(2):
    t0 = time.perf_counter()
    rs, _ = chunk_fn(rs)
    jax.block_until_ready(rs)
    times.append(time.perf_counter() - t0)
sps = (b * num_steps * chunk_u) / max(times)
print("RESULT_JSON:" + json.dumps({{"sps": round(float(sps), 1), "dt_max": round(float(max(times)), 4)}}))
"""
    res = _run_subproc(code, {"JAX_PLATFORMS": "cuda"}, timeout_s=300)
    return float(res["sps"]) if res else None


def bench_ppo_transformer_one(b: int) -> float | None:
    # Keep ~16 envs/minibatch for clean throughput scaling (min 4 minibatches)
    mb = max(4, b // 16)
    out_dir = f"/tmp/bench_gh200_tr_b{b}"
    code = f"""
import json, pathlib
from agents.ppo_meta import PPOMetaConfig, run_ppo_meta_training

b = {b}
mb = {mb}
out_dir = pathlib.Path({out_dir!r})
cfg = PPOMetaConfig(
    tier="d3_hard",
    size="5m",
    arch_mode="separate_trunks",
    value_loss_type="mse",
    gate_type="residual",
    ffn_type="swiglu",
    use_rmsnorm=True,
    use_bias=False,
        depth_scale_residual="completep",
    num_envs=b,
    num_steps=600,
    num_minibatches=mb,
    grad_accum_steps=1,
    update_epochs=2,
    train_pool_size=2048,
    eval_pool_size=32,
    pool_refresh_steps=0,
    eval_interval_updates=9999,
    log_interval_updates=1,
    total_timesteps=b * 600 * 5,
    output_dir=str(out_dir),
    run_name=f"bench_gh200_tr_b{{b}}",
    wandb_mode="disabled",
)
res = run_ppo_meta_training(cfg)
# Read exact steady-state SPS (excludes compile update 1)
metrics_p = out_dir / "metrics.jsonl"
steady_sps = None
if metrics_p.exists():
    lines = [json.loads(ln) for ln in metrics_p.read_text().splitlines() if ln.strip()]
    if lines and "steady_sps" in lines[-1]:
        steady_sps = float(lines[-1]["steady_sps"])
if steady_sps is None or steady_sps <= 0:
    steady_sps = float(res["env_steps"]) / max(float(res.get("train_wall_s", 1.0)), 1e-6)
print("RESULT_JSON:" + json.dumps({{"sps": round(steady_sps, 1)}}))
"""
    res = _run_subproc(code, {"JAX_PLATFORMS": "cuda"}, timeout_s=420)
    return float(res["sps"]) if res else None


def main() -> int:
    data: dict[str, Any] = {
        "hardware": {
            "host": os.uname().nodename,
            "arch": os.uname().machine,
            "cpu_count": os.cpu_count(),
        },
        "env_cpu": {},
        "env_pure_jax_gpu": {},
        "env_cuda": {},
        "ppo_rnn": {},
        "ppo_transformer_5m": {},
    }
    _save(data)

    print("=== 1. Environment (JAX CPU, Grace 72-core) ===", flush=True)
    for b in [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]:
        n_st = 8 if b <= 256 else (4 if b <= 1024 else 2)
        sps = bench_env_one(b, n_steps=n_st, repeats=2, mode="cpu")
        if sps is None:
            break
        data["env_cpu"][str(b)] = sps
        _save(data)
        print(f"  [env_cpu] B={b:5d} | {sps:10.1f} SPS", flush=True)

    print("\n=== 2. Environment (Pure JAX GPU, no CUDA FFI) ===", flush=True)
    for b in [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]:
        sps = bench_env_one(b, n_steps=16, repeats=2, mode="pure_jax_gpu")
        if sps is None:
            break
        data["env_pure_jax_gpu"][str(b)] = sps
        _save(data)
        print(f"  [env_pure_jax_gpu] B={b:5d} | {sps:10.1f} SPS", flush=True)

    print("\n=== 3. Environment (JAX + CUDA FFI, 16-obj) ===", flush=True)
    for b in [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]:
        sps = bench_env_one(b, n_steps=32 if b <= 8192 else 16, repeats=3, mode="cuda")
        if sps is None:
            break
        data["env_cuda"][str(b)] = sps
        _save(data)
        print(f"  [env_cuda] B={b:5d} | {sps:10.1f} SPS", flush=True)

    print("\n=== 4. RNN PPO (JAX + CUDA) ===", flush=True)
    for b in [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]:
        sps = bench_ppo_rnn_one(b)
        if sps is None:
            break
        data["ppo_rnn"][str(b)] = sps
        _save(data)
        print(f"  [ppo_rnn] B={b:5d} | {sps:10.1f} SPS", flush=True)

    print("\n=== 5. Transformer PPO 5M (JAX + CUDA) ===", flush=True)
    for b in [64, 128, 256, 512, 1024, 2048, 4096]:
        sps = bench_ppo_transformer_one(b)
        if sps is None:
            break
        data["ppo_transformer_5m"][str(b)] = sps
        _save(data)
        print(f"  [ppo_transformer_5m] B={b:5d} | {sps:10.1f} SPS", flush=True)

    print("\nALL DONE ->", OUT_JSON, flush=True)
    print(json.dumps(data, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
