"""Verify multi-device jax.pmap training in agents/meta_rl.py (tested on 4 host CPU devices)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_pmap_four_devices_e2e(tmp_path: Path) -> None:
    """Run a tiny 4-device pmap Meta-RL training step in a subprocess with 4 virtual CPU devices."""
    out_dir = tmp_path / "pmap_4dev_test"
    code = f"""
import json
from pathlib import Path
import jax
import numpy as np
from agents.meta_rl import MetaRLConfig, run_meta_rl_training

assert jax.device_count() == 4, f"Expected 4 virtual CPU devices, got {{jax.device_count()}}"
cfg = MetaRLConfig(
    meta_suite="meta_r1",
    num_trials=2,
    trial_steps=4,
    train_pool_size=4,
    eval_pool_size=2,
    eval_test_trials=2,
    num_envs=8,           # 2 envs/device across 4 devices
    num_steps=4,
    total_timesteps=96,   # 3 updates (batch=32): exercises compile chunk + loop chunk + checkpoint
    update_epochs=1,
    num_minibatches=2,    # mb_sz = 1/dev
    hidden_size=16,
    cnn_features=16,
    prop_features=16,
    visual_encoder="nature",
    rule_encoder="mean",
    memory_type="gru",
    use_bf16=False,
    use_bf16_activations=False,
    eval_interval_updates=1,
    skip_final_eval=True,
    output_dir={str(out_dir)!r},
    run_name="pmap_4dev_test",
    wandb_mode="disabled",
)
summ = run_meta_rl_training(cfg)
assert summ["num_devices"] == 4, summ
assert summ["nan_count"] == 0, summ
assert (Path({str(out_dir)!r}) / "params.msgpack").exists()
assert (Path({str(out_dir)!r}) / "summary.json").exists()
print("PMAP_4DEV_OK", summ["num_devices"], summ["total_steps"])
"""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["JAX_COMPILATION_CACHE_DIR"] = ""
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "PMAP_4DEV_OK 4" in res.stdout, res.stdout
