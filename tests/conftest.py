"""Root pytest configuration: persistent JAX compilation cache & CPU thread hygiene.

Uses environment variables *before* JAX initializes so lazy-import tests remain clean
(`xb._backends == {}`), while avoiding redundant XLA recompilations across test runs
and preventing Linux `vm.max_map_count` exhaustion on high-core-count CPU hosts.
"""

from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CACHE_DIR = _REPO_ROOT / ".jax_cache"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_CACHE_DIR))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0.5")

# Cap XLA CPU eigen/intra-op threads on high-core hosts (e.g., 256-core login nodes)
# so running full CPU pytest in one process does not exhaust vm.max_map_count.
if os.environ.get("JAX_PLATFORMS", "").lower() == "cpu":
    existing_xla = os.environ.get("XLA_FLAGS", "")
    if "xla_cpu_multi_thread_eigen" not in existing_xla:
        os.environ["XLA_FLAGS"] = (
            f"{existing_xla} --xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
        ).strip()
