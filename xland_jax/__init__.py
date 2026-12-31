"""XLand 2.0 in JAX: GPU-vectorized 3D Meta-RL environment."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from xland_jax import config, types
from xland_jax.config import EnvConfig, PoolConfig, RenderConfig
from xland_jax.physics import PhysicsBackend

if TYPE_CHECKING:
    from xland_jax.env import XLandEnv
    from xland_jax.presets import TIER_PRESETS, generate_preset_task, resolve_tier_name
    from xland_jax.tasks import generate_task, get_probe_task, list_probe_tasks
    from xland_jax.worldgen import generate_topology

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "XLandEnv": ("xland_jax.env", "XLandEnv"),
    "TIER_PRESETS": ("xland_jax.presets", "TIER_PRESETS"),
    "generate_preset_task": ("xland_jax.presets", "generate_preset_task"),
    "resolve_tier_name": ("xland_jax.presets", "resolve_tier_name"),
    "generate_task": ("xland_jax.tasks", "generate_task"),
    "generate_task_from_topology": ("xland_jax.tasks", "generate_task_from_topology"),
    "get_probe_task": ("xland_jax.tasks", "get_probe_task"),
    "list_probe_tasks": ("xland_jax.tasks", "list_probe_tasks"),
    "generate_topology": ("xland_jax.worldgen", "generate_topology"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        import importlib

        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = [
    "__version__",
    "EnvConfig",
    "PoolConfig",
    "RenderConfig",
    "PhysicsBackend",
    "XLandEnv",
    "config",
    "types",
    "generate_topology",
    "TIER_PRESETS",
    "generate_preset_task",
    "resolve_tier_name",
    "generate_task",
    "generate_task_from_topology",
    "get_probe_task",
    "list_probe_tasks",
]
