"""Physics package, backend implementations, and lazy-import factory."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from xland_jax.physics.protocol import PhysicsBackend

if TYPE_CHECKING:
    from xland_jax.physics.jax_backend import JAXPhysicsBackend
    from xland_jax.physics.mjx_backend import MJXPhysicsBackend


def create_physics_backend(name: str = "jax", **kwargs: Any) -> PhysicsBackend:
    """Instantiate a ``PhysicsBackend`` implementation (``'jax'`` or ``'mjx'``)."""
    key = name.lower()
    if key == "jax":
        from xland_jax.physics.jax_backend import JAXPhysicsBackend

        return JAXPhysicsBackend(**kwargs)
    if key == "mjx":
        from xland_jax.physics.mjx_backend import MJXPhysicsBackend

        return MJXPhysicsBackend(**kwargs)
    raise ValueError(f"Unknown physics backend: {name!r}. Expected 'jax' or 'mjx'.")


def __getattr__(name: str) -> Any:
    if name == "JAXPhysicsBackend":
        from xland_jax.physics.jax_backend import JAXPhysicsBackend

        return JAXPhysicsBackend
    if name == "MJXPhysicsBackend":
        from xland_jax.physics.mjx_backend import MJXPhysicsBackend

        return MJXPhysicsBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = [
    "JAXPhysicsBackend",
    "MJXPhysicsBackend",
    "PhysicsBackend",
    "create_physics_backend",
]
