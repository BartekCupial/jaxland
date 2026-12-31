"""Browser-based FastAPI + WebSocket human gameplay UI for XLand 2.0."""

from __future__ import annotations

from typing import Any


def __getattr__(name: str) -> Any:
    if name in ("PlayConfig", "PlayEngine", "app", "create_app", "main"):
        from xland_jax.play import server

        return getattr(server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = ["PlayConfig", "PlayEngine", "app", "create_app", "main"]
