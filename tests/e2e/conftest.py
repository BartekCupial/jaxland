"""Pytest configuration and lazy M2-M5 fixtures for XLand 2.0 JAX E2E tests."""

from __future__ import annotations

import importlib
import importlib.util
import socket
import threading
import time
from typing import Iterator

import pytest

from xland_jax.config import EnvConfig
from xland_jax.physics import PhysicsBackend


def pytest_configure(config: pytest.Config) -> None:
    """Register E2E tier and feature markers without touching pyproject.toml."""
    config.addinivalue_line(
        "markers",
        "tier1: Tier 1 category-partition feature coverage tests",
    )
    config.addinivalue_line(
        "markers",
        "tier2: Tier 2 boundary value and corner case tests",
    )
    config.addinivalue_line(
        "markers",
        "tier3: Tier 3 pairwise cross-feature combination tests",
    )
    config.addinivalue_line(
        "markers",
        "tier4: Tier 4 real-world workload E2E tests",
    )
    config.addinivalue_line(
        "markers",
        "feature(name): Feature inventory tag (F1..F10)",
    )


@pytest.fixture(scope="session")
def env_cfg() -> EnvConfig:
    return EnvConfig()


@pytest.fixture(scope="session")
def env_mod():
    import xland_jax.env as mod

    return mod


@pytest.fixture(scope="session")
def xland_env(env_mod, env_cfg: EnvConfig):
    return env_mod.XLandEnv(env_cfg)


@pytest.fixture(scope="session")
def physics_backend(env_cfg: EnvConfig) -> PhysicsBackend:
    import xland_jax.physics as phys_pkg

    for factory_name in ("create_physics_backend", "get_backend", "default_backend", "make_backend"):
        factory = getattr(phys_pkg, factory_name, None)
        if callable(factory):
            try:
                backend = factory()
            except TypeError:
                backend = factory(env_cfg)
            assert isinstance(backend, PhysicsBackend)
            return backend

    for mod_name in ("xland_jax.physics.jax_backend", "xland_jax.physics.mjx_backend"):
        if importlib.util.find_spec(mod_name) is not None:
            mod = importlib.import_module(mod_name)
            for attr in dir(mod):
                obj = getattr(mod, attr)
                if isinstance(obj, type) and not attr.startswith("_"):
                    inst = None
                    try:
                        inst = obj()
                    except TypeError:
                        try:
                            inst = obj(env_cfg)
                        except TypeError:
                            continue
                    if isinstance(inst, PhysicsBackend):
                        return inst
            raise AssertionError(f"{mod_name} has no PhysicsBackend implementation class")

    # Fail loudly with ModuleNotFoundError when no physics backend exists yet.
    importlib.import_module("xland_jax.physics.mjx_backend")
    raise AssertionError("unreachable")


@pytest.fixture(scope="session")
def renderer_mod():
    import xland_jax.renderer as mod

    return mod


@pytest.fixture(scope="session")
def worldgen_mod():
    import xland_jax.worldgen as mod

    return mod


@pytest.fixture(scope="session")
def rules_mod():
    import xland_jax.rules as mod

    return mod


@pytest.fixture(scope="session")
def tasks_mod():
    import xland_jax.tasks as mod

    return mod


@pytest.fixture(scope="session")
def play_server_mod():
    import xland_jax.play.server as mod

    return mod


@pytest.fixture(scope="function")
def live_webui_url(play_server_mod) -> Iterator[str]:
    """Launch the FastAPI/ASGI Web UI on an ephemeral 127.0.0.1 port."""
    import uvicorn

    app = getattr(play_server_mod, "app", None)
    if app is None and callable(getattr(play_server_mod, "create_app", None)):
        app = play_server_mod.create_app()
    assert app is not None, "xland_jax.play.server must expose `app` or `create_app()`"

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    port = sock.getsockname()[1]

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10.0
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("uvicorn server exited before starting")
            if time.monotonic() > deadline:
                raise TimeoutError("uvicorn server did not start within 10s")
            time.sleep(0.02)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        sock.close()
