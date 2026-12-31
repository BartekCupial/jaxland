"""Lazy XLA FFI loader and wrapper for the fused CUDA SMEM raytracer.

Zero eager JAX initialization at import time: the shared library is compiled
(if needed) and registered with ``jax.ffi`` lazily only on first GPU call.
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any

import jax
import jax.ffi as ffi
import jax.numpy as jnp
import numpy as np

from xland_jax.config import EnvConfig, RenderConfig
from xland_jax.types import WorldTopology

_LOGGER = logging.getLogger(__name__)

_MAX_CUDA_BOXES = 64
_MAX_CUDA_RAMPS = 32
_MAX_CUDA_OBJS = 32
_TARGET_NAME = "xland_render_rgb_cuda"
_SEE_TARGET_NAME = "xland_compute_see_matrix_cuda"

_LOCK = threading.Lock()
_REGISTERED = False
_LOAD_FAILED = False
_LIB_HANDLE: ctypes.CDLL | None = None


def _paths() -> tuple[Path, Path]:
    here = Path(__file__).resolve().parent
    return here / "cuda_raytracer.cu", here / "_cuda_raytracer.so"


def build_cuda_raytracer(*, force: bool = False, arch: str = "sm_80") -> Path:
    """Compile ``cuda_raytracer.cu`` into ``_cuda_raytracer.so`` via ``nvcc``."""
    cu_path, so_path = _paths()
    if not force and so_path.exists() and so_path.stat().st_mtime >= cu_path.stat().st_mtime:
        return so_path

    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not Path(nvcc).exists():
        raise FileNotFoundError("nvcc not found; cannot compile CUDA FFI raytracer.")

    inc_dir = ffi.include_dir()
    tmp_so = so_path.with_suffix(f".tmp.{os.getpid()}.so")
    base_cmd = [
        nvcc,
        "-O3",
        "--use_fast_math",
        "-std=c++17",
        f"-arch={arch}",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        f"-I{inc_dir}",
        str(cu_path),
        "-o",
        str(tmp_so),
    ]
    # Statically link libstdc++ so Conda's bundled older libstdc++.so.6 cannot
    # break ctypes.CDLL loading with GLIBCXX version mismatches; fall back if
    # static libstdc++ is unavailable on the host.
    static_cmd = [*base_cmd[:-2], "-Xcompiler", "-static-libstdc++", *base_cmd[-2:]]
    try:
        try:
            subprocess.run(static_cmd, check=True)
        except subprocess.CalledProcessError:
            _LOGGER.warning(
                "nvcc failed with -static-libstdc++; retrying CUDA raytracer build with dynamic libstdc++."
            )
            subprocess.run(base_cmd, check=True)
        os.replace(tmp_so, so_path)
    finally:
        if tmp_so.exists():
            tmp_so.unlink(missing_ok=True)
    return so_path


def _ensure_registered() -> bool:
    """Lazily load and register the CUDA FFI target on first GPU render call."""
    global _REGISTERED, _LOAD_FAILED, _LIB_HANDLE
    if _REGISTERED:
        return True
    if _LOAD_FAILED:
        return False
    with _LOCK:
        if _REGISTERED:
            return True
        if _LOAD_FAILED:
            return False
        try:
            so_path = build_cuda_raytracer(force=False)
            lib = ctypes.CDLL(str(so_path))
            fn = getattr(lib, _TARGET_NAME)
            ffi.register_ffi_target(
                _TARGET_NAME,
                ffi.pycapsule(fn),
                platform="CUDA",
            )
            fn_see = getattr(lib, _SEE_TARGET_NAME)
            ffi.register_ffi_target(
                _SEE_TARGET_NAME,
                ffi.pycapsule(fn_see),
                platform="CUDA",
            )
            _LIB_HANDLE = lib
            _REGISTERED = True
            return True
        except Exception as exc:
            _LOGGER.warning(
                "Failed to compile/register CUDA FFI raytracer; falling back to pure JAX: %s",
                exc,
            )
            _LOAD_FAILED = True
            return False


def is_cuda_renderer_enabled() -> bool:
    """Return True if CUDA FFI raytracing is enabled via env var and active GPU backend."""
    flag = os.environ.get("XLAND_USE_CUDA_RENDERER", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    try:
        # Check active default backend without forcing CPU fallback errors
        backend = jax.default_backend()
    except Exception:
        return False
    if backend != "gpu":
        return False
    return _ensure_registered()


def is_cuda_los_enabled() -> bool:
    """Return True if CUDA FFI ``compute_see_matrix`` is enabled and active backend is GPU."""
    raw = os.environ.get("XLAND_USE_CUDA_LOS")
    if raw is None:
        raw = os.environ.get("XLAND_USE_CUDA_RENDERER", "1")
    flag = raw.strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    try:
        backend = jax.default_backend()
    except Exception:
        return False
    if backend != "gpu":
        return False
    return _ensure_registered()


def can_use_cuda_renderer(
    topology: WorldTopology,
    obj_pos: jax.Array,
    show_crosshair: bool | jax.Array,
) -> bool:
    """Return True when scene dimensions fit CUDA SMEM limits and GPU FFI is available."""
    if not is_cuda_renderer_enabled():
        return False
    n_boxes = int(topology.box_pos.shape[0])
    n_ramps = int(topology.ramp_pos.shape[0])
    n_objs = int(obj_pos.shape[0])
    if n_boxes > _MAX_CUDA_BOXES or n_ramps > _MAX_CUDA_RAMPS or n_objs > _MAX_CUDA_OBJS:
        return False
    return True


def can_use_cuda_los(
    topology: WorldTopology,
    obj_pos: jax.Array,
) -> bool:
    """Return True when scene dimensions fit CUDA SMEM limits and GPU LOS FFI is available."""
    if not is_cuda_los_enabled():
        return False
    n_boxes = int(topology.box_pos.shape[0])
    n_ramps = int(topology.ramp_pos.shape[0])
    n_objs = int(obj_pos.shape[0])
    if n_boxes > _MAX_CUDA_BOXES or n_ramps > _MAX_CUDA_RAMPS or n_objs > _MAX_CUDA_OBJS:
        return False
    return True


def render_rgb_cuda(
    topology: WorldTopology,
    obj_pos: jax.Array,
    obj_quat: jax.Array,
    obj_shape: jax.Array,
    obj_color: jax.Array,
    obj_active: jax.Array,
    player_pos: jax.Array,
    player_yaw: float | jax.Array,
    player_pitch: float | jax.Array,
    height: int = 72,
    width: int = 96,
    shadows: bool | jax.Array = True,
    held_obj_idx: int | jax.Array = -1,
    *,
    cfg: RenderConfig | None = None,
    env_cfg: EnvConfig | None = None,
) -> jax.Array:
    """Render first-person RGB ``uint8 (height, width, 3)`` using the fused CUDA FFI kernel."""
    if not _ensure_registered():
        raise RuntimeError("CUDA FFI raytracer could not be compiled/registered.")

    r_cfg = cfg if cfg is not None else RenderConfig()
    e_cfg = env_cfg if env_cfg is not None else EnvConfig()

    box_pos = jnp.asarray(topology.box_pos, dtype=jnp.float32)
    box_size = jnp.asarray(topology.box_size, dtype=jnp.float32)
    box_color = jnp.asarray(topology.box_color, dtype=jnp.float32)
    box_active = jnp.asarray(topology.box_active, dtype=jnp.bool_)

    ramp_pos = jnp.asarray(topology.ramp_pos, dtype=jnp.float32)
    ramp_yaw = jnp.asarray(topology.ramp_yaw, dtype=jnp.float32)
    ramp_size = jnp.asarray(topology.ramp_size, dtype=jnp.float32)
    ramp_color = jnp.asarray(topology.ramp_color, dtype=jnp.float32)
    ramp_active = jnp.asarray(topology.ramp_active, dtype=jnp.bool_)

    o_pos = jnp.asarray(obj_pos, dtype=jnp.float32)
    o_quat = jnp.asarray(obj_quat, dtype=jnp.float32)
    o_shape = jnp.asarray(obj_shape, dtype=jnp.int32)
    o_color = jnp.asarray(obj_color, dtype=jnp.int32)
    o_active = jnp.asarray(obj_active, dtype=jnp.bool_)

    p_pos = jnp.asarray(player_pos, dtype=jnp.float32).reshape(-1, 3)[0]
    yaw = jnp.asarray(player_yaw, dtype=jnp.float32).reshape(())
    pitch = jnp.asarray(player_pitch, dtype=jnp.float32).reshape(())
    held = jnp.asarray(held_obj_idx, dtype=jnp.int32).reshape(())

    static_shadows = 0 if (isinstance(shadows, bool) and not shadows) else 1
    shadows_arr = jnp.asarray(shadows, dtype=jnp.bool_).reshape(())

    sx, sy, sz = (float(r_cfg.sun_dir[0]), float(r_cfg.sun_dir[1]), float(r_cfg.sun_dir[2]))
    sn = math.sqrt(max(sx * sx + sy * sy + sz * sz, 1e-12))
    sx, sy, sz = sx / sn, sy / sn, sz / sn

    out_type = jax.ShapeDtypeStruct((int(height), int(width), 3), jnp.uint8)
    call = ffi.ffi_call(
        _TARGET_NAME,
        out_type,
        vmap_method="broadcast_all",
    )
    return call(
        box_pos,
        box_size,
        box_color,
        box_active,
        ramp_pos,
        ramp_yaw,
        ramp_size,
        ramp_color,
        ramp_active,
        o_pos,
        o_quat,
        o_shape,
        o_color,
        o_active,
        p_pos,
        yaw,
        pitch,
        held,
        shadows_arr,
        height=np.int32(height),
        width=np.int32(width),
        n_boxes=np.int32(box_pos.shape[0]),
        n_ramps=np.int32(ramp_pos.shape[0]),
        n_objs=np.int32(o_pos.shape[0]),
        eye_height_offset=np.float32(r_cfg.eye_height_offset),
        fov_y_deg=np.float32(r_cfg.fov_y_deg),
        max_ray_distance=np.float32(r_cfg.max_ray_distance),
        tile_size=np.float32(e_cfg.tile_size),
        height_step=np.float32(e_cfg.height_step),
        sun_x=np.float32(sx),
        sun_y=np.float32(sy),
        sun_z=np.float32(sz),
        static_shadows=np.int32(static_shadows),
    )


def compute_see_matrix_cuda(
    topology: WorldTopology,
    obj_pos: jax.Array,
    obj_quat: jax.Array,
    obj_shape: jax.Array,
    obj_active: jax.Array,
    player_pos: jax.Array,
    player_yaw: float | jax.Array,
    player_pitch: float | jax.Array,
    *,
    cfg: EnvConfig | None = None,
) -> jax.Array:
    """Compute ``bool (NO + 1, NO + 1)`` line-of-sight matrix via fused SMEM CUDA FFI."""
    if not _ensure_registered():
        raise RuntimeError("CUDA FFI compute_see_matrix could not be compiled/registered.")

    e_cfg = cfg if cfg is not None else EnvConfig()
    r_cfg = e_cfg.render

    box_pos = jnp.asarray(topology.box_pos, dtype=jnp.float32)
    box_size = jnp.asarray(topology.box_size, dtype=jnp.float32)
    box_active = jnp.asarray(topology.box_active, dtype=jnp.bool_)

    ramp_pos = jnp.asarray(topology.ramp_pos, dtype=jnp.float32)
    ramp_yaw = jnp.asarray(topology.ramp_yaw, dtype=jnp.float32)
    ramp_size = jnp.asarray(topology.ramp_size, dtype=jnp.float32)
    ramp_active = jnp.asarray(topology.ramp_active, dtype=jnp.bool_)

    o_pos = jnp.asarray(obj_pos, dtype=jnp.float32)
    o_quat = jnp.asarray(obj_quat, dtype=jnp.float32)
    o_shape = jnp.asarray(obj_shape, dtype=jnp.int32)
    o_active = jnp.asarray(obj_active, dtype=jnp.bool_)

    p_pos = jnp.asarray(player_pos, dtype=jnp.float32).reshape(-1, 3)[0]
    yaw = jnp.asarray(player_yaw, dtype=jnp.float32).reshape(())
    pitch = jnp.asarray(player_pitch, dtype=jnp.float32).reshape(())

    n_objs = int(o_pos.shape[0])
    n_ent = n_objs + 1
    out_type = jax.ShapeDtypeStruct((n_ent, n_ent), jnp.bool_)
    call = ffi.ffi_call(
        _SEE_TARGET_NAME,
        out_type,
        vmap_method="broadcast_all",
    )
    return call(
        box_pos,
        box_size,
        box_active,
        ramp_pos,
        ramp_yaw,
        ramp_size,
        ramp_active,
        o_pos,
        o_quat,
        o_shape,
        o_active,
        p_pos,
        yaw,
        pitch,
        n_boxes=np.int32(box_pos.shape[0]),
        n_ramps=np.int32(ramp_pos.shape[0]),
        n_objs=np.int32(n_objs),
        eye_height_offset=np.float32(r_cfg.eye_height_offset),
        fov_y_deg=np.float32(r_cfg.fov_y_deg),
        obs_width=np.int32(r_cfg.obs_width),
        obs_height=np.int32(r_cfg.obs_height),
        max_ray_distance=np.float32(r_cfg.max_ray_distance),
    )


__all__ = [
    "build_cuda_raytracer",
    "can_use_cuda_los",
    "can_use_cuda_renderer",
    "compute_see_matrix_cuda",
    "is_cuda_los_enabled",
    "is_cuda_renderer_enabled",
    "render_rgb_cuda",
]
