"""Lazy XLA FFI loader and wrappers for fused CUDA SMEM physics & GJK kernels.

Zero eager JAX initialization at import time: the shared library is compiled
(if needed) and registered with ``jax.ffi`` lazily only on first GPU call.
"""

from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path
import shutil
import subprocess
import threading

import jax
import jax.ffi as ffi
import jax.numpy as jnp
import numpy as np

from xland_jax.config import EnvConfig
from xland_jax.types import PhysicsState, TaskSpec

_LOGGER = logging.getLogger(__name__)

_MAX_CUDA_BOXES = 64
_MAX_CUDA_RAMPS = 32
_MAX_CUDA_OBJS_GJK = 32
_MAX_CUDA_OBJS_PHYS = 24

_DIST_TARGET_NAME = "xland_compute_entity_distances_cuda"
_STEP_TARGET_NAME = "xland_step_physics_cuda"

_LOCK = threading.Lock()
_REGISTERED = False
_LOAD_FAILED = False
_LIB_HANDLE: ctypes.CDLL | None = None


def _paths() -> tuple[Path, Path]:
    here = Path(__file__).resolve().parent
    return here / "cuda_physics.cu", here / "_cuda_physics.so"


def build_cuda_physics(*, force: bool = False, arch: str = "sm_80") -> Path:
    """Compile ``cuda_physics.cu`` into ``_cuda_physics.so`` via ``nvcc``."""
    cu_path, so_path = _paths()
    if not force and so_path.exists() and so_path.stat().st_mtime >= cu_path.stat().st_mtime:
        return so_path

    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not Path(nvcc).exists():
        raise FileNotFoundError("nvcc not found; cannot compile CUDA FFI physics.")

    inc_dir = ffi.include_dir()
    tmp_so = so_path.with_suffix(f".tmp.{os.getpid()}.so")
    # Compile WITHOUT --use_fast_math to guarantee exact IEEE-754 GJK & SAT precision.
    base_cmd = [
        nvcc,
        "-O3",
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
                "nvcc failed with -static-libstdc++; retrying CUDA physics build with dynamic libstdc++."
            )
            subprocess.run(base_cmd, check=True)
        os.replace(tmp_so, so_path)
    finally:
        if tmp_so.exists():
            tmp_so.unlink(missing_ok=True)
    return so_path


def _ensure_registered() -> bool:
    """Lazily load and register both CUDA FFI targets on first GPU physics call."""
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
            so_path = build_cuda_physics(force=False)
            lib = ctypes.CDLL(str(so_path))
            for name in (_DIST_TARGET_NAME, _STEP_TARGET_NAME):
                fn = getattr(lib, name)
                ffi.register_ffi_target(
                    name,
                    ffi.pycapsule(fn),
                    platform="CUDA",
                )
            _LIB_HANDLE = lib
            _REGISTERED = True
            return True
        except Exception as exc:
            _LOGGER.warning(
                "Failed to compile/register CUDA FFI physics; falling back to pure JAX: %s",
                exc,
            )
            _LOAD_FAILED = True
            return False


def is_cuda_physics_enabled() -> bool:
    """Return True if CUDA FFI physics is enabled via env var and active GPU backend."""
    flag = os.environ.get("XLAND_USE_CUDA_PHYSICS", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    try:
        backend = jax.default_backend()
    except Exception:
        return False
    if backend != "gpu":
        return False
    return _ensure_registered()


def can_use_cuda_distances(cfg: EnvConfig) -> bool:
    """Return True when entity distance dimensions fit CUDA GJK SMEM limits."""
    if not is_cuda_physics_enabled():
        return False
    if cfg.max_objects <= 0 or cfg.max_objects > _MAX_CUDA_OBJS_GJK:
        return False
    return True


def can_use_cuda_step_physics(cfg: EnvConfig) -> bool:
    """Return True when scene dimensions fit CUDA physics SMEM limits."""
    if not is_cuda_physics_enabled():
        return False
    if cfg.num_players != 1:
        return False
    if cfg.max_objects <= 0 or cfg.max_objects > _MAX_CUDA_OBJS_PHYS:
        return False
    if cfg.max_terrain_boxes > _MAX_CUDA_BOXES or cfg.max_ramps > _MAX_CUDA_RAMPS:
        return False
    return True


def compute_entity_distances_cuda(
    player_pos: jax.Array,
    obj_pos: jax.Array,
    obj_quat: jax.Array,
    obj_active: jax.Array,
    cfg: EnvConfig,
) -> tuple[jax.Array, jax.Array]:
    """Compute exact symmetric ``(N+1, N+1)`` surface & center distance matrices on CUDA."""
    if not _ensure_registered():
        raise RuntimeError("CUDA FFI physics could not be compiled/registered.")

    n_obj = int(cfg.max_objects)
    n_tot = n_obj + 1

    p0 = jnp.asarray(player_pos, dtype=jnp.float32).reshape(-1, 3)[0]
    o_pos = jnp.asarray(obj_pos, dtype=jnp.float32)
    o_quat = jnp.asarray(obj_quat, dtype=jnp.float32)
    o_act = jnp.asarray(obj_active, dtype=jnp.bool_)

    out_types = (
        jax.ShapeDtypeStruct((n_tot, n_tot), jnp.float32),
        jax.ShapeDtypeStruct((n_tot, n_tot), jnp.float32),
    )
    call = ffi.ffi_call(
        _DIST_TARGET_NAME,
        out_types,
        vmap_method="broadcast_all",
    )
    return call(
        p0,
        o_pos,
        o_quat,
        o_act,
        n_objs=np.int32(n_obj),
        n_cubes=np.int32(cfg.pool.num_cubes),
        n_spheres=np.int32(cfg.pool.num_spheres),
        n_pyramids=np.int32(cfg.pool.num_pyramids),
        player_radius=np.float32(cfg.player_radius),
        player_height=np.float32(cfg.player_height),
    )


def step_physics_cuda(
    physics_state: PhysicsState,
    task: TaskSpec,
    obj_active: jax.Array,
    obj_frozen: jax.Array,
    player_yaw: jax.Array,
    player_pitch: jax.Array,
    action: jax.Array,
    held_obj_idx: jax.Array,
    cfg: EnvConfig,
    *,
    micro_substeps: int = 2,
    pgs_iters: int = 5,
) -> tuple[PhysicsState, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run fused CUDA SMEM rigid-body physics step + exact GJK surface distances."""
    if not _ensure_registered():
        raise RuntimeError("CUDA FFI physics could not be compiled/registered.")

    n = int(cfg.max_objects)
    n_tot = n + 1
    topo = task.topology
    n_boxes = int(topo.box_pos.shape[0])
    n_ramps = int(topo.ramp_pos.shape[0])

    prev_grounded = (
        physics_state.backend_state["grounded"]
        if isinstance(physics_state.backend_state, dict)
        and "grounded" in physics_state.backend_state
        else jnp.bool_(True)
    )

    p_pos = jnp.asarray(physics_state.player_pos, dtype=jnp.float32).reshape(-1, 3)[0]
    p_vel = jnp.asarray(physics_state.player_vel, dtype=jnp.float32).reshape(-1, 3)[0]
    o_pos = jnp.asarray(physics_state.obj_pos, dtype=jnp.float32)
    o_quat = jnp.asarray(physics_state.obj_quat, dtype=jnp.float32)
    o_vel = jnp.asarray(physics_state.obj_vel, dtype=jnp.float32)
    o_ang = jnp.asarray(physics_state.obj_angvel, dtype=jnp.float32)
    grd = jnp.asarray(prev_grounded, dtype=jnp.bool_).reshape(())

    bx_pos = jnp.asarray(topo.box_pos, dtype=jnp.float32)
    bx_size = jnp.asarray(topo.box_size, dtype=jnp.float32)
    bx_act = jnp.asarray(topo.box_active, dtype=jnp.bool_)
    rp_pos = jnp.asarray(topo.ramp_pos, dtype=jnp.float32)
    rp_yaw = jnp.asarray(topo.ramp_yaw, dtype=jnp.float32)
    rp_size = jnp.asarray(topo.ramp_size, dtype=jnp.float32)
    rp_act = jnp.asarray(topo.ramp_active, dtype=jnp.bool_)

    o_act = jnp.asarray(obj_active, dtype=jnp.bool_)
    o_frz = jnp.asarray(obj_frozen, dtype=jnp.bool_)
    yaw = jnp.asarray(player_yaw, dtype=jnp.float32).reshape(())
    pitch = jnp.asarray(player_pitch, dtype=jnp.float32).reshape(())
    act = jnp.asarray(action, dtype=jnp.int32).reshape((6,))
    held = jnp.asarray(held_obj_idx, dtype=jnp.int32).reshape(())

    out_types = (
        jax.ShapeDtypeStruct((3,), jnp.float32),
        jax.ShapeDtypeStruct((3,), jnp.float32),
        jax.ShapeDtypeStruct((n, 3), jnp.float32),
        jax.ShapeDtypeStruct((n, 4), jnp.float32),
        jax.ShapeDtypeStruct((n, 3), jnp.float32),
        jax.ShapeDtypeStruct((n, 3), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.bool_),
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.float32),
        jax.ShapeDtypeStruct((n_tot, n_tot), jnp.float32),
    )

    total_ticks = int(cfg.physics_substeps) * int(micro_substeps)
    dt = float(cfg.dt_physics) / float(micro_substeps)
    wx, wy = cfg.arena_size_xy

    call = ffi.ffi_call(
        _STEP_TARGET_NAME,
        out_types,
        vmap_method="broadcast_all",
    )
    (
        out_p_pos,
        out_p_vel,
        out_o_pos,
        out_o_quat,
        out_o_vel,
        out_o_ang,
        out_grd,
        out_held,
        out_h_dist,
        out_h_force,
        out_surf,
    ) = call(
        p_pos,
        p_vel,
        o_pos,
        o_quat,
        o_vel,
        o_ang,
        grd,
        bx_pos,
        bx_size,
        bx_act,
        rp_pos,
        rp_yaw,
        rp_size,
        rp_act,
        o_act,
        o_frz,
        yaw,
        pitch,
        act,
        held,
        n_objs=np.int32(n),
        n_cubes=np.int32(cfg.pool.num_cubes),
        n_spheres=np.int32(cfg.pool.num_spheres),
        n_pyramids=np.int32(cfg.pool.num_pyramids),
        n_boxes=np.int32(n_boxes),
        n_ramps=np.int32(n_ramps),
        total_ticks=np.int32(total_ticks),
        pgs_iters=np.int32(pgs_iters),
        dt=np.float32(dt),
        wx=np.float32(wx),
        wy=np.float32(wy),
        wall_height=np.float32(cfg.wall_height),
        player_radius=np.float32(cfg.player_radius),
        player_height=np.float32(cfg.player_height),
        max_reach=np.float32(cfg.max_reach),
        max_grip_force=np.float32(cfg.max_grip_force),
        eye_height_offset=np.float32(cfg.render.eye_height_offset),
    )

    new_state = PhysicsState(
        player_pos=out_p_pos[None, :],
        player_vel=out_p_vel[None, :],
        obj_pos=out_o_pos,
        obj_quat=out_o_quat,
        obj_vel=out_o_vel,
        obj_angvel=out_o_ang,
        backend_state={"grounded": out_grd},
    )
    return new_state, out_held, out_h_dist, out_h_force, out_surf


__all__ = [
    "build_cuda_physics",
    "can_use_cuda_distances",
    "can_use_cuda_step_physics",
    "compute_entity_distances_cuda",
    "is_cuda_physics_enabled",
    "step_physics_cuda",
]
