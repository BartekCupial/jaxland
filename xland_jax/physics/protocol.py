"""PhysicsBackend structural protocol for XLand 2.0 JAX environments."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import jax

from xland_jax.config import EnvConfig
from xland_jax.types import PhysicsState, TaskSpec


@runtime_checkable
class PhysicsBackend(Protocol):
    """Protocol implemented by all XLand 2.0 physics backends (e.g., MJX, pure-JAX).

    Entity Indexing Convention (for 25x25 contact/distance matrices):
        - Indices ``0 .. cfg.max_objects - 1`` (``0..23``): dynamic object pool slots
          (default layout: ``0..6`` Cubes, ``7..13`` Spheres, ``14..18`` Pyramids, ``19..23`` Walls).
        - Index ``cfg.max_objects`` (``24``): ``player_0`` (single-agent core; co-players
          would append at ``25+`` in future multi-agent extensions).
    """

    def init_physics(
        self,
        task: TaskSpec,
        cfg: EnvConfig,
    ) -> PhysicsState:
        """Initialize ``PhysicsState`` from a ``TaskSpec`` at episode or trial reset.

        Args:
            task: Static task specification containing ``topology`` and ``init_obj_*``.
            cfg: Frozen environment configuration.

        Returns:
            Initialized ``PhysicsState`` with ``player_pos`` at ``task.topology.spawn_pos[None, :]``,
            zero velocities, active objects at ``task.init_obj_pos``, inactive slots parked outside
            the arena (e.g., ``z = -50.0``), identity ``[1, 0, 0, 0]`` quaternions, and an opaque
            ``jax.jit``/``jax.vmap``-compatible ``backend_state``.
        """
        ...

    def step_physics(
        self,
        physics_state: PhysicsState,
        task: TaskSpec,
        obj_active: jax.Array,
        obj_frozen: jax.Array,
        player_yaw: jax.Array,
        player_pitch: jax.Array,
        action: jax.Array,
        held_obj_idx: jax.Array,
        cfg: EnvConfig,
    ) -> tuple[PhysicsState, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Advance physics by ``cfg.physics_substeps`` ticks at ``cfg.dt_physics``.

        Args:
            physics_state: Current physics state prior to the agent step.
            task: Static task topology and slot shape assignments.
            obj_active: ``bool (24,)`` active object slot mask.
            obj_frozen: ``bool (24,)`` frozen immobile object slot mask.
            player_yaw: ``float32 ()`` player yaw angle in radians.
            player_pitch: ``float32 ()`` player pitch angle in radians.
            action: ``int32 (6,)`` discrete action indices
                ``[move_fb, move_lr, turn_yaw, look_pitch, jump, interact]``.
            held_obj_idx: ``int32 ()`` currently held slot index (``-1`` if none).
            cfg: Frozen environment configuration.

        Returns:
            5-tuple ``(new_physics_state, new_held_obj_idx, hand_distance, hand_force, contact_dist_matrix)``:
                - ``new_physics_state``: Updated ``PhysicsState`` (inactive slots parked with zero vel;
                  frozen objects remain immobile with zero vel).
                - ``new_held_obj_idx``: ``int32 ()`` updated held slot index (``-1`` if none).
                - ``hand_distance``: ``float32 ()`` distance to held object normalized by ``cfg.max_reach``
                  (``0.0`` when ``new_held_obj_idx == -1``).
                - ``hand_force``: ``float32 ()`` PD-spring grip force magnitude normalized by
                  ``cfg.max_grip_force`` (``0.0`` when ``new_held_obj_idx == -1``).
                - ``contact_dist_matrix``: ``float32 (25, 25)`` symmetric surface-to-surface distance
                  matrix in meters (``<= 0.001`` indicates touching). Diagonal ``i == j`` and inactive
                  pairs MUST be set to a large finite positive sentinel (e.g., ``1e6``, never ``0.0``,
                  ``NaN``, or ``inf``).
        """
        ...

    def spawn_despawn_objects(
        self,
        physics_state: PhysicsState,
        despawn_mask: jax.Array,
        spawn_mask: jax.Array,
        spawn_pos: jax.Array,
        spawn_quat: jax.Array,
    ) -> PhysicsState:
        """Synchronize physics buffers after production rules despawn and/or spawn objects.

        Args:
            physics_state: Current ``PhysicsState``.
            despawn_mask: ``bool (24,)`` slots to remove from the arena (park and zero velocities).
            spawn_mask: ``bool (24,)`` slots to activate/teleport into the arena. If both
                ``despawn_mask[i]`` and ``spawn_mask[i]`` are True, spawn takes precedence after
                clearing velocity.
            spawn_pos: ``float32 (24, 3)`` target world positions ``[x, y, z]``.
            spawn_quat: ``float32 (24, 4)`` target orientations ``[w, x, y, z]``.

        Returns:
            Updated ``PhysicsState`` with synchronized ``obj_pos``, ``obj_quat``, ``obj_vel``,
            ``obj_angvel``, and ``backend_state``.
        """
        ...

    def get_object_distances(
        self,
        physics_state: PhysicsState,
        obj_active: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute entity-pair surface and center-to-center distance matrices.

        Args:
            physics_state: Current ``PhysicsState``.
            obj_active: ``bool (24,)`` active object slot mask.

        Returns:
            2-tuple ``(surface_dist_matrix, center_dist_matrix)``, each ``float32 (25, 25)`` in meters
            with indices ``0..23`` for objects and ``24`` for ``player_0``. Diagonal ``i == j`` and
            inactive pairs MUST be set to a finite positive sentinel ``1e6``.
        """
        ...


__all__ = ["PhysicsBackend"]
