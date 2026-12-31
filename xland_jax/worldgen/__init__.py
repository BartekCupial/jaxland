"""Procedural 3D world topology generation, greedy meshing, and reachability BFS."""

from __future__ import annotations

from xland_jax.worldgen.greedy_mesh import TerrainMesh, greedy_mesh_terrain
from xland_jax.worldgen.reachability import (
    cell_to_world_pos,
    compute_reachability,
    compute_reachability_matrix,
    is_pos_reachable,
    world_pos_to_cell,
)
from xland_jax.worldgen.topology import generate_topology

__all__ = [
    "TerrainMesh",
    "cell_to_world_pos",
    "compute_reachability",
    "compute_reachability_matrix",
    "generate_topology",
    "greedy_mesh_terrain",
    "is_pos_reachable",
    "world_pos_to_cell",
]
