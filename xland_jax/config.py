"""Static capacity, timing, rendering, and environment configuration contracts."""

from __future__ import annotations

import dataclasses
from dataclasses import field

# --- Static Capacities & Arena Geometry ---
GRID_SIZE: tuple[int, int] = (11, 11)
TILE_SIZE: float = 1.5
HEIGHT_STEP: float = 1.0
MAX_HEIGHT_LEVEL: int = 3

MAX_TERRAIN_BOXES: int = 48
MAX_RAMPS: int = 16
MAX_OBJECTS: int = 24  # 7 cubes + 7 spheres + 5 pyramids + 5 walls
MAX_RULES: int = 16
MAX_SPAWNS_PER_RULE: int = 4

# --- Simulation Frequencies & Timesteps ---
PHYSICS_HZ: float = 30.0
PHYSICS_SUBSTEPS: int = 4
AGENT_HZ: float = 7.5
DT_PHYSICS: float = 1.0 / 30.0
DT_AGENT: float = 4.0 / 30.0

# --- Predicate & Interaction Thresholds ---
TOUCHING_THRESHOLD: float = 0.001  # 1 mm (Appendix A.1)
NEAR_THRESHOLD: float = 1.0        # 1 m (Table A.3)
MAX_REACH: float = 2.5             # m
MAX_GRIP_FORCE: float = 200.0      # N

# --- Action Space Dimensions ---
# (move_fb, move_lr, turn_yaw, look_pitch, jump, interact)
ACTION_DIMS: tuple[int, int, int, int, int, int] = (3, 3, 5, 3, 2, 4)
LAST_ACTION_DIM: int = 10


@dataclasses.dataclass(frozen=True)
class PoolConfig:
    """Static pool capacities and object slot partitioning."""

    num_cubes: int = 7
    num_spheres: int = 7
    num_pyramids: int = 5
    num_walls: int = 5
    max_terrain_boxes: int = MAX_TERRAIN_BOXES
    max_ramps: int = MAX_RAMPS
    max_rules: int = MAX_RULES
    max_spawns_per_rule: int = MAX_SPAWNS_PER_RULE
    num_players: int = 1

    def __post_init__(self) -> None:
        if (
            self.num_cubes < 0
            or self.num_spheres < 0
            or self.num_pyramids < 0
            or self.num_walls < 0
        ):
            raise ValueError("Object pool counts must be non-negative.")
        if self.max_objects <= 0:
            raise ValueError("max_objects must be positive.")
        if self.max_terrain_boxes <= 0:
            raise ValueError("max_terrain_boxes must be positive.")
        if self.max_ramps <= 0:
            raise ValueError("max_ramps must be positive.")
        if self.max_rules <= 0:
            raise ValueError("max_rules must be positive.")
        if self.max_spawns_per_rule <= 0:
            raise ValueError("max_spawns_per_rule must be positive.")
        if self.num_players < 1:
            raise ValueError("num_players must be >= 1.")

    @property
    def max_objects(self) -> int:
        return self.num_cubes + self.num_spheres + self.num_pyramids + self.num_walls

    @property
    def cube_slice(self) -> slice:
        return slice(0, self.num_cubes)

    @property
    def sphere_slice(self) -> slice:
        start = self.num_cubes
        return slice(start, start + self.num_spheres)

    @property
    def pyramid_slice(self) -> slice:
        start = self.num_cubes + self.num_spheres
        return slice(start, start + self.num_pyramids)

    @property
    def wall_slice(self) -> slice:
        start = self.num_cubes + self.num_spheres + self.num_pyramids
        return slice(start, start + self.num_walls)

    def slot_shapes(self) -> tuple[int, ...]:
        """Return tuple of SHAPE_* integer IDs for each slot in the object pool."""
        # SHAPE_CUBE=2, SHAPE_SPHERE=3, SHAPE_PYRAMID=4, SHAPE_WALL=1
        return (
            (2,) * self.num_cubes
            + (3,) * self.num_spheres
            + (4,) * self.num_pyramids
            + (1,) * self.num_walls
        )


@dataclasses.dataclass(frozen=True)
class RenderConfig:
    """Rendering resolutions, camera parameters, and lighting settings."""

    obs_height: int = 72
    obs_width: int = 96
    human_height: int = 600
    human_width: int = 800
    topdown_height: int = 256
    topdown_width: int = 256
    fov_y_deg: float = 60.0
    shadows: bool = True
    sun_dir: tuple[float, float, float] = (0.4, 0.5, 0.768)
    max_ray_distance: float = 60.0
    eye_height_offset: float = 0.35

    def __post_init__(self) -> None:
        for name in (
            "obs_height",
            "obs_width",
            "human_height",
            "human_width",
            "topdown_height",
            "topdown_width",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")
        if not (0.0 < self.fov_y_deg < 180.0):
            raise ValueError("fov_y_deg must be strictly between 0 and 180.")
        if self.max_ray_distance <= 0.0:
            raise ValueError("max_ray_distance must be positive.")
        if len(self.sun_dir) != 3:
            raise ValueError("sun_dir must be a 3-tuple (x, y, z).")
        norm_sq = sum(float(c) * float(c) for c in self.sun_dir)
        if norm_sq <= 0.0:
            raise ValueError("sun_dir must be a non-zero vector.")


@dataclasses.dataclass(frozen=True)
class EnvConfig:
    """Top-level frozen, hashable environment configuration."""

    pool: PoolConfig = field(default_factory=PoolConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    grid_size: tuple[int, int] = GRID_SIZE
    tile_size: float = TILE_SIZE
    height_step: float = HEIGHT_STEP
    max_height_level: int = MAX_HEIGHT_LEVEL
    wall_height: float = 3.5
    physics_hz: float = PHYSICS_HZ
    physics_substeps: int = PHYSICS_SUBSTEPS
    agent_hz: float = AGENT_HZ
    dt_physics: float = DT_PHYSICS
    dt_agent: float = DT_AGENT
    min_trial_steps: int = 75
    max_trial_steps: int = 300
    default_trial_steps: int = 150
    default_num_trials: int = 3
    touching_threshold: float = TOUCHING_THRESHOLD
    near_threshold: float = NEAR_THRESHOLD
    max_reach: float = MAX_REACH
    max_grip_force: float = MAX_GRIP_FORCE
    player_radius: float = 0.35
    player_height: float = 1.2
    action_dims: tuple[int, int, int, int, int, int] = ACTION_DIMS
    last_action_dim: int = LAST_ACTION_DIM
    reward_per_second: float = 1.0

    def __post_init__(self) -> None:
        if len(self.grid_size) != 2 or self.grid_size[0] <= 0 or self.grid_size[1] <= 0:
            raise ValueError("grid_size must be a 2-tuple of positive integers.")
        if self.tile_size <= 0.0 or self.height_step <= 0.0 or self.wall_height <= 0.0:
            raise ValueError("tile_size, height_step, and wall_height must be positive.")
        if self.max_height_level < 0:
            raise ValueError("max_height_level must be non-negative.")
        if self.physics_hz <= 0.0 or self.physics_substeps <= 0 or self.agent_hz <= 0.0:
            raise ValueError("physics_hz, physics_substeps, and agent_hz must be positive.")
        if abs(self.physics_hz / self.physics_substeps - self.agent_hz) >= 1e-6:
            raise ValueError("physics_hz / physics_substeps must equal agent_hz.")
        if abs(self.dt_physics - 1.0 / self.physics_hz) >= 1e-9:
            raise ValueError("dt_physics must equal 1.0 / physics_hz.")
        if abs(self.dt_agent - self.physics_substeps * self.dt_physics) >= 1e-9:
            raise ValueError("dt_agent must equal physics_substeps * dt_physics.")
        if (
            self.min_trial_steps <= 0
            or not (self.min_trial_steps <= self.default_trial_steps <= self.max_trial_steps)
        ):
            raise ValueError("Trial step bounds must satisfy 0 < min <= default <= max.")
        if self.default_num_trials < 1:
            raise ValueError("default_num_trials must be >= 1.")
        if (
            self.touching_threshold <= 0.0
            or self.near_threshold <= 0.0
            or self.max_reach <= 0.0
            or self.max_grip_force <= 0.0
        ):
            raise ValueError("Threshold and reach/force parameters must be positive.")
        if self.player_radius <= 0.0 or self.player_height <= 0.0:
            raise ValueError("player_radius and player_height must be positive.")
        if len(self.action_dims) != 6 or any(d <= 0 for d in self.action_dims):
            raise ValueError("action_dims must be a 6-tuple of positive integers.")
        if self.last_action_dim <= 0:
            raise ValueError("last_action_dim must be positive.")
        if self.reward_per_second < 0.0:
            raise ValueError("reward_per_second must be non-negative.")

    @property
    def max_objects(self) -> int:
        return self.pool.max_objects

    @property
    def max_terrain_boxes(self) -> int:
        return self.pool.max_terrain_boxes

    @property
    def max_ramps(self) -> int:
        return self.pool.max_ramps

    @property
    def max_rules(self) -> int:
        return self.pool.max_rules

    @property
    def max_spawns_per_rule(self) -> int:
        return self.pool.max_spawns_per_rule

    @property
    def num_players(self) -> int:
        return self.pool.num_players

    @property
    def arena_size_xy(self) -> tuple[float, float]:
        return (self.grid_size[0] * self.tile_size, self.grid_size[1] * self.tile_size)


__all__ = [
    "ACTION_DIMS",
    "AGENT_HZ",
    "DT_AGENT",
    "DT_PHYSICS",
    "EnvConfig",
    "GRID_SIZE",
    "HEIGHT_STEP",
    "LAST_ACTION_DIM",
    "MAX_GRIP_FORCE",
    "MAX_HEIGHT_LEVEL",
    "MAX_OBJECTS",
    "MAX_RAMPS",
    "MAX_REACH",
    "MAX_RULES",
    "MAX_SPAWNS_PER_RULE",
    "MAX_TERRAIN_BOXES",
    "NEAR_THRESHOLD",
    "PHYSICS_HZ",
    "PHYSICS_SUBSTEPS",
    "PoolConfig",
    "RenderConfig",
    "TILE_SIZE",
    "TOUCHING_THRESHOLD",
]
