"""Core int32 token enums and frozen JAX PyTree contracts for XLand 2.0."""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp

from xland_jax.config import EnvConfig

# =============================================================================
# Shape Token IDs (int32, 0..23)
# =============================================================================
SHAPE_NONE: int = 0
SHAPE_WALL: int = 1
SHAPE_CUBE: int = 2
SHAPE_SPHERE: int = 3
SHAPE_PYRAMID: int = 4
SHAPE_PLAYER: int = 5
SHAPE_PLAYER_1: int = 5
SHAPE_PLAYER_2: int = 6
SHAPE_HIDDEN_RULE: int = 7
SHAPE_HIDDEN_OBJ_BASE: int = 8

HIDDEN_OBJ_1: int = 8
HIDDEN_OBJ_2: int = 9
HIDDEN_OBJ_3: int = 10
HIDDEN_OBJ_4: int = 11
HIDDEN_OBJ_5: int = 12
HIDDEN_OBJ_6: int = 13
HIDDEN_OBJ_7: int = 14
HIDDEN_OBJ_8: int = 15
HIDDEN_OBJ_9: int = 16
HIDDEN_OBJ_10: int = 17
HIDDEN_OBJ_11: int = 18
HIDDEN_OBJ_12: int = 19
HIDDEN_OBJ_13: int = 20
HIDDEN_OBJ_14: int = 21
HIDDEN_OBJ_15: int = 22
HIDDEN_OBJ_16: int = 23

PHYSICAL_SHAPES: tuple[int, ...] = (
    SHAPE_WALL,
    SHAPE_CUBE,
    SHAPE_SPHERE,
    SHAPE_PYRAMID,
)
HIDDEN_OBJ_TOKENS: tuple[int, ...] = tuple(
    range(SHAPE_HIDDEN_OBJ_BASE, SHAPE_HIDDEN_OBJ_BASE + 16)
)
NUM_SHAPE_TOKENS: int = 24

# =============================================================================
# Color Token IDs (int32, 0..4)
# =============================================================================
COLOR_NONE: int = 0
COLOR_BLACK: int = 1
COLOR_PURPLE: int = 2
COLOR_YELLOW: int = 3
COLOR_HIDDEN: int = 4

PHYSICAL_COLORS: tuple[int, ...] = (
    COLOR_BLACK,
    COLOR_PURPLE,
    COLOR_YELLOW,
)
NUM_COLOR_TOKENS: int = 5

# =============================================================================
# Predicate Token IDs (int32, 0..21)
# =============================================================================
PRED_NONE: int = 0
PRED_TOUCHING: int = 1
PRED_NEAR: int = 2
PRED_HOLD: int = 3
PRED_SEE: int = 4
PRED_HIDDEN_RULE: int = 5
PRED_HIDDEN_PRED_BASE: int = 6

HIDDEN_PRED_1: int = 6
HIDDEN_PRED_2: int = 7
HIDDEN_PRED_3: int = 8
HIDDEN_PRED_4: int = 9
HIDDEN_PRED_5: int = 10
HIDDEN_PRED_6: int = 11
HIDDEN_PRED_7: int = 12
HIDDEN_PRED_8: int = 13
HIDDEN_PRED_9: int = 14
HIDDEN_PRED_10: int = 15
HIDDEN_PRED_11: int = 16
HIDDEN_PRED_12: int = 17
HIDDEN_PRED_13: int = 18
HIDDEN_PRED_14: int = 19
HIDDEN_PRED_15: int = 20
HIDDEN_PRED_16: int = 21

HIDDEN_PRED_TOKENS: tuple[int, ...] = tuple(
    range(PRED_HIDDEN_PRED_BASE, PRED_HIDDEN_PRED_BASE + 16)
)
NUM_PRED_TOKENS: int = 22


def hidden_obj_token(idx_1based: int) -> int:
    """Return HIDDEN_OBJ_k token ID for 1-based index k in 1..16."""
    if not (1 <= idx_1based <= 16):
        raise ValueError(f"hidden object index must be in 1..16, got {idx_1based}")
    return SHAPE_HIDDEN_OBJ_BASE + idx_1based - 1


def hidden_pred_token(idx_1based: int) -> int:
    """Return HIDDEN_PRED_k token ID for 1-based index k in 1..16."""
    if not (1 <= idx_1based <= 16):
        raise ValueError(f"hidden predicate index must be in 1..16, got {idx_1based}")
    return PRED_HIDDEN_PRED_BASE + idx_1based - 1


SHAPE_NAMES: dict[int, str] = {
    SHAPE_NONE: "none",
    SHAPE_WALL: "wall",
    SHAPE_CUBE: "cube",
    SHAPE_SPHERE: "sphere",
    SHAPE_PYRAMID: "pyramid",
    SHAPE_PLAYER_1: "player",
    SHAPE_PLAYER_2: "player_2",
    SHAPE_HIDDEN_RULE: "hidden_rule",
    **{SHAPE_HIDDEN_OBJ_BASE + i: f"hidden_obj_{i + 1}" for i in range(16)},
}

COLOR_NAMES: dict[int, str] = {
    COLOR_NONE: "none",
    COLOR_BLACK: "black",
    COLOR_PURPLE: "purple",
    COLOR_YELLOW: "yellow",
    COLOR_HIDDEN: "hidden",
}

PRED_NAMES: dict[int, str] = {
    PRED_NONE: "none",
    PRED_TOUCHING: "touching",
    PRED_NEAR: "near",
    PRED_HOLD: "hold",
    PRED_SEE: "see",
    PRED_HIDDEN_RULE: "hidden_rule",
    **{PRED_HIDDEN_PRED_BASE + i: f"hidden_pred_{i + 1}" for i in range(16)},
}


# =============================================================================
# PyTree Registration Helper
# =============================================================================
def _pytree_dataclass(cls):
    cls = dataclasses.dataclass(frozen=True)(cls)
    data_fields = [f.name for f in dataclasses.fields(cls)]

    def replace(self, **changes):
        return dataclasses.replace(self, **changes)

    cls.replace = replace
    return jax.tree_util.register_dataclass(cls, data_fields=data_fields, meta_fields=[])


# =============================================================================
# Core Frozen JAX PyTrees
# =============================================================================
@_pytree_dataclass
class WorldTopology:
    """Static 3D arena geometry (+Z up; box_size/ramp_size are half-extents)."""

    grid_heights: jax.Array  # (H, W) int32
    box_pos: jax.Array       # (max_terrain_boxes, 3) float32
    box_size: jax.Array      # (max_terrain_boxes, 3) float32
    box_color: jax.Array     # (max_terrain_boxes, 3) float32
    box_active: jax.Array    # (max_terrain_boxes,) bool
    ramp_pos: jax.Array      # (max_ramps, 3) float32
    ramp_yaw: jax.Array      # (max_ramps,) float32
    ramp_size: jax.Array     # (max_ramps, 3) float32
    ramp_color: jax.Array    # (max_ramps, 3) float32
    ramp_active: jax.Array   # (max_ramps,) bool
    spawn_pos: jax.Array     # (3,) float32

    @classmethod
    def zeros(cls, cfg: EnvConfig | None = None) -> WorldTopology:
        if cfg is None:
            cfg = EnvConfig()
        h, w = cfg.grid_size
        nb = cfg.max_terrain_boxes
        nr = cfg.max_ramps
        return cls(
            grid_heights=jnp.zeros((h, w), dtype=jnp.int32),
            box_pos=jnp.zeros((nb, 3), dtype=jnp.float32),
            box_size=jnp.zeros((nb, 3), dtype=jnp.float32),
            box_color=jnp.zeros((nb, 3), dtype=jnp.float32),
            box_active=jnp.zeros((nb,), dtype=jnp.bool_),
            ramp_pos=jnp.zeros((nr, 3), dtype=jnp.float32),
            ramp_yaw=jnp.zeros((nr,), dtype=jnp.float32),
            ramp_size=jnp.zeros((nr, 3), dtype=jnp.float32),
            ramp_color=jnp.zeros((nr, 3), dtype=jnp.float32),
            ramp_active=jnp.zeros((nr,), dtype=jnp.bool_),
            spawn_pos=jnp.zeros((3,), dtype=jnp.float32),
        )


@_pytree_dataclass
class RuleSet:
    """Goal predicate and production rules with observation hiding mask."""

    goal: jax.Array                 # (6,) int32: [negated, pred, s1, c1, s2, c2]
    rule_cond: jax.Array            # (max_rules, 6) int32
    rule_spawns: jax.Array          # (max_rules, max_spawns_per_rule, 2) int32
    rule_active: jax.Array          # (max_rules,) bool
    rule_consume_frozen: jax.Array  # (max_rules,) bool
    obs_rules_masked: jax.Array     # (max_rules, 26) int32

    @classmethod
    def zeros(cls, cfg: EnvConfig | None = None) -> RuleSet:
        if cfg is None:
            cfg = EnvConfig()
        m = cfg.max_rules
        s = cfg.max_spawns_per_rule
        return cls(
            goal=jnp.zeros((6,), dtype=jnp.int32),
            rule_cond=jnp.zeros((m, 6), dtype=jnp.int32),
            rule_spawns=jnp.zeros((m, s, 2), dtype=jnp.int32),
            rule_active=jnp.zeros((m,), dtype=jnp.bool_),
            rule_consume_frozen=jnp.zeros((m,), dtype=jnp.bool_),
            obs_rules_masked=jnp.zeros((m, 26), dtype=jnp.int32),
        )


@_pytree_dataclass
class TaskSpec:
    """Complete episode task specification (world topology, rules, initial objects)."""

    topology: WorldTopology
    rules: RuleSet
    init_obj_pos: jax.Array     # (max_objects, 3) float32
    init_obj_shape: jax.Array   # (max_objects,) int32
    init_obj_color: jax.Array   # (max_objects,) int32
    init_obj_frozen: jax.Array  # (max_objects,) bool
    init_obj_active: jax.Array  # (max_objects,) bool
    trial_steps: jax.Array      # () int32
    num_trials: jax.Array       # () int32

    @classmethod
    def zeros(cls, cfg: EnvConfig | None = None) -> TaskSpec:
        if cfg is None:
            cfg = EnvConfig()
        n = cfg.max_objects
        return cls(
            topology=WorldTopology.zeros(cfg),
            rules=RuleSet.zeros(cfg),
            init_obj_pos=jnp.zeros((n, 3), dtype=jnp.float32),
            init_obj_shape=jnp.zeros((n,), dtype=jnp.int32),
            init_obj_color=jnp.zeros((n,), dtype=jnp.int32),
            init_obj_frozen=jnp.zeros((n,), dtype=jnp.bool_),
            init_obj_active=jnp.zeros((n,), dtype=jnp.bool_),
            trial_steps=jnp.zeros((), dtype=jnp.int32),
            num_trials=jnp.zeros((), dtype=jnp.int32),
        )


@_pytree_dataclass
class PhysicsState:
    """Backend-agnostic dynamic physics state (scalar-first wxyz quaternions)."""

    player_pos: jax.Array       # (num_players, 3) float32
    player_vel: jax.Array       # (num_players, 3) float32
    obj_pos: jax.Array          # (max_objects, 3) float32
    obj_quat: jax.Array         # (max_objects, 4) float32 (w, x, y, z)
    obj_vel: jax.Array          # (max_objects, 3) float32
    obj_angvel: jax.Array       # (max_objects, 3) float32
    backend_state: Any = None   # Opaque backend PyTree or None (registered data_field)

    @classmethod
    def zeros(cls, cfg: EnvConfig | None = None) -> PhysicsState:
        if cfg is None:
            cfg = EnvConfig()
        p = cfg.num_players
        n = cfg.max_objects
        quat_identity = jnp.broadcast_to(
            jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
            (n, 4),
        ).copy()
        return cls(
            player_pos=jnp.zeros((p, 3), dtype=jnp.float32),
            player_vel=jnp.zeros((p, 3), dtype=jnp.float32),
            obj_pos=jnp.zeros((n, 3), dtype=jnp.float32),
            obj_quat=quat_identity,
            obj_vel=jnp.zeros((n, 3), dtype=jnp.float32),
            obj_angvel=jnp.zeros((n, 3), dtype=jnp.float32),
            backend_state=None,
        )


@_pytree_dataclass
class EnvState:
    """Full stateless Meta-RL environment state."""

    task: TaskSpec
    physics_state: PhysicsState
    obj_shape: jax.Array      # (max_objects,) int32
    obj_active: jax.Array     # (max_objects,) bool
    obj_color: jax.Array      # (max_objects,) int32
    obj_frozen: jax.Array     # (max_objects,) bool
    player_yaw: jax.Array     # () float32
    player_pitch: jax.Array   # () float32
    held_obj_idx: jax.Array   # () int32 (-1 if none)
    hand_distance: jax.Array  # () float32
    hand_force: jax.Array     # () float32
    last_action: jax.Array    # (last_action_dim,) float32
    last_reward: jax.Array    # () float32
    trial_step: jax.Array     # () int32
    trial_idx: jax.Array      # () int32
    episode_step: jax.Array   # () int32
    trial_score: jax.Array    # () float32
    episode_score: jax.Array  # () float32
    rng: jax.Array            # PRNGKey

    @classmethod
    def zeros(
        cls,
        cfg: EnvConfig | None = None,
        rng: jax.Array | None = None,
    ) -> EnvState:
        if cfg is None:
            cfg = EnvConfig()
        if rng is None:
            rng = jax.random.PRNGKey(0)
        n = cfg.max_objects
        return cls(
            task=TaskSpec.zeros(cfg),
            physics_state=PhysicsState.zeros(cfg),
            obj_shape=jnp.zeros((n,), dtype=jnp.int32),
            obj_active=jnp.zeros((n,), dtype=jnp.bool_),
            obj_color=jnp.zeros((n,), dtype=jnp.int32),
            obj_frozen=jnp.zeros((n,), dtype=jnp.bool_),
            player_yaw=jnp.zeros((), dtype=jnp.float32),
            player_pitch=jnp.zeros((), dtype=jnp.float32),
            held_obj_idx=jnp.int32(-1),
            hand_distance=jnp.zeros((), dtype=jnp.float32),
            hand_force=jnp.zeros((), dtype=jnp.float32),
            last_action=jnp.zeros((cfg.last_action_dim,), dtype=jnp.float32),
            last_reward=jnp.zeros((), dtype=jnp.float32),
            trial_step=jnp.zeros((), dtype=jnp.int32),
            trial_idx=jnp.zeros((), dtype=jnp.int32),
            episode_step=jnp.zeros((), dtype=jnp.int32),
            trial_score=jnp.zeros((), dtype=jnp.float32),
            episode_score=jnp.zeros((), dtype=jnp.float32),
            rng=rng,
        )


@_pytree_dataclass
class Observation:
    """All 17 Table C.1 agent observation fields."""

    rgb: jax.Array                         # (obs_height, obs_width, 3) uint8
    is_holding: jax.Array                  # () int32
    hand_distance: jax.Array               # () float32
    hand_force: jax.Array                  # () float32
    last_action: jax.Array                 # (last_action_dim,) float32
    goal_atoms: jax.Array                  # (6, 6) int32
    goal_sop_matrix: jax.Array             # (6, 6) int32
    atom_rewards: jax.Array                # (6,) float32
    option_rewards: jax.Array              # (6,) float32
    production_rules: jax.Array            # (max_rules, 26) int32
    reward: jax.Array                      # () float32
    trials_remaining: jax.Array            # (5,) float32
    more_than_5_trials: jax.Array          # () int32
    time_until_last_trial: jax.Array       # () float32
    time_left_in_current_trial: jax.Array  # () float32
    duration_of_last_trial: jax.Array      # () float32
    duration_of_next_trial: jax.Array      # () float32

    @classmethod
    def zeros(cls, cfg: EnvConfig | None = None) -> Observation:
        if cfg is None:
            cfg = EnvConfig()
        return cls(
            rgb=jnp.zeros((cfg.render.obs_height, cfg.render.obs_width, 3), dtype=jnp.uint8),
            is_holding=jnp.zeros((), dtype=jnp.int32),
            hand_distance=jnp.zeros((), dtype=jnp.float32),
            hand_force=jnp.zeros((), dtype=jnp.float32),
            last_action=jnp.zeros((cfg.last_action_dim,), dtype=jnp.float32),
            goal_atoms=jnp.zeros((6, 6), dtype=jnp.int32),
            goal_sop_matrix=jnp.zeros((6, 6), dtype=jnp.int32),
            atom_rewards=jnp.zeros((6,), dtype=jnp.float32),
            option_rewards=jnp.zeros((6,), dtype=jnp.float32),
            production_rules=jnp.zeros((cfg.max_rules, 26), dtype=jnp.int32),
            reward=jnp.zeros((), dtype=jnp.float32),
            trials_remaining=jnp.zeros((5,), dtype=jnp.float32),
            more_than_5_trials=jnp.zeros((), dtype=jnp.int32),
            time_until_last_trial=jnp.zeros((), dtype=jnp.float32),
            time_left_in_current_trial=jnp.zeros((), dtype=jnp.float32),
            duration_of_last_trial=jnp.zeros((), dtype=jnp.float32),
            duration_of_next_trial=jnp.zeros((), dtype=jnp.float32),
        )


__all__ = [
    "COLOR_BLACK",
    "COLOR_HIDDEN",
    "COLOR_NAMES",
    "COLOR_NONE",
    "COLOR_PURPLE",
    "COLOR_YELLOW",
    "EnvState",
    "HIDDEN_OBJ_1",
    "HIDDEN_OBJ_10",
    "HIDDEN_OBJ_11",
    "HIDDEN_OBJ_12",
    "HIDDEN_OBJ_13",
    "HIDDEN_OBJ_14",
    "HIDDEN_OBJ_15",
    "HIDDEN_OBJ_16",
    "HIDDEN_OBJ_2",
    "HIDDEN_OBJ_3",
    "HIDDEN_OBJ_4",
    "HIDDEN_OBJ_5",
    "HIDDEN_OBJ_6",
    "HIDDEN_OBJ_7",
    "HIDDEN_OBJ_8",
    "HIDDEN_OBJ_9",
    "HIDDEN_OBJ_TOKENS",
    "HIDDEN_PRED_1",
    "HIDDEN_PRED_10",
    "HIDDEN_PRED_11",
    "HIDDEN_PRED_12",
    "HIDDEN_PRED_13",
    "HIDDEN_PRED_14",
    "HIDDEN_PRED_15",
    "HIDDEN_PRED_16",
    "HIDDEN_PRED_2",
    "HIDDEN_PRED_3",
    "HIDDEN_PRED_4",
    "HIDDEN_PRED_5",
    "HIDDEN_PRED_6",
    "HIDDEN_PRED_7",
    "HIDDEN_PRED_8",
    "HIDDEN_PRED_9",
    "HIDDEN_PRED_TOKENS",
    "NUM_COLOR_TOKENS",
    "NUM_PRED_TOKENS",
    "NUM_SHAPE_TOKENS",
    "Observation",
    "PHYSICAL_COLORS",
    "PHYSICAL_SHAPES",
    "PRED_HIDDEN_PRED_BASE",
    "PRED_HIDDEN_RULE",
    "PRED_HOLD",
    "PRED_NAMES",
    "PRED_NEAR",
    "PRED_NONE",
    "PRED_SEE",
    "PRED_TOUCHING",
    "PhysicsState",
    "RuleSet",
    "SHAPE_CUBE",
    "SHAPE_HIDDEN_OBJ_BASE",
    "SHAPE_HIDDEN_RULE",
    "SHAPE_NAMES",
    "SHAPE_NONE",
    "SHAPE_PLAYER",
    "SHAPE_PLAYER_1",
    "SHAPE_PLAYER_2",
    "SHAPE_PYRAMID",
    "SHAPE_SPHERE",
    "SHAPE_WALL",
    "TaskSpec",
    "WorldTopology",
    "hidden_obj_token",
    "hidden_pred_token",
]
