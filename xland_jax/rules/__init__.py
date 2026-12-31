"""Predicates, production rule execution, and rule-hiding observation transforms."""

from xland_jax.rules.engine import (
    apply_production_rules,
    apply_production_rules_with_masks,
)
from xland_jax.rules.hiding import (
    HIDING_FULL_RULE,
    HIDING_NONE,
    HIDING_OBJECT,
    HIDING_PREDICATE,
    apply_rule_hiding,
    encode_rules_unmasked,
    mask_rules_explicit,
)
from xland_jax.rules.predicates import (
    CUBE_HALF_EXTENT,
    PYRAMID_HALF_EXTENT,
    SPHERE_RADIUS,
    WALL_HALF_EXTENTS,
    check_line_of_sight,
    compute_geometric_surface_dist_matrix,
    evaluate_goal,
    evaluate_predicate_matrix,
    get_shape_half_extents,
)

__all__ = [
    "CUBE_HALF_EXTENT",
    "HIDING_FULL_RULE",
    "HIDING_NONE",
    "HIDING_OBJECT",
    "HIDING_PREDICATE",
    "PYRAMID_HALF_EXTENT",
    "SPHERE_RADIUS",
    "WALL_HALF_EXTENTS",
    "apply_production_rules",
    "apply_production_rules_with_masks",
    "apply_rule_hiding",
    "check_line_of_sight",
    "compute_geometric_surface_dist_matrix",
    "encode_rules_unmasked",
    "evaluate_goal",
    "evaluate_predicate_matrix",
    "get_shape_half_extents",
    "mask_rules_explicit",
]
