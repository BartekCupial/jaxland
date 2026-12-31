"""Comprehensive CPU unit and JAX transform tests for M4.2 (`xland_jax.rules`)."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import pytest

from xland_jax.config import EnvConfig
from xland_jax.rules import (
    CUBE_HALF_EXTENT,
    HIDING_FULL_RULE,
    HIDING_NONE,
    HIDING_OBJECT,
    HIDING_PREDICATE,
    PYRAMID_HALF_EXTENT,
    SPHERE_RADIUS,
    WALL_HALF_EXTENTS,
    apply_production_rules,
    apply_production_rules_with_masks,
    apply_rule_hiding,
    check_line_of_sight,
    compute_geometric_surface_dist_matrix,
    encode_rules_unmasked,
    evaluate_goal,
    evaluate_predicate_matrix,
    get_shape_half_extents,
    mask_rules_explicit,
)
from xland_jax.types import (
    COLOR_BLACK,
    COLOR_HIDDEN,
    COLOR_NONE,
    COLOR_PURPLE,
    COLOR_YELLOW,
    HIDDEN_OBJ_1,
    HIDDEN_OBJ_2,
    HIDDEN_PRED_1,
    HIDDEN_PRED_2,
    PRED_HIDDEN_PRED_BASE,
    PRED_HIDDEN_RULE,
    PRED_HOLD,
    PRED_NEAR,
    PRED_NONE,
    PRED_SEE,
    PRED_TOUCHING,
    SHAPE_CUBE,
    SHAPE_HIDDEN_OBJ_BASE,
    SHAPE_HIDDEN_RULE,
    SHAPE_NONE,
    SHAPE_PLAYER,
    SHAPE_PYRAMID,
    SHAPE_SPHERE,
    SHAPE_WALL,
    PhysicsState,
    RuleSet,
    WorldTopology,
)


# =============================================================================
# Test Scene Helpers
# =============================================================================
def _empty_scene(cfg: EnvConfig = EnvConfig()):
    topology = WorldTopology.zeros(cfg)
    phys = PhysicsState.zeros(cfg)
    # Park inactive objects far below arena by default
    parked = jnp.broadcast_to(
        jnp.array([0.0, 0.0, -50.0], dtype=jnp.float32), (cfg.max_objects, 3)
    ).copy()
    phys = phys.replace(
        player_pos=jnp.array([[2.0, 2.0, 0.6]], dtype=jnp.float32),
        obj_pos=parked,
    )
    obj_shape = jnp.array(cfg.pool.slot_shapes(), dtype=jnp.int32)
    obj_color = jnp.zeros((cfg.max_objects,), dtype=jnp.int32)
    obj_active = jnp.zeros((cfg.max_objects,), dtype=jnp.bool_)
    obj_frozen = jnp.zeros((cfg.max_objects,), dtype=jnp.bool_)
    return topology, phys, obj_shape, obj_color, obj_active, obj_frozen


def _place_obj(
    phys: PhysicsState,
    obj_color: jax.Array,
    obj_active: jax.Array,
    obj_frozen: jax.Array,
    idx: int,
    pos: tuple[float, float, float],
    color: int,
    frozen: bool = False,
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
):
    new_pos = phys.obj_pos.at[idx].set(jnp.array(pos, dtype=jnp.float32))
    new_quat = phys.obj_quat.at[idx].set(jnp.array(quat, dtype=jnp.float32))
    new_phys = phys.replace(obj_pos=new_pos, obj_quat=new_quat)
    new_color = obj_color.at[idx].set(jnp.int32(color))
    new_active = obj_active.at[idx].set(jnp.bool_(True))
    new_frozen = obj_frozen.at[idx].set(jnp.bool_(frozen))
    return new_phys, new_color, new_active, new_frozen


# =============================================================================
# Group 0: Zero M2/M3/Worldgen Import Isolation
# =============================================================================
def test_zero_m2_m3_worldgen_import_dependency() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    rules_dir = repo_root / "xland_jax" / "rules"
    py_files = sorted(rules_dir.rglob("*.py"))
    assert {p.name for p in py_files} >= {
        "__init__.py",
        "predicates.py",
        "engine.py",
        "hiding.py",
    }

    forbidden_prefixes = (
        "xland_jax.renderer",
        "xland_jax.physics",
        "xland_jax.worldgen",
        "xland_jax.tasks",
        "importlib",
    )

    def _matches_forbidden(name: str) -> bool:
        return any(name == p or name.startswith(p + ".") for p in forbidden_prefixes)

    def _resolve_from(py_file: Path, level: int, module: str | None) -> str:
        if level == 0:
            return module or ""
        pkg_parts = list(py_file.relative_to(repo_root).parts[:-1])
        if level > 1:
            pkg_parts = pkg_parts[: max(0, len(pkg_parts) - (level - 1))]
        base = ".".join(pkg_parts)
        if base and module:
            return f"{base}.{module}"
        return base or (module or "")

    # 1. Static AST audit across every .py file in xland_jax/rules/
    ast_violations: list[str] = []
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _matches_forbidden(alias.name):
                        ast_violations.append(f"{py_file.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                resolved = _resolve_from(py_file, node.level, node.module)
                if _matches_forbidden(resolved):
                    ast_violations.append(f"{py_file.name}:{node.lineno}: from {resolved} import ...")
                for alias in node.names:
                    cand = f"{resolved}.{alias.name}" if resolved else alias.name
                    if _matches_forbidden(cand):
                        ast_violations.append(
                            f"{py_file.name}:{node.lineno}: from {resolved} import {alias.name}"
                        )
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id in ("__import__", "import_module"):
                    ast_violations.append(f"{py_file.name}:{node.lineno}: {func.id}()")
                elif isinstance(func, ast.Attribute) and func.attr in (
                    "__import__",
                    "import_module",
                    "spec_from_file_location",
                    "module_from_spec",
                ):
                    ast_violations.append(f"{py_file.name}:{node.lineno}: .{func.attr}()")
    assert not ast_violations, f"Forbidden AST imports/calls in xland_jax/rules: {ast_violations}"

    # 2. Real-package subprocess sys.modules delta check (after import xland_jax)
    delta_code = (
        "import sys; "
        "import xland_jax; "
        "before = set(sys.modules); "
        "import xland_jax.rules; "
        "import xland_jax.rules.predicates; "
        "import xland_jax.rules.engine; "
        "import xland_jax.rules.hiding; "
        "added = set(sys.modules) - before; "
        "expected = {'xland_jax.rules', 'xland_jax.rules.predicates', 'xland_jax.rules.engine', 'xland_jax.rules.hiding'}; "
        "missing = sorted(expected - added); "
        "assert not missing, f'xland_jax.rules modules not freshly loaded: {missing}'; "
        "forbidden = sorted(k for k in added if any(k == p or k.startswith(p + '.') "
        "for p in ('xland_jax.renderer', 'xland_jax.physics', 'xland_jax.worldgen', 'xland_jax.tasks'))); "
        "assert not forbidden, f'xland_jax.rules added forbidden imports: {forbidden}'"
    )
    proc_delta = subprocess.run(
        [sys.executable, "-c", delta_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_delta.returncode == 0, proc_delta.stderr + proc_delta.stdout

    # 3. Clean-room ImportError-trapped stub check (blocks renderer/physics/worldgen/tasks completely)
    stub_code = (
        "import importlib.abc, sys, types\n"
        "stub = types.ModuleType('xland_jax')\n"
        f"stub.__path__ = [{str(repo_root / 'xland_jax')!r}]\n"
        "stub.__package__ = 'xland_jax'\n"
        "sys.modules['xland_jax'] = stub\n"
        "class _BlockForbidden(importlib.abc.MetaPathFinder):\n"
        "    FORBIDDEN = ('xland_jax.renderer', 'xland_jax.physics', 'xland_jax.worldgen', 'xland_jax.tasks')\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if any(fullname == p or fullname.startswith(p + '.') for p in self.FORBIDDEN):\n"
        "            raise ImportError(f'Blocked forbidden import: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockForbidden())\n"
        "import xland_jax.rules\n"
        "import xland_jax.rules.predicates\n"
        "import xland_jax.rules.engine\n"
        "import xland_jax.rules.hiding\n"
        "for m in ('xland_jax.rules', 'xland_jax.rules.predicates', 'xland_jax.rules.engine', 'xland_jax.rules.hiding'):\n"
        "    assert m in sys.modules, f'Missing {m}'\n"
    )
    proc_stub = subprocess.run(
        [sys.executable, "-c", stub_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_stub.returncode == 0, proc_stub.stderr + proc_stub.stdout


def test_shape_constants_and_half_extents() -> None:
    assert CUBE_HALF_EXTENT == pytest.approx(0.30)
    assert SPHERE_RADIUS == pytest.approx(0.30)
    assert PYRAMID_HALF_EXTENT == pytest.approx(0.30)
    assert WALL_HALF_EXTENTS == pytest.approx((0.15, 0.65, 0.75))
    assert jnp.allclose(get_shape_half_extents(SHAPE_CUBE), jnp.array([0.30, 0.30, 0.30]))
    assert jnp.allclose(get_shape_half_extents(SHAPE_SPHERE), jnp.array([0.30, 0.30, 0.30]))
    assert jnp.allclose(get_shape_half_extents(SHAPE_PYRAMID), jnp.array([0.30, 0.30, 0.30]))
    assert jnp.allclose(get_shape_half_extents(SHAPE_WALL), jnp.array([0.15, 0.65, 0.75]))

    # Verify all 7 interior sample points for Pyramid satisfy the 5 pyramid half-spaces strictly
    from xland_jax.rules.predicates import _PYRAMID_PLANES_C, _PYRAMID_PLANES_N, _object_sample_points_local

    pyr_pts = _object_sample_points_local(jnp.int32(SHAPE_PYRAMID))
    normals = jnp.array(_PYRAMID_PLANES_N, dtype=jnp.float32)
    rhs = jnp.array(_PYRAMID_PLANES_C, dtype=jnp.float32)
    assert bool(jnp.all((pyr_pts @ normals.T) < rhs[None, :] - 1e-4))


# =============================================================================
# Group 1: Predicates — touching, near, PRED_NONE & evaluate_goal
# =============================================================================
def test_pred_none_and_invalid_tokens_always_false() -> None:
    cfg = EnvConfig()
    topo, phys, obj_shape, obj_color, obj_active, obj_frozen = _empty_scene(cfg)
    phys, obj_color, obj_active, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 0, (3.0, 2.0, 0.30), COLOR_YELLOW
    )

    for neg in (0, 1):
        for bad_pred in (PRED_NONE, PRED_HIDDEN_RULE, PRED_HIDDEN_PRED_BASE):
            cond = jnp.array([neg, bad_pred, SHAPE_CUBE, COLOR_YELLOW, SHAPE_PLAYER, COLOR_NONE], dtype=jnp.int32)
            sat, mat = evaluate_predicate_matrix(
                cond, topo, phys, obj_shape, obj_color, obj_active,
                0.0, 0.0, -1, cfg
            )
            assert not bool(sat)
            assert not bool(jnp.any(mat))


def test_touching_and_near_explicit_distance_matrix() -> None:
    cfg = EnvConfig()
    topo, phys, obj_shape, obj_color, obj_active, obj_frozen = _empty_scene(cfg)
    phys, obj_color, obj_active, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 0, (4.0, 4.0, 0.30), COLOR_BLACK
    )
    phys, obj_color, obj_active, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 7, (6.0, 4.0, 0.30), COLOR_PURPLE
    )

    def _dist_mat(d_0_7: float) -> jax.Array:
        m = jnp.full((25, 25), 1e6, dtype=jnp.float32)
        m = m.at[0, 7].set(d_0_7).at[7, 0].set(d_0_7)
        return m

    cond_touch = jnp.array([0, PRED_TOUCHING, SHAPE_CUBE, COLOR_BLACK, SHAPE_SPHERE, COLOR_PURPLE], dtype=jnp.int32)
    cond_near = jnp.array([0, PRED_NEAR, SHAPE_CUBE, COLOR_BLACK, SHAPE_SPHERE, COLOR_PURPLE], dtype=jnp.int32)

    for d, exp_touch, exp_near in [
        (-0.01, True, True),
        (0.0009, True, True),
        (0.001, True, True),
        (0.002, False, True),
        (0.5, False, True),
        (1.0, False, True),
        (1.001, False, False),
        (1e6, False, False),
    ]:
        dm = _dist_mat(d)
        sat_t, mat_t = evaluate_predicate_matrix(
            cond_touch, topo, phys, obj_shape, obj_color, obj_active,
            jnp.float32(0.0), jnp.float32(0.0), jnp.int32(-1), cfg, contact_dist_matrix=dm
        )
        sat_n, mat_n = evaluate_predicate_matrix(
            cond_near, topo, phys, obj_shape, obj_color, obj_active,
            jnp.float32(0.0), jnp.float32(0.0), jnp.int32(-1), cfg, contact_dist_matrix=dm
        )
        assert bool(sat_t) is exp_touch
        assert bool(mat_t[0, 7]) is exp_touch
        assert bool(sat_n) is exp_near
        assert bool(mat_n[0, 7]) is exp_near


def test_touching_and_near_geometric_fallback_and_evaluate_goal() -> None:
    cfg = EnvConfig()
    topo, phys, obj_shape, obj_color, obj_active, obj_frozen = _empty_scene(cfg)
    # Sphere 7 at (4.0, 2.0, 0.30), Cube 0 at (4.6005, 2.0, 0.30) -> gap = 0.0005m (<= 1mm)
    phys, obj_color, obj_active, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 7, (4.0, 2.0, 0.30), COLOR_YELLOW
    )
    phys, obj_color, obj_active, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 0, (4.6005, 2.0, 0.30), COLOR_BLACK
    )
    # Sphere 8 at (4.0, 3.0, 0.30) -> gap to sphere 7 = 1.0 - 0.6 = 0.4m (near, not touching)
    phys, obj_color, obj_active, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 8, (4.0, 3.0, 0.30), COLOR_PURPLE
    )
    # Pyramid 14 near player at (2.0, 2.8, 0.30): dist from player(2,2,0.6) segment z in [0.35, 0.85]
    # Surface gap: dy=0.8 - 0.30 - 0.35 < 1.0
    phys, obj_color, obj_active, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 14, (2.0, 2.8, 0.30), COLOR_YELLOW
    )

    dm = compute_geometric_surface_dist_matrix(phys, obj_shape, obj_active, cfg)
    assert float(dm[0, 7]) == pytest.approx(0.0005, abs=1e-4)
    assert float(dm[7, 8]) == pytest.approx(0.4, abs=1e-4)
    assert float(dm[0, 0]) == pytest.approx(1e6)
    assert float(dm[1, 7]) == pytest.approx(1e6)  # slot 1 inactive

    cond_touch_cs = jnp.array([0, PRED_TOUCHING, SHAPE_CUBE, COLOR_BLACK, SHAPE_SPHERE, COLOR_YELLOW], dtype=jnp.int32)
    sat, mat = evaluate_predicate_matrix(
        cond_touch_cs, topo, phys, obj_shape, obj_color, obj_active,
        0.0, 0.0, -1, cfg, contact_dist_matrix=None
    )
    assert bool(sat)
    assert bool(mat[0, 7])

    cond_touch_ss = jnp.array([0, PRED_TOUCHING, SHAPE_SPHERE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_PURPLE], dtype=jnp.int32)
    sat_ss, _ = evaluate_predicate_matrix(
        cond_touch_ss, topo, phys, obj_shape, obj_color, obj_active,
        0.0, 0.0, -1, cfg, contact_dist_matrix=None
    )
    assert not bool(sat_ss)

    cond_near_ss = jnp.array([0, PRED_NEAR, SHAPE_SPHERE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_PURPLE], dtype=jnp.int32)
    sat_nss, _ = evaluate_predicate_matrix(
        cond_near_ss, topo, phys, obj_shape, obj_color, obj_active,
        0.0, 0.0, -1, cfg, contact_dist_matrix=None
    )
    assert bool(sat_nss)

    # Player near Pyramid (idx_a=24, idx_b=14)
    cond_near_pp = jnp.array([0, PRED_NEAR, SHAPE_PLAYER, COLOR_NONE, SHAPE_PYRAMID, COLOR_YELLOW], dtype=jnp.int32)
    rules = RuleSet.zeros(cfg).replace(goal=cond_near_pp)
    assert bool(
        evaluate_goal(
            rules, topo, phys, obj_shape, obj_color, obj_active, 0.0, 0.0, -1, cfg
        )
    )

    # Rotated cube (45 deg around Z) + sphere touching its rotated corner
    c45 = math.cos(math.pi / 8.0)
    s45 = math.sin(math.pi / 8.0)
    phys_rot, col_rot, act_rot, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 1, (10.0, 10.0, 0.30), COLOR_PURPLE,
        quat=(c45, 0.0, 0.0, s45),
    )
    # Corner distance along +X is sqrt(2) * 0.30 = 0.424264; sphere center at +0.724264 -> gap ~ 0.0
    phys_rot, col_rot, act_rot, _ = _place_obj(
        phys_rot, col_rot, act_rot, obj_frozen, 9, (10.0 + math.sqrt(2.0) * 0.30 + 0.30, 10.0, 0.30), COLOR_BLACK
    )
    dm_rot = compute_geometric_surface_dist_matrix(phys_rot, obj_shape, act_rot, cfg)
    assert float(dm_rot[1, 9]) == pytest.approx(0.0, abs=1e-4)

    # Negative penetration distance preserved for overlapping spheres & player-wall
    phys_ov, col_ov, act_ov, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 9, (4.30, 2.0, 0.30), COLOR_BLACK
    )
    phys_ov, col_ov, act_ov, _ = _place_obj(
        phys_ov, col_ov, act_ov, obj_frozen, 19, (2.30, 2.0, 0.75), COLOR_BLACK
    )
    dm_ov = compute_geometric_surface_dist_matrix(phys_ov, obj_shape, act_ov, cfg)
    assert float(dm_ov[7, 9]) == pytest.approx(-0.30, abs=1e-4)
    assert float(dm_ov[24, 19]) == pytest.approx(-0.20, abs=1e-4)

    # Zero-norm quaternion (0, 0, 0, 0) safely normalizes to identity orientation without NaNs
    p_zq, c_zq, a_zq, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 19, (10.0, 10.0, 0.75), COLOR_BLACK,
        quat=(0.0, 0.0, 0.0, 0.0),
    )
    p_zq, c_zq, a_zq, _ = _place_obj(
        p_zq, c_zq, a_zq, obj_frozen, 9, (10.45, 10.0, 0.30), COLOR_PURPLE,
        quat=(0.0, 0.0, 0.0, 0.0),
    )
    p_iq = p_zq.replace(
        obj_quat=p_zq.obj_quat.at[19].set(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32))
        .at[9].set(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32))
    )
    dm_zq = compute_geometric_surface_dist_matrix(p_zq, obj_shape, a_zq, cfg)
    dm_iq = compute_geometric_surface_dist_matrix(p_iq, obj_shape, a_zq, cfg)
    assert bool(jnp.all(jnp.isfinite(dm_zq)))
    assert float(dm_zq[19, 9]) == pytest.approx(0.0, abs=1e-4)
    assert bool(jnp.allclose(dm_zq, dm_iq, atol=1e-5))


def test_geometric_distance_shallow_angles_and_rotated_overlaps() -> None:
    cfg = EnvConfig()
    topo, phys, obj_shape, obj_color, obj_active, obj_frozen = _empty_scene(cfg)

    def _qz(deg: float) -> tuple[float, float, float, float]:
        r = math.radians(deg)
        return (math.cos(0.5 * r), 0.0, 0.0, math.sin(0.5 * r))

    def _qx(deg: float) -> tuple[float, float, float, float]:
        r = math.radians(deg)
        return (math.cos(0.5 * r), math.sin(0.5 * r), 0.0, 0.0)

    # 1. 5-deg Z-rotated Cube-Cube with exact gap = 0.0005 m -> PRED_TOUCHING == True
    th5 = math.radians(5.0)
    x1_cc = 4.30 + 0.30 * (math.cos(th5) + math.sin(th5)) + 0.0005
    p1, c1, a1, _ = _place_obj(phys, obj_color, obj_active, obj_frozen, 0, (4.0, 4.0, 0.30), COLOR_YELLOW)
    p1, c1, a1, _ = _place_obj(p1, c1, a1, obj_frozen, 1, (x1_cc, 4.0, 0.30), COLOR_BLACK, quat=_qz(5.0))
    dm1 = compute_geometric_surface_dist_matrix(p1, obj_shape, a1, cfg)
    assert float(dm1[0, 1]) == pytest.approx(0.0005, abs=1e-4)
    cond_cc = jnp.array([0, PRED_TOUCHING, SHAPE_CUBE, COLOR_YELLOW, SHAPE_CUBE, COLOR_BLACK], dtype=jnp.int32)
    sat_cc, _ = evaluate_predicate_matrix(cond_cc, topo, p1, obj_shape, c1, a1, 0.0, 0.0, -1, cfg)
    assert bool(sat_cc)

    # 2. 10-deg Z-rotated Wall-Wall near tip (exact gap = 0.025 m)
    th10 = math.radians(10.0)
    xw1 = 5.15 + (0.15 * math.cos(th10) + 0.65 * math.sin(th10)) + 0.025
    p2, c2, a2, _ = _place_obj(phys, obj_color, obj_active, obj_frozen, 19, (5.0, 5.0, 0.75), COLOR_BLACK)
    p2, c2, a2, _ = _place_obj(p2, c2, a2, obj_frozen, 20, (xw1, 4.9, 0.75), COLOR_PURPLE, quat=_qz(10.0))
    dm2 = compute_geometric_surface_dist_matrix(p2, obj_shape, a2, cfg)
    assert float(dm2[19, 20]) == pytest.approx(0.025, abs=1e-3)
    assert float(dm2[19, 20]) == pytest.approx(0.025, abs=1e-4)

    # 3. 5-deg Cube vs 3-deg Wall (exact gap = 0.0005 m -> PRED_TOUCHING == True)
    th3 = math.radians(3.0)
    d_cw = 0.15 + 0.30 * (math.cos(math.radians(2.0)) + math.sin(math.radians(2.0))) + 0.0005
    wx = 5.0 + d_cw * math.cos(th3)
    wy = 5.0 + d_cw * math.sin(th3)
    p3, c3, a3, _ = _place_obj(phys, obj_color, obj_active, obj_frozen, 0, (5.0, 5.0, 0.30), COLOR_YELLOW, quat=_qz(5.0))
    p3, c3, a3, _ = _place_obj(p3, c3, a3, obj_frozen, 19, (wx, wy, 0.75), COLOR_BLACK, quat=_qz(3.0))
    dm3 = compute_geometric_surface_dist_matrix(p3, obj_shape, a3, cfg)
    assert float(dm3[0, 19]) == pytest.approx(0.0005, abs=1e-4)
    cond_cw = jnp.array([0, PRED_TOUCHING, SHAPE_CUBE, COLOR_YELLOW, SHAPE_WALL, COLOR_BLACK], dtype=jnp.int32)
    sat_cw, _ = evaluate_predicate_matrix(cond_cw, topo, p3, obj_shape, c3, a3, 0.0, 0.0, -1, cfg)
    assert bool(sat_cw)

    # 4. Overlapping X45 Cube-Pyramid (dist <= 0.001 m -> PRED_TOUCHING == True)
    p4, c4, a4, _ = _place_obj(phys, obj_color, obj_active, obj_frozen, 0, (4.0, 4.0, 0.50), COLOR_YELLOW)
    p4, c4, a4, _ = _place_obj(p4, c4, a4, obj_frozen, 14, (4.50, 4.10, 0.50), COLOR_PURPLE, quat=_qx(45.0))
    dm4 = compute_geometric_surface_dist_matrix(p4, obj_shape, a4, cfg)
    assert float(dm4[0, 14]) <= 0.001
    assert float(dm4[0, 14]) == pytest.approx(0.0, abs=1e-4)
    cond_cp = jnp.array([0, PRED_TOUCHING, SHAPE_CUBE, COLOR_YELLOW, SHAPE_PYRAMID, COLOR_PURPLE], dtype=jnp.int32)
    sat_cp, _ = evaluate_predicate_matrix(cond_cp, topo, p4, obj_shape, c4, a4, 0.0, 0.0, -1, cfg)
    assert bool(sat_cp)

    # 5. Overlapping Pyramid-Pyramid (dist <= 0.001 m -> PRED_TOUCHING == True)
    p5, c5, a5, _ = _place_obj(phys, obj_color, obj_active, obj_frozen, 14, (4.0, 4.0, 0.30), COLOR_YELLOW, quat=_qz(15.0))
    p5, c5, a5, _ = _place_obj(p5, c5, a5, obj_frozen, 15, (4.45, 4.15, 0.30), COLOR_BLACK, quat=_qz(-10.0))
    dm5 = compute_geometric_surface_dist_matrix(p5, obj_shape, a5, cfg)
    assert float(dm5[14, 15]) <= 0.001
    assert float(dm5[14, 15]) == pytest.approx(0.0, abs=1e-4)
    cond_pp = jnp.array([0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_YELLOW, SHAPE_PYRAMID, COLOR_BLACK], dtype=jnp.int32)
    sat_pp, _ = evaluate_predicate_matrix(cond_pp, topo, p5, obj_shape, c5, a5, 0.0, 0.0, -1, cfg)
    assert bool(sat_pp)


# =============================================================================
# Group 2: Predicate — hold
# =============================================================================
def test_pred_hold_asymmetry_and_validation() -> None:
    cfg = EnvConfig()
    topo, phys, obj_shape, obj_color, obj_active, obj_frozen = _empty_scene(cfg)
    phys, obj_color, obj_active, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 0, (3.0, 2.0, 0.5), COLOR_PURPLE
    )

    cond_hold = jnp.array([0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_PURPLE], dtype=jnp.int32)
    sat, mat = evaluate_predicate_matrix(
        cond_hold, topo, phys, obj_shape, obj_color, obj_active, 0.0, 0.0, 0, cfg
    )
    assert bool(sat)
    assert bool(mat[24, 0])
    assert not bool(mat[0, 24])

    # Not holding (-1)
    sat_none, mat_none = evaluate_predicate_matrix(
        cond_hold, topo, phys, obj_shape, obj_color, obj_active, 0.0, 0.0, -1, cfg
    )
    assert not bool(sat_none)
    assert not bool(jnp.any(mat_none))

    # Wrong reverse order (Cube holds Player) -> False
    cond_rev = jnp.array([0, PRED_HOLD, SHAPE_CUBE, COLOR_PURPLE, SHAPE_PLAYER, COLOR_NONE], dtype=jnp.int32)
    sat_rev, _ = evaluate_predicate_matrix(
        cond_rev, topo, phys, obj_shape, obj_color, obj_active, 0.0, 0.0, 0, cfg
    )
    assert not bool(sat_rev)

    # Invalid player color (SHAPE_PLAYER, COLOR_BLACK) -> False
    cond_bad_p = jnp.array([0, PRED_HOLD, SHAPE_PLAYER, COLOR_BLACK, SHAPE_CUBE, COLOR_PURPLE], dtype=jnp.int32)
    sat_bad_p, _ = evaluate_predicate_matrix(
        cond_bad_p, topo, phys, obj_shape, obj_color, obj_active, 0.0, 0.0, 0, cfg
    )
    assert not bool(sat_bad_p)

    # Held slot inactive -> False
    sat_inact, _ = evaluate_predicate_matrix(
        cond_hold, topo, phys, obj_shape, obj_color, obj_active.at[0].set(False), 0.0, 0.0, 0, cfg
    )
    assert not bool(sat_inact)


# =============================================================================
# Group 3: Predicate — see (Player FOV+LOS & Object-to-Object LOS)
# =============================================================================
def test_pred_see_player_fov_pitch_and_occlusions() -> None:
    cfg = EnvConfig()
    topo, phys, obj_shape, obj_color, obj_active, obj_frozen = _empty_scene(cfg)
    # Player at (2.0, 2.0, 0.6), eye at (2.0, 2.0, 0.95), yaw=0 -> +X
    phys, obj_color, obj_active, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 0, (6.0, 2.0, 0.8), COLOR_YELLOW
    )

    cond_see_p = jnp.array([0, PRED_SEE, SHAPE_PLAYER, COLOR_NONE, SHAPE_CUBE, COLOR_YELLOW], dtype=jnp.int32)

    # 1. Directly in front -> True
    sat, mat = evaluate_predicate_matrix(
        cond_see_p, topo, phys, obj_shape, obj_color, obj_active, 0.0, 0.0, -1, cfg
    )
    assert bool(sat) and bool(mat[24, 0])

    # 2. Rotated 180 deg behind -> False
    sat_back, _ = evaluate_predicate_matrix(
        cond_see_p, topo, phys, obj_shape, obj_color, obj_active, math.pi, 0.0, -1, cfg
    )
    assert not bool(sat_back)

    # 3. Looking up at sky (+80 deg pitch, Don't peek) -> False
    sat_sky, _ = evaluate_predicate_matrix(
        cond_see_p, topo, phys, obj_shape, obj_color, obj_active, 0.0, math.radians(80.0), -1, cfg
    )
    assert not bool(sat_sky)

    # 4. Occluded by terrain box between x=2 and x=6
    topo_box = topo.replace(
        box_pos=topo.box_pos.at[0].set(jnp.array([4.0, 2.0, 1.0], dtype=jnp.float32)),
        box_size=topo.box_size.at[0].set(jnp.array([0.2, 2.0, 2.0], dtype=jnp.float32)),
        box_active=topo.box_active.at[0].set(jnp.bool_(True)),
    )
    sat_box, _ = evaluate_predicate_matrix(
        cond_see_p, topo_box, phys, obj_shape, obj_color, obj_active, 0.0, 0.0, -1, cfg
    )
    assert not bool(sat_box)

    # 5. Occluded by dynamic Wall object (unrotated Wall has half-extents (0.15, 0.65, 0.75) -> blocks Y in [-0.65, 0.65])
    phys_wall, color_wall, active_wall, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 19, (4.0, 2.0, 0.8), COLOR_BLACK,
        quat=(1.0, 0.0, 0.0, 0.0),
    )
    sat_wall, _ = evaluate_predicate_matrix(
        cond_see_p, topo, phys_wall, obj_shape, color_wall, active_wall, 0.0, 0.0, -1, cfg
    )
    assert not bool(sat_wall)

    # Verify canonical Wall orientation in check_line_of_sight: (0.15, 0.65, 0.75)
    # Ray along +X at y=2.5 (|dy|=0.50 < 0.65) -> occluded (False)
    assert not bool(
        check_line_of_sight(
            topo, phys_wall.obj_pos, phys_wall.obj_quat, obj_shape, active_wall,
            jnp.array([0.5, 0.5, 0.6], dtype=jnp.float32),
            jnp.array([3.0, 2.5, 0.8], dtype=jnp.float32),
            jnp.array([5.0, 2.5, 0.8], dtype=jnp.float32),
            -1, -1, cfg,
        )
    )
    # Ray along +Y at x=4.5 (|dx|=0.50 > 0.15) -> clear (True)
    assert bool(
        check_line_of_sight(
            topo, phys_wall.obj_pos, phys_wall.obj_quat, obj_shape, active_wall,
            jnp.array([0.5, 0.5, 0.6], dtype=jnp.float32),
            jnp.array([4.5, 1.0, 0.8], dtype=jnp.float32),
            jnp.array([4.5, 3.0, 0.8], dtype=jnp.float32),
            -1, -1, cfg,
        )
    )

    # 6. Partial occlusion: thin pillar blocks center ray, but side sample point (+Y) of cube is visible!
    topo_pillar = topo.replace(
        box_pos=topo.box_pos.at[0].set(jnp.array([4.0, 2.0, 0.8], dtype=jnp.float32)),
        box_size=topo.box_size.at[0].set(jnp.array([0.05, 0.05, 2.0], dtype=jnp.float32)),
        box_active=topo.box_active.at[0].set(jnp.bool_(True)),
    )
    sat_partial, _ = evaluate_predicate_matrix(
        cond_see_p, topo_pillar, phys, obj_shape, obj_color, obj_active, 0.0, 0.0, -1, cfg
    )
    assert bool(sat_partial)


def test_pred_see_object_to_object_and_player_capsule_occlusion() -> None:
    cfg = EnvConfig()
    topo, phys, obj_shape, obj_color, obj_active, obj_frozen = _empty_scene(cfg)
    # Yellow sphere (7) at (2.0, 5.0, 0.5), Black sphere (8) at (8.0, 5.0, 0.5)
    phys, obj_color, obj_active, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 7, (2.0, 5.0, 0.5), COLOR_YELLOW
    )
    phys, obj_color, obj_active, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 8, (8.0, 5.0, 0.5), COLOR_BLACK
    )
    # Player aside at (2.0, 2.0, 0.6)
    cond_see_ss = jnp.array([0, PRED_SEE, SHAPE_SPHERE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_BLACK], dtype=jnp.int32)

    # Unobstructed regardless of player yaw/pitch
    sat, mat = evaluate_predicate_matrix(
        cond_see_ss, topo, phys, obj_shape, obj_color, obj_active, math.pi, 1.2, -1, cfg
    )
    assert bool(sat) and bool(mat[7, 8])

    # Player stands directly between (5.0, 5.0, 0.6) -> player capsule must NOT
    # occlude object-to-object see(obj_a, obj_b) (prevents body-blocking exploit
    # on ~see(obj_a, obj_b) tasks like Antimatter).
    phys_p_block = phys.replace(player_pos=jnp.array([[5.0, 5.0, 0.6]], dtype=jnp.float32))
    sat_p_block, _ = evaluate_predicate_matrix(
        cond_see_ss, topo, phys_p_block, obj_shape, obj_color, obj_active, 0.0, 0.0, -1, cfg
    )
    assert bool(sat_p_block)

    # Ramp occluding sightline (ramp rising along +X at (5.0, 5.0, 0.6))
    topo_ramp = topo.replace(
        ramp_pos=topo.ramp_pos.at[0].set(jnp.array([5.0, 5.0, 0.6], dtype=jnp.float32)),
        ramp_yaw=topo.ramp_yaw.at[0].set(jnp.float32(0.0)),
        ramp_size=topo.ramp_size.at[0].set(jnp.array([0.75, 0.75, 0.5], dtype=jnp.float32)),
        ramp_active=topo.ramp_active.at[0].set(jnp.bool_(True)),
    )
    sat_ramp, _ = evaluate_predicate_matrix(
        cond_see_ss, topo_ramp, phys, obj_shape, obj_color, obj_active, 0.0, 0.0, -1, cfg
    )
    assert not bool(sat_ramp)

    # Non-zero ramp_yaw = +pi/2: local +X rises along +Y (y in [4.25, 5.75]), local +Y along -X (x in [4.60, 5.40])
    topo_ramp_y = topo.replace(
        ramp_pos=topo.ramp_pos.at[0].set(jnp.array([5.0, 5.0, 0.6], dtype=jnp.float32)),
        ramp_yaw=topo.ramp_yaw.at[0].set(jnp.float32(0.5 * math.pi)),
        ramp_size=topo.ramp_size.at[0].set(jnp.array([0.75, 0.40, 0.50], dtype=jnp.float32)),
        ramp_active=topo.ramp_active.at[0].set(jnp.bool_(True)),
    )
    # High +Y end (y=5.4, z=0.7 <= z_top~0.867) occludes along +X
    assert not bool(
        check_line_of_sight(
            topo_ramp_y, phys.obj_pos, phys.obj_quat, obj_shape, obj_active,
            jnp.array([0.5, 0.5, 0.6], dtype=jnp.float32),
            jnp.array([3.0, 5.4, 0.7], dtype=jnp.float32),
            jnp.array([7.0, 5.4, 0.7], dtype=jnp.float32),
            -1, -1, cfg,
        )
    )
    # Low -Y end (y=4.5, z_top~0.267 < 0.7) is clear along +X
    assert bool(
        check_line_of_sight(
            topo_ramp_y, phys.obj_pos, phys.obj_quat, obj_shape, obj_active,
            jnp.array([0.5, 0.5, 0.6], dtype=jnp.float32),
            jnp.array([3.0, 4.5, 0.7], dtype=jnp.float32),
            jnp.array([7.0, 4.5, 0.7], dtype=jnp.float32),
            -1, -1, cfg,
        )
    )
    # Outside rotated width (x=5.5, |dx|=0.50 > hy=0.40) is clear along +Y
    assert bool(
        check_line_of_sight(
            topo_ramp_y, phys.obj_pos, phys.obj_quat, obj_shape, obj_active,
            jnp.array([0.5, 0.5, 0.6], dtype=jnp.float32),
            jnp.array([5.5, 3.0, 0.3], dtype=jnp.float32),
            jnp.array([5.5, 7.0, 0.3], dtype=jnp.float32),
            -1, -1, cfg,
        )
    )

    # Active intermediate cube occludes, inactive does NOT occlude
    phys_mid, col_mid, act_mid, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 0, (5.0, 5.0, 0.5), COLOR_PURPLE
    )
    sat_mid, _ = evaluate_predicate_matrix(
        cond_see_ss, topo, phys_mid, obj_shape, col_mid, act_mid, 0.0, 0.0, -1, cfg
    )
    assert not bool(sat_mid)

    sat_inact_mid, _ = evaluate_predicate_matrix(
        cond_see_ss, topo, phys_mid, obj_shape, col_mid, act_mid.at[0].set(False), 0.0, 0.0, -1, cfg
    )
    assert bool(sat_inact_mid)

    # check_line_of_sight accepts both (3,) and (1, 3) player_pos
    los_3 = check_line_of_sight(
        topo, phys.obj_pos, phys.obj_quat, obj_shape, obj_active,
        jnp.array([5.0, 5.0, 0.6], dtype=jnp.float32),
        jnp.array([2.0, 5.0, 0.5], dtype=jnp.float32),
        jnp.array([8.0, 5.0, 0.5], dtype=jnp.float32),
        7, 8, cfg,
    )
    los_13 = check_line_of_sight(
        topo, phys.obj_pos, phys.obj_quat, obj_shape, obj_active,
        jnp.array([[5.0, 5.0, 0.6]], dtype=jnp.float32),
        jnp.array([2.0, 5.0, 0.5], dtype=jnp.float32),
        jnp.array([8.0, 5.0, 0.5], dtype=jnp.float32),
        7, 8, cfg,
    )
    assert not bool(los_3)
    assert not bool(los_13)

    # Custom los_fn override respected
    def _always_blocked(topology, obj_pos, obj_quat, obj_shape, obj_active, player_pos_0, origin, target, ia, ib):
        return jnp.bool_(False)

    sat_override, _ = evaluate_predicate_matrix(
        cond_see_ss, topo, phys, obj_shape, obj_color, obj_active, 0.0, 0.0, -1, cfg,
        los_fn=_always_blocked,
    )
    assert not bool(sat_override)


# =============================================================================
# Group 4: Predicate — not & Self-Pair Exclusion
# =============================================================================
def test_negation_universal_and_self_pair_exclusion() -> None:
    cfg = EnvConfig()
    topo, phys, obj_shape, obj_color, obj_active, obj_frozen = _empty_scene(cfg)

    # 1. not(see(yellow_sphere, black_sphere)) with 0 spheres -> True
    cond_antimatter = jnp.array([1, PRED_SEE, SHAPE_SPHERE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_BLACK], dtype=jnp.int32)
    sat_zero, mat_zero = evaluate_predicate_matrix(
        cond_antimatter, topo, phys, obj_shape, obj_color, obj_active, 0.0, 0.0, -1, cfg
    )
    assert bool(sat_zero)
    assert not bool(jnp.any(mat_zero))

    # 2. Spawn spheres unobstructed -> False; player standing between stays False
    #    (anti-body-blocking fix); physical wall object between -> True
    phys, obj_color, obj_active, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 7, (2.0, 5.0, 0.5), COLOR_YELLOW
    )
    phys, obj_color, obj_active, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 8, (8.0, 5.0, 0.5), COLOR_BLACK
    )
    sat_open, mat_open = evaluate_predicate_matrix(
        cond_antimatter, topo, phys, obj_shape, obj_color, obj_active, 0.0, 0.0, -1, cfg
    )
    assert not bool(sat_open)
    assert bool(mat_open[7, 8])

    phys_p_block = phys.replace(player_pos=jnp.array([[5.0, 5.0, 0.6]], dtype=jnp.float32))
    sat_p_blk, _ = evaluate_predicate_matrix(
        cond_antimatter, topo, phys_p_block, obj_shape, obj_color, obj_active, 0.0, 0.0, -1, cfg
    )
    assert not bool(sat_p_blk)

    # Physical wall (slot 0) placed between the two spheres -> blocks LOS -> True
    phys_w, obj_color_w, obj_active_w, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 0, (5.0, 5.0, 0.75), COLOR_PURPLE
    )
    sat_w_blk, _ = evaluate_predicate_matrix(
        cond_antimatter, topo, phys_w, obj_shape, obj_color_w, obj_active_w, 0.0, 0.0, -1, cfg
    )
    assert bool(sat_w_blk)

    # 3. Self-pair exclusion for identical types (Protect the egg)
    phys_same, col_same, act_same, _ = _empty_scene(cfg)[1], jnp.zeros((24,), jnp.int32), jnp.zeros((24,), jnp.bool_), obj_frozen
    phys_same, col_same, act_same, _ = _place_obj(
        phys_same, col_same, act_same, obj_frozen, 0, (4.0, 4.0, 0.30), COLOR_YELLOW
    )
    cond_same = jnp.array([0, PRED_TOUCHING, SHAPE_CUBE, COLOR_YELLOW, SHAPE_CUBE, COLOR_YELLOW], dtype=jnp.int32)
    sat_one, mat_one = evaluate_predicate_matrix(
        cond_same, topo, phys_same, obj_shape, col_same, act_same, 0.0, 0.0, -1, cfg
    )
    assert not bool(sat_one)
    assert not bool(mat_one[0, 0])

    # Second yellow cube touching cube 0 -> True on off-diagonal only
    phys_two, col_two, act_two, _ = _place_obj(
        phys_same, col_same, act_same, obj_frozen, 1, (4.6002, 4.0, 0.30), COLOR_YELLOW
    )
    sat_two, mat_two = evaluate_predicate_matrix(
        cond_same, topo, phys_two, obj_shape, col_two, act_two, 0.0, 0.0, -1, cfg
    )
    assert bool(sat_two)
    assert bool(mat_two[0, 1]) and bool(mat_two[1, 0])
    assert not bool(mat_two[0, 0]) and not bool(mat_two[1, 1])


# =============================================================================
# Group 5: Engine — Priority, No Intra-Step Chaining & Tie-Breaking
# =============================================================================
def test_engine_priority_no_chaining_and_tie_breaking() -> None:
    cfg = EnvConfig()
    topo, phys, obj_shape, obj_color, obj_active, obj_frozen = _empty_scene(cfg)
    # Cube 0 (yellow), Cube 1 (yellow) touching Sphere 7 (black); also Cube 2 (yellow) touching Sphere 8 (black)
    phys, obj_color, obj_active, _ = _place_obj(phys, obj_color, obj_active, obj_frozen, 0, (3.0, 3.0, 0.30), COLOR_YELLOW)
    phys, obj_color, obj_active, _ = _place_obj(phys, obj_color, obj_active, obj_frozen, 7, (3.6, 3.0, 0.30), COLOR_BLACK)
    phys, obj_color, obj_active, _ = _place_obj(phys, obj_color, obj_active, obj_frozen, 2, (8.0, 8.0, 0.30), COLOR_YELLOW)
    phys, obj_color, obj_active, _ = _place_obj(phys, obj_color, obj_active, obj_frozen, 8, (8.6, 8.0, 0.30), COLOR_BLACK)
    # Also Pyramid 14 near (3.30, 3.0) for testing no intra-step chaining on spawns
    phys, obj_color, obj_active, _ = _place_obj(phys, obj_color, obj_active, obj_frozen, 14, (3.30, 3.7, 0.30), COLOR_PURPLE)

    rules = RuleSet.zeros(cfg)
    rule_cond = rules.rule_cond
    rule_spawns = rules.rule_spawns
    rule_active = rules.rule_active

    # Rule 0: touching(yellow_cube, black_sphere) -> [purple_cube]
    rule_cond = rule_cond.at[0].set(jnp.array([0, PRED_TOUCHING, SHAPE_CUBE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_BLACK], dtype=jnp.int32))
    rule_spawns = rule_spawns.at[0, 0].set(jnp.array([SHAPE_CUBE, COLOR_PURPLE], dtype=jnp.int32))
    rule_active = rule_active.at[0].set(True)

    # Rule 1: near(purple_cube, purple_pyramid) -> [yellow_pyramid]
    # Should NOT fire in same step as Rule 0 spawning purple_cube, SHOULD fire on next step!
    rule_cond = rule_cond.at[1].set(jnp.array([0, PRED_NEAR, SHAPE_CUBE, COLOR_PURPLE, SHAPE_PYRAMID, COLOR_PURPLE], dtype=jnp.int32))
    rule_spawns = rule_spawns.at[1, 0].set(jnp.array([SHAPE_PYRAMID, COLOR_YELLOW], dtype=jnp.int32))
    rule_active = rule_active.at[1].set(True)

    rules = rules.replace(rule_cond=rule_cond, rule_spawns=rule_spawns, rule_active=rule_active)

    # Step 1: Rule 0 fires once on smallest pair (0, 7) -> consumes 0 & 7, leaves (2, 8) untouched,
    # spawns purple cube into freed slot 0! Rule 1 does NOT chain on slot 0 in Step 1.
    phys1, act1, col1, froz1, held1 = apply_production_rules(
        rules, topo, phys, obj_shape, obj_color, obj_active, obj_frozen,
        jnp.int32(-1), jnp.float32(0.0), jnp.float32(0.0), cfg
    )
    assert bool(act1[0]) and int(col1[0]) == COLOR_PURPLE  # reused slot 0
    assert not bool(act1[7])
    assert bool(act1[2]) and bool(act1[8])  # second pair untouched (1 firing per rule)
    assert bool(act1[14]) and not bool(act1[15])  # Rule 1 did NOT fire in Step 1

    # Step 2: Rule 0 fires on (2, 8) -> spawns purple cube into slot 1;
    # Rule 1 fires on newly spawned purple cube (0) + purple pyramid (14) -> consumes both,
    # then spawns yellow pyramid reusing freed pyramid slot 14!
    phys2, act2, col2, froz2, held2 = apply_production_rules(
        rules, topo, phys1, obj_shape, col1, act1, froz1,
        held1, jnp.float32(0.0), jnp.float32(0.0), cfg
    )
    assert not bool(act2[0])  # Rule 1 consumed slot 0
    assert bool(act2[1]) and int(col2[1]) == COLOR_PURPLE  # Rule 0 spawned into slot 1
    assert bool(act2[14]) and int(col2[14]) == COLOR_YELLOW  # Rule 1 reused freed slot 14 for yellow pyramid
    assert not bool(act2[15])
    assert not bool(act2[2]) and not bool(act2[8])  # Rule 0 fired on (2, 8)


# =============================================================================
# Group 6: Engine — Frozen Anchors, Player Immunity, held_obj_idx & Negated
# =============================================================================
def test_engine_frozen_player_held_and_negated_safety() -> None:
    cfg = EnvConfig()
    topo, phys, obj_shape, obj_color, obj_active, obj_frozen = _empty_scene(cfg)
    # Frozen black cube (0) touching yellow sphere (7), and player holding sphere (7)
    phys, obj_color, obj_active, obj_frozen = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 0, (4.0, 4.0, 0.30), COLOR_BLACK, frozen=True
    )
    phys, obj_color, obj_active, obj_frozen = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 7, (4.6, 4.0, 0.30), COLOR_YELLOW, frozen=False
    )

    rules = RuleSet.zeros(cfg)
    # Rule 0: hold(player, yellow_sphere) -> [purple_pyramid] (consumes held sphere 7, NOT player 24!)
    rules = rules.replace(
        rule_cond=rules.rule_cond.at[0].set(
            jnp.array([0, PRED_HOLD, SHAPE_PLAYER, COLOR_NONE, SHAPE_SPHERE, COLOR_YELLOW], dtype=jnp.int32)
        ).at[1].set(
            # Rule 1: not(see(purple_sphere, black_sphere)) -> [] (0 instances, negated -> fires, must NOT consume slot 0!)
            jnp.array([1, PRED_SEE, SHAPE_SPHERE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_BLACK], dtype=jnp.int32)
        ),
        rule_spawns=rules.rule_spawns.at[0, 0].set(jnp.array([SHAPE_PYRAMID, COLOR_PURPLE], dtype=jnp.int32)),
        rule_active=rules.rule_active.at[0].set(True).at[1].set(True),
    )

    phys1, act1, col1, froz1, held1 = apply_production_rules(
        rules, topo, phys, obj_shape, obj_color, obj_active, obj_frozen,
        jnp.int32(7), jnp.float32(0.0), jnp.float32(0.0), cfg
    )
    assert int(held1) == -1  # held sphere consumed
    assert not bool(act1[7])
    assert bool(act1[0]) and bool(froz1[0])  # negated Rule 1 did NOT touch slot 0!
    assert bool(act1[14]) and int(col1[14]) == COLOR_PURPLE
    assert jnp.all(jnp.isfinite(phys1.player_pos))  # player untouched

    # Test frozen anchor preservation vs rule_consume_frozen=True
    phys_f, col_f, act_f, froz_f = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 7, (4.6, 4.0, 0.30), COLOR_YELLOW, frozen=False
    )
    rules_f = RuleSet.zeros(cfg).replace(
        rule_cond=RuleSet.zeros(cfg).rule_cond.at[0].set(
            jnp.array([0, PRED_TOUCHING, SHAPE_CUBE, COLOR_BLACK, SHAPE_SPHERE, COLOR_YELLOW], dtype=jnp.int32)
        ),
        rule_spawns=RuleSet.zeros(cfg).rule_spawns.at[0, 0].set(jnp.array([SHAPE_PYRAMID, COLOR_YELLOW], dtype=jnp.int32)),
        rule_active=RuleSet.zeros(cfg).rule_active.at[0].set(True),
    )
    # rule_consume_frozen[0] == False -> cube 0 remains active & frozen
    _, act_keep, _, froz_keep, _ = apply_production_rules(
        rules_f, topo, phys_f, obj_shape, col_f, act_f, froz_f, jnp.int32(-1), 0.0, 0.0, cfg
    )
    assert bool(act_keep[0]) and bool(froz_keep[0])
    assert not bool(act_keep[7])

    # rule_consume_frozen[0] == True -> cube 0 consumed and obj_frozen[0] cleared to False
    rules_consume = rules_f.replace(rule_consume_frozen=rules_f.rule_consume_frozen.at[0].set(True))
    phys_c, act_c, col_c, froz_c, _ = apply_production_rules(
        rules_consume, topo, phys_f, obj_shape, col_f, act_f, froz_f, jnp.int32(-1), 0.0, 0.0, cfg
    )
    assert not bool(act_c[0]) and not bool(froz_c[0])
    assert float(phys_c.obj_pos[0, 2]) == pytest.approx(-100.0)

    # Negated rule with non-empty rule_spawns spawns at player_forward_pos without consuming objects
    phys_neg, col_neg, act_neg, froz_neg = _empty_scene(cfg)[1], obj_color, obj_active, obj_frozen
    phys_neg = phys_neg.replace(player_pos=jnp.array([[4.0, 5.0, 0.6]], dtype=jnp.float32))
    phys_neg, col_neg, act_neg, froz_neg = _place_obj(
        phys_neg, col_neg, act_neg, froz_neg, 0, (2.0, 2.0, 0.30), COLOR_BLACK
    )
    rules_neg_spawn = RuleSet.zeros(cfg).replace(
        rule_cond=RuleSet.zeros(cfg).rule_cond.at[0].set(
            jnp.array([1, PRED_SEE, SHAPE_SPHERE, COLOR_PURPLE, SHAPE_SPHERE, COLOR_BLACK], dtype=jnp.int32)
        ),
        rule_spawns=RuleSet.zeros(cfg).rule_spawns.at[0, 0].set(
            jnp.array([SHAPE_CUBE, COLOR_YELLOW], dtype=jnp.int32)
        ),
        rule_active=RuleSet.zeros(cfg).rule_active.at[0].set(True),
    )
    phys_ns, act_ns, col_ns, _, _, dm_ns, sm_ns = apply_production_rules_with_masks(
        rules_neg_spawn, topo, phys_neg, obj_shape, col_neg, act_neg, froz_neg,
        jnp.int32(-1), jnp.float32(0.5 * math.pi), jnp.float32(0.0), cfg
    )
    assert bool(act_ns[0]) and not bool(dm_ns[0])  # existing cube untouched
    assert bool(act_ns[1]) and bool(sm_ns[1]) and int(col_ns[1]) == COLOR_YELLOW
    # player_pos=(4.0, 5.0, 0.6), yaw=pi/2 -> player_forward_pos=(4.0, 5.8, 0.6)
    assert jnp.allclose(phys_ns.obj_pos[1], jnp.array([4.0, 5.8, 0.6], dtype=jnp.float32), atol=1e-4)


# =============================================================================
# Group 7: Engine — Spawning, Pool Slices, Slot Reuse & Saturation
# =============================================================================
def test_engine_slot_reuse_clamping_and_pool_saturation() -> None:
    cfg = EnvConfig()
    topo, phys, obj_shape, obj_color, obj_active, obj_frozen = _empty_scene(cfg)
    # Elevate grid tile at (row=0, col=0) -> x in [0,1.5], y in [0,1.5] to level 2 (2.0 m)
    topo = topo.replace(grid_heights=topo.grid_heights.at[0, 0].set(2))

    # Fill ALL 7 cube slots (0..6); put 0 and 1 near corner (0.1, 0.1, 0.30) touching
    for i in range(7):
        pos = (0.1 + 0.1 * (i == 1), 0.1, 0.30) if i < 2 else (5.0 + i, 5.0, 0.30)
        phys, obj_color, obj_active, obj_frozen = _place_obj(
            phys, obj_color, obj_active, obj_frozen, i, pos, COLOR_YELLOW if i < 2 else COLOR_BLACK
        )
    # Also fill 6/7 sphere slots (7..12), leaving only slot 13 free!
    for i in range(7, 13):
        phys, obj_color, obj_active, obj_frozen = _place_obj(
            phys, obj_color, obj_active, obj_frozen, i, (8.0, 2.0 + i * 0.7, 0.30), COLOR_PURPLE
        )

    rules = RuleSet.zeros(cfg).replace(
        # Rule 0: touching(yellow_cube, yellow_cube) -> [purple_cube, black_sphere, yellow_sphere, purple_sphere, black_sphere]
        rule_cond=RuleSet.zeros(cfg).rule_cond.at[0].set(
            jnp.array([0, PRED_TOUCHING, SHAPE_CUBE, COLOR_YELLOW, SHAPE_CUBE, COLOR_YELLOW], dtype=jnp.int32)
        ),
        rule_spawns=RuleSet.zeros(cfg).rule_spawns.at[0].set(
            jnp.array(
                [
                    [SHAPE_CUBE, COLOR_PURPLE],
                    [SHAPE_SPHERE, COLOR_BLACK],
                    [SHAPE_SPHERE, COLOR_YELLOW],
                    [SHAPE_SPHERE, COLOR_PURPLE],
                ],
                dtype=jnp.int32,
            )
        ),
        rule_active=RuleSet.zeros(cfg).rule_active.at[0].set(True),
    )

    phys1, act1, col1, froz1, held1, despawn_m, spawn_m = apply_production_rules_with_masks(
        rules, topo, phys, obj_shape, obj_color, obj_active, obj_frozen,
        jnp.int32(-1), 0.0, 0.0, cfg
    )

    # Cubes 0 and 1 consumed; purple cube reused slot 0!
    assert bool(despawn_m[0]) and bool(despawn_m[1])
    assert bool(spawn_m[0])
    assert bool(act1[0]) and int(col1[0]) == COLOR_PURPLE
    assert not bool(act1[1])

    # Only 1 sphere slot (13) was free -> slot 13 spawns black sphere, remaining 2 spheres dropped safely
    assert bool(act1[13]) and int(col1[13]) == COLOR_BLACK and bool(spawn_m[13])
    assert not bool(jnp.any(act1[14:]))  # pyramid/wall slices untouched

    # Verify XY clamped >= 0.5 and Z >= floor_z (2.0) + 0.35 = 2.35
    for slot in (0, 13):
        assert float(phys1.obj_pos[slot, 0]) >= 0.5 - 1e-5
        assert float(phys1.obj_pos[slot, 1]) >= 0.5 - 1e-5
        assert float(phys1.obj_pos[slot, 2]) >= 2.35 - 1e-5
    assert bool(jnp.all(jnp.isfinite(phys1.obj_pos)))

    # Verify SHAPE_WALL spawn uses 0.75 m height clearance (z >= floor_z + 0.75)
    phys_w, col_w, act_w, froz_w = _empty_scene(cfg)[1], jnp.zeros((24,), jnp.int32), jnp.zeros((24,), jnp.bool_), jnp.zeros((24,), jnp.bool_)
    # With yaw=0.0, player_forward_pos = (1.3, 0.75, 0.6) stays inside elevated tile (0, 0) [0..1.5, 0..1.5]
    phys_w = phys_w.replace(player_pos=jnp.array([[0.5, 0.75, 0.6]], dtype=jnp.float32))
    rules_wall = RuleSet.zeros(cfg).replace(
        rule_cond=RuleSet.zeros(cfg).rule_cond.at[0].set(
            jnp.array([1, PRED_NEAR, SHAPE_CUBE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_PURPLE], dtype=jnp.int32)
        ),
        rule_spawns=RuleSet.zeros(cfg).rule_spawns.at[0, 0].set(
            jnp.array([SHAPE_WALL, COLOR_BLACK], dtype=jnp.int32)
        ),
        rule_active=RuleSet.zeros(cfg).rule_active.at[0].set(True),
    )
    phys_w1, act_w1, col_w1, _, _, _, sm_w1 = apply_production_rules_with_masks(
        rules_wall, topo, phys_w, obj_shape, col_w, act_w, froz_w,
        jnp.int32(-1), jnp.float32(0.0), jnp.float32(0.0), cfg
    )
    assert bool(act_w1[19]) and bool(sm_w1[19]) and int(col_w1[19]) == COLOR_BLACK
    assert float(phys_w1.obj_pos[19, 2]) >= 2.0 + 0.75 - 1e-5
    assert float(phys_w1.obj_pos[19, 2]) == pytest.approx(2.75, abs=1e-5)


# =============================================================================
# Group 8: Rule Hiding — Unmasked & All 3 Mechanisms
# =============================================================================
def test_hiding_unmasked_and_all_three_mechanisms() -> None:
    cfg = EnvConfig()
    cond = jnp.zeros((16, 6), dtype=jnp.int32)
    spawns = jnp.zeros((16, 4, 2), dtype=jnp.int32)
    active = jnp.zeros((16,), dtype=jnp.bool_)

    # Rule 0: touching(yellow_cube, black_sphere) -> [purple_pyramid]
    cond = cond.at[0].set(jnp.array([0, PRED_TOUCHING, SHAPE_CUBE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_BLACK], dtype=jnp.int32))
    spawns = spawns.at[0, 0].set(jnp.array([SHAPE_PYRAMID, COLOR_PURPLE], dtype=jnp.int32))
    active = active.at[0].set(True)

    # Rule 1: not(near(purple_pyramid, player)) -> [yellow_cube, black_cube]
    cond = cond.at[1].set(jnp.array([1, PRED_NEAR, SHAPE_PYRAMID, COLOR_PURPLE, SHAPE_PLAYER, COLOR_NONE], dtype=jnp.int32))
    spawns = spawns.at[1, 0].set(jnp.array([SHAPE_CUBE, COLOR_YELLOW], dtype=jnp.int32))
    spawns = spawns.at[1, 1].set(jnp.array([SHAPE_CUBE, COLOR_BLACK], dtype=jnp.int32))
    active = active.at[1].set(True)

    # Rule 2 (INACTIVE) with non-zero garbage -> must stay strictly 0
    cond = cond.at[2].set(jnp.array([1, PRED_SEE, SHAPE_CUBE, COLOR_BLACK, SHAPE_CUBE, COLOR_YELLOW], dtype=jnp.int32))
    spawns = spawns.at[2, 0].set(jnp.array([SHAPE_SPHERE, COLOR_PURPLE], dtype=jnp.int32))

    # 1. Unmasked
    unmasked = encode_rules_unmasked(cond, spawns, active, cfg)
    assert unmasked.shape == (16, 26)
    assert unmasked.dtype == jnp.int32
    assert bool(jnp.array_equal(unmasked[0, 0:6], cond[0]))
    assert bool(jnp.all(unmasked[0, 6:18] == 0))
    assert bool(jnp.array_equal(unmasked[0, 18:20], jnp.array([SHAPE_PYRAMID, COLOR_PURPLE])))
    assert bool(jnp.all(unmasked[2:] == 0))

    # 2. Mechanism 1 — Full rule hiding & Same signature invariance
    full_mask = jnp.zeros((16,), dtype=jnp.bool_).at[0].set(True).at[1].set(True)
    obs_full = mask_rules_explicit(cond, spawns, active, hidden_rule_mask=full_mask, cfg=cfg)
    expected_hidden_row = jnp.array(
        [0, PRED_HIDDEN_RULE, SHAPE_HIDDEN_RULE, COLOR_HIDDEN, SHAPE_HIDDEN_RULE, COLOR_HIDDEN]
        + [0] * 12
        + [SHAPE_HIDDEN_RULE, COLOR_HIDDEN] * 4,
        dtype=jnp.int32,
    )
    assert bool(jnp.array_equal(obs_full[0], expected_hidden_row))
    assert bool(jnp.array_equal(obs_full[1], expected_hidden_row))  # identical despite different spawns/predicates!
    assert bool(jnp.all(obs_full[2:] == 0))

    # 3. Mechanism 2 — Object hiding (consistent across conditions & spawns; player untouched)
    obs_obj = mask_rules_explicit(
        cond, spawns, active,
        hidden_obj_pairs=[(SHAPE_CUBE, COLOR_YELLOW), (SHAPE_PYRAMID, COLOR_PURPLE), (SHAPE_PLAYER, COLOR_NONE)],
        cfg=cfg,
    )
    assert int(obs_obj[0, 2]) == HIDDEN_OBJ_1 and int(obs_obj[0, 3]) == COLOR_HIDDEN
    assert int(obs_obj[0, 4]) == SHAPE_SPHERE and int(obs_obj[0, 5]) == COLOR_BLACK
    assert int(obs_obj[0, 18]) == HIDDEN_OBJ_2 and int(obs_obj[0, 19]) == COLOR_HIDDEN
    assert int(obs_obj[1, 2]) == HIDDEN_OBJ_2 and int(obs_obj[1, 3]) == COLOR_HIDDEN
    assert int(obs_obj[1, 4]) == SHAPE_PLAYER and int(obs_obj[1, 5]) == COLOR_NONE  # player never hidden
    assert int(obs_obj[1, 18]) == HIDDEN_OBJ_1 and int(obs_obj[1, 19]) == COLOR_HIDDEN

    # Empty / None args safe
    obs_noop = mask_rules_explicit(
        cond, spawns, active, hidden_obj_pairs=[], hidden_preds=[], cfg=cfg
    )
    assert bool(jnp.array_equal(obs_noop, unmasked))

    # 4. Mechanism 3 — Predicate hiding ("per_type" and "per_occurrence")
    obs_pred_type = mask_rules_explicit(
        cond, spawns, active, hidden_preds=[PRED_NEAR, PRED_TOUCHING], cfg=cfg
    )
    assert int(obs_pred_type[0, 1]) == HIDDEN_PRED_2
    assert int(obs_pred_type[1, 1]) == HIDDEN_PRED_1
    assert int(obs_pred_type[1, 0]) == 0  # negated bit cleared so negation doesn't leak
    assert int(obs_pred_type[0, 2]) == SHAPE_CUBE  # objects remain visible

    pred_rule_mask = jnp.zeros((16,), dtype=jnp.bool_).at[0].set(True).at[1].set(True)
    obs_pred_occ = mask_rules_explicit(
        cond, spawns, active, hidden_pred_rule_mask=pred_rule_mask, cfg=cfg, pred_numbering="per_occurrence"
    )
    assert int(obs_pred_occ[0, 1]) == HIDDEN_PRED_1
    assert int(obs_pred_occ[1, 1]) == HIDDEN_PRED_2

    # 5. apply_rule_hiding deterministic per rng and covers all 4 modes
    seen_modes = set()
    for seed in range(24):
        o = apply_rule_hiding(cond, spawns, active, jax.random.PRNGKey(seed), cfg)
        o2 = apply_rule_hiding(cond, spawns, active, jax.random.PRNGKey(seed), cfg)
        assert bool(jnp.array_equal(o, o2))
        assert bool(jnp.all(o[2:] == 0))
        if bool(jnp.array_equal(o, unmasked)):
            seen_modes.add(HIDING_NONE)
        elif int(o[0, 1]) == PRED_HIDDEN_RULE or int(o[1, 1]) == PRED_HIDDEN_RULE:
            seen_modes.add(HIDING_FULL_RULE)
        elif int(o[0, 1]) >= PRED_HIDDEN_PRED_BASE or int(o[1, 1]) >= PRED_HIDDEN_PRED_BASE:
            seen_modes.add(HIDING_PREDICATE)
        elif bool(jnp.any(o[:, [2, 4, 18, 20, 22, 24]] >= SHAPE_HIDDEN_OBJ_BASE)):
            seen_modes.add(HIDING_OBJECT)
    assert seen_modes == {HIDING_NONE, HIDING_FULL_RULE, HIDING_OBJECT, HIDING_PREDICATE}

    # include_visible_in_sampling=False never yields unmasked
    for seed in range(12):
        o_masked = apply_rule_hiding(
            cond, spawns, active, jax.random.PRNGKey(seed), cfg, include_visible_in_sampling=False
        )
        assert not bool(jnp.array_equal(o_masked, unmasked))

    # Empty active rules safe
    empty_obs = apply_rule_hiding(cond, spawns, jnp.zeros((16,), dtype=jnp.bool_), jax.random.PRNGKey(0), cfg)
    assert bool(jnp.all(empty_obs == 0))


def test_apply_rule_hiding_per_occurrence_distinct_tokens() -> None:
    cfg = EnvConfig()
    cond = jnp.zeros((16, 6), dtype=jnp.int32)
    spawns = jnp.zeros((16, 4, 2), dtype=jnp.int32)
    active = jnp.zeros((16,), dtype=jnp.bool_)

    # Three active rules sharing PRED_TOUCHING (with mixed negation bits)
    cond = cond.at[0].set(jnp.array([1, PRED_TOUCHING, SHAPE_CUBE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_BLACK], dtype=jnp.int32))
    spawns = spawns.at[0, 0].set(jnp.array([SHAPE_PYRAMID, COLOR_PURPLE], dtype=jnp.int32))
    cond = cond.at[1].set(jnp.array([0, PRED_TOUCHING, SHAPE_SPHERE, COLOR_PURPLE, SHAPE_PLAYER, COLOR_NONE], dtype=jnp.int32))
    spawns = spawns.at[1, 0].set(jnp.array([SHAPE_CUBE, COLOR_BLACK], dtype=jnp.int32))
    cond = cond.at[2].set(jnp.array([1, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_BLACK, SHAPE_CUBE, COLOR_PURPLE], dtype=jnp.int32))
    spawns = spawns.at[2, 0].set(jnp.array([SHAPE_SPHERE, COLOR_YELLOW], dtype=jnp.int32))
    active = active.at[0].set(True).at[1].set(True).at[2].set(True)

    rng = jax.random.PRNGKey(42)

    # per_type maps all PRED_TOUCHING rows to the same HIDDEN_PRED_1 token and clears negation
    obs_type = apply_rule_hiding(
        cond, spawns, active, rng, cfg,
        mode=HIDING_PREDICATE, hide_prob=1.0, pred_numbering="per_type",
    )
    assert [int(obs_type[r, 1]) for r in range(3)] == [HIDDEN_PRED_1, HIDDEN_PRED_1, HIDDEN_PRED_1]
    assert bool(jnp.all(obs_type[:3, 0] == 0))
    assert int(obs_type[0, 2]) == SHAPE_CUBE and int(obs_type[1, 2]) == SHAPE_SPHERE
    assert bool(jnp.all(obs_type[3:] == 0))

    # per_occurrence assigns distinct HIDDEN_PRED_k tokens (>= PRED_HIDDEN_PRED_BASE) per active row
    obs_occ = apply_rule_hiding(
        cond, spawns, active, rng, cfg,
        mode=HIDING_PREDICATE, hide_prob=1.0, pred_numbering="per_occurrence",
    )
    tokens_occ = [int(obs_occ[r, 1]) for r in range(3)]
    assert all(t >= PRED_HIDDEN_PRED_BASE for t in tokens_occ)
    assert set(tokens_occ) == {
        PRED_HIDDEN_PRED_BASE,
        PRED_HIDDEN_PRED_BASE + 1,
        PRED_HIDDEN_PRED_BASE + 2,
    }
    assert bool(jnp.all(obs_occ[:3, 0] == 0))
    assert int(obs_occ[0, 2]) == SHAPE_CUBE and int(obs_occ[1, 2]) == SHAPE_SPHERE
    assert bool(jnp.all(obs_occ[3:] == 0))


# =============================================================================
# Group 9: JAX jit + vmap Heterogeneous Batch & Multi-Step lax.scan
# =============================================================================
def test_jit_vmap_heterogeneous_batch_and_multistep_scan() -> None:
    cfg = EnvConfig()
    batch_size = 8

    topos = []
    phys_list = []
    shapes_list = []
    colors_list = []
    actives_list = []
    frozens_list = []
    rules_list = []
    held_list = []
    yaws_list = []
    pitches_list = []
    rngs_list = []

    for i in range(batch_size):
        topo, phys, obj_shape, obj_color, obj_active, obj_frozen = _empty_scene(cfg)
        phys, obj_color, obj_active, obj_frozen = _place_obj(
            phys, obj_color, obj_active, obj_frozen, 0, (4.0, 4.0, 0.30), COLOR_YELLOW, frozen=(i % 2 == 0)
        )
        phys, obj_color, obj_active, obj_frozen = _place_obj(
            phys, obj_color, obj_active, obj_frozen, 7, (4.0 + (i % 3) * 0.59, 4.0, 0.30), COLOR_BLACK
        )
        r = RuleSet.zeros(cfg)
        r = r.replace(
            goal=jnp.array([i % 2, 1 + (i % 4), SHAPE_CUBE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_BLACK], dtype=jnp.int32),
            rule_cond=r.rule_cond.at[0].set(
                jnp.array([0, PRED_TOUCHING, SHAPE_CUBE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_BLACK], dtype=jnp.int32)
            ),
            rule_spawns=r.rule_spawns.at[0, 0].set(jnp.array([SHAPE_PYRAMID, COLOR_PURPLE], dtype=jnp.int32)),
            rule_active=r.rule_active.at[0].set(True),
        )
        topos.append(topo)
        phys_list.append(phys)
        shapes_list.append(obj_shape)
        colors_list.append(obj_color)
        actives_list.append(obj_active)
        frozens_list.append(obj_frozen)
        rules_list.append(r)
        held_list.append(jnp.int32(7 if i % 2 == 0 else -1))
        yaws_list.append(jnp.float32(0.2 * i))
        pitches_list.append(jnp.float32(0.0))
        rngs_list.append(jax.random.PRNGKey(i))

    stack = lambda xs: jax.tree_util.tree_map(lambda *arrs: jnp.stack(arrs, axis=0), *xs)
    b_topo = stack(topos)
    b_phys = stack(phys_list)
    b_shape = jnp.stack(shapes_list)
    b_color = jnp.stack(colors_list)
    b_active = jnp.stack(actives_list)
    b_frozen = jnp.stack(frozens_list)
    b_rules = stack(rules_list)
    b_held = jnp.stack(held_list)
    b_yaw = jnp.stack(yaws_list)
    b_pitch = jnp.stack(pitches_list)
    b_rng = jnp.stack(rngs_list)

    vmap_goal = jax.jit(
        jax.vmap(
            lambda r, t, p, s, c, a, y, pi, h: evaluate_goal(r, t, p, s, c, a, y, pi, h, cfg)
        )
    )
    b_sat = vmap_goal(b_rules, b_topo, b_phys, b_shape, b_color, b_active, b_yaw, b_pitch, b_held)

    vmap_rules = jax.jit(
        jax.vmap(
            lambda r, t, p, s, c, a, f, h, y, pi: apply_production_rules_with_masks(
                r, t, p, s, c, a, f, h, y, pi, cfg
            )
        )
    )
    b_out = vmap_rules(b_rules, b_topo, b_phys, b_shape, b_color, b_active, b_frozen, b_held, b_yaw, b_pitch)

    vmap_hide = jax.jit(
        jax.vmap(lambda rc, rs, ra, k: apply_rule_hiding(rc, rs, ra, k, cfg))
    )
    b_obs = vmap_hide(b_rules.rule_cond, b_rules.rule_spawns, b_rules.rule_active, b_rng)
    assert b_obs.shape == (batch_size, 16, 26)

    vmap_mask_explicit = jax.jit(
        jax.vmap(
            lambda rc, ra_s, ra, hm: mask_rules_explicit(
                rc, ra_s, ra, hidden_rule_mask=hm, cfg=cfg
            )
        )
    )
    b_full_mask = jnp.ones((batch_size, 16), dtype=jnp.bool_)
    b_obs_exp = vmap_mask_explicit(
        b_rules.rule_cond, b_rules.rule_spawns, b_rules.rule_active, b_full_mask
    )
    assert b_obs_exp.shape == (batch_size, 16, 26)
    assert bool(jnp.all(b_obs_exp[:, 0, 1] == PRED_HIDDEN_RULE))

    for i in range(batch_size):
        e_sat = evaluate_goal(
            rules_list[i], topos[i], phys_list[i], shapes_list[i], colors_list[i],
            actives_list[i], yaws_list[i], pitches_list[i], held_list[i], cfg
        )
        assert bool(b_sat[i]) == bool(e_sat)
        e_phys, e_act, e_col, e_froz, e_held, e_dm, e_sm = apply_production_rules_with_masks(
            rules_list[i], topos[i], phys_list[i], shapes_list[i], colors_list[i],
            actives_list[i], frozens_list[i], held_list[i], yaws_list[i], pitches_list[i], cfg
        )
        assert jnp.allclose(b_out[0].obj_pos[i], e_phys.obj_pos)
        assert bool(jnp.all(jnp.isfinite(b_out[0].obj_pos[i])))
        assert bool(jnp.array_equal(b_out[1][i], e_act))
        assert bool(jnp.array_equal(b_out[5][i], e_dm))
        assert bool(jnp.array_equal(b_out[6][i], e_sm))
        assert int(b_out[4][i]) == int(e_held)

    # Multi-step crafting chain inside jax.lax.scan (3 steps)
    topo_s, phys_s, shape_s, col_s, act_s, froz_s = _empty_scene(cfg)
    phys_s, col_s, act_s, froz_s = _place_obj(phys_s, col_s, act_s, froz_s, 0, (5.0, 5.0, 0.30), COLOR_BLACK)
    phys_s, col_s, act_s, froz_s = _place_obj(phys_s, col_s, act_s, froz_s, 7, (5.6, 5.0, 0.30), COLOR_BLACK)
    rules_s = RuleSet.zeros(cfg)
    # Step 1: black_cube + black_sphere -> purple_cube
    # Step 2: hold(player, purple_cube) [mocked via near] -> yellow_sphere
    # Step 3: near(yellow_sphere, player) -> yellow_pyramid
    rules_s = rules_s.replace(
        rule_cond=rules_s.rule_cond
        .at[0].set(jnp.array([0, PRED_TOUCHING, SHAPE_CUBE, COLOR_BLACK, SHAPE_SPHERE, COLOR_BLACK], dtype=jnp.int32))
        .at[1].set(jnp.array([0, PRED_NEAR, SHAPE_CUBE, COLOR_PURPLE, SHAPE_PLAYER, COLOR_NONE], dtype=jnp.int32))
        .at[2].set(jnp.array([0, PRED_NEAR, SHAPE_SPHERE, COLOR_YELLOW, SHAPE_PLAYER, COLOR_NONE], dtype=jnp.int32)),
        rule_spawns=rules_s.rule_spawns
        .at[0, 0].set(jnp.array([SHAPE_CUBE, COLOR_PURPLE], dtype=jnp.int32))
        .at[1, 0].set(jnp.array([SHAPE_SPHERE, COLOR_YELLOW], dtype=jnp.int32))
        .at[2, 0].set(jnp.array([SHAPE_PYRAMID, COLOR_YELLOW], dtype=jnp.int32)),
        rule_active=rules_s.rule_active.at[0].set(True).at[1].set(True).at[2].set(True),
    )
    phys_s = phys_s.replace(player_pos=jnp.array([[5.25, 5.2, 0.6]], dtype=jnp.float32))

    def _scan_body(carry, _):
        p, a, c, f, h = carry
        return apply_production_rules(rules_s, topo_s, p, shape_s, c, a, f, h, 0.0, 0.0, cfg), None

    (fin_p, fin_a, fin_c, fin_f, fin_h), _ = jax.lax.scan(
        _scan_body, (phys_s, act_s, col_s, froz_s, jnp.int32(-1)), None, length=3
    )
    assert bool(fin_a[14]) and int(fin_c[14]) == COLOR_YELLOW  # yellow pyramid crafted on step 3!
    assert not bool(fin_a[0]) and not bool(fin_a[7])


def test_jit_vmap_apply_rule_hiding_traced_modes_and_per_occurrence() -> None:
    cfg = EnvConfig()
    modes = [HIDING_NONE, HIDING_FULL_RULE, HIDING_OBJECT, HIDING_PREDICATE]
    batch_size = len(modes)

    conds = []
    spawns_list = []
    actives = []
    rngs = []
    for i in range(batch_size):
        c = jnp.zeros((16, 6), dtype=jnp.int32)
        s = jnp.zeros((16, 4, 2), dtype=jnp.int32)
        a = jnp.zeros((16,), dtype=jnp.bool_)
        c = c.at[0].set(jnp.array([1, PRED_TOUCHING, SHAPE_CUBE, COLOR_YELLOW, SHAPE_SPHERE, COLOR_BLACK], dtype=jnp.int32))
        s = s.at[0, 0].set(jnp.array([SHAPE_PYRAMID, COLOR_PURPLE], dtype=jnp.int32))
        c = c.at[1].set(jnp.array([0, PRED_TOUCHING, SHAPE_PYRAMID, COLOR_PURPLE, SHAPE_PLAYER, COLOR_NONE], dtype=jnp.int32))
        s = s.at[1, 0].set(jnp.array([SHAPE_CUBE, COLOR_BLACK], dtype=jnp.int32))
        a = a.at[0].set(True).at[1].set(True)
        conds.append(c)
        spawns_list.append(s)
        actives.append(a)
        rngs.append(jax.random.PRNGKey(100 + i))

    b_cond = jnp.stack(conds)
    b_spawns = jnp.stack(spawns_list)
    b_active = jnp.stack(actives)
    b_rng = jnp.stack(rngs)
    b_mode = jnp.array(modes, dtype=jnp.int32)

    vmap_hide_per_type = jax.jit(
        jax.vmap(
            lambda rc, rs, ra, k, m: apply_rule_hiding(
                rc, rs, ra, k, cfg, mode=m, hide_prob=1.0, pred_numbering="per_type"
            )
        )
    )
    vmap_hide_per_occ = jax.jit(
        jax.vmap(
            lambda rc, rs, ra, k, m: apply_rule_hiding(
                rc, rs, ra, k, cfg, mode=m, hide_prob=1.0, pred_numbering="per_occurrence"
            )
        )
    )

    b_out_type = vmap_hide_per_type(b_cond, b_spawns, b_active, b_rng, b_mode)
    b_out_occ = vmap_hide_per_occ(b_cond, b_spawns, b_active, b_rng, b_mode)

    assert b_out_type.shape == (batch_size, 16, 26)
    assert b_out_occ.shape == (batch_size, 16, 26)

    # Batch 0: HIDING_NONE -> exact unmasked encoding
    unmasked_0 = encode_rules_unmasked(conds[0], spawns_list[0], actives[0], cfg)
    assert bool(jnp.array_equal(b_out_type[0], unmasked_0))
    assert bool(jnp.array_equal(b_out_occ[0], unmasked_0))

    # Batch 1: HIDING_FULL_RULE -> full rule hidden tokens on active rows
    assert bool(jnp.all(b_out_type[1, :2, 1] == PRED_HIDDEN_RULE))
    assert bool(jnp.all(b_out_type[1, :2, 2] == SHAPE_HIDDEN_RULE))
    assert bool(jnp.all(b_out_type[1, :2, 3] == COLOR_HIDDEN))
    assert bool(jnp.all(b_out_type[1, :2, 0] == 0))
    assert bool(jnp.array_equal(b_out_occ[1], b_out_type[1]))

    # Batch 2: HIDING_OBJECT -> physical objects hidden, SHAPE_PLAYER & predicates preserved
    assert int(b_out_type[2, 0, 2]) >= SHAPE_HIDDEN_OBJ_BASE and int(b_out_type[2, 0, 3]) == COLOR_HIDDEN
    assert int(b_out_type[2, 1, 4]) == SHAPE_PLAYER and int(b_out_type[2, 1, 5]) == COLOR_NONE
    assert bool(jnp.all(b_out_type[2, :2, 1] == PRED_TOUCHING))
    assert bool(jnp.array_equal(b_out_occ[2], b_out_type[2]))

    # Batch 3: HIDING_PREDICATE -> per_type shares HIDDEN_PRED_1, per_occurrence uses distinct tokens
    assert int(b_out_type[3, 0, 1]) == HIDDEN_PRED_1 and int(b_out_type[3, 1, 1]) == HIDDEN_PRED_1
    assert bool(jnp.all(b_out_type[3, :2, 0] == 0))
    assert int(b_out_type[3, 0, 2]) == SHAPE_CUBE

    assert int(b_out_occ[3, 0, 1]) >= PRED_HIDDEN_PRED_BASE
    assert int(b_out_occ[3, 1, 1]) >= PRED_HIDDEN_PRED_BASE
    assert {int(b_out_occ[3, 0, 1]), int(b_out_occ[3, 1, 1])} == {HIDDEN_PRED_1, HIDDEN_PRED_2}
    assert bool(jnp.all(b_out_occ[3, :2, 0] == 0))

    # Inactive rows remain zero and batched outputs match unbatched calls identically
    for i in range(batch_size):
        assert bool(jnp.all(b_out_type[i, 2:] == 0))
        assert bool(jnp.all(b_out_occ[i, 2:] == 0))
        u_type = apply_rule_hiding(
            conds[i], spawns_list[i], actives[i], rngs[i], cfg,
            mode=b_mode[i], hide_prob=1.0, pred_numbering="per_type",
        )
        u_occ = apply_rule_hiding(
            conds[i], spawns_list[i], actives[i], rngs[i], cfg,
            mode=b_mode[i], hide_prob=1.0, pred_numbering="per_occurrence",
        )
        assert bool(jnp.array_equal(b_out_type[i], u_type))
        assert bool(jnp.array_equal(b_out_occ[i], u_occ))


# =============================================================================
# Group 10: Fused see_matrix_call Hook, Zero Eager Init & GPU CUDA LOS Parity
# =============================================================================
def test_see_matrix_call_dependency_injection_and_zero_eager_init() -> None:
    from xland_jax.rules.predicates import compute_see_matrix

    cfg = EnvConfig()
    topo, phys, obj_shape, obj_color, obj_active, obj_frozen = _empty_scene(cfg)
    phys, obj_color, obj_active, _ = _place_obj(
        phys, obj_color, obj_active, obj_frozen, 0, (6.0, 2.0, 0.8), COLOR_YELLOW
    )

    # 1. Custom see_matrix_call returning a matrix overrides fallback LOS
    called = {"count": 0}

    class _OverrideLOS:
        def see_matrix_call(self, topology, physics_state, o_shape, o_active, yaw, pitch):
            called["count"] += 1
            return jnp.zeros((cfg.max_objects + 1, cfg.max_objects + 1), dtype=jnp.bool_)

    mat_override = compute_see_matrix(
        topo, phys, obj_shape, obj_active, jnp.float32(0.0), jnp.float32(0.0), cfg,
        los_fn=_OverrideLOS(),
    )
    assert called["count"] == 1
    assert not bool(jnp.any(mat_override))

    # 2. Custom see_matrix_call returning None cleanly falls back to batch_call / check_line_of_sight
    class _NoneFallbackLOS:
        def see_matrix_call(self, topology, physics_state, o_shape, o_active, yaw, pitch):
            return None

        def __call__(self, *args):
            return jnp.bool_(True)

    mat_fallback = compute_see_matrix(
        topo, phys, obj_shape, obj_active, jnp.float32(0.0), jnp.float32(0.0), cfg,
        los_fn=_NoneFallbackLOS(),
    )
    assert bool(mat_fallback[cfg.max_objects, 0])

    # 3. Zero eager JAX backend initialization when importing renderer + rules
    code = (
        "import jax._src.xla_bridge as xb; "
        "import xland_jax.renderer; "
        "import xland_jax.renderer.cuda_ffi; "
        "import xland_jax.rules; "
        "assert xb._backends == {}, f'Unexpected eager JAX backends: {xb._backends}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_cuda_see_matrix_gpu_parity() -> None:
    if jax.default_backend() != "gpu":
        pytest.skip("CUDA FFI compute_see_matrix parity test requires GPU backend.")

    import os
    import numpy as np
    from xland_jax.env import _BoundLOS
    from xland_jax.renderer.cuda_ffi import compute_see_matrix_cuda, is_cuda_los_enabled
    from xland_jax.rules.predicates import compute_see_matrix
    from xland_jax.tasks.probes import get_probe_task

    assert is_cuda_los_enabled(), "Expected CUDA LOS FFI to be enabled on GPU"

    cfg = EnvConfig()
    bound_los = _BoundLOS(cfg)
    probe_names = [
        "antimatter",
        "antimatter_with_creation",
        "protect_the_egg",
        "dont_peek",
        "two_doors",
        "navigation_hold_up_high",
    ]
    rng = np.random.default_rng(12345)

    topos = []
    phys_list = []
    shapes_list = []
    actives_list = []
    yaws = []
    pitches = []

    for name in probe_names:
        task = get_probe_task(name, cfg=cfg)
        topo = task.topology
        slot_shapes = jnp.asarray(cfg.pool.slot_shapes(), dtype=jnp.int32)
        obj_shape = jnp.where(
            task.init_obj_active & (task.init_obj_shape != SHAPE_NONE),
            task.init_obj_shape,
            slot_shapes,
        )
        phys = PhysicsState.zeros(cfg).replace(
            player_pos=topo.spawn_pos[None, :],
            obj_pos=task.init_obj_pos,
        )
        for _ in range(4):
            q_rand = rng.normal(size=(cfg.max_objects, 4)).astype(np.float32)
            q_rand /= np.maximum(np.linalg.norm(q_rand, axis=-1, keepdims=True), 1e-6)
            topos.append(topo)
            phys_list.append(phys.replace(obj_quat=jnp.asarray(q_rand, dtype=jnp.float32)))
            shapes_list.append(obj_shape)
            actives_list.append(task.init_obj_active)
            yaws.append(float(rng.uniform(-math.pi, math.pi)))
            pitches.append(float(rng.uniform(-1.0, 1.0)))

    # Add synthetic stressed scene with ramps, rotated walls, cubes, spheres, and pyramids
    topo_s, phys_s, shape_s, col_s, act_s, froz_s = _empty_scene(cfg)
    topo_s = topo_s.replace(
        box_pos=topo_s.box_pos.at[0].set(jnp.array([5.0, 5.0, 1.0], dtype=jnp.float32)),
        box_size=topo_s.box_size.at[0].set(jnp.array([0.3, 1.5, 1.2], dtype=jnp.float32)),
        box_active=topo_s.box_active.at[0].set(True),
        ramp_pos=topo_s.ramp_pos.at[0].set(jnp.array([7.5, 4.0, 0.5], dtype=jnp.float32)),
        ramp_yaw=topo_s.ramp_yaw.at[0].set(jnp.float32(0.7)),
        ramp_size=topo_s.ramp_size.at[0].set(jnp.array([0.8, 0.6, 0.5], dtype=jnp.float32)),
        ramp_active=topo_s.ramp_active.at[0].set(True),
    )
    phys_s = phys_s.replace(player_pos=jnp.array([[2.0, 4.0, 0.6]], dtype=jnp.float32))
    q_z35 = (math.cos(math.radians(17.5)), 0.0, 0.0, math.sin(math.radians(17.5)))
    q_x25 = (math.cos(math.radians(12.5)), math.sin(math.radians(12.5)), 0.0, 0.0)
    phys_s, col_s, act_s, froz_s = _place_obj(phys_s, col_s, act_s, froz_s, 0, (4.0, 4.2, 0.4), COLOR_YELLOW, quat=q_z35)
    phys_s, col_s, act_s, froz_s = _place_obj(phys_s, col_s, act_s, froz_s, 7, (6.5, 4.8, 0.5), COLOR_BLACK)
    phys_s, col_s, act_s, froz_s = _place_obj(phys_s, col_s, act_s, froz_s, 14, (8.8, 4.0, 0.4), COLOR_PURPLE, quat=q_x25)
    phys_s, col_s, act_s, froz_s = _place_obj(phys_s, col_s, act_s, froz_s, 19, (5.8, 3.2, 0.75), COLOR_BLACK, quat=q_z35)
    for y_v, p_v in [(0.0, 0.0), (0.3, -0.1), (-0.4, 0.2), (math.pi, 0.0)]:
        topos.append(topo_s)
        phys_list.append(phys_s)
        shapes_list.append(shape_s)
        actives_list.append(act_s)
        yaws.append(y_v)
        pitches.append(p_v)

    stack = lambda xs: jax.tree_util.tree_map(lambda *arrs: jnp.stack(arrs, axis=0), *xs)
    b_topo = stack(topos)
    b_phys = stack(phys_list)
    b_shape = jnp.stack(shapes_list)
    b_active = jnp.stack(actives_list)
    b_yaw = jnp.array(yaws, dtype=jnp.float32)
    b_pitch = jnp.array(pitches, dtype=jnp.float32)

    # Reference pure-JAX via _BoundLOS with XLAND_USE_CUDA_LOS=0
    prev_env = os.environ.get("XLAND_USE_CUDA_LOS")
    try:
        os.environ["XLAND_USE_CUDA_LOS"] = "0"
        ref_fn = jax.jit(
            jax.vmap(
                lambda t, p, s, a, y, pi: compute_see_matrix(
                    t, p, s, a, y, pi, cfg=cfg, los_fn=bound_los
                )
            )
        )
        ref_mat = np.asarray(ref_fn(b_topo, b_phys, b_shape, b_active, b_yaw, b_pitch))

        os.environ["XLAND_USE_CUDA_LOS"] = "1"
        cuda_via_bound_fn = jax.jit(
            jax.vmap(
                lambda t, p, s, a, y, pi: compute_see_matrix(
                    t, p, s, a, y, pi, cfg=cfg, los_fn=bound_los
                )
            )
        )
        cuda_direct_fn = jax.jit(
            jax.vmap(
                lambda t, p, s, a, y, pi: compute_see_matrix_cuda(
                    t, p.obj_pos, p.obj_quat, s, a, p.player_pos, y, pi, cfg=cfg
                )
            )
        )
        cuda_mat = np.asarray(cuda_via_bound_fn(b_topo, b_phys, b_shape, b_active, b_yaw, b_pitch))
        cuda_direct = np.asarray(cuda_direct_fn(b_topo, b_phys, b_shape, b_active, b_yaw, b_pitch))
    finally:
        if prev_env is None:
            os.environ.pop("XLAND_USE_CUDA_LOS", None)
        else:
            os.environ["XLAND_USE_CUDA_LOS"] = prev_env

    assert np.array_equal(cuda_mat, cuda_direct)

    # Verify 100% boolean parity across ALL active pairs + player row + diagonal
    n_obj = cfg.max_objects
    ent_active = np.concatenate(
        [np.asarray(b_active) & (np.asarray(b_shape) != SHAPE_NONE), np.ones((len(yaws), 1), dtype=bool)],
        axis=-1,
    )
    active_pair_mask = ent_active[:, :, None] & ent_active[:, None, :]
    assert np.array_equal(cuda_mat & active_pair_mask, ref_mat & active_pair_mask), (
        f"Mismatch count on active pairs: {int(np.sum((cuda_mat != ref_mat) & active_pair_mask))}"
    )
    # Player self-see is always False; object self-see diagonal is True
    assert not bool(np.any(cuda_mat[:, n_obj, n_obj]))
    for i in range(n_obj):
        assert bool(np.all(cuda_mat[:, i, i]))
