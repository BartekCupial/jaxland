"""MuJoCo MJX 4.0.1 physics backend implementing ``PhysicsBackend``."""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

from xland_jax.config import EnvConfig
from xland_jax.physics.geometry import (
    CUBE_HALF_EXTENTS,
    CUBE_MASS,
    PARKING_POS_Z,
    PLAYER_MASS,
    PYRAMID_MASS,
    SPHERE_MASS,
    SPHERE_RADIUS,
    TERRAIN_PARKING_Z,
    WALL_HALF_EXTENTS,
    WALL_MASS,
    clamp_norm,
    compute_entity_distances,
    gaze_raycast_grab,
    quat_rotate,
    ramp_to_tilted_box,
    safe_quat_normalize,
    yaw_pitch_to_dir,
)
from xland_jax.types import (
    SHAPE_PYRAMID,
    SHAPE_SPHERE,
    SHAPE_WALL,
    PhysicsState,
    TaskSpec,
)


def _build_mjcf_xml(
    cfg: EnvConfig,
    solver: str,
    iterations: int,
    max_geom_pairs: int,
    max_contact_points: int,
    internal_substeps: int,
) -> str:
    """Build parameterized MJCF XML string for XLand 2.0 scene (pure Python, JIT-safe)."""
    wx, wy = cfg.arena_size_xy
    dt_sub = float(cfg.dt_physics) / max(1, int(internal_substeps))
    h_wall = max(float(cfg.wall_height), 20.0)
    z_bot = -0.5
    ht = 0.25
    hh = 0.5 * (h_wall - z_bot)
    pz_wall = 0.5 * (h_wall + z_bot)
    s = 3
    seg_x = (wx + 4.0 * ht) / s
    seg_y = (wy + 4.0 * ht) / s
    hx_seg = 0.5 * seg_x + 0.02
    hy_seg = 0.5 * seg_y + 0.02

    pwall_specs = []
    for k in range(s):
        cy = -2.0 * ht + (k + 0.5) * seg_y
        pwall_specs.append(((-ht, cy, pz_wall), (ht, hy_seg, hh)))
        pwall_specs.append(((wx + ht, cy, pz_wall), (ht, hy_seg, hh)))
    for k in range(s):
        cx = -2.0 * ht + (k + 0.5) * seg_x
        pwall_specs.append(((cx, -ht, pz_wall), (hx_seg, ht, hh)))
        pwall_specs.append(((cx, wy + ht, pz_wall), (hx_seg, ht, hh)))

    pwall_lines = []
    for k, ((px, py, pz), (sx, sy, sz)) in enumerate(pwall_specs):
        pwall_lines.append(
            f'<geom name="pwall_{k}" type="box" pos="{px:.4f} {py:.4f} {pz:.4f}" '
            f'size="{sx:.4f} {sy:.4f} {sz:.4f}" contype="1" conaffinity="2" '
            f'priority="1" condim="1" friction="0.0 0.0 0.0" solref="0.02 1.0" solimp="0.9 0.95 0.001"/>'
        )

    tbox_lines = []
    for k in range(cfg.max_terrain_boxes):
        tbox_lines.append(
            f'<geom name="tbox_{k}" type="box" pos="0 0 {TERRAIN_PARKING_Z}" '
            f'size="0.01 0.01 0.01" contype="1" conaffinity="2" '
            f'friction="0.6 0.005 0.0001" solref="0.06 1.0" solimp="0.9 0.95 0.001"/>'
        )

    ramp_lines = []
    for k in range(cfg.max_ramps):
        ramp_lines.append(
            f'<geom name="ramp_{k}" type="box" pos="0 0 {TERRAIN_PARKING_Z}" '
            f'size="0.01 0.01 0.01" contype="1" conaffinity="2" '
            f'friction="0.2 0.005 0.0001" solref="0.06 1.0" solimp="0.9 0.95 0.001"/>'
        )

    # Player upright capsule: radius=0.35, cylinder half_len=0.25 -> total height=1.20m
    hl = max(0.01, 0.5 * cfg.player_height - cfg.player_radius)
    player_xml = (
        f'<body name="player_0" pos="0 0 0">\n'
        f'  <joint name="p_x" type="slide" axis="1 0 0" damping="0"/>\n'
        f'  <joint name="p_y" type="slide" axis="0 1 0" damping="0"/>\n'
        f'  <joint name="p_z" type="slide" axis="0 0 1" damping="0"/>\n'
        f'  <geom name="player_geom" type="capsule" size="{cfg.player_radius:.4f} {hl:.4f}" '
        f'mass="{PLAYER_MASS:.4f}" contype="2" conaffinity="3" '
        f'priority="1" condim="1" friction="0.0 0.0 0.0" solref="0.06 1.0" solimp="0.9 0.95 0.001"/>\n'
        f'</body>'
    )

    slot_shapes = cfg.pool.slot_shapes()
    obj_lines = []
    for i, shp in enumerate(slot_shapes):
        park_x = 20.0 * (i + 1)
        if shp == SHAPE_SPHERE:
            geom_tag = (
                f'<geom name="obj_g_{i}" type="sphere" size="{SPHERE_RADIUS:.4f}" '
                f'mass="{SPHERE_MASS:.4f}" contype="2" conaffinity="3" '
                f'friction="0.6 0.005 0.0001" solref="0.06 1.0" solimp="0.9 0.95 0.001"/>'
            )
        elif shp == SHAPE_PYRAMID:
            geom_tag = (
                f'<geom name="obj_g_{i}" type="mesh" mesh="pyramid_mesh" '
                f'mass="{PYRAMID_MASS:.4f}" contype="2" conaffinity="3" '
                f'friction="0.6 0.005 0.0001" solref="0.06 1.0" solimp="0.9 0.95 0.001"/>'
            )
        elif shp == SHAPE_WALL:
            w_hx, w_hy, w_hz = WALL_HALF_EXTENTS
            geom_tag = (
                f'<geom name="obj_g_{i}" type="box" size="{w_hx:.4f} {w_hy:.4f} {w_hz:.4f}" '
                f'mass="{WALL_MASS:.4f}" contype="2" conaffinity="3" '
                f'friction="0.6 0.005 0.0001" solref="0.06 1.0" solimp="0.9 0.95 0.001"/>'
            )
        else:
            cx, cy, cz = CUBE_HALF_EXTENTS
            geom_tag = (
                f'<geom name="obj_g_{i}" type="box" size="{cx:.4f} {cy:.4f} {cz:.4f}" '
                f'mass="{CUBE_MASS:.4f}" contype="2" conaffinity="3" '
                f'friction="0.6 0.005 0.0001" solref="0.06 1.0" solimp="0.9 0.95 0.001"/>'
            )
        obj_lines.append(
            f'<body name="obj_{i}" pos="{park_x:.1f} 0 {PARKING_POS_Z:.1f}" gravcomp="0">\n'
            f'  <freejoint name="obj_j_{i}"/>\n'
            f'  {geom_tag}\n'
            f'</body>'
        )

    # Single finite floor slab box covering [-0.5, W_x+0.5] x [-0.5, W_y+0.5] at z in [-0.5, 0.0]
    # Avoids internal floor-tile seam contacts while staying clear of parked objects at x >= 20
    floor_lines = [
        f'<geom name="floor_main" type="box" '
        f'pos="{0.5 * wx:.4f} {0.5 * wy:.4f} -0.2500" '
        f'size="{0.5 * wx + 0.5:.4f} {0.5 * wy + 0.5:.4f} 0.2500" '
        f'contype="1" conaffinity="2" friction="0.6 0.005 0.0001" '
        f'solref="0.06 1.0" solimp="0.9 0.95 0.001"/>'
    ]

    return (
        f'<mujoco model="xland2">\n'
        f'  <option timestep="{dt_sub:.8f}" integrator="implicitfast" '
        f'solver="{solver}" cone="pyramidal" jacobian="auto" '
        f'iterations="{iterations}" ls_iterations="4" gravity="0 0 -9.81"/>\n'
        f'  <custom>\n'
        f'    <numeric name="max_geom_pairs" data="{max_geom_pairs}"/>\n'
        f'    <numeric name="max_contact_points" data="{max_contact_points}"/>\n'
        f'  </custom>\n'
        f'  <asset>\n'
        f'    <mesh name="pyramid_mesh" '
        f'vertex="-0.3 -0.3 -0.3  0.3 -0.3 -0.3  0.3 0.3 -0.3  -0.3 0.3 -0.3  0 0 0.3"/>\n'
        f'  </asset>\n'
        f'  <worldbody>\n'
        f'    {"".join(floor_lines)}\n'
        f'    {"".join(pwall_lines)}\n'
        f'    {"".join(tbox_lines)}\n'
        f'    {"".join(ramp_lines)}\n'
        f'    {player_xml}\n'
        f'    {"".join(obj_lines)}\n'
        f'  </worldbody>\n'
        f'</mujoco>'
    )


@functools.lru_cache(maxsize=16)
def _get_cached_mjx_assets(
    cfg: EnvConfig,
    solver: str,
    iterations: int,
    max_geom_pairs: int,
    max_contact_points: int,
    internal_substeps: int,
) -> dict[str, Any]:
    """Compile and cache MjModel, base mjx.Model, and index slices."""
    with jax.ensure_compile_time_eval():
        xml = _build_mjcf_xml(
            cfg, solver, iterations, max_geom_pairs, max_contact_points, internal_substeps
        )
        m_cpu = mujoco.MjModel.from_xml_string(xml)
        mx = mjx.put_model(m_cpu, impl="jax")
        lin_damp = 0.2
        ang_damp = 1.0
        obj_damp = jnp.tile(
            jnp.array(
                [lin_damp, lin_damp, lin_damp, ang_damp, ang_damp, ang_damp],
                dtype=mx.dof_damping.dtype,
            ),
            cfg.max_objects,
        )
        mx = mx.replace(dof_damping=mx.dof_damping.at[3:].set(obj_damp))
        dx_template = mjx.make_data(mx, impl="jax")

        tbox_ids = [mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, f"tbox_{k}") for k in range(cfg.max_terrain_boxes)]
        ramp_ids = [mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, f"ramp_{k}") for k in range(cfg.max_ramps)]
        player_geom_id = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, "player_geom")
        player_body_id = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_BODY, "player_0")
        obj_body_ids = [mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_BODY, f"obj_{i}") for i in range(cfg.max_objects)]

        tbox_start, tbox_end = tbox_ids[0], tbox_ids[-1] + 1
        ramp_start, ramp_end = ramp_ids[0], ramp_ids[-1] + 1
        assert tbox_ids == list(range(tbox_start, tbox_end))
        assert ramp_ids == list(range(ramp_start, ramp_end))

        obj_body_start, obj_body_end = obj_body_ids[0], obj_body_ids[-1] + 1
        assert obj_body_ids == list(range(obj_body_start, obj_body_end))

        parked_obj_pos = jnp.array(
            [[20.0 * (i + 1), 0.0, PARKING_POS_Z] for i in range(cfg.max_objects)],
            dtype=jnp.float32,
        )
        return {
            "mx": mx,
            "dx_template": dx_template,
            "tbox_slice": slice(tbox_start, tbox_end),
            "ramp_slice": slice(ramp_start, ramp_end),
            "player_geom_id": int(player_geom_id),
            "player_body_id": int(player_body_id),
            "obj_body_slice": slice(obj_body_start, obj_body_end),
            "parked_obj_pos": parked_obj_pos,
        }


class MJXPhysicsBackend:
    """MuJoCo MJX (``impl='jax'``) rigid-body physics backend conforming to ``PhysicsBackend``."""

    def __init__(
        self,
        solver: str = "Newton",
        iterations: int = 6,
        max_geom_pairs: int = 128,
        max_contact_points: int = 192,
        internal_substeps: int = 4,
        cfg: EnvConfig | None = None,
    ) -> None:
        solver_key = solver.lower()
        if solver_key == "pgs":
            raise ValueError(
                "MJX 4.0.1 does not support the 'pgs' solver (mjSOL_PGS); "
                "use 'cg' or 'newton'."
            )
        solver_map = {"cg": "CG", "newton": "Newton"}
        if solver_key not in solver_map:
            raise ValueError(
                f"Unsupported MJX solver: {solver!r}. Expected 'cg' or 'newton'."
            )
        if internal_substeps < 1:
            raise ValueError(f"internal_substeps must be >= 1, got {internal_substeps}")
        self.solver = solver_map[solver_key]
        self.iterations = iterations
        self.max_geom_pairs = max_geom_pairs
        self.max_contact_points = max_contact_points
        self.internal_substeps = int(internal_substeps)
        self.cfg = cfg if cfg is not None else EnvConfig()

    def _assets(self, cfg: EnvConfig) -> dict[str, Any]:
        return _get_cached_mjx_assets(
            cfg,
            self.solver,
            self.iterations,
            self.max_geom_pairs,
            self.max_contact_points,
            self.internal_substeps,
        )

    def _build_env_model(
        self,
        task: TaskSpec,
        obj_active: jax.Array,
        obj_frozen: jax.Array,
        cfg: EnvConfig,
    ) -> mjx.Model:
        assets = self._assets(cfg)
        mx: mjx.Model = assets["mx"]
        topo = task.topology

        # Terrain boxes
        parked_tpos = jnp.broadcast_to(
            jnp.array([0.0, 0.0, TERRAIN_PARKING_Z], dtype=jnp.float32), topo.box_pos.shape
        )
        parked_tsize = jnp.broadcast_to(
            jnp.array([0.01, 0.01, 0.01], dtype=jnp.float32), topo.box_size.shape
        )
        tbox_pos = jnp.where(topo.box_active[:, None], topo.box_pos, parked_tpos)
        tbox_size = jnp.where(
            topo.box_active[:, None], jnp.maximum(topo.box_size, 1e-3), parked_tsize
        )
        tbox_rbound = jnp.linalg.norm(tbox_size, axis=-1)

        # Tilted-box ramps
        rbox_pos, rbox_quat, rbox_size = ramp_to_tilted_box(
            topo.ramp_pos, topo.ramp_yaw, topo.ramp_size, topo.ramp_active
        )
        rbox_rbound = jnp.linalg.norm(rbox_size, axis=-1)

        m_dtype = mx.geom_pos.dtype
        tb_sl = assets["tbox_slice"]
        rm_sl = assets["ramp_slice"]
        geom_pos = mx.geom_pos.at[tb_sl].set(tbox_pos.astype(m_dtype)).at[rm_sl].set(rbox_pos.astype(m_dtype))
        geom_quat = mx.geom_quat.at[rm_sl].set(rbox_quat.astype(m_dtype))
        geom_size = mx.geom_size.at[tb_sl].set(tbox_size.astype(m_dtype)).at[rm_sl].set(rbox_size.astype(m_dtype))
        geom_rbound = mx.geom_rbound.at[tb_sl].set(tbox_rbound.astype(m_dtype)).at[rm_sl].set(rbox_rbound.astype(m_dtype))

        # Dynamic vs frozen/inactive object armature & gravcomp
        # Keep nominal body_mass/body_inertia/invweight0 to avoid 40,000:1 efc_D ill-conditioning.
        immobile = obj_frozen | (~obj_active)
        ob_sl = assets["obj_body_slice"]
        body_gravcomp = mx.body_gravcomp.at[ob_sl].set(
            jnp.where(immobile, jnp.asarray(1.0, dtype=m_dtype), jnp.asarray(0.0, dtype=m_dtype))
        )
        dof_immobile = jnp.repeat(immobile, 6)
        dof_armature = mx.dof_armature.at[3:].set(
            jnp.where(dof_immobile, jnp.asarray(5000.0, dtype=m_dtype), jnp.asarray(0.0, dtype=m_dtype))
        )

        return mx.replace(
            geom_pos=geom_pos,
            geom_quat=geom_quat,
            geom_size=geom_size,
            geom_rbound=geom_rbound,
            body_gravcomp=body_gravcomp,
            dof_armature=dof_armature,
        )

    def _pack_qpos(
        self,
        player_pos: jax.Array,
        obj_pos: jax.Array,
        obj_quat: jax.Array,
        active_mask: jax.Array,
        cfg: EnvConfig,
    ) -> jax.Array:
        assets = self._assets(cfg)
        q_pos = jnp.where(active_mask[:, None], obj_pos, assets["parked_obj_pos"])
        id_quat = jnp.broadcast_to(
            jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), obj_quat.shape
        )
        q_quat = jnp.where(active_mask[:, None], safe_quat_normalize(obj_quat), id_quat)
        obj_q = jnp.concatenate([q_pos, q_quat], axis=-1).reshape(-1)
        return jnp.concatenate([player_pos[0], obj_q], axis=0)

    def init_physics(self, task: TaskSpec, cfg: EnvConfig) -> PhysicsState:
        n = cfg.max_objects
        p = cfg.num_players
        active = task.init_obj_active

        parked_ext = jnp.broadcast_to(
            jnp.array([0.0, 0.0, PARKING_POS_Z], dtype=jnp.float32), (n, 3)
        )
        obj_pos = jnp.where(active[:, None], task.init_obj_pos, parked_ext)
        obj_quat = jnp.broadcast_to(
            jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (n, 4)
        ).copy()
        player_pos = jnp.broadcast_to(task.topology.spawn_pos[None, :], (p, 3)).copy()

        qpos = self._pack_qpos(player_pos, obj_pos, obj_quat, active, cfg)
        qvel = jnp.zeros((3 + 6 * n,), dtype=jnp.float32)

        return PhysicsState(
            player_pos=player_pos,
            player_vel=jnp.zeros((p, 3), dtype=jnp.float32),
            obj_pos=obj_pos,
            obj_quat=obj_quat,
            obj_vel=jnp.zeros((n, 3), dtype=jnp.float32),
            obj_angvel=jnp.zeros((n, 3), dtype=jnp.float32),
            backend_state={
                "qpos": qpos,
                "qvel": qvel,
                "parked_obj_pos": self._assets(cfg)["parked_obj_pos"],
            },
        )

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
        assets = self._assets(cfg)
        n = cfg.max_objects
        m_env = self._build_env_model(task, obj_active, obj_frozen, cfg)
        dx_t: mjx.Data = assets["dx_template"]

        # Sync qpos/qvel from PhysicsState (maintaining distinct internal parking for inactive slots)
        qpos = self._pack_qpos(
            physics_state.player_pos,
            physics_state.obj_pos,
            physics_state.obj_quat,
            obj_active,
            cfg,
        )
        # Convert world angvel to body-local frame for MJX freejoints
        obj_ang_local = jax.vmap(
            lambda q, w: quat_rotate(
                jnp.array([q[0], -q[1], -q[2], -q[3]], dtype=jnp.float32), w
            )
        )(safe_quat_normalize(physics_state.obj_quat), physics_state.obj_angvel)
        obj_qvel = jnp.where(
            (obj_active & (~obj_frozen))[:, None, None],
            jnp.stack([physics_state.obj_vel, obj_ang_local], axis=1),
            0.0,
        ).reshape(-1)
        qvel = jnp.concatenate([physics_state.player_vel[0], obj_qvel], axis=0)

        # Gaze & interact state machine prior to substeps
        eye_pos = physics_state.player_pos[0] + jnp.array(
            [0.0, 0.0, cfg.render.eye_height_offset], dtype=jnp.float32
        )
        gaze_dir = yaw_pitch_to_dir(player_yaw, player_pitch)

        safe_held = jnp.clip(held_obj_idx, 0, n - 1)
        held_dist_pre = jnp.linalg.norm(physics_state.obj_pos[safe_held] - eye_pos)
        held_still_valid = (
            (held_obj_idx >= 0)
            & (held_obj_idx < n)
            & obj_active[safe_held]
            & (~obj_frozen[safe_held])
            & (held_dist_pre <= cfg.max_reach + 0.7)
        )
        curr_held = jnp.where(held_still_valid, safe_held, jnp.int32(-1))

        interact = action[5]
        grab_hit = gaze_raycast_grab(
            eye_pos,
            gaze_dir,
            task.topology,
            physics_state.obj_pos,
            physics_state.obj_quat,
            obj_active,
            obj_frozen,
            cfg,
        )
        do_grab = (curr_held < 0) & (interact == 1)
        do_release = (curr_held >= 0) & ((interact == 2) | (interact == 3))
        do_throw = (curr_held >= 0) & (interact == 3)

        new_held = jnp.where(do_grab, grab_hit, jnp.where(do_release, jnp.int32(-1), curr_held))

        # Apply throw velocity immediately to released slot
        throw_vel = (
            physics_state.player_vel[0]
            + 8.5 * gaze_dir
            + jnp.array([0.0, 0.0, 1.5], dtype=jnp.float32)
        )
        qvel_obj_mat = qvel[3:].reshape(n, 6)
        throw_mask = do_throw & (jnp.arange(n, dtype=jnp.int32) == curr_held)
        qvel_obj_mat = jnp.where(
            throw_mask[:, None],
            qvel_obj_mat.at[:, :3].set(throw_vel),
            qvel_obj_mat,
        )
        qvel = jnp.concatenate([qvel[:3], qvel_obj_mat.reshape(-1)], axis=0)

        # Horizontal locomotion target from action[0:2]
        fwd_xy = jnp.array([jnp.cos(player_yaw), jnp.sin(player_yaw)], dtype=jnp.float32)
        left_xy = jnp.array([-jnp.sin(player_yaw), jnp.cos(player_yaw)], dtype=jnp.float32)
        fb = jnp.where(action[0] == 1, 1.0, jnp.where(action[0] == 2, -1.0, 0.0))
        lr = jnp.where(action[1] == 1, 1.0, jnp.where(action[1] == 2, -1.0, 0.0))
        move_dir = fb * fwd_xy + lr * left_xy
        move_norm = jnp.linalg.norm(move_dir)
        move_unit = jnp.where(move_norm > 1e-5, move_dir / jnp.maximum(move_norm, 1e-5), 0.0)
        v_target_xy = 4.0 * move_unit
        want_jump = action[4] == 1

        # Precompute static constants for substep loop
        p_geom_id = assets["player_geom_id"]
        p_body_id = assets["player_body_id"]
        obj_body_start = assets["obj_body_slice"].start
        parked_qpos = jnp.concatenate(
            [
                assets["parked_obj_pos"],
                jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (n, 4)),
            ],
            axis=-1,
        )
        immobile_mask = obj_frozen | (~obj_active)

        d0 = dx_t.replace(qpos=qpos.astype(dx_t.qpos.dtype), qvel=qvel.astype(dx_t.qvel.dtype))
        # Run kinematics + collision once to inspect initial ground contact before substep 0
        d0 = mjx.forward(m_env, d0)
        d0 = d0.replace(
            qpos=d0.qpos.astype(jnp.float32),
            qvel=d0.qvel.astype(jnp.float32),
        )

        def _substep(i_sub, carry):
            d, _ = carry
            prev_obj_qpos = d.qpos[3:].reshape(n, 7)

            # Ground contact check for player capsule
            c = d._impl.contact
            is_g1 = c.geom1 == p_geom_id
            is_g2 = c.geom2 == p_geom_id
            # frame[:, 0] points geom1 -> geom2, so outward normal on player is -frame[0] if g1 else +frame[0]
            nz_on_p = jnp.where(is_g1, -c.frame[:, 0, 2], c.frame[:, 0, 2])
            ground_hit = (is_g1 | is_g2) & (c.dist <= 0.04) & (nz_on_p > 0.45)
            grounded = jnp.any(ground_hit)

            # Jump impulse on first substep when grounded
            can_jump = want_jump & grounded & (i_sub == 0) & (d.qvel[2] <= 1.0)
            vz_new = jnp.where(can_jump, jnp.float32(3.2), d.qvel[2])
            d_qvel = d.qvel.at[2].set(vz_new)

            # Horizontal velocity drive (strong when grounded, lighter when airborne)
            drive_gain = jnp.where(grounded, jnp.float32(18.0), jnp.float32(4.0))
            f_xy = clamp_norm(
                PLAYER_MASS * drive_gain * (v_target_xy - d_qvel[:2]),
                jnp.float32(1800.0),
            )
            xfrc = jnp.zeros(d.xfrc_applied.shape, dtype=d.xfrc_applied.dtype)
            xfrc = xfrc.at[p_body_id, :2].set(f_xy.astype(xfrc.dtype))

            # Held object PD spring
            curr_p_pos = d.qpos[:3]
            curr_eye = curr_p_pos + jnp.array(
                [0.0, 0.0, cfg.render.eye_height_offset], dtype=jnp.float32
            )
            anchor = curr_eye + 1.25 * gaze_dir
            anchor = anchor.at[2].set(jnp.maximum(anchor[2], jnp.float32(0.28)))

            held_safe = jnp.clip(new_held, 0, n - 1)
            held_pos = prev_obj_qpos[held_safe, :3]
            held_vel = d_qvel[3:].reshape(n, 6)[held_safe, :3]
            f_spring_raw = 160.0 * (anchor - held_pos) + 28.0 * (d_qvel[:3] - held_vel)
            f_spring = jnp.where(
                new_held >= 0,
                clamp_norm(f_spring_raw, jnp.float32(cfg.max_grip_force)),
                jnp.zeros((3,), dtype=jnp.float32),
            )
            # Apply spring force to held body (index obj_body_start + held_safe)
            held_body_mask = (new_held >= 0) & (
                jnp.arange(n, dtype=jnp.int32) == held_safe
            )
            obj_xfrc = jnp.where(
                held_body_mask[:, None],
                jnp.concatenate([f_spring, jnp.zeros((3,), dtype=jnp.float32)])[None, :],
                jnp.zeros((n, 6), dtype=jnp.float32),
            )
            xfrc = xfrc.at[obj_body_start : obj_body_start + n].set(obj_xfrc.astype(xfrc.dtype))

            # Damp held object angular velocity slightly to keep carry stable
            qv_obj = d_qvel[3:].reshape(n, 6)
            qv_obj = jnp.where(
                held_body_mask[:, None],
                qv_obj.at[:, 3:6].multiply(0.85),
                qv_obj,
            )
            d_in = d.replace(
                qpos=d.qpos.astype(dx_t.qpos.dtype),
                qvel=d_qvel.at[3:].set(qv_obj.reshape(-1)).astype(dx_t.qvel.dtype),
                xfrc_applied=xfrc,
            )
            d_next = mjx.step(m_env, d_in)

            # Enforce frozen immobility, inactive parking, and float32 carry invariance
            next_obj_qpos = d_next.qpos[3:].reshape(n, 7).astype(jnp.float32)
            next_obj_qvel = d_next.qvel[3:].reshape(n, 6).astype(jnp.float32)

            next_obj_qpos = jnp.where(obj_frozen[:, None], prev_obj_qpos, next_obj_qpos)
            next_obj_qpos = jnp.where((~obj_active)[:, None], parked_qpos, next_obj_qpos)
            next_obj_qvel = jnp.where(immobile_mask[:, None], jnp.float32(0.0), next_obj_qvel)

            next_qpos = d_next.qpos.astype(jnp.float32).at[3:].set(next_obj_qpos.reshape(-1))
            next_qvel = d_next.qvel.astype(jnp.float32).at[3:].set(next_obj_qvel.reshape(-1))
            d_next = d_next.replace(qpos=next_qpos, qvel=next_qvel)
            # Match every leaf dtype to d (carry-in) for JAX_ENABLE_X64=1 scan invariance
            d_next = jax.tree_util.tree_map(
                lambda x, ref: x.astype(ref.dtype)
                if hasattr(x, "dtype") and hasattr(ref, "dtype") and x.dtype != ref.dtype
                else x,
                d_next,
                d,
            )
            return (d_next, f_spring.astype(jnp.float32)), None

        total_substeps = cfg.physics_substeps * self.internal_substeps
        init_f = jnp.zeros((3,), dtype=jnp.float32)
        (d_final, last_f_spring), _ = jax.lax.scan(
            lambda carry, i_sub: _substep(i_sub, carry),
            (d0, init_f),
            jnp.arange(total_substeps, dtype=jnp.int32),
        )

        # Unpack final PhysicsState (strictly float32)
        final_p_pos = d_final.qpos[:3][None, :].astype(jnp.float32)
        final_p_vel = d_final.qvel[:3][None, :].astype(jnp.float32)
        final_obj_qpos = d_final.qpos[3:].reshape(n, 7).astype(jnp.float32)
        final_obj_qvel = d_final.qvel[3:].reshape(n, 6).astype(jnp.float32)

        ext_parked = jnp.broadcast_to(
            jnp.array([0.0, 0.0, PARKING_POS_Z], dtype=jnp.float32), (n, 3)
        )
        id_quat = jnp.broadcast_to(
            jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (n, 4)
        )
        out_obj_pos = jnp.where(obj_active[:, None], final_obj_qpos[:, :3], ext_parked)
        out_obj_quat = jnp.where(
            obj_active[:, None], safe_quat_normalize(final_obj_qpos[:, 3:7]), id_quat
        )
        out_obj_vel = jnp.where(immobile_mask[:, None], 0.0, final_obj_qvel[:, :3])
        world_angvel = jax.vmap(quat_rotate)(out_obj_quat, final_obj_qvel[:, 3:6])
        out_obj_angvel = jnp.where(immobile_mask[:, None], 0.0, world_angvel)

        new_state = PhysicsState(
            player_pos=final_p_pos,
            player_vel=final_p_vel,
            obj_pos=out_obj_pos,
            obj_quat=out_obj_quat,
            obj_vel=out_obj_vel,
            obj_angvel=out_obj_angvel,
            backend_state={
                "qpos": d_final.qpos,
                "qvel": d_final.qvel,
                "parked_obj_pos": assets["parked_obj_pos"],
            },
        )

        # Hand telemetry
        final_eye = final_p_pos[0] + jnp.array(
            [0.0, 0.0, cfg.render.eye_height_offset], dtype=jnp.float32
        )
        held_s = jnp.clip(new_held, 0, n - 1)
        h_dist_raw = jnp.linalg.norm(out_obj_pos[held_s] - final_eye) / cfg.max_reach
        hand_distance = jnp.where(
            new_held >= 0, jnp.clip(h_dist_raw, 0.0, 1.0), jnp.float32(0.0)
        )
        hand_force = jnp.where(
            new_held >= 0,
            jnp.clip(jnp.linalg.norm(last_f_spring) / cfg.max_grip_force, 0.0, 1.0),
            jnp.float32(0.0),
        )

        surf_dist, _ = compute_entity_distances(
            new_state.player_pos,
            new_state.obj_pos,
            new_state.obj_quat,
            obj_active,
            cfg,
        )
        return new_state, new_held, hand_distance, hand_force, surf_dist

    def spawn_despawn_objects(
        self,
        physics_state: PhysicsState,
        despawn_mask: jax.Array,
        spawn_mask: jax.Array,
        spawn_pos: jax.Array,
        spawn_quat: jax.Array,
    ) -> PhysicsState:
        n = physics_state.obj_pos.shape[0]
        ext_parked = jnp.broadcast_to(
            jnp.array([0.0, 0.0, PARKING_POS_Z], dtype=jnp.float32), (n, 3)
        )
        id_quat = jnp.broadcast_to(
            jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (n, 4)
        )

        # Despawn first, then spawn takes precedence
        pos = jnp.where(despawn_mask[:, None], ext_parked, physics_state.obj_pos)
        pos = jnp.where(spawn_mask[:, None], spawn_pos, pos)

        quat = jnp.where(despawn_mask[:, None], id_quat, physics_state.obj_quat)
        quat = jnp.where(spawn_mask[:, None], safe_quat_normalize(spawn_quat), quat)

        clear = despawn_mask | spawn_mask
        vel = jnp.where(clear[:, None], 0.0, physics_state.obj_vel)
        angvel = jnp.where(clear[:, None], 0.0, physics_state.obj_angvel)

        bstate = physics_state.backend_state
        if isinstance(bstate, dict) and "qpos" in bstate and "parked_obj_pos" in bstate:
            int_parked = bstate["parked_obj_pos"]
            q_pos_int = bstate["qpos"][3:].reshape(n, 7)[:, :3]
            q_pos_int = jnp.where(despawn_mask[:, None], int_parked, q_pos_int)
            q_pos_int = jnp.where(spawn_mask[:, None], spawn_pos, q_pos_int)
            new_obj_qpos = jnp.concatenate([q_pos_int, quat], axis=-1).reshape(-1)
            new_qpos = bstate["qpos"].at[3:].set(new_obj_qpos)

            qvel_obj = bstate["qvel"][3:].reshape(n, 6)
            qvel_obj = jnp.where(clear[:, None], 0.0, qvel_obj)
            new_qvel = bstate["qvel"].at[3:].set(qvel_obj.reshape(-1))
            bstate = {**bstate, "qpos": new_qpos, "qvel": new_qvel}

        return physics_state.replace(
            obj_pos=pos,
            obj_quat=quat,
            obj_vel=vel,
            obj_angvel=angvel,
            backend_state=bstate,
        )

    def get_object_distances(
        self,
        physics_state: PhysicsState,
        obj_active: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        cfg = self.cfg
        # Use object count from physics_state if non-default pool was used
        n_obj = physics_state.obj_pos.shape[0]
        if n_obj != cfg.max_objects:
            raise ValueError(f"Expected {cfg.max_objects} objects, got {n_obj}")
        return compute_entity_distances(
            physics_state.player_pos,
            physics_state.obj_pos,
            physics_state.obj_quat,
            obj_active,
            cfg,
        )


__all__ = ["MJXPhysicsBackend"]
