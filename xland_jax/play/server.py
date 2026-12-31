"""FastAPI + WebSocket server and CLI entrypoint (``xland-play``) for XLand 2.0."""

from __future__ import annotations

import argparse
import asyncio
import base64
from contextlib import asynccontextmanager
import dataclasses
import io
import json
import logging
import operator
from pathlib import Path
import threading
import time
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
import numpy as np
from PIL import Image
import uvicorn

from xland_jax.types import (
    COLOR_BLACK,
    COLOR_HIDDEN,
    COLOR_NONE,
    COLOR_PURPLE,
    COLOR_YELLOW,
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
    SHAPE_PLAYER_2,
    SHAPE_PYRAMID,
    SHAPE_SPHERE,
    SHAPE_WALL,
)

_LOGGER = logging.getLogger(__name__)
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_INDEX_HTML_PATH = _STATIC_DIR / "index.html"
_UI_PROBE_ORDER: tuple[str, ...] = (
    "wrong_pair_disappears",
    "wrong_pair_disappears_partial_hiding",
    "push_dont_lift",
    "push_dont_lift_with_distractors",
    "pyramid_in_a_haystack",
    "irreversible_production",
    "irreversible_production_all_rules_visible",
    "crafting_pyramid",
    "spacer_tool",
    "transform_to_transport",
    "small_workstation",
    "small_workstation_all_rules_visible",
    "antimatter",
    "antimatter_with_creation",
    "protect_the_egg",
    "3_spheres_jumbled",
    "same_signature_match_colours",
    "same_signature_three_steps",
    "same_signature_two_dead_ends",
    "same_signature_destroy_to_protect",
    "navigation_find_the_cube",
    "navigation_find_the_cube_with_teaser",
    "navigation_hold_up_high",
    "object_permanence_yellow_cube",
    "object_permanence_black_cube",
    "two_doors",
    "crafting_tree_all_rules_visible",
    "crafting_tree_hidden_shortcut",
    "dont_act",
    "dont_peek",
)


def _order_ui_probes(probes: list[str]) -> list[str]:
    rank = {name: i for i, name in enumerate(_UI_PROBE_ORDER)}
    return sorted(probes, key=lambda name: (rank.get(name, len(_UI_PROBE_ORDER)), name))


_DEFAULT_PROBE = "wrong_pair_disappears"
_IDLE_ACTION: tuple[int, int, int, int, int, int] = (0, 0, 2, 1, 0, 0)
_INT64_MIN = -(2**63)
_INT64_MAX = (2**63) - 1

_SHAPE_LABELS: dict[int, str] = {
    SHAPE_NONE: "none",
    SHAPE_WALL: "wall",
    SHAPE_CUBE: "cube",
    SHAPE_SPHERE: "sphere",
    SHAPE_PYRAMID: "pyramid",
    SHAPE_PLAYER: "you",
    SHAPE_PLAYER_2: "player 2",
    SHAPE_HIDDEN_RULE: "?",
}

_COLOR_LABELS: dict[int, str] = {
    COLOR_NONE: "",
    COLOR_BLACK: "black",
    COLOR_PURPLE: "purple",
    COLOR_YELLOW: "yellow",
    COLOR_HIDDEN: "?",
}

_PRED_LABELS: dict[int, str] = {
    PRED_NONE: "none",
    PRED_TOUCHING: "touching",
    PRED_NEAR: "near",
    PRED_HOLD: "Hold",
    PRED_SEE: "See",
    PRED_HIDDEN_RULE: "?",
}


@dataclasses.dataclass
class PlayConfig:
    """Runtime configuration for the XLand 2.0 Web UI server."""

    host: str = "127.0.0.1"
    port: int = 8080
    width: int = 480
    height: int = 360
    seed: int | None = None
    split: str = "train"
    probe: str | None = None
    shadows: bool = True
    minimap: bool = True
    minimap_size: int = 160
    backend: str = "jax"
    fps: float = 7.5
    smooth_mouse: bool = False
    sphere_swarm: bool = False


def format_probe_label(name: str) -> str:
    """Format canonical snake_case probe name into a readable title."""
    return name.replace("_", " ").title()


def _format_entity(shape_id: int, color_id: int) -> str:
    if shape_id == SHAPE_HIDDEN_RULE:
        return "?"
    if shape_id >= SHAPE_HIDDEN_OBJ_BASE:
        return f"?Obj {shape_id - SHAPE_HIDDEN_OBJ_BASE + 1}"
    if shape_id in (SHAPE_PLAYER, SHAPE_PLAYER_2):
        return _SHAPE_LABELS[shape_id]
    shape_txt = _SHAPE_LABELS.get(shape_id, f"obj_{shape_id}")
    if color_id == COLOR_HIDDEN:
        return f"? {shape_txt}"
    if color_id == COLOR_NONE:
        return shape_txt
    color_txt = _COLOR_LABELS.get(color_id, f"c{color_id}")
    return f"{color_txt} {shape_txt}".strip()


def _format_predicate(pred_id: int) -> str:
    if pred_id >= PRED_HIDDEN_PRED_BASE:
        return f"?Pred {pred_id - PRED_HIDDEN_PRED_BASE + 1}"
    return _PRED_LABELS.get(pred_id, f"pred_{pred_id}")


def _format_atom(atom: np.ndarray) -> str:
    neg = int(atom[0])
    pred = int(atom[1])
    s1, c1, s2, c2 = int(atom[2]), int(atom[3]), int(atom[4]), int(atom[5])
    if pred == PRED_NONE:
        return ""
    if pred == PRED_HIDDEN_RULE:
        return "?"
    e1 = _format_entity(s1, c1)
    e2 = _format_entity(s2, c2)
    if s1 in (SHAPE_PLAYER, SHAPE_PLAYER_2) and pred == PRED_HOLD:
        core = f"Hold {e2}"
    elif s1 in (SHAPE_PLAYER, SHAPE_PLAYER_2) and pred == PRED_SEE:
        core = f"See {e2}"
    else:
        p_str = _format_predicate(pred).lower()
        core = f"{p_str}({e1}, {e2})"
    return f"NOT ({core})" if neg == 1 else core


def _format_goal(goal_atoms: np.ndarray, goal_sop_matrix: np.ndarray) -> str:
    clauses: list[str] = []
    for r in range(goal_sop_matrix.shape[0]):
        atoms_in_clause = [
            _format_atom(goal_atoms[a])
            for a in range(goal_atoms.shape[1])
            if int(goal_sop_matrix[r, a]) != 0 and int(goal_atoms[a, 1]) != PRED_NONE
        ]
        if atoms_in_clause:
            clauses.append(" AND ".join(atoms_in_clause))
    if clauses:
        return " OR ".join(clauses)
    fallback = _format_atom(goal_atoms[0])
    return fallback if fallback else "Explore"


def _format_rules(rules_mat: np.ndarray) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for idx in range(rules_mat.shape[0]):
        row = rules_mat[idx]
        pred = int(row[1])
        if pred == PRED_NONE:
            continue
        if pred == PRED_HIDDEN_RULE:
            formatted.append(
                {
                    "index": idx,
                    "text": "? -> ?",
                    "cond": "?",
                    "spawns": ["?"],
                    "hidden": True,
                    "hidden_kind": "full",
                }
            )
            continue

        cond_str = _format_atom(row[:6])
        spawns: list[str] = []
        has_hidden_obj = (
            int(row[2]) >= SHAPE_HIDDEN_OBJ_BASE
            or int(row[4]) >= SHAPE_HIDDEN_OBJ_BASE
            or int(row[3]) == COLOR_HIDDEN
            or int(row[5]) == COLOR_HIDDEN
        )
        for k in range(4):
            ss = int(row[18 + 2 * k])
            sc = int(row[18 + 2 * k + 1])
            if ss == SHAPE_NONE and sc == COLOR_NONE:
                continue
            spawns.append(_format_entity(ss, sc))
            if ss >= SHAPE_HIDDEN_OBJ_BASE or sc == COLOR_HIDDEN:
                has_hidden_obj = True

        has_hidden_pred = pred >= PRED_HIDDEN_PRED_BASE
        if has_hidden_obj and has_hidden_pred:
            hidden_kind = "object+predicate"
        elif has_hidden_obj:
            hidden_kind = "object"
        elif has_hidden_pred:
            hidden_kind = "predicate"
        else:
            hidden_kind = "none"

        rhs = ", ".join(spawns) if spawns else "(consumed)"
        formatted.append(
            {
                "index": idx,
                "text": f"{cond_str} -> {rhs}",
                "cond": cond_str,
                "spawns": spawns,
                "hidden": hidden_kind != "none",
                "hidden_kind": hidden_kind,
            }
        )
    return formatted


def _encode_rgb_b64(rgb: np.ndarray, *, fmt: str = "JPEG", quality: int = 85) -> str:
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.save(buf, format="JPEG", quality=quality)
    else:
        img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _sanitize_action(raw: Any, action_dims: tuple[int, ...]) -> np.ndarray:
    if not isinstance(raw, (list, tuple)) or len(raw) != 6:
        return np.array(_IDLE_ACTION, dtype=np.int32)
    out = np.zeros((6,), dtype=np.int32)
    for i in range(6):
        try:
            val = int(raw[i])
        except (TypeError, ValueError, OverflowError):
            return np.array(_IDLE_ACTION, dtype=np.int32)
        out[i] = max(0, min(val, int(action_dims[i]) - 1))
    return out


class PlayEngine:
    """Lazy-initialized JAX/XLandEnv runtime & compiled renderers shared by sessions."""

    def __init__(self, play_cfg: PlayConfig) -> None:
        import jax
        import jax.numpy as jnp

        from xland_jax.config import EnvConfig, PoolConfig
        import xland_jax.env as env_mod
        from xland_jax.env import XLandEnv
        from xland_jax.rules import encode_rules_unmasked
        from xland_jax.tasks import (
            PROBE_NAMES,
            generate_task,
            get_probe_task,
            normalize_probe_name,
        )

        self.jax = jax
        self.jnp = jnp
        self.play_cfg = play_cfg
        pool_override = (
            PoolConfig(num_cubes=0, num_spheres=24, num_pyramids=0, num_walls=0)
            if play_cfg.sphere_swarm
            else PoolConfig()
        )
        # Compute physics_substeps from requested fps (7.5 -> 4 substeps, 15 -> 2, 30 -> 1)
        substeps = max(1, int(round(30.0 / float(play_cfg.fps))))
        if substeps == 4 and not play_cfg.sphere_swarm:
            # Keep default EnvConfig() so XLA compilation caches share with XLandEnv(EnvConfig())
            self.cfg = EnvConfig()
        else:
            agent_hz = 30.0 / float(substeps)
            scale = 4 // substeps
            self.cfg = EnvConfig(
                pool=pool_override,
                physics_hz=30.0,
                physics_substeps=substeps,
                agent_hz=agent_hz,
                dt_physics=1.0 / 30.0,
                dt_agent=float(substeps) / 30.0,
                min_trial_steps=75 * scale,
                max_trial_steps=300 * scale,
                default_trial_steps=150 * scale,
            )
        self._step_scale = 4 // substeps
        self.env = XLandEnv(self.cfg, backend=play_cfg.backend)
        self._encode_rules_unmasked = encode_rules_unmasked
        self._generate_task = generate_task
        self._get_probe_task = get_probe_task
        self._normalize_probe_name = normalize_probe_name
        self.probe_names = _order_ui_probes(list(PROBE_NAMES))

        self.jit_reset_episode = jax.jit(self.env.reset_episode)
        self.jit_reset_trial = jax.jit(self.env.reset_trial)
        self.jit_step = jax.jit(self.env.step)
        self.jit_build_observation = jax.jit(self.env.build_observation)
        self.jit_render_human_shadows = jax.jit(
            lambda st: self.env.render_human(
                st,
                height=play_cfg.height,
                width=play_cfg.width,
                shadows=True,
                show_crosshair=True,
            )
        )
        self.jit_render_human_noshadows = jax.jit(
            lambda st: self.env.render_human(
                st,
                height=play_cfg.height,
                width=play_cfg.width,
                shadows=False,
                show_crosshair=True,
            )
        )
        self.jit_render_top_down = jax.jit(
            lambda st: self.env.render_top_down(
                st,
                height=play_cfg.minimap_size,
                width=play_cfg.minimap_size,
                shadows=False,
            )
        )

        # Fused human step + render skipping unused 72x96 RL render, with optional continuous dyaw/dpitch
        from xland_jax.rules import apply_production_rules_with_masks, evaluate_goal
        from xland_jax.types import PRED_NEAR, PRED_TOUCHING, EnvState

        env_ref = self.env
        cfg_ref = self.cfg
        wrap_angle = env_mod._wrap_angle
        min_pitch = env_mod._MIN_PITCH_RAD
        max_pitch = env_mod._MAX_PITCH_RAD
        encode_act = env_mod.encode_last_action
        yaw_tbl_const = env_mod._TURN_YAW_DELTAS
        pitch_tbl_const = env_mod._LOOK_PITCH_DELTAS

        def _make_fused_step(use_shadows: bool):
            def _fn(state: EnvState, act_in, dyaw_in, dpitch_in, use_cont_look):
                act_raw = jnp.asarray(act_in, dtype=jnp.int32).reshape((6,))
                max_idx = jnp.asarray([d - 1 for d in cfg_ref.action_dims], dtype=jnp.int32)
                act = jnp.clip(act_raw, jnp.int32(0), max_idx)

                yaw_tbl = jnp.asarray(yaw_tbl_const, dtype=jnp.float32)
                pitch_tbl = jnp.asarray(pitch_tbl_const, dtype=jnp.float32)
                disc_dyaw = yaw_tbl[jnp.minimum(act[2], jnp.int32(len(yaw_tbl_const) - 1))]
                disc_dpitch = pitch_tbl[jnp.minimum(act[3], jnp.int32(len(pitch_tbl_const) - 1))]
                dyaw = jnp.where(use_cont_look, jnp.asarray(dyaw_in, dtype=jnp.float32), disc_dyaw)
                dpitch = jnp.where(use_cont_look, jnp.asarray(dpitch_in, dtype=jnp.float32), disc_dpitch)

                new_yaw = wrap_angle(jnp.asarray(state.player_yaw, dtype=jnp.float32) + dyaw)
                new_pitch = jnp.clip(
                    jnp.asarray(state.player_pitch, dtype=jnp.float32) + dpitch,
                    jnp.float32(min_pitch),
                    jnp.float32(max_pitch),
                )

                phys1, held1, hd1, hf1, cdist = env_ref.backend.step_physics(
                    state.physics_state,
                    state.task,
                    state.obj_active,
                    state.obj_frozen,
                    new_yaw,
                    new_pitch,
                    act,
                    state.held_obj_idx,
                    cfg_ref,
                )
                phys2, act2, col2, frz2, held2, dm, sm = apply_production_rules_with_masks(
                    rules=state.task.rules,
                    topology=state.task.topology,
                    physics_state=phys1,
                    obj_shape=state.obj_shape,
                    obj_color=state.obj_color,
                    obj_active=state.obj_active,
                    obj_frozen=state.obj_frozen,
                    held_obj_idx=held1,
                    player_yaw=new_yaw,
                    player_pitch=new_pitch,
                    cfg=cfg_ref,
                    contact_dist_matrix=cdist,
                    los_fn=env_ref._los_fn,
                )
                phys3 = env_ref.backend.spawn_despawn_objects(phys2, dm, sm, phys2.obj_pos, phys2.obj_quat)
                held2_i32 = jnp.asarray(held2, dtype=jnp.int32).reshape(())
                still = held2_i32 >= jnp.int32(0)
                hd2 = jnp.where(still, jnp.asarray(hd1, dtype=jnp.float32), jnp.float32(0.0))
                hf2 = jnp.where(still, jnp.asarray(hf1, dtype=jnp.float32), jnp.float32(0.0))

                any_rc = jnp.any(dm) | jnp.any(sm)
                gpred = state.task.rules.goal[1]
                gneeds = (gpred == PRED_TOUCHING) | (gpred == PRED_NEAR)
                gdist = jax.lax.cond(
                    any_rc & gneeds,
                    lambda _: jnp.asarray(env_ref.backend.get_object_distances(phys3, act2)[0], dtype=jnp.float32),
                    lambda _: jnp.asarray(cdist, dtype=jnp.float32),
                    None,
                )
                gsat = jnp.asarray(
                    evaluate_goal(
                        rules=state.task.rules,
                        topology=state.task.topology,
                        physics_state=phys3,
                        obj_shape=state.obj_shape,
                        obj_color=col2,
                        obj_active=act2,
                        player_yaw=new_yaw,
                        player_pitch=new_pitch,
                        held_obj_idx=held2_i32,
                        cfg=cfg_ref,
                        contact_dist_matrix=gdist,
                        los_fn=env_ref._los_fn,
                    ),
                    dtype=jnp.bool_,
                )
                rew = jnp.where(gsat, jnp.float32(cfg_ref.dt_agent * cfg_ref.reward_per_second), jnp.float32(0.0))
                nts = jnp.asarray(state.trial_step, dtype=jnp.int32) + jnp.int32(1)
                nes = jnp.asarray(state.episode_step, dtype=jnp.int32) + jnp.int32(1)
                nst = EnvState(
                    task=state.task,
                    physics_state=phys3,
                    obj_shape=state.obj_shape,
                    obj_active=jnp.asarray(act2, dtype=jnp.bool_),
                    obj_color=jnp.asarray(col2, dtype=jnp.int32),
                    obj_frozen=jnp.asarray(frz2, dtype=jnp.bool_),
                    player_yaw=new_yaw,
                    player_pitch=new_pitch,
                    held_obj_idx=held2_i32,
                    hand_distance=hd2,
                    hand_force=hf2,
                    last_action=encode_act(act, cfg_ref.last_action_dim),
                    last_reward=rew,
                    trial_step=nts,
                    trial_idx=jnp.asarray(state.trial_idx, dtype=jnp.int32),
                    episode_step=nes,
                    trial_score=jnp.asarray(state.trial_score, dtype=jnp.float32) + rew,
                    episode_score=jnp.asarray(state.episode_score, dtype=jnp.float32) + rew,
                    rng=state.rng,
                )
                tdone = jnp.asarray(nts >= state.task.trial_steps, dtype=jnp.bool_)
                edone = jnp.asarray(
                    tdone & (jnp.asarray(state.trial_idx, dtype=jnp.int32) + jnp.int32(1) >= state.task.num_trials),
                    dtype=jnp.bool_,
                )
                rgb = env_ref.render_human(
                    nst,
                    height=play_cfg.height,
                    width=play_cfg.width,
                    shadows=use_shadows,
                    show_crosshair=True,
                )
                return nst, rgb, gsat, tdone, edone

            return jax.jit(_fn)

        self.jit_fused_step_shadows = _make_fused_step(True)
        self.jit_fused_step_noshadows = _make_fused_step(False)

        yaw_deltas = getattr(env_mod, "_TURN_YAW_DELTAS", (-0.22, -0.08, 0.0, 0.08, 0.22))
        if float(yaw_deltas[4]) >= 0.0:
            # +yaw rotates CCW (left) in raytracer
            self.controls = {"yaw_left": [4, 3], "yaw_right": [0, 1]}
        else:
            self.controls = {"yaw_left": [0, 1], "yaw_right": [4, 3]}

        self._lock = threading.Lock()

    def _scale_probe_task(self, task):
        if self._step_scale > 1 and int(task.trial_steps) <= 300:
            return task.replace(trial_steps=self.jnp.int32(int(task.trial_steps) * self._step_scale))
        return task

    def build_initial_task(self) -> tuple[Any, str, str | None, int | None]:
        if self.play_cfg.seed is not None:
            task = self._generate_task(
                self.jax.random.PRNGKey(int(self.play_cfg.seed)),
                split=self.play_cfg.split,
                cfg=self.cfg,
            )
            return task, "procedural", None, int(self.play_cfg.seed)
        probe_name = (
            self._normalize_probe_name(self.play_cfg.probe)
            if self.play_cfg.probe is not None
            else _DEFAULT_PROBE
        )
        task = self._scale_probe_task(self._get_probe_task(probe_name, self.cfg))
        return task, "probe", probe_name, None


class PlaySession:
    """Per-WebSocket interactive gameplay session."""

    def __init__(self, engine: PlayEngine) -> None:
        self.engine = engine
        cfg = engine.play_cfg
        self.shadows: bool = bool(cfg.shadows)
        self.minimap: bool = bool(cfg.minimap)
        self.revealed: bool = False
        self.phase: str = "pre_trial"
        self.split: str = str(cfg.split)
        self.fps: float = 0.0
        self.last_goal_satisfied: bool = False
        self.last_episode_done: bool = False
        self._rng_counter: int = 1000
        self._frame_counter: int = 0
        self._last_minimap_b64: str | None = None

        task, mode, probe_name, seed = engine.build_initial_task()
        self.mode: str = mode
        self.probe_name: str | None = probe_name
        self.seed: int | None = seed

        with engine._lock:
            self.state, self.obs = engine.jit_reset_episode(
                self._next_rng(), task
            )

    def _next_rng(self):
        self._rng_counter += 1
        return self.engine.jax.random.PRNGKey(self._rng_counter)

    def _render_payload(
        self,
        error: str | None = None,
        *,
        pre_rgb: np.ndarray | None = None,
        force_minimap: bool = True,
    ) -> dict[str, Any]:
        eng = self.engine
        with eng._lock:
            if pre_rgb is not None:
                rgb_arr = pre_rgb
            elif self.shadows:
                rgb_arr = np.asarray(
                    eng.jit_render_human_shadows(self.state), dtype=np.uint8
                )
            else:
                rgb_arr = np.asarray(
                    eng.jit_render_human_noshadows(self.state), dtype=np.uint8
                )

            mm_throttle = 6 if float(eng.play_cfg.fps) >= 15.0 else 1
            if self.minimap:
                if (
                    force_minimap
                    or self._last_minimap_b64 is None
                    or (self._frame_counter % mm_throttle == 0)
                ):
                    mm_arr = np.asarray(
                        eng.jit_render_top_down(self.state), dtype=np.uint8
                    )
                    self._last_minimap_b64 = _encode_rgb_b64(mm_arr, fmt="PNG")
                minimap_b64 = self._last_minimap_b64
            else:
                minimap_b64 = None

        frame_b64 = _encode_rgb_b64(rgb_arr, fmt="JPEG", quality=82)

        goal_atoms = np.zeros((6, 6), dtype=np.int32)
        goal_atoms[0] = np.asarray(self.state.task.rules.goal, dtype=np.int32)
        goal_sop = np.zeros((6, 6), dtype=np.int32)
        goal_sop[0, 0] = 1
        goal_text = _format_goal(goal_atoms, goal_sop)

        if self.revealed:
            rules_mat = np.asarray(
                eng._encode_rules_unmasked(
                    self.state.task.rules.rule_cond,
                    self.state.task.rules.rule_spawns,
                    self.state.task.rules.rule_active,
                    eng.cfg,
                ),
                dtype=np.int32,
            )
        else:
            rules_mat = np.asarray(self.state.task.rules.obs_rules_masked, dtype=np.int32)
        rules_list = _format_rules(rules_mat)

        trial_steps = int(self.state.task.trial_steps)
        trial_step = int(self.state.trial_step)
        trial_duration = float(trial_steps * eng.cfg.dt_agent)
        time_remaining = max(0.0, float((trial_steps - trial_step) * eng.cfg.dt_agent))

        return {
            "phase": self.phase,
            "frame_b64": frame_b64,
            "frame_mime": "image/jpeg",
            "minimap_b64": minimap_b64,
            "goal": goal_text,
            "rules": rules_list,
            "revealed": self.revealed,
            "trial_idx": int(self.state.trial_idx),
            "num_trials": int(self.state.task.num_trials),
            "trial_step": trial_step,
            "trial_steps": trial_steps,
            "trial_duration": trial_duration,
            "time_remaining": time_remaining,
            "score": float(self.state.trial_score),
            "episode_score": float(self.state.episode_score),
            "is_holding": bool(int(self.state.held_obj_idx) >= 0),
            "hand_distance": float(self.state.hand_distance),
            "hand_force": float(self.state.hand_force),
            "goal_satisfied": self.last_goal_satisfied,
            "episode_done": self.last_episode_done,
            "fps": float(self.fps),
            "target_fps": float(eng.play_cfg.fps),
            "smooth_mouse": bool(eng.play_cfg.smooth_mouse),
            "mode": self.mode,
            "probe_name": self.probe_name,
            "seed": self.seed,
            "split": self.split,
            "shadows": self.shadows,
            "minimap": self.minimap,
            "width": int(eng.play_cfg.width),
            "height": int(eng.play_cfg.height),
            "probes": eng.probe_names,
            "controls": eng.controls,
            "error": error,
        }

    def initial_payload(self) -> dict[str, Any]:
        return self._render_payload()

    def handle_message(self, raw_text: str) -> dict[str, Any]:
        try:
            msg = json.loads(raw_text)
        except json.JSONDecodeError:
            return self._render_payload(error="Invalid JSON")
        if not isinstance(msg, dict):
            return self._render_payload(error="Message must be a JSON object")

        cmd = msg.get("type")
        eng = self.engine
        error_msg: str | None = None

        if cmd == "start_trial":
            if self.phase == "pre_trial":
                self.phase = "playing"
            elif self.phase == "trial_done":
                with eng._lock:
                    if int(self.state.trial_idx) + 1 < int(self.state.task.num_trials):
                        self.state, self.obs = eng.jit_reset_trial(
                            self.state, self._next_rng()
                        )
                    else:
                        self.state, self.obs = eng.jit_reset_episode(
                            self._next_rng(), self.state.task
                        )
                self.last_goal_satisfied = False
                self.last_episode_done = False
                self.phase = "playing"

        elif cmd == "step":
            if self.phase == "playing":
                t0 = time.perf_counter()
                act_np = _sanitize_action(msg.get("action"), eng.cfg.action_dims)
                has_cont = ("dyaw" in msg) or ("dpitch" in msg)
                try:
                    dyaw_f = float(msg.get("dyaw", 0.0))
                    dpitch_f = float(msg.get("dpitch", 0.0))
                    if not (np.isfinite(dyaw_f) and np.isfinite(dpitch_f)):
                        dyaw_f, dpitch_f, has_cont = 0.0, 0.0, False
                except (TypeError, ValueError):
                    dyaw_f, dpitch_f, has_cont = 0.0, 0.0, False
                self._frame_counter += 1
                with eng._lock:
                    act_jnp = eng.jnp.asarray(act_np, dtype=eng.jnp.int32)
                    fused_fn = (
                        eng.jit_fused_step_shadows
                        if self.shadows
                        else eng.jit_fused_step_noshadows
                    )
                    self.state, rgb_jax, goal_sat, trial_done, ep_done = fused_fn(
                        self.state,
                        act_jnp,
                        eng.jnp.float32(dyaw_f),
                        eng.jnp.float32(dpitch_f),
                        eng.jnp.bool_(has_cont),
                    )
                    rgb_np = np.asarray(rgb_jax, dtype=np.uint8)
                    self.last_goal_satisfied = bool(goal_sat)
                    self.last_episode_done = bool(ep_done)
                    if bool(trial_done):
                        self.phase = "trial_done"
                payload = self._render_payload(
                    pre_rgb=rgb_np,
                    force_minimap=(self.phase == "trial_done"),
                )
                dt = max(time.perf_counter() - t0, 1e-6)
                inst_fps = 1.0 / dt
                self.fps = inst_fps if self.fps == 0.0 else (0.7 * self.fps + 0.3 * inst_fps)
                payload["fps"] = float(self.fps)
                return payload

        elif cmd == "reset_trial":
            with eng._lock:
                cur_trial_idx = int(self.state.trial_idx)
                if cur_trial_idx == 0:
                    self.state, self.obs = eng.jit_reset_episode(
                        self._next_rng(), self.state.task
                    )
                else:
                    pre_score = float(self.state.episode_score) - float(
                        self.state.trial_score
                    )
                    rst_state, _ = eng.jit_reset_trial(
                        self.state, self._next_rng()
                    )
                    self.state = rst_state.replace(
                        trial_idx=eng.jnp.int32(cur_trial_idx),
                        episode_score=eng.jnp.float32(pre_score),
                    )
                    self.obs = eng.jit_build_observation(self.state)
            self.last_goal_satisfied = False
            self.last_episode_done = False
            self.phase = "playing"

        elif cmd == "next_task":
            if self.mode == "procedural":
                next_seed = 0 if self.seed is None else int(self.seed) + 1
                if next_seed > _INT64_MAX:
                    next_seed = _INT64_MIN
                task = eng._generate_task(
                    eng.jax.random.PRNGKey(next_seed),
                    split=self.split,
                    cfg=eng.cfg,
                )
                self.seed = next_seed
            else:
                probes = eng.probe_names
                if self.probe_name in probes:
                    idx = (probes.index(self.probe_name) + 1) % len(probes)
                else:
                    idx = 0
                next_probe = probes[idx]
                task = eng._scale_probe_task(eng._get_probe_task(next_probe, eng.cfg))
                self.probe_name = next_probe
            with eng._lock:
                self.state, self.obs = eng.jit_reset_episode(self._next_rng(), task)
            self.revealed = False
            self.last_goal_satisfied = False
            self.last_episode_done = False
            self.phase = "pre_trial"

        elif cmd == "select_probe":
            raw_name = str(msg.get("name", ""))
            try:
                canon = eng._normalize_probe_name(raw_name)
                task = eng._scale_probe_task(eng._get_probe_task(canon, eng.cfg))
            except (KeyError, ValueError):
                return self._render_payload(error=f"Unknown probe: {raw_name}")
            with eng._lock:
                self.state, self.obs = eng.jit_reset_episode(self._next_rng(), task)
            self.mode = "probe"
            self.probe_name = canon
            self.seed = None
            self.revealed = False
            self.last_goal_satisfied = False
            self.last_episode_done = False
            self.phase = "pre_trial"

        elif cmd == "select_seed":
            raw_seed = msg.get("seed")
            if isinstance(raw_seed, (bool, np.bool_, float, np.floating)):
                return self._render_payload(error=f"Invalid seed: {raw_seed!r}")
            try:
                seed_val = (
                    int(raw_seed.strip(), 10)
                    if isinstance(raw_seed, str)
                    else operator.index(raw_seed)
                )
            except (TypeError, ValueError, OverflowError):
                return self._render_payload(error=f"Invalid seed: {raw_seed!r}")
            if not (_INT64_MIN <= seed_val <= _INT64_MAX):
                return self._render_payload(
                    error=f"Seed {seed_val} out of signed 64-bit range"
                )
            split_val = str(msg.get("split", self.split))
            if split_val not in ("train", "eval"):
                return self._render_payload(
                    error=f"Invalid split {split_val!r}; expected 'train' or 'eval'"
                )
            task = eng._generate_task(
                eng.jax.random.PRNGKey(seed_val),
                split=split_val,
                cfg=eng.cfg,
            )
            with eng._lock:
                self.state, self.obs = eng.jit_reset_episode(self._next_rng(), task)
            self.mode = "procedural"
            self.seed = seed_val
            self.split = split_val
            self.probe_name = None
            self.revealed = False
            self.last_goal_satisfied = False
            self.last_episode_done = False
            self.phase = "pre_trial"

        elif cmd == "toggle_reveal":
            self.revealed = not self.revealed

        elif cmd == "toggle_minimap":
            self.minimap = not self.minimap

        elif cmd == "toggle_shadows":
            self.shadows = not self.shadows

        else:
            error_msg = f"Unknown command: {cmd!r}"

        return self._render_payload(error=error_msg)


def _get_or_init_engine(app_instance: FastAPI) -> PlayEngine:
    engine = getattr(app_instance.state, "engine", None)
    if engine is not None:
        return engine
    lock: threading.Lock = app_instance.state.engine_lock
    with lock:
        engine = getattr(app_instance.state, "engine", None)
        if engine is None:
            engine = PlayEngine(app_instance.state.play_config)
            app_instance.state.engine = engine
        return engine


def create_app(
    width: int = 480,
    height: int = 360,
    seed: int | None = None,
    split: str = "train",
    probe: str | None = None,
    shadows: bool = True,
    minimap: bool = True,
    minimap_size: int = 160,
    backend: str = "jax",
    fps: float = 7.5,
    smooth_mouse: bool = False,
    sphere_swarm: bool = False,
) -> FastAPI:
    """Create the FastAPI application without eagerly initializing JAX/XLA."""
    if split not in ("train", "eval"):
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
    if width < 96 or height < 72:
        raise ValueError(f"width/height must be >= 96x72, got {width}x{height}")
    if minimap_size < 64:
        raise ValueError(f"minimap_size must be >= 64, got {minimap_size}")
    if float(fps) not in (7.5, 15.0, 30.0):
        raise ValueError(f"fps must be one of (7.5, 15.0, 30.0), got {fps!r}")
    if seed is not None:
        if isinstance(seed, (bool, np.bool_, float, np.floating)):
            raise ValueError(f"seed must be an integer or None, got {seed!r}")
        try:
            seed = int(seed.strip(), 10) if isinstance(seed, str) else operator.index(seed)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"seed must be an integer, got {seed!r}") from exc
        if not (_INT64_MIN <= seed <= _INT64_MAX):
            raise ValueError(
                f"seed must be in signed 64-bit range [{_INT64_MIN}, {_INT64_MAX}], got {seed}"
            )
    if probe is not None:
        if not isinstance(probe, str):
            raise ValueError(f"probe must be a string or None, got {probe!r}")
        from xland_jax.tasks.probes import normalize_probe_name

        probe = normalize_probe_name(probe)

    play_cfg = PlayConfig(
        width=int(width),
        height=int(height),
        seed=seed,
        split=split,
        probe=probe,
        shadows=bool(shadows),
        minimap=bool(minimap),
        minimap_size=int(minimap_size),
        backend=str(backend),
        fps=float(fps),
        smooth_mouse=bool(smooth_mouse),
        sphere_swarm=bool(sphere_swarm),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield

    application = FastAPI(title="XLand 2.0 JAX Play UI", lifespan=lifespan)
    application.state.play_config = play_cfg
    application.state.engine = None
    application.state.engine_lock = threading.Lock()

    @application.get("/", response_class=HTMLResponse)
    async def root() -> HTMLResponse:
        html = _INDEX_HTML_PATH.read_text(encoding="utf-8")
        return HTMLResponse(content=html, status_code=200)

    @application.get("/api/probes")
    async def api_probes() -> JSONResponse:
        from xland_jax.tasks.probes import list_probe_tasks

        probes = _order_ui_probes(list(list_probe_tasks()))
        return JSONResponse(
            {
                "probes": probes,
                "labels": {p: format_probe_label(p) for p in probes},
            }
        )

    @application.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse({"status": "ok"})

    @application.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            engine = await asyncio.to_thread(_get_or_init_engine, application)
            session = await asyncio.to_thread(PlaySession, engine)
            init_payload = await asyncio.to_thread(session.initial_payload)
            await websocket.send_text(json.dumps(init_payload))
            while True:
                raw_text = await websocket.receive_text()
                payload = await asyncio.to_thread(session.handle_message, raw_text)
                await websocket.send_text(json.dumps(payload))
        except WebSocketDisconnect:
            return
        except Exception as exc:  # pragma: no cover - defensive cleanup
            _LOGGER.exception("WebSocket session error: %s", exc)
            try:
                await websocket.close()
            except Exception:
                pass

    return application


app: FastAPI = create_app()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="xland-play",
        description="Browser-based interactive human gameplay UI for XLand 2.0 JAX",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (1..65535)")
    parser.add_argument(
        "--width", type=int, default=None, help="Render width in pixels (>= 96; default 480 or 640 with --human)"
    )
    parser.add_argument(
        "--height", type=int, default=None, help="Render height in pixels (>= 72; default 360 or 480 with --human)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional procedural task seed (starts in procedural mode)",
    )
    parser.add_argument(
        "--split",
        choices=("train", "eval"),
        default="train",
        help="Procedural topology/task split",
    )
    parser.add_argument(
        "--probe",
        type=str,
        default=None,
        help="Optional Table F.1 probe name to start in",
    )
    parser.add_argument(
        "--shadows",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable directional raytraced shadows (default on, or off with --human)",
    )
    parser.add_argument(
        "--minimap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable top-down overview minimap",
    )
    parser.add_argument(
        "--minimap-size",
        type=int,
        default=160,
        help="Minimap size in pixels (>= 64)",
    )
    parser.add_argument(
        "--backend",
        choices=("jax", "mjx"),
        default="jax",
        help="Physics backend ('jax' or 'mjx')",
    )
    parser.add_argument(
        "--fps",
        type=float,
        choices=(7.5, 15.0, 30.0),
        default=None,
        help="Interactive step rate in Hz (7.5=RL 4-substep, 15=2-substep, 30=unbatched 1-substep; default 7.5 or 30 with --human)",
    )
    parser.add_argument(
        "--smooth-mouse",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable continuous mouse-delta camera look (default off, or on with --human)",
    )
    parser.add_argument(
        "--human",
        action="store_true",
        help="Preset for smooth human play on GPU (--fps 30 --smooth-mouse --width 640 --height 480 --no-shadows)",
    )
    parser.add_argument(
        "--sphere-swarm",
        action="store_true",
        help="Allocate all 24 object slots to spheres (PoolConfig(0, 24, 0, 0)) for chaotic protect_the_egg play",
    )

    args = parser.parse_args(argv)
    if args.width is None:
        args.width = 640 if args.human else 480
    if args.height is None:
        args.height = 480 if args.human else 360
    if args.shadows is None:
        args.shadows = not args.human
    if args.fps is None:
        args.fps = 30.0 if args.human else 7.5
    if args.smooth_mouse is None:
        args.smooth_mouse = args.human
    if not (1 <= args.port <= 65535):
        parser.error(f"--port must be in 1..65535, got {args.port}")
    if args.width < 96:
        parser.error(f"--width must be >= 96, got {args.width}")
    if args.height < 72:
        parser.error(f"--height must be >= 72, got {args.height}")
    if args.minimap_size < 64:
        parser.error(f"--minimap-size must be >= 64, got {args.minimap_size}")
    if args.seed is not None and not (_INT64_MIN <= args.seed <= _INT64_MAX):
        parser.error(
            f"--seed must be in signed 64-bit range [{_INT64_MIN}, {_INT64_MAX}], got {args.seed}"
        )
    if args.probe is not None:
        from xland_jax.tasks.probes import normalize_probe_name

        try:
            args.probe = normalize_probe_name(args.probe)
        except KeyError as exc:
            parser.error(str(exc))
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    application = create_app(
        width=args.width,
        height=args.height,
        seed=args.seed,
        split=args.split,
        probe=args.probe,
        shadows=args.shadows,
        minimap=args.minimap,
        minimap_size=args.minimap_size,
        backend=args.backend,
        fps=args.fps,
        smooth_mouse=args.smooth_mouse,
        sphere_swarm=args.sphere_swarm,
    )
    uvicorn.run(
        application,
        host=args.host,
        port=args.port,
        log_level="info",
        ws_ping_interval=None,
        ws_ping_timeout=None,
    )


__all__ = ["PlayConfig", "PlayEngine", "PlaySession", "app", "create_app", "main", "parse_args"]


if __name__ == "__main__":
    main()
