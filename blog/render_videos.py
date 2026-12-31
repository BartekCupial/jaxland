"""Render AdA-style smooth 30-FPS MP4 videos ([3rd-Person Diorama | High-Res POV + HUD])
for JaxLand (`xland-jax`).

Supports:
  1. ``--mode orbit``: Smooth 3rd-person architectural diorama showcase orbiting diverse
     procedural 3D WFC worlds (no checkpoint required).
  2. ``--mode ppo_meta``: Rollout any ``agents/ppo_meta.py`` checkpoint on canonical
     ``D1--D4`` tiers or Table F.1 probes with smooth 4x pose/quaternion interpolation
     (~8 env steps/sec at 32 FPS), side-by-side 3rd-person diorama + high-res POV, and
     an AdA-style trial/goal/rule HUD.

Examples:
  # 1) Procedural 3D world orbit showcase (runs cleanly on CPU or GPU):
  python blog/render_videos.py --mode orbit --out blog/media/wfc_orbit_showcase.mp4

  # 2) Tuned Meta-PPO rollout on XLand-Hard:
  python blog/render_videos.py --mode ppo_meta \
      --run-dir outputs/ppo_5m \
      --tier d3_hard --world-idx 0 --out blog/media/ppo_d3_rollout.mp4
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

# Ensure jaxland root is first on sys.path even when invoked via another venv
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from xland_jax.config import EnvConfig, RenderConfig
from xland_jax.env import XLandEnv
from xland_jax.presets import TIER_PRESETS, generate_preset_task
from xland_jax.renderer import render_rgb, render_third_person
from xland_jax.tasks.probes import get_probe_task
from xland_jax.types import (
    COLOR_BLACK,
    COLOR_PURPLE,
    COLOR_YELLOW,
    PRED_HOLD,
    PRED_NEAR,
    PRED_SEE,
    PRED_TOUCHING,
    SHAPE_CUBE,
    SHAPE_NONE,
    SHAPE_PLAYER,
    SHAPE_PYRAMID,
    SHAPE_SPHERE,
    SHAPE_WALL,
)

# Exact token maps matching xland_jax/types.py
SHAPE_NAMES = {
    SHAPE_NONE: "",
    SHAPE_WALL: "Wall",
    SHAPE_CUBE: "Cube",
    SHAPE_SPHERE: "Sphere",
    SHAPE_PYRAMID: "Pyramid",
    SHAPE_PLAYER: "Player",
}
COLOR_NAMES = {
    0: "",
    COLOR_BLACK: "Black",
    COLOR_PURPLE: "Purple",
    COLOR_YELLOW: "Yellow",
}
PRED_NAMES = {
    PRED_TOUCHING: "touching",
    PRED_NEAR: "near",
    PRED_HOLD: "hold",
    PRED_SEE: "see",
}

# AdA-inspired trial palette (for trial pills in HUD)
TRIAL_COLORS: dict[int, tuple[int, int, int]] = {
    1: (217, 45, 84),
    2: (239, 108, 36),
    3: (224, 174, 16),
    4: (101, 163, 13),
    5: (13, 148, 136),
    6: (37, 99, 235),
}


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _fmt_obj(shape_id: int, color_id: int) -> str:
    c = COLOR_NAMES.get(int(color_id), "")
    s = SHAPE_NAMES.get(int(shape_id), "")
    return f"{c} {s}".strip() or "Object"


def _fmt_atom_parts(pred: int, s1: int, c1: int, s2: int, c2: int) -> str:
    pred_s = PRED_NAMES.get(int(pred), "near")
    if int(s1) in (SHAPE_NONE, SHAPE_PLAYER):
        return f"{pred_s}({_fmt_obj(s2, c2)})"
    return f"{pred_s}({_fmt_obj(s1, c1)}, {_fmt_obj(s2, c2)})"


def _describe_task(task) -> tuple[str, list[tuple[str, bool]]]:
    """Return ``(goal_text, [(rule_text, is_hidden), ...])``."""
    g = np.asarray(task.rules.goal, dtype=np.int32)
    neg, pred, s1, c1, s2, c2 = [int(x) for x in g]
    body = _fmt_atom_parts(pred, s1, c1, s2, c2)
    goal_str = f"NOT {body}" if neg else body

    ra = np.asarray(task.rules.rule_active, dtype=bool)
    rc = np.asarray(task.rules.rule_cond, dtype=np.int32)
    rs = np.asarray(task.rules.rule_spawns, dtype=np.int32)
    # Check whether rule is hidden in obs_rules_mask / rule_mask
    rm = (
        np.asarray(task.rules.rule_mask, dtype=np.int32)
        if hasattr(task.rules, "rule_mask")
        else np.zeros_like(ra, dtype=np.int32)
    )
    rules_out: list[tuple[str, bool]] = []
    for ri in np.flatnonzero(ra):
        _, r_pred, rs1, rc1, rs2, rc2 = [int(x) for x in rc[ri]]
        lhs = _fmt_atom_parts(r_pred, rs1, rc1, rs2, rc2)
        spawns = []
        for k in range(rs.shape[1]):
            sh, co = int(rs[ri, k, 0]), int(rs[ri, k, 1])
            if sh != SHAPE_NONE:
                spawns.append(_fmt_obj(sh, co))
        rhs = ", ".join(spawns) if spawns else "vanish (dead-end)"
        rules_out.append((f"{lhs} -> {rhs}", bool(rm[ri] > 0)))
    return goal_str, rules_out


def _interp_angle(a0: float, a1: float, u: float) -> float:
    d = ((a1 - a0 + math.pi) % (2.0 * math.pi)) - math.pi
    return a0 + u * d


def _nlerp_quat(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1a = np.where(dot < 0.0, -q1, q1)
    q = (1.0 - u) * q0 + u * q1a
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(n > 1e-6, q / np.maximum(n, 1e-6), q0)


def _interpolate_snaps(
    snaps: list[dict[str, Any]],
    subframes: int = 4,
    hold_end: int = 12,
) -> list[dict[str, Any]]:
    """Smoothly interpolate env snapshots for calm, readable 30+ FPS playback."""
    if not snaps:
        return []
    out: list[dict[str, Any]] = []
    for i in range(len(snaps) - 1):
        s0, s1 = snaps[i], snaps[i + 1]
        both = s0["obj_active"] & s1["obj_active"]
        jump = np.linalg.norm(s1["obj_pos"] - s0["obj_pos"], axis=-1) > 2.0
        can_lerp = both & (~jump)
        # Rule firing detection (object active count or colors changed)
        rule_fired = bool(
            np.any(s0["obj_active"] != s1["obj_active"])
            or np.any((s0["obj_color"] != s1["obj_color"]) & both)
        )
        for k in range(subframes):
            u = k / float(subframes)
            op = np.where(can_lerp[:, None], (1.0 - u) * s0["obj_pos"] + u * s1["obj_pos"], s0["obj_pos"])
            oq = np.where(can_lerp[:, None], _nlerp_quat(s0["obj_quat"], s1["obj_quat"], u), s0["obj_quat"])
            pp = (1.0 - u) * s0["player_pos"] + u * s1["player_pos"]
            out.append({
                **s0,
                "obj_pos": op.astype(np.float32),
                "obj_quat": oq.astype(np.float32),
                "player_pos": pp.astype(np.float32),
                "yaw": _interp_angle(s0["yaw"], s1["yaw"], u),
                "pitch": _interp_angle(s0["pitch"], s1["pitch"], u),
                "rew": s1["rew"] if k == subframes - 1 else s0["rew"],
                "rule_fired": rule_fired,
            })
    for _ in range(max(1, hold_end)):
        out.append({**snaps[-1], "rule_fired": False})
    return out


class _FFmpegWriter:
    def __init__(self, out_path: Path, width: int, height: int, fps: int) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg",
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(out_path),
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )

    def write(self, frame_rgb: np.ndarray) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(np.ascontiguousarray(frame_rgb, dtype=np.uint8).tobytes())

    def close(self) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        stderr = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}):\n{stderr}")


def _compose_panel(
    tp_img: np.ndarray,
    pov_img: np.ndarray,
    *,
    title: str,
    goal_str: str,
    rules_list: list[tuple[str, bool]],
    trial_idx: int,
    num_trials: int,
    step_in_trial: int,
    trial_steps: int,
    trial_solved: list[bool],
    solved_now: bool,
    rule_fired: bool,
    eff_hz: float,
) -> np.ndarray:
    """Compose clean light-theme [3rd-Person Diorama | High-Res POV + AdA HUD] canvas (960x544)."""
    W, H = 960, 544
    pad = 16
    top_h = 44
    canvas = Image.new("RGB", (W, H), (247, 249, 252))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(17, bold=True)
    f_sub = _load_font(12, bold=False)
    f_bold = _load_font(13, bold=True)
    f_small = _load_font(11, bold=False)

    # Top header bar
    draw.rectangle([0, 0, W, top_h], fill=(255, 255, 255))
    draw.line([(0, top_h), (W, top_h)], fill=(224, 230, 238), width=1)
    draw.text((pad, 11), title, fill=(17, 24, 39), font=f_title)
    badge = f"Step {step_in_trial:3d}/{trial_steps}  |  {eff_hz:.0f} env steps/s"
    bb = draw.textbbox((0, 0), badge, font=f_sub)
    draw.text((W - pad - (bb[2] - bb[0]), 14), badge, fill=(100, 116, 139), font=f_sub)

    # Left: 3rd-person diorama (468 x 468)
    tp_sz = 468
    tp_pil = Image.fromarray(tp_img).resize((tp_sz, tp_sz), Image.Resampling.LANCZOS)
    x_left = pad
    y_top = top_h + pad
    canvas.paste(tp_pil, (x_left, y_top))
    draw.rectangle([x_left, y_top, x_left + tp_sz - 1, y_top + tp_sz - 1], outline=(203, 213, 225), width=1)
    # Small corner caption pill
    draw.rounded_rectangle([x_left + 10, y_top + 10, x_left + 184, y_top + 32], radius=6, fill=(17, 24, 39))
    draw.text((x_left + 18, y_top + 14), "3rd-Person World View", fill=(248, 250, 252), font=f_small)

    # Right top: High-res Agent POV (444 x 333)
    pov_w, pov_h = 444, 333
    x_right = x_left + tp_sz + pad
    pov_pil = Image.fromarray(pov_img).resize((pov_w, pov_h), Image.Resampling.LANCZOS)
    canvas.paste(pov_pil, (x_right, y_top))
    border_col = (22, 163, 74) if solved_now else ((234, 179, 8) if rule_fired else (203, 213, 225))
    draw.rectangle([x_right, y_top, x_right + pov_w - 1, y_top + pov_h - 1], outline=border_col, width=2 if (solved_now or rule_fired) else 1)
    draw.rounded_rectangle([x_right + 10, y_top + 10, x_right + 150, y_top + 32], radius=6, fill=(17, 24, 39))
    draw.text((x_right + 18, y_top + 14), "Agent POV (72x96)", fill=(248, 250, 252), font=f_small)

    if solved_now:
        draw.rounded_rectangle([x_right + pov_w - 116, y_top + 10, x_right + pov_w - 10, y_top + 34], radius=6, fill=(22, 163, 74))
        draw.text((x_right + pov_w - 104, y_top + 15), "GOAL SOLVED", fill=(255, 255, 255), font=f_small)
    elif rule_fired:
        draw.rounded_rectangle([x_right + pov_w - 118, y_top + 10, x_right + pov_w - 10, y_top + 34], radius=6, fill=(217, 119, 6))
        draw.text((x_right + pov_w - 106, y_top + 15), "RULE FIRED!", fill=(255, 255, 255), font=f_small)

    # Right bottom: Clean AdA HUD card (444 x 123)
    hud_y = y_top + pov_h + 12
    hud_h = tp_sz - pov_h - 12
    draw.rounded_rectangle([x_right, hud_y, x_right + pov_w - 1, hud_y + hud_h - 1], radius=8, fill=(255, 255, 255), outline=(218, 225, 234), width=1)

    # Trial progress pills
    px = x_right + 12
    py = hud_y + 10
    draw.text((px, py + 3), "Trials:", fill=(71, 85, 105), font=f_bold)
    px += 52
    for t in range(1, num_trials + 1):
        is_cur = t == trial_idx
        is_done = (t - 1) < len(trial_solved)
        won = is_done and trial_solved[t - 1]
        col = TRIAL_COLORS.get(t, (59, 130, 246))
        pill_w = 54
        if is_cur:
            draw.rounded_rectangle([px, py, px + pill_w, py + 22], radius=5, fill=col)
            draw.text((px + 12, py + 4), f"T{t}" + (" *" if solved_now else ""), fill=(255, 255, 255), font=f_small)
        elif is_done:
            bg = (220, 252, 231) if won else (241, 245, 249)
            fg = (21, 128, 61) if won else (100, 116, 139)
            draw.rounded_rectangle([px, py, px + pill_w, py + 22], radius=5, fill=bg, outline=(187, 247, 208) if won else (203, 213, 225))
            draw.text((px + 10, py + 4), f"T{t} " + ("OK" if won else "--"), fill=fg, font=f_small)
        else:
            draw.rounded_rectangle([px, py, px + pill_w, py + 22], radius=5, fill=(248, 250, 252), outline=(226, 232, 240))
            draw.text((px + 18, py + 4), f"T{t}", fill=(148, 163, 184), font=f_small)
        px += pill_w + 6

    # Goal + Rules text
    gy = py + 32
    draw.text((x_right + 12, gy), f"Goal:  {goal_str}", fill=(15, 23, 42), font=f_bold)
    ry = gy + 21
    if not rules_list:
        draw.text((x_right + 12, ry), "Rules:  None (direct navigation & manipulation)", fill=(100, 116, 139), font=f_small)
    else:
        for r_txt, is_hid in rules_list[:2]:
            tag = "[HIDDEN] " if is_hid else "[VISIBLE] "
            col = (180, 83, 9) if is_hid else (71, 85, 105)
            raw_line = tag + r_txt
            short = raw_line if len(raw_line) <= 66 else (raw_line[:63] + "...")
            draw.text((x_right + 12, ry), short, fill=col, font=f_small)
            ry += 17
        if len(rules_list) > 2:
            draw.text((x_right + 12, ry), f"+ {len(rules_list) - 2} more rules...", fill=(148, 163, 184), font=f_small)

    return np.asarray(canvas, dtype=np.uint8)


def render_orbit_showcase(
    out_path: Path,
    *,
    tier: str = "d3_hard",
    seeds: list[int] = (7, 19, 42),
    frames_per_world: int = 48,
    fps: int = 24,
    size: int = 480,
    ssaa: int = 1,
    save_preview_png: Path | None = None,
) -> None:
    """Render a smooth orbiting 3rd-person showcase across multiple procedural 3D worlds."""
    cfg = EnvConfig(render=RenderConfig(shadows=True))
    env = XLandEnv(cfg, backend="jax")

    @jax.jit
    def _render_one(state, az_deg):
        return render_third_person(
            state.task.topology,
            state.physics_state.obj_pos,
            state.physics_state.obj_quat,
            state.obj_shape,
            state.obj_color,
            state.obj_active,
            state.physics_state.player_pos,
            state.player_yaw,
            state.held_obj_idx,
            height=size,
            width=size,
            mode="arena",
            azimuth_deg=az_deg,
            elevation_deg=40.0,
            shadows=True,
            ssaa=ssaa,
            bg_mode="sky",
            env_cfg=cfg,
        )

    W, H = size, size + 44
    writer = _FFmpegWriter(out_path, W, H, fps)
    f_title = _load_font(15, bold=True)
    f_sub = _load_font(11, bold=False)

    t0 = time.perf_counter()
    first_frame_saved = False
    for wi, seed in enumerate(seeds):
        task = generate_preset_task(jax.random.PRNGKey(int(seed)), tier=tier, split="eval", cfg=cfg)
        state, _ = env.reset_episode(jax.random.PRNGKey(int(seed) + 100), task=task)
        goal_str, rules_list = _describe_task(task)
        n_rules = len(rules_list)

        for fi in range(frames_per_world):
            az = -140.0 + 90.0 * (fi / float(max(1, frames_per_world - 1)))
            img = np.asarray(_render_one(state, jnp.float32(az)))

            canvas = Image.new("RGB", (W, H), (255, 255, 255))
            draw = ImageDraw.Draw(canvas)
            draw.text((14, 7), f"JaxLand ({tier})  |  World #{seed}", fill=(17, 24, 39), font=f_title)
            draw.text((14, 26), f"Goal: {goal_str}   ({n_rules} production rules)", fill=(100, 116, 139), font=f_sub)
            canvas.paste(Image.fromarray(img), (0, 44))
            frame = np.asarray(canvas, dtype=np.uint8)
            writer.write(frame)
            if save_preview_png is not None and not first_frame_saved and fi == frames_per_world // 3:
                Image.fromarray(frame).save(save_preview_png)
                first_frame_saved = True
        print(f"[orbit] world {wi+1}/{len(seeds)} (seed={seed}) rendered ({time.perf_counter()-t0:.1f}s)", flush=True)

    writer.close()
    print(f"[orbit] Saved {out_path} ({time.perf_counter()-t0:.1f}s)", flush=True)


def render_ppo_meta_rollout(
    run_dir: Path,
    out_path: Path,
    *,
    tier: str | None = None,
    probe_name: str | None = None,
    world_idx: int = 0,
    num_trials: int = 3,
    max_steps_per_trial: int = 100,
    subframes: int = 4,
    fps: int = 32,
    ssaa: int = 1,
    deterministic: bool = False,
    save_preview_png: Path | None = None,
) -> None:
    """Roll out a saved ``agents/ppo_meta.py`` checkpoint and render smooth [3rd-person | POV + HUD] MP4."""
    from flax.serialization import from_bytes

    from agents.meta_rl import generate_task_pool
    from agents.ppo_meta import PPOMetaConfig, _PPOMetaWrapper, build_ppo_models
    from agents.transformer import (
        ACTION_VEC_DIM,
        init_actor_rollout_cache,
        multicategorical_act,
        pack_obs,
    )
    from agents.wrappers import make_fast_env_config

    cfg_dict = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    cfg = PPOMetaConfig(**{k: v for k, v in cfg_dict.items() if k in PPOMetaConfig.__dataclass_fields__})
    use_tier = tier or cfg.tier
    tier_kw = dict(TIER_PRESETS[use_tier])

    env_cfg = make_fast_env_config(shadows=cfg.shadows)
    ren_cfg = EnvConfig(render=RenderConfig(shadows=True))
    env = XLandEnv(env_cfg, backend="jax")

    if probe_name:
        task = get_probe_task(probe_name, env_cfg)
        task = task.replace(num_trials=jnp.int32(num_trials), trial_steps=jnp.int32(max_steps_per_trial))
        title = f"Meta-PPO ({cfg.size})  |  Probe: {probe_name}"
    else:
        rng = jax.random.PRNGKey(int(cfg.seed))
        _, _, k_ev = jax.random.split(rng, 3)
        eval_kw = dict(tier_kw)
        eval_kw["num_trials_min"] = num_trials
        eval_kw["num_trials_max"] = num_trials
        pool = generate_task_pool(k_ev, max(world_idx + 1, 16), split="eval", cfg=env_cfg, **eval_kw)
        task = jax.tree_util.tree_map(lambda a: a[int(world_idx)], pool)
        task = task.replace(num_trials=jnp.int32(num_trials), trial_steps=jnp.int32(max_steps_per_trial))
        title = f"Meta-PPO ({cfg.size}, {cfg.gate_type}, {cfg.value_loss_type})  |  {use_tier} Eval #{world_idx}"

    goal_str, rules_list = _describe_task(task)

    # Rebuild model & restore params.msgpack (preserve bf16 dtype so pad_rgb_to_4 matches GPU ckpts!)
    is_gpu = jax.default_backend() == "gpu"
    cfg_eval = dataclasses.replace(cfg, use_flash_attn=(cfg.use_flash_attn and is_gpu))
    obs_enc, actor_net, critic_net = build_ppo_models(cfg_eval, is_gpu=bool(cfg.use_bf16))
    is_sep_all = cfg.arch_mode == "separate_all"
    act_dtype = jnp.bfloat16 if cfg.use_bf16 else jnp.float32

    es0, raw_obs0 = env.reset_episode(jax.random.PRNGKey(0), task=task)
    obs0 = pack_obs(jax.tree_util.tree_map(lambda x: x[None, None], raw_obs0), include_trial_info=cfg.include_trial_info)
    k0 = jax.random.PRNGKey(0)
    if is_sep_all:
        enc_params: Any = {"actor": obs_enc.init(k0, obs0), "critic": obs_enc.init(k0, obs0)}
    else:
        enc_params = obs_enc.init(k0, obs0)
    dummy_emb = jnp.zeros((1, 2, cfg.hidden_size), dtype=act_dtype)
    dummy_act = jnp.zeros((1, 2, ACTION_VEC_DIM), dtype=act_dtype)
    dummy_seg = jnp.ones((1, 2), dtype=jnp.int32)
    dummy_pos = jnp.array([[0, 1]], dtype=jnp.int32)
    actor_params = actor_net.init(k0, dummy_emb, dummy_act, dummy_seg, dummy_pos)
    critic_params = critic_net.init(k0, dummy_emb, dummy_act, dummy_seg, dummy_pos) if critic_net is not None else None

    ckpt_path = run_dir / "params.msgpack"
    restored = from_bytes(
        {"enc_params": enc_params, "actor_params": actor_params, "critic_params": critic_params},
        ckpt_path.read_bytes(),
    )
    enc_p = restored["enc_params"]["actor"] if is_sep_all else restored["enc_params"]
    act_p = restored["actor_params"]

    @jax.jit
    def _act_step(raw_obs, prev_oh, cache, pos_t, rng_k):
        obs_bt = pack_obs(jax.tree_util.tree_map(lambda x: x[None, None], raw_obs), include_trial_info=cfg.include_trial_info)
        emb = obs_enc.apply(enc_p, obs_bt)  # (1, 1, D)
        logits, _, new_cache = actor_net.apply(
            act_p, emb, prev_oh[:, None, :], jnp.zeros((1,), dtype=jnp.int32), jnp.array([pos_t], dtype=jnp.int32), cache,
            method=actor_net.step_decode,
        )
        act_idx, act_oh = multicategorical_act(logits, None if deterministic else rng_k)
        return act_idx[0], act_oh, new_cache

    @jax.jit
    def _env_step(es, act_idx):
        return env.step(es, act_idx)

    @jax.jit
    def _render_pair(topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active, p_pos, yaw, pitch, held):
        tp = render_third_person(
            topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active,
            p_pos, yaw, held,
            height=468, width=468, mode="arena", azimuth_deg=-130.0, elevation_deg=42.0,
            shadows=True, ssaa=ssaa, bg_mode="sky", env_cfg=ren_cfg,
        )
        pov = render_rgb(
            topo, obj_pos, obj_quat, obj_shape, obj_color, obj_active,
            p_pos, yaw, pitch,
            height=333, width=444, held_obj_idx=held, shadows=True, env_cfg=ren_cfg,
        )
        return tp, pov

    # Collect multi-trial rollout snapshots
    t0 = time.perf_counter()
    cache = init_actor_rollout_cache(
        1,
        num_layers=cfg.num_memory_layers,
        hidden_size=cfg.hidden_size,
        num_heads=cfg.memory_heads,
        max_len=num_trials * max_steps_per_trial + 4,
        dtype=act_dtype,
    )
    prev_oh = jnp.zeros((1, ACTION_VEC_DIM), dtype=act_dtype)
    es, raw_obs = env.reset_episode(jax.random.PRNGKey(123), task=task)
    global_t = 0
    rng_act = jax.random.PRNGKey(456)
    trial_solved: list[bool] = []
    all_trials_snaps: list[tuple[int, list[dict[str, Any]], list[bool]]] = []

    for tr in range(1, num_trials + 1):
        snaps: list[dict[str, Any]] = []
        solved_tr = False
        for st in range(max_steps_per_trial):
            snaps.append({
                "obj_pos": np.asarray(es.physics_state.obj_pos, dtype=np.float32),
                "obj_quat": np.asarray(es.physics_state.obj_quat, dtype=np.float32),
                "obj_color": np.asarray(es.obj_color, dtype=np.int32),
                "obj_active": np.asarray(es.obj_active, dtype=bool),
                "player_pos": np.asarray(es.physics_state.player_pos, dtype=np.float32),
                "yaw": float(es.player_yaw),
                "pitch": float(es.player_pitch),
                "held": int(es.held_obj_idx),
                "step": st,
                "rew": 0.0,
            })
            rng_act, k_a = jax.random.split(rng_act)
            act_idx, act_oh, cache = _act_step(raw_obs, prev_oh, cache, global_t, k_a)
            prev_oh = act_oh.astype(act_dtype)
            global_t += 1
            es, raw_obs, rew, t_done, _ = _env_step(es, act_idx)
            rew_f = float(rew)
            if rew_f > 0.0:
                solved_tr = True
                snaps.append({
                    "obj_pos": np.asarray(es.physics_state.obj_pos, dtype=np.float32),
                    "obj_quat": np.asarray(es.physics_state.obj_quat, dtype=np.float32),
                    "obj_color": np.asarray(es.obj_color, dtype=np.int32),
                    "obj_active": np.asarray(es.obj_active, dtype=bool),
                    "player_pos": np.asarray(es.physics_state.player_pos, dtype=np.float32),
                    "yaw": float(es.player_yaw),
                    "pitch": float(es.player_pitch),
                    "held": int(es.held_obj_idx),
                    "step": st + 1,
                    "rew": rew_f,
                })
                break
            if bool(t_done):
                break
        all_trials_snaps.append((tr, snaps, list(trial_solved)))
        trial_solved.append(solved_tr)
        if tr < num_trials:
            es, raw_obs = env.reset_trial(es, jax.random.PRNGKey(1000 + tr))

    print(f"[ppo_meta] Rollout done ({time.perf_counter()-t0:.1f}s) | solved={trial_solved}", flush=True)

    # Render interpolated frames to MP4
    writer = _FFmpegWriter(out_path, 960, 544, fps)
    eff_hz = float(fps) / float(max(1, subframes))
    topo = task.topology
    obj_shape = es.obj_shape
    saved_preview = False
    total_frames = 0

    for tr, snaps, prior_solved in all_trials_snaps:
        interp = _interpolate_snaps(snaps, subframes=subframes, hold_end=fps // 2)
        for fi, sp in enumerate(interp):
            tp_img, pov_img = _render_pair(
                topo,
                jnp.asarray(sp["obj_pos"]),
                jnp.asarray(sp["obj_quat"]),
                obj_shape,
                jnp.asarray(sp["obj_color"]),
                jnp.asarray(sp["obj_active"]),
                jnp.asarray(sp["player_pos"]),
                jnp.float32(sp["yaw"]),
                jnp.float32(sp["pitch"]),
                jnp.int32(sp["held"]),
            )
            frame = _compose_panel(
                np.asarray(tp_img),
                np.asarray(pov_img),
                title=title,
                goal_str=goal_str,
                rules_list=rules_list,
                trial_idx=tr,
                num_trials=num_trials,
                step_in_trial=int(sp["step"]),
                trial_steps=max_steps_per_trial,
                trial_solved=prior_solved,
                solved_now=float(sp["rew"]) > 0.0,
                rule_fired=bool(sp.get("rule_fired", False)),
                eff_hz=eff_hz,
            )
            writer.write(frame)
            if save_preview_png is not None and not saved_preview and fi == min(12, len(interp) - 1):
                Image.fromarray(frame).save(save_preview_png)
                saved_preview = True
            total_frames += 1
        print(f"[ppo_meta] Trial {tr}/{num_trials} rendered ({total_frames} frames, {time.perf_counter()-t0:.1f}s)", flush=True)

    writer.close()
    print(f"[ppo_meta] Saved {out_path} ({total_frames} frames in {time.perf_counter()-t0:.1f}s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="JaxLand AdA-style smooth video renderer")
    p.add_argument("--mode", choices=("orbit", "ppo_meta"), default="orbit")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--preview-png", type=Path, default=None)
    p.add_argument("--tier", type=str, default="d3_hard", choices=tuple(TIER_PRESETS.keys()))
    p.add_argument("--seeds", type=str, default="7,19,42")
    p.add_argument("--frames-per-world", type=int, default=48)
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument("--probe", type=str, default=None)
    p.add_argument("--world-idx", type=int, default=0)
    p.add_argument("--num-trials", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--subframes", type=int, default=4)
    p.add_argument("--fps", type=int, default=32)
    p.add_argument("--size", type=int, default=480)
    p.add_argument("--ssaa", type=int, default=1)
    p.add_argument("--deterministic", action="store_true")
    args = p.parse_args()

    if args.mode == "orbit":
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        render_orbit_showcase(
            args.out,
            tier=args.tier,
            seeds=seeds,
            frames_per_world=args.frames_per_world,
            fps=args.fps,
            size=args.size,
            ssaa=args.ssaa,
            save_preview_png=args.preview_png,
        )
    else:
        assert args.run_dir is not None, "--run-dir is required for --mode ppo_meta"
        render_ppo_meta_rollout(
            args.run_dir,
            args.out,
            tier=args.tier,
            probe_name=args.probe,
            world_idx=args.world_idx,
            num_trials=args.num_trials,
            max_steps_per_trial=args.max_steps,
            subframes=args.subframes,
            fps=args.fps,
            ssaa=args.ssaa,
            deterministic=args.deterministic,
            save_preview_png=args.preview_png,
        )


if __name__ == "__main__":
    main()
