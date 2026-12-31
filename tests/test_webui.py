"""Integration and smoke tests for M5 Browser Web UI (`xland_jax.play`)."""

from __future__ import annotations

import ast
import base64
import io
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image
import pytest
import uvicorn
from websockets.sync.client import connect

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def live_server_url():
    from xland_jax.play.server import create_app

    app = create_app()
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    port = sock.getsockname()[1]

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10.0
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("uvicorn server exited prematurely")
            if time.monotonic() > deadline:
                raise TimeoutError("uvicorn server did not start within 10s")
            time.sleep(0.02)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        sock.close()


def _decode_b64_rgb(raw_b64: str) -> np.ndarray:
    data = base64.b64decode(raw_b64)
    img = Image.open(io.BytesIO(data)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _ws_send_recv(ws, msg: dict, timeout: float = 15.0) -> dict:
    ws.send(json.dumps(msg))
    return json.loads(ws.recv(timeout=timeout))


def test_cli_help_and_invalid_flags() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "xland_jax.play.server", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    help_text = (proc.stdout + proc.stderr).lower()
    for flag in ("--host", "--port", "--width", "--height", "--seed", "--probe", "--shadows", "--minimap"):
        assert flag in help_text

    bad_flag = subprocess.run(
        [sys.executable, "-m", "xland_jax.play.server", "--unknown-flag-xyz-999"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert bad_flag.returncode != 0

    bad_port = subprocess.run(
        [sys.executable, "-m", "xland_jax.play.server", "--port", "99999"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert bad_port.returncode != 0


def test_import_no_eager_jax_init() -> None:
    play_dir = REPO_ROOT / "xland_jax" / "play"
    for py_file in sorted(play_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    if isinstance(sub.func.value, ast.Name) and sub.func.value.id in ("jax", "jnp"):
                        raise AssertionError(f"Module-level JAX call in {py_file.name}:{sub.lineno}")

    env_vars = dict(os.environ, JAX_PLATFORMS="nonexistent_invalid_backend", PYTHONPATH=str(REPO_ROOT))
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import jax._src.xla_bridge as xb, xland_jax.play, xland_jax.play.server; "
            "assert xb._backends == {}, xb._backends; print('CLEAN')",
        ],
        cwd=str(REPO_ROOT),
        env=env_vars,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CLEAN" in proc.stdout


def test_http_routes_root_api_probes_and_404(live_server_url: str) -> None:
    with urllib.request.urlopen(f"{live_server_url}/", timeout=10.0) as resp:
        assert resp.status == 200
        assert "text/html" in resp.headers.get("Content-Type", "").lower()
        html = resp.read().decode("utf-8")
    low = html.lower()
    assert "<canvas" in low
    assert "websocket" in low
    assert "goal" in low and "rules" in low
    assert "start trial" in low
    assert "reveal rules" in low

    with urllib.request.urlopen(f"{live_server_url}/api/probes", timeout=10.0) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
    assert len(data["probes"]) == 30
    assert "wrong_pair_disappears" in data["probes"]

    with urllib.request.urlopen(f"{live_server_url}/health", timeout=10.0) as resp:
        assert resp.status == 200
        assert json.loads(resp.read().decode("utf-8"))["status"] == "ok"

    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(f"{live_server_url}/nonexistent-route-xyz", timeout=10.0)
    assert exc_info.value.code == 404


def test_ws_gameplay_roundtrip_step_reset_and_4_3_frame(live_server_url: str) -> None:
    ws_url = live_server_url.replace("http://", "ws://", 1) + "/ws"
    with connect(ws_url, open_timeout=10.0) as ws:
        init = json.loads(ws.recv(timeout=20.0))
        assert init["phase"] == "pre_trial"
        for key in (
            "goal",
            "rules",
            "revealed",
            "trial_idx",
            "num_trials",
            "time_remaining",
            "score",
            "episode_score",
            "is_holding",
            "fps",
            "controls",
        ):
            assert key in init

        frame0 = _decode_b64_rgb(init["frame_b64"])
        assert frame0.shape == (360, 480, 3)
        assert frame0.shape[1] * 3 == frame0.shape[0] * 4
        assert float(frame0.astype(np.float32).std()) > 1.0
        assert init["minimap_b64"] is not None

        start_msg = _ws_send_recv(ws, {"type": "start_trial"})
        assert start_msg["phase"] == "playing"
        t_start = float(start_msg["time_remaining"])

        cur = start_msg
        for _ in range(5):
            cur = _ws_send_recv(ws, {"type": "step", "action": [1, 0, 4, 1, 0, 0]})
        frame1 = _decode_b64_rgb(cur["frame_b64"])
        assert float(cur["time_remaining"]) < t_start
        assert float(np.abs(frame1.astype(np.float32) - frame0.astype(np.float32)).mean()) > 0.1

        rst = _ws_send_recv(ws, {"type": "reset_trial"})
        assert float(rst["time_remaining"]) >= t_start - 0.3
        assert float(rst["score"]) == pytest.approx(0.0, abs=1e-5)


def test_ws_probe_reveal_rules_and_next_task(live_server_url: str) -> None:
    ws_url = live_server_url.replace("http://", "ws://", 1) + "/ws"
    with connect(ws_url, open_timeout=10.0) as ws:
        json.loads(ws.recv(timeout=15.0))
        p_msg = _ws_send_recv(ws, {"type": "select_probe", "name": "wrong_pair_disappears"})
        assert p_msg["revealed"] is False
        rules_hidden = json.dumps(p_msg["rules"])
        assert "?" in rules_hidden

        rev = _ws_send_recv(ws, {"type": "toggle_reveal"})
        assert rev["revealed"] is True
        rules_revealed = json.dumps(rev["rules"])
        assert rules_revealed != rules_hidden

        unrev = _ws_send_recv(ws, {"type": "toggle_reveal"})
        assert unrev["revealed"] is False

        mm_off = _ws_send_recv(ws, {"type": "toggle_minimap"})
        assert mm_off["minimap"] is False and mm_off["minimap_b64"] is None
        mm_on = _ws_send_recv(ws, {"type": "toggle_minimap"})
        assert mm_on["minimap"] is True and mm_on["minimap_b64"] is not None

        sh_off = _ws_send_recv(ws, {"type": "toggle_shadows"})
        assert sh_off["shadows"] is False
        sh_on = _ws_send_recv(ws, {"type": "toggle_shadows"})
        assert sh_on["shadows"] is True

        nxt = _ws_send_recv(ws, {"type": "next_task"})
        assert nxt["probe_name"] != "wrong_pair_disappears"
        assert _decode_b64_rgb(nxt["frame_b64"]).shape == (360, 480, 3)


def test_ws_resilience_malformed_json_unknown_cmd_oob_action_unknown_probe(live_server_url: str) -> None:
    ws_url = live_server_url.replace("http://", "ws://", 1) + "/ws"
    with connect(ws_url, open_timeout=10.0) as ws:
        json.loads(ws.recv(timeout=15.0))

        ws.send("{not_valid_json")
        bad_json_resp = json.loads(ws.recv(timeout=10.0))
        assert bad_json_resp["error"] is not None

        unk_cmd_resp = _ws_send_recv(ws, {"type": "unknown_cmd_xyz"})
        assert unk_cmd_resp["error"] is not None

        unk_probe_resp = _ws_send_recv(ws, {"type": "select_probe", "name": "nonexistent_probe_xyz_999"})
        assert unk_probe_resp["error"] is not None

        _ws_send_recv(ws, {"type": "start_trial"})
        oob_resp = _ws_send_recv(ws, {"type": "step", "action": [999, -5, 10, -1, 5, 99]})
        assert oob_resp["error"] is None
        assert _decode_b64_rgb(oob_resp["frame_b64"]).shape == (360, 480, 3)

    # Fresh connection still works cleanly
    with connect(ws_url, open_timeout=10.0) as ws2:
        msg2 = json.loads(ws2.recv(timeout=10.0))
        assert "trial_idx" in msg2


def test_ws_select_seed_procedural(live_server_url: str) -> None:
    ws_url = live_server_url.replace("http://", "ws://", 1) + "/ws"
    with connect(ws_url, open_timeout=10.0) as ws:
        json.loads(ws.recv(timeout=15.0))
        # Generous timeout for cold CPU generate_task XLA compilation
        seed_msg = _ws_send_recv(ws, {"type": "select_seed", "seed": 123, "split": "train"}, timeout=90.0)
        assert seed_msg["mode"] == "procedural"
        assert seed_msg["seed"] == 123
        assert seed_msg["phase"] == "pre_trial"

        playing = _ws_send_recv(ws, {"type": "start_trial"})
        assert playing["phase"] == "playing"
        frame = _decode_b64_rgb(playing["frame_b64"])
        assert frame.shape == (360, 480, 3)
        assert frame.shape[1] * 3 == frame.shape[0] * 4


def test_html_js_task_input_guard_pointer_lock_exit_and_seed_bounds(live_server_url: str) -> None:
    with urllib.request.urlopen(f"{live_server_url}/", timeout=10.0) as resp:
        assert resp.status == 200
        html = resp.read().decode("utf-8")

    # Seed input bounds match JS MAX_SAFE_INTEGER within int64
    seed_input_match = re.search(r'<input[^>]*id="seedInput"[^>]*>', html)
    assert seed_input_match is not None
    seed_tag = seed_input_match.group(0)
    assert 'max="9007199254740991"' in seed_tag
    assert 'min="-9007199254740991"' in seed_tag

    # Extract inline script and validate JS syntax with node if installed
    script_match = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
    assert script_match is not None
    script_src = script_match.group(1)

    node_bin = shutil.which("node")
    if node_bin is not None:
        node_proc = subprocess.run(
            [node_bin, "--check"],
            input=script_src,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert node_proc.returncode == 0, node_proc.stderr

    # UX Bug 1: applyPayload guards task inputs by task change & activeElement
    apply_match = re.search(
        r"function applyPayload\(msg\)\s*\{(.*?)\n\s{6}\}",
        script_src,
        flags=re.DOTALL,
    )
    assert apply_match is not None
    apply_body = apply_match.group(1)
    assert "lastServerTask" in apply_body
    assert "taskChanged" in apply_body
    assert "document.activeElement !== probeSelect" in apply_body
    assert "document.activeElement !== seedInput" in apply_body
    assert "document.activeElement !== splitSelect" in apply_body

    # UX Bug 2: release pointer lock when transitioning out of playing
    assert "prevPhase" in apply_body
    assert 'prevPhase === "playing"' in apply_body
    assert 'nextPhase !== "playing"' in apply_body
    assert "exitPointerLock" in apply_body


def test_ws_select_seed_int64_overflow_returns_error_and_keeps_ws_open(live_server_url: str) -> None:
    ws_url = live_server_url.replace("http://", "ws://", 1) + "/ws"
    with connect(ws_url, open_timeout=10.0) as ws:
        init = json.loads(ws.recv(timeout=15.0))
        assert init["phase"] == "pre_trial"

        for bad_seed in (2**63, -(2**63) - 1):
            err_resp = _ws_send_recv(ws, {"type": "select_seed", "seed": bad_seed})
            assert err_resp["error"] is not None
            assert "64-bit" in err_resp["error"]

        # WebSocket must remain open and functional for subsequent commands
        started = _ws_send_recv(ws, {"type": "start_trial"})
        assert started["error"] is None
        assert started["phase"] == "playing"

        stepped = _ws_send_recv(ws, {"type": "step", "action": [0, 0, 2, 1, 0, 0]})
        assert stepped["error"] is None
        assert stepped["phase"] == "playing"
        assert _decode_b64_rgb(stepped["frame_b64"]).shape == (360, 480, 3)


def test_create_app_eager_probe_and_seed_validation_without_jax_init() -> None:
    script = "\n".join(
        [
            "import jax._src.xla_bridge as xb",
            "import pytest",
            "from xland_jax.play.server import create_app",
            "with pytest.raises((KeyError, ValueError)):",
            "    create_app(probe='nonexistent_probe_xyz')",
            "with pytest.raises(ValueError):",
            "    create_app(seed=2**63)",
            "with pytest.raises(ValueError):",
            "    create_app(seed=-(2**63) - 1)",
            "for bad_seed in (1.5, 1.0, True, False):",
            "    with pytest.raises(ValueError):",
            "        create_app(seed=bad_seed)",
            "app = create_app(probe='Wrong Pair Disappears')",
            "assert app.state.play_config.probe == 'wrong_pair_disappears'",
            "assert xb._backends == {}, xb._backends",
            "print('EAGER_VALIDATION_CLEAN')",
        ]
    )
    env_vars = dict(os.environ, JAX_PLATFORMS="nonexistent_invalid_backend", PYTHONPATH=str(REPO_ROOT))
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env_vars,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert "EAGER_VALIDATION_CLEAN" in proc.stdout

    bad_cli_seed = subprocess.run(
        [sys.executable, "-m", "xland_jax.play.server", "--seed", str(2**63)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert bad_cli_seed.returncode != 0


def test_sanitize_action_edge_cases() -> None:
    from xland_jax.play.server import _IDLE_ACTION, _sanitize_action

    dims = (3, 3, 5, 3, 2, 4)
    np.testing.assert_array_equal(_sanitize_action([1e309, 0, 2, 1, 0, 0], dims), _IDLE_ACTION)
    np.testing.assert_array_equal(_sanitize_action([float("inf"), 0, 2, 1, 0, 0], dims), _IDLE_ACTION)
    np.testing.assert_array_equal(_sanitize_action([float("-inf"), 0, 2, 1, 0, 0], dims), _IDLE_ACTION)
    np.testing.assert_array_equal(_sanitize_action([float("nan"), 0, 2, 1, 0, 0], dims), _IDLE_ACTION)
    np.testing.assert_array_equal(_sanitize_action([1.9, 0.0, 2.0, 1.0, 0.0, 0.0], dims), [1, 0, 2, 1, 0, 0])
    np.testing.assert_array_equal(_sanitize_action([True, False, 2, 1, 0, 0], dims), [1, 0, 2, 1, 0, 0])


def test_ws_select_seed_rejects_bool_float_and_step_handles_nonfinite_actions(live_server_url: str) -> None:
    ws_url = live_server_url.replace("http://", "ws://", 1) + "/ws"
    with connect(ws_url, open_timeout=10.0) as ws:
        init = json.loads(ws.recv(timeout=15.0))
        assert init["phase"] == "pre_trial"

        for bad_seed in (True, False, 1.5, 1.0, "1.5"):
            err_resp = _ws_send_recv(ws, {"type": "select_seed", "seed": bad_seed})
            assert err_resp["error"] is not None, f"Expected error for seed={bad_seed!r}"
            assert err_resp["mode"] == init["mode"]

        started = _ws_send_recv(ws, {"type": "start_trial"})
        assert started["error"] is None
        assert started["phase"] == "playing"

        for raw_payload in (
            '{"type": "step", "action": [1e309, 0, 2, 1, 0, 0]}',
            '{"type": "step", "action": [Infinity, 0, 2, 1, 0, 0]}',
            '{"type": "step", "action": [-Infinity, 0, 2, 1, 0, 0]}',
            '{"type": "step", "action": [NaN, 0, 2, 1, 0, 0]}',
        ):
            ws.send(raw_payload)
            resp = json.loads(ws.recv(timeout=15.0))
            assert resp["error"] is None
            assert resp["phase"] == "playing"
            assert _decode_b64_rgb(resp["frame_b64"]).shape == (360, 480, 3)

        finite_float_resp = _ws_send_recv(ws, {"type": "step", "action": [1.9, 0.0, 2.0, 1.0, 0.0, 0.0]})
        assert finite_float_resp["error"] is None
        assert finite_float_resp["phase"] == "playing"
        assert _decode_b64_rgb(finite_float_resp["frame_b64"]).shape == (360, 480, 3)
