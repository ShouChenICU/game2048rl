"""HTTP-level tests for the play browser UI (port 0, injected tiny policy)."""

import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from game2048_rl.models import PolicyValueCNN
from game2048_rl.play import PlaySession, serve


@pytest.fixture()
def play():
    """Server on an ephemeral port over a human-mode session (AI tests switch)."""
    session = PlaySession(PolicyValueCNN(width=4).eval(), seed=7, speed=30)
    session.set_mode("human")  # deterministic boards; the AI thread idles
    server = serve("127.0.0.1", 0, session)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield base, session
    finally:
        server.shutdown()
        server.server_close()
        session.close()
        thread.join(timeout=2)


def _get(base: str, path: str = "/state"):
    with urllib.request.urlopen(base + path) as resp:
        return resp.status, json.loads(resp.read())


def _post(base: str, path: str, obj=None):
    req = urllib.request.Request(
        base + path, data=json.dumps(obj if obj is not None else {}).encode(), method="POST"
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _boards(value: int) -> np.ndarray:
    return np.full((1, 4, 4), value, dtype=np.int64)


def test_index_serves_grid_page(play):
    base, _ = play
    with urllib.request.urlopen(base + "/") as resp:
        body = resp.read().decode()
        assert resp.status == 200
        assert "text/html" in resp.headers["Content-Type"]
    assert body.count('class="tile"') == 16  # 4x4 grid markup
    assert "人类对战" in body and "重新开始" in body


def test_state_shape_and_keys(play):
    base, _ = play
    status, s = _get(base)
    assert status == 200
    assert set(s) == {
        "board", "score", "max_tile", "terminal", "mode",
        "episode", "steps", "history", "speed",
    }
    assert len(s["board"]) == 4 and all(len(row) == 4 for row in s["board"])
    assert s["mode"] == "human" and s["episode"] == 0


def test_known_board_roundtrips(play):
    base, session = play
    board = [[2, 4, 8, 16], [0, 0, 0, 0], [32, 64, 0, 0], [0, 0, 0, 2]]
    session.set_boards(np.asarray(board, dtype=np.int64)[None])
    _, s = _get(base)
    assert s["board"] == board  # obs planes decode back to exact values
    assert s["max_tile"] == 64


def test_human_act_moves_and_scores(play):
    base, session = play
    session.set_boards(np.asarray([[2, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])[None])
    status, s = _post(base, "/act", {"action": 1})  # right: merge into the wall
    assert status == 200
    assert s["score"] == 4
    assert s["board"][0][3] == 4
    assert sum(map(sum, s["board"])) in (6, 8)  # merged 4 + spawned 2/4

    _post(base, "/restart")  # fresh score for the second check
    session.set_boards(np.asarray([[0, 0, 0, 2], [0, 0, 0, 2], [0, 0, 0, 0], [0, 0, 0, 0]])[None])
    status, s = _post(base, "/act", {"action": 0})  # up: merge into the top wall
    assert status == 200
    assert s["score"] == 4
    assert s["board"][0][3] == 4


def test_mode_switches_and_act_guards(play):
    base, _ = play
    status, s = _post(base, "/mode", {"mode": "ai"})
    assert status == 200 and s["mode"] == "ai"
    status, s = _post(base, "/act", {"action": 2})
    assert status == 409 and "error" in s  # AI mode rejects human moves
    assert _post(base, "/mode", {"mode": "x"})[0] == 400
    status, s = _post(base, "/mode", {"mode": "human"})
    assert status == 200 and s["mode"] == "human"


def test_speed_clamps(play):
    base, _ = play
    assert _post(base, "/speed", {"steps_per_s": 99})[1]["speed"] == 30
    assert _post(base, "/speed", {"steps_per_s": 0})[1]["speed"] == 1
    assert _post(base, "/speed", {"steps_per_s": 8})[1]["speed"] == 8


def test_ai_thread_advances_on_its_own(play):
    base, session = play
    _post(base, "/mode", {"mode": "ai"})
    _, before = _get(base)
    time.sleep(0.3)
    _, after = _get(base)
    assert after["steps"] > before["steps"]


def test_restart_starts_fresh_episode(play):
    base, _ = play
    _post(base, "/act", {"action": 0})
    status, s = _post(base, "/restart")
    assert status == 200
    assert s["steps"] == 0 and s["score"] == 0
    assert sum(v != 0 for row in s["board"] for v in row) == 2  # two opening tiles
