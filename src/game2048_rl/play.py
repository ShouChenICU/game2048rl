"""Browser UI for watching and playing the trained agent (stdlib only)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from collections import deque
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

from game2048_rl.config import PPOConfig
from game2048_rl.env import _VALUES, Vectorized2048Env
from game2048_rl.evaluate import latest_checkpoint, load_checkpoint

_PAGE = Path(__file__).with_name("play.html").read_bytes()
_SPEED_RANGE = (1.0, 30.0)


class PlayError(Exception):
    """Session error carrying the HTTP status to answer with (400/409)."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _decode_board(obs: np.ndarray) -> list[list[int]]:
    """Tile values from one-hot planes: argmax over the plane axis."""
    idx = obs[0].argmax(axis=0)  # (14, B, B) -> (B, B) plane indices
    return [[int(_VALUES[v]) for v in row] for row in idx.tolist()]


class PlaySession:
    """One 2048 game plus HTTP-facing state, under a single lock; the policy
    is injectable and must already be ``eval()``-mode on its device."""

    def __init__(
        self, policy: torch.nn.Module, seed: int = 0, speed: float = 8.0
    ) -> None:
        self._policy = policy
        self._device = next(policy.parameters()).device
        self._env = Vectorized2048Env(1, seed=seed)
        self._obs = self._env.reset()
        self._score = 0
        self._steps = 0
        self._terminal = False
        self._mode = "ai"
        self._episode = 0
        self._history: deque = deque(maxlen=10)
        self._speed = self._clamp_speed(speed)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._ai_loop, daemon=True)
        self._thread.start()

    def state(self) -> dict:
        with self._lock:
            return self._snapshot()

    def act(self, action) -> dict:
        """Human-mode move: exactly one env step, returns the new state."""
        a = int(action)
        with self._lock:
            if self._mode != "human":
                raise PlayError(409, "act requires human mode")
            if self._terminal:
                raise PlayError(409, "episode over — POST /restart")
            if a not in (0, 1, 2, 3):
                raise PlayError(400, "action must be in 0..3")
            self._step(a)
            return self._snapshot()

    def set_mode(self, mode) -> dict:
        """Switch mode; AI takeover mid-episode keeps the board (no reset)."""
        if mode not in ("ai", "human"):
            raise PlayError(400, "mode must be 'ai' or 'human'")
        with self._lock:
            self._mode = mode
            return self._snapshot()

    def set_speed(self, speed) -> dict:
        with self._lock:
            self._speed = self._clamp_speed(speed)
            return self._snapshot()

    def restart(self) -> dict:
        """Start a fresh episode, recording the current one if it progressed."""
        with self._lock:
            if self._steps > 0:
                self._record()
            self._new_episode()
            return self._snapshot()

    def set_boards(self, boards) -> None:
        """Test/debug seam mirroring ``env.set_boards`` (score/RNG untouched)."""
        with self._lock:
            self._env.set_boards(boards)
            # No public raw-board accessor; re-encode in place.
            self._obs = self._env._encode(self._env._boards)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    @staticmethod
    def _clamp_speed(speed) -> float:
        lo, hi = _SPEED_RANGE
        return float(max(lo, min(hi, float(speed))))

    def _step(self, action: int) -> None:
        obs, rewards, terminals, _infos = self._env.step(np.array([action]))
        self._obs = obs
        self._score += int(rewards[0])
        self._steps += 1
        self._terminal = bool(terminals[0])

    def _record(self) -> None:
        snap = self._snapshot()
        self._history.append({"score": snap["score"], "max_tile": snap["max_tile"]})
        self._episode += 1

    def _new_episode(self) -> None:
        self._obs = self._env.reset()
        self._score = 0
        self._steps = 0
        self._terminal = False

    def _snapshot(self) -> dict:
        board = _decode_board(self._obs)
        return {
            "board": board,
            "score": self._score,
            "max_tile": max(map(max, board)),
            "terminal": self._terminal,
            "mode": self._mode,
            "episode": self._episode,
            "steps": self._steps,
            "history": list(self._history),
            "speed": self._speed,
        }

    def _greedy_action(self) -> int:
        obs_t = torch.as_tensor(self._obs, device=self._device)
        mask_t = torch.as_tensor(self._env.action_mask(), device=self._device)
        with torch.no_grad():
            logits, _ = self._policy(obs_t, mask_t)
        return int(logits.argmax(-1)[0])

    def _ai_loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                if self._terminal and self._mode == "ai":
                    self._new_episode()  # post-terminal pause elapsed
                    continue
                active = self._mode == "ai"
                period = 1.0 / self._speed
            if not active:
                if self._stop.wait(0.2):  # idle poll; wakes early on shutdown
                    return
                continue
            if self._stop.wait(period):
                return
            with self._lock:
                ended = False
                if self._mode == "ai" and not self._terminal:
                    self._step(self._greedy_action())
                    ended = self._terminal
                    if ended:
                        self._record()
            if ended:
                self._stop.wait(1.5)  # hold the final board up before reset


class PlayHandler(SimpleHTTPRequestHandler):
    """Routes ``/``, ``/state`` and the POST endpoints onto the session the
    :func:`serve` factory attached to the server instance."""

    def log_message(self, fmt: str, *args) -> None:  # silence per-request logs
        pass

    def _send(self, status: int, ctype: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj: dict) -> None:
        self._send(status, "application/json", json.dumps(obj).encode())

    def do_GET(self) -> None:
        if self.path == "/":
            self._send(200, "text/html; charset=utf-8", _PAGE)
        elif self.path == "/state":
            self._json(200, self.server.session.state())
        else:
            self._json(404, {"error": f"no route: {self.path}"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(400, {"error": "invalid JSON body"})
            return
        if not isinstance(body, dict):
            self._json(400, {"error": "expected a JSON object"})
            return
        session = self.server.session
        try:
            if self.path == "/act":
                out = session.act(body.get("action"))
            elif self.path == "/mode":
                out = session.set_mode(body.get("mode"))
            elif self.path == "/speed":
                out = session.set_speed(body.get("steps_per_s"))
            elif self.path == "/restart":
                out = session.restart()
            else:
                self._json(404, {"error": f"no route: {self.path}"})
                return
        except PlayError as e:
            self._json(e.status, {"error": str(e)})
        except (TypeError, ValueError) as e:  # bad/missing value
            self._json(400, {"error": str(e)})
        else:
            self._json(200, out)


def serve(host: str, port: int, session: PlaySession) -> ThreadingHTTPServer:
    """Bind a server for ``session`` without serving (tests use port 0)."""
    server = ThreadingHTTPServer((host, port), PlayHandler)
    server.session = session
    return server


def main(argv: list[str] | None = None) -> int:
    """Console-script entry point."""
    p = argparse.ArgumentParser(
        prog="play",
        description="Browser UI to watch or play the trained agent",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--ckpt", default=None, help="checkpoint file (default: latest under checkpoints/)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--speed", type=float, default=8.0, help="AI steps per second (1..30)")
    args = p.parse_args(argv)

    try:
        ckpt = args.ckpt or latest_checkpoint(PPOConfig().checkpoint_dir)
        policy, _cfg, iteration = load_checkpoint(ckpt)
    except FileNotFoundError:
        where = args.ckpt or PPOConfig().checkpoint_dir
        print(f"play: no checkpoint at {where!r}; train first: uv run train", file=sys.stderr)
        return 2

    policy = policy.to(args.device)
    session = PlaySession(policy, speed=args.speed)
    server = serve(args.host, args.port, session)
    url = f"http://{args.host}:{server.server_address[1]}/"
    print(f"play: {url} (checkpoint: {ckpt}, iteration {iteration}, device {args.device})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nplay: stopped")
    finally:
        server.server_close()
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
