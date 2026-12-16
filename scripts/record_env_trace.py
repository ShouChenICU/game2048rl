"""Record a deterministic 2048 trace (fixtures/trace.json) for the JS parity test.

Covers: reset opening (two spawns), [2,2,2,2] merge-no-remerge, a no-move
action (all-false mask), a full-board terminal position, and a board
containing 16384 (obs saturation).
"""

import json
from pathlib import Path

import numpy as np

from game2048_rl.env import Vectorized2048Env


def board_of(env) -> list[list[int]]:
    return [[int(v) for v in row] for row in env._boards[0]]


def reset_entry(env) -> dict:
    b = board_of(env)
    spawns = [
        {"cell": r * 4 + c, "value": b[r][c]}
        for r in range(4) for c in range(4) if b[r][c] != 0
    ]
    return {"type": "reset", "board": b, "spawns": spawns}


def step_entry(env, action: int) -> dict:
    before = board_of(env)
    mask = [bool(m) for m in env.action_mask()[0]]
    moved = [[int(v) for v in row] for row in env._apply_action(env._boards, action)[0][0]]
    _, rewards, terminals, infos = env.step(np.array([action]))
    after = board_of(env)
    spawn_cell = spawn_value = None
    for r in range(4):
        for c in range(4):
            if moved[r][c] != after[r][c]:  # exactly the spawned cell
                spawn_cell, spawn_value = r * 4 + c, after[r][c]
    return {
        "type": "step",
        "board_before": before,
        "action": action,
        "board_after": after,
        "spawn_cell": spawn_cell,
        "spawn_value": spawn_value,
        "gain": int(rewards[0]),
        "score_after": int(infos["score"][0]),
        "terminal": bool(terminals[0]),
        "mask": mask,
    }


def boards(rows) -> np.ndarray:
    return np.array(rows)[None]


def main() -> None:
    env = Vectorized2048Env(1, seed=2048)
    env.reset()
    steps = [reset_entry(env)]

    # 1. merge-no-remerge: [2,2,2,2] left -> [4,4,0,0], gain 8.
    env.set_boards(boards([[2, 2, 2, 2], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]))
    steps.append(step_entry(env, 3))

    # 2. no-move action: checkerboard, every action masked false.
    env.set_boards(boards([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]]))
    steps.append(step_entry(env, 3))

    # 3. full-board terminal position; left is a no-move there.
    env.set_boards(boards([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 8, 4], [4, 8, 4, 8]]))
    steps.append(step_entry(env, 3))

    # 4. board containing 16384 (obs saturation); right moves and spawns.
    env.set_boards(boards([[16384, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]))
    steps.append(step_entry(env, 1))

    out = Path(__file__).resolve().parents[1] / "fixtures" / "trace.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"seed": 2048, "steps": steps}, indent=1) + "\n")
    print(f"wrote {out} ({len(steps)} entries)")


if __name__ == "__main__":
    main()
