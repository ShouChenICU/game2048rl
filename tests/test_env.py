"""Tests for the vectorized 2048 environment."""

import numpy as np
import pytest

from game2048_rl.env import Vectorized2048Env, _merge_rows

B = 4
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3


def _single_env(seed: int = 0) -> Vectorized2048Env:
    return Vectorized2048Env(1, seed=seed)


def _set(env: Vectorized2048Env, board) -> None:
    env.set_boards(np.asarray(board, dtype=np.int64)[None, ...])


def _place(pattern, action: int) -> np.ndarray:
    """Board with ``pattern`` laid along the move axis, ordered from the
    wall the tiles slide toward."""
    board = np.zeros((B, B), dtype=np.int64)
    for k, val in enumerate(pattern):
        if action == LEFT:      # row 0, left -> right
            board[0, k] = val
        elif action == RIGHT:   # row 0, right -> left
            board[0, B - 1 - k] = val
        elif action == UP:      # column 0, top -> bottom
            board[k, 0] = val
        else:                   # DOWN: column 0, bottom -> top
            board[B - 1 - k, 0] = val
    return board


def _cells_after(action: int, values) -> list[tuple[tuple[int, int], int]]:
    """Coords of merged tiles: ``values[k]`` sits k cells along the move."""
    cells = []
    for k, v in enumerate(values):
        if v == 0:
            continue
        if action == LEFT:
            cells.append(((0, k), v))
        elif action == RIGHT:
            cells.append(((0, B - 1 - k), v))
        elif action == UP:
            cells.append(((k, 0), v))
        else:
            cells.append(((B - 1 - k, 0), v))
    return cells


# 1a. Unit tests for the row/column transform helper.
@pytest.mark.parametrize(
    "row, expected, gain",
    [
        ([2, 2, 2, 2], [4, 4, 0, 0], 8),
        ([4, 2, 2, 0], [4, 4, 0, 0], 4),
        ([2, 2, 4, 4], [4, 8, 0, 0], 12),
        ([2, 2, 2, 0], [4, 2, 0, 0], 4),
        ([4, 4, 4, 4], [8, 8, 0, 0], 16),
        ([0, 2, 0, 2], [4, 0, 0, 0], 4),
        ([2, 4, 8, 16], [2, 4, 8, 16], 0),
    ],
)
def test_merge_rows_unit(row, expected, gain):
    rows = np.array([row], dtype=np.int64)
    merged, gains = _merge_rows(rows)
    assert merged[0].tolist() == expected
    assert gains.tolist() == [gain]


def test_merge_rows_mirror_right_equals_flip():
    # Right-merge == flip, left-merge, flip back.
    rows = np.array([[2, 2, 2, 0], [4, 2, 2, 0], [2, 0, 2, 4]], dtype=np.int64)
    expected = np.array([[0, 0, 2, 4], [0, 0, 4, 4], [0, 0, 4, 4]], dtype=np.int64)
    merged, _ = _merge_rows(rows[:, ::-1])
    assert merged[:, ::-1].tolist() == expected.tolist()


# 1b. End-to-end merge patterns through step(), all four directions.
CASES = [
    ([2, 2, 2, 2], [4, 4, 0, 0]),
    ([4, 2, 2, 0], [4, 4, 0, 0]),
    ([2, 2, 4, 4], [4, 8, 0, 0]),
    ([2, 2, 2, 0], [4, 2, 0, 0]),
    ([4, 4, 4, 4], [8, 8, 0, 0]),
]


@pytest.mark.parametrize("action", [UP, RIGHT, DOWN, LEFT])
@pytest.mark.parametrize("pattern, expected", CASES)
def test_merge_patterns_end_to_end(action, pattern, expected):
    env = _single_env()
    _set(env, _place(pattern, action))
    _, _, _, _ = env.step(np.array([action]))
    new = env._boards[0]
    for (i, j), v in _cells_after(action, expected):
        assert new[i, j] == v
    # Everything else on the board: at most the one spawned tile (2 or 4).
    marked = new.copy()
    for (i, j), _ in _cells_after(action, expected):
        marked[i, j] = 0
    rest = marked[marked != 0]
    assert rest.size == 1 and int(rest[0]) in (2, 4)


# 2. One-hot invariant over a seeded random rollout.
def test_one_hot_invariant_random_rollout():
    env = Vectorized2048Env(4, seed=0)
    rng = np.random.default_rng(42)
    obs = env.reset()
    c = env.obs_shape[0]
    for _ in range(500):
        obs, _, _, _ = env.step(rng.integers(0, 4, size=4))
        assert obs.dtype == np.float32
        assert obs.shape == (4, c, B, B)
        assert (obs.sum(axis=1) == 1).all()  # exactly one hot plane per cell


# 3. Spawn distribution: fraction of 4s matches spawn_p4.
def test_spawn_distribution():
    env = Vectorized2048Env(64, seed=7)
    env.reset()
    rng = np.random.default_rng(1)
    for _ in range(40_000):
        if env.spawn_count >= 20_000:
            break
        _, _, terms, _ = env.step(rng.integers(0, 4, size=64))
        if terms.any():  # keep dead envs playing so spawns keep accumulating
            env.reset(terms)
    assert env.spawn_count >= 20_000
    frac = env.spawn4_count / env.spawn_count
    assert 0.06 <= frac <= 0.14


# 4. Terminal detection on crafted full boards.
FULL_NO_PAIR = [[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]]
FULL_WITH_PAIR = [[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 4, 4, 2]]


def test_terminal_detection():
    env = _single_env()
    # Full board without any equal adjacent pair: every move is a no-op,
    # so the board stays dead.
    _set(env, FULL_NO_PAIR)
    _, rewards, terminals, _ = env.step(np.array([UP]))
    assert terminals[0]
    assert rewards[0] == 0.0

    # Full board with an equal adjacent pair: still alive after stepping.
    _set(env, FULL_WITH_PAIR)
    _, _, terminals, _ = env.step(np.array([LEFT]))
    assert not terminals[0]


# 5. No-op move: no spawn, no reward, score unchanged, not terminal.
def test_no_op_move():
    env = _single_env()
    # Earn some score first so "unchanged" is meaningful.
    _set(env, [[2, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    _, _, _, infos = env.step(np.array([LEFT]))
    assert infos["score"][0] == 4
    # Left-packed, pair-free rows: a left move changes nothing.
    board = [[2, 4, 8, 16], [4, 2, 4, 2], [8, 16, 32, 0], [2, 4, 8, 16]]
    _set(env, board)
    before = env._boards.copy()
    _, rewards, terminals, infos = env.step(np.array([LEFT]))
    assert np.array_equal(env._boards, before)  # no spawn
    assert rewards[0] == 0.0
    assert infos["score"][0] == 4  # unchanged
    assert not terminals[0]  # has an empty cell, so not dead


# 6. Determinism: identical seeds + actions => identical trajectories.
def test_determinism():
    a = Vectorized2048Env(3, seed=123)
    b = Vectorized2048Env(3, seed=123)
    a.reset()
    b.reset()
    rng = np.random.default_rng(9)
    for _ in range(200):
        actions = rng.integers(0, 4, size=3)
        o1, r1, t1, i1 = a.step(actions)
        o2, r2, t2, i2 = b.step(actions)
        assert np.array_equal(o1, o2)
        assert np.array_equal(r1, r2)
        assert np.array_equal(t1, t2)
        assert np.array_equal(i1["score"], i2["score"])
        assert np.array_equal(i1["max_tile"], i2["max_tile"])


# 7. Score accounting: cumulative score equals the sum of merge values.
def test_score_accounting():
    env = _single_env()
    _set(env, [[2, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    _, rewards, _, infos = env.step(np.array([LEFT]))
    assert rewards[0] == pytest.approx(4.0)
    assert infos["score"][0] == 4
    assert infos["max_tile"][0] == 4

    _set(env, [[4, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    _, rewards, _, infos = env.step(np.array([LEFT]))
    assert rewards[0] == pytest.approx(8.0)
    assert infos["score"][0] == 12  # cumulative

    _set(env, [[2, 2, 2, 2], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    _, rewards, _, infos = env.step(np.array([LEFT]))
    assert rewards[0] == pytest.approx(8.0)  # two merges in one move
    assert infos["score"][0] == 20


# 8. Action mask: trial-apply legality matching step semantics.


def test_action_mask_shape_dtype():
    env = Vectorized2048Env(3, seed=1)
    mask = env.action_mask()
    assert mask.shape == (3, 4)
    assert mask.dtype == np.dtype(bool)


def test_action_mask_empty_cells_allow_some_move():
    env = _single_env()
    _set(env, [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 4]])
    mask = env.action_mask()
    # Empty cells present => at least one direction must be legal.
    assert mask[0].any()
    # Fresh opening boards always leave empty cells.
    env.reset()
    mask = env.action_mask()
    assert mask.shape == (1, 4)
    assert mask[0].any()


def test_action_mask_dead_board_all_false():
    env = _single_env()
    # Full checkerboard: no equal adjacent pair anywhere => no legal move.
    _set(env, [[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
    mask = env.action_mask()
    assert not mask[0].any()


def test_action_mask_vertical_pair_up_down_legal():
    env = _single_env()
    # Vertical 2-pair in column 0: up merges it, down slides both tiles.
    # Rows are left-packed with empty space to the right, so left is a
    # no-op (False) while right slides the tiles (True).
    _set(env, [[2, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    mask = env.action_mask()
    assert mask[0, UP]
    assert mask[0, DOWN]
    assert mask[0, RIGHT]
    assert not mask[0, LEFT]


def test_action_mask_full_columns_up_down_noop():
    env = _single_env()
    # Columns 0-1 full top-to-bottom with no equal vertical pair: up/down
    # cannot move anything. Rows carry pairs: left merges, right slides.
    _set(env, [[2, 2, 0, 0], [4, 4, 0, 0], [2, 2, 0, 0], [4, 4, 0, 0]])
    mask = env.action_mask()
    assert not mask[0, UP]
    assert not mask[0, DOWN]
    assert mask[0, LEFT]   # merges to 4 4
    assert mask[0, RIGHT]  # slides right


def test_action_mask_agrees_with_step_terminal():
    # The mask and the terminal check share the move semantics: a dead
    # board has no legal action, and stepping it changes nothing.
    env = _single_env()
    dead = [[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]]
    _set(env, dead)
    assert not env.action_mask()[0].any()
    _, rewards, terminals, _ = env.step(np.array([LEFT]))
    assert terminals[0]
    assert rewards[0] == 0.0
    assert np.array_equal(env._boards[0], np.asarray(dead))
