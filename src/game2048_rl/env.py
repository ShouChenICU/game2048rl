"""Vectorized 2048 environment (numpy only).

Action encoding: ``0=up, 1=right, 2=down, 3=left``.

Observation encoding: one-hot planes over the value set
``[0 (empty), 2, 4, 8, ..., 8192]`` -> 14 float32 planes per env. Values
above 8192 saturate onto the 8192 plane, so exactly one plane is hot per
cell at all times.
"""

from __future__ import annotations

import numpy as np

# One-hot value planes: 0 (empty) plus powers of two up to 8192.
_VALUES: tuple[int, ...] = (
    0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
)
_MAX_VALUE = _VALUES[-1]


def _merge_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Left-slide + merge each row of ``rows`` (shape ``(N, B)``).

    Non-zero tiles first slide to the left; equal adjacent pairs then merge
    once (a tile produced by a merge never merges again in the same move).
    Returns ``(merged, gain)``: ``merged`` has the same shape as ``rows``
    (merged tiles packed left), ``gain[n]`` is the value created by merges
    in row ``n`` (``0`` when nothing merged).
    """
    n, b = rows.shape
    # Stable sort of "is empty" pushes non-zero tiles to the front while
    # preserving their left-to-right order.
    order = np.argsort(rows == 0, axis=1, kind="stable")
    tiles = np.take_along_axis(rows, order, axis=1)

    out = np.zeros_like(tiles)
    gain = np.zeros(n, dtype=tiles.dtype)
    w = np.zeros(n, dtype=np.int64)      # next write column, per row
    merge_ok = np.zeros(n, dtype=bool)   # last written cell may still merge
    row_idx = np.arange(n)
    for src in range(b):  # loop is over columns, never over envs
        v = tiles[:, src]
        nz = v != 0
        if not nz.any():
            continue
        # Mergeable tile is the one just written, i.e. at column w - 1.
        pending = np.take_along_axis(out, np.clip(w - 1, 0, b - 1)[:, None], 1)[:, 0]
        do_merge = nz & merge_ok & (pending == v)
        # A merge collapses two source tiles into the previous cell (w - 1)
        # and leaves the cursor untouched; a fresh tile is written at the
        # cursor (w) and advances it.
        wcol = np.where(do_merge, w - 1, w)
        vals = np.where(do_merge, v * 2, v)
        out[row_idx[nz], wcol[nz]] = vals[nz]
        gain += np.where(do_merge, v * 2, 0)
        w = w + ~do_merge
        # A freshly written tile may merge next; a merged one may not.
        merge_ok = nz & ~do_merge
    return out, gain


class Vectorized2048Env:
    """Vectorized 2048 (standard rules), advanced with numpy array ops.

    Actions: ``0=up, 1=right, 2=down, 3=left``. One action per sub-env per
    :meth:`step`; every sub-env advances each call.

    Rules: slide + merge along the action direction, each tile merging at
    most once per move. A tile spawns ONLY when the move changed the board,
    on one uniformly random empty cell, value ``2`` with probability
    ``1 - spawn_p4`` and ``4`` otherwise. Reward of a step is the total value
    created by merges; the score accumulates rewards. An env is terminal
    when the board is full and no equal adjacent pair exists in any row or
    column (order per step: move -> spawn -> terminal check). Terminated
    envs are NOT auto-reset; the caller decides when to reset them.

    Observations: ``(n_envs, C, board_size, board_size)`` float32 one-hot
    planes over ``[0, 2, 4, ..., 8192]`` (``C = 14``); tiles above 8192
    saturate onto the top plane.

    Determinism contract: the same ``(n_envs, seed, board_size, spawn_p4)``
    plus the same action sequence yields identical trajectories. All spawns
    draw from a single :class:`numpy.random.Generator` seeded from ``seed``,
    so different ``n_envs`` consume the RNG stream differently and are NOT
    comparable across each other.
    """

    def __init__(
        self,
        n_envs: int,
        seed: int | None = None,
        board_size: int = 4,
        spawn_p4: float = 0.1,
    ) -> None:
        self.n_envs = int(n_envs)
        self.board_size = int(board_size)
        self.spawn_p4 = float(spawn_p4)
        self._rng = np.random.default_rng(seed)
        self._boards = np.zeros((self.n_envs, self.board_size, self.board_size), dtype=np.int64)
        self._scores = np.zeros(self.n_envs, dtype=np.int64)
        # Diagnostic spawn counters (diagnostics only, reset on full reset).
        self._spawn_count = 0
        self._spawn4_count = 0

    # -- public API --------------------------------------------------------

    @property
    def action_dim(self) -> int:
        """Number of discrete actions (0=up, 1=right, 2=down, 3=left)."""
        return 4

    @property
    def obs_shape(self) -> tuple[int, int, int]:
        """Per-env observation shape ``(C, board_size, board_size)``."""
        return (len(_VALUES), self.board_size, self.board_size)

    @property
    def spawn_count(self) -> int:
        """Total tiles spawned since the last full reset (diagnostic)."""
        return self._spawn_count

    @property
    def spawn4_count(self) -> int:
        """Total 4-valued tiles spawned since the last full reset (diagnostic)."""
        return self._spawn4_count

    def action_mask(self) -> np.ndarray:
        """Per-sub-env legality mask ``(n_envs, action_dim)`` bool.

        ``mask[n, a]`` is True when applying action ``a`` to sub-env ``n``'s
        current board changes it (any slide or merge). Computed by
        trial-applying each direction through the same internal transform
        :meth:`step` uses (:meth:`_apply_action`), so mask and move
        semantics cannot drift apart.
        """
        mask = np.zeros((self.n_envs, self.action_dim), dtype=bool)
        for action in range(self.action_dim):
            res, _ = self._apply_action(self._boards, action)
            mask[:, action] = (res != self._boards).any(axis=(1, 2))
        return mask

    def set_boards(self, boards: np.ndarray) -> None:
        """Test/debug seam: overwrite board contents without touching scores or RNG.

        ``boards`` must have shape ``(n_envs, board_size, board_size)`` and
        contain tile values from ``_VALUES``.
        """
        boards = np.asarray(boards, dtype=np.int64)
        if boards.shape != self._boards.shape:
            raise ValueError(f"expected boards {self._boards.shape}, got {boards.shape}")
        self._boards[...] = boards

    def reset(self, done: np.ndarray | None = None) -> np.ndarray:
        """Reset and return observations of shape ``(n_envs, C, B, B)``.

        With ``done=None`` every sub-env starts a fresh game (two random
        starting tiles, score cleared). With a boolean mask, only flagged
        sub-envs are restarted; the others keep their boards and scores.
        """
        if done is None:
            mask = np.ones(self.n_envs, dtype=bool)
            self._scores[:] = 0
            self._spawn_count = 0
            self._spawn4_count = 0
        else:
            mask = np.asarray(done, dtype=bool)
            self._scores[mask] = 0
        rows = np.flatnonzero(mask)
        self._boards[rows] = 0
        # Standard 2048 opening: two tiles on random empty cells.
        for _ in range(2):
            if rows.size:
                self._spawn_tiles(rows)
        return self._encode(self._boards)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """Apply one action per sub-env; return ``(obs, rewards, terminals, infos)``.

        ``actions``: int array of shape ``(n_envs,)`` with values 0..3
        (0=up, 1=right, 2=down, 3=left). ``rewards`` is float32
        ``(n_envs,)``, ``terminals`` bool ``(n_envs,)``; ``infos["score"]``
        and ``infos["max_tile"]`` are int64 ``(n_envs,)``.
        """
        actions = np.asarray(actions)
        boards = self._boards
        b = self.board_size
        new = np.empty_like(boards)
        gains = np.zeros(self.n_envs, dtype=np.int64)

        for action in range(self.action_dim):
            rows = np.flatnonzero(actions == action)
            if rows.size == 0:
                continue
            res, gain = self._apply_action(boards[rows], action)
            new[rows] = res
            gains[rows] = gain

        moved = (new != boards).any(axis=(1, 2))
        self._boards = new
        if moved.any():
            self._spawn_tiles(np.flatnonzero(moved))
        final = self._boards

        # Terminal: full board AND no equal adjacent pair anywhere.
        full = (final != 0).all(axis=(1, 2))
        h_pairs = (final[:, :, :-1] == final[:, :, 1:]).any(axis=(1, 2))
        v_pairs = (final[:, :-1, :] == final[:, 1:, :]).any(axis=(1, 2))
        terminals = full & ~h_pairs & ~v_pairs

        self._scores += gains
        rewards = gains.astype(np.float32)
        infos = {"score": self._scores.copy(), "max_tile": final.max(axis=(1, 2))}
        return self._encode(final), rewards, terminals, infos

    # -- internals ---------------------------------------------------------

    def _apply_action(
        self, boards: np.ndarray, action: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Slide+merge ``boards`` ``(N, B, B)`` in one direction; no spawn.

        Returns ``(moved_boards, gains)`` with ``gains`` int64 ``(N,)``, the
        total merge value per board. Shared by :meth:`step` and
        :meth:`action_mask` so both see identical move semantics.
        """
        b = self.board_size
        n = boards.shape[0]
        # Re-orient each board so its move becomes a left-merge along
        # axis 2, merge, then undo the orientation.
        if action == 0:  # up: lines are columns, top-first
            lines = boards.transpose(0, 2, 1)
        elif action == 1:  # right: rows reversed
            lines = boards[:, :, ::-1]
        elif action == 2:  # down: rows reversed, then columns as lines
            lines = boards[:, ::-1, :].transpose(0, 2, 1)
        else:  # left
            lines = boards
        merged, gain = _merge_rows(lines.reshape(n * b, b))
        merged4 = merged.reshape(n, b, b)
        if action == 0:
            res = merged4.transpose(0, 2, 1)
        elif action == 1:
            res = merged4[:, :, ::-1]
        elif action == 2:
            res = merged4.transpose(0, 2, 1)[:, ::-1, :]
        else:
            res = merged4
        return res, gain.reshape(n, b).sum(axis=1)

    def _spawn_tiles(self, rows: np.ndarray) -> None:
        """Spawn one tile per env listed in ``rows`` (all must have an empty cell)."""
        b = self.board_size
        empt = self._boards[rows] == 0
        n_empty = empt.sum(axis=(1, 2))
        # Cumulative count of empty cells per (flat) position picks the
        # k-th empty cell uniformly by inverting the CDF.
        cum = np.cumsum(empt.reshape(empt.shape[0], -1), axis=1)
        u = self._rng.random(rows.size)
        k = np.minimum((u * n_empty).astype(np.int64), n_empty - 1)
        pos = (cum > k[:, None]).argmax(axis=1)
        vals = np.where(self._rng.random(rows.size) < self.spawn_p4, 4, 2)
        r = np.arange(rows.size)
        self._boards[rows, pos // b, pos % b] = vals
        self._spawn_count += int(rows.size)
        self._spawn4_count += int(np.count_nonzero(vals == 4))

    def _encode(self, boards: np.ndarray) -> np.ndarray:
        """One-hot value planes; tiles above ``_MAX_VALUE`` saturate onto the top plane."""
        clipped = np.minimum(boards, _MAX_VALUE)
        return (clipped[:, None] == np.asarray(_VALUES)[:, None, None]).astype(np.float32)
