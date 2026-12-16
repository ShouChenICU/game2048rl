// DOM-free game core: a Game2048 board plus human input and a greedy AI
// reply. No tf import — `model` is any { forward(obs) -> {logits, value} }
// object, so node tests can stub it and the browser passes model.js's.

import { Game2048 } from './env.js';

function maskedArgmax(logits, mask) {
  let best = -Infinity;
  let idx = -1;
  for (let i = 0; i < logits.length; i++) {
    if (mask[i] && logits[i] > best) {
      best = logits[i];
      idx = i;
    }
  }
  return idx;
}

/**
 * createGame({ game?, model, spawnFn? }) — `game` defaults to a fresh
 * Game2048(spawnFn). Returns { state, humanMove, aiMove, restart, lastEvents }.
 * state: { board, score, maxTile, terminal, mode } (board is a copy).
 * humanMove(action) -> { action, gain, terminal, moves, spawn } | null (masked-out/terminal ignored).
 * aiMove() -> same event shape — argmax over masked logits.
 * actionMask() -> live mask passthrough (test/UI seam).
 */
export function createGame({ game, model, spawnFn = null }) {
  const g = game ?? new Game2048(spawnFn);
  const state = { board: [], score: 0, maxTile: 0, terminal: false, mode: 'human' };
  let events = [];

  const sync = () => {
    state.board = g.board.slice();
    state.score = g.score;
    state.maxTile = g.maxTile;
    state.terminal = g.terminal;
  };

  // game.obs() is [plane][cell]; forward wants channels-last (1, B, B, planes).
  const channelsLast = () => {
    const planes = g.obs();
    const batch = [];
    for (let r = 0; r < 4; r++) {
      const row = [];
      for (let c = 0; c < 4; c++) {
        const cell = [];
        for (let p = 0; p < planes.length; p++) cell.push(planes[p][r * 4 + c]);
        row.push(cell);
      }
      batch.push(row);
    }
    return [batch];
  };

  function move(action, source) {
    const { gain, terminal, moves, spawn } = g.step(action);
    const event = { source, action, gain, terminal, moves, spawn };
    events = [...events, event];
    sync();
    return event;
  }

  function humanMove(action) {
    if (g.terminal || !g.actionMask()[action]) return null;
    return move(action, 'human');
  }

  function aiMove() {
    if (g.terminal) return null;
    const { logits } = model.forward(channelsLast());
    return move(maskedArgmax(logits, g.actionMask()), 'ai');
  }

  function restart() {
    g.reset();
    events = [];
    sync();
  }

  sync();
  return { state, humanMove, aiMove, restart, actionMask: () => g.actionMask(),
           get lastEvents() { return events; } };
}

/**
 * createRace({ model, spawnFn? }) — DOM-free PK orchestration over two
 * createGame instances: left = human (keyboard/d-pad), right = greedy AI.
 * start() resets both and begins; humanAction(a) drives left (returns the
 * event or null); tick() advances right once (caller's timer drives it).
 * state: { left, right,
 * phase: 'idle'|'running'|'done', winner } — the side states are the
 * createGame states (live mirrors).
 * phase flips to 'done' only when BOTH sides are terminal; winner is
 * 'left'|'right' by final score, or null = tie. race.left / race.right
 * expose each side's createGame (incl. lastEvents).
 */
export function createRace({ model, spawnFn = null }) {
  const left = createGame({ model, spawnFn });
  const right = createGame({ model, spawnFn });
  const state = { left: left.state, right: right.state, phase: 'idle', winner: null };

  const update = () => {
    if (left.state.terminal && right.state.terminal) {
      state.phase = 'done';
      state.winner = left.state.score > right.state.score ? 'left'
        : right.state.score > left.state.score ? 'right' : null; // null = tie
    }
  };

  return {
    left,
    right,
    state,
    start() {
      left.restart();
      right.restart();
      state.phase = 'running';
      state.winner = null;
    },
    humanAction(action) {
      const ev = left.humanMove(action);
      if (ev) update();
      return ev;
    },
    tick() {
      if (state.phase !== 'running') return null;
      const ev = right.aiMove();
      if (ev) update();
      return ev;
    },
  };
}