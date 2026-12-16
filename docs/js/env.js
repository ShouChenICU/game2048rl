// Single-env 2048, mirroring src/game2048_rl/env.py semantics.
//
// Board: flat length-16 array of tile values, row-major.
// Actions: 0=up, 1=right, 2=down, 3=left.
// obs(): 14 planes over VALUES = [0, 2, ..., 8192]; obs[plane][cell],
// one-hot per cell (exactly one plane hot), tiles > 8192 saturate onto
// the top plane (index 13). Cells are row-major flat indices.
//
// Spawn source: `spawnFn` is any function () -> [u, v] of uniforms in
// [0, 1); u selects the k-th empty cell (k = floor(u * n_empty), row
// major), v decides the value (v < 0.1 -> 4 else 2), matching env.py's
// single-RNG draw order. Injectable via constructor for deterministic
// tests; defaults to Math.random.

const VALUES = [0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192];
const MAX_VALUE = VALUES[VALUES.length - 1];
const P4 = 0.1;

// Left-slide + merge one line of 4 values; merged tiles pack left and
// never re-merge in the same move. Returns { out, gain, moves }, moves =
// { from, to } flat cell indices of every tile that changed position or
// merged (a merge collapses two froms onto one to).
function mergeRow(vals, line) {
  const out = [0, 0, 0, 0];
  const moves = [];
  let gain = 0;
  let w = 0; // next write slot
  let ok = false; // last written tile may still merge
  let lastJ = -1; // source index feeding out[w - 1]
  for (let j = 0; j < vals.length; j++) {
    const v = vals[j];
    if (v === 0) continue;
    if (ok && out[w - 1] === v) {
      out[w - 1] = v * 2;
      gain += v * 2;
      ok = false; // a merged tile may not merge again
      if (line[lastJ] !== line[w - 1]) moves.push({ from: line[lastJ], to: line[w - 1] });
      moves.push({ from: line[j], to: line[w - 1] });
    } else {
      out[w] = v;
      if (line[j] !== line[w]) moves.push({ from: line[j], to: line[w] });
      w += 1;
      ok = true;
      lastJ = j;
    }
  }
  return { out, gain, moves };
}

// Flat indices of the four lines for an action, in merge order. Same
// orientation table as env.py _apply_action.
function lineCoords(action) {
  const lines = [];
  for (let j = 0; j < 4; j++) {
    const line = [];
    for (let i = 0; i < 4; i++) {
      if (action === 0) line.push(i * 4 + j); // up: column j, top-first
      else if (action === 1) line.push(j * 4 + (3 - i)); // right: row j reversed
      else if (action === 2) line.push((3 - i) * 4 + j); // down: column j bottom-first
      else line.push(j * 4 + i); // left: row j
    }
    lines.push(line);
  }
  return lines;
}

// Slide + merge without spawn; shared by step() and actionMask().
function applyAction(board, action) {
  const out = board.slice();
  let gain = 0;
  const moves = [];
  for (const line of lineCoords(action)) {
    const m = mergeRow(line.map((i) => board[i]), line);
    gain += m.gain;
    moves.push(...m.moves);
    line.forEach((idx, k) => { out[idx] = m.out[k]; });
  }
  return { board: out, gain, moves };
}

const moved = (a, b) => a.some((x, i) => x !== b[i]);

// Full board AND no equal adjacent pair horizontally/vertically.
function isTerminal(b) {
  for (let i = 0; i < 16; i++) if (b[i] === 0) return false;
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      if (c < 3 && b[r * 4 + c] === b[r * 4 + c + 1]) return false;
      if (r < 3 && b[r * 4 + c] === b[(r + 1) * 4 + c]) return false;
    }
  }
  return true;
}

export class Game2048 {
  // spawn: optional () -> [u, v] spawn-source draw (see header).
  constructor(spawn = null) {
    this.spawnFn = spawn ?? (() => [Math.random(), Math.random()]);
    this.board = new Array(16).fill(0);
    this._score = 0;
    this._terminal = false;
  }

  get score() { return this._score; }
  get maxTile() { return Math.max(...this.board); }
  get terminal() { return this._terminal; }

  reset() {
    this.board.fill(0);
    this._score = 0;
    this._terminal = false;
    this._spawn();
    this._spawn();
  }

  setBoard(values) {
    // Flat 16-length board; scores and RNG untouched.
    this.board = values.slice();
  }

  step(action) {
    const { board, gain, moves } = applyAction(this.board, action);
    const didMove = moved(board, this.board);
    this.board = board;
    const spawn = didMove ? this._spawn() : null; // spawn only when the board changed
    this._terminal = isTerminal(this.board);
    this._score += gain;
    return { gain, terminal: this._terminal, moves, spawn };
  }

  actionMask() {
    return [0, 1, 2, 3].map((a) => moved(applyAction(this.board, a).board, this.board));
  }

  obs() {
    return VALUES.map((val) => this.board.map((c) => (Math.min(c, MAX_VALUE) === val ? 1 : 0)));
  }

  _spawn() {
    const empties = [];
    for (let i = 0; i < 16; i++) if (this.board[i] === 0) empties.push(i);
    const [u, v] = this.spawnFn();
    const k = Math.min(Math.floor(u * empties.length), empties.length - 1);
    this.board[empties[k]] = v < P4 ? 4 : 2;
    return empties[k];
  }
}
