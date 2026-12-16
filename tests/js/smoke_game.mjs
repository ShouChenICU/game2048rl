// Node smoke test for docs/js/game.js: real Game2048 + stub models,
// 200 greedy (fixed logits) and 200 self-play (pseudo-random logits) games
// to terminal. Asserts legality per mask, terminal = full + pairless board,
// score == accumulated gains. Exit nonzero on failure.
import { Game2048 } from '../../docs/js/env.js';
import { createGame, createRace } from '../../docs/js/game.js';

let failures = 0;
const assert = (cond, msg) => { if (!cond) { console.error('FAIL:', msg); failures++; } };

// Full board with no equal adjacent pair (env.js keeps isTerminal private).
const terminalBoard = (b) =>
  b.every((v) => v > 0) &&
  b.every((v, i) => (i % 4 === 3) || v !== b[i + 1]) &&
  b.every((v, i) => i + 4 >= 16 || v !== b[i + 4]);

const mulberry32 = (seed) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = seed;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

function playGame(makeModel, label) {
  const game = new Game2048();
  game.reset();
  const ctrl = createGame({ game, model: makeModel() });
  let steps = 0;
  let accumulated = 0;
  while (!ctrl.state.terminal) {
    assert(++steps <= 20000, `${label}: exceeded step cap (stalled?)`);
    if (steps > 20000) return;
    const mask = game.actionMask();
    const ev = ctrl.aiMove();
    assert(ev !== null, `${label}: aiMove returned null mid-game`);
    if (!ev) return;
    assert(mask[ev.action] === true, `${label}: action ${ev.action} masked out`);
    accumulated += ev.gain;
  }
  assert(terminalBoard(game.board), `${label}: terminal board not full+pairless`);
  assert(game.score === accumulated, `${label}: score ${game.score} != gains ${accumulated}`);
  assert(ctrl.state.score === game.score && ctrl.state.maxTile === game.maxTile,
    `${label}: state mirror drifted`);
  const gains = ctrl.lastEvents.reduce((s, e) => s + e.gain, 0);
  assert(gains === game.score, `${label}: lastEvents gains != score`);
}

const fixedStub = () => ({ forward: () => ({ logits: [1, 0, 0, 0], value: 0 }) });
const randomStub = (seed) => {
  const rnd = mulberry32(seed);
  return { forward: () => ({ logits: [rnd(), rnd(), rnd(), rnd()], value: 0 }) };
};

// Obs contract: model.forward must receive channels-last (1,4,4,14) with
// finite values; obs[0][r][c][p] mirrors Game2048 obs plane p at cell r*4+c.
const wellFormed = (obs) => Array.isArray(obs) && obs.length === 1 &&
  obs[0].length === 4 &&
  obs[0].every((row) => Array.isArray(row) && row.length === 4 &&
    row.every((cell) => Array.isArray(cell) && cell.length === 14 &&
      cell.every((v) => typeof v === 'number' && Number.isFinite(v))));

function checkCreateGameObs() {
  const game = new Game2048();
  game.reset();
  game.setBoard([2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 4, 2, 0]);
  let captured = null;
  let planesAtCall = null;
  const model = { forward: (obs) => {
    captured = obs;
    planesAtCall = game.obs(); // obs must reflect the board BEFORE the move
    return { logits: [1, 0, 0, 0], value: 0 };
  } };
  const ctrl = createGame({ game, model });
  ctrl.aiMove();
  assert(captured !== null, 'createGame: forward never called');
  assert(wellFormed(captured), 'createGame: obs not (1,4,4,14) finite');
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) for (let p = 0; p < 14; p++) {
    assert(captured[0][r][c][p] === planesAtCall[p][r * 4 + c],
      `createGame: obs[0][${r}][${c}][${p}] != plane ${p} at cell ${r * 4 + c}`);
  }
}

function checkRaceObs() {
  let captured = null;
  let boardAtCall = null;
  let race;
  const model = { forward: (obs) => {
    captured = obs;
    boardAtCall = race.state.right.board.slice();
    return { logits: [1, 0, 0, 0], value: 0 };
  } };
  race = createRace({ model });
  race.start();
  race.tick();
  assert(captured !== null, 'createRace: forward never called');
  assert(wellFormed(captured), 'createRace: obs not (1,4,4,14) finite');
  // one-hot per cell, hot plane = saturation index of the pre-move tile
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
    let sum = 0;
    let hot = -1;
    for (let p = 0; p < 14; p++) {
      sum += captured[0][r][c][p];
      if (captured[0][r][c][p] === 1) hot = p;
    }
    const expect = Math.min(Math.round(boardAtCall[r * 4 + c] / 2), 13);
    assert(sum === 1 && hot === expect,
      `createRace: cell (${r},${c}) not one-hot of tile ${boardAtCall[r * 4 + c]}`);
  }
}

// env.js step provenance: {from,to} per displaced tile; merges collapse two
// froms onto one to; spawn cell reported; every post tile explained.
function checkMovesProvenance() {
  const run = (board, action) => {
    const game = new Game2048(() => [0.5, 0.5]);
    game.setBoard(board);
    const r = game.step(action);
    return { r, post: game.board.slice() };
  };
  const slide = run([0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 3);
  assert(slide.r.moves.length === 1 && slide.r.moves[0].from === 3 && slide.r.moves[0].to === 0,
    `moves: simple slide wrong: ${JSON.stringify(slide.r.moves)}`);
  const merge = run([2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 3);
  assert(merge.r.moves.length === 1 && merge.r.moves[0].from === 1 && merge.r.moves[0].to === 0,
    `moves: merge provenance wrong: ${JSON.stringify(merge.r.moves)}`);
  assert(merge.r.gain === 4 && merge.post[0] === 4, 'moves: merge gain/value wrong');
  const gap = run([2, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 3);
  assert(gap.r.moves.length === 1 && gap.r.moves[0].from === 2 && gap.r.moves[0].to === 0,
    `moves: gapped merge wrong: ${JSON.stringify(gap.r.moves)}`);
  for (const { r, post } of [slide, merge, gap]) {
    const explained = new Set(r.moves.map((m) => m.to));
    explained.add(r.spawn);
    post.forEach((v, i) => { if (v !== 0) assert(explained.has(i), `moves: post cell ${i} unexplained`); });
  }
}

try {
  for (let i = 0; i < 200; i++) playGame(fixedStub, `fixed#${i}`);
  for (let i = 0; i < 200; i++) playGame(() => randomStub(1000 + i), `random#${i}`);
  checkCreateGameObs();
  checkRaceObs();
  checkMovesProvenance();
} catch (err) {
  console.error('FAIL: exception', err);
  failures++;
}

if (failures) { console.error(`${failures} failure(s)`); process.exit(1); }
console.log('OK: 400 games to terminal, all assertions passed');