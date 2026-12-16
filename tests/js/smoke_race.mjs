// Node smoke test for docs/js/game.js createRace: stub model, 200 races to
// completion plus unit-style checks. Asserts start() resets both, tick()
// advances right only, humanAction drives left (masked-out/terminal ignored),
// phase flips to 'done' only when BOTH terminal, winner = higher score
// (null = tie, per the rule documented in game.js), every step legal per
// mask, scores == accumulated gains. Exit nonzero on failure.
import { createRace } from '../../docs/js/game.js';

let failures = 0;
const assert = (cond, msg) => { if (!cond) { console.error('FAIL:', msg); failures++; } };

const mulberry32 = (seed) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = seed;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

const fixedStub = () => ({ forward: () => ({ logits: [1, 0, 0, 0], value: 0 }) });
const randomStub = (seed) => {
  const rnd = mulberry32(seed);
  return { forward: () => ({ logits: [rnd(), rnd(), rnd(), rnd()], value: 0 }) };
};

const legalPick = (mask, rnd) => {
  const legal = [0, 1, 2, 3].filter((a) => mask[a]);
  return legal.length ? legal[Math.floor(rnd() * legal.length)] : null;
};

function unitChecks() {
  const race = createRace({ model: randomStub(7) });
  const rnd = mulberry32(1);
  race.start();
  for (let i = 0; i < 30 && race.state.phase === 'running'; i++) race.tick();
  race.start(); // restart mid-flight resets both
  assert(race.state.phase === 'running', 'start: phase running');
  assert(race.state.left.score === 0 && race.state.right.score === 0, 'start: scores reset');
  assert(race.state.left.board.filter((v) => v > 0).length === 2
    && race.state.right.board.filter((v) => v > 0).length === 2, 'start: fresh 2-tile boards');
  assert(race.left.lastEvents.length === 0 && race.right.lastEvents.length === 0,
    'start: events reset');

  // tick() advances right only.
  const leftBefore = race.state.left.board.join(',');
  const ev = race.tick();
  assert(ev !== null && race.right.lastEvents.length === 1, 'tick: right advanced');
  assert(race.state.left.board.join(',') === leftBefore, 'tick: left untouched');

  // humanAction: legal moves land and change the board; masked-out ignored.
  // Advance until a direction is blocked, then check all four.
  let guard = 0;
  while (race.left.actionMask().every(Boolean) && guard++ < 200) {
    race.humanAction(legalPick(race.left.actionMask(), rnd));
  }
  assert(!race.left.actionMask().every(Boolean), 'unit: never reached a blocked board');
  // (A blocked direction may re-open after a legal move, so the per-action
  // checks below verify mask semantics directly; no sawMaskedOut flag.)
  for (let a = 0; a < 4; a++) {
    const mask = race.left.actionMask();
    const before = race.state.left.board.join(',');
    const out = race.humanAction(a);
    const changed = race.state.left.board.join(',') !== before;
    assert(changed === mask[a] && (out !== null) === mask[a],
      `humanAction: action ${a} legality mismatch`);
  }
}

function raceGame(makeModel, rnd, label) {
  const race = createRace({ model: makeModel() });
  race.start();
  let leftGains = 0;
  let rightGains = 0;
  let steps = 0;
  while (race.state.phase !== 'done') {
    assert(++steps <= 40000, `${label}: exceeded step cap`);
    if (steps > 40000) return;
    const { left, right } = race.state;
    if (!left.terminal) {
      const mask = race.left.actionMask();
      const a = legalPick(mask, rnd);
      assert(a !== null, `${label}: no legal human action mid-game`);
      const before = left.board.join(',');
      const ev = race.humanAction(a);
      assert(ev !== null && ev.action === a, `${label}: legal human move rejected`);
      assert(race.state.left.board.join(',') !== before, `${label}: human move no-op`);
      leftGains += ev.gain;
    }
    if (race.state.phase === 'running' && !right.terminal) {
      const mask = race.right.actionMask();
      const ev = race.tick();
      assert(ev !== null && mask[ev.action], `${label}: tick action illegal/null`);
      if (ev) rightGains += ev.gain;
    }
    // phase flips to done only when BOTH terminal
    const both = race.state.left.terminal && race.state.right.terminal;
    assert(race.state.phase === (both ? 'done' : 'running'), `${label}: phase invariant`);
  }
  const L = race.state.left;
  const R = race.state.right;
  assert(L.terminal && R.terminal, `${label}: done without both terminal`);
  const expected = L.score > R.score ? 'left' : R.score > L.score ? 'right' : null;
  assert(race.state.winner === expected, `${label}: winner rule (tie=null)`);
  const lSum = race.left.lastEvents.reduce((s, e) => s + e.gain, 0);
  const rSum = race.right.lastEvents.reduce((s, e) => s + e.gain, 0);
  assert(L.score === lSum && lSum === leftGains, `${label}: left gains mismatch`);
  assert(R.score === rSum && rSum === rightGains, `${label}: right gains mismatch`);
  // Left frozen once its own terminal: further humanAction ignored.
  const frozen = L.board.join(',');
  race.humanAction(0);
  assert(race.state.left.board.join(',') === frozen, `${label}: left not frozen`);
}

try {
  unitChecks();
  for (let i = 0; i < 200; i++) {
    const makeModel = i % 2 ? fixedStub : () => randomStub(2000 + i);
    raceGame(makeModel, mulberry32(500 + i), `race#${i}`);
  }
} catch (err) {
  console.error('FAIL: exception', err);
  failures++;
}

if (failures) { console.error(`${failures} failure(s)`); process.exit(1); }
console.log('OK: 200 races to completion, all assertions passed');