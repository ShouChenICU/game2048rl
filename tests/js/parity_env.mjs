// Parity test: replay fixtures/trace.json against docs/js/env.js.
// Injects recorded spawns cell-by-cell (u = (k+0.5)/n_empty, v picks 4/2),
// asserts per step: board equality incl. spawn cell+value, gain, score,
// terminal, mask. Exits nonzero with a diff on the first mismatch.

import { readFileSync } from "node:fs";
import { Game2048 } from "../../docs/js/env.js";

const trace = JSON.parse(
  readFileSync(new URL("../../fixtures/trace.json", import.meta.url), "utf8")
);
const flat = (b) => b.flat();
const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

function check(ok, where, field, expected, got) {
  if (ok) return;
  console.error(
    `MISMATCH ${where} ${field}\n  expected ${JSON.stringify(expected)}\n  got      ${JSON.stringify(got)}`
  );
  process.exit(1);
}

// (u, v) draws reproducing each recorded spawn, in env.py draw order.
function spawnDraws(entry) {
  if (entry.type === "reset") {
    return entry.board.flat().flatMap((v, cell) =>
      v !== 0 ? [[(cell + 0.5) / 16, v === 4 ? 0 : 0.5]] : []
    );
  }
  if (entry.spawn_cell == null) return [];
  const cells = entry.board_after.flat();
  const empties = cells.flatMap((v, i) => (v === 0 || i === entry.spawn_cell ? [i] : []));
  const k = empties.indexOf(entry.spawn_cell);
  return [[(k + 0.5) / empties.length, entry.spawn_value === 4 ? 0 : 0.5]];
}

const queue = trace.steps.flatMap(spawnDraws);
const game = new Game2048(() => queue.shift());

trace.steps.forEach((entry, idx) => {
  const where = `entry ${idx}`;
  if (entry.type === "reset") {
    game.reset();
    check(eq(flat(game.board), flat(entry.board)), where, "reset board", entry.board, flat(game.board));
  } else {
    game.setBoard(flat(entry.board_before));
    const mask = game.actionMask();
    check(mask.join() === entry.mask.join(), where, "mask", entry.mask, mask);
    const r = game.step(entry.action);
    check(eq(flat(game.board), flat(entry.board_after)), where, "board_after", entry.board_after, flat(game.board));
    check(r.gain === entry.gain, where, "gain", entry.gain, r.gain);
    check(game.score === entry.score_after, where, "score", entry.score_after, game.score);
    check(r.terminal === entry.terminal, where, "terminal", entry.terminal, r.terminal);
    if (entry.spawn_cell != null) {
      check(game.board[entry.spawn_cell] === entry.spawn_value, where, "spawn", entry.spawn_value, game.board[entry.spawn_cell]);
    }
  }
});

// obs sanity: exactly one hot plane per cell; >8192 saturates onto plane 13.
const obs = game.obs();
for (let cell = 0; cell < 16; cell++) {
  const hot = obs.reduce((s, plane) => s + plane[cell], 0);
  check(hot === 1, "final", `hot planes cell ${cell}`, 1, hot);
}
const lastBoard = flat(trace.steps.at(-1).board_after);
lastBoard.forEach((v, cell) => {
  if (v > 8192) check(obs[13][cell] === 1, "final", `saturation cell ${cell}`, 1, obs[13][cell]);
});

check(queue.length === 0, "final", "unconsumed spawns", 0, queue.length);
console.log(`OK: ${trace.steps.length} trace entries replayed, obs one-hot + saturation verified`);
