// Node parity check for docs/js/model.js vs torch fixtures (tests/js/expected.json,
// written by tests/test_export_tfjs.py). Uses the real model.js code path: decode,
// tf.js conv2d/matMul forward, masked argmax. Exits nonzero on any mismatch.
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
// tfjs fesm build picks the Node platform outside a browser and calls require()
// at init; shim it before model.js pulls the bundle in.
globalThis.require ??= createRequire(import.meta.url);
const { decodeWeights, forward, argmaxMasked } =
  await import('../../docs/js/model.js');
const json = JSON.parse(readFileSync(new URL('../../docs/weights.json', import.meta.url), 'utf8'));
const expected = JSON.parse(readFileSync(new URL('./expected.json', import.meta.url), 'utf8'));
const model = decodeWeights(json);

const TOL = 1e-4;
let fails = 0;
const report = (fx, msg) => { console.error(`${fx.name}: ${msg}`); fails++; };

for (const fx of expected.fixtures) {
  const { logits, value } = forward(model, fx.obs);
  if (logits.length !== 4) report(fx, `logits length ${logits.length}`);
  for (let i = 0; i < 4; i++) {
    if (!(Math.abs(logits[i] - fx.logits[i]) <= TOL)) report(fx, `logits[${i}] ${logits[i]} != ${fx.logits[i]}`);
  }
  if (!(Math.abs(value - fx.value) <= TOL)) report(fx, `value ${value} != ${fx.value}`);
  const got = argmaxMasked(logits, fx.mask);
  if (got !== fx.argmax) report(fx, `argmaxMasked ${got} != ${fx.argmax}`);
}

if (fails) {
  console.error(`${fails} mismatch(es) over ${expected.fixtures.length} fixture(s)`);
  process.exit(1);
}
console.log(`parity ok: ${expected.fixtures.length} fixtures, tol ${TOL}`);
