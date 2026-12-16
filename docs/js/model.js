// TF.js forward for the 2048 policy/value CNN (weights from scripts/export_tfjs.py).
// Layout: conv kernels HWC [kh,kw,in,out] (tfjs channels-last, padding 'same');
// dense [in,out]; BatchNorm already folded into the convs.
//
// Masking choice: models.py's contract is that the CALLER masks (forward returns
// raw logits), so forward() below stays raw and argmaxMasked() is the UI helper
// doing the -inf fill + argmax.
import * as tf from '../vendor/tf.fesm.min.js';

const gelu = (x) => x.mul(0.5).mul(tf.scalar(1).add(x.mul(Math.SQRT1_2).erf())); // exact, tf.gelu absent

function decodeTensor(b64, shape) {
  const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  return tf.tensor(new Float32Array(bytes.buffer), shape);
}

/** Build tf tensors from a parsed weights.json ({manifest, tensors}). */
export function decodeWeights({ manifest, tensors }) {
  const model = { manifest, tensors: {} };
  for (const [name, b64] of Object.entries(tensors)) {
    model.tensors[name] = decodeTensor(b64, manifest.shapes[name]);
  }
  return model;
}

export async function loadModel(url) {
  return decodeWeights(await (await fetch(url)).json());
}

/**
 * Raw forward. obs: nested (1, board, board, planes) channels-last (or a tf.Tensor).
 * Returns { logits: number[4], value: number } — unmasked; caller masks/softmaxes.
 */
export function forward(model, obs) {
  const t = model.tensors;
  const m = model.manifest;
  return tf.tidy(() => {
    const x = Array.isArray(obs) ? tf.tensor4d(obs, [1, m.board, m.board, m.planes]) : obs;
    const conv = (inp, w, b) => tf.add(tf.conv2d(inp, w, 1, 'same'), b);
    const stem = gelu(conv(x, t['stem.weight'], t['stem.bias']));
    const hidden = gelu(conv(stem, t['mid.weight'], t['mid.bias']));
    const h = gelu(tf.add(conv(hidden, t['head.weight'], t['head.bias']), stem)); // residual skip
    const flat = tf.reshape(tf.transpose(h, [0, 3, 1, 2]), [1, m.flat_dim]); // torch flattens NCHW
    const logits = tf.add(tf.matMul(flat, t['policy_head.weight']), t['policy_head.bias']);
    const value = tf.add(tf.matMul(flat, t['value_head.weight']), t['value_head.bias']);
    return { logits: Array.from(logits.dataSync()), value: value.dataSync()[0] };
  });
}

/** Masked argmax over raw logits (mask: 4 bools, >=1 True). */
export function argmaxMasked(logits, mask) {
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
