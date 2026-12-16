"""Export a checkpoint to a tf.js-friendly docs/weights.json (torch+numpy only).

Fold each BatchNorm2d into its preceding Conv2d (eps=1e-5):
scale = gamma / sqrt(var + eps); W' = W * scale (per out channel);
b' = (b - mu) * scale + beta; num_batches_tracked dropped. Then transpose
conv kernels NCHW -> HWC (tfjs conv2d kernel [kh, kw, in, out]) and dense
weights (out, in) -> (in, out); biases verbatim. Tensors are written as
base64 float32 little-endian.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-5
BLOCKS = ("stem", "mid", "head")
HEADS = ("policy_head", "value_head")


def _fold(sd: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """BN-fold + layout transpose. Returns {"<name>.weight"/".bias": f32}."""
    out: dict[str, np.ndarray] = {}
    for blk in BLOCKS:
        w, b = sd[f"{blk}.0.weight"], sd[f"{blk}.0.bias"]
        gamma, beta, mu, var = (sd[f"{blk}.1.{k}"] for k in
                                ("weight", "bias", "running_mean", "running_var"))
        scale = gamma / np.sqrt(var + EPS)
        out[f"{blk}.weight"] = np.ascontiguousarray(
            (w * scale[:, None, None, None]).astype(np.float32).transpose(2, 3, 1, 0)
        )
        out[f"{blk}.bias"] = ((b - mu) * scale + beta).astype(np.float32)
    for head in HEADS:
        out[f"{head}.weight"] = np.ascontiguousarray(sd[f"{head}.weight"].T.astype(np.float32))
        out[f"{head}.bias"] = sd[f"{head}.bias"].astype(np.float32)
    return out


def export(ckpt: Path, out: Path) -> dict:
    """Write weights.json from ``ckpt``; return the manifest."""
    sd = {k: v.numpy() for k, v in torch.load(ckpt, map_location="cpu", weights_only=True)["model"].items()}
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    width, activation = int(ck["width"]), ck["activation"]
    tensors = _fold(sd)
    shapes = {name: list(arr.shape) for name, arr in tensors.items()}
    manifest = {
        "width": width, "planes": 14, "board": 4, "k": 3, "pad": 1,
        "activation": activation, "flat_dim": width * 16,
        "layouts": {"conv": "HWC [kh,kw,in,out], tfjs padding 'same' == torch padding=1",
                    "dense": "[in,out], matMul(flat, W) + b"},
        "shapes": shapes,
        "flatten": "transpose NHWC->NCHW, then row-major (torch flatten order)", "dtype": "float32-little-endian",
        "notes": [
            "BatchNorm2d folded into the preceding Conv2d (eps=1e-5); num_batches_tracked dropped.",
            "Forward: stem=gelu(c+b); hidden=gelu(c(stem)+b); h=gelu(c(hidden)+b_head+stem); flat = row-major over NCHW.",
        ],
    }
    payload = {
        "manifest": manifest,
        "tensors": {name: base64.b64encode(arr.tobytes()).decode() for name, arr in tensors.items()},
    }
    out.write_text(json.dumps(payload))
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "latest.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "weights.json")
    args = ap.parse_args(argv)
    manifest = export(args.ckpt, args.out)
    n = sum(int(np.prod(s)) for s in manifest["shapes"].values())
    print(f"wrote {args.out} ({args.out.stat().st_size} B, {len(manifest['shapes'])} tensors, {n} floats)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
