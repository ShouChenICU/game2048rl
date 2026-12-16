"""TF.js export parity: BN-folded replay vs the original forward, plus node parity.

Node parity: node IS on PATH here, so the pytest file subprocess-runs
tests/js/parity_model.mjs (skipped only if node disappears).
"""

import base64
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from game2048_rl.env import Vectorized2048Env
from game2048_rl.models import PolicyValueCNN

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints" / "latest.pt"
WEIGHTS = ROOT / "docs" / "weights.json"
TOL = 1e-4

_spec = importlib.util.spec_from_file_location("export_tfjs", ROOT / "scripts" / "export_tfjs.py")
export_tfjs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export_tfjs)


def _state_dict() -> dict[str, torch.Tensor]:
    return torch.load(CKPT, map_location="cpu", weights_only=False)["model"]


def _boards() -> np.ndarray:
    """Six (4,4) boards: empty, 16384 saturation, full board with a single
    merge pair, and three random sparse draws (each with >=1 legal move)."""
    rng = np.random.default_rng(0)
    out = [
        np.zeros((4, 4), int),  # empty board
        np.array([[16384, 2048, 4, 0], [8, 2, 0, 0], [0, 0, 0, 0], [2, 0, 0, 0]], int),
        np.array([[2, 4, 8, 16], [32, 64, 128, 256], [512, 1024, 2048, 4096],
                  [8192, 4096, 2048, 2048]], int),
    ]
    vals = [0, 0, 2, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    while len(out) < 6:  # random boards, retried until a move exists
        board = rng.choice(vals, size=(4, 4))
        env = Vectorized2048Env(1)
        env.set_boards(board[None])
        if env.action_mask().any():
            out.append(board.astype(int))
    return np.stack(out)


def _fold(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Same fold as the exporter, kept in torch NCHW (conv) / (in,out) (dense)."""
    out = {}
    for blk in ("stem", "mid", "head"):
        w, b = sd[f"{blk}.0.weight"], sd[f"{blk}.0.bias"]
        gamma, beta, mu, var = (sd[f"{blk}.1.{k}"] for k in
                                ("weight", "bias", "running_mean", "running_var"))
        scale = gamma / torch.sqrt(var + export_tfjs.EPS)
        out[blk] = (w * scale[:, None, None, None], (b - mu) * scale + beta)
    for head in ("policy_head", "value_head"):
        out[head] = (sd[f"{head}.weight"].T.contiguous(), sd[f"{head}.bias"])
    return out


def _folded_expected(fold: dict) -> dict[str, np.ndarray]:
    """Flat float32 arrays per exported tensor name (HWC / [in,out])."""
    out = {}
    for blk in ("stem", "mid", "head"):
        w, b = fold[blk]
        out[f"{blk}.weight"] = w.numpy().transpose(2, 3, 1, 0)
        out[f"{blk}.bias"] = b.numpy()
    for head in ("policy_head", "value_head"):
        out[f"{head}.weight"] = fold[head][0].numpy()
        out[f"{head}.bias"] = fold[head][1].numpy()
    return {k: v.astype(np.float32) for k, v in out.items()}


def _replay(fold: dict, obs: torch.Tensor):
    """Forward with folded weights, op-for-op as docs/js/model.js."""
    stem = F.gelu(F.conv2d(obs, *fold["stem"], padding=1))
    hidden = F.gelu(F.conv2d(stem, *fold["mid"], padding=1))
    h = F.gelu(F.conv2d(hidden, *fold["head"], padding=1) + stem)
    flat = torch.flatten(h, 1)
    return (flat @ fold["policy_head"][0] + fold["policy_head"][1],
            flat @ fold["value_head"][0] + fold["value_head"][1])

@pytest.fixture(scope="module")
def ctx():
    policy = PolicyValueCNN(width=64, activation="gelu")
    policy.load_state_dict(_state_dict())
    policy.eval()
    env = Vectorized2048Env(6)
    env.set_boards(_boards())
    obs = torch.from_numpy(env.reset())
    masks = torch.from_numpy(env.action_mask())
    return policy, obs, masks


def test_folded_forward_matches_original(ctx):
    policy, obs, masks = ctx
    fold = _fold(_state_dict())
    with torch.no_grad():
        logits, value = policy(obs)
        f_logits, f_value = _replay(fold, obs)
    assert (logits - f_logits).abs().max().item() <= TOL
    assert (value - f_value).abs().max().item() <= TOL
    o_masked = logits.masked_fill(~masks, float("-inf"))
    f_masked = f_logits.masked_fill(~masks, float("-inf"))
    assert torch.equal(o_masked.argmax(1), f_masked.argmax(1))
    assert o_masked.argmax(1).shape == (6,)


def test_export_weights_json(tmp_path, ctx):
    manifest = export_tfjs.export(CKPT, tmp_path / "weights.json")
    payload = json.loads((tmp_path / "weights.json").read_text())
    assert manifest["shapes"] == payload["manifest"]["shapes"]
    assert set(payload["tensors"]) == set(manifest["shapes"])
    expected = _folded_expected(_fold(_state_dict()))
    total = 0
    for name, b64 in payload["tensors"].items():
        arr = np.frombuffer(base64.b64decode(b64), dtype="<f4").reshape(manifest["shapes"][name])
        assert arr.shape == tuple(manifest["shapes"][name]), name
        total += arr.size
        assert np.array_equal(arr, expected[name]), name
    assert total == 87_109
    assert manifest["width"] == 64 and manifest["activation"] == "gelu"


def test_docs_weights_present():
    manifest = export_tfjs.export(CKPT, WEIGHTS)  # default artifact for the play page
    size = WEIGHTS.stat().st_size
    assert 0.40e6 < size < 0.48e6, size  # ~0.44 MB (87,109 f32 base64)
    assert sum(int(np.prod(s)) for s in manifest["shapes"].values()) == 87_109


@pytest.mark.skipif(shutil.which("node") is None, reason="node not on PATH")
def test_node_parity(ctx):
    _, obs, masks = ctx
    policy = PolicyValueCNN(width=64, activation="gelu")
    policy.load_state_dict(_state_dict())
    policy.eval()
    with torch.no_grad():
        raw_logits, raw_value = policy(obs)
    names = ["empty", "tile-16384", "full-one-merge", "random-a", "random-b", "random-c"]
    fixtures = [{
        "name": name,
        "obs": obs[i : i + 1].permute(0, 2, 3, 1).tolist(),  # (1,14,4,4) -> channels-last (1,4,4,14)
        "mask": masks[i].tolist(),
        "logits": raw_logits[i].tolist(),
        "value": raw_value[i, 0].item(),
        "argmax": int(raw_logits[i].masked_fill(~masks[i], float("-inf")).argmax()),
    } for i, name in enumerate(names)]
    out = ROOT / "tests" / "js" / "expected.json"
    out.write_text(json.dumps({"fixtures": fixtures}))
    proc = subprocess.run([shutil.which("node"), str(ROOT / "tests" / "js" / "parity_model.mjs")],
                          cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
