"""Smoke tests for the training pipeline (CPU, tiny)."""

import math
import os

import torch

from game2048_rl.config import PPOConfig
from game2048_rl.evaluate import greedy_eval
from game2048_rl.models import PolicyValueCNN
from game2048_rl.train import run_training

_METRIC_KEYS = (
    "mean_score",
    "median_score",
    "p10",
    "p90",
    "max_score",
    "mean_max_tile",
    "win_rate_2048",
    "win_rate_1024",
    "win_rate_512",
    "mean_steps",
    "episodes",
)


def _tiny_cfg(tmp_path) -> PPOConfig:
    return PPOConfig(
        num_envs=4,
        rollout_steps=8,
        eval_episodes=2,
        minibatch_size=16,
        ppo_epochs=1,
        log_dir=str(tmp_path / "runs"),
        checkpoint_dir=str(tmp_path / "ckpts"),
    )


def test_smoke_training_and_eval(tmp_path):
    cfg = _tiny_cfg(tmp_path)
    run_training(cfg, iterations=2, device="cpu", width=4, eval_every=2)

    latest = os.path.join(str(tmp_path / "ckpts"), "latest.pt")
    assert os.path.exists(latest)
    ckpt = torch.load(latest, map_location="cpu", weights_only=True)
    assert ckpt["iteration"] == 2
    for name, tensor in ckpt["model"].items():
        assert torch.isfinite(tensor).all(), name

    policy = PolicyValueCNN(in_channels=14, n_actions=4, width=4)
    policy.load_state_dict(ckpt["model"])
    res = greedy_eval(policy, cfg, 2, "cpu")
    for key in _METRIC_KEYS:
        assert key in res, key
        assert math.isfinite(float(res[key])), key
    assert res["episodes"] == 2
    assert res["mean_score"] >= 0.0
    assert res["mean_steps"] >= 1.0


def test_checkpoint_pruning_keeps_last_three(tmp_path):
    cfg = _tiny_cfg(tmp_path)
    run_training(cfg, iterations=5, device="cpu", width=4, eval_every=1)
    files = os.listdir(str(tmp_path / "ckpts"))
    numbered = sorted(f for f in files if f.startswith("iter_"))
    assert numbered == ["iter_3.pt", "iter_4.pt", "iter_5.pt"]
    assert "latest.pt" in files