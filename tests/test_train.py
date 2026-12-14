"""Smoke tests for the training pipeline (CPU, tiny)."""

import math
import os

import pytest
import torch

from game2048_rl.config import PPOConfig
from game2048_rl.evaluate import greedy_eval
from game2048_rl.models import PolicyValueCNN
from game2048_rl.train import _lr_at, run_training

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


def test_checkpoint_retention_keeps_top_three_scores(tmp_path, monkeypatch):
    from game2048_rl import train as train_mod

    cfg = _tiny_cfg(tmp_path)
    ckpt_dir = str(tmp_path / "ckpts")
    seen: dict[int, float] = {}
    real = train_mod.save_checkpoint

    def spy(policy, cfg, iteration, eval_score, checkpoint_dir, width, activation):
        seen[iteration] = eval_score
        real(policy, cfg, iteration, eval_score, checkpoint_dir, width, activation)

    monkeypatch.setattr(train_mod, "save_checkpoint", spy)
    run_training(cfg, iterations=5, device="cpu", width=4, eval_every=1)

    top3 = sorted(seen, key=lambda n: (seen[n], n), reverse=True)[:3]
    files = sorted(f for f in os.listdir(ckpt_dir) if f.startswith("iter_"))
    assert files == sorted(f"iter_{n}.pt" for n in top3)
    assert "latest.pt" in os.listdir(ckpt_dir)
    for f in files:
        stored = torch.load(
            os.path.join(ckpt_dir, f), map_location="cpu", weights_only=True
        )
        assert stored["eval_score"] == seen[stored["iteration"]]
        assert stored["eval_score"] >= min(seen.values())


def test_resume_continues_from_checkpoint(tmp_path):
    cfg = _tiny_cfg(tmp_path)
    run_training(cfg, iterations=2, device="cpu", width=4, eval_every=2)
    ckpt_dir = str(tmp_path / "ckpts")
    first = os.path.join(ckpt_dir, "iter_2.pt")
    assert os.path.exists(first)
    with pytest.raises(ValueError):
        run_training(cfg, iterations=5, device="cpu", width=8, resume=first)
    run_training(cfg, iterations=5, device="cpu", width=4, eval_every=2, resume=first)
    files = sorted(f for f in os.listdir(ckpt_dir) if f.startswith("iter_"))
    assert any(int(f[len("iter_") : -3]) > 2 for f in files), files
    latest = torch.load(
        os.path.join(ckpt_dir, "latest.pt"), map_location="cpu", weights_only=True
    )
    assert latest["iteration"] > 2


def test_lr_at_cosine_schedule():
    cfg = PPOConfig()
    assert _lr_at(cfg, 0, 1000) == pytest.approx(cfg.lr)
    assert _lr_at(cfg, 999, 1000) == pytest.approx(0.0, abs=1e-9)
    lrs = [_lr_at(cfg, it, 1000) for it in range(0, 1000, 37)]
    assert all(a > b for a, b in zip(lrs, lrs[1:]))