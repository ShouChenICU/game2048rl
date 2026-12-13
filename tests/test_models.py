"""Tests for the policy/value CNN."""

import pytest
import torch

from game2048_rl.models import PolicyValueCNN


def _obs(n: int = 8, channels: int = 14, board: int = 4) -> torch.Tensor:
    """Deterministic random observation batch (N, C, B, B) float32."""
    gen = torch.Generator().manual_seed(0)
    return torch.rand(n, channels, board, board, generator=gen, dtype=torch.float32)


def _param_count(**kwargs: int) -> int:
    return sum(p.numel() for p in PolicyValueCNN(**kwargs).parameters())


def test_shapes_and_dtypes():
    model = PolicyValueCNN()
    obs = _obs()
    for training in (False, True):
        model.train(training)
        logits, value = model(obs)
        assert logits.shape == (8, 4)
        assert value.shape == (8, 1)
        assert logits.dtype == torch.float32
        assert value.dtype == torch.float32


def test_param_budget():
    assert 20_000 <= _param_count(width=32) <= 40_000
    assert 60_000 <= _param_count(width=64) <= 120_000


def test_action_masking():
    model = PolicyValueCNN()
    model.eval()
    mask = torch.tensor(
        [
            [True, False, True, False],  # alternating: masked ~ 0
            [True, True, True, True],    # fully legal: renormalises to 1
            [False, True, False, True],  # complementary mask
        ],
        dtype=torch.bool,
    )
    logits, value = model(_obs(n=3), action_mask=mask)
    assert value.shape == (3, 1)
    probs = torch.softmax(logits, dim=-1)
    assert not probs.isnan().any()
    assert torch.isfinite(probs).all()
    # Masked entries collapse to ~0, legal ones renormalise to 1.
    assert torch.allclose(probs[0, 1], torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(probs[0, 3], torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(probs[2, 0], torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(probs[2, 2], torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(probs[0, [0, 2]].sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(probs[1].sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(probs[2, [1, 3]].sum(), torch.tensor(1.0), atol=1e-6)
    # Masked positions are exactly -inf; unmasked rows renormalise to 1.
    assert bool((logits[0, [1, 3]] == float("-inf")).all())
    unmasked, _ = model(_obs(n=2))
    assert torch.allclose(torch.softmax(unmasked, dim=-1).sum(dim=1), torch.ones(2), atol=1e-6)


def test_gradient_flow():
    model = PolicyValueCNN()
    logits, value = model(_obs())
    (logits.sum() + value.sum()).backward()
    params = list(model.parameters())
    assert params
    for p in params:
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()


def test_determinism():
    model = PolicyValueCNN()
    model.eval()
    obs = _obs()
    logits_a, value_a = model(obs)
    logits_b, value_b = model(obs)
    assert torch.equal(logits_a, logits_b)
    assert torch.equal(value_a, value_b)


def test_gelu_vs_relu_same_weights():
    obs = _obs(n=4)
    gelu = PolicyValueCNN(activation="gelu").eval()
    relu = PolicyValueCNN(activation="relu")
    relu.load_state_dict(gelu.state_dict())  # activations hold no parameters
    relu.eval()
    logits_gelu, value_gelu = gelu(obs)
    logits_relu, _ = relu(obs)
    assert torch.isfinite(logits_gelu).all()
    assert torch.isfinite(logits_relu).all()
    assert torch.isfinite(value_gelu).all()
    assert not torch.equal(logits_gelu, logits_relu)


def test_all_activations_forward():
    for name in ("gelu", "relu", "silu"):
        model = PolicyValueCNN(activation=name)
        logits, value = model(_obs(n=4))
        assert torch.isfinite(logits).all()
        assert torch.isfinite(value).all()


def test_unknown_activation_raises():
    with pytest.raises(ValueError, match="unknown activation"):
        PolicyValueCNN(activation="tanh")