"""Tests for the PPO core: GAE, rollout buffer, loss, update, action selection."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from game2048_rl.config import PPOConfig
from game2048_rl.ppo import (
    RolloutBuffer,
    apply_update,
    compute_gae,
    ppo_loss,
    select_action,
)

DEVICE = torch.device("cpu")


def _ref_gae(rewards, values, terminals, next_values, gamma, lam):
    """Plain Python-loop GAE reference with done handling."""
    T, N = len(rewards), len(rewards[0])
    adv = [[0.0] * N for _ in range(T)]
    for n in range(N):
        last = 0.0
        for t in reversed(range(T)):
            nxt = next_values[n] if t == T - 1 else values[t + 1][n]
            cont = 0.0 if terminals[t][n] else 1.0
            delta = rewards[t][n] + gamma * nxt * cont - values[t][n]
            last = delta + gamma * lam * cont * last
            adv[t][n] = last
    return torch.tensor(adv, dtype=torch.float32)


# ---------------------------------------------------------------- GAE


def test_gae_gamma1_lambda1_matches_hand_computed_recursion():
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    values = torch.tensor([[0.5], [0.2], [0.1]])
    terminals = torch.zeros(3, 1, dtype=torch.bool)
    next_values = torch.tensor([0.0])
    # Hand recursion with gamma=lam=1, no terminals (delta_t = r_t + V_{t+1} - V_t):
    #   A_2 = d_2 = 3 + 0 - 0.1 = 2.9
    #   A_1 = d_1 + A_2 = (2 + 0.1 - 0.2) + 2.9 = 4.8
    #   A_0 = d_0 + A_1 = (1 + 0.2 - 0.5) + 4.8 = 5.5
    expected = torch.tensor([[5.5], [4.8], [2.9]])
    adv, ret = compute_gae(rewards, values, terminals, next_values, gamma=1.0, lam=1.0)
    assert torch.allclose(adv, expected, atol=1e-5)
    assert torch.allclose(ret, expected + values, atol=1e-5)


def test_gae_matches_python_reference():
    rng = np.random.default_rng(7)
    T, N = 5, 3
    rewards = torch.tensor(rng.normal(size=(T, N)), dtype=torch.float32)
    values = torch.tensor(rng.normal(size=(T, N)), dtype=torch.float32)
    terminals = torch.tensor(rng.random((T, N)) < 0.2, dtype=torch.bool)
    next_values = torch.tensor(rng.normal(size=N), dtype=torch.float32)
    adv, ret = compute_gae(rewards, values, terminals, next_values, 0.99, 0.97)
    expected = _ref_gae(rewards.tolist(), values.tolist(), terminals.tolist(),
                        next_values.tolist(), 0.99, 0.97)
    assert torch.allclose(adv, expected, atol=1e-5)
    assert torch.allclose(ret, expected + values, atol=1e-5)


def test_terminal_bootstraps_to_zero():
    # T=3 with terminals[1]=True: A_1 must not trace through A_2, and the
    # last-step bootstrap (next_values) is masked out wherever done.
    rewards = torch.tensor([[1.0], [1.0], [1.0]])
    values = torch.tensor([[0.5], [0.2], [0.1]])
    terminals = torch.tensor([[False], [True], [False]])
    next_values = torch.tensor([9.9])
    adv, _ = compute_gae(rewards, values, terminals, next_values, 0.99, 0.97)
    expected = _ref_gae(rewards.tolist(), values.tolist(), terminals.tolist(),
                        next_values.tolist(), 0.99, 0.97)
    assert torch.allclose(adv, expected, atol=1e-5)
    # A_1 = delta_1 only (trace cut at the terminal): 1 + 0.99*V_2*0 - V_1 = 0.8
    assert abs(adv[1, 0].item() - (1.0 - 0.2)) < 1e-5


# ---------------------------------------------------------------- Buffer


def test_buffer_finish_normalizes_advantages():
    buf = RolloutBuffer(2, 4, obs_shape=(1, 2, 2), n_actions=4, device=DEVICE)
    rng = np.random.default_rng(0)
    for t in range(4):
        buf.store(
            t,
            obs=torch.tensor(rng.normal(size=(2, 1, 2, 2)), dtype=torch.float32),
            actions=torch.tensor(rng.integers(0, 4, size=2)),
            logprobs=torch.tensor(rng.normal(size=2), dtype=torch.float32),
            values=torch.tensor(rng.normal(size=2), dtype=torch.float32),
            rewards=torch.tensor(rng.normal(size=2), dtype=torch.float32),
            terminals=torch.tensor(rng.random(2) < 0.3),
        )
    nv = torch.tensor(rng.normal(size=2), dtype=torch.float32)
    buf.finish(nv)
    assert torch.isfinite(buf.advantages).all() and torch.isfinite(buf.returns).all()
    flat = buf.advantages.reshape(-1)
    assert abs(flat.mean().item()) < 1e-5
    std = flat.std().item()
    assert 0.99 <= std <= 1.01
    # returns stay unnormalized: they equal the raw GAE returns
    _, ret_raw = compute_gae(buf.rewards, buf.values, buf.terminals, nv, 0.995, 0.97)
    assert torch.allclose(buf.returns, ret_raw, atol=1e-6)


def test_buffer_minibatches_cover_all_indices():
    T, N = 4, 2
    buf = RolloutBuffer(N, T, obs_shape=(1, 1, 1), n_actions=4, device=DEVICE)
    # Mark every cell with its flat index so coverage is observable.
    for t in range(T):
        obs = torch.arange(N, dtype=torch.float32).reshape(N, 1, 1, 1) + float(t * N)
        buf.store(
            t,
            obs=obs,
            actions=torch.zeros(N, dtype=torch.long),
            logprobs=torch.zeros(N),
            values=torch.zeros(N),
            rewards=torch.zeros(N),
            terminals=torch.zeros(N, dtype=torch.bool),
        )
    buf.finish(torch.zeros(N))
    rng = np.random.default_rng(3)
    seen, sizes = set(), []
    for chunk in buf.minibatches(3, rng):
        obs = chunk[0]
        sizes.append(obs.shape[0])
        seen.update(obs[:, 0, 0, 0].long().tolist())
        masks = chunk[6]
        assert masks.shape == (obs.shape[0], buf.n_actions)
        assert bool(masks.all())  # stored without a mask -> all-True
    assert sum(sizes) == T * N
    assert max(sizes) <= 3
    assert seen == set(range(T * N))
    assert len(sizes) == -(-(T * N) // 3)  # ceil(T*N/size) chunks


# ---------------------------------------------------------------- Loss


class _TinyPolicy(nn.Module):
    """Same forward contract as PolicyValueCNN: (obs, mask) -> (logits, value (N,1))."""

    def __init__(self, in_channels=2, n_actions=4, width=4, board_size=2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1)
        self.pi = nn.Conv2d(width, n_actions, 1)
        self.v = nn.Conv2d(width, 1, 1)

    def forward(self, obs, action_mask=None):
        x = F.relu(self.conv1(obs))
        x = F.relu(self.conv2(x))
        logits = F.avg_pool2d(self.pi(x), kernel_size=x.shape[-1]).flatten(1)
        values = F.avg_pool2d(self.v(x), kernel_size=x.shape[-1]).flatten(1)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, float("-inf"))
        return logits, values


def test_ppo_loss_unit_ratio_zero_advantage():
    torch.manual_seed(0)
    cfg = PPOConfig()
    logits = torch.randn(2, 4)
    actions = torch.tensor([0, 2])
    old_logprobs = torch.log_softmax(logits, dim=-1).gather(
        1, actions.unsqueeze(1)
    ).squeeze(1)
    advantages = torch.zeros(2)
    total, stats = ppo_loss(
        logits,
        torch.tensor([0.0, 0.0]),
        actions,
        old_logprobs,
        torch.tensor([0.0, 0.0]),
        advantages,
        torch.tensor([1.0, -1.0]),
        cfg,
    )
    assert stats["pi_loss"] == pytest.approx(0.0, abs=1e-6)
    assert stats["approx_kl"] == pytest.approx(0.0, abs=1e-6)
    assert 0.0 <= stats["clipfrac"] <= 1.0
    assert set(stats) == {"pi_loss", "v_loss", "entropy", "clipfrac", "approx_kl"}
    assert torch.isfinite(total)


def test_ppo_loss_entropy_monotonic_in_logit_spread():
    uniform = torch.zeros(2, 4)
    skewed = torch.tensor([[0.0, 0.0, 0.0, 5.0], [5.0, 0.0, 0.0, 0.0]])
    _, s_uni = ppo_loss(uniform, torch.zeros(2), torch.zeros(2, dtype=torch.long),
                        torch.zeros(2), torch.zeros(2), torch.zeros(2),
                        torch.zeros(2), PPOConfig())
    _, s_skew = ppo_loss(skewed, torch.zeros(2), torch.zeros(2, dtype=torch.long),
                         torch.zeros(2), torch.zeros(2), torch.zeros(2),
                         torch.zeros(2), PPOConfig())
    assert s_uni["entropy"] == pytest.approx(float(np.log(4)), abs=1e-4)
    assert s_skew["entropy"] < s_uni["entropy"]


# ---------------------------------------------------------------- Update


def _fill_buffer(buf, n_actions=4, seed=0):
    rng = np.random.default_rng(seed)
    T, N = buf.rollout_steps, buf.num_envs
    for t in range(T):
        buf.store(
            t,
            obs=torch.tensor(rng.normal(size=(N, *buf.obs.shape[2:])), dtype=torch.float32),
            actions=torch.tensor(rng.integers(0, n_actions, size=N)),
            logprobs=torch.tensor(rng.normal(size=N), dtype=torch.float32),
            values=torch.tensor(rng.normal(size=N), dtype=torch.float32),
            rewards=torch.tensor(rng.normal(size=N), dtype=torch.float32),
            terminals=torch.tensor(rng.random(N) < 0.25),
        )
    buf.finish(torch.tensor(rng.normal(size=N), dtype=torch.float32))


def test_apply_update_moves_parameters():
    cfg = PPOConfig(minibatch_size=4, ppo_epochs=1, seed=0)
    torch.manual_seed(0)
    policy = _TinyPolicy(in_channels=2, n_actions=4, width=4, board_size=2)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    buf = RolloutBuffer(2, 4, obs_shape=(2, 2, 2), n_actions=4, device=DEVICE)
    _fill_buffer(buf)
    before = [p.detach().clone() for p in policy.parameters()]
    stats = apply_update(policy, optimizer, buf, cfg, DEVICE)
    assert any(not torch.equal(b, p.detach()) for b, p in zip(before, policy.parameters()))
    assert all(torch.isfinite(p).all().item() for p in policy.parameters())
    assert {"pi_loss", "v_loss", "entropy", "clipfrac", "approx_kl"} <= set(stats)
    assert stats["updates"] == 2  # 8 samples / minibatch size 4
    assert all(np.isfinite(list(stats.values())))


def test_apply_update_uses_stored_action_mask():
    # logprobs collected under a masked forward; the update must re-evaluate
    # with the same mask, else ratio != 1 at update start (approx_kl != 0).
    T, N, A = 2, 2, 4
    torch.manual_seed(0)
    policy = _TinyPolicy(in_channels=2, n_actions=A, width=4, board_size=2)
    cfg = PPOConfig(minibatch_size=T * N, ppo_epochs=1, seed=0)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    buf = RolloutBuffer(N, T, obs_shape=(2, 2, 2), n_actions=A, device=DEVICE)
    rng = np.random.default_rng(1)
    gen = torch.Generator(device=DEVICE).manual_seed(5)
    # Same obs at every step: the per-env value V is then time-constant, the
    # value head is mask-independent, and re-evaluation reproduces it exactly.
    obs = torch.tensor(rng.normal(size=(N, 2, 2, 2)), dtype=torch.float32)
    values = None
    for t in range(T):
        mask = torch.tensor(rng.random((N, A)) < 0.5)
        mask[:, 0] = True  # keep >=1 action valid per row, rest random
        actions, logprobs, values = select_action(policy, obs, mask, gen)
        buf.store(
            t,
            obs=obs,
            actions=actions,
            logprobs=logprobs,
            values=values,
            rewards=torch.zeros(N),
            terminals=torch.zeros(N, dtype=torch.bool),
            mask=mask,
        )
    # rewards=0, time-constant values, next_values=V, gamma=lam=1 -> all deltas 0
    buf.finish(values.clone(), gamma=1.0, gae_lambda=1.0)
    assert torch.allclose(buf.advantages, torch.zeros(T, N), atol=1e-6)
    assert torch.allclose(buf.returns, values.expand(T, N), atol=1e-6)
    stats = apply_update(policy, optimizer, buf, cfg, DEVICE)
    assert stats["approx_kl"] < 1e-4
    assert stats["clipfrac"] == 0.0
    assert stats["v_loss"] < 1e-6
    assert abs(stats["pi_loss"]) < 1e-6


# ---------------------------------------------------------------- select_action


def test_select_action_deterministic_and_masked():
    policy = _TinyPolicy(in_channels=2, n_actions=4, width=4, board_size=2)
    policy.eval()
    obs = torch.randn(1, 2, 2, 2)
    gen = torch.Generator(device=DEVICE).manual_seed(42)
    a1, lp1, v1 = select_action(policy, obs, None, gen)
    gen2 = torch.Generator(device=DEVICE).manual_seed(42)
    a2, lp2, v2 = select_action(policy, obs, None, gen2)
    assert torch.equal(a1, a2) and torch.equal(lp1, lp2) and torch.equal(v1, v2)
    assert torch.isfinite(lp1).all()

    mask = torch.tensor([[True, False, True, False]]).repeat(200, 1)
    obs_batch = obs.repeat(200, 1, 1, 1)
    gen3 = torch.Generator(device=DEVICE).manual_seed(7)
    actions, lprobs, _ = select_action(policy, obs_batch, mask, gen3)
    assert actions.shape == (200,)
    assert set(actions.tolist()) <= {0, 2}  # never samples the masked-out actions
    assert torch.isfinite(lprobs).all()
