"""PPO core: rollout storage, GAE, clipped surrogate loss, update step."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from game2048_rl.config import PPOConfig


def compute_gae(
    rewards: Tensor,
    values: Tensor,
    terminals: Tensor,
    next_values: Tensor,
    gamma: float,
    lam: float,
) -> tuple[Tensor, Tensor]:
    """Generalized advantage estimation over a full rollout batch.

    Inputs are ``(T, N)`` float32 ``rewards``/``values``, ``(T, N)`` bool
    ``terminals`` and ``(N,)`` ``next_values`` (bootstrap for the last step).
    Returns ``(advantages, returns)`` both ``(T, N)``. A terminal step
    bootstraps to zero instead of ``next_values``/``values[t+1]``.
    """
    T, N = rewards.shape
    advantages = torch.empty_like(rewards)
    last_gae = torch.zeros(N, dtype=rewards.dtype, device=rewards.device)
    for t in reversed(range(T)):
        if t == T - 1:
            nxt = next_values
        else:
            nxt = values[t + 1]
        nonterminal = (~terminals[t]).to(rewards.dtype)
        delta = rewards[t] + gamma * nxt * nonterminal - values[t]
        last_gae = delta + gamma * lam * nonterminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


class RolloutBuffer:
    """Preallocated storage for one PPO rollout batch of shape (T, N, ...)."""

    def __init__(
        self,
        num_envs: int,
        rollout_steps: int,
        obs_shape: tuple[int, ...],
        n_actions: int,
        device: torch.device | str,
    ) -> None:
        self.num_envs = num_envs
        self.rollout_steps = rollout_steps
        self.n_actions = n_actions
        T, N = rollout_steps, num_envs
        f32 = dict(dtype=torch.float32, device=device)
        self.obs = torch.zeros((T, N, *obs_shape), **f32)
        self.actions = torch.zeros((T, N), dtype=torch.long, device=device)
        self.logprobs = torch.zeros((T, N), **f32)
        self.values = torch.zeros((T, N), **f32)
        self.rewards = torch.zeros((T, N), **f32)
        self.terminals = torch.zeros((T, N), dtype=torch.bool, device=device)
        self.masks = torch.ones((T, N, n_actions), dtype=torch.bool, device=device)
        self.advantages = torch.zeros((T, N), **f32)
        self.returns = torch.zeros((T, N), **f32)

    def reset(self) -> None:
        """Clear collection state between rollouts.

        Every slot is rewritten by :meth:`store` on the next rollout, so
        this only zeroes the boolean storage explicitly (terminals False,
        action masks all-legal) to leave a clean slate.
        """
        self.terminals.zero_()
        self.masks.fill_(True)

    def store(
        self,
        t: int,
        obs: Tensor,
        actions: Tensor,
        logprobs: Tensor,
        values: Tensor,
        rewards: Tensor,
        terminals: Tensor,
        mask: Tensor | None = None,
    ) -> None:
        """Fill step ``t``; every tensor has leading dim ``num_envs``.

        ``mask`` is the ``(num_envs, n_actions)`` action mask used at
        collection time (None → all actions available).
        """
        N = self.num_envs
        assert obs.shape[0] == N and actions.shape == (N,)
        assert logprobs.shape == (N,) and values.shape == (N,)
        assert rewards.shape == (N,) and terminals.shape == (N,)
        if mask is not None:
            assert mask.shape == (N, self.n_actions)
        self.obs[t] = obs
        self.actions[t] = actions
        self.logprobs[t] = logprobs
        self.values[t] = values
        self.rewards[t] = rewards
        self.terminals[t] = terminals.bool()
        self.masks[t] = True if mask is None else mask.bool()

    def finish(
        self,
        next_values: Tensor,
        gamma: float | None = None,
        gae_lambda: float | None = None,
    ) -> None:
        """Compute GAE over the batch and normalize advantages in place.

        ``gamma``/``gae_lambda`` default to the ``PPOConfig`` values. The
        returned targets stay unnormalized; advantages are normalized over
        the full ``T*N`` batch.
        """
        if gamma is None:
            gamma = PPOConfig.gamma
        if gae_lambda is None:
            gae_lambda = PPOConfig.gae_lambda
        adv, ret = compute_gae(
            self.rewards, self.values, self.terminals, next_values, gamma, gae_lambda
        )
        flat = adv.reshape(-1)
        flat = (flat - flat.mean()) / (flat.std() + 1e-8)
        self.advantages = flat.reshape(self.advantages.shape)
        self.returns = ret

    def minibatches(self, size: int, rng: np.random.Generator):
        """Yield reshuffled minibatches derived from flat (T*N) indices.

        Each yield is ``(obs, actions, logprobs, values, advantages,
        returns, masks)`` with shape ``(M, ...)``; there are ``ceil(T*N/size)``
        chunks and the last one may be smaller.
        """
        total = self.rollout_steps * self.num_envs
        perm = rng.permutation(total)
        for start in range(0, total, size):
            idx = torch.as_tensor(
                perm[start : start + size], dtype=torch.long, device=self.obs.device
            )
            yield (
                self.obs.reshape(-1, *self.obs.shape[2:])[idx],
                self.actions.reshape(-1)[idx],
                self.logprobs.reshape(-1)[idx],
                self.values.reshape(-1)[idx],
                self.advantages.reshape(-1)[idx],
                self.returns.reshape(-1)[idx],
                self.masks.reshape(-1, self.n_actions)[idx],
            )


def ppo_loss(
    logits: Tensor,
    values: Tensor,
    actions: Tensor,
    old_logprobs: Tensor,
    old_values: Tensor,
    advantages: Tensor,
    returns: Tensor,
    cfg: PPOConfig,
) -> tuple[Tensor, dict[str, float]]:
    """Clipped surrogate PPO loss (pure function; ``old_values`` kept for API
    symmetry with the rollout).

    Invariant: ``old_logprobs`` must come from the SAME masked forward (same
    action mask) as the update-time re-evaluation; with differing masks the
    normalizer over the action set differs and ratio ≠ 1 at update start.
    """
    logp = F.log_softmax(logits, dim=-1)
    new_lp = logp.gather(1, actions.unsqueeze(1)).squeeze(1)
    ratio = torch.exp(new_lp - old_logprobs)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef) * advantages
    pi_loss = -torch.min(surr1, surr2).mean()
    entropy = torch.distributions.Categorical(logits=logits).entropy().mean()
    v_loss = F.mse_loss(values, returns)
    total = pi_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy
    with torch.no_grad():
        clipfrac = ((ratio - 1).abs() > cfg.clip_coef).float().mean()
        approx_kl = (old_logprobs - new_lp).mean()
    stats = {
        "pi_loss": pi_loss.item(),
        "v_loss": v_loss.item(),
        "entropy": entropy.item(),
        "clipfrac": clipfrac.item(),
        "approx_kl": approx_kl.item(),
    }
    return total, stats


def apply_update(
    policy: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    buffer: RolloutBuffer,
    cfg: PPOConfig,
    device: torch.device | str,
) -> dict:
    """Run ``cfg.ppo_epochs`` passes of clipped-surrogate SGD over the buffer.

    Returns averaged stats across minibatches plus the number of updates.
    """
    totals = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "clipfrac": 0.0, "approx_kl": 0.0}
    updates = 0
    for epoch in range(cfg.ppo_epochs):
        rng = np.random.default_rng(cfg.seed + epoch)
        for obs, actions, logprobs, values, advantages, returns, masks in buffer.minibatches(
            cfg.minibatch_size, rng
        ):
            logits, v = policy(obs, masks)
            v = v.squeeze(-1)
            loss, stats = ppo_loss(
                logits, v, actions, logprobs, values, advantages, returns, cfg
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            for key, val in stats.items():
                totals[key] += val
            updates += 1
    return {key: totals[key] / updates for key in totals} | {"updates": updates}


@torch.no_grad()
def select_action(
    policy: torch.nn.Module,
    obs: Tensor,
    action_mask: Tensor | None = None,
    rng: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Sample from the (optionally masked) policy.

    Returns ``(actions (N,), logprobs (N,), values (N,))``. Passing a seeded
    ``torch.Generator`` (matching ``obs``' device) makes sampling
    deterministic.
    """
    logits, values = policy(obs, action_mask)
    probs = torch.softmax(logits, dim=-1)
    actions = torch.multinomial(probs, 1, generator=rng).squeeze(1)
    logprobs = torch.log_softmax(logits, dim=-1).gather(1, actions.unsqueeze(1)).squeeze(1)
    return actions, logprobs, values.squeeze(-1)
