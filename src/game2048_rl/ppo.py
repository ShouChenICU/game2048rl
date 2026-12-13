"""PPO building blocks: rollout storage and advantage estimation."""

from __future__ import annotations


class RolloutBuffer:
    """Stores one PPO rollout batch (implemented next milestone)."""

    def add(self, observations, actions, logprobs, values, rewards, dones):  # noqa: ANN001, ANN201
        """Record one transition."""
        raise NotImplementedError


def compute_gae(  # noqa: ANN001, ANN201
    rewards,
    values,
    dones,
    last_values,
    gamma: float,
    gae_lambda: float,
):
    """Generalized advantage estimation (implemented next milestone)."""
    raise NotImplementedError
