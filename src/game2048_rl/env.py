"""Vectorized 2048 environment."""

from __future__ import annotations


class Vectorized2048Env:
    """Vectorized 4x4 2048 environment (implemented next milestone)."""

    def reset(self, seed: int | None = None):  # noqa: ANN001, ANN201
        """Reset all sub-environments and return initial observations."""
        raise NotImplementedError

    def step(self, actions):  # noqa: ANN001, ANN201
        """Apply one action per sub-environment; return step results."""
        raise NotImplementedError
