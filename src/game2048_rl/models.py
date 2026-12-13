"""Policy/value neural network."""

from __future__ import annotations

import torch.nn as nn


class PolicyValueCNN(nn.Module):
    """Convolutional policy/value network over the 2048 board (implemented next milestone)."""

    def __init__(self, board_size: int = 4, n_actions: int = 4):
        """Build shared trunk plus policy and value heads."""
        super().__init__()
        raise NotImplementedError

    def forward(self, observations):  # noqa: ANN001, ANN201
        """Return (action logits, state value) for a batch of boards."""
        raise NotImplementedError
