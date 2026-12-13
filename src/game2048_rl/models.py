"""Policy/value neural network."""

from __future__ import annotations

import torch
import torch.nn as nn

_ACTIVATIONS = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}


def _act(name: str) -> nn.Module:
    """Return a fresh activation module for ``name`` (zero parameters)."""
    try:
        return _ACTIVATIONS[name]()
    except KeyError:
        raise ValueError(
            f"unknown activation {name!r}; expected one of {sorted(_ACTIVATIONS)}"
        ) from None


class PolicyValueCNN(nn.Module):
    """Lightweight policy/value CNN over the 2048 board.

    Layer stack (all convs 3x3 with padding=1; ``act`` is the activation
    chosen by the ``activation`` constructor knob, default GELU):

    - stem:  ``Conv2d(in_channels, width, 3) + BatchNorm2d + act``
    - mid:   ``Conv2d(width, width, 3) + BatchNorm2d + act``
    - head:  ``Conv2d(width, width, 3) + BatchNorm2d`` (no activation)
    - residual skip: ``h = act(head_out + stem_out)``
    - policy head: ``Flatten(width * board_size**2) -> Linear(n_actions)``
    - value head:  ``Flatten(...) -> Linear(1)``

    ``width`` is the capacity knob. Parameter counts (14 input channels,
    4 actions, 4x4 board): ``width=32`` -> 25,317 params (default);
    ``width=64`` -> 87,493 params, the capacity-bump option. The
    ``activation`` knob accepts ``"gelu"`` / ``"relu"`` / ``"silu"`` and
    adds zero parameters.
    """

    def __init__(
        self,
        in_channels: int = 14,
        n_actions: int = 4,
        width: int = 32,
        board_size: int = 4,
        activation: str = "gelu",
    ) -> None:
        """Build the shared trunk plus policy and value heads."""
        super().__init__()
        flat_dim = width * board_size * board_size
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            nn.BatchNorm2d(width),
            _act(activation),
        )
        self.mid = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1),
            nn.BatchNorm2d(width),
            _act(activation),
        )
        self.head = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1),
            nn.BatchNorm2d(width),
        )
        self.policy_head = nn.Linear(flat_dim, n_actions)
        self.value_head = nn.Linear(flat_dim, 1)
        self.residual_act = _act(activation)

    def forward(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw action logits and state value for a batch of boards.

        ``obs``: ``(N, in_channels, board_size, board_size)`` float32.
        ``action_mask``: ``(N, n_actions)`` bool or ``None``; when given,
        illegal actions get logit ``-inf`` (contract: at least one entry
        per row is True). The caller applies log_softmax/softmax, so the
        returned logits are the raw masked ones; value is ``(N, 1)``.
        """
        stem_out = self.stem(obs)
        hidden = self.mid(stem_out)
        hidden = self.residual_act(self.head(hidden) + stem_out)  # residual skip
        flat = torch.flatten(hidden, 1)
        logits = self.policy_head(flat)
        value = self.value_head(flat)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, float("-inf"))
        return logits, value