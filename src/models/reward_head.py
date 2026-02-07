"""
Reward model head that maps transformer hidden states to scalar rewards.

The head is a linear projection from the model's hidden dimension to the
number of reward attributes (1 for binary ranking, N for multi-attribute
regression). It supports two pooling strategies: last-token or average-pool.

Reference: nemo_aligner/models/nlp/gpt/gpt_reward_model.py (RewardModelHead)
"""

import logging
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class RewardModelHead(nn.Module):
    """Linear head that projects hidden states to reward scores.

    For binary ranking models, this outputs a single scalar per sequence.
    For regression models, this outputs one score per attribute.

    Args:
        input_size: Hidden dimension of the transformer model.
        output_size: Number of output attributes (1 for binary ranking).
        output_sequence: If True, produce per-token rewards instead of
            a single reward per sequence.
        use_avg_pool: If True, average-pool over all tokens. If False,
            use the last non-padding token's hidden state.
        dtype: Dtype for the linear projection weights.
        merge_attributes: If True, compute weighted sum of attributes
            to produce a single scalar (inference only).
        attribute_weights: Weights for merging attributes.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int = 1,
        output_sequence: bool = False,
        use_avg_pool: bool = False,
        dtype: torch.dtype = torch.float32,
        merge_attributes: bool = False,
        attribute_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.output_size = output_size
        self.output_sequence = output_sequence
        self.use_avg_pool = use_avg_pool
        self.merge_attributes = merge_attributes

        self.linear = nn.Linear(input_size, output_size, bias=True)
        self.linear = self.linear.to(dtype=dtype)

        if attribute_weights is not None:
            self.register_buffer("attribute_weights", attribute_weights)
        else:
            self.register_buffer(
                "attribute_weights",
                torch.ones(output_size, dtype=dtype) / output_size,
            )

        logger.info(
            "RewardModelHead: %d -> %d (avg_pool=%s, seq_output=%s)",
            input_size,
            output_size,
            use_avg_pool,
            output_sequence,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Project hidden states to reward scores.

        Args:
            hidden_states: Transformer output [batch, seq_len, hidden_dim]
                or [seq_len, batch, hidden_dim].
            lengths: Actual sequence lengths [batch].

        Returns:
            Reward scores [batch, output_size] or [batch, seq_len, output_size]
            if output_sequence is True.
        """
        # Normalize to [batch, seq_len, hidden_dim]
        if hidden_states.dim() == 3 and hidden_states.shape[0] != lengths.shape[0]:
            hidden_states = hidden_states.transpose(0, 1)

        if self.output_sequence:
            rewards = self.linear(hidden_states)
        elif self.use_avg_pool:
            # Average pool over valid (non-padding) tokens
            mask = torch.arange(
                hidden_states.shape[1], device=hidden_states.device
            ).unsqueeze(0) < lengths.unsqueeze(1)
            mask = mask.unsqueeze(-1).float()
            pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            rewards = self.linear(pooled)
        else:
            # Use last non-padding token
            batch_indices = torch.arange(
                hidden_states.shape[0], device=hidden_states.device
            )
            last_indices = (lengths - 1).clamp(min=0)
            last_hidden = hidden_states[batch_indices, last_indices]
            rewards = self.linear(last_hidden)

        if self.merge_attributes and self.output_size > 1:
            rewards = (rewards * self.attribute_weights.to(rewards.device)).sum(
                dim=-1, keepdim=True
            )

        return rewards
