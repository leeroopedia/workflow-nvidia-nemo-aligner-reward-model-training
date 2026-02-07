"""
Binary ranking reward model (Bradley-Terry).

Implements pairwise preference learning where the model is trained to assign
higher rewards to chosen responses than rejected responses. The loss function
is: -log(sigmoid(reward_chosen - reward_rejected)).

This is the standard reward model architecture used in InstructGPT-style RLHF.

Reference: nemo_aligner/models/nlp/gpt/megatron_gpt_reward_model.py
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.reward_head import RewardModelHead

logger = logging.getLogger(__name__)


class MegatronGPTRewardModel(nn.Module):
    """Binary ranking reward model with pairwise comparison loss.

    The model wraps a pretrained transformer backbone with a reward head.
    During training, it processes chosen/rejected pairs and optimizes the
    Bradley-Terry loss to learn meaningful preference rankings.

    The forward pass:
    1. Concatenates chosen and rejected sequences into a single batch
    2. Runs the transformer backbone to get hidden states
    3. Applies the reward head to get scalar rewards
    4. Splits rewards back into chosen/rejected halves
    5. Computes binary ranking loss

    Args:
        backbone: Pretrained transformer model (e.g., GPT).
        hidden_size: Hidden dimension of the backbone.
        output_sequence: Whether to output per-token rewards.
        use_avg_pool: Whether to average-pool hidden states.
        head_dtype: Dtype for the reward head parameters.
        reward_standardization: Optional dict with 'mean' and 'std' for
            normalizing reward outputs during inference.
    """

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        output_sequence: bool = False,
        use_avg_pool: bool = False,
        head_dtype: torch.dtype = torch.float32,
        reward_standardization: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.reward_head = RewardModelHead(
            input_size=hidden_size,
            output_size=1,
            output_sequence=output_sequence,
            use_avg_pool=use_avg_pool,
            dtype=head_dtype,
        )
        self.reward_standardization = reward_standardization

    def get_hidden_states(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Extract hidden states from the backbone transformer.

        Args:
            input_ids: Token IDs [batch, seq_len].
            position_ids: Position IDs [batch, seq_len].
            attention_mask: Attention mask [batch, 1, seq_len, seq_len].

        Returns:
            Hidden states [batch, seq_len, hidden_dim].
        """
        outputs = self.backbone(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
        )
        # Handle different backbone output formats
        if isinstance(outputs, tuple):
            hidden_states = outputs[0]
        elif hasattr(outputs, "last_hidden_state"):
            hidden_states = outputs.last_hidden_state
        else:
            hidden_states = outputs

        return hidden_states

    def forward(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute reward scores for input sequences.

        Args:
            input_ids: Token IDs [batch, seq_len].
            lengths: Actual sequence lengths [batch].
            position_ids: Position IDs [batch, seq_len].
            attention_mask: Attention mask.

        Returns:
            Reward scores [batch, 1].
        """
        hidden_states = self.get_hidden_states(input_ids, position_ids, attention_mask)
        rewards = self.reward_head(hidden_states, lengths)
        return rewards

    def get_loss_and_metrics(
        self,
        batch: Dict[str, torch.Tensor],
        forward_only: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute binary ranking loss and metrics.

        Concatenates chosen and rejected sequences, runs forward pass,
        then splits to compute the Bradley-Terry loss:
            loss = -log(sigmoid(reward_chosen - reward_rejected))

        Args:
            batch: Dict with keys "chosen", "rejected", "chosen_length",
                "rejected_length", and optionally "position_ids", "attention_mask".
            forward_only: If True, do not compute gradients (validation).

        Returns:
            Tuple of (loss, metrics_dict) where metrics_dict contains:
                - loss: scalar loss value
                - acc: accuracy (fraction where chosen > rejected)
                - rewards_chosen_mean: mean reward for chosen sequences
                - rewards_rejected_mean: mean reward for rejected sequences
        """
        chosen = batch["chosen"]
        rejected = batch["rejected"]
        chosen_lengths = batch["chosen_length"]
        rejected_lengths = batch["rejected_length"]

        # Concatenate chosen and rejected for a single forward pass
        combined_input = torch.cat([chosen, rejected], dim=0)
        combined_lengths = torch.cat([chosen_lengths, rejected_lengths], dim=0)

        combined_pos_ids = None
        combined_attn_mask = None
        if "position_ids" in batch:
            combined_pos_ids = batch["position_ids"]
        if "attention_mask" in batch:
            combined_attn_mask = batch["attention_mask"]

        context = torch.no_grad() if forward_only else torch.enable_grad()
        with context:
            rewards = self.forward(
                combined_input,
                combined_lengths,
                combined_pos_ids,
                combined_attn_mask,
            )

        # Split into chosen and rejected halves
        batch_size = chosen.shape[0]
        rewards_chosen = rewards[:batch_size].squeeze(-1)
        rewards_rejected = rewards[batch_size:].squeeze(-1)

        # Bradley-Terry loss: -log(sigmoid(chosen - rejected))
        loss = -F.logsigmoid(rewards_chosen - rewards_rejected).mean()

        # Metrics
        with torch.no_grad():
            acc = (rewards_chosen > rewards_rejected).float().mean()

        metrics = {
            "loss": loss.item(),
            "acc": acc.item(),
            "rewards_chosen_mean": rewards_chosen.mean().item(),
            "rewards_rejected_mean": rewards_rejected.mean().item(),
        }

        return loss, metrics

    def infer(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Run inference and optionally standardize rewards.

        Args:
            input_ids: Token IDs [batch, seq_len].
            lengths: Sequence lengths [batch].

        Returns:
            Reward scores [batch, 1], optionally standardized.
        """
        with torch.no_grad():
            rewards = self.forward(input_ids, lengths)

        if self.reward_standardization:
            mean = self.reward_standardization.get("mean", 0.0)
            std = self.reward_standardization.get("std", 1.0)
            if std > 0:
                rewards = (rewards - mean) / std

        return rewards
