"""
Regression reward model for multi-attribute scoring.

Extends the binary ranking reward model to support multi-attribute numeric
labels with MSE loss. Also supports Bradley-Terry loss variants for
preference data with magnitude information.

Supported loss functions:
- regression: Standard MSE loss between predicted and target attributes
- regular_bt: Bradley-Terry loss using predicted attribute scores
- margin_bt: Bradley-Terry loss with margin between chosen/rejected
- scaled_bt: Bradley-Terry loss scaled by preference magnitude

Reference: nemo_aligner/models/nlp/gpt/megatron_gpt_regression_reward_model.py
"""

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.reward_head import RewardModelHead
from src.models.reward_model import MegatronGPTRewardModel

logger = logging.getLogger(__name__)


class MegatronGPTRegressionRewardModel(MegatronGPTRewardModel):
    """Regression reward model with multi-attribute prediction.

    Inherits from the binary ranking model but overrides the loss computation
    to support MSE loss and Bradley-Terry variants with numeric labels.

    Args:
        backbone: Pretrained transformer model.
        hidden_size: Hidden dimension of the backbone.
        num_attributes: Number of output attributes (e.g., 3 for
            helpfulness + safety + coherence).
        loss_func: Loss function name. One of: "regression", "regular_bt",
            "margin_bt", "scaled_bt".
        loss_mask_val: Label value indicating "ignore this attribute"
            during MSE loss computation.
        output_sequence: Whether to output per-token rewards.
        use_avg_pool: Whether to average-pool hidden states.
        head_dtype: Dtype for the reward head parameters.
    """

    SUPPORTED_LOSSES = {"regression", "regular_bt", "margin_bt", "scaled_bt"}

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        num_attributes: int = 1,
        loss_func: str = "regression",
        loss_mask_val: float = -100.0,
        output_sequence: bool = False,
        use_avg_pool: bool = False,
        head_dtype: torch.dtype = torch.float32,
    ) -> None:
        # Initialize parent without the reward head (we override it)
        super().__init__(
            backbone=backbone,
            hidden_size=hidden_size,
            output_sequence=output_sequence,
            use_avg_pool=use_avg_pool,
            head_dtype=head_dtype,
        )

        # Override reward head for multi-attribute output
        self.reward_head = RewardModelHead(
            input_size=hidden_size,
            output_size=num_attributes,
            output_sequence=output_sequence,
            use_avg_pool=use_avg_pool,
            dtype=head_dtype,
        )

        if loss_func not in self.SUPPORTED_LOSSES:
            raise ValueError(
                f"Unsupported loss function '{loss_func}'. "
                f"Must be one of: {self.SUPPORTED_LOSSES}"
            )

        self.num_attributes = num_attributes
        self.loss_func_name = loss_func
        self.loss_mask_val = loss_mask_val

    def _regression_loss(
        self,
        predictions: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked MSE loss.

        Labels equal to loss_mask_val are excluded from the loss computation.

        Args:
            predictions: Predicted attribute scores [batch, num_attributes].
            labels: Target attribute scores [batch, num_attributes].

        Returns:
            Scalar MSE loss.
        """
        mask = (labels != self.loss_mask_val).float()
        squared_error = (predictions - labels) ** 2 * mask
        num_valid = mask.sum().clamp(min=1)
        return squared_error.sum() / num_valid

    def _bt_loss(
        self,
        predictions: torch.Tensor,
        labels: torch.Tensor,
        variant: str = "regular_bt",
    ) -> torch.Tensor:
        """Compute Bradley-Terry loss variants for preference data.

        Expects pairs of predictions where even indices are chosen and
        odd indices are rejected.

        Args:
            predictions: Predicted scores [batch, num_attributes].
            labels: Preference labels [batch, num_attributes].
            variant: One of "regular_bt", "margin_bt", "scaled_bt".

        Returns:
            Scalar loss.
        """
        batch_size = predictions.shape[0]
        if batch_size % 2 != 0:
            raise ValueError(
                f"BT loss requires even batch size, got {batch_size}"
            )

        # Split into chosen/rejected pairs
        chosen_preds = predictions[0::2]
        rejected_preds = predictions[1::2]
        diff = chosen_preds - rejected_preds

        # Extract preference magnitude from labels
        if labels.dim() > 1:
            margin = labels[0::2, 0]
        else:
            margin = labels[0::2]

        if variant == "regular_bt":
            loss = -F.logsigmoid(diff.mean(dim=-1)).mean()
        elif variant == "margin_bt":
            loss = -F.logsigmoid(diff.mean(dim=-1) - margin).mean()
        elif variant == "scaled_bt":
            loss = -(margin * F.logsigmoid(diff.mean(dim=-1))).mean()
        else:
            raise ValueError(f"Unknown BT variant: {variant}")

        return loss

    def get_loss_and_metrics(
        self,
        batch: Dict[str, torch.Tensor],
        forward_only: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute regression or BT loss and metrics.

        Args:
            batch: Dict with keys "inputs", "lengths", "labels".
                For BT losses, also needs "chosen"/"rejected" format.
            forward_only: If True, do not compute gradients.

        Returns:
            Tuple of (loss, metrics_dict).
        """
        if self.loss_func_name == "regression":
            return self._regression_forward(batch, forward_only)
        else:
            return self._bt_forward(batch, forward_only)

    def _regression_forward(
        self,
        batch: Dict[str, torch.Tensor],
        forward_only: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Forward pass with MSE regression loss."""
        input_ids = batch["inputs"]
        lengths = batch["lengths"]
        labels = batch["labels"]

        context = torch.no_grad() if forward_only else torch.enable_grad()
        with context:
            predictions = self.forward(input_ids, lengths)

        if predictions.dim() == 3:
            predictions = predictions.squeeze(1)

        loss = self._regression_loss(predictions, labels)

        metrics = {
            "loss": loss.item(),
            "predictions_mean": predictions.mean().item(),
            "predictions_std": predictions.std().item(),
        }

        return loss, metrics

    def _bt_forward(
        self,
        batch: Dict[str, torch.Tensor],
        forward_only: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Forward pass with Bradley-Terry loss variant."""
        # Handle both paired format (chosen/rejected) and interleaved format
        if "chosen" in batch and "rejected" in batch:
            combined_input = torch.cat([batch["chosen"], batch["rejected"]], dim=0)
            combined_lengths = torch.cat(
                [batch["chosen_length"], batch["rejected_length"]], dim=0
            )
            labels = batch.get("labels", torch.zeros(combined_input.shape[0], 1))
        else:
            combined_input = batch["inputs"]
            combined_lengths = batch["lengths"]
            labels = batch["labels"]

        context = torch.no_grad() if forward_only else torch.enable_grad()
        with context:
            predictions = self.forward(combined_input, combined_lengths)

        if predictions.dim() == 3:
            predictions = predictions.squeeze(1)

        loss = self._bt_loss(predictions, labels, variant=self.loss_func_name)

        # Compute accuracy for paired predictions
        half = predictions.shape[0] // 2
        chosen_rewards = predictions[:half].mean(dim=-1)
        rejected_rewards = predictions[half:].mean(dim=-1)
        acc = (chosen_rewards > rejected_rewards).float().mean()

        metrics = {
            "loss": loss.item(),
            "acc": acc.item(),
            "rewards_chosen_mean": chosen_rewards.mean().item(),
            "rewards_rejected_mean": rejected_rewards.mean().item(),
        }

        return loss, metrics
