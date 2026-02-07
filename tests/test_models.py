"""Tests for reward model architectures."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.reward_head import RewardModelHead
from src.models.reward_model import MegatronGPTRewardModel
from src.models.regression_reward_model import MegatronGPTRegressionRewardModel
from src.models.reward_model_types import RewardModelType, get_reward_model_type


class SimpleBackbone(nn.Module):
    """Minimal backbone for testing."""

    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(100, hidden_size)

    def forward(self, input_ids, position_ids=None, attention_mask=None):
        return self.embedding(input_ids)


class TestRewardModelHead:
    def test_last_token_pooling(self):
        head = RewardModelHead(input_size=64, output_size=1)
        hidden = torch.randn(2, 10, 64)
        lengths = torch.tensor([5, 8])
        output = head(hidden, lengths)
        assert output.shape == (2, 1)

    def test_avg_pool(self):
        head = RewardModelHead(input_size=64, output_size=1, use_avg_pool=True)
        hidden = torch.randn(2, 10, 64)
        lengths = torch.tensor([5, 8])
        output = head(hidden, lengths)
        assert output.shape == (2, 1)

    def test_multi_attribute(self):
        head = RewardModelHead(input_size=64, output_size=3)
        hidden = torch.randn(2, 10, 64)
        lengths = torch.tensor([5, 8])
        output = head(hidden, lengths)
        assert output.shape == (2, 3)

    def test_sequence_output(self):
        head = RewardModelHead(input_size=64, output_size=1, output_sequence=True)
        hidden = torch.randn(2, 10, 64)
        lengths = torch.tensor([5, 8])
        output = head(hidden, lengths)
        assert output.shape == (2, 10, 1)

    def test_merge_attributes(self):
        head = RewardModelHead(
            input_size=64, output_size=3, merge_attributes=True
        )
        hidden = torch.randn(2, 10, 64)
        lengths = torch.tensor([5, 8])
        output = head(hidden, lengths)
        assert output.shape == (2, 1)


class TestMegatronGPTRewardModel:
    @pytest.fixture
    def model(self):
        backbone = SimpleBackbone(hidden_size=64)
        return MegatronGPTRewardModel(backbone=backbone, hidden_size=64)

    def test_forward(self, model):
        input_ids = torch.randint(0, 100, (2, 10))
        lengths = torch.tensor([5, 8])
        output = model(input_ids, lengths)
        assert output.shape == (2, 1)

    def test_get_loss_and_metrics(self, model):
        batch = {
            "chosen": torch.randint(0, 100, (2, 10)),
            "rejected": torch.randint(0, 100, (2, 10)),
            "chosen_length": torch.tensor([5, 8]),
            "rejected_length": torch.tensor([6, 7]),
        }
        loss, metrics = model.get_loss_and_metrics(batch, forward_only=False)
        assert loss.dim() == 0  # scalar
        assert "loss" in metrics
        assert "acc" in metrics
        assert "rewards_chosen_mean" in metrics
        assert "rewards_rejected_mean" in metrics

    def test_infer(self, model):
        input_ids = torch.randint(0, 100, (3, 10))
        lengths = torch.tensor([5, 8, 10])
        rewards = model.infer(input_ids, lengths)
        assert rewards.shape == (3, 1)


class TestRegressionRewardModel:
    @pytest.fixture
    def model(self):
        backbone = SimpleBackbone(hidden_size=64)
        return MegatronGPTRegressionRewardModel(
            backbone=backbone,
            hidden_size=64,
            num_attributes=3,
            loss_func="regression",
        )

    def test_forward(self, model):
        input_ids = torch.randint(0, 100, (2, 10))
        lengths = torch.tensor([5, 8])
        output = model(input_ids, lengths)
        assert output.shape == (2, 3)

    def test_regression_loss(self, model):
        batch = {
            "inputs": torch.randint(0, 100, (2, 10)),
            "lengths": torch.tensor([5, 8]),
            "labels": torch.randn(2, 3),
        }
        loss, metrics = model.get_loss_and_metrics(batch, forward_only=False)
        assert loss.dim() == 0
        assert "loss" in metrics

    def test_unsupported_loss(self):
        backbone = SimpleBackbone(hidden_size=64)
        with pytest.raises(ValueError, match="Unsupported loss function"):
            MegatronGPTRegressionRewardModel(
                backbone=backbone,
                hidden_size=64,
                loss_func="invalid_loss",
            )


class TestRewardModelTypes:
    def test_binary_ranking(self):
        rm_type = get_reward_model_type("binary_ranking")
        assert rm_type == RewardModelType.BINARY_RANKING

    def test_regression(self):
        rm_type = get_reward_model_type("regression")
        assert rm_type == RewardModelType.REGRESSION

    def test_invalid_type(self):
        with pytest.raises(ValueError, match="Unknown reward model type"):
            get_reward_model_type("invalid_type")
