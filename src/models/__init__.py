"""Reward model architectures for binary ranking and regression."""

from src.models.reward_model_types import RewardModelType, REWARD_MODEL_CLASS_DICT
from src.models.reward_model import MegatronGPTRewardModel
from src.models.regression_reward_model import MegatronGPTRegressionRewardModel
from src.models.reward_head import RewardModelHead

__all__ = [
    "RewardModelType",
    "REWARD_MODEL_CLASS_DICT",
    "MegatronGPTRewardModel",
    "MegatronGPTRegressionRewardModel",
    "RewardModelHead",
]
