"""
Reward model type registry.

Maps configuration strings to the appropriate model class and dataset builder.
NeMo Aligner supports two reward model types:

- binary_ranking: Pairwise comparison with Bradley-Terry loss (InstructGPT-style)
- regression: Multi-attribute numeric labels with MSE loss

Reference: nemo_aligner/models/nlp/gpt/reward_model_classes.py
"""

import enum
from typing import Any, Dict, Tuple, Type


class RewardModelType(enum.Enum):
    """Supported reward model architectures."""

    BINARY_RANKING = "binary_ranking"
    REGRESSION = "regression"


# Lazy imports to avoid circular dependencies. The dict is populated
# after the model classes are defined; here we use string references
# that are resolved at runtime by the training script.
REWARD_MODEL_CLASS_DICT: Dict[RewardModelType, str] = {
    RewardModelType.BINARY_RANKING: "src.models.reward_model.MegatronGPTRewardModel",
    RewardModelType.REGRESSION: "src.models.regression_reward_model.MegatronGPTRegressionRewardModel",
}


def get_reward_model_type(type_str: str) -> RewardModelType:
    """Convert a config string to RewardModelType enum.

    Args:
        type_str: One of "binary_ranking" or "regression".

    Returns:
        Corresponding RewardModelType enum value.

    Raises:
        ValueError: If type_str is not a recognized reward model type.
    """
    try:
        return RewardModelType(type_str)
    except ValueError:
        valid = [t.value for t in RewardModelType]
        raise ValueError(
            f"Unknown reward model type '{type_str}'. Must be one of: {valid}"
        )
