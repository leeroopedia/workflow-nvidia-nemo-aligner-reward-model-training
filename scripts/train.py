#!/usr/bin/env python3
"""
Train a reward model from human preference comparison data.

This is the main entry point for reward model training. It supports both
binary ranking (Bradley-Terry pairwise loss) and regression (MSE loss)
reward model types.

Usage:
    # Binary ranking reward model (default)
    python scripts/train.py --config config/default_training.yaml

    # Regression reward model
    python scripts/train.py --config config/experiments/regression_example.yaml

    # Override parameters via CLI
    python scripts/train.py --config config/default_training.yaml \\
        --model.micro_batch_size 4 \\
        --trainer.rm.max_steps 500

    # Show help
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.data.builders import (
    build_dataloader,
    build_train_valid_test_rm_datasets,
    build_train_valid_test_regression_rm_datasets,
)
from src.models.reward_model import MegatronGPTRewardModel
from src.models.regression_reward_model import MegatronGPTRegressionRewardModel
from src.models.reward_model_types import RewardModelType, get_reward_model_type
from src.training.supervised_trainer import SupervisedTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


class SimpleTokenizer:
    """Minimal tokenizer for demonstration purposes.

    In production, this would be replaced by the NeMo/HuggingFace tokenizer
    loaded from the pretrained model checkpoint.
    """

    def __init__(self, vocab_size: int = 50257) -> None:
        self.vocab_size = vocab_size
        self.eos_id = 0

    def encode(self, text: str) -> list:
        """Encode text to token IDs (hash-based for demonstration)."""
        tokens = []
        for word in text.split():
            token_id = hash(word) % (self.vocab_size - 1) + 1
            tokens.append(token_id)
        return tokens if tokens else [self.eos_id]


class SimpleGPTBackbone(torch.nn.Module):
    """Minimal transformer backbone for demonstration.

    In production, this would be the full Megatron-GPT model loaded
    from a .nemo checkpoint via load_from_nemo().
    """

    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int, seq_length: int) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, hidden_size)
        self.layers = torch.nn.ModuleList(
            [
                torch.nn.TransformerEncoderLayer(
                    d_model=hidden_size,
                    nhead=8,
                    dim_feedforward=hidden_size * 4,
                    batch_first=True,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        hidden = self.embedding(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        return hidden


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def apply_cli_overrides(cfg: dict, overrides: list) -> dict:
    """Apply dot-notation CLI overrides to the config.

    Example: --model.micro_batch_size 4 sets cfg["model"]["micro_batch_size"] = 4
    """
    i = 0
    while i < len(overrides):
        key = overrides[i].lstrip("-")
        if i + 1 < len(overrides) and not overrides[i + 1].startswith("--"):
            value = overrides[i + 1]
            # Try to parse as int, float, or bool
            try:
                value = int(value)
            except ValueError:
                try:
                    value = float(value)
                except ValueError:
                    if value.lower() in ("true", "false"):
                        value = value.lower() == "true"

            parts = key.split(".")
            d = cfg
            for part in parts[:-1]:
                d = d.setdefault(part, {})
            d[parts[-1]] = value
            i += 2
        else:
            i += 1

    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default_training.yaml",
        help="Path to training configuration YAML file",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )

    args, unknown = parser.parse_known_args()

    # Load and apply configuration
    cfg = load_config(args.config)
    if unknown:
        cfg = apply_cli_overrides(cfg, unknown)

    model_cfg = cfg.get("model", {})
    trainer_cfg = cfg.get("trainer", {}).get("rm", {})

    # --- Step 1: Determine reward model type ---
    rm_type_str = model_cfg.get("reward_model_type", "binary_ranking")
    rm_type = get_reward_model_type(rm_type_str)
    logger.info("Reward model type: %s", rm_type.value)

    # --- Step 2: Create tokenizer and backbone ---
    # In production, these come from the pretrained .nemo checkpoint
    vocab_size = 50257
    hidden_size = 256  # Small for demonstration
    num_layers = 2
    seq_length = model_cfg.get("encoder_seq_length", 4096)

    tokenizer = SimpleTokenizer(vocab_size=vocab_size)
    backbone = SimpleGPTBackbone(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        seq_length=seq_length,
    )

    # --- Step 3: Create reward model ---
    if rm_type == RewardModelType.BINARY_RANKING:
        model = MegatronGPTRewardModel(
            backbone=backbone,
            hidden_size=hidden_size,
            output_sequence=model_cfg.get("output_sequence", False),
            use_avg_pool=model_cfg.get("use_avg_pool", False),
        )
        dataset_builder = build_train_valid_test_rm_datasets
    else:
        regression_cfg = model_cfg.get("regression", {})
        model = MegatronGPTRegressionRewardModel(
            backbone=backbone,
            hidden_size=hidden_size,
            num_attributes=regression_cfg.get("num_attributes", 1),
            loss_func=regression_cfg.get("loss_func", "regression"),
            loss_mask_val=regression_cfg.get("loss_mask_val", -100.0),
            output_sequence=model_cfg.get("output_sequence", False),
            use_avg_pool=model_cfg.get("use_avg_pool", False),
        )
        dataset_builder = build_train_valid_test_regression_rm_datasets

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    logger.info("Model created on %s", device)

    # --- Step 4: Build datasets ---
    data_cfg = model_cfg.get("data", {})
    data_prefix = data_cfg.get("data_prefix", {})

    # Resolve data_dir references
    data_dir = cfg.get("data_dir", "./data")
    for split_key in ("train", "validation", "test"):
        if split_key in data_prefix:
            data_prefix[split_key] = [
                p.replace("${data_dir}", data_dir) for p in data_prefix[split_key]
            ]

    extra_kwargs = {}
    if rm_type == RewardModelType.REGRESSION:
        regression_cfg = model_cfg.get("regression", {})
        extra_kwargs["num_attributes"] = regression_cfg.get("num_attributes", 1)
        extra_kwargs["loss_mask_val"] = regression_cfg.get("loss_mask_val", -100.0)

    train_ds, val_ds, test_ds = dataset_builder(
        data_prefix=data_prefix,
        tokenizer=tokenizer,
        seq_length=seq_length,
        **extra_kwargs,
    )

    micro_batch_size = model_cfg.get("micro_batch_size", 2)
    global_batch_size = model_cfg.get("global_batch_size", 64)

    train_dataloader = None
    if train_ds is not None:
        train_dataloader = build_dataloader(
            dataset=train_ds,
            micro_batch_size=micro_batch_size,
            global_batch_size=global_batch_size,
            use_random_sampler=trainer_cfg.get("train_random_sampler", True),
        )

    val_dataloader = None
    if val_ds is not None:
        val_dataloader = build_dataloader(
            dataset=val_ds,
            micro_batch_size=micro_batch_size,
            global_batch_size=global_batch_size,
            use_random_sampler=False,
        )

    # --- Step 5: Create optimizer and scheduler ---
    optim_cfg = model_cfg.get("optim", {})
    optimizer = AdamW(
        model.parameters(),
        lr=optim_cfg.get("lr", 9e-6),
        weight_decay=optim_cfg.get("weight_decay", 0.1),
        betas=tuple(optim_cfg.get("betas", [0.9, 0.98])),
    )

    sched_cfg = optim_cfg.get("sched", {})
    total_steps = trainer_cfg.get("max_steps", -1)
    if total_steps <= 0 and train_dataloader is not None:
        total_steps = len(train_dataloader) * trainer_cfg.get("max_epochs", 1)

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(total_steps, 1),
        eta_min=sched_cfg.get("min_lr", 9e-7),
    )

    # --- Step 6: Create trainer and run ---
    exp_cfg = cfg.get("exp_manager", {})
    save_dir = exp_cfg.get("explicit_log_dir", "./results")

    trainer = SupervisedTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        max_epochs=trainer_cfg.get("max_epochs", 1),
        max_steps=trainer_cfg.get("max_steps", -1),
        val_check_interval=trainer_cfg.get("val_check_interval", 100),
        save_interval=trainer_cfg.get("save_interval", 100),
        gradient_clip_val=trainer_cfg.get("gradient_clip_val", 1.0),
        save_dir=save_dir,
    )

    if args.resume_from:
        trainer.load_checkpoint(args.resume_from)

    logger.info("Starting reward model training...")
    results = trainer.fit()

    logger.info("Training complete!")
    logger.info("  Steps: %d", results["global_step"])
    logger.info("  Samples consumed: %d", results["consumed_samples"])
    logger.info("  Best validation loss: %.4f", results["best_val_loss"])
    logger.info("  Checkpoints saved to: %s", save_dir)


if __name__ == "__main__":
    main()
