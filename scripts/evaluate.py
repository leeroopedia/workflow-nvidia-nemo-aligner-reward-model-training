#!/usr/bin/env python3
"""
Evaluate a trained reward model on validation data.

Loads a trained reward model checkpoint and runs evaluation on a
validation dataset, reporting accuracy, loss, and reward statistics.

Usage:
    python scripts/evaluate.py --checkpoint results/best_model.pt \\
        --data data/val_comparisons.jsonl

    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.data.builders import build_dataloader
from src.data.dataset import RewardModelDataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained model checkpoint (.pt file)",
    )
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to validation JSONL file",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Evaluation batch size (default: 2)",
    )
    parser.add_argument(
        "--seq-length",
        type=int,
        default=4096,
        help="Maximum sequence length (default: 4096)",
    )
    args = parser.parse_args()

    if not Path(args.checkpoint).exists():
        logger.error("Checkpoint not found: %s", args.checkpoint)
        sys.exit(1)
    if not Path(args.data).exists():
        logger.error("Data file not found: %s", args.data)
        sys.exit(1)

    logger.info("Loading checkpoint: %s", args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")

    # Reconstruct model (in production, model config would be stored in checkpoint)
    from scripts.train import SimpleTokenizer, SimpleGPTBackbone
    from src.models.reward_model import MegatronGPTRewardModel

    tokenizer = SimpleTokenizer()
    backbone = SimpleGPTBackbone(
        vocab_size=50257, hidden_size=256, num_layers=2, seq_length=args.seq_length
    )
    model = MegatronGPTRewardModel(backbone=backbone, hidden_size=256)

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    logger.info("Model loaded")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    # Build evaluation dataset
    logger.info("Loading evaluation data: %s", args.data)
    dataset = RewardModelDataset(
        data_path=args.data,
        tokenizer=tokenizer,
        seq_length=args.seq_length,
    )
    dataloader = build_dataloader(
        dataset=dataset,
        micro_batch_size=args.batch_size,
        global_batch_size=args.batch_size,
        use_random_sampler=False,
        drop_last=False,
    )

    # Run evaluation
    total_loss = 0.0
    total_acc = 0.0
    total_chosen_reward = 0.0
    total_rejected_reward = 0.0
    num_batches = 0

    logger.info("Running evaluation on %d samples...", len(dataset))

    with torch.no_grad():
        for batch in dataloader:
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            loss, metrics = model.get_loss_and_metrics(batch, forward_only=True)

            total_loss += metrics["loss"]
            total_acc += metrics["acc"]
            total_chosen_reward += metrics["rewards_chosen_mean"]
            total_rejected_reward += metrics["rewards_rejected_mean"]
            num_batches += 1

    if num_batches > 0:
        avg_loss = total_loss / num_batches
        avg_acc = total_acc / num_batches
        avg_chosen = total_chosen_reward / num_batches
        avg_rejected = total_rejected_reward / num_batches
    else:
        avg_loss = avg_acc = avg_chosen = avg_rejected = 0.0

    logger.info("=" * 50)
    logger.info("Evaluation Results")
    logger.info("=" * 50)
    logger.info("  Samples:              %d", len(dataset))
    logger.info("  Average Loss:         %.4f", avg_loss)
    logger.info("  Accuracy:             %.4f (%.1f%%)", avg_acc, avg_acc * 100)
    logger.info("  Chosen Reward Mean:   %.4f", avg_chosen)
    logger.info("  Rejected Reward Mean: %.4f", avg_rejected)
    logger.info("  Reward Margin:        %.4f", avg_chosen - avg_rejected)
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
