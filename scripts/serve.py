#!/usr/bin/env python3
"""
Serve a trained reward model via PyTriton HTTP server.

Launches an inference server that accepts text or token inputs and
returns reward scores. This server is used by RLHF training pipelines
(PPO, REINFORCE) to obtain reward signals for generated responses.

Usage:
    python scripts/serve.py --checkpoint results/best_model.pt

    python scripts/serve.py --checkpoint results/best_model.pt \\
        --port 5555 --model-name reward_model

    python scripts/serve.py --help

The server exposes an HTTP endpoint:
    POST http://localhost:{port}/v2/models/{model_name}/infer
"""

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch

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
        help="Path to trained reward model checkpoint (.pt file)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default_inference.yaml",
        help="Path to inference configuration YAML file",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5555,
        help="HTTP port for the inference server (default: 5555)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="reward_model",
        help="Triton model name (default: reward_model)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Inference micro-batch size (default: 2)",
    )
    args = parser.parse_args()

    if not Path(args.checkpoint).exists():
        logger.error("Checkpoint not found: %s", args.checkpoint)
        sys.exit(1)

    # Load model
    logger.info("Loading reward model from: %s", args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")

    from scripts.train import SimpleTokenizer, SimpleGPTBackbone
    from src.models.reward_model import MegatronGPTRewardModel

    tokenizer = SimpleTokenizer()
    backbone = SimpleGPTBackbone(
        vocab_size=50257, hidden_size=256, num_layers=2, seq_length=4096
    )
    model = MegatronGPTRewardModel(backbone=backbone, hidden_size=256)

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    # Freeze model parameters
    for param in model.parameters():
        param.requires_grad = False
    logger.info("Model loaded and frozen on %s", device)

    # Create tokenization function
    def tokenize_func(sentences):
        """Tokenize a list of sentences for inference."""
        max_len = 4096
        all_tokens = []
        all_lengths = []
        for text in sentences:
            tokens = tokenizer.encode(text)[:max_len]
            all_lengths.append(len(tokens))
            tokens += [tokenizer.eos_id] * (max_len - len(tokens))
            all_tokens.append(tokens)

        return {
            "input_ids": torch.tensor(all_tokens, dtype=torch.long),
            "lengths": torch.tensor(all_lengths, dtype=torch.long),
        }

    # Create inference function
    def infer_fn(tokens, lengths):
        """Run reward model inference."""
        return model.infer(tokens, lengths)

    # Launch server
    from src.serving.reward_server import RewardModelServer

    server = RewardModelServer(
        infer_fn=infer_fn,
        tokenize_func=tokenize_func,
        model_name=args.model_name,
        port=args.port,
        inference_micro_batch_size=args.batch_size,
        model_forward_micro_batch_size=args.batch_size,
    )

    logger.info("Launching reward model server...")
    server.run_server()


if __name__ == "__main__":
    main()
