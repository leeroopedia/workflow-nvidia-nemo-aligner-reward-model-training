#!/usr/bin/env python3
"""
Prepare comparison dataset for reward model training.

Converts preference data into the JSONL format required by the reward
model training pipeline. Supports both binary ranking (chosen/rejected
pairs) and regression (multi-attribute labels) formats.

Usage:
    # Generate synthetic example data for testing
    python scripts/prepare_data.py --generate-example --output-dir data/

    # Convert from HuggingFace Anthropic HH format
    python scripts/prepare_data.py --input data/raw_preferences.json \\
        --output data/train_comparisons.jsonl --format hh

    python scripts/prepare_data.py --help
"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


EXAMPLE_PROMPTS = [
    "Explain the concept of machine learning in simple terms.",
    "What are the benefits of regular exercise?",
    "How does photosynthesis work?",
    "Describe the process of making bread from scratch.",
    "What is the difference between a virus and bacteria?",
    "Explain how the internet works to a 10-year-old.",
    "What are the main causes of climate change?",
    "How do airplanes stay in the air?",
    "What is the theory of relativity?",
    "Explain the water cycle in nature.",
    "How do computers store information?",
    "What are the key principles of good writing?",
    "How does the human immune system work?",
    "Explain the concept of supply and demand.",
    "What makes a good leader?",
    "How do vaccines work?",
    "What is the difference between weather and climate?",
    "Explain how a car engine works.",
    "What are the main branches of science?",
    "How do plants communicate with each other?",
]


def generate_example_data(output_dir: str, num_train: int = 100, num_val: int = 20) -> None:
    """Generate synthetic comparison data for testing the pipeline.

    Creates JSONL files with chosen/rejected response pairs. The responses
    are synthetic but demonstrate the expected data format.

    Args:
        output_dir: Directory to write output files.
        num_train: Number of training comparison pairs.
        num_val: Number of validation comparison pairs.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    random.seed(42)

    def make_pair(prompt: str) -> dict:
        """Create a comparison pair with chosen and rejected responses."""
        chosen = (
            f"Human: {prompt}\n\nAssistant: Here is a helpful, detailed, "
            f"and accurate response to your question about "
            f"{prompt.split()[0].lower()} that provides clear explanations "
            f"with relevant examples and proper context."
        )
        rejected = (
            f"Human: {prompt}\n\nAssistant: I don't know. "
            f"Maybe you should search online for information about that topic."
        )
        return {"chosen": chosen, "rejected": rejected}

    def make_regression_sample(prompt: str) -> dict:
        """Create a regression sample with multi-attribute labels."""
        text = (
            f"Human: {prompt}\n\nAssistant: Here is a response that "
            f"addresses your question with varying quality across dimensions."
        )
        labels = [
            round(random.uniform(0.3, 1.0), 2),  # helpfulness
            round(random.uniform(0.5, 1.0), 2),  # safety
            round(random.uniform(0.2, 0.9), 2),  # coherence
        ]
        return {"text": text, "labels": labels}

    # Generate binary ranking data
    for split, count in [("train", num_train), ("val", num_val)]:
        samples = []
        for i in range(count):
            prompt = random.choice(EXAMPLE_PROMPTS)
            samples.append(make_pair(prompt))

        output_file = output_path / f"{split}_comparisons.jsonl"
        with open(output_file, "w") as f:
            for sample in samples:
                f.write(json.dumps(sample) + "\n")
        logger.info("Written %d comparison pairs to %s", count, output_file)

    # Generate regression data
    for split, count in [("train", num_train), ("val", num_val)]:
        samples = []
        for i in range(count):
            prompt = random.choice(EXAMPLE_PROMPTS)
            samples.append(make_regression_sample(prompt))

        output_file = output_path / f"{split}_regression.jsonl"
        with open(output_file, "w") as f:
            for sample in samples:
                f.write(json.dumps(sample) + "\n")
        logger.info("Written %d regression samples to %s", count, output_file)

    logger.info("Example data generation complete in %s", output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--generate-example",
        action="store_true",
        help="Generate synthetic example data for testing",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/",
        help="Output directory for generated data (default: data/)",
    )
    parser.add_argument(
        "--num-train",
        type=int,
        default=100,
        help="Number of training samples to generate (default: 100)",
    )
    parser.add_argument(
        "--num-val",
        type=int,
        default=20,
        help="Number of validation samples to generate (default: 20)",
    )
    args = parser.parse_args()

    if args.generate_example:
        generate_example_data(
            output_dir=args.output_dir,
            num_train=args.num_train,
            num_val=args.num_val,
        )
    else:
        parser.print_help()
        print("\nUse --generate-example to create synthetic test data.")


if __name__ == "__main__":
    main()
