"""Tests for reward model dataset implementations."""

import json
import tempfile
from pathlib import Path

import pytest
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import RewardModelDataset, RegressionRewardModelDataset


class SimpleTokenizer:
    """Minimal tokenizer for tests."""

    def __init__(self):
        self.eos_id = 0

    def encode(self, text: str) -> list:
        return [hash(w) % 1000 + 1 for w in text.split()] or [self.eos_id]


@pytest.fixture
def tokenizer():
    return SimpleTokenizer()


@pytest.fixture
def comparison_data_file():
    """Create a temporary JSONL file with comparison pairs."""
    data = [
        {"chosen": "This is a good response", "rejected": "Bad response"},
        {"chosen": "Another good answer with detail", "rejected": "No"},
        {"chosen": "Helpful and informative reply", "rejected": "I don't know"},
    ]
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", delete=False
    ) as f:
        for item in data:
            f.write(json.dumps(item) + "\n")
        return f.name


@pytest.fixture
def regression_data_file():
    """Create a temporary JSONL file with regression data."""
    data = [
        {"text": "A good response", "labels": [0.8, 0.9, 0.7]},
        {"text": "An average response", "labels": [0.5, 0.6, 0.4]},
        {"text": "A poor response", "labels": [0.2, 0.3, 0.1]},
    ]
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", delete=False
    ) as f:
        for item in data:
            f.write(json.dumps(item) + "\n")
        return f.name


class TestRewardModelDataset:
    def test_load_comparison_data(self, comparison_data_file, tokenizer):
        dataset = RewardModelDataset(
            data_path=comparison_data_file,
            tokenizer=tokenizer,
            seq_length=32,
        )
        assert len(dataset) == 3

    def test_getitem_returns_expected_keys(self, comparison_data_file, tokenizer):
        dataset = RewardModelDataset(
            data_path=comparison_data_file,
            tokenizer=tokenizer,
            seq_length=32,
        )
        sample = dataset[0]
        assert "chosen" in sample
        assert "rejected" in sample
        assert "chosen_length" in sample
        assert "rejected_length" in sample

    def test_output_shapes(self, comparison_data_file, tokenizer):
        seq_length = 32
        dataset = RewardModelDataset(
            data_path=comparison_data_file,
            tokenizer=tokenizer,
            seq_length=seq_length,
        )
        sample = dataset[0]
        assert sample["chosen"].shape == (seq_length,)
        assert sample["rejected"].shape == (seq_length,)
        assert sample["chosen_length"].dim() == 0
        assert sample["rejected_length"].dim() == 0

    def test_padding(self, comparison_data_file, tokenizer):
        dataset = RewardModelDataset(
            data_path=comparison_data_file,
            tokenizer=tokenizer,
            seq_length=64,
        )
        sample = dataset[0]
        # Sequence should be padded to seq_length
        assert sample["chosen"].shape[0] == 64

    def test_file_not_found(self, tokenizer):
        with pytest.raises(FileNotFoundError):
            RewardModelDataset(
                data_path="/nonexistent/path.jsonl",
                tokenizer=tokenizer,
            )


class TestRegressionRewardModelDataset:
    def test_load_regression_data(self, regression_data_file, tokenizer):
        dataset = RegressionRewardModelDataset(
            data_path=regression_data_file,
            tokenizer=tokenizer,
            seq_length=32,
            num_attributes=3,
        )
        assert len(dataset) == 3

    def test_getitem_returns_expected_keys(self, regression_data_file, tokenizer):
        dataset = RegressionRewardModelDataset(
            data_path=regression_data_file,
            tokenizer=tokenizer,
            seq_length=32,
            num_attributes=3,
        )
        sample = dataset[0]
        assert "inputs" in sample
        assert "lengths" in sample
        assert "labels" in sample

    def test_label_shape(self, regression_data_file, tokenizer):
        dataset = RegressionRewardModelDataset(
            data_path=regression_data_file,
            tokenizer=tokenizer,
            seq_length=32,
            num_attributes=3,
        )
        sample = dataset[0]
        assert sample["labels"].shape == (3,)
        assert sample["labels"].dtype == torch.float32
