"""Tests for the supervised trainer."""

import json
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.builders import build_dataloader
from src.data.dataset import RewardModelDataset
from src.models.reward_model import MegatronGPTRewardModel
from src.training.supervised_trainer import SupervisedTrainer


class SimpleBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(100, 32)

    def forward(self, input_ids, position_ids=None, attention_mask=None):
        return self.embedding(input_ids)


class SimpleTokenizer:
    def __init__(self):
        self.eos_id = 0

    def encode(self, text):
        return [hash(w) % 99 + 1 for w in text.split()] or [self.eos_id]


@pytest.fixture
def data_file():
    data = [
        {"chosen": "Good response with detail", "rejected": "Bad"},
        {"chosen": "Another helpful answer here", "rejected": "No idea"},
        {"chosen": "Clear and informative reply", "rejected": "Whatever"},
        {"chosen": "Well structured response text", "rejected": "Nah"},
    ]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        for item in data:
            f.write(json.dumps(item) + "\n")
        return f.name


@pytest.fixture
def trainer_setup(data_file):
    tokenizer = SimpleTokenizer()
    backbone = SimpleBackbone()
    model = MegatronGPTRewardModel(backbone=backbone, hidden_size=32)

    dataset = RewardModelDataset(
        data_path=data_file, tokenizer=tokenizer, seq_length=16
    )
    dataloader = build_dataloader(
        dataset=dataset,
        micro_batch_size=2,
        global_batch_size=2,
        use_random_sampler=True,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = SupervisedTrainer(
            model=model,
            optimizer=optimizer,
            train_dataloader=dataloader,
            val_dataloader=dataloader,
            max_epochs=1,
            max_steps=4,
            val_check_interval=2,
            save_interval=2,
            save_dir=tmpdir,
        )
        yield trainer, tmpdir


class TestSupervisedTrainer:
    def test_train_single_step(self, trainer_setup):
        trainer, _ = trainer_setup
        batch = next(iter(trainer.train_dataloader))
        metrics = trainer.train_single_step(batch)
        assert "loss" in metrics
        assert trainer.global_step == 1

    def test_fit(self, trainer_setup):
        trainer, tmpdir = trainer_setup
        results = trainer.fit()
        assert results["global_step"] > 0
        assert results["consumed_samples"] > 0
        # Check checkpoint was saved
        checkpoints = list(Path(tmpdir).glob("*.pt"))
        assert len(checkpoints) > 0

    def test_state_dict(self, trainer_setup):
        trainer, _ = trainer_setup
        state = trainer.state_dict()
        assert "step" in state
        assert "consumed_samples" in state
        assert "epoch" in state

    def test_save_and_load_checkpoint(self, trainer_setup):
        trainer, tmpdir = trainer_setup
        # Train a few steps
        batch = next(iter(trainer.train_dataloader))
        trainer.train_single_step(batch)
        trainer.train_single_step(batch)

        # Save
        path = trainer.save_checkpoint()
        saved_step = trainer.global_step

        # Reset and load
        trainer.global_step = 0
        trainer.consumed_samples = 0
        trainer.load_checkpoint(path)
        assert trainer.global_step == saved_step
