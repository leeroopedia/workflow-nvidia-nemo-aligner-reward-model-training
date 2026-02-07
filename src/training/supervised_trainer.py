"""
Supervised training loop for reward model optimization.

Implements the training loop that iterates over comparison data, computes
the reward model loss, and updates model parameters. Supports validation,
checkpointing, and gradient clipping.

This is a simplified version of NeMo Aligner's SupervisedTrainer that
demonstrates the core training workflow without the full Megatron-LM
distributed training infrastructure.

Reference: nemo_aligner/algorithms/supervised.py
"""

import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


class SupervisedTrainer:
    """Supervised training loop for reward models.

    Orchestrates the training process: iterating over batches, computing
    loss via the model's get_loss_and_metrics(), updating parameters,
    running validation, and saving checkpoints.

    Args:
        model: Reward model with get_loss_and_metrics() method.
        optimizer: PyTorch optimizer.
        scheduler: Learning rate scheduler (optional).
        train_dataloader: Training data loader.
        val_dataloader: Validation data loader (or dict of loaders).
        max_epochs: Maximum number of training epochs.
        max_steps: Maximum number of training steps (-1 for unlimited).
        val_check_interval: Validate every N steps.
        save_interval: Save checkpoint every N steps.
        gradient_clip_val: Maximum gradient norm for clipping.
        save_dir: Directory for saving checkpoints.
        logger_fn: Optional function for logging metrics.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: Optimizer,
        scheduler: Optional[_LRScheduler] = None,
        train_dataloader: Optional[DataLoader] = None,
        val_dataloader: Optional[Union[DataLoader, Dict[str, DataLoader]]] = None,
        max_epochs: int = 1,
        max_steps: int = -1,
        val_check_interval: int = 100,
        save_interval: int = 100,
        gradient_clip_val: float = 1.0,
        save_dir: str = "./checkpoints",
        logger_fn: Optional[Callable] = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_dataloader = train_dataloader

        # Normalize val_dataloader to dict
        if isinstance(val_dataloader, DataLoader):
            self.val_dataloaders = {"validation": val_dataloader}
        elif isinstance(val_dataloader, dict):
            self.val_dataloaders = val_dataloader
        else:
            self.val_dataloaders = {}

        self.max_epochs = max_epochs
        self.max_steps = max_steps
        self.val_check_interval = val_check_interval
        self.save_interval = save_interval
        self.gradient_clip_val = gradient_clip_val
        self.save_dir = Path(save_dir)
        self.logger_fn = logger_fn

        self.global_step = 0
        self.consumed_samples = 0
        self.epoch = 0

    def train_single_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Execute a single training step.

        Args:
            batch: Training batch dict.

        Returns:
            Dict of training metrics for this step.
        """
        self.model.train()
        self.optimizer.zero_grad()

        loss, metrics = self.model.get_loss_and_metrics(batch, forward_only=False)

        loss.backward()

        if self.gradient_clip_val > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.gradient_clip_val
            )

        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        self.global_step += 1
        batch_size = next(iter(batch.values())).shape[0]
        self.consumed_samples += batch_size

        return metrics

    def run_validation(self) -> Tuple[float, Dict[str, Dict[str, float]]]:
        """Run validation on all validation dataloaders.

        Returns:
            Tuple of (average_loss, per_dataset_metrics).
        """
        self.model.eval()
        all_metrics: Dict[str, Dict[str, float]] = {}
        total_loss = 0.0
        num_datasets = 0

        for name, dataloader in self.val_dataloaders.items():
            dataset_loss = 0.0
            dataset_metrics: Dict[str, float] = {}
            num_batches = 0

            for batch in dataloader:
                # Move batch to model device
                if torch.cuda.is_available():
                    batch = {
                        k: v.cuda() if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()
                    }

                with torch.no_grad():
                    loss, metrics = self.model.get_loss_and_metrics(
                        batch, forward_only=True
                    )

                dataset_loss += loss.item()
                for k, v in metrics.items():
                    dataset_metrics[k] = dataset_metrics.get(k, 0.0) + v
                num_batches += 1

            if num_batches > 0:
                dataset_loss /= num_batches
                dataset_metrics = {
                    k: v / num_batches for k, v in dataset_metrics.items()
                }

            all_metrics[name] = dataset_metrics
            total_loss += dataset_loss
            num_datasets += 1

            logger.info(
                "Validation [%s]: loss=%.4f, metrics=%s",
                name,
                dataset_loss,
                {k: f"{v:.4f}" for k, v in dataset_metrics.items()},
            )

        avg_loss = total_loss / max(num_datasets, 1)
        return avg_loss, all_metrics

    def save_checkpoint(self, path: Optional[str] = None) -> str:
        """Save model checkpoint and trainer state.

        Args:
            path: Optional explicit path. If None, auto-generates from step.

        Returns:
            Path where checkpoint was saved.
        """
        if path is None:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            path = str(
                self.save_dir
                / f"reward_model_step{self.global_step}_consumed{self.consumed_samples}.pt"
            )

        state = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "trainer_state": self.state_dict(),
        }
        if self.scheduler is not None:
            state["scheduler_state_dict"] = self.scheduler.state_dict()

        torch.save(state, path)
        logger.info("Checkpoint saved: %s", path)
        return path

    def load_checkpoint(self, path: str) -> None:
        """Load model checkpoint and trainer state.

        Args:
            path: Path to checkpoint file.
        """
        state = torch.load(path, map_location="cpu")
        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])

        if self.scheduler is not None and "scheduler_state_dict" in state:
            self.scheduler.load_state_dict(state["scheduler_state_dict"])

        trainer_state = state.get("trainer_state", {})
        self.global_step = trainer_state.get("step", 0)
        self.consumed_samples = trainer_state.get("consumed_samples", 0)
        self.epoch = trainer_state.get("epoch", 0)

        logger.info(
            "Checkpoint loaded from %s (step=%d, epoch=%d)",
            path,
            self.global_step,
            self.epoch,
        )

    def state_dict(self) -> Dict[str, Any]:
        """Return trainer state for checkpointing."""
        return {
            "step": self.global_step,
            "consumed_samples": self.consumed_samples,
            "epoch": self.epoch,
        }

    def fit(self) -> Dict[str, Any]:
        """Run the full training loop.

        Returns:
            Dict with final training statistics.
        """
        logger.info(
            "Starting training: max_epochs=%d, max_steps=%d, "
            "val_check_interval=%d, save_interval=%d",
            self.max_epochs,
            self.max_steps,
            self.val_check_interval,
            self.save_interval,
        )

        start_time = time.time()
        best_val_loss = float("inf")
        training_complete = False

        for epoch in range(self.epoch, self.max_epochs):
            self.epoch = epoch
            logger.info("=== Epoch %d/%d ===", epoch + 1, self.max_epochs)

            for batch_idx, batch in enumerate(self.train_dataloader):
                # Move batch to GPU if available
                if torch.cuda.is_available():
                    batch = {
                        k: v.cuda() if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()
                    }

                metrics = self.train_single_step(batch)

                if self.global_step % 10 == 0:
                    lr = self.optimizer.param_groups[0]["lr"]
                    logger.info(
                        "Step %d | loss=%.4f | acc=%.4f | lr=%.2e",
                        self.global_step,
                        metrics.get("loss", 0.0),
                        metrics.get("acc", 0.0),
                        lr,
                    )

                if self.logger_fn:
                    self.logger_fn(metrics, step=self.global_step)

                # Validation
                if (
                    self.val_dataloaders
                    and self.global_step % self.val_check_interval == 0
                ):
                    val_loss, val_metrics = self.run_validation()
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        self.save_checkpoint(
                            str(self.save_dir / "best_model.pt")
                        )

                # Checkpointing
                if self.global_step % self.save_interval == 0:
                    self.save_checkpoint()

                # Check max_steps
                if 0 < self.max_steps <= self.global_step:
                    logger.info("Reached max_steps=%d, stopping.", self.max_steps)
                    training_complete = True
                    break

            if training_complete:
                break

        # Final checkpoint
        self.save_checkpoint()

        elapsed = time.time() - start_time
        logger.info(
            "Training complete: %d steps, %d samples consumed, %.1fs elapsed",
            self.global_step,
            self.consumed_samples,
            elapsed,
        )

        return {
            "global_step": self.global_step,
            "consumed_samples": self.consumed_samples,
            "epochs_completed": self.epoch + 1,
            "best_val_loss": best_val_loss,
            "elapsed_seconds": elapsed,
        }
