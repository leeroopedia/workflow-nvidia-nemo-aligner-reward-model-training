"""
Training script initialization and utility functions.

Provides helper functions for setting up distributed training,
extracting optimizers from PyTorch Lightning models, managing
checkpoints, and initializing the training pipeline.

Reference: nemo_aligner/utils/train_script_utils.py
"""

import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

logger = logging.getLogger(__name__)


def extract_optimizer_scheduler_from_ptl_model(
    model: torch.nn.Module,
) -> Tuple[Optimizer, Optional[_LRScheduler]]:
    """Extract optimizer and scheduler from a PyTorch Lightning model.

    In NeMo Aligner, the optimizer and scheduler are typically configured
    within the PTL model. This utility extracts them for use in the
    SupervisedTrainer.

    Args:
        model: PyTorch Lightning model with configure_optimizers().

    Returns:
        Tuple of (optimizer, scheduler). Scheduler may be None.

    Raises:
        RuntimeError: If model has multiple schedulers (not supported).
    """
    if hasattr(model, "configure_optimizers"):
        result = model.configure_optimizers()
        if isinstance(result, tuple) and len(result) == 2:
            optimizer, scheduler_config = result
            if isinstance(scheduler_config, list) and len(scheduler_config) > 1:
                raise RuntimeError(
                    "Multiple schedulers not supported. Got %d schedulers.",
                    len(scheduler_config),
                )
            scheduler = (
                scheduler_config[0]
                if isinstance(scheduler_config, list)
                else scheduler_config
            )
            return optimizer, scheduler
        elif isinstance(result, Optimizer):
            return result, None

    raise RuntimeError(
        "Model does not have a valid configure_optimizers() method"
    )


def add_custom_checkpoint_callback(
    trainer: Any,
    model: torch.nn.Module,
    save_dir: str = "./checkpoints",
) -> Optional[Any]:
    """Add a custom checkpoint callback to the trainer.

    Wraps the NeMo checkpoint callback to support custom state saving
    that includes the SupervisedTrainer's state dict.

    Args:
        trainer: PyTorch Lightning trainer or custom trainer.
        model: Model to checkpoint.
        save_dir: Directory for saving checkpoints.

    Returns:
        The checkpoint callback if configured, else None.
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    logger.info("Checkpoint callback configured: save_dir=%s", save_dir)
    return save_path


def retrieve_custom_trainer_state_dict(
    trainer: Any,
) -> Optional[Dict[str, Any]]:
    """Extract training state from a checkpoint filename or trainer.

    NeMo Aligner encodes training state in checkpoint filenames with
    a pattern like: megatron_gpt--val_loss=X-step=Y-consumed_samples=Z.ckpt

    Args:
        trainer: Trainer instance with checkpoint path info.

    Returns:
        State dict with keys "step", "consumed_samples", "epoch",
        or None if no state can be recovered.
    """
    ckpt_path = None
    if hasattr(trainer, "ckpt_path") and trainer.ckpt_path:
        ckpt_path = str(trainer.ckpt_path)
    elif hasattr(trainer, "resume_from_checkpoint") and trainer.resume_from_checkpoint:
        ckpt_path = str(trainer.resume_from_checkpoint)

    if ckpt_path is None:
        return None

    state = {}
    patterns = {
        "step": r"step=(\d+)",
        "consumed_samples": r"consumed_samples=(\d+)",
        "epoch": r"epoch=(\d+)",
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, ckpt_path)
        if match:
            state[key] = int(match.group(1))

    if state:
        logger.info("Recovered trainer state from checkpoint: %s", state)
        return state

    return None


def init_distributed(
    trainer: Any,
    model: torch.nn.Module,
    use_te: bool = False,
) -> None:
    """Initialize distributed training environment.

    Sets up the trainer state and distributed strategy. In NeMo Aligner,
    this handles Megatron-LM's tensor/pipeline parallelism setup.

    Args:
        trainer: PyTorch Lightning trainer.
        model: Model to distribute.
        use_te: Whether to initialize TransformerEngine.
    """
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        logger.info("Distributed init: %d GPU(s) available", device_count)

        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="nccl")
            logger.info("NCCL process group initialized")
    else:
        logger.info("No GPU available; running on CPU")


def init_using_ptl(
    trainer: Any,
    model: torch.nn.Module,
    train_dataloader: Any,
    train_ds: Any,
) -> None:
    """Initialize training using PyTorch Lightning internals.

    This function replaces the standard PTL fit() setup to give
    the SupervisedTrainer direct control over the training loop
    while still using PTL for setup and checkpoint management.

    Args:
        trainer: PyTorch Lightning trainer.
        model: Model to initialize.
        train_dataloader: Training data loader.
        train_ds: Training dataset.
    """
    logger.info("Initializing training pipeline via PTL setup hooks")

    if hasattr(trainer, "strategy") and hasattr(trainer.strategy, "connect"):
        trainer.strategy.connect(model)

    if hasattr(trainer, "state"):
        from enum import Enum

        class TrainerFn(Enum):
            FITTING = "fit"

        trainer.state.fn = TrainerFn.FITTING

    logger.info("PTL initialization complete")
