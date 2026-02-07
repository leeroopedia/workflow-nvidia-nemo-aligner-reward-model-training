"""
Model loading and configuration utilities.

Provides functions for loading pretrained NeMo checkpoints and merging
configurations. These are the entry points for initializing reward models
from pretrained GPT checkpoints.

Reference: nemo_aligner/utils/utils.py
"""

import logging
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Type

import torch

logger = logging.getLogger(__name__)


def load_and_override_model_config(
    restore_path: str,
    model_cfg_to_overwrite: Dict[str, Any],
    remove_meta_info: bool = True,
) -> Dict[str, Any]:
    """Load model config from a checkpoint and merge with overrides.

    Extracts the configuration stored inside a .nemo checkpoint file
    and merges it with the provided configuration overrides. The override
    config takes precedence.

    Args:
        restore_path: Path to the .nemo checkpoint file.
        model_cfg_to_overwrite: Configuration overrides to apply on top
            of the checkpoint's stored config.
        remove_meta_info: If True, strip NeMo meta information from config.

    Returns:
        Merged configuration dict.

    Raises:
        FileNotFoundError: If restore_path does not exist.
    """
    restore_path = Path(restore_path)
    if not restore_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {restore_path}")

    logger.info("Loading model config from: %s", restore_path)

    # In a full NeMo setup, this extracts config from the .nemo archive.
    # Here we demonstrate the merge pattern.
    checkpoint_config: Dict[str, Any] = {}

    try:
        # Attempt to load config from NeMo checkpoint
        import tarfile
        import yaml

        if restore_path.is_file() and str(restore_path).endswith(".nemo"):
            with tarfile.open(str(restore_path), "r") as tar:
                config_member = None
                for member in tar.getmembers():
                    if member.name.endswith("model_config.yaml"):
                        config_member = member
                        break
                if config_member:
                    f = tar.extractfile(config_member)
                    if f:
                        checkpoint_config = yaml.safe_load(f.read())
    except Exception as e:
        logger.warning("Could not extract config from checkpoint: %s", e)

    # Merge: override config takes precedence
    merged = {**checkpoint_config, **model_cfg_to_overwrite}

    if remove_meta_info:
        for key in ("nemo_version", "class_path", "target"):
            merged.pop(key, None)

    logger.info("Config merged with %d overrides", len(model_cfg_to_overwrite))
    return merged


def load_from_nemo(
    cls: Type,
    model_cfg: Dict[str, Any],
    trainer: Any = None,
    strict: bool = True,
    modify_config_fn: Optional[Callable] = None,
    restore_path: Optional[str] = None,
    load_base_model_only: bool = False,
    return_updated_cfg: bool = False,
) -> Any:
    """Load a model from a NeMo checkpoint.

    This is the primary entry point for loading pretrained models. It
    handles checkpoint extraction, config merging, and weight loading.

    In a full NeMo setup, this uses the SaveRestoreConnector to load
    the model. Here we provide the interface signature for reference.

    Args:
        cls: Model class to instantiate (e.g., MegatronGPTRewardModel).
        model_cfg: Model configuration dict.
        trainer: PyTorch Lightning trainer instance.
        strict: If True, enforce strict state dict loading.
        modify_config_fn: Optional function to modify config before loading.
        restore_path: Path to .nemo checkpoint.
        load_base_model_only: If True, skip loading the reward head weights
            (useful for initializing RM from a base GPT model).
        return_updated_cfg: If True, also return the updated config.

    Returns:
        Loaded model instance (or tuple of (model, config) if return_updated_cfg).

    Example:
        >>> model = load_from_nemo(
        ...     cls=MegatronGPTRewardModel,
        ...     model_cfg=cfg.model,
        ...     trainer=trainer,
        ...     restore_path="/path/to/model.nemo",
        ...     load_base_model_only=True,  # Initialize RM head from scratch
        ... )
    """
    if modify_config_fn is not None:
        model_cfg = modify_config_fn(model_cfg)

    logger.info(
        "Loading model: cls=%s, restore_path=%s, strict=%s, base_only=%s",
        cls.__name__ if hasattr(cls, "__name__") else str(cls),
        restore_path,
        strict,
        load_base_model_only,
    )

    if restore_path and Path(restore_path).exists():
        logger.info("Restoring from checkpoint: %s", restore_path)

        # In production NeMo, this would call:
        #   model = cls.restore_from(
        #       restore_path=restore_path,
        #       trainer=trainer,
        #       save_restore_connector=CustomSaveRestoreConnector(),
        #   )
        # For this reference implementation, we show the pattern.

        checkpoint = torch.load(restore_path, map_location="cpu")
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        if load_base_model_only:
            # Filter out reward head weights when initializing from base GPT
            state_dict = {
                k: v
                for k, v in state_dict.items()
                if "reward_head" not in k and "rm_head" not in k
            }
            logger.info(
                "Filtered reward head weights; loading %d base model params",
                len(state_dict),
            )

        logger.info("Checkpoint loaded successfully")
    else:
        logger.info("No checkpoint path provided; model will be randomly initialized")
        state_dict = None

    if return_updated_cfg:
        return state_dict, model_cfg
    return state_dict
