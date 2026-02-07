"""
PyTriton-based inference server for trained reward models.

Wraps a trained reward model into an HTTP server that accepts text or
token inputs and returns scalar reward scores. This server is used by
RLHF training pipelines (PPO, REINFORCE) to obtain reward signals.

The server handles:
- Text tokenization (when raw sentences are provided)
- Batch inference with configurable micro-batching
- Sequence length padding/stripping for efficiency
- Dynamic batching via PyTriton

Reference: nemo_aligner/algorithms/reward_server.py
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)

# PyTriton is an optional dependency; the server gracefully reports
# if it is not installed.
try:
    from pytriton.decorators import batch
    from pytriton.model_config import DynamicBatcher, ModelConfig, Tensor
    from pytriton.triton import Triton, TritonConfig

    PYTRITON_AVAILABLE = True
except ImportError:
    PYTRITON_AVAILABLE = False
    logger.warning(
        "pytriton is not installed. Install it with: pip install nvidia-pytriton"
    )


@dataclass
class RewardModelServer:
    """PyTriton HTTP server for reward model inference.

    Wraps the model's inference function and tokenizer into an HTTP
    endpoint that RLHF training processes can call to get reward scores.

    Args:
        infer_fn: Model inference callable that takes token tensors and
            sequence lengths, returns reward scores.
        tokenize_func: Function to convert text strings to token tensors.
        model_name: Name for the Triton model endpoint.
        port: HTTP port for the server.
        inference_micro_batch_size: Maximum batch size per inference call.
        model_forward_micro_batch_size: Micro-batch size for the model forward pass.
        strip_sequence_length_to_multiple: If set, pad sequences to this multiple
            for efficient GPU utilization.
        max_queue_delay_microseconds: Maximum delay for dynamic batching.
    """

    infer_fn: Callable
    tokenize_func: Callable
    model_name: str = "reward_model"
    port: int = 5555
    inference_micro_batch_size: Union[int, List[int]] = 2
    model_forward_micro_batch_size: int = 2
    strip_sequence_length_to_multiple: Optional[int] = None
    max_queue_delay_microseconds: float = 2000

    def _process_inputs(self, **inputs: Dict[str, np.ndarray]) -> np.ndarray:
        """Process inference inputs and return reward scores.

        Handles two input modes:
        1. Raw sentences (text) -> tokenize -> infer
        2. Pre-tokenized tokens + lengths -> infer

        Args:
            **inputs: Dict with optional keys "sentences", "tokens",
                "sequence_lengths".

        Returns:
            Reward scores as numpy array [batch, 1].
        """
        import torch

        sentences = inputs.get("sentences")
        tokens = inputs.get("tokens")
        sequence_lengths = inputs.get("sequence_lengths")

        if sentences is not None:
            # Decode bytes to strings and tokenize
            text_list = [s.decode("utf-8") if isinstance(s, bytes) else s
                         for s in sentences.flatten()]
            token_result = self.tokenize_func(text_list)
            if isinstance(token_result, dict):
                tokens = token_result["input_ids"]
                sequence_lengths = token_result.get("lengths")
            else:
                tokens = token_result

        if tokens is None:
            raise ValueError("Either 'sentences' or 'tokens' must be provided")

        if not isinstance(tokens, torch.Tensor):
            tokens = torch.tensor(tokens, dtype=torch.long)
        if sequence_lengths is not None and not isinstance(sequence_lengths, torch.Tensor):
            sequence_lengths = torch.tensor(sequence_lengths, dtype=torch.long)

        # Strip sequence length for efficiency
        if self.strip_sequence_length_to_multiple and sequence_lengths is not None:
            max_len = int(sequence_lengths.max().item())
            multiple = self.strip_sequence_length_to_multiple
            padded_len = ((max_len + multiple - 1) // multiple) * multiple
            tokens = tokens[:, :padded_len]

        # Move to GPU and run inference
        if torch.cuda.is_available():
            tokens = tokens.cuda()
            if sequence_lengths is not None:
                sequence_lengths = sequence_lengths.cuda()

        rewards = self.infer_fn(tokens, sequence_lengths)

        if isinstance(rewards, torch.Tensor):
            rewards = rewards.cpu().numpy()

        return rewards.astype(np.float32)

    def run_server(self) -> None:
        """Start the PyTriton inference server.

        Blocks until the server is shut down. The server exposes an
        HTTP endpoint at http://localhost:{port}/v2/models/{model_name}/infer.

        Raises:
            RuntimeError: If pytriton is not installed.
        """
        if not PYTRITON_AVAILABLE:
            raise RuntimeError(
                "pytriton is required for serving. "
                "Install with: pip install nvidia-pytriton"
            )

        logger.info(
            "Starting reward model server: model=%s, port=%d",
            self.model_name,
            self.port,
        )

        max_batch = (
            max(self.inference_micro_batch_size)
            if isinstance(self.inference_micro_batch_size, list)
            else self.inference_micro_batch_size
        )

        @batch
        def infer_handler(**inputs):
            return {"rewards": self._process_inputs(**inputs)}

        with Triton(config=TritonConfig(http_port=self.port)) as triton:
            triton.bind(
                model_name=self.model_name,
                infer_func=infer_handler,
                inputs=(
                    Tensor(name="sentences", shape=(-1,), dtype=bytes, optional=True),
                    Tensor(name="tokens", shape=(-1,), dtype=np.int64, optional=True),
                    Tensor(
                        name="sequence_lengths",
                        shape=(-1,),
                        dtype=np.int64,
                        optional=True,
                    ),
                ),
                outputs=(Tensor(name="rewards", shape=(1,), dtype=np.float32),),
                config=ModelConfig(
                    batching=True,
                    batcher=DynamicBatcher(
                        max_queue_delay_microseconds=int(
                            self.max_queue_delay_microseconds
                        ),
                    ),
                    max_batch_size=max_batch,
                ),
            )
            logger.info(
                "Reward model server running at http://localhost:%d", self.port
            )
            triton.serve()
