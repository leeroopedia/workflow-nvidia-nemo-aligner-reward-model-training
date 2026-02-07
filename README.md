# NVIDIA NeMo Aligner: Reward Model Training

> Train a reward model from human preference data for use in RLHF alignment pipelines.

## Overview

### What is this?

A reward model learns to assign quality scores to language model responses based on human preferences. Given a prompt, it predicts which response a human would prefer. This trained model then serves as the automated "judge" during reinforcement learning from human feedback (RLHF), replacing the need for continuous human evaluation.

### Why use this?

Aligning large language models with human preferences requires a reward signal that captures what makes a response "good." Manually scoring every generated response during RL training is infeasible. A reward model automates this by learning from a relatively small set of human comparisons and generalizing to score arbitrary responses, enabling scalable alignment training via PPO or REINFORCE.

### When to use this?

Use this workflow when you have:
- A pretrained or instruction-tuned language model you want to align with human preferences
- A dataset of human preference comparisons (chosen vs. rejected responses)
- Plans to run RLHF (PPO or REINFORCE) as the next step in your alignment pipeline

**Example use cases:**
- Training a reward model from Anthropic HH or OpenAssistant preference data
- Building a multi-attribute reward model scoring helpfulness, safety, and coherence separately
- Deploying a reward inference server for distributed RLHF training

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.1+
- GPU with 16GB+ VRAM (for real models; the demo backbone runs on CPU)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-nvidia-nemo-aligner-reward-model-training.git
cd workflow-nvidia-nemo-aligner-reward-model-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# 1. Generate example training data
python scripts/prepare_data.py --generate-example --output-dir data/

# 2. Train a binary ranking reward model
python scripts/train.py --config config/default_training.yaml

# 3. Evaluate the trained model
python scripts/evaluate.py --checkpoint results/best_model.pt --data data/val_comparisons.jsonl
```

---

## Project Structure

```
workflow-nvidia-nemo-aligner-reward-model-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default_training.yaml          # Default training configuration
│   ├── default_inference.yaml         # Default inference server configuration
│   └── experiments/
│       ├── binary_ranking_example.yaml  # Binary ranking (Bradley-Terry) config
│       └── regression_example.yaml      # Multi-attribute regression config
├── src/
│   ├── data/
│   │   ├── dataset.py                 # RewardModelDataset, RegressionRewardModelDataset
│   │   └── builders.py                # Dataset/dataloader factory functions
│   ├── models/
│   │   ├── reward_model_types.py      # RewardModelType enum and registry
│   │   ├── reward_head.py             # Linear projection head (hidden -> reward)
│   │   ├── reward_model.py            # Binary ranking model (Bradley-Terry loss)
│   │   └── regression_reward_model.py # Regression model (MSE / BT variants)
│   ├── training/
│   │   └── supervised_trainer.py      # Training loop with validation and checkpointing
│   ├── serving/
│   │   └── reward_server.py           # PyTriton-based inference server
│   └── utils/
│       ├── model_loader.py            # Checkpoint loading and config merging
│       └── train_script_utils.py      # Training initialization helpers
├── scripts/
│   ├── train.py                       # Main training entry point
│   ├── evaluate.py                    # Model evaluation script
│   ├── serve.py                       # Launch inference server
│   └── prepare_data.py               # Data preparation and example generation
└── tests/
    ├── test_dataset.py                # Dataset loading and format tests
    ├── test_models.py                 # Model architecture and loss tests
    └── test_trainer.py                # Training loop tests
```

**Why this structure?** This follows standard ML training project conventions with clear separation between data handling (`src/data/`), model architectures (`src/models/`), training algorithms (`src/training/`), and inference serving (`src/serving/`). The `scripts/` directory provides user-facing entry points, while `config/` keeps all hyperparameters external and version-controllable.

---

## Configuration

All training parameters are specified in YAML configuration files. Override any parameter via CLI:

```bash
python scripts/train.py --config config/default_training.yaml \
    --model.micro_batch_size 4 \
    --trainer.rm.max_steps 500
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.reward_model_type` | Model architecture: `binary_ranking` or `regression` | `binary_ranking` |
| `model.micro_batch_size` | Per-GPU batch size (must be 2 for BT loss variants) | `2` |
| `model.global_batch_size` | Total batch size across all GPUs | `64` |
| `model.encoder_seq_length` | Maximum sequence length | `4096` |
| `model.optim.lr` | Learning rate | `9e-6` |
| `model.output_sequence` | Output per-token rewards (vs. single scalar) | `false` |
| `model.use_avg_pool` | Average-pool hidden states (vs. last token) | `false` |
| `trainer.rm.max_epochs` | Maximum training epochs | `1` |
| `trainer.rm.max_steps` | Maximum training steps (-1 = unlimited) | `-1` |
| `trainer.rm.val_check_interval` | Validate every N steps | `100` |
| `trainer.rm.gradient_clip_val` | Maximum gradient norm | `1.0` |

### Regression-Specific Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.regression.num_attributes` | Number of output score dimensions | `1` |
| `model.regression.loss_func` | Loss: `regression`, `regular_bt`, `margin_bt`, `scaled_bt` | `regression` |
| `model.regression.loss_mask_val` | Label value meaning "ignore this attribute" | `-100.0` |

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Prepare Comparison Dataset

Format your preference data as JSONL with chosen/rejected pairs:

```json
{"chosen": "Human: What is ML?\n\nAssistant: Machine learning is...", "rejected": "Human: What is ML?\n\nAssistant: I don't know."}
```

For regression models, use single samples with numeric labels:

```json
{"text": "Human: What is ML?\n\nAssistant: Machine learning is...", "labels": [0.9, 0.8, 0.7]}
```

Generate example data to test the pipeline:

```bash
python scripts/prepare_data.py --generate-example --output-dir data/ --num-train 200
```

#### Step 2: Select Reward Model Type

**Binary ranking** (default) is the standard choice for RLHF. It learns from pairwise comparisons using the Bradley-Terry loss: `-log(sigmoid(reward_chosen - reward_rejected))`.

**Regression** supports multi-attribute scoring with MSE loss. Use this when you need separate scores for different quality dimensions (helpfulness, safety, coherence).

#### Step 3: Train the Reward Model

```bash
# Binary ranking
python scripts/train.py --config config/experiments/binary_ranking_example.yaml

# Regression with 3 attributes
python scripts/train.py --config config/experiments/regression_example.yaml
```

Monitor training via log output. Key metrics:
- **loss**: Should decrease over training
- **acc**: Fraction of pairs where chosen > rejected (target: 65-75%)
- **rewards_chosen_mean / rewards_rejected_mean**: Reward gap should widen

#### Step 4: Evaluate Model Quality

```bash
python scripts/evaluate.py --checkpoint results/best_model.pt \
    --data data/val_comparisons.jsonl
```

Typical validation accuracy ranges from 65-75% depending on data quality.

#### Step 5: Deploy for RLHF

For PPO or REINFORCE training, serve the reward model as an HTTP endpoint:

```bash
python scripts/serve.py --checkpoint results/best_model.pt --port 5555
```

The RLHF actor process can then query rewards via:
```
POST http://localhost:5555/v2/models/reward_model/infer
```

### Advanced Options

**Resume training from checkpoint:**
```bash
python scripts/train.py --config config/default_training.yaml \
    --resume-from results/reward_model_step200_consumed400.pt
```

**Custom experiment configs:** Create new YAML files in `config/experiments/` to track different hyperparameter settings.

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows PEP 8 conventions. All public functions include docstrings with Args/Returns documentation.

---

## Workflow Context

This reward model training workflow is part of the NeMo Aligner RLHF pipeline:

```
Pretrained Model → SFT → Reward Model Training → RLHF (PPO/REINFORCE)
                          ^^^^^^^^^^^^^^^^^^^^^^^^
                          (this workflow)
```

The trained reward model checkpoint is consumed by:
- **PPO training**: Initializes the critic network and provides reward scores
- **REINFORCE training**: Serves rewards via the inference server (no critic needed)

---

## References

- [NVIDIA NeMo Aligner](https://github.com/NVIDIA/NeMo-Aligner) - Source implementation
- [NeMo Framework RLHF Guide](https://docs.nvidia.com/nemo-framework/user-guide/latest/modelalignment/rlhf.html) - Official documentation
- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (InstructGPT) - Foundational paper on RLHF reward modeling
- [NeMo-Aligner: Scalable Toolkit for Efficient Model Alignment](https://arxiv.org/abs/2405.01481) - NeMo Aligner paper

---

## License

This project is provided for educational and reference purposes. The implementation patterns are derived from [NVIDIA NeMo Aligner](https://github.com/NVIDIA/NeMo-Aligner), which is licensed under the Apache License 2.0.
