# Modular GPT

A modular, decoder-only language model implemented from scratch in PyTorch.

The repository provides transformer components, causal language-model data preparation, Hugging Face Trainer integration, checkpointing, and configurable staged training.

It is designed for learning, experimentation, and reuse across different model sizes and text datasets.

## Features

- Grouped-query attention (GQA)
- Rotary positional embeddings (RoPE)
- Pre-normalization transformer blocks using RMSNorm
- SwiGLU feed-forward networks
- Residual connections
- Tied token-embedding and output-head weights
- Activation checkpointing
- Fixed-length sequence packing
- Shifted next-token cross-entropy loss
- Hugging Face Trainer integration
- Configurable gradient accumulation and FP16 training
- Multi-GPU training through `torchrun`
- Weights & Biases integration
- Full-checkpoint resume
- Previous-stage weight transfer for staged training

The model architecture is implemented directly in PyTorch. Initial training starts from random model weights unless a checkpoint or previous-stage export is loaded.

The tokenizer may be pretrained independently of the model.

## Project Structure

```text
modular-gpt/
├── scripts/
│   ├── train.py                 # Training entry point
│   ├── preflight.py             # Configuration validation
│   ├── model_size.py            # Parameter and weight-size reporting
│   └── dataset_inspection.py    # Dataset inspection helper
├── src/
│   ├── attention.py            # Attention, RoPE and transformer blocks
│   ├── dataset.py              # Dataset loading, tokenization and packing
│   ├── model.py                # GPT model and tokenizer factory
│   ├── model_config.py         # Architecture and experiment configuration
│   └── trainer.py              # TrainingArguments and Trainer factories
├── requirments.txt
├── setup.sh
└── README.md
```

## Architecture

```text
Token IDs
    ↓
Token Embeddings
    ↓
Transformer Blocks × N
    ├── RMSNorm → GQA → Residual Addition
    └── RMSNorm → SwiGLU → Residual Addition
    ↓
Final RMSNorm
    ↓
Tied Vocabulary Projection
    ↓
Next-Token Logits
```

Queries use the configured number of attention heads. Keys and values may use fewer heads, shared across query-head groups.

RoPE is applied to queries and keys before causal attention.

Model dimensions must satisfy:

```text
n_embd % n_head == 0
n_head % n_kv_head == 0

head_dim = n_embd // n_head
head_dim % 2 == 0
```

## Installation

Install a PyTorch build compatible with your hardware and CUDA environment first.

Then clone the repository and install its dependencies:

```bash
git clone https://github.com/aldoud1799/modular-gpt.git
cd modular-gpt
bash setup.sh
```

Alternatively:

```bash
python -m pip install -r requirments.txt
```

The setup script installs dependencies only. It does not start training.

## Configuration

Edit `src/model_config.py` before starting an experiment.

### Model architecture

| Setting | Purpose |
|---|---|
| `CONTEXT_LENGTH` | Tokens per packed training sequence |
| `N_EMBD` | Embedding and residual-stream width |
| `N_LAYER` | Number of transformer blocks |
| `N_HEAD` | Number of query heads |
| `N_KV_HEAD` | Number of key/value heads |
| `HIDDEN_DIM` | SwiGLU intermediate width |
| `DROPOUT` | Dropout probability |
| `ROPE_THETA` | RoPE frequency base |

The model vocabulary size is obtained from the tokenizer.

### Dataset

| Setting | Purpose |
|---|---|
| `DATASET_NAME` | Hugging Face dataset identifier |
| `DATASET_CONFIG` | Dataset configuration or subset; use `None` when appropriate |

The current loader selects the `train` split and expects a `text` column.

For datasets with a different schema, adapt `src/dataset.py` before training.

Dataset selection is independent of stage selection. Changing `STAGE` does not automatically change the dataset.

### Training

| Setting | Purpose |
|---|---|
| `TRAIN_BATCH` | Training batch size per device |
| `EVAL_BATCH` | Evaluation batch size per device |
| `TRAIN_EPOCHES` | Number of training epochs |
| `LR` | Learning rate |
| `WEIGHT_DECAY` | Optimizer weight decay |
| `GRAD_ACCUM_STEPS` | Gradient accumulation steps |
| `FP16` | Enable FP16 mixed precision |
| `LR_SCHEDULAR` | Learning-rate scheduler type |
| `WARMUP_STEPS` | Scheduler warmup steps |
| `SAVE_STRATEGY` | Trainer checkpoint-saving strategy |
| `SAVE_STEPS` | Checkpoint interval in optimizer updates |
| `LOGGING_STEPS` | Logging interval in optimizer updates |
| `EVAL_STRATEGY` | Evaluation strategy |
| `EVAL_STEPS` | Evaluation interval when applicable |

Effective batch size is approximately:

```text
per-device batch size
× gradient accumulation steps
× number of training processes
```

Enabling evaluation also requires supplying an evaluation dataset to the Trainer. Changing the evaluation strategy alone is not sufficient.

### Experiment tracking

Configure:

```text
WANDB_ENTITY
WANDB_PROJECT
WANDB_RUN_ID
WANDB_RESUME
WANDB_LOG_MODEL
WANDB_WATCH
REPORT_TO
```

Use a stable run ID when resuming the same experiment. Use a distinct run ID and output location for an independent experiment.

## Authentication

Authenticate in the environment where training will run.

For an interactive environment:

```python
import wandb
from huggingface_hub import login

wandb.login()
login()
```

Hugging Face authentication is required by the current loader because it passes `token=True`. Gated datasets also require approved access for the authenticated account.

For hosted notebooks or unattended jobs, use the platform's secret manager or supported credential configuration.

Keep platform-specific secret retrieval outside the reusable training script.

Never commit API keys or tokens to the repository.

## Data Preparation

The current data pipeline:

1. Loads the configured training dataset.
2. Reads each document's `text`.
3. Appends an EOS document separator.
4. Tokenizes without truncation.
5. Concatenates token sequences within each mapping batch.
6. Splits the concatenated tokens into fixed-length blocks.
7. Copies `input_ids` into `labels`.

Incomplete trailing blocks are discarded independently for each mapping batch. Remainders are not carried between mapping batches.

The default collator stacks equal-length blocks. Genuine EOS tokens remain in the training labels.

### Causal loss

The model performs label shifting internally:

```python
logits[:, :-1, :]
labels[:, 1:]
```

Do not shift labels manually.

Labels equal to `-100` are ignored by the loss function. If you introduce padded examples, mask actual padding positions appropriately without masking genuine EOS tokens.

### Storage considerations

The current loader uses non-streaming loading.

Plan storage for:

- Downloaded source files
- Prepared dataset files
- Tokenized caches
- Training checkpoints
- Final model exports

Selecting a small slice after non-streaming loading does not necessarily avoid downloading or preparing the complete source split.

## Training

Run commands from the repository root.

### Single process

```bash
python -m scripts.train
```

### Multiple GPUs

For two GPUs:

```bash
torchrun --standalone --nproc_per_node=2 --module scripts.train
```

Adjust the process count to match the intended number of participating GPUs.

Ordinary distributed data parallel training replicates the model on each GPU. GPU memory is not pooled into a single larger device.

## Staged Training

The repository supports initializing a new stage from the completed weights of an earlier stage.

The current example stage graph is:

```text
general → fact-seeking → code
```

These names are configuration choices, not mandatory dataset categories. Edit `PREVIOUS_STAGE` to define another stage sequence.

For each stage:

1. Set `STAGE`.
2. Select the appropriate dataset.
3. Confirm the predecessor in `PREVIOUS_STAGE`.
4. Confirm the output location and W&B run ID.
5. Launch training.

Stages are started manually. The script does not automatically advance through the graph.

### Starting a new stage

When no current-stage checkpoint is selected, a stage with a predecessor loads:

```text
<previous-stage directory>/model_state.pt
<previous-stage directory>/model_config.json
```

The configuration is checked before strictly loading the weights.

A new stage starts a fresh optimizer and scheduler.

Keep the architecture, tokenizer and token-ID meanings consistent across stages.

### Resuming an interrupted stage

Resume from a full Trainer checkpoint to restore training progress, optimizer, scheduler and available RNG state.

A weights-only export is not a substitute for a full resume checkpoint.

Clear any previous `RESUME_CHECKPOINT` setting before switching stages unless it intentionally points to a checkpoint from the newly selected stage.

## Resume Priority

The training script selects initialization in this order:

1. A checkpoint directory specified by `RESUME_CHECKPOINT`.
2. The latest recognized Trainer checkpoint in the current stage's output directory.
3. Completed previous-stage weights.
4. Random initialization when the stage has no predecessor.

For example, to select a downloaded checkpoint:

```python
import os

os.environ["RESUME_CHECKPOINT"] = "/path/to/full/checkpoint"
```

Use the same model configuration, tokenizer and dataset setup when continuing an interrupted run.

## Outputs

The output root is selected automatically:

| Environment | Output root |
|---|---|
| Kaggle | `/kaggle/working/outputs` |
| Colab | `/content/outputs` |
| Other environments | `<repository>/outputs` |

Outputs are separated by stage:

```text
outputs/
└── <stage>/
    ├── checkpoint-<step>/
    ├── final-step-<step>/
    ├── model_state.pt
    └── model_config.json
```

| Output | Purpose |
|---|---|
| `checkpoint-<step>/` | Full Trainer checkpoint for same-stage resume |
| `final-step-<step>/` | Final model-weight export and tokenizer files |
| `model_state.pt` | Weights for initializing another stage |
| `model_config.json` | Architecture configuration accompanying stage weights |

Reuse of an output directory may cause automatic resume from its existing checkpoints. Choose a new location for an independent experiment.

## Weights & Biases Artifacts

When configured, the Hugging Face integration uploads checkpoint artifacts.

After a stage completes, the training script also logs a separate model artifact named:

```text
modular-gpt-<stage>
```

It contains:

```text
model_state.pt
model_config.json
```

This completed-stage artifact is intended for weight transfer, not full training resume.

When restoring artifacts:

- Select a full checkpoint artifact for interrupted-run resume.
- Select a completed-stage artifact for next-stage initialization.
- Download files before launching distributed workers.
- Prefer explicit artifact versions for reproducibility.
- Verify uploads have completed before relying on them.

Normal shutdown calls `wandb.finish()`. Abrupt process or notebook termination can interrupt pending uploads.

Checkpoint and artifact retention should be planned for long experiments.

## Validation and Limitations

Tiny synthetic CPU checks have exercised:

- Forward-pass shapes and finite gradients
- EOS preservation during packing and collation
- Tied-weight serialization
- Model-weight save and reload
- Previous-stage weight transfer
- Resume-selection priority
- Rejection of changed model configurations between stages

These checks do not establish training quality, GPU capacity, or complete production readiness. Stage-routing checks use mocked Trainer and W&B operations.

Current limitations include:

- No KV cache or dedicated generation interface
- Explicit attention-score matrices rather than optimized SDPA/FlashAttention
- An accepted but unused `attention_mask` argument
- Reliance on unpadded, fixed-length packed blocks in the current training path
- Manual dataset selection and stage transitions
- No automatic evaluation suite for measuring forgetting across stages

Before a long experiment, validate the complete workflow on a small dataset:

1. Install dependencies in the target environment.
2. Run forward and backward passes.
3. Save a full checkpoint.
4. Restart and resume from it.
5. Verify tracking and artifact uploads.
6. Measure GPU memory use, throughput and storage consumption.

## Purpose

Build and understand a reusable language-model training pipeline while keeping the architecture, data preparation and training logic modular and readable.