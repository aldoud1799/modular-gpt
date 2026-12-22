# Modular GPT

A decoder-only language model implemented from scratch in PyTorch, organized into straightforward Python modules.

The architecture is implemented directly rather than loaded from a pretrained model. Hugging Face Transformers provides the tokenizer and training infrastructure.

## Features

- Grouped-query causal attention (GQA)
- Rotary positional embeddings (RoPE)
- Pre-normalization transformer blocks using RMSNorm
- SwiGLU feed-forward networks
- Residual connections
- Shared token-embedding and output-head weights
- Activation checkpointing
- Next-token prediction with shifted cross-entropy loss
- Hugging Face Trainer integration
- Configurable gradient accumulation and mixed precision

## Project Structure

```text
modular-gpt/
├── scripts/
│   └── train.py          # Connects configuration, model, data, and Trainer
├── src/
│   ├── attention.py      # SwiGLU, RoPE, GQA, blocks, and transformer stack
│   ├── dataset.py        # Dataset loading, tokenization, and collator
│   ├── model.py          # GPT model, tokenizer setup, and model factory
│   ├── model_config.py   # Model and training settings
│   └── trainer.py        # TrainingArguments and Trainer factories
├── .gitignore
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

Each attention module applies RoPE to queries and keys. Fewer key/value heads are shared across groups of query heads.

## Installation

Create and activate a virtual environment, then install:

```bash
pip install torch transformers datasets accelerate
```

For GPU training, install a PyTorch build compatible with your GPU and CUDA environment.

## Dataset and Tokenizer

The current setup uses:

- **Dataset:** [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories)
- **Tokenizer:** GPT-2, loaded through `AutoTokenizer`

The tokenizer is pretrained; the GPT model weights are initialized from scratch.

Tokenization uses batched dataset mapping. Stories longer than the configured context length are truncated; shorter stories are dynamically right-padded by the collator. This version does not pack multiple stories into one sequence.

## Configuration

Edit `src/model_config.py` to configure the architecture, dataset, output directory, and training settings.

Use a portable output path:

```python
OUTPUT_DIR = "./outputs"
DATASET_NAME = "roneneldan/TinyStories"
```

The model vocabulary size is supplied from `len(tokenizer)` when the configuration is created.

Model dimensions must satisfy:

```text
n_embd % n_head == 0
n_head % n_kv_head == 0
head_dim = n_embd // n_head
head_dim % 2 == 0
```

The training batch size is controlled by `TRAIN_BATCH`, which is passed to Trainer—not by the model configuration's `BATCH_SIZE`.

Enable FP16 only on supported hardware. The current setup does not automatically enable BF16.

## Training

Run from the repository root:

```bash
python -m scripts.train
```

The script:

1. Creates the tokenizer, model configuration, and GPT.
2. Loads and tokenizes the dataset.
3. Creates the language-modeling collator.
4. Builds TrainingArguments and Trainer.
5. Resumes from the latest recognized checkpoint, if one exists.
6. Trains and attempts to save the final model and tokenizer.

The collator creates labels without shifting them. The model calculates next-token loss by comparing:

```python
logits[:, :-1, :]
labels[:, 1:]
```

Padding labels use `-100` and are ignored by cross-entropy.

## Current Status and Limitations

This is a learning and experimentation project, not a production training framework.

- No pretrained model weights or benchmark results are included.
- End-to-end training quality and scaling performance have not yet been established.
- KV caching and a dedicated generation interface are not implemented.
- Attention explicitly constructs the attention-score matrix; it does not currently use an optimized SDPA/FlashAttention path.
- The model accepts `attention_mask` but currently relies on right padding and causal masking instead of applying that mask.
- EOS is also used as the padding token. The current collator masks EOS token IDs from the training labels.
- Tied-weight checkpoint serialization still needs compatibility handling for the installed Transformers version. Saving and resuming should be tested before long runs.
- Changing the architecture requires a new output directory rather than resuming an incompatible checkpoint.

## Purpose

The goal is to understand how the components connect—from tokenization and tensor shapes to attention, loss calculation, and training—while keeping the implementation readable.