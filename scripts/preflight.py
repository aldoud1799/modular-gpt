import math
from src.model_config import *

positive_integers = {
    "CONTEXT_LENGTH":CONTEXT_LENGTH,
    "BATCH_SIZE":BATCH_SIZE,
    "N_EMBD":N_EMBD,
    "N_HEAD":N_HEAD,
    "N_KV_HEAD":N_KV_HEAD,
    "N_LAYER":N_LAYER,
    "HIDDEN_DIM":HIDDEN_DIM,
    "TRAIN_BATCH": TRAIN_BATCH,
    "EVAL_BATCH": EVAL_BATCH,
    "GRAD_ACCUM_STEPS": GRAD_ACCUM_STEPS,
    "SAVE_STEPS": SAVE_STEPS,
    "LOGGING_STEPS": LOGGING_STEPS,
    "EVAL_STEPS": EVAL_STEPS,
}
for name, value in positive_integers.items():
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")

if N_EMBD % N_HEAD != 0:
    raise ValueError("N_EMBD must be divisible by N_HEAD")

if N_HEAD % N_KV_HEAD != 0:
    raise ValueError("N_HEAD must be divisible by N_KV_HEAD")

if (N_EMBD // N_HEAD) % 2 != 0:
    raise ValueError("head_dim must be even for RoPE")

if WARMUP_STEPS < 0:
    raise ValueError("Warmup Steps has to be non negative")

if type(WARMUP_STEPS) is not int or WARMUP_STEPS < 0:
    raise ValueError("WARMUP_STEPS must be a non-negative integer")

for name, value in {
    "TRAIN_EPOCHES": TRAIN_EPOCHES,
    "LR": LR,
    "ROPE_THETA": ROPE_THETA,
}.items():
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")

if (
    type(WEIGHT_DECAY) not in (int, float)
    or not math.isfinite(WEIGHT_DECAY)
    or WEIGHT_DECAY < 0
):
    raise ValueError("WEIGHT_DECAY must be non-negative and finite")

if (
    type(DROPOUT) not in (int, float)
    or not math.isfinite(DROPOUT)
    or not 0 <= DROPOUT <= 1
):
    raise ValueError("DROPOUT must be finite and between 0 and 1")

for name, value in {
    "OUTPUT_DIR": OUTPUT_DIR,
    "DATASET_NAME": DATASET_NAME,
}.items():
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    
for name, value in {
    "FP16": FP16,
    "LOSS_ONLY": LOSS_ONLY,
}.items():
    if type(value) is not bool:
        raise ValueError(f"{name} must be True or False")
    
print("All basic configuration checks passed")