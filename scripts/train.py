# =========================================================================
# IMPORTS
# =========================================================================
from src.attention import *
from src.dataset import *
from src.model_config import *
from src.model import *
from src.trainer import *
import torch
import math
import os
from transformers.trainer_utils import get_last_checkpoint 
from transformers import AutoTokenizer
import wandb
# =========================================================================
# WEIGHTS & BIASES SETTINGS
# =========================================================================
os.environ["WANDB_ENTITY"] = WANDB_ENTITY
os.environ["WANDB_PROJECT"] = WANDB_PROJECT
os.environ["WANDB_RUN_ID"] = WANDB_RUN_ID
os.environ["WANDB_RESUME"] = WANDB_RESUME
os.environ["WANDB_LOG_MODEL"] = WANDB_LOG_MODEL
os.environ["WANDB_WATCH"] = WANDB_WATCH
# =========================================================================
# CREATING TOKENIZER,CONFIG AND MODEL
# =========================================================================
tokenizer = load_tokenizer("gpt2")
config = create_model_config(CONTEXT_LENGTH,len(tokenizer),N_EMBD,N_HEAD,N_LAYER,N_KV_HEAD,HIDDEN_DIM,DROPOUT,ROPE_THETA)
model = create_model(config)
# =========================================================================
# LOADING AND BATCHING DATASET
# =========================================================================
dataset = load_data(DATASET_NAME,DATASET_CONFIG)

tokenized_dataset = create_tokenized_dataset(
    dataset,
    "train",
    tokenizer,
    config.context_length,
)

train_dataset = tokenized_dataset
#eval_dataset = tokenized_dataset["validation"]

collator = create_collator(tokenizer)
# =========================================================================
# CREATING TAINING_ARGS AND TRAINER
# =========================================================================
training_args = create_training_args(OUTPUT_DIR,TRAIN_BATCH,EVAL_BATCH,TRAIN_EPOCHES,LR,WEIGHT_DECAY,GRAD_ACCUM_STEPS,
                                     LOSS_ONLY,LR_SCHEDULAR,WARMUP_STEPS,FP16,REPORT_TO,SAVE_STRATEGY,
                                     SAVE_STEPS,LOGGING_STEPS,EVAL_STRATEGY,EVAL_STEPS,)

trainer = create_trainer(
    training_args,
    model,
    train_dataset,
    None,
    collator,
)

if trainer.is_world_process_zero():
    wandb.init(
        entity="abdullah-abbas-ilxonwat",
        project="gpt-from-scratch",
        config=vars(config),
    )
# =========================================================================
# SAVING CHECKPOINITS, RESUMING AND STARTING TRAINING
# =========================================================================
os.makedirs(OUTPUT_DIR, exist_ok=True)

last_checkpoint = (
    os.environ.get("RESUME_CHECKPOINT")
    or get_last_checkpoint(OUTPUT_DIR)
)

if last_checkpoint: 
    training_result = trainer.train(resume_from_checkpoint=last_checkpoint)
else: 
    training_result = trainer.train()

model_output_dir = os.path.join(
    OUTPUT_DIR,
    f"final-step-{trainer.state.global_step}",
)
trainer.save_model(model_output_dir)
tokenizer.save_pretrained(model_output_dir)
print(f"Model and Tokenizer are saved at {model_output_dir}")
print(f"Model Metrcis: {training_result.metrics}")

if trainer.is_world_process_zero():
    wandb.finish()