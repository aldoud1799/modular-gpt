# =========================================================================
# IMPORTS
# =========================================================================
from src.attention import *
from src.dataset import *
from src.model_config import *
from src.model import *
from src.trainer import *
from scripts.prepare_dataset import load_prepared_data
import torch
import math
import os
from transformers.trainer_utils import get_last_checkpoint 
from transformers import AutoTokenizer
import json
from pathlib import Path

# =========================================================================
# WEIGHTS & BIASES SETTINGS
# =========================================================================
import wandb
from kaggle_secrets import UserSecretsClient

wandb.login(
    key=UserSecretsClient().get_secret("W&B")
)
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


# Resume the current stage before considering previous-stage weights.
last_checkpoint = (
    os.environ.get("RESUME_CHECKPOINT")
    or get_last_checkpoint(OUTPUT_DIR)
)

if not last_checkpoint and PREVIOUS_STAGE_DIR is not None:
    weights_path = PREVIOUS_STAGE_DIR / "model_state.pt"
    config_path = PREVIOUS_STAGE_DIR / "model_config.json"

    with open(config_path, encoding="utf-8") as f:
        previous_config = json.load(f)

    if previous_config != vars(config):
        raise ValueError("Model configuration changed between stages.")

    state = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state, strict=True)
    del state

    print(f"Starting {STAGE} from {weights_path}")
# =========================================================================
# LOADING AND BATCHING DATASET
# =========================================================================
train_dataset, prepared_artifact_ref = load_prepared_data(
    tokenizer
)

print(
    f"Using prepared dataset: {prepared_artifact_ref}",
    flush=True,
)

collator = create_collator(tokenizer)
# =========================================================================
# CREATING TAINING_ARGS AND TRAINER
# =========================================================================
training_args = create_training_args(OUTPUT_DIR,TRAIN_BATCH,EVAL_BATCH,TRAIN_EPOCHES,LR,WEIGHT_DECAY,GRAD_ACCUM_STEPS,
                                     LOSS_ONLY,LR_SCHEDULAR,WARMUP_STEPS,FP16,REPORT_TO,SAVE_STRATEGY,
                                     SAVE_STEPS,LOGGING_STEPS,EVAL_STRATEGY,EVAL_STEPS,)

# Total optimizer updates, INCLUDING the restored first 1500.
training_args.max_steps = 152_588

# Enable only for the first transition to the expanded dataset.
training_args.ignore_data_skip = (
    os.environ.get("DATASET_CHANGED", "0") == "1"
)

trainer = create_trainer(
    training_args,
    model,
    train_dataset,
    None,
    collator,
)

if trainer.is_world_process_zero():
    wandb.init(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        id=WANDB_RUN_ID,
        resume=WANDB_RESUME,
        config={
            **vars(config),
            "stage": STAGE,
            "dataset_name": DATASET_NAME,
            "dataset_config": DATASET_CONFIG,
            "dataset_files": DATASET_FILES,
            "prepared_dataset_artifact": prepared_artifact_ref,
        },
    )

    wandb.use_artifact(
        prepared_artifact_ref,
        type="dataset",
    )
# =========================================================================
# SAVING CHECKPOINITS, RESUMING AND STARTING TRAINING
# =========================================================================
if last_checkpoint:
    training_result = trainer.train(
        resume_from_checkpoint=last_checkpoint
    )
else:
    training_result = trainer.train()

model_output_dir = os.path.join(
    OUTPUT_DIR,
    f"final-step-{trainer.state.global_step}",
)

trainer.save_model(model_output_dir)

if trainer.is_world_process_zero():
    tokenizer.save_pretrained(model_output_dir)

    weights_path = Path(OUTPUT_DIR) / "model_state.pt"
    config_path = Path(OUTPUT_DIR) / "model_config.json"

    unwrapped = trainer.accelerator.unwrap_model(trainer.model)
    torch.save(unwrapped.state_dict(), weights_path)

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(vars(config), f, indent=2)

    # Preserve stage-transfer files across Kaggle sessions.
    artifact = wandb.Artifact(
        f"modular-gpt-{STAGE}",
        type="model",
    )
    artifact.add_file(str(weights_path))
    artifact.add_file(str(config_path))
    wandb.log_artifact(artifact)

    print(f"Completed {STAGE}; weights saved at {weights_path}")
    print(f"Model metrics: {training_result.metrics}")

    wandb.finish()