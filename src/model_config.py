from pathlib import Path
import wandb

CONTEXT_LENGTH = 2048
N_EMBD =1024
N_HEAD =16
N_LAYER =40
N_KV_HEAD =4
HIDDEN_DIM =4096
DROPOUT = 0.03
ROPE_THETA =10000


if Path("/kaggle/working").is_dir():
    BASE_DIR = Path("/kaggle/working")
elif Path("/content").is_dir():
    BASE_DIR = Path("/content")
else:
    BASE_DIR = Path(__file__).resolve().parents[1]

STAGE = "general"

DATASET_NAME = "HuggingFaceFW/fineweb-edu"
DATASET_CONFIG = "sample-10BT"

DATASET_FILES = {
    "train": ["sample/10BT/000_00000.parquet"],
}

"""
STAGE = "general"

DATASET_NAME = "nvidia/Nemotron-CC-v2"
DATASET_CONFIG = "High-Quality"
"""

PREVIOUS_STAGE = {
    "general": None,
    "fact-seeking": "general",
    "code": "fact-seeking",
}

if STAGE not in PREVIOUS_STAGE:
    raise ValueError(f"Unknown stage: {STAGE}")

OUTPUT_DIR = str(BASE_DIR / "outputs" / STAGE)
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

previous_stage = PREVIOUS_STAGE[STAGE]

PREVIOUS_STAGE_DIR = (
    BASE_DIR / "outputs" / previous_stage
    if previous_stage else None
)


TRAIN_BATCH =1
EVAL_BATCH =1
TRAIN_EPOCHES =1
LR = 1e-4
WEIGHT_DECAY =0.01
GRAD_ACCUM_STEPS =16
LOSS_ONLY =True

FP16 = True
REPORT_TO = "wandb"
SAVE_STRATEGY = "steps"
SAVE_STEPS =250
LOGGING_STEPS =10
EVAL_STRATEGY ="no"
EVAL_STEPS =0

LOSS_ONLY = True
LR_SCHEDULAR ="cosine"
WARMUP_STEPS = 200

# =========================================================================
# GPT MODEL CLASS
# =========================================================================

class GPTConfig:
    def __init__(self,CONTEXT_LENGTH,VOCAB_SIZE,N_EMBD,
                 N_HEAD,N_LAYER,N_KV_HEAD,HIDDEN_DIM,
                 DROPOUT,ROPE_THETA):
        self.context_length = CONTEXT_LENGTH
        self.vocab_size = VOCAB_SIZE
        self.n_embd =  N_EMBD
        self.n_head = N_HEAD
        self.n_layer = N_LAYER
        self.n_kv_head = N_KV_HEAD
        self.n_rep = self.n_head // self.n_kv_head
        self.head_dim = self.n_embd // self.n_head
        self.hidden_dim = HIDDEN_DIM
        self.dropout= DROPOUT #store value
        self.rope_theta = ROPE_THETA

# =========================================================================
# MODEL CREATING METHOD
# =========================================================================

def create_model_config(CONTEXT_LENGTH, VOCAB_SIZE, N_EMBD,
                        N_HEAD, N_LAYER, N_KV_HEAD, HIDDEN_DIM,
                        DROPOUT, ROPE_THETA):
    config = GPTConfig(
        CONTEXT_LENGTH=CONTEXT_LENGTH,
        VOCAB_SIZE=VOCAB_SIZE,
        N_EMBD=N_EMBD,
        N_HEAD=N_HEAD,
        N_LAYER=N_LAYER,
        N_KV_HEAD=N_KV_HEAD,
        HIDDEN_DIM=HIDDEN_DIM,
        DROPOUT=DROPOUT,
        ROPE_THETA=ROPE_THETA,
    )
    return config

# =========================================================================
# WEIGHTS & BIASES
# =========================================================================
WANDB_ENTITY = "abdullah-abbas-ilxonwat"
WANDB_PROJECT = "gpt-from-scratch"

WANDB_RUN_ID = f"modular-gpt-{STAGE}-01"
WANDB_RESUME = "allow"

WANDB_LOG_MODEL = "checkpoint"
WANDB_WATCH = "false"