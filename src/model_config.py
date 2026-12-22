CONTEXT_LENGTH = 256
BATCH_SIZE =2
VOCAB_SIZE =2
N_EMBD =256
N_HEAD =8
N_LAYER =4
N_KV_HEAD =4
HIDDEN_DIM =1024
DROPOUT =0.03
ROPE_THETA =10000

OUTPUT_DIR = r"C:\Users\PC\Desktop\Ai\Training\GPT\outputs"
DATASET_NAME = "roneneldan/TinyStories"

TRAIN_BATCH =1
EVAL_BATCH =1
TRAIN_EPOCHES =1
LR = 1e-4
WEIGHT_DECAY =0.01
GRAD_ACCUM_STEPS =16
LOSS_ONLY =True
LR_SCHEDULAR ="cosine"
WARMUP_STEPS = 10
FP16 = True
REPORT_TO = "none"
SAVE_STRATEGY = "steps"
SAVE_STEPS =250
LOGGING_STEPS =10
EVAL_STRATEGY ="steps"
EVAL_STEPS =250



class GPTConfig:
    def __init__(self,CONTEXT_LENGTH,BATCH_SIZE,VOCAB_SIZE,N_EMBD,N_HEAD,N_LAYER,N_KV_HEAD,HIDDEN_DIM,DROPOUT,ROPE_THETA):
        self.context_length = CONTEXT_LENGTH
        self.batch_size = BATCH_SIZE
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

def create_model_config(CONTEXT_LENGTH, BATCH_SIZE, VOCAB_SIZE, N_EMBD,
                        N_HEAD, N_LAYER, N_KV_HEAD, HIDDEN_DIM,
                        DROPOUT, ROPE_THETA):
    config = GPTConfig(
        CONTEXT_LENGTH=CONTEXT_LENGTH,
        BATCH_SIZE=BATCH_SIZE,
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