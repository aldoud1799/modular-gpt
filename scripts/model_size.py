from src.model_config import *
from src.model import load_tokenizer, create_model

tokenizer = load_tokenizer("gpt2")

config = create_model_config(
    CONTEXT_LENGTH, len(tokenizer),
    N_EMBD, N_HEAD, N_LAYER, N_KV_HEAD,
    HIDDEN_DIM, DROPOUT, ROPE_THETA,
)

model = create_model(config)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)
weight_bytes = sum(
    p.numel() * p.element_size() for p in model.parameters()
)

print(f"Total parameters:     {total_params:,}")
print(f"Model size:           {total_params / 1_000_000:.2f}M parameters")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Weight memory:        {weight_bytes / 1024**2:.2f} MiB")
print(f"FP16 weight estimate: {total_params * 2 / 1024**2:.2f} MiB")