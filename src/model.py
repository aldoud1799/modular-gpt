import torch.nn as nn
from transformers import AutoTokenizer
from .attention import create_transformer


class GPTModel(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.embedding = nn.Embedding(config.vocab_size,config.n_embd)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        self.transformer = create_transformer(config)
        self.final_layer_norm = nn.RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd,config.vocab_size)
        self.lm_head.weight = self.embedding.weight #weight tying saves memory

    def forward(self, input_ids, attention_mask=None, labels=None):
        x = self.embedding(input_ids)
        x = self.transformer(x)
        logits = self.lm_head(self.final_layer_norm(x))

        output = {"logits": logits}

        if labels is not None:
            output["loss"] = nn.functional.cross_entropy(
                logits[:, :-1, :].float().reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )

        return output
    
    def state_dict(self, destination=None, prefix="", keep_vars=False):
        state = super().state_dict(
            destination=destination,
            prefix=prefix,
            keep_vars=keep_vars,
        )

        key = prefix + "lm_head.weight"
        state[key] = state[key].to(device="cpu", copy=True)

        return state

def load_tokenizer(tokenizer_name):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer

def create_model(config):
    model = GPTModel(config)
    return model