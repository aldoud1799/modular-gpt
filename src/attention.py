import torch,torch.nn as nn
import torch.utils.checkpoint as checkpoint
import math
# =========================================================================
# SWIGLU
# =========================================================================
class Swiglu(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.gate_proj = nn.Linear(config.n_embd,config.hidden_dim)
        self.value_proj = nn.Linear(config.n_embd,config.hidden_dim)
        self.down_proj = nn.Linear(config.hidden_dim,config.n_embd)
    def forward(self,x):
        gate = nn.functional.silu(self.gate_proj(x))
        value = self.value_proj(x)
        out = gate * value
        return self.down_proj(out)
# =========================================================================
# ROPE
# =========================================================================
class RoPE(nn.Module):
    def __init__(self,config):
        super().__init__()
        inv_freq = 1.0 / (config.rope_theta **(torch.arange(0,config.head_dim,2)/config.head_dim))
        positions = torch.arange(config.context_length)
        angels = torch.outer(positions,inv_freq)
        self.register_buffer("cos",torch.cos(angels))
        self.register_buffer("sin",torch.sin(angels))
    def forward(self,x):
        x1 =x[...,0::2]
        x2 =x[...,1::2]
        cos = self.cos[:x.shape[2]].unsqueeze(0).unsqueeze(0)
        sin = self.sin[:x.shape[2]].unsqueeze(0).unsqueeze(0)
        rotated_x1 = x1 * cos - x2 * sin 
        rotated_x2 = x1 * sin + x2 * cos
        out = torch.empty_like(x)
        out[...,0::2] = rotated_x1
        out[...,1::2] = rotated_x2
        return out
# =========================================================================
# GQA
# =========================================================================
class GQA(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.n_embd = config.n_embd
        self.head_dim = config.head_dim
        self.n_kv_head = config.n_kv_head
        self.n_head = config.n_head
        self.context_length = config.context_length
        self.n_rep = config.n_rep
        self.dropout = config.dropout
        self.q_proj =nn.Linear(self.n_embd,self.n_head * self.head_dim)
        self.k_proj = nn.Linear(self.n_embd,self.n_kv_head * self.head_dim)
        self.v_proj = nn.Linear(self.n_embd,self.n_kv_head * self.head_dim)
        self.o_proj = nn.Linear(self.n_embd,self.n_embd)
        self.rope = RoPE(config)
        self.register_buffer("causal_mask",torch.tril(torch.ones(self.context_length,self.context_length)))
        self.dropout = nn.Dropout(self.dropout)
        def forward(self, x):
        batch_size, context_length, _ = x.shape

        # Project inputs into query, key, and value heads.
        q = self.q_proj(x).reshape(
            batch_size, context_length, self.n_head, self.head_dim
        ).transpose(1, 2)

        k = self.k_proj(x).reshape(
            batch_size, context_length, self.n_kv_head, self.head_dim
        ).transpose(1, 2)

        v = self.v_proj(x).reshape(
            batch_size, context_length, self.n_kv_head, self.head_dim
        ).transpose(1, 2)

        # Apply rotary position embeddings.
        q = self.rope(q)
        k = self.rope(k)

        # Match the number of key/value heads to query heads.
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)

        # Built-in scaled dot-product attention.
        # is_causal=True prevents attending to future tokens.
        attention_output = nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=True,
        )

        # Merge attention heads and apply the existing output layers.
        attention_output = attention_output.transpose(1, 2).reshape(
            batch_size, context_length, self.n_embd
        )
        attention_output = self.dropout(attention_output)

        return self.o_proj(attention_output)
# =========================================================================
# TRANSFORMER BLOCK
# =========================================================================
class Transformerblock(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.layer_norm_1 = nn.RMSNorm(config.n_embd)
        self.attention = GQA(config)
        self.layer_norm_2 = nn.RMSNorm(config.n_embd)
        self.mlp = Swiglu(config)
    def forward(self,x):
        orignal_x = x
        x = self.layer_norm_1(x)
        attention_output = self.attention(x)
        x = orignal_x + attention_output
        orignal_x = x
        x = self.layer_norm_2(x)
        mlp_output = self.mlp(x)
        x = mlp_output + orignal_x
        return x
# =========================================================================
# TRANSFORMER STACK
# =========================================================================
class TransformerStack(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.blocks = nn.ModuleList([Transformerblock(config) for _ in range(config.n_layer)])
    def forward(self,x):
        for block in self.blocks:
            x = checkpoint.checkpoint(block,x,use_reentrant=False)
        return x

def create_transformer(config):
    transformer = TransformerStack(config)
    return transformer