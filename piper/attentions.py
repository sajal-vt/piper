"""Attention module required by Piper's public training driver.

The upstream snapshot imports this module but does not include it.  This is a
self-contained scaled-dot-product attention implementation matching the
author's Lux source checkout.
"""

import torch
import torch.nn.functional as F
from torch import nn


def repeat_kv(hidden_states, repeats):
    batch, heads, sequence, head_dim = hidden_states.shape
    if repeats == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, heads, repeats, sequence, head_dim
    )
    return hidden_states.reshape(batch, heads * repeats, sequence, head_dim)


def rotate_half(tensor):
    first, second = tensor.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class RotaryPositionEmbedding(nn.Module):
    def __init__(self, dim, max_seq_len=2048, base=10000):
        super().__init__()
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        frequencies = torch.outer(positions, inv_freq)
        embedding = torch.cat((frequencies, frequencies), dim=-1)
        self.register_buffer("cos", embedding.cos(), persistent=False)
        self.register_buffer("sin", embedding.sin(), persistent=False)

    def forward(self, seq_len):
        if seq_len > self.cos.shape[0]:
            raise ValueError(
                f"sequence length {seq_len} exceeds rotary limit "
                f"{self.cos.shape[0]}"
            )
        return self.cos[:seq_len], self.sin[:seq_len]


def apply_rotary_pos_emb(queries, keys, cosine, sine):
    cosine = cosine.unsqueeze(0).unsqueeze(0)
    sine = sine.unsqueeze(0).unsqueeze(0)
    return (
        queries * cosine + rotate_half(queries) * sine,
        keys * cosine + rotate_half(keys) * sine,
    )


class AttentionSDPA(nn.Module):
    def __init__(
        self,
        dim,
        num_attention_heads,
        attention_dropout=0.0,
        use_rotary_pos_emb=False,
        max_position_embeddings=4096,
        attention_type="MHA",
    ):
        super().__init__()
        self.hidden_size = dim
        self.num_heads = num_attention_heads
        self.head_dim = dim // num_attention_heads
        self.attention_type = attention_type
        self.attention_dropout = attention_dropout
        self.use_rotary_pos_emb = use_rotary_pos_emb

        if dim % num_attention_heads:
            raise ValueError("model dimension must be divisible by head count")
        if attention_type == "MHA":
            self.num_key_value_heads = num_attention_heads
        elif attention_type == "GQA":
            self.num_key_value_heads = max(1, num_attention_heads // 4)
        elif attention_type == "MQA":
            self.num_key_value_heads = 1
        else:
            raise ValueError(f"unsupported attention type: {attention_type}")
        self.num_key_value_groups = (
            num_attention_heads // self.num_key_value_heads
        )

        self.q_proj = nn.Linear(dim, num_attention_heads * self.head_dim,
                                bias=False)
        self.k_proj = nn.Linear(dim,
                                self.num_key_value_heads * self.head_dim,
                                bias=False)
        self.v_proj = nn.Linear(dim,
                                self.num_key_value_heads * self.head_dim,
                                bias=False)
        self.o_proj = nn.Linear(num_attention_heads * self.head_dim, dim,
                                bias=False)
        if use_rotary_pos_emb:
            self.rotary_emb = RotaryPositionEmbedding(
                self.head_dim, max_seq_len=max_position_embeddings
            )

    def forward(self, inputs, cache=None):
        batch, sequence, _ = inputs.shape
        queries = self.q_proj(inputs).view(
            batch, sequence, self.num_heads, self.head_dim
        ).transpose(1, 2)
        keys = self.k_proj(inputs).view(
            batch, sequence, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        values = self.v_proj(inputs).view(
            batch, sequence, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        if self.use_rotary_pos_emb:
            cosine, sine = self.rotary_emb(sequence)
            queries, keys = apply_rotary_pos_emb(
                queries, keys, cosine, sine
            )
        if cache is not None:
            past_keys, past_values = cache
            if past_keys is not None:
                keys = torch.cat((past_keys, keys), dim=2)
                values = torch.cat((past_values, values), dim=2)
            cache = (keys, values)
        if self.num_key_value_groups > 1:
            keys = repeat_kv(keys, self.num_key_value_groups)
            values = repeat_kv(values, self.num_key_value_groups)

        with torch.nn.attention.sdpa_kernel(
            torch.nn.attention.SDPBackend.FLASH_ATTENTION
        ):
            output = F.scaled_dot_product_attention(
                queries,
                keys,
                values,
                dropout_p=self.attention_dropout if self.training else 0.0,
                is_causal=cache is None,
            )
        output = output.transpose(1, 2).contiguous().view(
            batch, sequence, self.hidden_size
        )
        return self.o_proj(output), cache
