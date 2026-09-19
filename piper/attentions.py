from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .piper_rotary import apply_rotary_pos_emb
else:
    from piper_rotary import apply_rotary_pos_emb


def repeat_kv(hidden_states: torch.Tensor, repetitions: int) -> torch.Tensor:
    """Expand key/value heads for grouped- or multi-query attention."""

    batch, heads, sequence_length, head_dim = hidden_states.shape
    if repetitions == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, heads, repetitions, sequence_length, head_dim
    )
    return hidden_states.reshape(
        batch, heads * repetitions, sequence_length, head_dim
    )


class RotaryPositionEmbedding(nn.Module):
    def __init__(
        self, dim: int, max_seq_len: int = 2048, base: float = 10000.0
    ) -> None:
        super().__init__()
        if dim % 2:
            raise ValueError("rotary head dimension must be even")
        inverse_frequency = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        frequencies = torch.outer(positions, inverse_frequency)
        embedding = torch.cat((frequencies, frequencies), dim=-1)
        self.max_seq_len = max_seq_len
        self.register_buffer("cosine", embedding.cos(), persistent=False)
        self.register_buffer("sine", embedding.sin(), persistent=False)

    def forward(
        self, sequence_length: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if sequence_length > self.max_seq_len:
            raise ValueError(
                f"sequence length {sequence_length} exceeds maximum "
                f"{self.max_seq_len}"
            )
        return self.cosine[:sequence_length], self.sine[:sequence_length]


class AttentionSDPA(nn.Module):
    """Self-attention using PyTorch scaled-dot-product attention."""

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_dropout: float = 0.0,
        use_rotary_pos_emb: bool = False,
        max_position_embeddings: int = 2048,
        attention_type: str = "MHA",
    ) -> None:
        super().__init__()
        if dim % num_attention_heads:
            raise ValueError("model dimension must divide attention heads")
        if attention_type not in {"MHA", "GQA", "MQA"}:
            raise ValueError(f"unsupported attention type: {attention_type}")

        self.hidden_size = dim
        self.num_heads = num_attention_heads
        self.head_dim = dim // num_attention_heads
        self.attention_type = attention_type
        if attention_type == "MQA":
            self.num_key_value_heads = 1
        elif attention_type == "GQA":
            self.num_key_value_heads = max(1, num_attention_heads // 4)
        else:
            self.num_key_value_heads = num_attention_heads
        if num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "key/value head count must divide the attention head count"
            )
        self.num_key_value_groups = (
            num_attention_heads // self.num_key_value_heads
        )
        self.attention_dropout = attention_dropout
        self.use_rotary_pos_emb = use_rotary_pos_emb

        self.q_proj = nn.Linear(dim, num_attention_heads * self.head_dim,
                                bias=False)
        self.k_proj = nn.Linear(
            dim, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            dim, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(num_attention_heads * self.head_dim, dim,
                                bias=False)
        if use_rotary_pos_emb:
            self.rotary_emb = RotaryPositionEmbedding(
                self.head_dim, max_seq_len=max_position_embeddings
            )

    def forward(
        self,
        value: torch.Tensor,
        cache: tuple[torch.Tensor | None, torch.Tensor | None] | None = None,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        batch, sequence_length, _ = value.shape
        queries = self.q_proj(value).view(
            batch, sequence_length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        keys = self.k_proj(value).view(
            batch, sequence_length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        values = self.v_proj(value).view(
            batch, sequence_length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        past_keys = None if cache is None else cache[0]
        past_values = None if cache is None else cache[1]
        if self.use_rotary_pos_emb:
            past_length = 0 if past_keys is None else past_keys.shape[2]
            cosine, sine = self.rotary_emb(past_length + sequence_length)
            cosine = cosine[past_length:]
            sine = sine[past_length:]
            queries, keys = apply_rotary_pos_emb(
                queries, keys, cosine, sine
            )

        if past_keys is not None:
            keys = torch.cat((past_keys, keys), dim=2)
            values = torch.cat((past_values, values), dim=2)
        next_cache = (keys, values) if cache is not None else None

        keys_for_attention = repeat_kv(keys, self.num_key_value_groups)
        values_for_attention = repeat_kv(values, self.num_key_value_groups)
        attention = F.scaled_dot_product_attention(
            queries,
            keys_for_attention,
            values_for_attention,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=cache is None,
        )
        attention = attention.transpose(1, 2).contiguous().view(
            batch, sequence_length, self.hidden_size
        )
        return self.o_proj(attention), next_cache
