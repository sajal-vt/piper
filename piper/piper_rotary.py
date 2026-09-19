from __future__ import annotations

import torch


def rotate_half(value: torch.Tensor) -> torch.Tensor:
    first, second = value.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rotary_pos_emb(
    queries: torch.Tensor,
    keys: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply full-head RoPE tables without duplicating their last dimension."""

    query_length = queries.shape[-2]
    key_length = keys.shape[-2]
    query_cosine = cosine[:query_length].to(queries).unsqueeze(0).unsqueeze(0)
    query_sine = sine[:query_length].to(queries).unsqueeze(0).unsqueeze(0)
    key_cosine = cosine[:key_length].to(keys).unsqueeze(0).unsqueeze(0)
    key_sine = sine[:key_length].to(keys).unsqueeze(0).unsqueeze(0)
    if query_cosine.shape[-1] != queries.shape[-1]:
        raise ValueError("RoPE table width must equal the query head dimension")
    if key_cosine.shape[-1] != keys.shape[-1]:
        raise ValueError("RoPE table width must equal the key head dimension")
    return (
        queries * query_cosine + rotate_half(queries) * query_sine,
        keys * key_cosine + rotate_half(keys) * key_sine,
    )
