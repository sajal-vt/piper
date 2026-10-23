from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class AttentionMoEBlock(nn.Module):
    """Legacy Piper attention-to-MoE composition without residuals."""

    def __init__(
        self,
        attention: nn.Module,
        moe: nn.Module,
        *,
        checkpoint_activation: bool = False,
        moe_forward: Callable[[torch.Tensor], torch.Tensor] | None = None,
        shared_experts: Sequence[nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.attn = attention
        self.moe = moe
        self.checkpoint_activation = checkpoint_activation
        self._moe_forward = moe_forward
        self.shared_experts = nn.ModuleList(shared_experts or ())

    def _attention(self, value: torch.Tensor) -> torch.Tensor:
        with torch.autograd.profiler.record_function("piper::attention"):
            output = self.attn(value)
        return output[0] if isinstance(output, tuple) else output

    def _moe(self, value: torch.Tensor) -> torch.Tensor:
        with torch.autograd.profiler.record_function("piper::moe"):
            if self._moe_forward is not None:
                output = self._moe_forward(value)
            else:
                output = self.moe(value)
        with torch.autograd.profiler.record_function("piper::shared_experts"):
            for expert in self.shared_experts:
                output = output + expert(value)
        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.checkpoint_activation:
            attention_output = checkpoint(
                self._attention, x, use_reentrant=False
            )
            return checkpoint(self._moe, attention_output, use_reentrant=False)
        return self._moe(self._attention(x))


class GPTPreNormMoEBlock(nn.Module):
    """GPT pre-norm attention/MoE block shared by Piper backends."""

    def __init__(
        self,
        attention: nn.Module,
        moe: nn.Module,
        model_dim: int,
        *,
        layernorm_epsilon: float = 1.0e-5,
        hidden_dropout: float = 0.1,
        checkpoint_activation: bool = False,
        moe_forward: Callable[[torch.Tensor], torch.Tensor] | None = None,
        shared_experts: Sequence[nn.Module] | None = None,
    ) -> None:
        super().__init__()
        if not 0.0 <= hidden_dropout < 1.0:
            raise ValueError("hidden_dropout must be in [0, 1)")
        self.attn = attention
        self.moe = moe
        self.input_layernorm = nn.LayerNorm(model_dim, eps=layernorm_epsilon)
        self.post_attention_layernorm = nn.LayerNorm(
            model_dim, eps=layernorm_epsilon
        )
        self.hidden_dropout = hidden_dropout
        self.checkpoint_activation = checkpoint_activation
        self._moe_forward = moe_forward
        self.shared_experts = nn.ModuleList(shared_experts or ())

    def _attention(self, value: torch.Tensor) -> torch.Tensor:
        with torch.autograd.profiler.record_function("piper::attention"):
            output = self.attn(value)
        return output[0] if isinstance(output, tuple) else output

    def _moe(self, value: torch.Tensor) -> torch.Tensor:
        with torch.autograd.profiler.record_function("piper::moe"):
            if self._moe_forward is not None:
                output = self._moe_forward(value)
            else:
                output = self.moe(value)
        with torch.autograd.profiler.record_function("piper::shared_experts"):
            for expert in self.shared_experts:
                output = output + expert(value)
        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.input_layernorm(x)
        if self.checkpoint_activation:
            attention_output = checkpoint(
                self._attention, normalized, use_reentrant=False
            )
        else:
            attention_output = self._attention(normalized)
        post_attention = x + nn.functional.dropout(
            attention_output,
            p=self.hidden_dropout,
            training=self.training,
        )
        normalized = self.post_attention_layernorm(post_attention)
        if self.checkpoint_activation:
            moe_output = checkpoint(self._moe, normalized, use_reentrant=False)
        else:
            moe_output = self._moe(normalized)
        return post_attention + nn.functional.dropout(
            moe_output,
            p=self.hidden_dropout,
            training=self.training,
        )
