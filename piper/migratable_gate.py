"""A Tutel-compatible top-k gate with dynamic expert placement."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class MigratableTopKGate(nn.Module):
    """Keep router semantics logical while emitting physical-slot logits.

    ``physical_to_logical[p]`` gives the logical expert currently stored in
    physical dispatch slot ``p``.  Tutel can use this class through its
    ``gate_type={'type': 'custom', 'module': MigratableTopKGate, ...}`` API.
    """

    def __init__(
        self,
        model_dim: int,
        num_global_experts: int,
        k: int = 1,
        fp32_gate: bool = False,
        **options,
    ) -> None:
        super().__init__()
        if model_dim <= 0:
            raise ValueError("model_dim must be positive")
        if num_global_experts <= 0:
            raise ValueError("num_global_experts must be positive")
        unknown = set(options) - {"capacity_factor", "gate_noise"}
        if unknown:
            raise ValueError(f"unrecognized gate options: {sorted(unknown)}")

        self.wg = nn.Linear(
            model_dim,
            num_global_experts,
            bias=False,
            dtype=torch.float32 if fp32_gate else None,
        )
        self.top_k = min(num_global_experts, int(k))
        if self.top_k <= 0:
            raise ValueError("k must be positive")
        self.fp32_gate = fp32_gate
        self.capacity_factor = float(options.get("capacity_factor", 1.0))
        self.gate_noise = float(options.get("gate_noise", 0.0))
        self.register_buffer(
            "physical_to_logical",
            torch.arange(num_global_experts, dtype=torch.int64),
        )

    @property
    def num_global_experts(self) -> int:
        return int(self.physical_to_logical.numel())

    def logical_logits(self, inputs: Tensor) -> Tensor:
        gate = self.wg.float() if self.fp32_gate else self.wg
        return gate(inputs.to(dtype=gate.weight.dtype))

    def forward(self, inputs: Tensor) -> Tensor:
        logits = self.logical_logits(inputs)
        return logits.index_select(1, self.physical_to_logical)

    @torch.no_grad()
    def set_placement(self, physical_to_logical: Tensor) -> None:
        placement = physical_to_logical.to(
            device=self.physical_to_logical.device,
            dtype=torch.int64,
        )
        self._validate_placement(placement)
        self.physical_to_logical.copy_(placement)

    @torch.no_grad()
    def swap_physical_slots(self, first: int, second: int) -> None:
        self._validate_slot(first)
        self._validate_slot(second)
        if first == second:
            return
        first_value = self.physical_to_logical[first].clone()
        self.physical_to_logical[first] = self.physical_to_logical[second]
        self.physical_to_logical[second] = first_value

    def logical_to_physical(self) -> Tensor:
        inverse = torch.empty_like(self.physical_to_logical)
        physical = torch.arange(
            self.num_global_experts,
            dtype=torch.int64,
            device=self.physical_to_logical.device,
        )
        inverse.scatter_(0, self.physical_to_logical, physical)
        return inverse

    def validate_placement(self) -> None:
        self._validate_placement(self.physical_to_logical)

    def _validate_slot(self, slot: int) -> None:
        if not 0 <= slot < self.num_global_experts:
            raise IndexError(f"physical expert slot out of range: {slot}")

    def _validate_placement(self, placement: Tensor) -> None:
        if placement.ndim != 1 or placement.numel() != self.num_global_experts:
            raise ValueError(
                "placement must be a vector with one entry per global expert"
            )
        expected = torch.arange(
            self.num_global_experts,
            dtype=torch.int64,
            device=placement.device,
        )
        if not torch.equal(torch.sort(placement).values, expected):
            raise ValueError("placement must be a permutation of expert IDs")
