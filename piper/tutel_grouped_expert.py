"""Primus grouped-GEMM experts for Tutel's routing and overlap engine."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor
from tutel.experts.ffn import FusedExpertsNetwork


GroupedGemm = Callable[..., Tensor]


def _primus_grouped_gemm(
    a: Tensor,
    b: Tensor,
    group_lens: Tensor,
    group_offs: Tensor,
    *,
    trans_b: bool,
    num_cu: int | None,
    schedule: str,
) -> Tensor:
    # Import lazily so CPU-only configuration and unit tests do not initialize
    # the ROCm runtime or require a visible GPU.
    import primus_turbo.pytorch as turbo

    return turbo.ops.grouped_gemm(
        a,
        b,
        group_lens,
        group_offs,
        trans_b=trans_b,
        num_cu=num_cu,
        schedule=schedule,
    )


class TutelPrimusGroupedExperts(FusedExpertsNetwork):
    """Drop-in Tutel FFN whose expert matmuls use Primus grouped GEMM.

    Tutel presents local expert inputs as a padded rectangular tensor with
    shape ``[experts, rows_per_expert, model_dim]``.  Flattening the first two
    dimensions and supplying uniform group lengths gives Primus one grouped
    launch while preserving Tutel's routing, capacity, and overlap semantics.
    """

    def __init__(
        self,
        *args,
        primus_schedule: str = "static",
        primus_num_cu: int = 0,
        grouped_gemm: GroupedGemm | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if primus_schedule not in {"static", "work_steal"}:
            raise ValueError(f"unsupported Primus schedule: {primus_schedule}")
        if primus_num_cu < 0:
            raise ValueError("primus_num_cu must be non-negative")
        if primus_schedule == "work_steal" and primus_num_cu:
            raise ValueError("work_steal requires primus_num_cu=0")
        self.primus_schedule = primus_schedule
        self.primus_num_cu = primus_num_cu
        self._grouped_gemm = grouped_gemm or _primus_grouped_gemm
        self._group_metadata: dict[
            tuple[str, int | None, int, int], tuple[Tensor, Tensor]
        ] = {}

    def _metadata(self, x: Tensor) -> tuple[Tensor, Tensor]:
        rows_per_expert = x.size(1)
        # Tutel overlap invokes the same expert on independent CUDA streams.
        # Metadata first created on one stream cannot be consumed immediately
        # by another without an event, so cache a copy per stream.
        stream_id = (
            int(torch.cuda.current_stream(x.device).cuda_stream)
            if x.is_cuda else 0
        )
        key = (x.device.type, x.device.index, rows_per_expert, stream_id)
        metadata = self._group_metadata.get(key)
        if metadata is None:
            group_lens = torch.full(
                (self.local_experts,),
                rows_per_expert,
                dtype=torch.int64,
                device=x.device,
            )
            group_offs = torch.arange(
                self.local_experts + 1,
                dtype=torch.int64,
                device=x.device,
            ) * rows_per_expert
            metadata = (group_lens, group_offs)
            self._group_metadata[key] = metadata
        return metadata

    def _gemm(self, x: Tensor, weight: Tensor, *, trans_b: bool) -> Tensor:
        group_lens, group_offs = self._metadata(x)
        flat = x.reshape(-1, x.size(-1))
        return self._grouped_gemm(
            flat,
            weight,
            group_lens,
            group_offs,
            trans_b=trans_b,
            num_cu=self.primus_num_cu or None,
            schedule=self.primus_schedule,
        )

    def forward(self, x: Tensor, ctx) -> Tensor:
        if self.skip_expert:
            return x
        if ctx.megablocks_size > 0:
            raise ValueError("Tutel grouped GEMM is incompatible with megablocks")
        if ctx.sharded_count != 1 or ctx.adaptive_degree != 1:
            raise ValueError(
                "Tutel grouped GEMM currently requires unsharded local experts"
            )
        if x.ndim != 3:
            raise ValueError(
                "Tutel grouped GEMM expects [experts, rows, hidden], "
                f"got {tuple(x.shape)}"
            )
        if x.size(0) != self.local_experts or x.size(2) != self.model_dim:
            raise ValueError(
                "Tutel grouped GEMM input does not match expert dimensions: "
                f"got {tuple(x.shape)}, experts={self.local_experts}, "
                f"model_dim={self.model_dim}"
            )

        with torch.autograd.profiler.record_function(
            "piper::tutel_primus_grouped_fc1"
        ):
            y = self._gemm(x, self.batched_fc1_w, trans_b=True)
        y = y.view(self.local_experts, x.size(1), self.hidden_size)
        if self.batched_fc1_bias is not None:
            y = y + self.batched_fc1_bias.unsqueeze(1)
        y = self.activation_fn(y)

        with torch.autograd.profiler.record_function(
            "piper::tutel_primus_grouped_fc2"
        ):
            y = self._gemm(y, self.batched_fc2_w, trans_b=False)
        y = y.view(self.local_experts, x.size(1), self.output_dim)
        if self.batched_fc2_bias is not None:
            y = y + self.batched_fc2_bias.unsqueeze(1)
        return y
