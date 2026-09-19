"""Dropless, uneven MoE dispatch backed by Primus grouped GEMM.

The dispatch layout sent over the network is source-major: every source rank
sends one contiguous chunk to each destination, with that chunk ordered by
the destination's local expert id.  A receiving rank therefore sees
``[source, local_expert]`` chunks.  Primus expects expert-major input, so this
module applies an explicit permutation before the grouped GEMMs and its
inverse before the return all-to-all.

Importing this module does not import Primus.  Primus is loaded lazily on the
first grouped GEMM so CPU-only routing and permutation tests remain possible.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn


GroupedGemm = Callable[[Tensor, Tensor, Tensor], Tensor]


class _RestoreUnevenBackward(torch.autograd.Function):
    """Attach an asynchronously received tensor to its send-side edge."""

    @staticmethod
    def forward(
        ctx,
        received: Tensor,
        sent: Tensor,
        group: dist.ProcessGroup,
        send_splits: Sequence[int],
        recv_splits: Sequence[int],
    ) -> Tensor:
        ctx.group = group
        ctx.send_splits = tuple(int(value) for value in send_splits)
        ctx.recv_splits = tuple(int(value) for value in recv_splits)
        return received

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        grad_sent = uneven_all_to_all(
            grad_output,
            ctx.recv_splits,
            ctx.send_splits,
            ctx.group,
        )
        return None, grad_sent, None, None, None


def _launch_all_to_all_single(
    input_tensor: Tensor,
    input_splits: Sequence[int],
    output_splits: Sequence[int],
    group: dist.ProcessGroup | None,
) -> tuple[Tensor, Callable[[], Tensor]]:
    """Launch variable all-to-all and return an autograd-aware completion."""

    input_splits = [int(value) for value in input_splits]
    output_splits = [int(value) for value in output_splits]
    if group is None or not dist.is_initialized() or dist.get_world_size(group) == 1:
        if input_splits != output_splits:
            raise ValueError("single-rank input and output splits must match")
        return input_tensor, lambda: input_tensor

    if input_tensor.shape[0] != sum(input_splits):
        raise ValueError(
            f"input has {input_tensor.shape[0]} rows but splits sum to "
            f"{sum(input_splits)}"
        )

    group_rank = dist.get_rank(group)
    needs_dummy = sum(input_splits) == 0 or sum(output_splits) == 0
    adjusted_input_splits = input_splits.copy()
    adjusted_output_splits = output_splits.copy()
    work_input = input_tensor.contiguous()
    if needs_dummy:
        adjusted_input_splits[group_rank] += 1
        adjusted_output_splits[group_rank] += 1
        send_position = sum(input_splits[:group_rank])
        dummy = input_tensor.new_zeros((1, *input_tensor.shape[1:]))
        work_input = torch.cat(
            (input_tensor[:send_position], dummy, input_tensor[send_position:]),
            dim=0,
        )

    output = input_tensor.new_empty(
        (sum(adjusted_output_splits), *input_tensor.shape[1:])
    )
    with torch.autograd.profiler.record_function(
        "piper::expert_all_to_all_async_launch"
    ):
        work = dist.all_to_all_single(
            output,
            work_input,
            output_split_sizes=adjusted_output_splits,
            input_split_sizes=adjusted_input_splits,
            group=group,
            async_op=True,
        )

    def finish() -> Tensor:
        work.wait()
        received = output
        if needs_dummy:
            recv_position = sum(output_splits[:group_rank])
            received = torch.cat(
                (output[:recv_position], output[recv_position + 1 :]), dim=0
            )
        return _RestoreUnevenBackward.apply(
            received,
            input_tensor,
            group,
            input_splits,
            output_splits,
        )

    return output, finish


def build_expert_permutation(
    counts_by_source: Tensor,
    *,
    device: torch.device | None = None,
    total_rows: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return source-major -> expert-major ordering and its inverse.

    ``counts_by_source[s, e]`` is the number of rows received from source
    rank ``s`` for local expert ``e``.  The returned ``order`` satisfies
    ``expert_major = source_major.index_select(0, order)``.  The returned
    ``inverse`` restores source-major order.
    """

    if counts_by_source.ndim != 2:
        raise ValueError("counts_by_source must have shape [sources, experts]")
    if device is None:
        device = counts_by_source.device

    counts = counts_by_source.detach().to(device=device, dtype=torch.int64)
    num_sources, num_experts = counts.shape
    flat_counts = counts.reshape(-1)
    if total_rows is None:
        total_rows = int(flat_counts.sum().item())
    chunk_ids = torch.repeat_interleave(
        torch.arange(num_sources * num_experts, device=device),
        flat_counts,
        output_size=total_rows,
    )
    local_expert_ids = torch.remainder(chunk_ids, num_experts)
    order = torch.argsort(local_expert_ids, stable=True)
    inverse = torch.empty_like(order)
    if order.numel():
        inverse[order] = torch.arange(order.numel(), device=device)
    group_lens = counts.sum(dim=0)
    return order, inverse, group_lens


def _run_all_to_all_single(
    input_tensor: Tensor,
    input_splits: Sequence[int],
    output_splits: Sequence[int],
    group: dist.ProcessGroup,
) -> Tensor:
    """Variable all-to-all with a self dummy for completely empty ranks.

    RCCL versions used by ELMoE can reject a rank whose total send or receive
    count is zero.  A one-row self transfer keeps the collective valid and is
    removed from the result afterward.  Per-peer zero splits are preserved.
    """

    input_splits = [int(value) for value in input_splits]
    output_splits = [int(value) for value in output_splits]
    send_total = sum(input_splits)
    recv_total = sum(output_splits)
    if input_tensor.shape[0] != send_total:
        raise ValueError(
            f"input has {input_tensor.shape[0]} rows but splits sum to {send_total}"
        )

    group_rank = dist.get_rank(group)
    needs_dummy = send_total == 0 or recv_total == 0
    if needs_dummy:
        adjusted_input_splits = input_splits.copy()
        adjusted_output_splits = output_splits.copy()
        adjusted_input_splits[group_rank] += 1
        adjusted_output_splits[group_rank] += 1
        send_position = sum(input_splits[:group_rank])
        dummy = input_tensor.new_zeros((1, *input_tensor.shape[1:]))
        work_input = torch.cat(
            (input_tensor[:send_position], dummy, input_tensor[send_position:]),
            dim=0,
        )
    else:
        adjusted_input_splits = input_splits
        adjusted_output_splits = output_splits
        work_input = input_tensor

    output = input_tensor.new_empty(
        (sum(adjusted_output_splits), *input_tensor.shape[1:])
    )
    with torch.autograd.profiler.record_function("piper::expert_all_to_all"):
        dist.all_to_all_single(
            output,
            work_input.contiguous(),
            output_split_sizes=adjusted_output_splits,
            input_split_sizes=adjusted_input_splits,
            group=group,
        )

    if needs_dummy:
        recv_position = sum(output_splits[:group_rank])
        output = torch.cat(
            (output[:recv_position], output[recv_position + 1 :]), dim=0
        )
    return output


class _UnevenAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        group: dist.ProcessGroup,
        input_tensor: Tensor,
        input_splits: Sequence[int],
        output_splits: Sequence[int],
    ) -> Tensor:
        ctx.group = group
        ctx.input_splits = tuple(int(value) for value in input_splits)
        ctx.output_splits = tuple(int(value) for value in output_splits)
        return _run_all_to_all_single(
            input_tensor, ctx.input_splits, ctx.output_splits, group
        )

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        grad_input = _UnevenAllToAll.apply(
            ctx.group,
            grad_output,
            ctx.output_splits,
            ctx.input_splits,
        )
        return None, grad_input, None, None


def uneven_all_to_all(
    input_tensor: Tensor,
    input_splits: Sequence[int],
    output_splits: Sequence[int],
    group: dist.ProcessGroup | None,
) -> Tensor:
    """Autograd-aware variable all-to-all, or identity for a single rank."""

    if group is None or not dist.is_initialized() or dist.get_world_size(group) == 1:
        if list(input_splits) != list(output_splits):
            raise ValueError("single-rank input and output splits must match")
        return input_tensor
    return _UnevenAllToAll.apply(group, input_tensor, input_splits, output_splits)


def _primus_grouped_gemm(schedule: str) -> GroupedGemm:
    def run(a: Tensor, b: Tensor, group_lens: Tensor) -> Tensor:
        import primus_turbo.pytorch as turbo

        with torch.autograd.profiler.record_function("piper::grouped_gemm"):
            return turbo.ops.grouped_gemm(
                a,
                b,
                group_lens,
                trans_b=False,
                schedule=schedule,
            )

    return run


class PrimusUnevenMoE(nn.Module):
    """Top-k uneven MoE with optional capacity truncation and variable-M GEMMs."""

    def __init__(
        self,
        model_dim: int,
        hidden_size: int,
        num_local_experts: int,
        top_k: int,
        *,
        group: dist.ProcessGroup | None = None,
        fp32_gate: bool = True,
        gate_seed: int = 1,
        expert_seed: int = 1,
        schedule: str = "static",
        activation: str = "relu",
        capacity_factor: float = 0.0,
        routing_policy: str = "piper",
        overlap_degree: int = 1,
        grouped_gemm: GroupedGemm | None = None,
    ) -> None:
        super().__init__()
        if schedule not in {"static", "work_steal"}:
            raise ValueError(f"unsupported Primus schedule: {schedule}")
        if activation not in {"relu", "gelu"}:
            raise ValueError(f"unsupported expert activation: {activation}")
        if capacity_factor < 0.0:
            raise ValueError("capacity_factor must be non-negative")
        if routing_policy not in {"piper", "tutel"}:
            raise ValueError(f"unsupported routing policy: {routing_policy}")
        if overlap_degree < 1:
            raise ValueError("overlap_degree must be positive")

        self.group = group
        self.ep_size = (
            dist.get_world_size(group)
            if group is not None and dist.is_initialized()
            else 1
        )
        self.num_local_experts = num_local_experts
        self.num_global_experts = num_local_experts * self.ep_size
        self.top_k = top_k
        self.fp32_gate = fp32_gate
        self.schedule = schedule
        self.activation = activation
        self.capacity_factor = capacity_factor
        self.routing_policy = routing_policy
        self.overlap_degree = overlap_degree
        if not 1 <= top_k <= self.num_global_experts:
            raise ValueError(
                f"top_k={top_k} must be within [1, {self.num_global_experts}]"
            )

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(gate_seed)
            gate_dtype = torch.float32 if fp32_gate else torch.get_default_dtype()
            self.gate = nn.Linear(
                model_dim,
                self.num_global_experts,
                bias=False,
                dtype=gate_dtype,
            )

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(expert_seed)
            self.w1 = nn.Parameter(
                torch.empty(num_local_experts, model_dim, hidden_size)
            )
            self.w2 = nn.Parameter(
                torch.empty(num_local_experts, hidden_size, model_dim)
            )
            bound1 = 1.0 / math.sqrt(model_dim)
            bound2 = 1.0 / math.sqrt(hidden_size)
            nn.init.uniform_(self.w1, -bound1, bound1)
            nn.init.uniform_(self.w2, -bound2, bound2)

        self.w1.skip_allreduce = True
        self.w2.skip_allreduce = True
        self.register_buffer(
            "dispatch_count",
            torch.zeros(self.num_global_experts, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "admitted_dispatch_count",
            torch.zeros(self.num_global_experts, dtype=torch.int64),
            persistent=False,
        )
        self.l_aux: Tensor | None = None
        self._grouped_gemm = grouped_gemm or _primus_grouped_gemm(schedule)

    def _exchange_counts(self, send_counts: Tensor) -> Tensor:
        if self.ep_size == 1:
            return send_counts.clone()
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts.contiguous(), group=self.group)
        return recv_counts

    def _expert_forward(
        self,
        received: Tensor,
        recv_counts: Tensor,
        recv_rows: int,
    ) -> Tensor:
        expert_order, inverse_order, group_lens = build_expert_permutation(
            recv_counts,
            device=received.device,
            total_rows=recv_rows,
        )
        expert_input = received.index_select(0, expert_order)
        hidden = self._grouped_gemm(expert_input, self.w1, group_lens)
        hidden = F.gelu(hidden) if self.activation == "gelu" else F.relu(hidden)
        expert_output = self._grouped_gemm(hidden, self.w2, group_lens)
        return expert_output.index_select(0, inverse_order)

    def _overlapped_dispatch(
        self,
        send_tokens: Tensor,
        chunk_send_counts: Tensor,
    ) -> Tensor:
        """Pipeline packed A2A and expert compute across route chunks.

        All forward dispatch collectives are enqueued first.  Expert compute
        for an earlier chunk can then run while later dispatches progress;
        each reverse collective is enqueued as soon as its chunk finishes.
        """

        degree = self.overlap_degree
        send_count_blocks = chunk_send_counts.view(
            degree, self.ep_size, self.num_local_experts
        ).permute(1, 0, 2).contiguous()
        if self.ep_size == 1:
            recv_count_blocks = send_count_blocks.clone()
        else:
            recv_count_blocks = torch.empty_like(send_count_blocks)
            dist.all_to_all_single(
                recv_count_blocks,
                send_count_blocks,
                group=self.group,
            )
        recv_chunk_counts = recv_count_blocks.permute(1, 0, 2).contiguous()

        send_chunk_counts = send_count_blocks.permute(1, 0, 2)
        split_values = torch.stack(
            (
                send_chunk_counts.sum(dim=2),
                recv_chunk_counts.sum(dim=2),
            )
        ).to(device="cpu").tolist()
        send_splits_by_chunk, recv_splits_by_chunk = split_values
        send_rows_by_chunk = [sum(values) for values in send_splits_by_chunk]
        send_chunks = send_tokens.split(send_rows_by_chunk, dim=0)

        dispatches = []
        for chunk, send_splits, recv_splits in zip(
            send_chunks, send_splits_by_chunk, recv_splits_by_chunk
        ):
            _, finish = _launch_all_to_all_single(
                chunk, send_splits, recv_splits, self.group
            )
            dispatches.append(finish)

        combines = []
        for chunk_id, (finish_dispatch, send_splits, recv_splits) in enumerate(
            zip(dispatches, send_splits_by_chunk, recv_splits_by_chunk)
        ):
            received = finish_dispatch()
            source_major_output = self._expert_forward(
                received,
                recv_chunk_counts[chunk_id],
                sum(recv_splits),
            )
            _, finish_combine = _launch_all_to_all_single(
                source_major_output,
                recv_splits,
                send_splits,
                self.group,
            )
            combines.append(finish_combine)

        return torch.cat([finish() for finish in combines], dim=0)

    def forward(self, inputs: Tensor) -> Tensor:
        original_shape = inputs.shape
        if inputs.ndim < 2 or inputs.shape[-1] != self.gate.in_features:
            raise ValueError(
                f"expected [..., {self.gate.in_features}] input, got {original_shape}"
            )
        tokens = inputs.reshape(-1, original_shape[-1])

        gate_input = tokens.float() if self.fp32_gate else tokens
        gate_weight = self.gate.weight.float() if self.fp32_gate else self.gate.weight
        probabilities = F.softmax(F.linear(gate_input, gate_weight), dim=-1)
        route_weights, route_experts = torch.topk(
            probabilities, k=self.top_k, dim=-1
        )
        route_weights = route_weights / route_weights.sum(dim=-1, keepdim=True)

        probability_density = probabilities.mean(dim=0)
        if self.routing_policy == "tutel":
            # Tutel's GShard loss measures load using only the first-choice
            # route, even when the gate selects top-k experts.
            route_density = F.one_hot(
                route_experts[:, 0], num_classes=self.num_global_experts
            ).float().mean(dim=0)
        else:
            route_mask = F.one_hot(
                route_experts, num_classes=self.num_global_experts
            ).sum(dim=1)
            route_density = route_mask.float().mean(dim=0) / self.top_k
        self.l_aux = self.num_global_experts * torch.sum(
            probability_density * route_density
        )

        if self.routing_policy == "tutel":
            # Tutel assigns capacity to all first-choice routes before any
            # second-choice routes, and so on.  Choice-major flattening plus
            # the stable expert sort below reproduces that admission order
            # without materializing Tutel's padded dispatch tensor.
            flat_experts = route_experts.transpose(0, 1).reshape(-1)
            flat_weights = route_weights.transpose(0, 1).reshape(-1)
            token_indices = torch.arange(
                tokens.shape[0], device=tokens.device, dtype=torch.long
            ).repeat(self.top_k)
        else:
            flat_experts = route_experts.reshape(-1)
            flat_weights = route_weights.reshape(-1)
            token_indices = torch.arange(
                tokens.shape[0], device=tokens.device, dtype=torch.long
            ).repeat_interleave(self.top_k)
        raw_counts = torch.bincount(
            flat_experts, minlength=self.num_global_experts
        ).to(torch.int64)
        self.dispatch_count = raw_counts.detach()

        sort_order = torch.argsort(flat_experts, stable=True)
        if self.capacity_factor > 0.0:
            samples_per_expert = (
                tokens.shape[0] + self.num_global_experts - 1
            ) // self.num_global_experts
            capacity = self.top_k * int(
                self.capacity_factor * samples_per_expert
            )
            sorted_experts = flat_experts.index_select(0, sort_order)
            expert_starts = torch.cumsum(raw_counts, dim=0) - raw_counts
            positions = torch.arange(
                sort_order.numel(), device=tokens.device, dtype=torch.int64
            ) - torch.repeat_interleave(expert_starts, raw_counts)
            sort_order = sort_order[positions < capacity]
            sorted_experts = sorted_experts[positions < capacity]
            counts = torch.bincount(
                sorted_experts, minlength=self.num_global_experts
            ).to(torch.int64)
        else:
            counts = raw_counts
        self.admitted_dispatch_count = counts.detach()
        sorted_tokens = token_indices.index_select(0, sort_order)
        sorted_weights = flat_weights.index_select(0, sort_order)
        send_tokens = tokens.index_select(0, sorted_tokens)

        if self.overlap_degree > 1:
            expert_starts = torch.cumsum(counts, dim=0) - counts
            admitted_positions = torch.arange(
                sort_order.numel(), device=tokens.device, dtype=torch.int64
            ) - torch.repeat_interleave(expert_starts, counts)
            chunk_ids = torch.remainder(admitted_positions, self.overlap_degree)
            chunk_order = torch.argsort(chunk_ids, stable=True)
            send_tokens = send_tokens.index_select(0, chunk_order)
            sorted_tokens = sorted_tokens.index_select(0, chunk_order)
            sorted_weights = sorted_weights.index_select(0, chunk_order)
            base_counts = torch.div(
                counts, self.overlap_degree, rounding_mode="floor"
            )
            remainders = torch.remainder(counts, self.overlap_degree)
            chunk_send_counts = base_counts.unsqueeze(0) + (
                torch.arange(
                    self.overlap_degree,
                    device=counts.device,
                    dtype=counts.dtype,
                ).unsqueeze(1)
                < remainders.unsqueeze(0)
            )
            returned = self._overlapped_dispatch(send_tokens, chunk_send_counts)
            weighted = returned * sorted_weights.to(returned.dtype).unsqueeze(1)
            combined = torch.zeros_like(tokens)
            combined.index_add_(0, sorted_tokens, weighted)
            return combined.reshape(original_shape)

        send_counts = counts.view(self.ep_size, self.num_local_experts)
        recv_counts = self._exchange_counts(send_counts)
        recv_counts = recv_counts.view(self.ep_size, self.num_local_experts)
        # all_to_all_single requires Python split lists. Combine both small
        # transfers so there is only one device synchronization per dispatch.
        send_splits, recv_splits = torch.stack(
            (send_counts.sum(dim=1), recv_counts.sum(dim=1))
        ).to(device="cpu").tolist()

        received = uneven_all_to_all(
            send_tokens, send_splits, recv_splits, self.group
        )
        source_major_output = self._expert_forward(
            received, recv_counts, sum(recv_splits)
        )
        returned = uneven_all_to_all(
            source_major_output, recv_splits, send_splits, self.group
        )

        weighted = returned * sorted_weights.to(returned.dtype).unsqueeze(1)
        combined = torch.zeros_like(tokens)
        combined.index_add_(0, sorted_tokens, weighted)
        return combined.reshape(original_shape)


class TutelPrimusUnevenMoE(PrimusUnevenMoE):
    """Tutel-compatible top-k routing with packed Primus expert execution.

    The gate math, normalized top-k scores, GShard auxiliary loss, and
    capacity admission priority match Tutel's ``top`` gate.  Unlike Tutel's
    native dispatcher, admitted tokens stay packed through variable-size
    all-to-all and grouped GEMM, so underfilled experts do not consume padded
    communication or compute.
    """

    def __init__(self, *args, **kwargs) -> None:
        if "routing_policy" in kwargs:
            raise TypeError("TutelPrimusUnevenMoE fixes routing_policy='tutel'")
        super().__init__(*args, routing_policy="tutel", **kwargs)
