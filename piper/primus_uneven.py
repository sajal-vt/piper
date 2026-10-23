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
    *,
    restore_backward: bool = True,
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
        if restore_backward:
            return _RestoreUnevenBackward.apply(
                received,
                input_tensor,
                group,
                input_splits,
                output_splits,
            )
        return received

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


def build_peer_major_permutation(
    splits_by_chunk: Sequence[Sequence[int]],
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor, list[int]]:
    """Return chunk-major -> peer-major row order and its inverse.

    Each chunk is already grouped by peer.  Coalescing several chunked
    all-to-alls requires grouping all chunks for peer 0, then peer 1, and so
    on.  The returned split list is the sum across chunks for each peer.
    """

    if not splits_by_chunk:
        raise ValueError("splits_by_chunk must not be empty")
    num_peers = len(splits_by_chunk[0])
    if any(len(splits) != num_peers for splits in splits_by_chunk):
        raise ValueError("all chunks must have the same number of peers")
    normalized = [
        [int(value) for value in splits] for splits in splits_by_chunk
    ]
    chunk_totals = [sum(splits) for splits in normalized]
    chunk_offsets = []
    offset = 0
    for total in chunk_totals:
        chunk_offsets.append(offset)
        offset += total
    peer_offsets_by_chunk = []
    for chunk_offset, splits in zip(chunk_offsets, normalized):
        peer_offsets = []
        current = chunk_offset
        for count in splits:
            peer_offsets.append(current)
            current += count
        peer_offsets_by_chunk.append(peer_offsets)
    pieces = [
        torch.arange(
            peer_offsets_by_chunk[chunk][peer],
            peer_offsets_by_chunk[chunk][peer] + normalized[chunk][peer],
            dtype=torch.int64,
            device=device,
        )
        for peer in range(num_peers)
        for chunk in range(len(normalized))
    ]
    order = torch.cat(pieces) if pieces else torch.empty(
        0, dtype=torch.int64, device=device
    )
    inverse = torch.empty_like(order)
    if order.numel():
        inverse[order] = torch.arange(order.numel(), device=device)
    combined_splits = [
        sum(splits[peer] for splits in normalized)
        for peer in range(num_peers)
    ]
    return order, inverse, combined_splits


def _primus_grouped_gemm_backward(
    a: Tensor,
    b: Tensor,
    group_lens: Tensor,
    grad_output: Tensor,
    *,
    schedule: str,
    num_cu: int,
) -> tuple[Tensor, Tensor]:
    """Run the two grouped-GEMM backward kernels without recomputation."""

    from primus_turbo.pytorch.core.backend import BackendType
    from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl import (
        grouped_gemm_impl,
        grouped_gemm_variable_k_impl,
    )

    group_offs = torch.cat(
        (
            torch.zeros(1, dtype=group_lens.dtype, device=group_lens.device),
            torch.cumsum(group_lens, dim=0),
        )
    )
    resolved_num_cu = num_cu or None
    grad_a = grouped_gemm_impl(
        grad_output.contiguous(),
        b,
        group_lens,
        group_offs,
        trans_a=False,
        trans_b=True,
        num_cu=resolved_num_cu,
        default_backend=BackendType.TRITON.value,
        schedule=schedule,
    )
    grad_b = grouped_gemm_variable_k_impl(
        a,
        grad_output.contiguous(),
        group_lens,
        group_offs,
        trans_a=True,
        trans_b=False,
        trans_c=False,
        num_cu=resolved_num_cu,
        default_backend=BackendType.TRITON.value,
        schedule=schedule,
    )
    return grad_a, grad_b


class _CoalescedOverlapDispatch(torch.autograd.Function):
    """Chunk forward dispatch while merging expert GEMMs in backward.

    Forward retains the existing dispatch/compute/combine pipeline. Backward
    first returns all chunk gradients to the expert ranks, merges the chunks
    expert-by-expert, and executes one full-size MLP backward. This removes
    the duplicated persistent and variable-K grouped-GEMM launches caused by
    ordinary autograd traversing each forward chunk independently.
    """

    @staticmethod
    def forward(
        ctx,
        module,
        send_tokens: Tensor,
        chunk_send_counts: Tensor,
        w1: Tensor,
        w2: Tensor,
    ) -> Tensor:
        degree = module.overlap_degree
        send_count_blocks = chunk_send_counts.view(
            degree, module.ep_size, module.num_local_experts
        ).permute(1, 0, 2).contiguous()
        if module.ep_size == 1:
            recv_count_blocks = send_count_blocks.clone()
        else:
            recv_count_blocks = torch.empty_like(send_count_blocks)
            dist.all_to_all_single(
                recv_count_blocks,
                send_count_blocks,
                group=module.group,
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
                chunk,
                send_splits,
                recv_splits,
                module.group,
                restore_backward=False,
            )
            dispatches.append(finish)

        expert_inputs = []
        preactivations = []
        hidden_outputs = []
        expert_orders = []
        inverse_orders = []
        group_lens_by_chunk = []
        expert_ranges = []
        combines = []
        for chunk_id, (finish_dispatch, send_splits, recv_splits) in enumerate(
            zip(dispatches, send_splits_by_chunk, recv_splits_by_chunk)
        ):
            received = finish_dispatch()
            if module.overlap_partition_experts:
                split = module.overlap_expert_split
                expert_start, expert_end = (
                    (0, split)
                    if chunk_id == 0
                    else (split, module.num_local_experts)
                )
            else:
                expert_start, expert_end = 0, module.num_local_experts
            chunk_counts = recv_chunk_counts[
                chunk_id, :, expert_start:expert_end
            ]
            order, inverse, group_lens = build_expert_permutation(
                chunk_counts,
                device=received.device,
                total_rows=sum(recv_splits),
            )
            expert_input = received.index_select(0, order)
            preactivation = module._grouped_gemm(
                expert_input, w1[expert_start:expert_end], group_lens
            )
            hidden = (
                F.gelu(preactivation)
                if module.activation == "gelu"
                else F.relu(preactivation)
            )
            expert_output = module._grouped_gemm(
                hidden, w2[expert_start:expert_end], group_lens
            )
            source_major_output = expert_output.index_select(0, inverse)
            _, finish_combine = _launch_all_to_all_single(
                source_major_output,
                recv_splits,
                send_splits,
                module.group,
                restore_backward=False,
            )
            combines.append(finish_combine)
            expert_inputs.append(expert_input)
            preactivations.append(preactivation)
            hidden_outputs.append(hidden)
            expert_orders.append(order)
            inverse_orders.append(inverse)
            group_lens_by_chunk.append(group_lens)
            expert_ranges.append((expert_start, expert_end))

        returned_chunks = [finish() for finish in combines]
        total_expert_rows = sum(value.shape[0] for value in expert_inputs)
        if module.overlap_partition_experts:
            # Each expert belongs to exactly one chunk and the chunks cover
            # contiguous expert ranges in increasing order.  Their
            # concatenation is already the full expert-major layout.
            merge_order = torch.arange(
                total_expert_rows, device=send_tokens.device
            )
            merge_inverse = merge_order
            merged_group_lens = torch.cat(group_lens_by_chunk)
        else:
            merge_order, merge_inverse, merged_group_lens = (
                build_expert_permutation(
                    torch.stack(group_lens_by_chunk),
                    device=send_tokens.device,
                    total_rows=total_expert_rows,
                )
            )
        if module.coalesce_overlap_communication:
            send_pack_order, send_unpack_order, combined_send_splits = (
                build_peer_major_permutation(
                    send_splits_by_chunk,
                    device=send_tokens.device,
                )
            )
            combined_recv_order, combined_recv_inverse, _ = (
                build_expert_permutation(
                    recv_count_blocks.reshape(
                        module.ep_size * degree,
                        module.num_local_experts,
                    ),
                    device=send_tokens.device,
                    total_rows=sum(
                        value.shape[0] for value in expert_inputs
                    ),
                )
            )
            combined_recv_splits = [
                sum(splits[peer] for splits in recv_splits_by_chunk)
                for peer in range(module.ep_size)
            ]
        else:
            empty_order = torch.empty(
                0, dtype=torch.int64, device=send_tokens.device
            )
            send_pack_order = empty_order
            send_unpack_order = empty_order
            combined_recv_order = empty_order
            combined_recv_inverse = empty_order
            combined_send_splits = []
            combined_recv_splits = []
        ctx.module = module
        ctx.degree = degree
        ctx.send_splits_by_chunk = send_splits_by_chunk
        ctx.recv_splits_by_chunk = recv_splits_by_chunk
        ctx.send_rows_by_chunk = send_rows_by_chunk
        ctx.expert_rows_by_chunk = [value.shape[0] for value in expert_inputs]
        ctx.expert_ranges = expert_ranges
        ctx.combined_send_splits = combined_send_splits
        ctx.combined_recv_splits = combined_recv_splits
        ctx.save_for_backward(
            w1,
            w2,
            merge_order,
            merge_inverse,
            merged_group_lens,
            send_pack_order,
            send_unpack_order,
            combined_recv_order,
            combined_recv_inverse,
            *expert_inputs,
            *preactivations,
            *hidden_outputs,
            *expert_orders,
            *inverse_orders,
        )
        return torch.cat(returned_chunks, dim=0)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        module = ctx.module
        degree = ctx.degree
        saved = ctx.saved_tensors
        (
            w1,
            w2,
            merge_order,
            merge_inverse,
            merged_group_lens,
            send_pack_order,
            send_unpack_order,
            combined_recv_order,
            combined_recv_inverse,
        ) = saved[:9]
        offset = 9
        expert_inputs = saved[offset : offset + degree]
        offset += degree
        preactivations = saved[offset : offset + degree]
        offset += degree
        hidden_outputs = saved[offset : offset + degree]
        offset += degree
        expert_orders = saved[offset : offset + degree]
        offset += degree
        inverse_orders = saved[offset : offset + degree]

        if module.coalesce_overlap_communication:
            packed_grad_output = grad_output.index_select(
                0, send_pack_order
            )
            _, finish_reverse_combine = _launch_all_to_all_single(
                packed_grad_output,
                ctx.combined_send_splits,
                ctx.combined_recv_splits,
                module.group,
                restore_backward=False,
            )
            merged_grad_output = finish_reverse_combine().index_select(
                0, combined_recv_order
            )
        else:
            grad_returned_chunks = grad_output.split(
                ctx.send_rows_by_chunk, dim=0
            )
            reverse_combines = []
            for grad_chunk, send_splits, recv_splits in zip(
                grad_returned_chunks,
                ctx.send_splits_by_chunk,
                ctx.recv_splits_by_chunk,
            ):
                _, finish = _launch_all_to_all_single(
                    grad_chunk,
                    send_splits,
                    recv_splits,
                    module.group,
                    restore_backward=False,
                )
                reverse_combines.append(finish)
            grad_expert_chunks = [
                finish().index_select(0, order)
                for finish, order in zip(reverse_combines, expert_orders)
            ]

        if module.overlap_partition_experts:
            merge = lambda values: torch.cat(values, dim=0)
        elif module.fuse_overlap_merge and module._uses_default_grouped_gemm:
            try:
                from .triton_merge import scatter_two_expert_chunks
            except ImportError:
                # piper_train.py is also executed directly with this
                # directory on sys.path, where primus_uneven is top-level.
                from triton_merge import scatter_two_expert_chunks

            merge = lambda values: scatter_two_expert_chunks(
                values[0], values[1], merge_inverse
            )
        else:
            merge = lambda values: torch.cat(values, dim=0).index_select(
                0, merge_order
            )
        merged_input = merge(expert_inputs)
        merged_preactivation = merge(preactivations)
        merged_hidden = merge(hidden_outputs)
        if not module.coalesce_overlap_communication:
            merged_grad_output = merge(grad_expert_chunks)

        if module._uses_default_grouped_gemm:
            grad_hidden, grad_w2 = _primus_grouped_gemm_backward(
                merged_hidden,
                w2,
                merged_group_lens,
                merged_grad_output,
                schedule=module.schedule,
                num_cu=module.grouped_gemm_num_cu,
            )
            if module.activation == "gelu":
                grad_preactivation = torch.ops.aten.gelu_backward.default(
                    grad_hidden, merged_preactivation, approximate="none"
                )
            else:
                grad_preactivation = grad_hidden * (merged_preactivation > 0)
            grad_input, grad_w1 = _primus_grouped_gemm_backward(
                merged_input,
                w1,
                merged_group_lens,
                grad_preactivation,
                schedule=module.schedule,
                num_cu=module.grouped_gemm_num_cu,
            )
        else:
            # CPU/reference tests inject a plain grouped GEMM. Recompute only
            # in that test path so production retains a no-recompute backward.
            with torch.enable_grad():
                test_input = merged_input.detach().requires_grad_(True)
                test_w1 = w1.detach().requires_grad_(True)
                test_w2 = w2.detach().requires_grad_(True)
                test_pre = module._grouped_gemm(
                    test_input, test_w1, merged_group_lens
                )
                test_hidden = (
                    F.gelu(test_pre)
                    if module.activation == "gelu"
                    else F.relu(test_pre)
                )
                test_output = module._grouped_gemm(
                    test_hidden, test_w2, merged_group_lens
                )
                grad_input, grad_w1, grad_w2 = torch.autograd.grad(
                    test_output,
                    (test_input, test_w1, test_w2),
                    merged_grad_output,
                )

        if module.coalesce_overlap_communication:
            packed_grad_received = grad_input.index_select(
                0, combined_recv_inverse
            )
            _, finish_reverse_dispatch = _launch_all_to_all_single(
                packed_grad_received,
                ctx.combined_recv_splits,
                ctx.combined_send_splits,
                module.group,
                restore_backward=False,
            )
            grad_send_tokens = finish_reverse_dispatch().index_select(
                0, send_unpack_order
            )
        else:
            chunk_major_grad_input = grad_input.index_select(
                0, merge_inverse
            )
            expert_grad_chunks = chunk_major_grad_input.split(
                ctx.expert_rows_by_chunk, dim=0
            )
            reverse_dispatches = []
            for grad_expert, inverse, send_splits, recv_splits in zip(
                expert_grad_chunks,
                inverse_orders,
                ctx.send_splits_by_chunk,
                ctx.recv_splits_by_chunk,
            ):
                grad_received = grad_expert.index_select(0, inverse)
                _, finish = _launch_all_to_all_single(
                    grad_received,
                    recv_splits,
                    send_splits,
                    module.group,
                    restore_backward=False,
                )
                reverse_dispatches.append(finish)
            grad_send_tokens = torch.cat(
                [finish() for finish in reverse_dispatches], dim=0
            )
        return None, grad_send_tokens, None, grad_w1, grad_w2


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


def _primus_grouped_gemm(schedule: str, num_cu: int = 0) -> GroupedGemm:
    def run(a: Tensor, b: Tensor, group_lens: Tensor) -> Tensor:
        import primus_turbo.pytorch as turbo

        with torch.autograd.profiler.record_function("piper::grouped_gemm"):
            return turbo.ops.grouped_gemm(
                a,
            b,
            group_lens,
            trans_b=False,
            num_cu=num_cu or None,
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
        router_bias_update_rate: float = 0.0,
        routing_policy: str = "piper",
        overlap_degree: int = 1,
        overlap_first_chunk_fraction: float = 0.5,
        coalesce_overlap_backward: bool = False,
        coalesce_overlap_communication: bool = False,
        overlap_partition_experts: bool = False,
        fuse_overlap_merge: bool = False,
        grouped_gemm_num_cu: int = 0,
        grouped_gemm: GroupedGemm | None = None,
    ) -> None:
        super().__init__()
        if schedule not in {"static", "work_steal"}:
            raise ValueError(f"unsupported Primus schedule: {schedule}")
        if activation not in {"relu", "gelu"}:
            raise ValueError(f"unsupported expert activation: {activation}")
        if capacity_factor < 0.0:
            raise ValueError("capacity_factor must be non-negative")
        if router_bias_update_rate < 0.0:
            raise ValueError("router_bias_update_rate must be non-negative")
        if routing_policy not in {"piper", "tutel"}:
            raise ValueError(f"unsupported routing policy: {routing_policy}")
        if overlap_degree < 1:
            raise ValueError("overlap_degree must be positive")
        if not 0.0 < overlap_first_chunk_fraction < 1.0:
            raise ValueError(
                "overlap_first_chunk_fraction must be within (0, 1)"
            )
        if overlap_degree != 2 and overlap_first_chunk_fraction != 0.5:
            raise ValueError(
                "asymmetric overlap chunks currently require overlap_degree=2"
            )
        if fuse_overlap_merge and not coalesce_overlap_backward:
            raise ValueError(
                "fused overlap merge requires coalesced overlap backward"
            )
        if fuse_overlap_merge and overlap_degree != 2:
            raise ValueError("fused overlap merge currently requires degree 2")
        if coalesce_overlap_communication and not coalesce_overlap_backward:
            raise ValueError(
                "coalesced overlap communication requires coalesced backward"
            )
        if overlap_partition_experts and not coalesce_overlap_backward:
            raise ValueError(
                "expert-partitioned overlap requires coalesced backward"
            )
        if overlap_partition_experts and overlap_degree != 2:
            raise ValueError(
                "expert-partitioned overlap currently requires degree 2"
            )
        if overlap_partition_experts and num_local_experts < 2:
            raise ValueError(
                "expert-partitioned overlap requires at least two local experts"
            )
        if grouped_gemm_num_cu < 0:
            raise ValueError("grouped_gemm_num_cu must be non-negative")
        if schedule == "work_steal" and grouped_gemm_num_cu:
            raise ValueError("work_steal requires grouped_gemm_num_cu=0")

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
        self.router_bias_update_rate = router_bias_update_rate
        self.routing_policy = routing_policy
        self.overlap_degree = overlap_degree
        self.overlap_first_chunk_fraction = overlap_first_chunk_fraction
        self.coalesce_overlap_backward = coalesce_overlap_backward
        self.coalesce_overlap_communication = (
            coalesce_overlap_communication
        )
        self.overlap_partition_experts = overlap_partition_experts
        self.overlap_expert_split = max(
            1,
            min(
                num_local_experts - 1,
                int(num_local_experts * overlap_first_chunk_fraction + 0.5),
            ),
        )
        self.fuse_overlap_merge = fuse_overlap_merge
        self.grouped_gemm_num_cu = grouped_gemm_num_cu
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
        if router_bias_update_rate > 0.0:
            # DeepSeek-style auxiliary-loss-free balancing.  This bias is a
            # controller state, not a trainable parameter: it changes only
            # top-k selection while the unbiased probabilities remain the
            # combine weights.
            self.register_buffer(
                "expert_bias",
                torch.zeros(self.num_global_experts, dtype=torch.float32),
            )
            self.register_buffer(
                "local_tokens_per_expert",
                torch.zeros(self.num_global_experts, dtype=torch.float32),
                persistent=False,
            )
        else:
            self.expert_bias = None
            self.local_tokens_per_expert = None
        self.l_aux: Tensor | None = None
        self._uses_default_grouped_gemm = grouped_gemm is None
        self._grouped_gemm = grouped_gemm or _primus_grouped_gemm(
            schedule, grouped_gemm_num_cu
        )

    @torch.no_grad()
    def update_expert_bias(self, tokens_per_expert: Tensor | None = None) -> Tensor | None:
        """Apply DeepSeek's sign controller and reset the local load counter.

        ``tokens_per_expert`` may be pre-reduced across all source ranks.  The
        caller performs that reduction once for all local layers so the
        optimizer step adds only one small EP collective.
        """
        if self.expert_bias is None:
            return None
        counts = (
            self.local_tokens_per_expert.clone()
            if tokens_per_expert is None else tokens_per_expert
        )
        mean = counts.mean()
        self.expert_bias.add_(
            torch.sign(mean - counts) * self.router_bias_update_rate
        )
        self.local_tokens_per_expert.zero_()
        return counts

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
        selection_scores = probabilities
        if self.expert_bias is not None:
            selection_scores = selection_scores + self.expert_bias
        _, route_experts = torch.topk(
            selection_scores, k=self.top_k, dim=-1
        )
        route_weights = probabilities.gather(1, route_experts)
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
        if (
            self.local_tokens_per_expert is not None
            and self.training
            and torch.is_grad_enabled()
        ):
            # Accumulate raw assignments rather than admitted assignments.
            # With a finite experimental capacity, using admitted counts would
            # hide overload from the controller.
            self.local_tokens_per_expert.add_(raw_counts)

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
            if self.overlap_partition_experts:
                local_experts = torch.arange(
                    self.num_global_experts,
                    device=counts.device,
                    dtype=counts.dtype,
                ).remainder(self.num_local_experts)
                first_mask = local_experts < self.overlap_expert_split
                first_counts = torch.where(
                    first_mask, counts, torch.zeros_like(counts)
                )
                chunk_send_counts = torch.stack(
                    (first_counts, counts - first_counts), dim=0
                )
                chunk_ids = torch.repeat_interleave(
                    (~first_mask).to(torch.int64),
                    counts,
                    output_size=sort_order.numel(),
                )
            elif (
                self.overlap_degree == 2
                and self.overlap_first_chunk_fraction != 0.5
            ):
                first_counts = torch.floor(
                    counts.to(torch.float32)
                    * self.overlap_first_chunk_fraction
                ).to(counts.dtype)
                # Keep every active expert represented in the lead chunk;
                # singleton routes stay there and contribute zero rows to the
                # second chunk. Large-model counts are much greater than one.
                first_counts = torch.where(
                    counts > 0,
                    torch.maximum(first_counts, torch.ones_like(first_counts)),
                    first_counts,
                )
                first_limit_by_route = torch.repeat_interleave(
                    first_counts, counts
                )
                chunk_ids = (
                    admitted_positions >= first_limit_by_route
                ).to(torch.int64)
                chunk_send_counts = torch.stack(
                    (first_counts, counts - first_counts), dim=0
                )
            else:
                chunk_ids = torch.remainder(
                    admitted_positions, self.overlap_degree
                )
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
            chunk_order = torch.argsort(chunk_ids, stable=True)
            send_tokens = send_tokens.index_select(0, chunk_order)
            sorted_tokens = sorted_tokens.index_select(0, chunk_order)
            sorted_weights = sorted_weights.index_select(0, chunk_order)
            if self.coalesce_overlap_backward:
                returned = _CoalescedOverlapDispatch.apply(
                    self,
                    send_tokens,
                    chunk_send_counts,
                    self.w1,
                    self.w2,
                )
            else:
                returned = self._overlapped_dispatch(
                    send_tokens, chunk_send_counts
                )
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
