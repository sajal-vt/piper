"""Small Triton helpers used by Piper's experimental overlap path."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _merge_two_rows_kernel(
    first,
    second,
    encoded_order,
    output,
    columns: tl.constexpr,
    total_elements,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offsets < total_elements
    output_rows = offsets // columns
    columns_in_row = offsets - output_rows * columns
    source_rows = tl.load(encoded_order + output_rows, mask=valid, other=0)
    from_first = source_rows >= 0
    first_rows = source_rows
    second_rows = -source_rows - 1

    first_values = tl.load(
        first + first_rows * columns + columns_in_row,
        mask=valid & from_first,
        other=0.0,
    )
    second_values = tl.load(
        second + second_rows * columns + columns_in_row,
        mask=valid & ~from_first,
        other=0.0,
    )
    tl.store(output + offsets, first_values + second_values, mask=valid)


@triton.jit
def _scatter_rows_kernel(
    source,
    destinations,
    output,
    columns: tl.constexpr,
    total_elements,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offsets < total_elements
    source_rows = offsets // columns
    columns_in_row = offsets - source_rows * columns
    output_rows = tl.load(destinations + source_rows, mask=valid, other=0)
    values = tl.load(source + offsets, mask=valid, other=0.0)
    tl.store(
        output + output_rows * columns + columns_in_row,
        values,
        mask=valid,
    )


def merge_two_expert_chunks(
    first: Tensor,
    second: Tensor,
    encoded_order: Tensor,
) -> Tensor:
    """Merge two row-major chunks using signed local row indices.

    Non-negative entries select rows from ``first``.  Negative entries encode
    rows from ``second`` as ``-(row + 1)``.  This avoids specializing the
    Triton binary on the dynamic chunk boundary while reading each element
    only once.
    """

    if first.ndim != 2 or second.ndim != 2:
        raise ValueError("expert chunks must be two-dimensional")
    if first.shape[1] != second.shape[1]:
        raise ValueError("expert chunks must have the same feature width")
    if (
        encoded_order.ndim != 1
        or encoded_order.numel() != first.shape[0] + second.shape[0]
    ):
        raise ValueError("merge order does not match chunk row counts")
    if not first.is_cuda or not second.is_cuda or not encoded_order.is_cuda:
        raise ValueError("fused expert merge requires CUDA tensors")

    first = first.contiguous()
    second = second.contiguous()
    output = first.new_empty((encoded_order.numel(), first.shape[1]))
    total_elements = output.numel()
    block_size = 1024
    grid = (triton.cdiv(total_elements, block_size),)
    _merge_two_rows_kernel[grid](
        first,
        second,
        encoded_order,
        output,
        columns=first.shape[1],
        total_elements=total_elements,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return output


def scatter_two_expert_chunks(
    first: Tensor,
    second: Tensor,
    inverse: Tensor,
) -> Tensor:
    """Scatter two chunks directly into expert-major order.

    ``inverse`` maps rows of the virtual ``cat((first, second))`` tensor to
    their destination rows. Unlike :func:`merge_two_expert_chunks`, this path
    has no router-dependent scalar kernel argument, so one compiled kernel is
    reused for every microbatch shape.
    """

    if first.ndim != 2 or second.ndim != 2:
        raise ValueError("expert chunks must be two-dimensional")
    if first.shape[1] != second.shape[1]:
        raise ValueError("expert chunks must have the same feature width")
    if inverse.ndim != 1 or inverse.numel() != first.shape[0] + second.shape[0]:
        raise ValueError("inverse order does not match chunk row counts")
    if not first.is_cuda or not second.is_cuda or not inverse.is_cuda:
        raise ValueError("fused expert scatter requires CUDA tensors")

    first = first.contiguous()
    second = second.contiguous()
    first_destinations, second_destinations = inverse.split(
        (first.shape[0], second.shape[0])
    )
    output = first.new_empty((inverse.numel(), first.shape[1]))
    block_size = 1024
    for source, destinations in (
        (first, first_destinations),
        (second, second_destinations),
    ):
        total_elements = source.numel()
        grid = (triton.cdiv(total_elements, block_size),)
        _scatter_rows_kernel[grid](
            source,
            destinations,
            output,
            columns=source.shape[1],
            total_elements=total_elements,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )
    return output
