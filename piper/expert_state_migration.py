"""Distributed movement of Tutel expert parameters and optimizer state.

The planner operates on global physical expert slots, while Tutel stores one
batched tensor per expert parameter with the local expert slot in dimension
zero.  This module bridges those representations without depending on Tutel
internals beyond ``moe.experts.named_parameters()``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Iterable, Mapping, Sequence

import torch
import torch.distributed as dist
from torch import Tensor, nn


@dataclass(frozen=True, slots=True)
class SwapInstruction:
    """One physical-slot exchange within an expert-parallel group."""

    first_rank: int
    first_slot: int
    first_logical_expert: int
    second_rank: int
    second_slot: int
    second_logical_expert: int


@dataclass(frozen=True, slots=True)
class MigrationResult:
    swaps: int
    bytes_transferred: int


@dataclass(slots=True)
class _ExpertTensor:
    name: str
    tensor: Tensor


def instructions_to_tensor(
    instructions: Sequence[SwapInstruction],
    *,
    device: torch.device,
) -> Tensor:
    """Encode a plan for a tensor broadcast."""

    if not instructions:
        return torch.empty((0, 6), dtype=torch.int64, device=device)
    return torch.tensor(
        [
            (
                item.first_rank,
                item.first_slot,
                item.first_logical_expert,
                item.second_rank,
                item.second_slot,
                item.second_logical_expert,
            )
            for item in instructions
        ],
        dtype=torch.int64,
        device=device,
    )


def instructions_from_tensor(encoded: Tensor) -> tuple[SwapInstruction, ...]:
    """Decode and validate the tensor representation of a plan."""

    if encoded.ndim != 2 or encoded.shape[1] != 6:
        raise ValueError("encoded migration plan must have shape [N, 6]")
    return tuple(
        SwapInstruction(*(int(value) for value in row))
        for row in encoded.cpu().tolist()
    )


def broadcast_instructions(
    instructions: Sequence[SwapInstruction] | None,
    *,
    group: dist.ProcessGroup,
    device: torch.device,
    source_group_rank: int = 0,
) -> tuple[SwapInstruction, ...]:
    """Broadcast a variable-length migration plan within ``group``."""

    group_rank = dist.get_rank(group)
    if group_rank == source_group_rank:
        if instructions is None:
            raise ValueError("the source rank must provide instructions")
        encoded = instructions_to_tensor(instructions, device=device)
        count = torch.tensor([encoded.shape[0]], dtype=torch.int64, device=device)
    else:
        count = torch.zeros(1, dtype=torch.int64, device=device)
        encoded = None

    dist.broadcast(count, group=group, group_src=source_group_rank)
    instruction_count = int(count.item())
    if instruction_count < 0:
        raise ValueError("migration instruction count cannot be negative")
    if encoded is None:
        encoded = torch.empty(
            (instruction_count, 6), dtype=torch.int64, device=device
        )
    dist.broadcast(encoded, group=group, group_src=source_group_rank)
    return instructions_from_tensor(encoded)


@torch.no_grad()
def migrate_expert_state(
    *,
    experts: nn.Module,
    optimizer: torch.optim.Optimizer,
    physical_to_logical: Tensor,
    instructions: Sequence[SwapInstruction],
    group: dist.ProcessGroup,
) -> MigrationResult:
    """Execute ordered swaps and commit the replicated placement mapping.

    Migration must be called after ``optimizer.step()`` and
    ``optimizer.zero_grad(set_to_none=True)``.  Parameter slices and all
    expert-indexed optimizer tensor slices are exchanged. Scalar optimizer
    metadata, such as a step counter, remains local and unchanged.
    """

    group_size = dist.get_world_size(group)
    group_rank = dist.get_rank(group)
    if physical_to_logical.ndim != 1:
        raise ValueError("physical_to_logical must be one-dimensional")
    if physical_to_logical.numel() % group_size:
        raise ValueError("expert count must be divisible by EP group size")
    local_experts = physical_to_logical.numel() // group_size
    tensors = _collect_expert_tensors(experts, optimizer, local_experts)
    if not tensors:
        raise ValueError("expert module has no migratable parameters")
    _validate_matching_layout(tensors, group)

    planned_mapping = physical_to_logical.detach().clone()
    _validate_plan(
        instructions,
        planned_mapping,
        group_size=group_size,
        local_experts=local_experts,
    )

    bytes_transferred = 0
    for instruction in instructions:
        bytes_transferred += _exchange_one_swap(
            tensors=tensors,
            instruction=instruction,
            group=group,
            group_rank=group_rank,
        )

    for instruction in instructions:
        first = instruction.first_rank * local_experts + instruction.first_slot
        second = (
            instruction.second_rank * local_experts + instruction.second_slot
        )
        saved = planned_mapping[first].clone()
        planned_mapping[first] = planned_mapping[second]
        planned_mapping[second] = saved
    physical_to_logical.copy_(planned_mapping)
    _validate_replicated_mapping(physical_to_logical, group)
    dist.barrier(group)
    return MigrationResult(
        swaps=len(instructions),
        bytes_transferred=bytes_transferred,
    )


def _collect_expert_tensors(
    experts: nn.Module,
    optimizer: torch.optim.Optimizer,
    local_experts: int,
) -> list[_ExpertTensor]:
    result: list[_ExpertTensor] = []
    for parameter_name, parameter in experts.named_parameters():
        if parameter.ndim == 0 or parameter.shape[0] != local_experts:
            raise ValueError(
                f"expert parameter {parameter_name!r} must have leading "
                f"dimension {local_experts}, got {tuple(parameter.shape)}"
            )
        if parameter.grad is not None:
            raise ValueError(
                "expert gradients must be cleared before state migration"
            )
        result.append(_ExpertTensor(f"parameter:{parameter_name}", parameter))

        state: Mapping[object, object] = optimizer.state.get(parameter, {})
        for state_key in sorted(state, key=repr):
            value = state[state_key]
            if not isinstance(value, Tensor):
                continue
            if value.ndim == 0 or value.numel() == 1:
                continue
            if value.shape[0] != local_experts:
                raise ValueError(
                    f"optimizer state {state_key!r} for {parameter_name!r} "
                    "is neither scalar nor indexed by local expert"
                )
            result.append(
                _ExpertTensor(
                    f"optimizer:{parameter_name}:{state_key!r}", value
                )
            )
    return result


def _layout_payload(tensors: Iterable[_ExpertTensor]) -> bytes:
    metadata = [
        {
            "name": item.name,
            "shape": list(item.tensor.shape),
            "dtype": str(item.tensor.dtype),
            "device": item.tensor.device.type,
        }
        for item in tensors
    ]
    return json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()


def _validate_matching_layout(
    tensors: Sequence[_ExpertTensor], group: dist.ProcessGroup
) -> None:
    digest = hashlib.sha256(_layout_payload(tensors)).digest()
    device = tensors[0].tensor.device
    local = torch.tensor(list(digest), dtype=torch.uint8, device=device)
    gathered = [torch.empty_like(local) for _ in range(dist.get_world_size(group))]
    dist.all_gather(gathered, local, group=group)
    if any(not torch.equal(local, peer) for peer in gathered):
        raise ValueError("expert/optimizer tensor layouts differ across EP ranks")


def _validate_plan(
    instructions: Sequence[SwapInstruction],
    mapping: Tensor,
    *,
    group_size: int,
    local_experts: int,
) -> None:
    expected = torch.arange(mapping.numel(), dtype=mapping.dtype, device=mapping.device)
    if not torch.equal(torch.sort(mapping).values, expected):
        raise ValueError("physical_to_logical must be a complete permutation")
    simulated = [int(value) for value in mapping.cpu().tolist()]
    for item in instructions:
        for rank in (item.first_rank, item.second_rank):
            if not 0 <= rank < group_size:
                raise ValueError(f"EP rank out of range in migration plan: {rank}")
        for slot in (item.first_slot, item.second_slot):
            if not 0 <= slot < local_experts:
                raise ValueError(
                    f"local expert slot out of range in migration plan: {slot}"
                )
        if item.first_rank == item.second_rank:
            raise ValueError("migration swaps must cross EP ranks")
        first = item.first_rank * local_experts + item.first_slot
        second = item.second_rank * local_experts + item.second_slot
        if simulated[first] != item.first_logical_expert:
            raise ValueError("first logical expert does not match placement")
        if simulated[second] != item.second_logical_expert:
            raise ValueError("second logical expert does not match placement")
        simulated[first], simulated[second] = simulated[second], simulated[first]


def _group_tensors_by_transport(
    tensors: Sequence[_ExpertTensor],
) -> list[list[_ExpertTensor]]:
    groups: dict[tuple[torch.dtype, torch.device], list[_ExpertTensor]] = {}
    for item in tensors:
        key = (item.tensor.dtype, item.tensor.device)
        groups.setdefault(key, []).append(item)
    return list(groups.values())


def _exchange_one_swap(
    *,
    tensors: Sequence[_ExpertTensor],
    instruction: SwapInstruction,
    group: dist.ProcessGroup,
    group_rank: int,
) -> int:
    first_rank = instruction.first_rank
    second_rank = instruction.second_rank
    participating = group_rank in (first_rank, second_rank)
    peer_rank = second_rank if group_rank == first_rank else first_rank
    local_slot = (
        instruction.first_slot
        if group_rank == first_rank
        else instruction.second_slot
    )
    group_size = dist.get_world_size(group)
    total_bytes = 0

    for transport_group in _group_tensors_by_transport(tensors):
        reference = transport_group[0].tensor
        slice_sizes = [item.tensor[0].numel() for item in transport_group]
        payload_elements = sum(slice_sizes)
        if participating:
            send = torch.cat(
                [item.tensor[local_slot].detach().reshape(-1) for item in transport_group]
            ).contiguous()
            receive = torch.empty_like(send)
            input_splits = [0] * group_size
            output_splits = [0] * group_size
            input_splits[peer_rank] = payload_elements
            output_splits[peer_rank] = payload_elements
        else:
            send = torch.empty(0, dtype=reference.dtype, device=reference.device)
            receive = torch.empty_like(send)
            input_splits = [0] * group_size
            output_splits = [0] * group_size

        dist.all_to_all_single(
            receive,
            send,
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            group=group,
        )
        if participating:
            offset = 0
            for item, size in zip(transport_group, slice_sizes):
                item.tensor[local_slot].copy_(
                    receive[offset : offset + size].view_as(item.tensor[local_slot])
                )
                offset += size
            total_bytes += 2 * payload_elements * reference.element_size()

    # Every rank reports the group-wide traffic, not only its local traffic.
    if not participating:
        total_bytes = sum(
            2 * sum(item.tensor[0].numel() for item in transport_group)
            * transport_group[0].tensor.element_size()
            for transport_group in _group_tensors_by_transport(tensors)
        )
    return total_bytes


def _validate_replicated_mapping(
    mapping: Tensor, group: dist.ProcessGroup
) -> None:
    gathered = [torch.empty_like(mapping) for _ in range(dist.get_world_size(group))]
    dist.all_gather(gathered, mapping, group=group)
    if any(not torch.equal(mapping, peer) for peer in gathered):
        raise RuntimeError("expert placement mapping diverged across EP ranks")
