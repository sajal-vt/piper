"""Planning primitives for Piper's dynamic expert migration.

This module implements Algorithm 2 from the Piper paper without depending on
CUDA, Tutel, or torch.distributed.  Keeping the planner pure makes its
determinism and placement invariants straightforward to test.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Sequence


@dataclass(frozen=True, slots=True)
class ExpertPlacement:
    """One logical expert occupying one physical slot."""

    logical_expert_id: int
    physical_expert_id: int
    owner_rank: int
    local_slot: int
    load: int

    def __post_init__(self) -> None:
        for name in (
            "logical_expert_id",
            "physical_expert_id",
            "owner_rank",
            "local_slot",
            "load",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True, slots=True)
class ExpertSwap:
    """An ordered swap selected by one iteration of Algorithm 2."""

    high_rank: int
    high_slot: int
    high_logical_expert_id: int
    low_rank: int
    low_slot: int
    low_logical_expert_id: int
    gap_before: int
    gap_after: int

    @property
    def improvement(self) -> int:
        return self.gap_before - self.gap_after


@dataclass(frozen=True, slots=True)
class RebalancePlan:
    """Immutable output of the hill-climbing planner."""

    groups: tuple[tuple[ExpertPlacement, ...], ...]
    swaps: tuple[ExpertSwap, ...]
    initial_group_loads: tuple[int, ...]
    final_group_loads: tuple[int, ...]
    iterations: int

    @property
    def swap_count(self) -> int:
        return len(self.swaps)


def group_loads(
    groups: Sequence[Sequence[ExpertPlacement]],
) -> tuple[int, ...]:
    return tuple(sum(expert.load for expert in group) for group in groups)


def max_to_mean_imbalance(loads: Sequence[int]) -> float:
    """Return ``max(load) / mean(load) - 1`` for scheduler thresholds."""

    if not loads:
        raise ValueError("at least one group load is required")
    if any(load < 0 for load in loads):
        raise ValueError("group loads must be non-negative")
    total = sum(loads)
    if total == 0:
        return 0.0
    return max(loads) * len(loads) / total - 1.0


def build_contiguous_groups(
    expert_loads: Sequence[int],
    experts_per_rank: int,
    physical_to_logical: Sequence[int] | None = None,
) -> tuple[tuple[ExpertPlacement, ...], ...]:
    """Build the contiguous physical placement used by Tutel dispatch."""

    if experts_per_rank <= 0:
        raise ValueError("experts_per_rank must be positive")
    if not expert_loads:
        raise ValueError("at least one expert load is required")
    if len(expert_loads) % experts_per_rank:
        raise ValueError("expert count must be divisible by experts_per_rank")
    if physical_to_logical is None:
        physical_to_logical = tuple(range(len(expert_loads)))
    if len(physical_to_logical) != len(expert_loads):
        raise ValueError("placement and load vectors must have equal length")
    if sorted(physical_to_logical) != list(range(len(expert_loads))):
        raise ValueError("physical_to_logical must be a permutation")

    groups: list[list[ExpertPlacement]] = [
        [] for _ in range(len(expert_loads) // experts_per_rank)
    ]
    for physical_id, load in enumerate(expert_loads):
        owner_rank, local_slot = divmod(physical_id, experts_per_rank)
        groups[owner_rank].append(
            ExpertPlacement(
                logical_expert_id=int(physical_to_logical[physical_id]),
                physical_expert_id=physical_id,
                owner_rank=owner_rank,
                local_slot=local_slot,
                load=int(load),
            )
        )
    result = tuple(tuple(group) for group in groups)
    _validate_groups(result)
    return result


def plan_minimal_rebalance(
    groups: Sequence[Sequence[ExpertPlacement]],
    *,
    max_iterations: int = 100,
    max_swaps: int | None = None,
) -> RebalancePlan:
    """Run Algorithm 2 and return an executable, deterministic swap list.

    Ties are resolved by the lowest EP rank and then the lowest local slot.
    The input placement is never mutated.
    """

    if max_iterations < 0:
        raise ValueError("max_iterations must be non-negative")
    if max_swaps is not None and max_swaps < 0:
        raise ValueError("max_swaps must be non-negative")

    original = tuple(tuple(group) for group in groups)
    _validate_groups(original)
    mutable = [list(group) for group in original]
    initial_loads = group_loads(original)
    swaps: list[ExpertSwap] = []
    iterations = 0

    for _ in range(max_iterations):
        if max_swaps is not None and len(swaps) >= max_swaps:
            break
        loads = group_loads(mutable)
        high_rank = max(range(len(loads)), key=lambda rank: (loads[rank], -rank))
        low_rank = min(range(len(loads)), key=lambda rank: (loads[rank], rank))
        gap = loads[high_rank] - loads[low_rank]
        if gap <= 0:
            break

        best: tuple[int, int, int, int] | None = None
        # (improvement, -high_slot, -low_slot, new_gap). Maximizing this tuple
        # preserves the paper's objective and gives deterministic slot ties.
        for high_slot, high_expert in enumerate(mutable[high_rank]):
            for low_slot, low_expert in enumerate(mutable[low_rank]):
                new_gap = abs(
                    (loads[high_rank] - high_expert.load + low_expert.load)
                    - (loads[low_rank] - low_expert.load + high_expert.load)
                )
                improvement = gap - new_gap
                candidate = (improvement, -high_slot, -low_slot, new_gap)
                if improvement > 0 and (best is None or candidate > best):
                    best = candidate

        iterations += 1
        if best is None:
            break
        _, neg_high_slot, neg_low_slot, new_gap = best
        high_slot, low_slot = -neg_high_slot, -neg_low_slot
        high_expert = mutable[high_rank][high_slot]
        low_expert = mutable[low_rank][low_slot]
        swaps.append(
            ExpertSwap(
                high_rank=high_rank,
                high_slot=high_slot,
                high_logical_expert_id=high_expert.logical_expert_id,
                low_rank=low_rank,
                low_slot=low_slot,
                low_logical_expert_id=low_expert.logical_expert_id,
                gap_before=gap,
                gap_after=new_gap,
            )
        )

        mutable[high_rank][high_slot] = replace(
            low_expert,
            physical_expert_id=high_expert.physical_expert_id,
            owner_rank=high_rank,
            local_slot=high_slot,
        )
        mutable[low_rank][low_slot] = replace(
            high_expert,
            physical_expert_id=low_expert.physical_expert_id,
            owner_rank=low_rank,
            local_slot=low_slot,
        )
        _validate_groups(mutable)

    final_groups = tuple(tuple(group) for group in mutable)
    return RebalancePlan(
        groups=final_groups,
        swaps=tuple(swaps),
        initial_group_loads=initial_loads,
        final_group_loads=group_loads(final_groups),
        iterations=iterations,
    )


def _validate_groups(
    groups: Sequence[Sequence[ExpertPlacement]],
) -> None:
    if not groups:
        raise ValueError("at least one group is required")
    group_size = len(groups[0])
    if group_size == 0:
        raise ValueError("groups must contain at least one expert")
    if any(len(group) != group_size for group in groups):
        raise ValueError("all groups must contain the same number of experts")

    logical_ids: list[int] = []
    physical_ids: list[int] = []
    for owner_rank, group in enumerate(groups):
        for local_slot, expert in enumerate(group):
            if expert.owner_rank != owner_rank:
                raise ValueError("expert owner_rank does not match its group")
            if expert.local_slot != local_slot:
                raise ValueError("expert local_slot does not match its position")
            logical_ids.append(expert.logical_expert_id)
            physical_ids.append(expert.physical_expert_id)
    expert_count = len(logical_ids)
    expected = list(range(expert_count))
    if sorted(logical_ids) != expected:
        raise ValueError("logical expert IDs must be a complete permutation")
    if sorted(physical_ids) != expected:
        raise ValueError("physical expert IDs must be a complete permutation")


def iter_logical_ids(
    groups: Iterable[Iterable[ExpertPlacement]],
) -> Iterable[int]:
    """Yield logical IDs in physical group/slot order."""

    for group in groups:
        for expert in group:
            yield expert.logical_expert_id
