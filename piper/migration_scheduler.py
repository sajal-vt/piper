"""Persistent anti-oscillation state for dynamic expert migration."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class SchedulerDecision:
    should_plan: bool
    armed_before: bool
    armed_after: bool
    reason: str


class MigrationSchedulerState(nn.Module):
    """Per-layer migration history that round-trips through ``state_dict``.

    A migration disarms the layer. It becomes eligible again only after the
    measured imbalance falls to the low watermark. The cooldown is an
    additional guard against rapid events after re-arming.
    """

    def __init__(
        self,
        *,
        threshold: float,
        hysteresis_ratio: float,
        min_steps_between_events: int,
    ) -> None:
        super().__init__()
        if threshold < 0:
            raise ValueError("threshold must be non-negative")
        if not 0.0 <= hysteresis_ratio <= 1.0:
            raise ValueError("hysteresis_ratio must be in [0, 1]")
        if min_steps_between_events < 0:
            raise ValueError("min_steps_between_events must be non-negative")
        self.threshold = float(threshold)
        self.hysteresis_ratio = float(hysteresis_ratio)
        self.min_steps_between_events = int(min_steps_between_events)
        self.register_buffer("armed", torch.tensor(True, dtype=torch.bool))
        self.register_buffer("last_event_step", torch.tensor(-1, dtype=torch.int64))
        self.register_buffer("event_count", torch.tensor(0, dtype=torch.int64))
        self.register_buffer("cumulative_bytes", torch.tensor(0, dtype=torch.int64))
        self.register_buffer(
            "cumulative_ms", torch.tensor(0.0, dtype=torch.float64)
        )

    @property
    def low_watermark(self) -> float:
        return self.threshold * self.hysteresis_ratio

    def evaluate(self, *, step: int, imbalance: float) -> SchedulerDecision:
        if step < 0:
            raise ValueError("step must be non-negative")
        if imbalance < 0:
            raise ValueError("imbalance must be non-negative")
        armed_before = bool(self.armed.item())

        if not armed_before:
            if imbalance <= self.low_watermark:
                return SchedulerDecision(
                    should_plan=False,
                    armed_before=False,
                    armed_after=True,
                    reason="rearmed_below_low_watermark",
                )
            return SchedulerDecision(
                should_plan=False,
                armed_before=False,
                armed_after=False,
                reason="hysteresis_not_rearmed",
            )

        if imbalance <= self.threshold:
            return SchedulerDecision(
                should_plan=False,
                armed_before=True,
                armed_after=True,
                reason="below_threshold",
            )

        last_event_step = int(self.last_event_step.item())
        if (
            last_event_step >= 0
            and step - last_event_step < self.min_steps_between_events
        ):
            return SchedulerDecision(
                should_plan=False,
                armed_before=True,
                armed_after=True,
                reason="cooldown",
            )

        return SchedulerDecision(
            should_plan=True,
            armed_before=True,
            armed_after=False,
            reason="triggered",
        )

    @torch.no_grad()
    def apply_decision(
        self,
        *,
        step: int,
        armed_after: bool,
        event_happened: bool,
        bytes_transferred: int = 0,
        migration_ms: float = 0.0,
    ) -> None:
        if bytes_transferred < 0 or migration_ms < 0:
            raise ValueError("migration accounting values must be non-negative")
        self.armed.fill_(armed_after)
        if event_happened:
            self.last_event_step.fill_(step)
            self.event_count.add_(1)
            self.cumulative_bytes.add_(bytes_transferred)
            self.cumulative_ms.add_(migration_ms)
