from __future__ import annotations

import math


def scheduled_learning_rate(
    step: int,
    total_steps: int,
    peak_lr: float,
    warmup_steps: int,
    min_lr: float,
    decay_style: str,
) -> float:
    """Return the learning rate for a zero-indexed optimizer step."""

    if total_steps < 1 or not 0 <= step < total_steps:
        raise ValueError("step must be within the positive training horizon")
    if not 0 <= warmup_steps <= total_steps:
        raise ValueError("warmup_steps must be within [0, total_steps]")
    if not 0.0 <= min_lr <= peak_lr:
        raise ValueError("min_lr must be within [0, peak_lr]")
    if decay_style not in {"constant", "cosine"}:
        raise ValueError(f"unsupported LR decay style: {decay_style}")

    if warmup_steps and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    if decay_style == "constant" or warmup_steps == total_steps:
        return peak_lr

    decay_steps = total_steps - warmup_steps
    decay_index = step - warmup_steps
    progress = float(decay_index) / float(max(decay_steps - 1, 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine
