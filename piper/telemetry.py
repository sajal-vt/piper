from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import threading
from typing import Any, Iterator


def _torch():
    import torch

    return torch


@dataclass(frozen=True)
class RankIdentity:
    rank: int
    local_rank: int
    stage: int
    ep_rank: int
    host: str
    pid: int


class RankTelemetry:
    """Append-only rank-level JSONL telemetry for Piper instrumentation."""

    def __init__(self, output_dir: str | Path, *, rank: int, local_rank: int,
                 stage: int, ep_rank: int) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.output_dir / f"rank-{rank}.jsonl"
        self.identity = RankIdentity(
            rank=rank,
            local_rank=local_rank,
            stage=stage,
            ep_rank=ep_rank,
            host=socket.gethostname(),
            pid=os.getpid(),
        )
        self._lock = threading.Lock()

    def emit(self, event: str, **fields: Any) -> None:
        record = {
            "schema_version": 1,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **asdict(self.identity),
            **fields,
        }
        with self._lock, self.path.open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def reset_peak(self, *, synchronize: bool = True) -> None:
        torch = _torch()
        if synchronize:
            torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    def memory_snapshot(self, label: str, *, step: int | None = None,
                        synchronize: bool = True, **fields: Any) -> dict[str, Any]:
        torch = _torch()
        if synchronize:
            torch.cuda.synchronize()
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        stats = {
            "label": label,
            "step": step,
            "device": str(torch.cuda.current_device()),
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "max_allocated_bytes": torch.cuda.max_memory_allocated(),
            "max_reserved_bytes": torch.cuda.max_memory_reserved(),
            "device_free_bytes": free_bytes,
            "device_total_bytes": total_bytes,
            "device_used_bytes": total_bytes - free_bytes,
            **fields,
        }
        self.emit("memory", **stats)
        return stats

    @contextmanager
    def measured_step(self, step: int) -> Iterator[None]:
        self.reset_peak()
        self.memory_snapshot("step_begin", step=step, synchronize=False)
        try:
            yield
        finally:
            self.memory_snapshot("step_end", step=step)


def tensor_inventory(module, optimizer=None) -> dict[str, Any]:
    """Count unique parameter, gradient, buffer, and optimizer-state bytes."""

    def accumulate(tensors) -> tuple[int, dict[str, int], int]:
        seen: set[int] = set()
        total = 0
        by_dtype: dict[str, int] = {}
        count = 0
        for tensor in tensors:
            if tensor is None or id(tensor) in seen:
                continue
            seen.add(id(tensor))
            size = tensor.numel() * tensor.element_size()
            total += size
            dtype = str(tensor.dtype)
            by_dtype[dtype] = by_dtype.get(dtype, 0) + size
            count += 1
        return total, by_dtype, count

    parameters = list(module.parameters())
    buffers = list(module.buffers())
    gradients = [parameter.grad for parameter in parameters]
    state_tensors = []
    if optimizer is not None:
        for state in optimizer.state.values():
            for value in state.values():
                if hasattr(value, "numel") and hasattr(value, "element_size"):
                    state_tensors.append(value)
    result = {}
    for name, tensors in (
        ("parameters", parameters),
        ("gradients", gradients),
        ("buffers", buffers),
        ("optimizer", state_tensors),
    ):
        total, by_dtype, count = accumulate(tensors)
        result[name] = {"bytes": total, "tensors": count, "bytes_by_dtype": by_dtype}
    result["total_bytes"] = sum(result[name]["bytes"] for name in result)
    return result
