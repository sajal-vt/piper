"""Atomic rank-sharded checkpoints for Piper pipeline/EP training."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
from typing import Any

import torch
import torch.distributed as dist
from torch import nn


CHECKPOINT_VERSION = 1


@dataclass(frozen=True, slots=True)
class CheckpointTopology:
    world_size: int
    pipeline_parallel_size: int
    expert_parallel_size: int
    num_layers: int
    model_dim: int
    hidden_size: int
    num_local_experts: int
    dtype: str
    migration_enabled: bool
    global_rank: int
    stage_rank: int
    layer_start: int
    layer_end: int

    def global_config(self) -> dict[str, Any]:
        result = asdict(self)
        for key in ("global_rank", "stage_rank", "layer_start", "layer_end"):
            result.pop(key)
        return result

    def local_config(self) -> dict[str, int]:
        return {
            "global_rank": self.global_rank,
            "stage_rank": self.stage_rank,
            "layer_start": self.layer_start,
            "layer_end": self.layer_end,
        }


def save_sharded_checkpoint(
    root: str | Path,
    *,
    step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    topology: CheckpointTopology,
    group: dist.ProcessGroup | None = None,
) -> Path:
    """Save one shard per global rank, then publish a completion manifest."""

    if step <= 0:
        raise ValueError("checkpoint step must be positive")
    rank, world_size = _rank_and_world(group)
    if (rank, world_size) != (topology.global_rank, topology.world_size):
        raise ValueError("runtime rank/world size does not match checkpoint topology")

    checkpoint_dir = Path(root) / f"step-{step:08d}"
    manifest_path = checkpoint_dir / "manifest.json"
    if checkpoint_dir.exists():
        raise FileExistsError(
            f"checkpoint directory already exists: {checkpoint_dir}"
        )
    if rank == 0:
        checkpoint_dir.mkdir(parents=True)
    _barrier(group)

    shard_name = f"rank-{rank:05d}.pt"
    shard_path = checkpoint_dir / shard_name
    temporary_path = checkpoint_dir / f".{shard_name}.tmp-{os.getpid()}"
    payload = {
        "version": CHECKPOINT_VERSION,
        "step": step,
        "topology": topology.global_config(),
        "local": topology.local_config(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": {
            "python": random.getstate(),
            "torch": torch.get_rng_state(),
            "cuda": (
                torch.cuda.get_rng_state()
                if torch.cuda.is_available()
                else None
            ),
        },
    }
    torch.save(payload, temporary_path)
    os.replace(temporary_path, shard_path)
    _barrier(group)

    if rank == 0:
        manifest = {
            "version": CHECKPOINT_VERSION,
            "complete": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "step": step,
            "topology": topology.global_config(),
            "rank_shards": [
                f"rank-{shard_rank:05d}.pt"
                for shard_rank in range(world_size)
            ],
        }
        temporary_manifest = checkpoint_dir / ".manifest.json.tmp"
        temporary_manifest.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        os.replace(temporary_manifest, manifest_path)
    _barrier(group)
    return checkpoint_dir


def load_sharded_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    topology: CheckpointTopology,
    device: torch.device,
    group: dist.ProcessGroup | None = None,
) -> tuple[int, Path]:
    """Restore the latest complete checkpoint at ``path`` or a step directory."""

    rank, world_size = _rank_and_world(group)
    if (rank, world_size) != (topology.global_rank, topology.world_size):
        raise ValueError("runtime rank/world size does not match checkpoint topology")
    checkpoint_dir = resolve_checkpoint(path)
    manifest = json.loads((checkpoint_dir / "manifest.json").read_text())
    _validate_manifest(manifest, topology)

    shard_name = f"rank-{rank:05d}.pt"
    if shard_name not in manifest["rank_shards"]:
        raise ValueError(f"checkpoint manifest does not contain {shard_name}")
    shard_path = checkpoint_dir / shard_name
    if not shard_path.is_file():
        raise FileNotFoundError(f"checkpoint shard is missing: {shard_path}")
    payload = torch.load(shard_path, map_location=device, weights_only=False)
    _validate_shard(payload, manifest, topology)
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    random.setstate(payload["rng"]["python"])
    torch.set_rng_state(payload["rng"]["torch"].cpu())
    if torch.cuda.is_available() and payload["rng"]["cuda"] is not None:
        torch.cuda.set_rng_state(payload["rng"]["cuda"].cpu())
    _barrier(group)
    return int(payload["step"]), checkpoint_dir


def resolve_checkpoint(path: str | Path) -> Path:
    candidate = Path(path)
    if (candidate / "manifest.json").is_file():
        return candidate
    if not candidate.is_dir():
        raise FileNotFoundError(f"checkpoint path does not exist: {candidate}")
    complete = []
    for step_dir in candidate.glob("step-*"):
        manifest_path = step_dir / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if manifest.get("complete") is True:
            complete.append((int(manifest.get("step", -1)), step_dir))
    if not complete:
        raise FileNotFoundError(f"no complete checkpoint found under {candidate}")
    return max(complete, key=lambda item: item[0])[1]


def _validate_manifest(
    manifest: dict[str, Any], topology: CheckpointTopology
) -> None:
    if manifest.get("version") != CHECKPOINT_VERSION:
        raise ValueError("unsupported checkpoint version")
    if manifest.get("complete") is not True:
        raise ValueError("checkpoint is not marked complete")
    if manifest.get("topology") != topology.global_config():
        raise ValueError("checkpoint topology/model configuration mismatch")
    if len(manifest.get("rank_shards", ())) != topology.world_size:
        raise ValueError("checkpoint rank-shard count mismatch")


def _validate_shard(
    payload: dict[str, Any],
    manifest: dict[str, Any],
    topology: CheckpointTopology,
) -> None:
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError("checkpoint shard version mismatch")
    if payload.get("step") != manifest.get("step"):
        raise ValueError("checkpoint shard step mismatch")
    if payload.get("topology") != topology.global_config():
        raise ValueError("checkpoint shard topology mismatch")
    if payload.get("local") != topology.local_config():
        raise ValueError("checkpoint shard local-layout mismatch")


def _rank_and_world(
    group: dist.ProcessGroup | None,
) -> tuple[int, int]:
    if not dist.is_available() or not dist.is_initialized():
        return 0, 1
    return dist.get_rank(group), dist.get_world_size(group)


def _barrier(group: dist.ProcessGroup | None) -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier(group)
