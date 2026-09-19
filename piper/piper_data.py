from __future__ import annotations

import os
from pathlib import Path
import struct

import numpy as np


_MMAP_MAGIC = b"MMIDIDX\x00\x00"
_DTYPES = {
    1: np.uint8,
    2: np.int8,
    3: np.int16,
    4: np.int32,
    5: np.int64,
    6: np.float64,
    7: np.float32,
    8: np.uint16,
}


class MegatronTokenStream:
    """Read deterministic sequence windows from a Megatron mmap corpus.

    The underlying ``.bin`` file is a contiguous token stream. Document-end
    tokens inserted during preprocessing make it safe for a window to cross a
    document boundary, matching the packed-sequence behavior used for GPT
    pretraining. Different EP lanes and steps receive disjoint consecutive
    windows until the stream wraps.
    """

    def __init__(self, prefix: str | Path, seed: int = 0):
        self.prefix = Path(prefix)
        self.index_path = Path(f"{self.prefix}.idx")
        self.data_path = Path(f"{self.prefix}.bin")
        self.seed = int(seed)
        if self.seed < 0:
            raise ValueError("data seed must be non-negative")
        if not self.index_path.is_file() or not self.data_path.is_file():
            raise FileNotFoundError(
                f"Megatron mmap dataset requires {self.index_path} and "
                f"{self.data_path}"
            )

        with self.index_path.open("rb") as handle:
            magic = handle.read(9)
            if magic != _MMAP_MAGIC:
                raise ValueError(f"unsupported Megatron index magic in {self.index_path}")
            version = struct.unpack("<Q", handle.read(8))[0]
            if version != 1:
                raise ValueError(f"unsupported Megatron index version {version}")
            dtype_code = struct.unpack("<B", handle.read(1))[0]
            try:
                self.dtype = np.dtype(_DTYPES[dtype_code])
            except KeyError as exc:
                raise ValueError(f"unsupported Megatron dtype code {dtype_code}") from exc
            self.item_count = struct.unpack("<Q", handle.read(8))[0]
            self.document_count = struct.unpack("<Q", handle.read(8))[0]

        data_bytes = os.path.getsize(self.data_path)
        if data_bytes % self.dtype.itemsize:
            raise ValueError(f"unaligned token data file {self.data_path}")
        self.token_count = data_bytes // self.dtype.itemsize
        if self.token_count == 0:
            raise ValueError(f"empty token data file {self.data_path}")
        self._tokens = np.memmap(self.data_path, mode="r", dtype=self.dtype)

    def batch(
        self,
        *,
        step: int,
        ep_rank: int,
        ep_size: int,
        batch_size: int,
        sequence_length: int,
        objective: str = "next-token-after-window",
    ) -> tuple[np.ndarray, np.ndarray]:
        if step < 0:
            raise ValueError("step must be non-negative")
        if not 0 <= ep_rank < ep_size:
            raise ValueError("ep_rank must be in [0, ep_size)")
        if batch_size <= 0 or sequence_length <= 0:
            raise ValueError("batch size and sequence length must be positive")
        if objective not in {"next-token-after-window", "causal-token"}:
            raise ValueError(f"unsupported data objective: {objective}")

        window_length = sequence_length + 1
        tokens_needed = batch_size * window_length
        if tokens_needed > self.token_count:
            raise ValueError(
                f"batch needs {tokens_needed} tokens but corpus has {self.token_count}"
            )
        global_batch = self.seed + step * ep_size + ep_rank
        start = (global_batch * tokens_needed) % self.token_count
        stop = start + tokens_needed
        if stop <= self.token_count:
            packed = np.asarray(self._tokens[start:stop], dtype=np.int64)
        else:
            packed = np.concatenate((
                np.asarray(self._tokens[start:], dtype=np.int64),
                np.asarray(self._tokens[:stop - self.token_count], dtype=np.int64),
            ))
        packed = packed.reshape(batch_size, window_length)
        inputs = packed[:, :-1].copy()
        if objective == "causal-token":
            return inputs, packed[:, 1:].copy()
        return inputs, packed[:, -1].copy()
