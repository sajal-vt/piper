from pathlib import Path
import struct
import tempfile

import numpy as np

from piper.piper_data import MegatronTokenStream
from piper.piper_optim import scheduled_learning_rate


def test_linear_warmup_and_cosine_decay():
    values = [
        scheduled_learning_rate(step, 10, 1.0e-4, 2, 1.0e-5, "cosine")
        for step in range(10)
    ]
    assert values[0] == 5.0e-5
    assert values[1] == 1.0e-4
    assert values[2] == 1.0e-4
    assert values[-1] == 1.0e-5
    assert all(a >= b for a, b in zip(values[1:], values[2:]))


def test_megatron_stream_advances_and_shards_ep_lanes():
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "tokens"
        np.arange(80, dtype=np.uint16).tofile(f"{prefix}.bin")
        with Path(f"{prefix}.idx").open("wb") as handle:
            handle.write(b"MMIDIDX\x00\x00")
            handle.write(struct.pack("<Q", 1))
            handle.write(struct.pack("<B", 8))
            handle.write(struct.pack("<Q", 1))
            handle.write(struct.pack("<Q", 2))

        stream = MegatronTokenStream(prefix)
        x0, y0 = stream.batch(
            step=0, ep_rank=0, ep_size=2, batch_size=2, sequence_length=3
        )
        x1, y1 = stream.batch(
            step=0, ep_rank=1, ep_size=2, batch_size=2, sequence_length=3
        )
        x2, y2 = stream.batch(
            step=1, ep_rank=0, ep_size=2, batch_size=2, sequence_length=3
        )

        np.testing.assert_array_equal(x0, [[0, 1, 2], [4, 5, 6]])
        np.testing.assert_array_equal(y0, [3, 7])
        np.testing.assert_array_equal(x1, [[8, 9, 10], [12, 13, 14]])
        np.testing.assert_array_equal(y1, [11, 15])
        np.testing.assert_array_equal(x2, [[16, 17, 18], [20, 21, 22]])
        np.testing.assert_array_equal(y2, [19, 23])

        causal_x, causal_y = stream.batch(
            step=0,
            ep_rank=0,
            ep_size=2,
            batch_size=2,
            sequence_length=3,
            objective="causal-token",
        )
        np.testing.assert_array_equal(causal_x, [[0, 1, 2], [4, 5, 6]])
        np.testing.assert_array_equal(causal_y, [[1, 2, 3], [5, 6, 7]])
