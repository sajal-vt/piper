import os
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from piper.expert_state_migration import (
    SwapInstruction,
    instructions_from_tensor,
    instructions_to_tensor,
    migrate_expert_state,
)


class _BatchedExperts(nn.Module):
    def __init__(self, rank):
        super().__init__()
        values = torch.tensor(
            [
                [rank * 10.0, rank * 10.0 + 1.0],
                [rank * 10.0 + 2.0, rank * 10.0 + 3.0],
            ]
        )
        self.weight = nn.Parameter(values)


def _distributed_swap_worker(rank, world_size, rendezvous):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
    )
    try:
        experts = _BatchedExperts(rank)
        optimizer = torch.optim.Adam(experts.parameters(), lr=1e-3)
        parameter = experts.weight
        optimizer.state[parameter]["step"] = torch.tensor(7.0)
        optimizer.state[parameter]["exp_avg"] = torch.full_like(
            parameter, rank + 1.0
        )
        optimizer.state[parameter]["exp_avg_sq"] = torch.full_like(
            parameter, (rank + 1.0) * 10.0
        )
        mapping = torch.arange(4, dtype=torch.int64)
        instructions = (
            SwapInstruction(0, 1, 1, 1, 0, 2),
            SwapInstruction(0, 1, 2, 1, 1, 3),
        )

        result = migrate_expert_state(
            experts=experts,
            optimizer=optimizer,
            physical_to_logical=mapping,
            instructions=instructions,
            group=dist.group.WORLD,
        )

        assert mapping.tolist() == [0, 3, 1, 2]
        assert result.swaps == 2
        assert result.bytes_transferred == 96
        assert optimizer.state[parameter]["step"].item() == 7.0
        if rank == 0:
            assert torch.equal(parameter[1], torch.tensor([12.0, 13.0]))
            assert torch.equal(
                optimizer.state[parameter]["exp_avg"][1],
                torch.tensor([2.0, 2.0]),
            )
            assert torch.equal(
                optimizer.state[parameter]["exp_avg_sq"][1],
                torch.tensor([20.0, 20.0]),
            )
        else:
            assert torch.equal(parameter[0], torch.tensor([2.0, 3.0]))
            assert torch.equal(parameter[1], torch.tensor([10.0, 11.0]))
            assert torch.equal(
                optimizer.state[parameter]["exp_avg"][0],
                torch.tensor([1.0, 1.0]),
            )
            assert torch.equal(
                optimizer.state[parameter]["exp_avg_sq"][0],
                torch.tensor([10.0, 10.0]),
            )
    finally:
        dist.destroy_process_group()


class ExpertStateMigrationTests(unittest.TestCase):
    def test_instruction_tensor_round_trip(self):
        instructions = (
            SwapInstruction(0, 1, 1, 2, 0, 4),
            SwapInstruction(1, 0, 2, 0, 1, 4),
        )
        encoded = instructions_to_tensor(
            instructions, device=torch.device("cpu")
        )
        self.assertEqual(instructions_from_tensor(encoded), instructions)

    def test_empty_instruction_tensor_round_trip(self):
        encoded = instructions_to_tensor((), device=torch.device("cpu"))
        self.assertEqual(tuple(encoded.shape), (0, 6))
        self.assertEqual(instructions_from_tensor(encoded), ())

    @unittest.skipUnless(
        os.environ.get("PIPER_RUN_DISTRIBUTED_TESTS") == "1",
        "set PIPER_RUN_DISTRIBUTED_TESTS=1 where local sockets are allowed",
    )
    def test_parameter_and_adam_state_move_together(self):
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = str(Path(directory) / "rendezvous")
            mp.spawn(
                _distributed_swap_worker,
                args=(2, rendezvous),
                nprocs=2,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
