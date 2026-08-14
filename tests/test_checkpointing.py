from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from piper.checkpointing import (
    CheckpointTopology,
    load_sharded_checkpoint,
    resolve_checkpoint,
    save_sharded_checkpoint,
)
from piper.migratable_gate import MigratableTopKGate
from piper.migration_scheduler import MigrationSchedulerState


class _CheckpointModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.expert = nn.Parameter(torch.arange(6.0).view(2, 3))
        self.gate = MigratableTopKGate(3, 4, k=2, fp32_gate=True)
        self.scheduler = MigrationSchedulerState(
            threshold=0.2,
            hysteresis_ratio=0.5,
            min_steps_between_events=4,
        )


def _topology(**changes):
    values = {
        "world_size": 1,
        "pipeline_parallel_size": 1,
        "expert_parallel_size": 1,
        "num_layers": 1,
        "model_dim": 3,
        "hidden_size": 4,
        "num_local_experts": 2,
        "dtype": "float32",
        "migration_enabled": True,
        "global_rank": 0,
        "stage_rank": 0,
        "layer_start": 0,
        "layer_end": 1,
    }
    values.update(changes)
    return CheckpointTopology(**values)


class CheckpointTests(unittest.TestCase):
    def test_model_optimizer_mapping_scheduler_and_rng_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            model = _CheckpointModel()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            model.expert.sum().backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            model.gate.set_placement(torch.tensor([2, 0, 3, 1]))
            model.scheduler.apply_decision(
                step=3,
                armed_after=False,
                event_happened=True,
                bytes_transferred=64,
                migration_ms=1.5,
            )
            torch.manual_seed(123)
            expected_rng_value = torch.rand(1)
            torch.manual_seed(123)
            checkpoint = save_sharded_checkpoint(
                directory,
                step=3,
                model=model,
                optimizer=optimizer,
                topology=_topology(),
            )

            restored = _CheckpointModel()
            restored_optimizer = torch.optim.Adam(restored.parameters(), lr=1e-3)
            step, resolved = load_sharded_checkpoint(
                directory,
                model=restored,
                optimizer=restored_optimizer,
                topology=_topology(),
                device=torch.device("cpu"),
            )
            self.assertEqual(step, 3)
            self.assertEqual(resolved, checkpoint)
            torch.testing.assert_close(restored.expert, model.expert)
            self.assertEqual(
                restored.gate.physical_to_logical.tolist(), [2, 0, 3, 1]
            )
            self.assertFalse(restored.scheduler.armed.item())
            self.assertEqual(restored.scheduler.cumulative_bytes.item(), 64)
            self.assertEqual(torch.rand(1).item(), expected_rng_value.item())
            self.assertTrue(restored_optimizer.state)

    def test_topology_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            model = _CheckpointModel()
            optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
            save_sharded_checkpoint(
                directory,
                step=1,
                model=model,
                optimizer=optimizer,
                topology=_topology(),
            )
            with self.assertRaises(ValueError):
                load_sharded_checkpoint(
                    directory,
                    model=_CheckpointModel(),
                    optimizer=torch.optim.SGD(
                        _CheckpointModel().parameters(), lr=1e-3
                    ),
                    topology=_topology(expert_parallel_size=2),
                    device=torch.device("cpu"),
                )

    def test_latest_complete_checkpoint_is_selected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = _CheckpointModel()
            optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
            first = save_sharded_checkpoint(
                root,
                step=2,
                model=model,
                optimizer=optimizer,
                topology=_topology(),
            )
            second = save_sharded_checkpoint(
                root,
                step=5,
                model=model,
                optimizer=optimizer,
                topology=_topology(),
            )
            self.assertNotEqual(first, second)
            self.assertEqual(resolve_checkpoint(root), second)


if __name__ == "__main__":
    unittest.main()
