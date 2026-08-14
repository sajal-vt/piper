import unittest

import torch

from piper.migratable_gate import MigratableTopKGate


class MigratableGateTests(unittest.TestCase):
    def setUp(self):
        self.gate = MigratableTopKGate(
            model_dim=3,
            num_global_experts=4,
            k=2,
            fp32_gate=True,
            capacity_factor=1.25,
            gate_noise=0.0,
        )
        with torch.no_grad():
            self.gate.wg.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [1.0, 1.0, 1.0],
                    ]
                )
            )

    def test_identity_matches_logical_logits(self):
        inputs = torch.tensor([[2.0, 3.0, 5.0]])
        torch.testing.assert_close(
            self.gate(inputs),
            self.gate.logical_logits(inputs),
        )

    def test_placement_reorders_output_columns(self):
        inputs = torch.tensor([[2.0, 3.0, 5.0]])
        logical = self.gate.logical_logits(inputs)
        placement = torch.tensor([2, 0, 3, 1])
        self.gate.set_placement(placement)
        torch.testing.assert_close(
            self.gate(inputs),
            logical.index_select(1, placement),
        )
        self.assertEqual(
            self.gate.logical_to_physical().tolist(),
            [1, 3, 0, 2],
        )

    def test_swap_updates_mapping(self):
        self.gate.swap_physical_slots(0, 3)
        self.assertEqual(self.gate.physical_to_logical.tolist(), [3, 1, 2, 0])
        self.gate.validate_placement()

    def test_gradient_flows_to_logical_router_row(self):
        self.gate.set_placement(torch.tensor([2, 0, 3, 1]))
        inputs = torch.tensor([[2.0, 3.0, 5.0]], requires_grad=True)
        self.gate(inputs)[:, 0].sum().backward()
        gradient = self.gate.wg.weight.grad
        self.assertEqual(torch.count_nonzero(gradient[0]).item(), 0)
        self.assertGreater(torch.count_nonzero(gradient[2]).item(), 0)

    def test_mapping_round_trips_through_state_dict(self):
        self.gate.set_placement(torch.tensor([2, 0, 3, 1]))
        restored = MigratableTopKGate(3, 4, k=2, fp32_gate=True)
        restored.load_state_dict(self.gate.state_dict())
        self.assertEqual(restored.physical_to_logical.tolist(), [2, 0, 3, 1])
        torch.testing.assert_close(restored.wg.weight, self.gate.wg.weight)

    def test_invalid_mapping_and_slot_are_rejected(self):
        with self.assertRaises(ValueError):
            self.gate.set_placement(torch.tensor([0, 0, 2, 3]))
        with self.assertRaises(ValueError):
            self.gate.set_placement(torch.tensor([0, 1, 2]))
        with self.assertRaises(IndexError):
            self.gate.swap_physical_slots(0, 4)

    def test_tutel_compatible_attributes(self):
        self.assertEqual(self.gate.top_k, 2)
        self.assertEqual(self.gate.capacity_factor, 1.25)
        self.assertEqual(self.gate.gate_noise, 0.0)
        self.assertEqual(self.gate.wg.weight.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
