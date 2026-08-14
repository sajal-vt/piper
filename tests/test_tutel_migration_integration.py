import unittest

from tutel import moe

from piper.migratable_gate import MigratableTopKGate


class TutelMigrationIntegrationTests(unittest.TestCase):
    def test_custom_gate_constructs_inside_tutel_moe_layer(self):
        layer = moe.moe_layer(
            gate_type={
                "type": "custom",
                "module": MigratableTopKGate,
                "k": 2,
                "fp32_gate": True,
                "capacity_factor": 1.0,
            },
            experts={
                "type": "ffn",
                "count_per_node": 4,
                "hidden_size_per_expert": 8,
            },
            model_dim=8,
        )
        self.assertIsInstance(layer.gates[0], MigratableTopKGate)
        self.assertEqual(layer.gates[0].physical_to_logical.tolist(), [0, 1, 2, 3])
        self.assertEqual(layer.num_global_experts, 4)


if __name__ == "__main__":
    unittest.main()
