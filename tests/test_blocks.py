import unittest

import torch
from torch import nn

from piper.piper_blocks import GPTPreNormMoEBlock


class TupleScale(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, value):
        return value * self.scale, None


class Scale(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, value):
        return value * self.scale


class PiperGPTBlockTests(unittest.TestCase):
    def test_matches_two_pre_norm_residual_branches(self):
        block = GPTPreNormMoEBlock(
            TupleScale(2.0), Scale(3.0), 2, hidden_dropout=0.0
        )
        value = torch.tensor([[[1.0, 3.0]]])
        attention = value + 2.0 * block.input_layernorm(value)
        expected = attention + 3.0 * block.post_attention_layernorm(attention)
        torch.testing.assert_close(block(value), expected)

    def test_zero_branches_preserve_identity_and_gradient(self):
        block = GPTPreNormMoEBlock(
            TupleScale(0.0), Scale(0.0), 4, hidden_dropout=0.0
        )
        value = torch.randn(2, 3, 4, requires_grad=True)
        output = block(value)
        torch.testing.assert_close(output, value)
        output.sum().backward()
        torch.testing.assert_close(value.grad, torch.ones_like(value))

    def test_shared_expert_is_added_to_routed_output(self):
        block = GPTPreNormMoEBlock(
            TupleScale(0.0), Scale(2.0), 2, hidden_dropout=0.0,
            shared_experts=[Scale(5.0)],
        )
        value = torch.tensor([[[1.0, 3.0]]])
        normalized = block.post_attention_layernorm(value)
        expected = value + 7.0 * normalized
        torch.testing.assert_close(block(value), expected)


if __name__ == "__main__":
    unittest.main()
