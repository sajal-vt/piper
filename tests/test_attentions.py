import unittest

import torch

from piper.attentions import AttentionSDPA


class AttentionSDPATests(unittest.TestCase):
    def test_mha_shape_and_gradient(self):
        attention = AttentionSDPA(16, 4)
        value = torch.randn(2, 5, 16, requires_grad=True)
        output, cache = attention(value)
        self.assertEqual(output.shape, value.shape)
        self.assertIsNone(cache)
        output.sum().backward()
        self.assertIsNotNone(value.grad)

    def test_rotary_cache_extends_keys_and_values(self):
        attention = AttentionSDPA(
            16, 4, use_rotary_pos_emb=True, max_position_embeddings=8
        )
        first_output, cache = attention(
            torch.randn(2, 3, 16), cache=(None, None)
        )
        second_output, cache = attention(torch.randn(2, 2, 16), cache=cache)
        self.assertEqual(first_output.shape, (2, 3, 16))
        self.assertEqual(second_output.shape, (2, 2, 16))
        self.assertEqual(cache[0].shape, (2, 4, 5, 4))
        self.assertEqual(cache[1].shape, (2, 4, 5, 4))

    def test_grouped_query_attention(self):
        attention = AttentionSDPA(32, 8, attention_type="GQA")
        output, _ = attention(torch.randn(2, 4, 32))
        self.assertEqual(output.shape, (2, 4, 32))


if __name__ == "__main__":
    unittest.main()
