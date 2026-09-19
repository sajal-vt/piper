import unittest

import torch

from piper.piper_rotary import apply_rotary_pos_emb


class PiperRotaryTests(unittest.TestCase):
    def test_preserves_attention_head_shape(self):
        queries = torch.randn(2, 4, 8, 64, dtype=torch.float16)
        keys = torch.randn(2, 4, 8, 64, dtype=torch.float16)
        cosine = torch.ones(8, 64)
        sine = torch.zeros(8, 64)
        rotated_queries, rotated_keys = apply_rotary_pos_emb(
            queries, keys, cosine, sine
        )
        self.assertEqual(rotated_queries.shape, queries.shape)
        self.assertEqual(rotated_keys.shape, keys.shape)
        self.assertEqual(rotated_queries.dtype, queries.dtype)
        self.assertEqual(rotated_keys.dtype, keys.dtype)
        torch.testing.assert_close(rotated_queries, queries)
        torch.testing.assert_close(rotated_keys, keys)


if __name__ == "__main__":
    unittest.main()
