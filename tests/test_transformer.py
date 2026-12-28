import unittest

import numpy as np

from src.runtime.transformer import make_block_fixture, reference_block


class TransformerReferenceTests(unittest.TestCase):
    def test_shapes_dtype_and_residual(self):
        for batch, sequence in ((1, 1), (1, 5), (2, 3)):
            with self.subTest(batch=batch, sequence=sequence):
                x, weights = make_block_fixture(batch, sequence, 8, 16)
                result = reference_block(x, weights)
                for activation in (result.after_attention, result.mlp_output, result.output):
                    self.assertEqual(activation.shape, x.shape)
                    self.assertEqual(activation.dtype, np.float32)
                    self.assertTrue(np.isfinite(activation).all())
                np.testing.assert_array_equal(
                    result.output, result.after_attention + result.mlp_output
                )

    def test_future_tokens_cannot_change_the_prefix(self):
        x, weights = make_block_fixture(2, 5, 8, 16)
        changed = x.copy()
        changed[:, 3:] *= -3
        original = reference_block(x, weights)
        updated = reference_block(changed, weights)
        np.testing.assert_allclose(
            original.after_attention[:, :3], updated.after_attention[:, :3],
            rtol=1e-4, atol=2e-4,
        )
        np.testing.assert_allclose(
            original.output[:, :3], updated.output[:, :3], rtol=1e-4, atol=2e-4
        )
        self.assertFalse(np.allclose(original.output[:, 3:], updated.output[:, 3:]))
