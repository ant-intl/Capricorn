import math
import unittest
from types import SimpleNamespace

import torch

from fixed_point import quantized_rms_norm


class FixedPointRMSNormTest(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            fxp_mode="capricorn-piecewise-fixed", fxp_parameters_prepared=True,
        )

    def test_zero_rows_stay_zero_with_subgrid_epsilon(self):
        zero = torch.zeros(2, 4)
        actual = quantized_rms_norm(zero, torch.ones(4), 1e-6, self.config, "rms")
        self.assertTrue(torch.equal(actual, zero), actual)

    def test_small_rows_preserve_mean_square_and_epsilon(self):
        # 0.001 encodes to 262 Q18 units. Its square is below one Q18 unit.
        values = torch.tensor([[0.001, -0.001], [0.001, 0.0]])
        weight = torch.tensor([1.0, 0.5])
        step = 2 ** -18
        x = 262 * step
        for eps in (1e-6, 1e-5):
            with self.subTest(eps=eps):
                actual = quantized_rms_norm(values, weight, eps, self.config, "rms")
                dense = x / math.sqrt(x * x + eps)
                sparse = x / math.sqrt(x * x / 2 + eps)
                expected = torch.tensor([[dense, -dense / 2], [sparse, 0.0]])
                torch.testing.assert_close(actual, expected, atol=2 * step, rtol=0)
                self.assertTrue(torch.equal(actual / step, torch.trunc(actual / step)))
