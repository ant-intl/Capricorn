"""CPU regressions for DeepSeek native and fidelity routing."""

from importlib import import_module
import unittest

import torch


# The model directory is also the standalone Hugging Face checkpoint directory.
routing = import_module("deepseek-moe-16b-base.deepseek_routing")


class DeepseekRoutingTest(unittest.TestCase):
    def assignment(self, experts, weights, num_experts=4, capacity_top_k=1):
        return routing.assignment_from_selection(
            torch.tensor(experts),
            torch.tensor(weights, dtype=torch.bfloat16),
            num_experts=num_experts,
            capacity_top_k=capacity_top_k,
            capacity_factor=2.0,
        )

    def test_saturated_score_cannot_cross_expert_boundary(self):
        # In FP32, both 3 - 1.0 and 2 - 5.6e-9 round to 2.
        mask = self.assignment([[3, 1], [0, 2]], [[1, 1e-9], [1, 5.6e-9]])
        self.assertEqual(
            mask.tolist(), [[False, True, False, True], [True, False, True, False]]
        )

    def test_small_weights_rank_by_score_within_expert(self):
        # Both weights would disappear if subtracted from expert ID 63.
        mask = self.assignment(
            [[0, 63], [1, 63]], [[1, 1e-7], [1, 1e-6]], num_experts=64
        )
        self.assertEqual(mask[:, 63].tolist(), [False, True])
        self.assertEqual(mask.sum().item(), 3)

    def test_equal_scores_prefer_earlier_tokens_at_capacity(self):
        # Capacity 2 uses the native top-k budget even with all experts active.
        mask = self.assignment([[3, 2, 1, 0]] * 4, [[0.25, 0.25, 0.25, 0.25]] * 4)
        self.assertTrue(mask[:2].all())
        self.assertFalse(mask[2:].any())


if __name__ == "__main__":
    unittest.main()
