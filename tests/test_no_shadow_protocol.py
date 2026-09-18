import unittest
from pathlib import Path

from scripts.no_shadow_protocol import should_promote_without_shadow
from scripts.run_membench504_gpt51_sg import full_system_out_for_seed


class NoShadowProtocolTest(unittest.TestCase):
    def test_positive_direct_candidate_gain_is_promoted_without_shadow(self) -> None:
        self.assertTrue(
            should_promote_without_shadow(
                additions_count=2,
                mean_delta_f1=0.024,
                false_to_true=4,
                true_to_false=1,
                safety_pass=True,
            )
        )

    def test_direct_candidate_with_nonpositive_gain_is_not_promoted(self) -> None:
        self.assertFalse(
            should_promote_without_shadow(
                additions_count=2,
                mean_delta_f1=-0.001,
                false_to_true=4,
                true_to_false=1,
                safety_pass=True,
            )
        )

    def test_membench_wrapper_does_not_duplicate_seed_directory(self) -> None:
        seed_dir = Path("/tmp/results/seed_20260915")
        self.assertEqual(
            full_system_out_for_seed(seed_dir, 20260915),
            Path("/tmp/results").resolve(),
        )
