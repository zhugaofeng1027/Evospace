import unittest

from evospace.admission import should_promote


class NoShadowProtocolTest(unittest.TestCase):
    def test_positive_direct_candidate_gain_is_promoted_without_shadow(self) -> None:
        self.assertTrue(
            should_promote(
                additions_count=2,
                mean_delta_f1=0.024,
                false_to_true=4,
                true_to_false=1,
                safety_pass=True,
            )
        )

    def test_direct_candidate_with_nonpositive_gain_is_not_promoted(self) -> None:
        self.assertFalse(
            should_promote(
                additions_count=2,
                mean_delta_f1=-0.001,
                false_to_true=4,
                true_to_false=1,
                safety_pass=True,
            )
        )
