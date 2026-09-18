"""Small, auditable admission helpers for SG runs without a shadow pass."""

from __future__ import annotations


def should_promote_without_shadow(
    *,
    additions_count: int,
    mean_delta_f1: float,
    false_to_true: int,
    true_to_false: int,
    safety_pass: bool,
) -> bool:
    """Return whether a direct candidate-vs-previous comparison may promote.

    When a same-round no-change shadow is deliberately omitted, the candidate
    is compared with the previously committed result.  The existing admission
    gates remain unchanged apart from that reference arm.
    """
    return bool(
        additions_count > 0
        and mean_delta_f1 >= 0.0
        and false_to_true > true_to_false
        and safety_pass
    )
