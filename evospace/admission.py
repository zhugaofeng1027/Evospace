"""Shared admission rule for self-guided memory edits."""

from __future__ import annotations


def should_promote(
    *,
    additions_count: int,
    mean_delta_f1: float,
    false_to_true: int,
    true_to_false: int,
    safety_pass: bool,
) -> bool:
    """Compare a candidate with the unchanged control or the last retained state."""
    return bool(
        additions_count > 0
        and mean_delta_f1 >= 0.0
        and false_to_true > true_to_false
        and safety_pass
    )
