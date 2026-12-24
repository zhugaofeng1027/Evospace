"""EvoSpace v2 (ACL 2027) — Pure Self-Evolution for Frozen Open-Weight Agents.

Zero-leakage, conversation-isolated, dataset-agnostic edit-space evolution.
"""

from .capabilities import (
    ARM_SPECS,
    CAPABILITY_REGISTRY,
    E0_CAPABILITIES,
    HarnessState,
    default_h0,
)

__all__ = [
    "ARM_SPECS",
    "CAPABILITY_REGISTRY",
    "E0_CAPABILITIES",
    "HarnessState",
    "default_h0",
]
