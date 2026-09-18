#!/usr/bin/env python3
"""P0-A launcher with an allowlisted, lossless orphan-attempt recovery."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECOVERY_ROOT = ROOT / "experiments/p0_p1_completion_20260915/fair_strategy/seed_20260910"
RECOVERY_MANIFEST = RECOVERY_ROOT / "recovery_manifest.json"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts/coevo_qa300")]


if len(sys.argv) > 1 and sys.argv[1] == "run":
    if not RECOVERY_MANIFEST.exists():
        raise RuntimeError(f"missing recovery manifest: {RECOVERY_MANIFEST}")
    import run_table4_qa300
    from p0_audited_recovery import install_context_recovery

    install_context_recovery(run_table4_qa300, RECOVERY_ROOT,
                             json.loads(RECOVERY_MANIFEST.read_text()))

import run_p0_fair_strategy_safe as safe


if __name__ == "__main__":
    safe.runner.main()
