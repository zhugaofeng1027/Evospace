#!/usr/bin/env python3
"""Answer-evaluated E3: E1 fixed state with frozen transcript locator supplement."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ["E3_TRANSCRIPT_LOCATOR"] = "1"
import run_e1_all_zero_a1r2_m as e1

e1.OUT = ROOT / "experiments/coevo_qa300/e3_answer_evaluated_20260912"
e1.CONFIG = ROOT / "experiments/coevo_qa300/configs/E3_answer_evaluated.yaml"
e1.PREREG = ROOT / "experiments/coevo_qa300/E3_ANSWER_EVALUATED_PREREGISTRATION.md"

if __name__ == "__main__":
    e1.main()
