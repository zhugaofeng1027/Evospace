#!/usr/bin/env python3
"""Compact monitor for the P0/P1 completion suite."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
BASE = ROOT / "experiments/p0_p1_completion_20260915"


def read(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def main() -> None:
    print("P0/P1 completion monitor")
    for path in sorted(BASE.glob("**/status.json")):
        value = read(path) or {}
        print(f"{path.relative_to(BASE)}: {value.get('status')} round={value.get('round','-')} stage={value.get('stage','-')} f1={value.get('f1','-')}")
    for path in sorted(BASE.glob("**/api_cache_summary.json")):
        value = read(path) or {}
        print(f"{path.relative_to(BASE)}: calls={value.get('logical_calls','-')} success={value.get('successful_responses','-')} failed={value.get('failed_calls','-')} hit={value.get('overall_provider_hit_rate','-')}")
    for path in sorted(BASE.glob("**/summary.json")):
        value = read(path) or {}
        if "round" in value and "f1" in value:
            print(f"{path.relative_to(BASE)}: R{value['round']} F1={100*float(value['f1']):.2f}% action={value.get('action', value.get('switch',{}).get('action','-'))}")


if __name__ == "__main__": main()
