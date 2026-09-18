#!/usr/bin/env python3
"""Forward concise per-seed configuration progress into the main run log."""

from __future__ import annotations

import re
import json
import time
from pathlib import Path


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
OUT = ROOT / "exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed"
MAIN_LOG = OUT / "run.log"
SEEDS = (20260903, 20260904, 20260905)
KEEP = re.compile(
    r"Resuming Stage|Evolution Round|\[\d+/1986\] primary=|"
    r"Round \d+: selection|Round \d+ complete:|EVOLUTION COMPLETE|"
    r"Best: Round|configuration phase complete"
)


def main() -> None:
    offsets: dict[Path, int] = {}
    cache_buckets: dict[Path, int] = {}
    with MAIN_LOG.open("a", buffering=1) as output:
        output.write(
            f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} "
            "PROGRESS FORWARDER STARTED: concise seed logs follow\n"
        )
        while True:
            for seed in SEEDS:
                path = OUT / f"seed_{seed}" / "config_evolution.log"
                if not path.exists():
                    continue
                if path not in offsets:
                    offsets[path] = path.stat().st_size
                    continue
                with path.open(errors="replace") as source:
                    source.seek(offsets[path])
                    for line in source:
                        if KEEP.search(line):
                            output.write(f"[seed={seed}] {line}")
                    offsets[path] = source.tell()
            for summary_path in OUT.rglob("api_cache_summary.json"):
                try:
                    summary = json.loads(summary_path.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                calls = int(summary.get("logical_calls") or 0)
                bucket = calls // 500
                previous_bucket = cache_buckets.get(summary_path, -1)
                if calls and bucket > previous_bucket:
                    hit_rate = float(
                        summary.get("overall_provider_hit_rate") or 0.0
                    )
                    cached_rate = float(summary.get("cached_token_rate") or 0.0)
                    failed = int(summary.get("failed_calls") or 0)
                    relative = summary_path.relative_to(OUT)
                    output.write(
                        f"[cache={relative.parent}] calls={calls} "
                        f"provider_hit_rate={hit_rate:.2%} "
                        f"cached_token_rate={cached_rate:.2%} "
                        f"failed={failed}\n"
                    )
                    cache_buckets[summary_path] = bucket
            if (OUT / "status.json").exists():
                output.write(
                    f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} "
                    "PROGRESS FORWARDER STOPPED: experiment complete\n"
                )
                return
            time.sleep(2)


if __name__ == "__main__":
    main()
