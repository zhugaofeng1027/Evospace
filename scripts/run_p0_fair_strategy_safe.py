#!/usr/bin/env python3
"""Concurrency-safe launcher for one P0-A arm.

The preregistered runner writes a per-seed status file.  When independent arm
processes share a seed, its fixed ``status.json.tmp`` name can collide.  This
thin launcher leaves the frozen runner untouched and only replaces its atomic
writer with a process-unique temporary name before dispatching the normal CLI.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "coevo_qa300"))
import run_p0_fair_strategy as runner  # noqa: E402


def safe_write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Include pid and nanoseconds so concurrent arm processes never share a
    # temporary pathname.  os.replace remains atomic for each writer.
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    os.replace(tmp, path)


runner.write_json = safe_write_json

if __name__ == "__main__":
    runner.main()
