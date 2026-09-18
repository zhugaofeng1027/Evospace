#!/usr/bin/env python3
"""Print one compact overall progress bar for the LowLevel-504 rollout."""

from __future__ import annotations

import re
import sys
from pathlib import Path


QA_COUNT = 504
CONFIG_PASSES = 8
SG_MAX_PASSES = 7  # frozen baseline + (shadow + candidate) * 3
TOTAL_PASSES = CONFIG_PASSES + SG_MAX_PASSES
# Every isolated MemBench pass has two substantial phases: build 504 local
# indices, then evaluate 504 questions. Count both so the bar moves throughout.
TOTAL_UNITS = QA_COUNT * 2 * TOTAL_PASSES


def read_text(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except FileNotFoundError:
        return ""


def accumulated_progress(values: list[int], cap: int) -> int:
    """Accumulate counters that reset to zero at the start of each pass."""
    total = 0
    previous = 0
    for value in values:
        value = max(0, min(QA_COUNT, value))
        if value < previous:
            total += previous
        previous = value
    return min(cap, total + previous)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {Path(sys.argv[0]).name} OUTPUT_DIR")

    output_dir = Path(sys.argv[1]).expanduser().resolve()
    config_log = read_text(output_dir / "config_evolution.console.log")
    sg_log = read_text(output_dir / "sg.console.log")

    if (output_dir / "status.json").exists():
        done = TOTAL_UNITS
        stage = "完成"
    else:
        index_done = min(
            QA_COUNT * TOTAL_PASSES,
            config_log.count("Index ready:") + sg_log.count("Index ready:"),
        )
        config_values = [
            int(value)
            for value in re.findall(r"\[(\d+)/504\]\s+primary=", config_log)
        ]
        config_done = accumulated_progress(
            config_values, QA_COUNT * CONFIG_PASSES
        )
        sg_values = [
            int(value)
            for value in re.findall(r"completed=(\d+)/504", sg_log)
        ]
        sg_done = accumulated_progress(sg_values, QA_COUNT * SG_MAX_PASSES)
        done = index_done + config_done + sg_done

        if not (output_dir / "native_config_loop/evolution_summary.json").exists():
            round_matches = list(
                re.finditer(r"Evolution Round (\d+)", config_log)
            )
            if round_matches:
                latest_round = int(round_matches[-1].group(1))
                round_text = config_log[round_matches[-1].start():]
                round_indices = min(QA_COUNT, round_text.count("Index ready:"))
                round_evals = [
                    int(value)
                    for value in re.findall(
                        r"\[(\d+)/504\]\s+primary=", round_text
                    )
                ]
                round_eval_done = round_evals[-1] if round_evals else 0
            else:
                latest_round = 0
                round_indices = 0
                round_eval_done = 0
            if round_indices < QA_COUNT:
                stage = f"配置进化 R{latest_round} 建索引 {round_indices}/{QA_COUNT}"
            else:
                stage = f"配置进化 R{latest_round} 评测 {round_eval_done}/{QA_COUNT}"
        elif sg_done == 0:
            stage = "SG 冻结基线准备"
        else:
            latest = re.findall(r"EvolveMem2 R(\d+) ([^:\n]+):", sg_log)
            stage = (
                f"SG R{latest[-1][0]} {latest[-1][1]}" if latest else "SG 运行中"
            )

    fraction = min(1.0, done / TOTAL_UNITS)
    width = 40
    filled = round(width * fraction)
    bar = "#" * filled + "-" * (width - filled)
    print(f"总进度 [{bar}] {fraction * 100:5.1f}% | {stage}")


if __name__ == "__main__":
    main()
