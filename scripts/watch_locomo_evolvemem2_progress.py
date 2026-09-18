#!/usr/bin/env python3
"""Show overall and current-pass progress for one LoCoMo EvolveMem-2.0 seed."""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path


QA_COUNT = 1986
CONFIG_PASSES = 8


def read_text(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except FileNotFoundError:
        return ""


def seed_log_slice(text: str, seed: int) -> str:
    marker = f"seed={seed}: starting configuration phase"
    start = text.find(marker)
    if start < 0:
        return ""
    next_seed = text.find("seed=", start + len(marker))
    return text[start:] if next_seed < 0 else text[start:next_seed]


def accumulated(values: list[int], passes: int) -> int:
    total = 0
    previous = 0
    for value in values:
        value = max(0, min(QA_COUNT, value))
        if value < previous:
            total += previous
        previous = value
    return min(QA_COUNT * passes, total + previous)


def bar(percent: float, width: int = 40) -> str:
    filled = round(width * max(0.0, min(100.0, percent)) / 100.0)
    return "#" * filled + "-" * (width - filled)


def snapshot(output_dir: Path, seed: int, memory_rounds: int) -> tuple[float, str, float, str]:
    seed_dir = output_dir / f"seed_{seed}"
    config_log = read_text(seed_dir / "config_evolution.log")
    main_log = seed_log_slice(read_text(output_dir / "run_rollouts23.log"), seed)
    if not main_log:
        main_log = seed_log_slice(read_text(output_dir / "run.log"), seed)

    memory_dir = seed_dir / "memory_evolution"
    total_passes = CONFIG_PASSES + 1 + 2 * memory_rounds
    total_units = total_passes * QA_COUNT

    if (memory_dir / "status.json").exists():
        return 100.0, "全部完成", 100.0, f"{QA_COUNT}/{QA_COUNT}"

    config_values = [
        int(value)
        for value in re.findall(r"\[(\d+)/1986\]\s+primary=", config_log)
    ]
    config_done = accumulated(config_values, CONFIG_PASSES)

    sg_values = [
        int(value)
        for value in re.findall(r"completed=(\d+)/1986", main_log)
    ]
    memory_done = accumulated(sg_values, 1 + 2 * memory_rounds)
    overall_done = config_done + memory_done

    summary_exists = any(
        (seed_dir / "config_evolution").glob("*/evolution_summary.json")
    )
    if not summary_exists:
        rounds = list(re.finditer(r"Evolution Round (\d+)", config_log))
        current_round = int(rounds[-1].group(1)) if rounds else 0
        round_text = config_log[rounds[-1].start():] if rounds else config_log
        progress = re.findall(r"\[(\d+)/1986\]\s+primary=([0-9.]+)", round_text)
        current_done = int(progress[-1][0]) if progress else 0
        primary = progress[-1][1] if progress else None
        phase = f"配置进化 R{current_round} 评测"
        if primary is not None:
            phase += f" primary={primary}"
        phase_detail = f"{current_done}/{QA_COUNT}"
        phase_percent = 100.0 * current_done / QA_COUNT
    elif not sg_values:
        phase = "冻结配置 fresh baseline 准备"
        phase_detail = f"0/{QA_COUNT}"
        phase_percent = 0.0
    else:
        latest = re.findall(
            r"EvolveMem2 R(\d+) ([^:\n]+):.*?completed=(\d+)/1986",
            main_log,
        )
        if latest:
            round_id, label, current = latest[-1]
            current_done = int(current)
            phase = f"SG R{round_id} {label.strip()}"
            phase_detail = f"{current_done}/{QA_COUNT}"
            phase_percent = 100.0 * current_done / QA_COUNT
        else:
            phase = "SG 定位/抽取准备"
            phase_detail = "等待评测"
            phase_percent = 0.0

    overall_percent = 100.0 * min(total_units, overall_done) / total_units
    return overall_percent, phase, phase_percent, phase_detail


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--memory-rounds", type=int, default=3)
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()

    while True:
        overall, phase, phase_percent, detail = snapshot(
            args.output_dir.expanduser().resolve(), args.seed, args.memory_rounds
        )
        # Clear and redraw every polling interval so terminal users get a
        # visible refresh even when the evaluator has not emitted a new
        # per-query progress marker yet.
        print("\033[2J\033[H", end="")
        print(
            f"总进度 [{bar(overall)}] {overall:5.1f}% | "
            f"{phase} {detail}",
            flush=True,
        )
        if overall >= 100.0:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
