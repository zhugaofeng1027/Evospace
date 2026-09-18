#!/usr/bin/env python3
"""Launch SG R6-R7 only if R5 still passes the registered stop rule."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def append(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(message + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner-pid", type=int, required=True)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    run_log = args.experiment_dir / "run.log"
    supervisor_log = args.experiment_dir / "control/extend_to_r7_supervisor.log"
    decision_path = (
        args.experiment_dir
        / f"seed_{args.seed}"
        / "memory_evolution/round_5_decision.json"
    )
    append(
        supervisor_log,
        f"watching runner_pid={args.runner_pid} started_at="
        f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')}",
    )

    while process_exists(args.runner_pid):
        time.sleep(1.0)

    if not decision_path.exists():
        message = "R5 decision missing after R4-R5 runner exited; R6-R7 not launched"
        append(supervisor_log, message)
        append(run_log, message)
        return

    decision = json.loads(decision_path.read_text())
    net = (decision.get("candidate_minus_shadow") or {}).get("mean_delta_f1")
    ci = (decision.get("candidate_minus_shadow") or {}).get(
        "conversation_block_bootstrap_95_ci"
    )
    should_extend = bool(
        decision.get("sg_active_next_round")
        and net is not None
        and float(net) >= 0.01
        and ci
        and not (float(ci[0]) <= 0.0 <= float(ci[1]))
    )
    if not should_extend:
        message = (
            f"SG stopped after R5: net={net} ci={ci} "
            f"active_next_round={decision.get('sg_active_next_round')}"
        )
        append(supervisor_log, message)
        append(run_log, message)
        return

    command = (
        "cd /Users/zhugaofeng/project/EvolveMemory-cluster && "
        "/opt/homebrew/bin/python3 -u scripts/continue_evolvemem2_sg.py "
        f"--seed {args.seed} --max-memory-rounds 7 --concurrency 256 "
        "--locator-concurrency 64 --extraction-concurrency 64 "
        "--extraction-batch-size 8 2>&1 | tee -a "
        "exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/run.log"
    )
    subprocess.run(
        ["screen", "-dmS", "evolvemem2_sg_extend_r7", "/bin/zsh", "-c", command],
        check=True,
    )
    message = f"R5 passed (net={float(net):+.6f}, ci={ci}); launched SG R6-R7"
    append(supervisor_log, message)
    append(run_log, message)


if __name__ == "__main__":
    main()
