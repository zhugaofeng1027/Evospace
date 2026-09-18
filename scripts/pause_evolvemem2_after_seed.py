#!/usr/bin/env python3
"""Pause the active EvolveMem-2.0 runner after one seed completes."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner-pid", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    args = parser.parse_args()

    status_path = (
        args.experiment_dir
        / f"seed_{args.seed}"
        / "memory_evolution"
        / "status.json"
    )
    control_dir = args.experiment_dir / "control"
    control_dir.mkdir(parents=True, exist_ok=True)
    watcher_log = control_dir / f"pause_after_seed_{args.seed}.log"

    with watcher_log.open("a") as handle:
        handle.write(
            f"watching={status_path} runner_pid={args.runner_pid} "
            f"started_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n"
        )

    while not status_path.exists():
        try:
            os.kill(args.runner_pid, 0)
        except ProcessLookupError:
            with watcher_log.open("a") as handle:
                handle.write("runner exited before the seed status appeared\n")
            return
        time.sleep(0.02)

    try:
        os.kill(args.runner_pid, signal.SIGSTOP)
    except ProcessLookupError:
        pass

    children = subprocess.run(
        ["pgrep", "-P", str(args.runner_pid)],
        capture_output=True,
        check=False,
        text=True,
    )
    for value in children.stdout.split():
        try:
            os.kill(int(value), signal.SIGSTOP)
        except ProcessLookupError:
            pass

    status = json.loads(status_path.read_text())
    message = (
        f"PAUSED_AFTER_SEED seed={args.seed} "
        f"terminal_f1={status['terminal_f1']:.6f} "
        f"at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}"
    )
    with watcher_log.open("a") as handle:
        handle.write(message + "\n")
    with (args.experiment_dir / "run.log").open("a") as handle:
        handle.write("\n" + message + "\n")


if __name__ == "__main__":
    main()
