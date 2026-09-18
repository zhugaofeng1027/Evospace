#!/usr/bin/env python3
"""Run the remaining P0 completion jobs serially.

This is deliberately a P0-only queue.  It waits for the two already-running
P0 jobs, resumes the two stopped seed-20260911 fair arms, then fills the
missing fair-strategy and experience arms one seed at a time.  It never
touches the neighbouring P1 directories.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
EXP = ROOT / "experiments/p0_p1_completion_20260915"
LOG = EXP / "p0_queue.log"


def say(message: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def exists(path: Path) -> bool:
    return path.exists()


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def wait_files(paths: list[Path], label: str, timeout: float = 8 * 3600) -> bool:
    start = time.time()
    last = 0.0
    while time.time() - start < timeout:
        missing = [str(p) for p in paths if not p.exists()]
        if not missing:
            say(f"{label}: completion files present")
            return True
        if time.time() - last > 60:
            say(f"{label}: waiting for {len(missing)} completion file(s)")
            last = time.time()
        time.sleep(10)
    say(f"{label}: TIMEOUT; still missing {missing[:5]}")
    return False


def wait_transfer_complete(timeout: float = 8 * 3600) -> bool:
    report = EXP / "transfer/REPORT.json"
    start = time.time()
    last = 0.0
    while time.time() - start < timeout:
        try:
            value = json.loads(report.read_text())
        except Exception:
            value = {}
        if value.get("status") == "completed":
            say("P0-C transfer: REPORT.json is completed")
            return True
        if time.time() - last > 60:
            say(f"P0-C transfer: waiting (status={value.get('status', 'not-written')})")
            last = time.time()
        time.sleep(10)
    say("P0-C transfer: TIMEOUT")
    return False


def run_command(args: list[str], label: str, timeout: float = 12 * 3600) -> int:
    log = EXP / f"{label}.log"
    say("starting " + " ".join(args))
    with log.open("a") as stream:
        stream.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        stream.flush()
        try:
            proc = subprocess.Popen(args, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            say(f"{label}: timeout; terminating pid {proc.pid}")
            proc.terminate()
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            rc = 124
    say(f"{label}: exit={rc}")
    return rc


def resume_stopped(pid: int, completion: Path, label: str, timeout: float = 8 * 3600) -> bool:
    if completion.exists():
        say(f"{label}: already complete")
        return True
    if pid_alive(pid):
        say(f"{label}: sending SIGCONT to stopped pid {pid}")
        os.kill(pid, signal.SIGCONT)
    else:
        say(f"{label}: stopped pid {pid} is gone; will use recovery command")
        return False
    return wait_files([completion], label, timeout)


def recover_adaptive_seed11() -> bool:
    """Use the native continuation helper if the stopped process vanished."""
    completion = EXP / "fair_strategy/seed_20260911/adaptive/completed.json"
    if completion.exists():
        return True
    code = (
        "import sys; "
        "sys.path.insert(0, 'scripts/coevo_qa300'); "
        "import run_qa300_seven_round as n; "
        "n.OUT = __import__('pathlib').Path('experiments/p0_p1_completion_20260915/fair_strategy'); "
        "qa=n.load(n.SUBSET/'locomo_qa.json'); sessions=n.load(n.SUBSET/'locomo_sessions.json'); "
        "m0=n.load(n.M0_PATH); "
        "from sentence_transformers import SentenceTransformer; "
        "import run_frozen_memory_mechanism_ablation as b; "
        "e=SentenceTransformer(str(b.EMBED), device='cpu'); "
        "n.resume_adaptive_r3(20260911,qa,sessions,m0,e,n.OUT)"
    )
    rc = run_command([str(ROOT / ".venv/bin/python"), "-c", code], "p0_recover_seed11_adaptive")
    return rc == 0 and completion.exists()


def main() -> None:
    say("P0-only queue started; P1 is intentionally excluded")

    # Existing provider jobs.  The queue never assumes a stale status.json is
    # completion evidence; it waits for completed.json instead.
    wait_files([EXP / "experience_setting/seed_20260911/E1/completed.json"],
               "P0-B seed11 E1")
    wait_transfer_complete()

    # The two seed-20260911 fair processes were stopped interactively.  Resume
    # them in sequence so they do not recreate the swap pressure.
    adaptive_done = resume_stopped(
        85447, EXP / "fair_strategy/seed_20260911/adaptive/completed.json",
        "fair seed11 adaptive")
    if not adaptive_done:
        recover_adaptive_seed11()
    resume_stopped(
        86593, EXP / "fair_strategy/seed_20260911/alternating/completed.json",
        "fair seed11 alternating")
    if not (EXP / "fair_strategy/seed_20260911/alternating/completed.json").exists():
        run_command([
            str(ROOT / ".venv/bin/python"), "scripts/run_p0_fair_strategy_safe.py", "run",
            "--seed", "20260911", "--arms", "alternating",
        ], "p0_recover_seed11_alternating")

    # Fill the two previously interrupted fair-strategy seeds.  Include the
    # replay arm for the diagnostic comparison; report_p0_completion only
    # treats the three causal arms as completion-critical.
    for seed in (20260910, 20260912):
        run_command([
            str(ROOT / ".venv/bin/python"), "scripts/run_p0_fair_strategy_safe.py", "run",
            "--seed", str(seed),
            "--arms", "evolvemem,adaptive,alternating,alternating_replay",
        ], f"p0_fair_seed_{seed}")

    # Fill the two missing experience seeds serially.
    for seed in (20260910, 20260912):
        run_command([
            str(ROOT / ".venv/bin/python"), "scripts/coevo_qa300/run_p0_experience_multiseed.py", "run",
            "--seed", str(seed), "--arms", "E0,E1",
        ], f"p0_experience_seed_{seed}")

    run_command([
        str(ROOT / ".venv/bin/python"), "scripts/report_p0_completion.py", "all"
    ], "p0_final_report")
    say("P0-only queue finished")


if __name__ == "__main__":
    main()
