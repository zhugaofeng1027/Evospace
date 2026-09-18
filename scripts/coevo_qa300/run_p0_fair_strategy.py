#!/usr/bin/env python3
"""Preregistered P0-A fair strategy comparison for QA300.

This wrapper deliberately leaves the historical seven-round runner untouched.
It supplies the same frozen QA300 start to each arm, records a per-seed freeze
manifest before any provider call, and invokes the runner's existing arm
functions with one shared proposal/evaluation contract.  The replay arm is
kept explicitly diagnostic: it replays the accepted theta snapshots from the
same-seed theta-only arm and is never used for the causal comparison.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "coevo_qa300")]

import run_qa300_seven_round as native

SUBSET = ROOT / "refine-logs" / "subset_ablation_20260910_v3"
M0 = ROOT / "refine-logs" / "repair_strategy_step0_v2_20260907" / "inputs" / "M0.json"
BASE = ROOT / "experiments" / "p0_p1_completion_20260915" / "fair_strategy"
PREREG = ROOT / "experiments" / "p0_p1_completion_20260915" / "PREREGISTRATION.md"
SEEDS = (20260910, 20260911, 20260912)
ARMS = ("evolvemem", "adaptive", "alternating", "alternating_replay")

R0_SOURCES = {
    20260910: ROOT / "experiments/coevo_qa300/quick_r0_minimal_20260912/rounds/r0/eval.jsonl",
    20260911: ROOT / "experiments/coevo_qa300/quick_r0_minimal_20260912_seed_20260911/rounds/r0/eval.jsonl",
    # This seed was already generated as a fresh R0 for the frozen v2 rollout.
    # It is reused as a frozen prerequisite, never silently regenerated.
    20260912: ROOT / "experiments/coevo_qa300/experience_agent_rollout_v2_seed_20260912/rounds/r0/eval.jsonl",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path):
    return json.loads(path.read_text())


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def source_files(seed: int) -> list[Path]:
    return [
        PREREG,
        M0,
        SUBSET / "locomo_qa.json",
        SUBSET / "locomo_sessions.json",
        R0_SOURCES[seed],
        Path(__file__).resolve(),
        Path(native.__file__).resolve(),
        ROOT / "scripts/coevo_qa300/run_quick_a1_a3.py",
        ROOT / "scripts/coevo_qa300/run_staged_a1r2_m.py",
    ]


def prepare(seed: int) -> Path:
    missing = [str(p) for p in source_files(seed) if not p.exists()]
    if missing:
        raise FileNotFoundError("missing frozen input(s): " + ", ".join(missing))
    r0 = rows(R0_SOURCES[seed])
    if len(r0) != 300:
        raise RuntimeError(f"seed {seed} R0 has {len(r0)} rows, expected 300")
    out = BASE / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "p0_a_fair_strategy",
        "seed": seed,
        "model": "qwen3.6-flash",
        "temperature": 0.0,
        "rounds": 8,
        "arms": list(ARMS),
        "r0_source": str(R0_SOURCES[seed].relative_to(ROOT)),
        "r0_f1_percent": 100.0 * statistics.fmean(float(x.get("f1", 0.0)) for x in r0),
        "provider_calls_before_prepare": 0,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "files": {str(p.relative_to(ROOT)): sha256(p) for p in source_files(seed)},
        "replay_claim_boundary": "diagnostic replay, not causal online evidence",
    }
    write_json(out / "freeze_manifest.json", manifest)
    write_json(out / "status.json", {"status": "prepared", "provider_calls": 0, "seed": seed})
    return out


def verify(seed: int) -> Path:
    out = BASE / f"seed_{seed}"
    manifest = load(out / "freeze_manifest.json")
    for rel, expected in manifest["files"].items():
        actual = sha256(ROOT / rel)
        if actual != expected:
            raise RuntimeError(f"freeze mismatch for seed {seed}: {rel}")
    return out


def run_seed(seed: int, arms: list[str]) -> None:
    out = verify(seed)
    qa = load(SUBSET / "locomo_qa.json")
    sessions = load(SUBSET / "locomo_sessions.json")
    m0 = load(M0)
    shared = rows(R0_SOURCES[seed])
    from sentence_transformers import SentenceTransformer
    import run_frozen_memory_mechanism_ablation as base
    embed = SentenceTransformer(str(base.EMBED), device="cpu")
    write_json(out / "status.json", {"status": "running", "seed": seed, "arms": arms, "started_at": time.time()})
    for arm in arms:
        arm_dir = out / arm
        if (arm_dir / "completed.json").exists():
            continue
        if arm == "evolvemem":
            native.run_arm(seed, "evolvemem", shared, qa, sessions, m0, embed, BASE)
        elif arm == "adaptive":
            native.run_arm(seed, "adaptive", shared, qa, sessions, m0, embed, BASE)
        elif arm == "alternating":
            native.run_alternating(seed, shared, qa, sessions, m0, embed, BASE, replay=False)
        elif arm == "alternating_replay":
            if not (out / "evolvemem" / "completed.json").exists():
                native.run_arm(seed, "evolvemem", shared, qa, sessions, m0, embed, BASE)
            native.run_alternating(seed, shared, qa, sessions, m0, embed, BASE, replay=True)
        else:
            raise ValueError(arm)
    write_json(out / "status.json", {"status": "completed", "seed": seed, "arms": arms, "finished_at": time.time()})


def trajectory(seed: int, arm: str) -> list[dict]:
    p = BASE / f"seed_{seed}" / arm / "completed.json"
    if p.exists():
        return load(p).get("trajectory", [])
    # During a long run, expose completed round summaries without treating the
    # arm as completed.  This is only for monitoring; the final report still
    # requires completed.json for a confirmatory record.
    round_dir = BASE / f"seed_{seed}" / arm / "rounds"
    values = []
    for summary in sorted(round_dir.glob("r*/summary.json"), key=lambda x: int(x.parent.name[1:])):
        values.append(load(summary))
    return values


def report() -> dict:
    records = {}
    for seed in SEEDS:
        records[str(seed)] = {}
        for arm in ARMS:
            tr = trajectory(seed, arm)
            if tr:
                values = [100.0 * float(x.get("f1", 0.0)) for x in tr]
                records[str(seed)][arm] = {
                    "f1_percent": values,
                    "r7_f1_percent": values[-1],
                    "auc_percent_rounds": statistics.fmean(values),
                    "accepted_transitions": sum(bool(x.get("guard", {}).get("decision") not in {"revert"}) for x in tr[1:]),
                }
    completed = all(
        all((BASE / f"seed_{s}" / arm / "completed.json").exists() for arm in ("evolvemem", "adaptive", "alternating"))
        for s in SEEDS
    )
    result = {
        "status": "completed" if completed else "incomplete",
        "experiment": "p0_a_fair_strategy",
        "causal_arms": ["evolvemem", "adaptive", "alternating"],
        "diagnostic_arms": ["alternating_replay"],
        "seeds": list(SEEDS),
        "records": records,
        "claim_boundary": "No fixed-order claim; alternating_replay is diagnostic only.",
    }
    write_json(BASE / "REPORT.json", result)
    lines = ["# P0-A fair strategy comparison", "", f"Status: **{result['status']}**", "", "| Seed | Arm | R0 | R7 | AUC (R0-R7) |", "|---:|---|---:|---:|---:|"]
    for seed in SEEDS:
        for arm, rec in records[str(seed)].items():
            lines.append(f"| {seed} | {arm} | {rec['f1_percent'][0]:.2f}% | {rec['r7_f1_percent']:.2f}% | {rec['auc_percent_rounds']:.2f}% |")
    lines += ["", "The forward alternating arm is the only alternating arm used for causal comparison; semantic-first replay is a diagnostic replay."]
    (BASE / "REPORT.md").write_text("\n".join(lines) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "run", "report"])
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--arms", default=",".join(ARMS))
    args = parser.parse_args()
    seeds = args.seed or list(SEEDS)
    if args.command == "prepare":
        for seed in seeds:
            prepare(seed)
        print(json.dumps({"status": "prepared", "provider_calls": 0, "seeds": seeds}, indent=2))
    elif args.command == "run":
        arms = [x.strip() for x in args.arms.split(",") if x.strip()]
        for seed in seeds:
            run_seed(seed, arms)
    else:
        print(json.dumps(report(), indent=2))


if __name__ == "__main__":
    main()
