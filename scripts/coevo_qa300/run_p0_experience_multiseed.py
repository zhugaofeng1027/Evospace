#!/usr/bin/env python3
"""P0-B: empty experience versus prequential online experience.

The historical single-seed runner contains the actual action/evaluation
implementation.  This driver only parameterizes its frozen R0 and output
root, so every replicate uses exactly the same contract and gets an explicit
hash manifest before launch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "coevo_qa300")]
import run_experience_setting_arms as native

BASE = ROOT / "experiments" / "p0_p1_completion_20260915" / "experience_setting"
PREREG = ROOT / "experiments" / "p0_p1_completion_20260915" / "PREREGISTRATION.md"
SUBSET = ROOT / "refine-logs" / "subset_ablation_20260910_v3"
M0 = ROOT / "refine-logs" / "repair_strategy_step0_v2_20260907" / "inputs" / "M0.json"
SEEDS = (20260910, 20260911, 20260912)
R0_SOURCES = {
    20260910: ROOT / "experiments/coevo_qa300/quick_r0_minimal_20260912/rounds/r0/eval.jsonl",
    20260911: ROOT / "experiments/coevo_qa300/quick_r0_minimal_20260912_seed_20260911/rounds/r0/eval.jsonl",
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
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def required(seed: int) -> list[Path]:
    return [
        PREREG, M0, SUBSET / "locomo_qa.json", SUBSET / "locomo_sessions.json",
        R0_SOURCES[seed], Path(__file__).resolve(), Path(native.__file__).resolve(),
        ROOT / "scripts/coevo_qa300/run_quick_a1_a3.py",
        ROOT / "scripts/coevo_qa300/run_staged_a1r2_m.py",
    ]


def configure(seed: int) -> Path:
    paths = required(seed)
    missing = [str(x) for x in paths if not x.exists()]
    if missing:
        raise FileNotFoundError("missing frozen input(s): " + ", ".join(missing))
    r0 = rows(R0_SOURCES[seed])
    if len(r0) != 300:
        raise RuntimeError(f"R0 for {seed} has {len(r0)} rows")
    out = BASE / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "p0_b_experience_setting_multiseed",
        "seed": seed, "model": "qwen3.6-flash", "temperature": 0.0,
        "arms": {"E0": "experience permanently empty", "E1": "empty then online update"},
        "r0_source": str(R0_SOURCES[seed].relative_to(ROOT)),
        "r0_f1_percent": 100 * statistics.fmean(float(x.get("f1", 0.0)) for x in r0),
        "provider_calls_before_prepare": 0,
        "files": {str(x.relative_to(ROOT)): sha256(x) for x in paths},
    }
    save(out / "freeze_manifest.json", manifest)
    save(out / "status.json", {"status": "prepared", "provider_calls": 0, "seed": seed})
    # The native runner verifies one manifest per arm.  Create those manifests
    # from the same frozen inputs before returning; this helper is provider-free.
    native.RUN_ROOT = out
    native.PREREG = PREREG
    native.R0_PATH = R0_SOURCES[seed]
    native.SEED = seed
    native.prepare()
    return out


def verify(seed: int) -> Path:
    out = BASE / f"seed_{seed}"
    manifest = load(out / "freeze_manifest.json")
    for rel, expected in manifest["files"].items():
        if sha256(ROOT / rel) != expected:
            raise RuntimeError(f"freeze mismatch {seed}: {rel}")
    return out


def run_seed(seed: int, arms: list[str]) -> None:
    out = verify(seed)
    # The native module reads these globals only at run/manifest boundaries.
    native.RUN_ROOT = out
    native.PREREG = PREREG
    native.R0_PATH = R0_SOURCES[seed]
    native.SEED = seed
    for arm in arms:
        if arm not in {"E0", "E1"}:
            raise ValueError(arm)
        if (out / arm / "REPORT.json").exists():
            continue
        native.run_arm(arm)
    save(out / "status.json", {"status": "completed", "seed": seed, "arms": arms, "finished_at": time.time()})


def report() -> dict:
    records = {}
    for seed in SEEDS:
        records[str(seed)] = {}
        for arm in ("E0", "E1"):
            p = BASE / f"seed_{seed}" / arm / "REPORT.json"
            if p.exists():
                value = load(p)
                records[str(seed)][arm] = {
                    "r0_f1_percent": 100 * value["r0_f1"],
                    "r7_f1_percent": 100 * value["r7_f1"],
                    "gain_pp": value["gain_pp"],
                    "trajectory": [100 * x["f1"] for x in value.get("trajectory", [])],
                }
    complete = all(set(records[str(s)]) == {"E0", "E1"} for s in SEEDS)
    deltas = [records[str(s)]["E1"]["r7_f1_percent"] - records[str(s)]["E0"]["r7_f1_percent"] for s in SEEDS if set(records[str(s)]) == {"E0", "E1"}]
    result = {"status": "completed" if complete else "incomplete", "experiment": "p0_b_experience_setting_multiseed", "records": records,
              "paired_endpoint_deltas_pp": deltas,
              "claim_boundary": "Positive causal experience benefit requires preregistered paired interval; single-seed/process differences are descriptive."}
    save(BASE / "REPORT.json", result)
    lines = ["# P0-B empty versus online experience", "", f"Status: **{result['status']}**", "", "| Seed | E0 R7 | E1 R7 | E1-E0 (pp) |", "|---:|---:|---:|---:|"]
    for seed in SEEDS:
        if set(records[str(seed)]) == {"E0", "E1"}:
            d = records[str(seed)]["E1"]["r7_f1_percent"] - records[str(seed)]["E0"]["r7_f1_percent"]
            lines.append(f"| {seed} | {records[str(seed)]['E0']['r7_f1_percent']:.2f}% | {records[str(seed)]['E1']['r7_f1_percent']:.2f}% | {d:+.2f} |")
    (BASE / "REPORT.md").write_text("\n".join(lines) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "run", "report"])
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--arms", default="E0,E1")
    args = parser.parse_args()
    seeds = args.seed or list(SEEDS)
    if args.command == "prepare":
        for seed in seeds:
            configure(seed)
        print(json.dumps({"status": "prepared", "provider_calls": 0, "seeds": seeds}, indent=2))
    elif args.command == "run":
        arms = [x.strip() for x in args.arms.split(",") if x.strip()]
        for seed in seeds:
            run_seed(seed, arms)
    else:
        print(json.dumps(report(), indent=2))


if __name__ == "__main__":
    main()
