#!/usr/bin/env python3
"""Fresh A0 + one-round A2 reproduction gate for the QA300 co-evolution study."""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import statistics
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
OUT = ROOT / "experiments/coevo_qa300/preflight_fixed_theta_20260912"
SOURCE = ROOT / "exp/locomo/qwen3.6-flash/table4_qa300_20260910"
SUBSET = ROOT / "refine-logs/subset_ablation_20260910_v3"
PUBLIC_START = ROOT / "refine-logs/repair_strategy_step0_v2_20260907/public_start.json"
M0_PATH = ROOT / "refine-logs/repair_strategy_step0_v2_20260907/inputs/M0.json"
EVOLVED_MANIFEST = ROOT / (
    "exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/"
    "seed_20260903/memory_evolution/manifest.json"
)
SEEDS = (20260910, 20260911)
EXPECTED = {
    20260910: {"A0": 0.6049, "A2": 0.6440},
    20260911: {"A0": 0.5954, "A2": 0.6363},
}
TOLERANCE = 0.001
MODEL = "qwen3.6-flash"
RUN_DATE = "2026-09-12"


def load(path: Path):
    return json.loads(path.read_text())


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def object_sha256(value) -> str:
    data = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(data).hexdigest()


def source_files() -> list[Path]:
    files = {
        ROOT / "experiments/coevo_qa300/PREFLIGHT_PREREGISTRATION.md",
        ROOT / "experiments/coevo_qa300/configs/A0_fixed_theta_preflight.yaml",
        ROOT / "experiments/coevo_qa300/configs/A2_fixed_theta_preflight.yaml",
        Path(__file__).resolve(),
        ROOT / "pyproject.toml",
        ROOT / "requirements.txt",
        ROOT / "uv.lock",
        PUBLIC_START,
        M0_PATH,
        EVOLVED_MANIFEST,
        SUBSET / "locomo_qa.json",
        SUBSET / "locomo_sessions.json",
    }
    for path in (ROOT / "evolvemem").rglob("*.py"):
        files.add(path)
    for path in (ROOT / "scripts/table4_qa300").rglob("*.py"):
        files.add(path)
    for rel in (
        "scripts/run_table4_qa300.py",
        "scripts/run_frozen_memory_mechanism_ablation.py",
        "scripts/frozen_intent_plan.py",
        "scripts/subset_ablation/runner.py",
        "scripts/cookbook_membench/api.py",
        "scripts/repair_scheduler_live_api.py",
        "run_benchmark.py",
    ):
        files.add(ROOT / rel)
    for seed in SEEDS:
        for path in (SOURCE / f"seed_{seed}/eval_planning").glob("*/plan.json"):
            files.add(path)
        for path in (SOURCE / f"seed_{seed}/fixed_sg/repair").rglob("*"):
            if path.is_file():
                files.add(path)
    return sorted(files)


def prepare() -> dict:
    public = load(PUBLIC_START)
    evolved = load(EVOLVED_MANIFEST)
    assert public["frozen_config"] == evolved["frozen_config"]
    assert evolved["configuration_phase_best_round"] == 7
    m0 = load(M0_PATH)
    qa = load(SUBSET / "locomo_qa.json")
    assert len(m0) == 5149
    assert len(qa) == 300 and len({q["meta"]["qid"] for q in qa}) == 300
    files = source_files()
    manifest = {
        "version": "coevo_qa300_fixed_theta_preflight_v1",
        "created": RUN_DATE,
        "scope": "acceptance_check_7.2_only",
        "seeds": list(SEEDS),
        "model": MODEL,
        "temperature": 0,
        "expected": EXPECTED,
        "tolerance_absolute_f1": TOLERANCE,
        "M0_count": len(m0),
        "M0_sha256_bytes": sha256(M0_PATH),
        "qa_count": len(qa),
        "qa_sha256_bytes": sha256(SUBSET / "locomo_qa.json"),
        "theta_sha256_canonical": object_sha256(public["frozen_config"]),
        "theta_provenance": {
            "source_seed": evolved["seed"],
            "configuration_phase_best_round": evolved[
                "configuration_phase_best_round"
            ],
            "configuration_phase_best_f1": evolved[
                "configuration_phase_best_f1"
            ],
            "classification": "evolved strong endpoint; not minimal BM25 theta0",
        },
        "files": {
            str(path.relative_to(ROOT)): sha256(path) for path in files
        },
    }
    save(OUT / "freeze_manifest.json", manifest)
    return manifest


def verify_manifest(manifest: dict) -> None:
    for rel, expected in manifest["files"].items():
        path = ROOT / rel
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"freeze mismatch: {rel}: {expected} != {actual}")


def block_bootstrap(a0: list[dict], a2: list[dict], qa: list[dict], seed: int):
    before = {row["qid"]: float(row["f1"]) for row in a0}
    after = {row["qid"]: float(row["f1"]) for row in a2}
    assert set(before) == set(after)
    sample_of = {q["meta"]["qid"]: q["_sample_id"] for q in qa}
    blocks = sorted(set(sample_of.values()))
    sums = np.asarray(
        [sum(after[q] - before[q] for q in before if sample_of[q] == b) for b in blocks]
    )
    counts = np.asarray(
        [sum(sample_of[q] == b for q in before) for b in blocks]
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(blocks), size=(20_000, len(blocks)))
    draws = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return {
        "method": "paired conversation-block bootstrap",
        "draws": 20_000,
        "blocks": len(blocks),
        "seed": seed,
        "mean_delta": statistics.fmean(after[q] - before[q] for q in before),
        "nominal_95_ci": np.quantile(draws, [0.025, 0.975]).tolist(),
        "four_comparison_corrected_ci": np.quantile(
            draws, [0.05 / 8, 1 - 0.05 / 8]
        ).tolist(),
        "sampled_block_indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
    }


def category_scores(rows: list[dict]) -> dict:
    return {
        str(cat): {
            "n": sum(int(row["category"]) == cat for row in rows),
            "f1": statistics.fmean(
                float(row["f1"]) for row in rows if int(row["category"]) == cat
            ),
        }
        for cat in sorted({int(row["category"]) for row in rows})
    }


def run_seed(seed: int, manifest: dict) -> dict:
    import run_frozen_memory_mechanism_ablation as memory_module
    from frozen_intent_plan import FrozenIntentEngine
    from sentence_transformers import SentenceTransformer
    from subset_ablation.runner import scope_new
    from table4_qa300.components import summarize_usage
    from table4_qa300.evaluate import evaluate
    from run_table4_qa300 import Context, jr, write_rows

    qa = load(SUBSET / "locomo_qa.json")
    sessions = load(SUBSET / "locomo_sessions.json")
    m0 = load(M0_PATH)
    theta = load(PUBLIC_START)["frozen_config"]
    source_seed = SOURCE / f"seed_{seed}"
    seed_out = OUT / f"seed_{seed}"
    seed_out.mkdir(parents=True, exist_ok=True)

    FrozenIntentEngine.plans = {}
    for path in sorted((source_seed / "eval_planning").glob("*/plan.json")):
        plan = load(path)
        FrozenIntentEngine.plans[plan["binding"]["qid"]] = plan
    if len(FrozenIntentEngine.plans) != 300:
        raise RuntimeError(f"expected 300 frozen plans, got {len(FrozenIntentEngine.plans)}")
    FrozenIntentEngine.plan_seed = seed
    FrozenIntentEngine.plan_config = theta

    embed = SentenceTransformer(str(memory_module.EMBED), device="cpu")
    ctx = Context()
    ctx.out = seed_out / "runtime"
    ctx.out.mkdir(parents=True, exist_ok=True)
    ctx.root_out = OUT
    ctx.m = memory_module
    ctx.seed = seed
    ctx.cfg = theta
    ctx.cfg_id = memory_module.shared.config_key(theta)
    ctx.m0 = m0
    ctx.sessions = sessions
    ctx.embed = embed
    ctx.qa = qa
    ctx.repair_cap = 150
    ctx.serialize = memory_module.shared.serialize_result
    ctx.jr = jr
    ctx.write_rows = write_rows
    memory_module.SEED = seed
    ctx.base_url = memory_module.key_config("identity", temperature=0.0)["base_url"]
    ctx.qid_directory = {
        sample: [q["meta"]["qid"] for q in qa if q["_sample_id"] == sample]
        for sample in {q["_sample_id"] for q in qa}
    }

    print(f"seed={seed} A0 fresh QA300", flush=True)
    a0 = evaluate(ctx, "A0", m0, qa, baseline=None)

    source_repair = load(source_seed / "fixed_sg/repair/completed.json")
    repaired = copy.deepcopy(source_repair)
    repaired["new"] = scope_new(repaired["new"])
    if repaired.get("attempts") != 150:
        raise RuntimeError("frozen A2 repair does not bind logical cap 150")
    print(
        f"seed={seed} A2 inherited-input evaluation; new_memories={len(repaired['new'])}",
        flush=True,
    )
    a2 = evaluate(ctx, "A2", m0 + repaired["new"], qa, baseline=a0)

    round_dir = seed_out / "rounds/r0"
    write_jsonl(round_dir / "eval.jsonl", a0)
    write_jsonl(round_dir / "eval_after_M.jsonl", a2)
    write_jsonl(round_dir / "repairs.jsonl", repaired["new"])
    save(round_dir / "theta.json", theta)
    (round_dir / "memory_snapshot_hash.txt").write_text(
        "M0_bytes " + sha256(M0_PATH) + "\n"
        "K_after_M_canonical " + object_sha256(m0 + repaired["new"]) + "\n"
    )

    completed_a0 = load(ctx.out / "A0/completed.json")
    completed_a2 = load(ctx.out / "A2/completed.json")
    f0 = {row["qid"] for row in a0 if float(row["f1"]) == 0.0}
    s0 = {row["qid"] for row in a0} - f0
    delta = {row["qid"]: float(row["f1"]) for row in a2}
    before = {row["qid"]: float(row["f1"]) for row in a0}
    scores = {
        "A0": statistics.fmean(float(row["f1"]) for row in a0),
        "A2": statistics.fmean(float(row["f1"]) for row in a2),
    }
    checks = {
        arm: {
            "expected": EXPECTED[seed][arm],
            "observed": value,
            "absolute_error": abs(value - EXPECTED[seed][arm]),
            "within_0.1pp": abs(value - EXPECTED[seed][arm]) <= TOLERANCE,
        }
        for arm, value in scores.items()
    }
    result = {
        "seed": seed,
        "run_date": RUN_DATE,
        "model": MODEL,
        "temperature": 0,
        "thinking": False,
        "M0_sha256_bytes": manifest["M0_sha256_bytes"],
        "theta_sha256_canonical": manifest["theta_sha256_canonical"],
        "scores": scores,
        "categories": {"A0": category_scores(a0), "A2": category_scores(a2)},
        "acceptance_checks": checks,
        "accepted": all(check["within_0.1pp"] for check in checks.values()),
        "inheritance": {
            "A0_fresh_queries": completed_a0["new_fresh"],
            "A0_inherited_queries": completed_a0["inherited"],
            "A2_fresh_queries": completed_a2["new_fresh"],
            "A2_inherited_queries": completed_a2["inherited"],
        },
        "cohorts": {
            "F0_n": len(f0),
            "S0_n": len(s0),
            "F0_gain": statistics.fmean(delta[q] - before[q] for q in f0),
            "S0_gain": statistics.fmean(delta[q] - before[q] for q in s0),
        },
        "repair": {
            "policy": "T1/L1/E1/I1",
            "logical_calls": repaired["attempts"],
            "new_memories": len(repaired["new"]),
            "reused_frozen_provider_outputs": True,
            "source": str(
                (source_seed / "fixed_sg/repair/completed.json").relative_to(ROOT)
            ),
        },
        "bootstrap_A2_minus_A0": block_bootstrap(a0, a2, qa, seed),
        "new_api_usage": summarize_usage(seed_out / "runtime"),
    }
    save(seed_out / "REPORT.json", result)
    return result


def write_report(results: list[dict], manifest: dict) -> None:
    accepted = all(result["accepted"] for result in results)
    summary = {
        "status": "PASS" if accepted else "FAIL",
        "scope": "acceptance_check_7.2_only",
        "results": results,
        "mean": {
            arm: statistics.fmean(result["scores"][arm] for result in results)
            for arm in ("A0", "A2")
        },
        "theta_provenance": manifest["theta_provenance"],
    }
    save(OUT / "summary.json", summary)
    rows = ["seed,arm,observed_f1,observed_percent,expected_percent,absolute_error_pp,pass"]
    for result in results:
        for arm in ("A0", "A2"):
            check = result["acceptance_checks"][arm]
            rows.append(
                f"{result['seed']},{arm},{check['observed']:.12f},"
                f"{100*check['observed']:.6f},{100*check['expected']:.2f},"
                f"{100*check['absolute_error']:.6f},{str(check['within_0.1pp']).lower()}"
            )
    (OUT / "summary.csv").write_text("\n".join(rows) + "\n")
    lines = [
        "# QA300 fixed-theta preflight reproduction",
        "",
        f"Overall acceptance: **{'PASS' if accepted else 'FAIL'}**. Tolerance is ±0.1pp per score.",
        "",
        "This run implements only §7.2; no co-evolution arms or minimal-theta run were launched.",
        "",
        "## Fixed-theta provenance",
        "",
        "The ablation's fixed theta is the seed-20260903 EvolveMem configuration-phase best endpoint at round 7 "
        f"(recorded full-set F1 {100*manifest['theta_provenance']['configuration_phase_best_f1']:.4f}%). "
        "It is not the paper's minimal BM25-only theta0.",
        "",
        "## Reproduction gate",
        "",
        "| Seed | Arm | Observed F1 | Frozen target | Error | Gate | Fresh / inherited QA |",
        "|---:|---|---:|---:|---:|---|---:|",
    ]
    for result in results:
        for arm in ("A0", "A2"):
            check = result["acceptance_checks"][arm]
            fresh = result["inheritance"][f"{arm}_fresh_queries"]
            inherited = result["inheritance"][f"{arm}_inherited_queries"]
            lines.append(
                f"| {result['seed']} | {arm} | {100*check['observed']:.3f} | "
                f"{100*check['expected']:.2f} | {100*check['absolute_error']:.3f}pp | "
                f"{'PASS' if check['within_0.1pp'] else 'FAIL'} | {fresh} / {inherited} |"
            )
    lines += [
        "",
        "## Protocol audit",
        "",
        f"- M0 byte SHA-256: `{manifest['M0_sha256_bytes']}` (5,149 memories).",
        f"- Theta canonical SHA-256: `{manifest['theta_sha256_canonical']}`.",
        f"- Answer model/date: `{MODEL}`, temperature 0, thinking disabled; {RUN_DATE}.",
        "- A2 reuses the audited T1/L1/E1/I1 repair responses and charges 150 logical repair calls per seed. "
        "Only QA inputs changed by the repaired memory are answered fresh.",
        "- Corrected confidence intervals and detailed call/token ledgers are in each seed's `REPORT.json`.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")


def run() -> None:
    manifest_path = OUT / "freeze_manifest.json"
    manifest = load(manifest_path) if manifest_path.exists() else prepare()
    verify_manifest(manifest)
    OUT.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        results = []
        for seed in SEEDS:
            report = OUT / f"seed_{seed}/REPORT.json"
            results.append(load(report) if report.exists() else run_seed(seed, manifest))
        write_report(results, manifest)
        save(OUT / "completed.json", {"status": "completed", "time": time.time()})


def package() -> dict:
    if not (OUT / "completed.json").exists():
        raise RuntimeError("cannot package an incomplete preflight")
    manifest = load(OUT / "freeze_manifest.json")
    files = {ROOT / rel for rel in manifest["files"]}
    files.update(path for path in OUT.rglob("*") if path.is_file())
    files.discard(OUT / "bundle_verification.json")
    records = {str(path.relative_to(ROOT)): sha256(path) for path in sorted(files)}
    destination = ROOT / "artifacts/experiment_bundles/coevo_qa300_fixed_theta_preflight_20260912_ALL_DATA.tar.xz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destination, "w:xz", preset=6) as archive:
        for path in sorted(files):
            archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
        payload = json.dumps(records, sort_keys=True, indent=2).encode()
        info = tarfile.TarInfo("FILE_MANIFEST.json")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    with tarfile.open(destination, "r:xz") as archive:
        for rel, expected in records.items():
            member = archive.extractfile(rel)
            if member is None or hashlib.sha256(member.read()).hexdigest() != expected:
                raise RuntimeError(f"bundle verification failed: {rel}")
    result = {
        "archive": str(destination),
        "bytes": destination.stat().st_size,
        "sha256": sha256(destination),
        "verified_files": len(records),
        "lossless": True,
        "credentials_included": False,
        "within_100MB": destination.stat().st_size <= 100_000_000,
    }
    save(OUT / "bundle_verification.json", result)
    if not result["within_100MB"]:
        raise RuntimeError("complete lossless bundle exceeds 100 MB")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--package", action="store_true")
    args = parser.parse_args()
    if not any((args.prepare, args.live, args.package)):
        parser.error("select --prepare, --live, and/or --package")
    if args.prepare:
        manifest = prepare()
        verify_manifest(manifest)
        print("PREPARE PASS: frozen inputs/code verified; zero API", flush=True)
    if args.live:
        run()
    if args.package:
        result = package()
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
