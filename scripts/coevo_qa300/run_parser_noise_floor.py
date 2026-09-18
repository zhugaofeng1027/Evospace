#!/usr/bin/env python3
"""Two-replicate A0 noise gate after bounded JSON answer recovery."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import statistics
import sys
import tarfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
OUT = ROOT / "experiments/coevo_qa300/parser_noise_floor_20260912"
SOURCE = ROOT / "exp/locomo/qwen3.6-flash/table4_qa300_20260910"
OLD_A2 = ROOT / "exp/ablation/subset_sg_20260910_v3/locomo"
PREVIOUS = ROOT / "experiments/coevo_qa300/preflight_fixed_theta_20260912"
SUBSET = ROOT / "refine-logs/subset_ablation_20260910_v3"
PUBLIC_START = ROOT / "refine-logs/repair_strategy_step0_v2_20260907/public_start.json"
M0_PATH = ROOT / "refine-logs/repair_strategy_step0_v2_20260907/inputs/M0.json"
SEEDS = (20260910, 20260911)
EXPECTED = {20260910: 0.6049, 20260911: 0.5954}
MODEL = "qwen3.6-flash"


def load(path: Path):
    return json.loads(path.read_text())


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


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


def source_files() -> list[Path]:
    files = {
        Path(__file__).resolve(),
        ROOT / "experiments/coevo_qa300/NOISE_FLOOR_PREREGISTRATION.md",
        ROOT / "experiments/coevo_qa300/preflight_fixed_theta_20260912/RECLASSIFICATION_20260912.md",
        ROOT / "tests/test_answer_json_recovery.py",
        ROOT / "tests/test_table4_qa300.py",
        ROOT / "evolvemem/evolution.py",
        ROOT / "evolvemem/multi_retriever.py",
        ROOT / "evolvemem/benchmarks/locomo.py",
        ROOT / "evolvemem/benchmarks/base.py",
        ROOT / "evolvemem/api_cache.py",
        ROOT / "scripts/table4_qa300/evaluate.py",
        ROOT / "scripts/run_table4_qa300.py",
        ROOT / "scripts/run_frozen_memory_mechanism_ablation.py",
        ROOT / "scripts/frozen_intent_plan.py",
        ROOT / "scripts/cookbook_membench/api.py",
        ROOT / "scripts/repair_scheduler_live_api.py",
        ROOT / "run_benchmark.py",
        ROOT / "pyproject.toml",
        ROOT / "requirements.txt",
        ROOT / "uv.lock",
        PUBLIC_START,
        M0_PATH,
        SUBSET / "locomo_qa.json",
        SUBSET / "locomo_sessions.json",
        PREVIOUS / "summary.json",
        PREVIOUS / "input_equivalence_audit.json",
    }
    for seed in SEEDS:
        for path in (SOURCE / f"seed_{seed}/eval_planning").glob("*/plan.json"):
            files.add(path)
        for rel in (
            "frozen/query_results.jsonl",
            "frozen/input_witness.json",
            "frozen/completed.json",
        ):
            files.add(SOURCE / f"seed_{seed}" / rel)
        for rel in ("query_results.jsonl", "input_witness.json", "completed.json"):
            files.add(OLD_A2 / f"seed_{seed}/full/qa" / rel)
        for rel in (
            "rounds/r0/eval.jsonl",
            "rounds/r0/eval_after_M.jsonl",
            "REPORT.json",
        ):
            files.add(PREVIOUS / f"seed_{seed}" / rel)
    return sorted(files)


def prepare() -> dict:
    qa = load(SUBSET / "locomo_qa.json")
    m0 = load(M0_PATH)
    assert len(qa) == 300 and len(m0) == 5149
    files = source_files()
    manifest = {
        "version": "parser_noise_floor_v1",
        "created": "2026-09-12",
        "scope": "two fresh fixed-theta A0 request-seed replicates",
        "seeds": list(SEEDS),
        "model": MODEL,
        "temperature": 0,
        "questions": 300,
        "M0_count": 5149,
        "M0_sha256": sha256(M0_PATH),
        "acceptance": {
            "historical_input_signatures": "300/300 per seed",
            "historical_retrieval_lists": "300/300 per seed",
            "minimum_same_input_prediction_agreement": 0.85,
            "maximum_absolute_target_deviation_f1": 0.02,
            "existing_A2_minus_A0_minimum": 0.02,
            "existing_A2_minus_A0_corrected_ci_excludes_zero": True,
        },
        "files": {str(path.relative_to(ROOT)): sha256(path) for path in files},
    }
    save(OUT / "freeze_manifest.json", manifest)
    return manifest


def verify_manifest(manifest: dict) -> None:
    for rel, expected in manifest["files"].items():
        if sha256(ROOT / rel) != expected:
            raise RuntimeError("freeze mismatch: " + rel)


def run_seed(seed: int) -> list[dict]:
    import run_frozen_memory_mechanism_ablation as memory_module
    from frozen_intent_plan import FrozenIntentEngine
    from run_table4_qa300 import Context, jr, write_rows
    from sentence_transformers import SentenceTransformer
    from table4_qa300.evaluate import evaluate

    qa = load(SUBSET / "locomo_qa.json")
    sessions = load(SUBSET / "locomo_sessions.json")
    memories = load(M0_PATH)
    theta = load(PUBLIC_START)["frozen_config"]
    seed_out = OUT / f"seed_{seed}"
    source_seed = SOURCE / f"seed_{seed}"

    FrozenIntentEngine.plans = {}
    for path in sorted((source_seed / "eval_planning").glob("*/plan.json")):
        plan = load(path)
        FrozenIntentEngine.plans[plan["binding"]["qid"]] = plan
    assert len(FrozenIntentEngine.plans) == 300
    FrozenIntentEngine.plan_seed = seed
    FrozenIntentEngine.plan_config = theta

    ctx = Context()
    ctx.out = seed_out / "runtime"
    ctx.out.mkdir(parents=True, exist_ok=True)
    ctx.root_out = OUT
    ctx.m = memory_module
    ctx.seed = seed
    ctx.cfg = theta
    ctx.cfg_id = memory_module.shared.config_key(theta)
    ctx.m0 = memories
    ctx.sessions = sessions
    ctx.embed = SentenceTransformer(str(memory_module.EMBED), device="cpu")
    ctx.qa = qa
    ctx.serialize = memory_module.shared.serialize_result
    ctx.jr = jr
    ctx.write_rows = write_rows
    memory_module.SEED = seed
    ctx.base_url = memory_module.key_config("identity", temperature=0.0)["base_url"]
    print(f"seed={seed} parser-fixed fresh A0", flush=True)
    rows = evaluate(ctx, "A0", memories, qa, baseline=None)
    write_jsonl(seed_out / "eval.jsonl", rows)
    return rows


def parser_stats(rows: list[dict]) -> dict:
    steps = [step for row in rows for step in row["trajectory"]["reasoning"]]
    initial_bad = [
        step for step in steps
        if step.get("attempt_index", 1) == 1
        and step.get("parsed", {}).get("parse_status") in {"empty", "malformed_json"}
    ]
    retries = [step for step in steps if step.get("json_format_retry")]
    remaining = [
        step for step in retries
        if step.get("parsed", {}).get("parse_status") in {"empty", "malformed_json"}
    ]
    return {
        "initial_malformed_or_empty": len(initial_bad),
        "bounded_retries": len(retries),
        "retry_recovered": len(retries) - len(remaining),
        "retry_still_malformed_or_empty": len(remaining),
        "literal_open_brace_predictions": sum(row["prediction"].strip() == "{" for row in rows),
    }


def verification_effect(rows: list[dict], qa_by_qid: dict) -> dict:
    from evolvemem.benchmarks import LoCoMoAdapter

    adapter = LoCoMoAdapter()
    before = []
    after = []
    changed = []
    by_category = {}
    for row in rows:
        verification = [
            step for step in row["trajectory"]["reasoning"]
            if step.get("stage") == "answer_verification"
        ]
        candidate = verification[0].get("candidate", row["prediction"]) if verification else row["prediction"]
        candidate_f1 = float(
            adapter.score_all(candidate, row["reference"], qa_by_qid[row["qid"]])["f1"]
        )
        final_f1 = float(row["f1"])
        before.append(candidate_f1)
        after.append(final_f1)
        if candidate != row["prediction"]:
            changed.append((candidate_f1, final_f1))
        bucket = by_category.setdefault(str(row["category"]), [[], []])
        bucket[0].append(candidate_f1)
        bucket[1].append(final_f1)
    return {
        "first_answer_f1": statistics.fmean(before),
        "verified_final_f1": statistics.fmean(after),
        "net_effect": statistics.fmean(after) - statistics.fmean(before),
        "prediction_changed": len(changed),
        "changed_improved": sum(y > x for x, y in changed),
        "changed_harmed": sum(y < x for x, y in changed),
        "by_category": {
            cat: {
                "n": len(values[0]),
                "first_answer_f1": statistics.fmean(values[0]),
                "verified_final_f1": statistics.fmean(values[1]),
                "net_effect": statistics.fmean(values[1]) - statistics.fmean(values[0]),
            }
            for cat, values in sorted(by_category.items())
        },
    }


def analyze(results: dict[int, list[dict]], manifest: dict) -> dict:
    import run_frozen_memory_mechanism_ablation as memory_module
    from table4_qa300.components import summarize_usage
    from table4_qa300.evaluate import row_signature

    qa = load(SUBSET / "locomo_qa.json")
    qa_by_qid = {q["meta"]["qid"]: q for q in qa}
    per_seed = {}
    for seed, rows in results.items():
        old = {row["qid"]: row for row in load_jsonl(SOURCE / f"seed_{seed}/frozen/query_results.jsonl")}
        new = {row["qid"]: row for row in rows}
        binding = {
            "model": MODEL,
            "base_url": memory_module.key_config("identity", temperature=0.0)["base_url"],
            "seed": seed,
            "temperature": 0.0,
            "thinking": False,
            "verification_max_tokens": 256,
        }
        score = statistics.fmean(float(row["f1"]) for row in rows)
        record = {
            "score": score,
            "frozen_target": EXPECTED[seed],
            "absolute_target_deviation": abs(score - EXPECTED[seed]),
            "identical_historical_program_signatures": sum(
                row_signature(old[q], binding) == row_signature(new[q], binding) for q in old
            ),
            "identical_historical_retrieval": sum(
                old[q]["trajectory"]["retrieval"]["final_retrieved"]
                == new[q]["trajectory"]["retrieval"]["final_retrieved"]
                for q in old
            ),
            "historical_prediction_agreement": sum(
                old[q]["prediction"] == new[q]["prediction"] for q in old
            ) / 300,
            "parser": parser_stats(rows),
            "verification": verification_effect(rows, qa_by_qid),
            "usage": summarize_usage(OUT / f"seed_{seed}/runtime"),
        }
        gates = {
            "input_signatures_300": record["identical_historical_program_signatures"] == 300,
            "retrieval_300": record["identical_historical_retrieval"] == 300,
            "prediction_agreement_ge_85pct": record["historical_prediction_agreement"] >= 0.85,
            "absolute_target_deviation_le_2pp": record["absolute_target_deviation"] <= 0.02,
        }
        record["gates"] = gates
        per_seed[str(seed)] = record

    first = {row["qid"]: row for row in results[SEEDS[0]]}
    second = {row["qid"]: row for row in results[SEEDS[1]]}
    same_retrieval = [
        q for q in first
        if first[q]["trajectory"]["retrieval"]["final_retrieved"]
        == second[q]["trajectory"]["retrieval"]["final_retrieved"]
    ]
    differences = [float(second[q]["f1"]) - float(first[q]["f1"]) for q in same_retrieval]
    replicate_noise = {
        "same_retrieval_questions": len(same_retrieval),
        "prediction_disagreement": sum(first[q]["prediction"] != second[q]["prediction"] for q in same_retrieval),
        "f1_disagreement": sum(float(first[q]["f1"]) != float(second[q]["f1"]) for q in same_retrieval),
        "per_question_f1_difference_sd": statistics.stdev(differences),
        "estimated_single_run_mean_sd_300": statistics.stdev(differences) / (2 * 300) ** 0.5,
        "estimated_two_run_mean_difference_sd_300": statistics.stdev(differences) / 300 ** 0.5,
    }

    previous = load(PREVIOUS / "summary.json")
    a2_gate = {}
    for result in previous["results"]:
        seed = result["seed"]
        effect = result["bootstrap_A2_minus_A0"]
        ci = effect["four_comparison_corrected_ci"]
        a2_gate[str(seed)] = {
            "mean_delta": effect["mean_delta"],
            "corrected_ci": ci,
            "delta_ge_2pp": effect["mean_delta"] >= 0.02,
            "corrected_ci_excludes_zero": ci[0] > 0 or ci[1] < 0,
        }
    accepted = (
        all(all(record["gates"].values()) for record in per_seed.values())
        and all(
            record["delta_ge_2pp"] and record["corrected_ci_excludes_zero"]
            for record in a2_gate.values()
        )
    )
    return {
        "status": "PASS" if accepted else "FAIL",
        "per_seed": per_seed,
        "post_fix_replicate_noise": replicate_noise,
        "existing_same_window_A2_minus_A0_gate": a2_gate,
        "verification_decision": (
            "Retain only for this historical-equivalence run. Minimal theta0 keeps it off; "
            "the original EvolveMem action remains available and replicate-mean guard decides."
        ),
        "manifest_sha256": sha256(OUT / "freeze_manifest.json"),
    }


def write_report(summary: dict) -> None:
    lines = [
        "# Parser-fixed QA300 provider-noise gate",
        "",
        f"Overall gate: **{summary['status']}**.",
        "",
        "| Seed | A0 F1 | Historical target | Abs. error | Input / retrieval match | Prediction agreement | JSON retries / recovered / residual | Gate |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for seed, record in summary["per_seed"].items():
        parser = record["parser"]
        lines.append(
            f"| {seed} | {100*record['score']:.3f} | {100*record['frozen_target']:.2f} | "
            f"{100*record['absolute_target_deviation']:.3f}pp | "
            f"{record['identical_historical_program_signatures']} / {record['identical_historical_retrieval']} | "
            f"{100*record['historical_prediction_agreement']:.1f}% | "
            f"{parser['bounded_retries']} / {parser['retry_recovered']} / {parser['retry_still_malformed_or_empty']} | "
            f"{'PASS' if all(record['gates'].values()) else 'FAIL'} |"
        )
    noise = summary["post_fix_replicate_noise"]
    lines += [
        "",
        "## Post-fix noise floor",
        "",
        f"Across the {noise['same_retrieval_questions']} questions with byte-identical retrieved context, "
        f"prediction text differs on {noise['prediction_disagreement']} and F1 differs on {noise['f1_disagreement']}. "
        f"Per-question F1-difference SD is {100*noise['per_question_f1_difference_sd']:.2f}pp; "
        f"the implied single-run 300-question mean SD is {100*noise['estimated_single_run_mean_sd_300']:.2f}pp.",
        "",
        "## Verification audit",
        "",
    ]
    for seed, record in summary["per_seed"].items():
        verification = record["verification"]
        lines.append(
            f"- {seed}: first-answer {100*verification['first_answer_f1']:.3f}%, verified final "
            f"{100*verification['verified_final_f1']:.3f}%, net {100*verification['net_effect']:+.3f}pp; "
            f"changed {verification['prediction_changed']} answers "
            f"({verification['changed_improved']} improved, {verification['changed_harmed']} harmed)."
        )
    lines += [
        "",
        summary["verification_decision"],
        "",
        "Historical A0 and A2 per-question result files used by the audits are included in the lossless bundle.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")


def run() -> None:
    manifest = load(OUT / "freeze_manifest.json") if (OUT / "freeze_manifest.json").exists() else prepare()
    verify_manifest(manifest)
    import fcntl
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        results = {}
        for seed in SEEDS:
            path = OUT / f"seed_{seed}/eval.jsonl"
            results[seed] = load_jsonl(path) if path.exists() else run_seed(seed)
        summary = analyze(results, manifest)
        save(OUT / "summary.json", summary)
        write_report(summary)
        save(OUT / "completed.json", {"status": "completed", "gate": summary["status"], "time": time.time()})


def package() -> dict:
    if not (OUT / "completed.json").exists():
        raise RuntimeError("run is incomplete")
    manifest = load(OUT / "freeze_manifest.json")
    files = {ROOT / rel for rel in manifest["files"]}
    files.update(path for path in OUT.rglob("*") if path.is_file())
    files.discard(OUT / "bundle_verification.json")
    records = {str(path.relative_to(ROOT)): sha256(path) for path in sorted(files)}
    destination = ROOT / "artifacts/experiment_bundles/coevo_qa300_parser_noise_floor_20260912_ALL_DATA.tar.xz"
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
                raise RuntimeError("bundle verification failed: " + rel)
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
        raise RuntimeError("complete bundle exceeds 100 MB")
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
        print("PREPARE PASS; zero API", flush=True)
    if args.live:
        run()
    if args.package:
        print(json.dumps(package(), indent=2), flush=True)


if __name__ == "__main__":
    main()
