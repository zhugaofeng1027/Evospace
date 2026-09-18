#!/usr/bin/env python3
"""Run and audit the shared minimal-theta R0 before the A1/A3 fork."""

from __future__ import annotations

import argparse
import collections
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
OUT = ROOT / f"experiments/coevo_qa300/quick_r0_minimal_20260912_seed_{os.environ.get('COEVO_SEED', '20260910')}"
SUBSET = ROOT / "refine-logs/subset_ablation_20260910_v3"
M0_PATH = ROOT / "refine-logs/repair_strategy_step0_v2_20260907/inputs/M0.json"
SEED = int(os.environ.get("COEVO_SEED", "20260910"))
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


def object_sha256(value) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def source_files() -> list[Path]:
    files = {
        Path(__file__).resolve(),
        ROOT / "experiments/coevo_qa300/configs/quick_r0_minimal.yaml",
        ROOT / "experiments/coevo_qa300/QUICK_R0_PREREGISTRATION.md",
        ROOT / "evolvemem/evolution.py",
        ROOT / "evolvemem/multi_retriever.py",
        ROOT / "evolvemem/layer_metrics.py",
        ROOT / "evolvemem/benchmarks/locomo.py",
        ROOT / "evolvemem/benchmarks/base.py",
        ROOT / "evolvemem/api_cache.py",
        ROOT / "scripts/table4_qa300/evaluate.py",
        ROOT / "scripts/run_table4_qa300.py",
        ROOT / "scripts/run_frozen_memory_mechanism_ablation.py",
        ROOT / "scripts/frozen_intent_plan.py",
        ROOT / "scripts/cookbook_membench/api.py",
        ROOT / "scripts/repair_scheduler_live_api.py",
        ROOT / "tests/test_answer_json_recovery.py",
        ROOT / "tests/test_table4_qa300.py",
        ROOT / "run_benchmark.py",
        ROOT / "pyproject.toml",
        ROOT / "requirements.txt",
        ROOT / "uv.lock",
        M0_PATH,
        SUBSET / "locomo_qa.json",
        SUBSET / "locomo_sessions.json",
    }
    return sorted(files)


def prepare() -> dict:
    from evolvemem.evolution import weak_initial_config
    from dataclasses import asdict

    qa = load(SUBSET / "locomo_qa.json")
    memories = load(M0_PATH)
    theta = asdict(weak_initial_config())
    assert len(qa) == 300 and len(memories) == 5149
    required = {
        "semantic_top_k": 0,
        "keyword_top_k": 5,
        "structured_top_k": 0,
        "max_context": 8,
        "enable_entity_swap": False,
        "enable_query_decomposition": False,
        "enable_intent_planning": False,
        "enable_answer_verification": False,
        "fusion_mode": "keyword_only",
    }
    assert all(theta[key] == value for key, value in required.items())
    files = source_files()
    manifest = {
        "version": "coevo_qa300_quick_shared_r0_v1",
        "created": "2026-09-12",
        "scope": "shared_R0_only_no_arm_fork",
        "seed": SEED,
        "model": MODEL,
        "temperature": 0,
        "qa_count": 300,
        "M0_count": 5149,
        "M0_sha256": sha256(M0_PATH),
        "theta0": theta,
        "theta0_sha256": object_sha256(theta),
        "files": {str(path.relative_to(ROOT)): sha256(path) for path in files},
    }
    save(OUT / "freeze_manifest.json", manifest)
    return manifest


def verify_manifest(manifest: dict) -> None:
    for rel, expected in manifest["files"].items():
        if sha256(ROOT / rel) != expected:
            raise RuntimeError("freeze mismatch: " + rel)


def run_eval(manifest: dict) -> list[dict]:
    import run_frozen_memory_mechanism_ablation as memory_module
    from frozen_intent_plan import FrozenIntentEngine
    from run_table4_qa300 import Context, jr, write_rows
    from sentence_transformers import SentenceTransformer
    from table4_qa300.evaluate import evaluate

    qa = load(SUBSET / "locomo_qa.json")
    sessions = load(SUBSET / "locomo_sessions.json")
    memories = load(M0_PATH)
    theta = manifest["theta0"]
    FrozenIntentEngine.plans = {}
    FrozenIntentEngine.plan_seed = SEED
    FrozenIntentEngine.plan_config = theta
    ctx = Context()
    ctx.out = OUT / "runtime"
    ctx.out.mkdir(parents=True, exist_ok=True)
    ctx.root_out = OUT
    ctx.m = memory_module
    ctx.seed = SEED
    ctx.cfg = theta
    ctx.cfg_id = memory_module.shared.config_key(theta)
    ctx.m0 = memories
    ctx.sessions = sessions
    ctx.embed = SentenceTransformer(str(memory_module.EMBED), device="cpu")
    ctx.qa = qa
    ctx.serialize = memory_module.shared.serialize_result
    ctx.jr = jr
    ctx.write_rows = write_rows
    memory_module.SEED = SEED
    ctx.base_url = memory_module.key_config("identity", temperature=0.0)["base_url"]
    print("shared R0: minimal theta0, M0=5149, QA=300", flush=True)
    return evaluate(ctx, "R0", memories, qa, baseline=None)


def normalize_tokens(value) -> list[str]:
    from evolvemem.layer_metrics import normalized_tokens
    return normalized_tokens(value)


def token_coverage(reference, content) -> float:
    reference_tokens = normalize_tokens(reference)
    if not reference_tokens:
        return 0.0
    content_tokens = set(normalize_tokens(content))
    return sum(token in content_tokens for token in reference_tokens) / len(reference_tokens)


def classify_failure(row: dict, qa: dict, memories: list[dict]) -> dict:
    from evolvemem.layer_metrics import evidence_session_ids

    evidence = (qa.get("meta", {}).get("extras", {}) or {}).get("evidence") or []
    sessions = evidence_session_ids(evidence, qa["_sample_id"])
    if not sessions:
        return {
            "class": "d_other_or_annotation",
            "reason": "missing_or_unmappable_evidence",
            "evidence_session_ids": [],
            "evidence_memory_ids": [],
            "retrieved_evidence_memory_ids": [],
        }
    evidence_memories = [memory for memory in memories if memory.get("session_id") in sessions]
    bearing = [
        memory for memory in evidence_memories
        if token_coverage(row["reference"], memory.get("content", "")) >= 0.75
    ]
    bearing_keys = {(memory.get("session_id"), memory.get("content")) for memory in bearing}
    retrieved = row["trajectory"]["retrieval"]["final_retrieved"]
    retrieved_bearing = [
        memory for memory in retrieved
        if (memory.get("session_id"), memory.get("content")) in bearing_keys
    ]
    memory_ids = [
        hashlib.sha256((str(memory.get("session_id")) + "\0" + str(memory.get("content"))).encode()).hexdigest()[:16]
        for memory in bearing
    ]
    retrieved_ids = [str(memory.get("memory_id")) for memory in retrieved_bearing]
    if not bearing:
        cls = "a_evidence_not_in_library"
        reason = "no_evidence_session_memory_reaches_75pct_gold_answer_token_coverage"
    elif not retrieved_bearing:
        cls = "b_evidence_in_library_not_retrieved"
        reason = "evidence_bearing_memory_exists_but_is_absent_from_final_context"
    else:
        cls = "c_evidence_retrieved_answer_wrong"
        reason = "evidence_bearing_memory_is_in_final_context_but_f1_is_zero"
    return {
        "class": cls,
        "reason": reason,
        "evidence_session_ids": sorted(sessions),
        "evidence_session_memory_count": len(evidence_memories),
        "evidence_memory_ids": memory_ids,
        "retrieved_evidence_memory_ids": retrieved_ids,
    }


def analyze(rows: list[dict], manifest: dict) -> dict:
    from table4_qa300.components import summarize_usage

    qa = load(SUBSET / "locomo_qa.json")
    memories = load(M0_PATH)
    qa_by_qid = {item["meta"]["qid"]: item for item in qa}
    f0 = {row["qid"] for row in rows if float(row["f1"]) == 0.0}
    s0 = {row["qid"] for row in rows} - f0
    eligible = [row for row in rows if row["qid"] in f0 and int(row["category"]) != 5]
    classifications = {
        row["qid"]: classify_failure(row, qa_by_qid[row["qid"]], memories)
        for row in eligible
    }
    counts = collections.Counter(value["class"] for value in classifications.values())
    protocol_rows = []
    for row in rows:
        failure = classifications.get(row["qid"])
        protocol_rows.append({
            "qid": row["qid"],
            "cat": row["category"],
            "pred": row["prediction"],
            "gold": row["reference"],
            "f1": row["f1"],
            "retrieved_ids": [
                str(memory.get("memory_id"))
                for memory in row["trajectory"]["retrieval"]["final_retrieved"]
            ],
            "injected_ids": [],
            "fresh_or_inherited": "fresh",
            "failure_class": failure["class"] if failure else None,
            "failure_class_audit": failure,
        })
    round_dir = OUT / "rounds/r0"
    write_jsonl(round_dir / "eval.jsonl", rows)
    write_jsonl(round_dir / "eval_protocol.jsonl", protocol_rows)
    save(round_dir / "theta.json", manifest["theta0"])
    (round_dir / "memory_snapshot_hash.txt").write_text(manifest["M0_sha256"] + "\n")
    (round_dir / "F0_qids.txt").write_text("\n".join(sorted(f0)) + "\n")
    (round_dir / "S0_qids.txt").write_text("\n".join(sorted(s0)) + "\n")

    reasoning_steps = [step for row in rows for step in row["trajectory"]["reasoning"]]
    retries = [step for step in reasoning_steps if step.get("json_format_retry")]
    result = {
        "status": "completed",
        "scope": "shared_R0_only_no_arm_fork",
        "seed": SEED,
        "model": MODEL,
        "temperature": 0,
        "M0_sha256": manifest["M0_sha256"],
        "theta0_sha256": manifest["theta0_sha256"],
        "overall_f1": statistics.fmean(float(row["f1"]) for row in rows),
        "categories": {
            str(category): {
                "n": sum(int(row["category"]) == category for row in rows),
                "f1": statistics.fmean(
                    float(row["f1"]) for row in rows if int(row["category"]) == category
                ),
            }
            for category in sorted({int(row["category"]) for row in rows})
        },
        "F0_n": len(f0),
        "S0_n": len(s0),
        "eligible_failure_n": len(eligible),
        "eligible_failure_classes": {
            key: {"n": counts.get(key, 0), "share": counts.get(key, 0) / len(eligible) if eligible else 0.0}
            for key in (
                "a_evidence_not_in_library",
                "b_evidence_in_library_not_retrieved",
                "c_evidence_retrieved_answer_wrong",
                "d_other_or_annotation",
            )
        },
        "classification_contract": {
            "population": "non-Cat5 R0 rows with F1 exactly zero",
            "evidence_mapping": "Dk:t -> conversation::session_k",
            "presence_proxy": "one evidence-session memory covers >=75% normalized gold-answer tokens",
            "limitation": "legacy M0 has session_id but no turn-level dia_ids",
        },
        "json_recovery": {
            "bounded_retries": len(retries),
            "retry_recovered": sum(
                step.get("parsed", {}).get("parse_status") not in {"empty", "malformed_json"}
                for step in retries
            ),
            "literal_open_brace_predictions": sum(row["prediction"].strip() == "{" for row in rows),
        },
        "usage": summarize_usage(OUT / "runtime"),
    }
    save(OUT / "REPORT.json", result)
    save(OUT / "failure_classifications.json", classifications)
    return result


def write_report(result: dict) -> None:
    classes = result["eligible_failure_classes"]
    lines = [
        "# QA300 quick co-evolution shared R0",
        "",
        "Only the common R0 was run. A1/A3 have not forked.",
        "",
        f"- Overall F1: **{100*result['overall_f1']:.3f}%**.",
        f"- F0 / S0: **{result['F0_n']} / {result['S0_n']}**.",
        f"- Eligible non-Cat5 zero-F1 failures: **{result['eligible_failure_n']}**.",
        "",
        "## Eligible residual failures",
        "",
        "| Class | Count | Share |",
        "|---|---:|---:|",
    ]
    for key, label in (
        ("a_evidence_not_in_library", "(a) evidence not in library"),
        ("b_evidence_in_library_not_retrieved", "(b) in library, not retrieved"),
        ("c_evidence_retrieved_answer_wrong", "(c) retrieved, answer wrong"),
        ("d_other_or_annotation", "(d) other / annotation"),
    ):
        lines.append(f"| {label} | {classes[key]['n']} | {100*classes[key]['share']:.1f}% |")
    lines += [
        "",
        "The legacy M0 has session-level provenance but no turn-level dia_ids. Class (a) therefore uses the frozen 75% gold-answer-token coverage proxy within the exact gold-evidence session; the raw per-question audit is provided.",
        "",
        "## Runtime audit",
        "",
        f"- M0 SHA-256: `{result['M0_sha256']}`; theta0 SHA-256: `{result['theta0_sha256']}`.",
        f"- JSON format retries: {result['json_recovery']['bounded_retries']}; recovered: {result['json_recovery']['retry_recovered']}; literal `{{` predictions: {result['json_recovery']['literal_open_brace_predictions']}.",
        f"- New provider attempts: {result['usage'].get('attempts', 0)}; unresolved: {result['usage'].get('unresolved', 0)}.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")


def run() -> None:
    manifest = load(OUT / "freeze_manifest.json") if (OUT / "freeze_manifest.json").exists() else prepare()
    verify_manifest(manifest)
    import fcntl
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        eval_path = OUT / "rounds/r0/eval.jsonl"
        rows = load_jsonl(eval_path) if eval_path.exists() else run_eval(manifest)
        result = analyze(rows, manifest)
        write_report(result)
        save(OUT / "completed.json", {"status": "completed", "time": time.time()})


def package() -> dict:
    if not (OUT / "completed.json").exists():
        raise RuntimeError("R0 is incomplete")
    manifest = load(OUT / "freeze_manifest.json")
    files = {ROOT / rel for rel in manifest["files"]}
    files.update(path for path in OUT.rglob("*") if path.is_file())
    files.discard(OUT / "bundle_verification.json")
    records = {str(path.relative_to(ROOT)): sha256(path) for path in sorted(files)}
    destination = ROOT / "artifacts/experiment_bundles/coevo_qa300_quick_r0_20260912_ALL_DATA.tar.xz"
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
