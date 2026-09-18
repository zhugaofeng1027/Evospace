#!/usr/bin/env python3
"""Deterministic integrity audit for the two MemBench cross-backbone runs.

The audit is intentionally provider-free.  It checks the immutable source
artifacts, canonical QA order, result cardinality/metrics, API ledgers, and
the frozen-memory invariant, then writes a redacted JSON/Markdown report into
each completed run directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_tree(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if not child.is_file() or child.is_symlink():
            continue
        digest.update(str(child.relative_to(path)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(child)))
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_recorded(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    return path if path.is_absolute() else ROOT / path


def canonical_qa_manifest() -> list[dict[str, str]]:
    from evolvemem.benchmarks import MemBenchAdapter
    from run_benchmark import _merge_samples_for_evolution

    samples = MemBenchAdapter(category_hints=True).load(
        str(ROOT / "data/membench/lowlevel504/MemData"), agent="FirstAgent"
    )
    if len(samples) != 504:
        raise RuntimeError(f"expected 504 samples, got {len(samples)}")
    _, qa_items = _merge_samples_for_evolution(samples)
    manifest = []
    for qa in qa_items:
        meta = qa.get("meta") or {}
        extras = meta.get("extras") or {}
        manifest.append(
            {
                "qid": str(meta.get("qid") or ""),
                "question": str(qa.get("question") or ""),
                "sample_id": str(qa.get("_sample_id") or ""),
                "ground_truth": str(extras.get("ground_truth") or ""),
            }
        )
    return manifest


def audit_run(run_dir: Path, canonical: list[dict[str, str]]) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    evidence: dict[str, Any] = {}
    manifest_path = run_dir / "manifest.json"
    summary_path = run_dir / "summary.json"
    if not manifest_path.exists() or not summary_path.exists():
        raise FileNotFoundError(f"missing manifest/summary under {run_dir}")
    manifest = load_json(manifest_path)
    summary = load_json(summary_path)
    result_path = resolve_recorded(str(summary["result_path"]))
    round_dir = result_path.parent
    api_path = round_dir / "api_calls.jsonl"
    api_summary_path = round_dir / "api_cache_summary.json"
    if not result_path.exists():
        errors.append(f"missing result file: {result_path}")
    if not api_path.exists() or not api_summary_path.exists():
        errors.append("missing API ledger or cache summary")

    # Immutable source artifacts and recorded hashes.
    source_hashes = manifest.get("source_hashes") or {}
    for label, field, hash_key in (
        ("config", "config_summary", "config_summary_sha256"),
        ("memory", "memory_snapshot", "memory_snapshot_sha256"),
        ("data", "data", "data_tree_sha256"),
    ):
        path = resolve_recorded(str(manifest.get(field) or ""))
        expected = source_hashes.get(hash_key)
        if not path.exists():
            errors.append(f"missing source {label}: {path}")
            continue
        actual = sha256_tree(path) if path.is_dir() else sha256_file(path)
        evidence[f"{label}_sha256"] = actual
        if expected and actual != expected:
            errors.append(f"{label} SHA-256 mismatch")

    if manifest.get("result_summary_sha256") != sha256_file(summary_path):
        errors.append("manifest result_summary_sha256 mismatch")

    # Canonical QA order and result rows.
    expected_order_hash = sha256_json(canonical)
    evidence["canonical_qa_count"] = len(canonical)
    evidence["canonical_qa_order_hash"] = expected_order_hash
    if manifest.get("qa_order_hash") != expected_order_hash:
        errors.append("qa_order_hash does not match canonical LowLevel-504 order")
    rows: list[dict[str, Any]] = []
    if result_path.exists():
        with result_path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(f"invalid result JSON at line {line_no}: {exc}")
                    continue
                if not isinstance(value, dict):
                    errors.append(f"result line {line_no} is not an object")
                    continue
                rows.append(value)
    qids = [str(row.get("qid") or "") for row in rows]
    expected_qids = [row["qid"] for row in canonical]
    if len(rows) != 504 or summary.get("queries") != 504 or manifest.get("qa_count") != 504:
        errors.append("full-run cardinality is not 504")
    if len(set(qids)) != len(qids):
        errors.append("duplicate qids in query_results.jsonl")
    if set(qids) != set(expected_qids):
        errors.append("result qid set differs from canonical QA set")
    evidence["result_rows"] = len(rows)
    evidence["unique_qids"] = len(set(qids))

    scores = []
    by_qtype: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        score = float(row.get("f1") or 0.0)
        metric_score = float((row.get("metrics") or {}).get("accuracy", score))
        if not (math.isfinite(score) and score in (0.0, 1.0)):
            warnings.append(f"non-binary f1 for qid {row.get('qid')}")
        if abs(score - metric_score) > 1e-12:
            errors.append(f"f1/metrics.accuracy mismatch for qid {row.get('qid')}")
        scores.append(score)
        qtype = str(((row.get("trajectory") or {}).get("input") or {}).get("qtype") or "unknown")
        by_qtype[qtype].append(score)
    accuracy = sum(scores) / len(scores) if scores else 0.0
    if abs(accuracy - float(summary.get("accuracy", -1))) > 1e-12:
        errors.append("summary accuracy does not recompute from result rows")
    for qtype, values in by_qtype.items():
        expected = (summary.get("by_qtype") or {}).get(qtype) or {}
        if int(expected.get("n", -1)) != len(values) or abs(float(expected.get("accuracy", -1)) - sum(values) / len(values)) > 1e-12:
            errors.append(f"by_qtype mismatch for {qtype}")
    evidence["recomputed_accuracy"] = accuracy
    evidence["by_qtype_counts"] = {key: len(value) for key, value in sorted(by_qtype.items())}

    # API ledger and cache summary.
    api_rows: list[dict[str, Any]] = []
    if api_path.exists():
        with api_path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(f"invalid API ledger JSON at line {line_no}: {exc}")
                    continue
                api_rows.append(value)
    api_success = sum(bool(row.get("success")) for row in api_rows)
    api_fail = len(api_rows) - api_success
    expected_model = str(manifest.get("answer_model") or "")
    model_counts = Counter(str(row.get("model") or "") for row in api_rows)
    if api_fail:
        errors.append(f"API ledger has {api_fail} failed attempts")
    if any(model != expected_model for model in model_counts):
        errors.append("API ledger contains an unexpected model")
    api_summary = load_json(api_summary_path) if api_summary_path.exists() else {}
    for key, value in (
        ("logical_calls", len(api_rows)),
        ("provider_attempts", len(api_rows)),
        ("successful_responses", api_success),
        ("failed_calls", api_fail),
    ):
        if key in api_summary and int(api_summary[key]) != value:
            errors.append(f"API cache summary mismatch for {key}")
    if int(api_summary.get("empty_responses", 0)) != 0:
        errors.append("API cache summary reports empty responses")
    evidence["api_ledger_rows"] = len(api_rows)
    evidence["api_successes"] = api_success
    evidence["api_failures"] = api_fail
    evidence["api_models"] = dict(model_counts)

    # Frozen protocol invariants.
    for key in ("frozen", "memory_mutations"):
        if key == "frozen" and summary.get(key) is not True:
            errors.append("summary is not marked frozen")
        if key == "memory_mutations" and summary.get(key) != 0:
            errors.append("summary memory_mutations is non-zero")
    if manifest.get("protocol_semantics") != "answer_and_target_harness_transfer":
        errors.append("unexpected protocol semantics")
    if manifest.get("target_phase") != "answer_and_frozen_harness_only":
        errors.append("unexpected target phase")
    if manifest.get("smoke") is not False:
        errors.append("manifest is marked smoke")

    # Scan only experiment outputs for literal credential material.  The key
    # files themselves are intentionally outside the output tree and are never
    # copied into a bundle.
    secret_patterns = [re.compile(r"sk-[A-Za-z0-9_-]{20,}"), re.compile(r"api_key\s*[:=]")]
    leaked: list[str] = []
    for path in run_dir.rglob("*"):
        if not path.is_file() or path.name in {"audit.json", "audit.md"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if any(pattern.search(text) for pattern in secret_patterns):
            leaked.append(str(path.relative_to(run_dir)))
    if leaked:
        errors.append("credential-like material found in outputs")
    evidence["credential_like_files"] = leaked

    verdict = "FAIL" if errors else ("WARN" if warnings else "PASS")
    report = {
        "audit": "deterministic_cross_backbone_full_integrity",
        "verdict": verdict,
        "run_dir": str(run_dir),
        "evolve_model": manifest.get("evolve_model"),
        "answer_model": manifest.get("answer_model"),
        "protocol_semantics": manifest.get("protocol_semantics"),
        "checks": {
            "source_hashes": "PASS" if not any("SHA-256" in item or "missing source" in item for item in errors) else "FAIL",
            "qa_cardinality_and_order": "PASS" if not any("qa_" in item or "cardinality" in item or "qid" in item for item in errors) else "FAIL",
            "metric_recomputation": "PASS" if not any("accuracy" in item or "by_qtype" in item or "f1/metrics" in item for item in errors) else "FAIL",
            "api_ledger": "PASS" if not any("API" in item or "credential" in item for item in errors) else "FAIL",
            "frozen_protocol": "PASS" if not any("frozen" in item or "memory_mutations" in item or "protocol" in item or "target phase" in item for item in errors) else "FAIL",
        },
        "errors": errors,
        "warnings": warnings,
        "evidence": evidence,
    }
    (run_dir / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = [
        "# Cross-backbone full-run integrity audit",
        "",
        f"- Verdict: **{verdict}**",
        f"- Evolve model: `{manifest.get('evolve_model')}`",
        f"- Answer/planner model: `{manifest.get('answer_model')}`",
        f"- Protocol: `{manifest.get('protocol_semantics')}`",
        "",
        "## Deterministic checks",
        "",
    ]
    for key, status in report["checks"].items():
        md.append(f"- {key}: **{status}**")
    md.extend(["", "## Evidence", "", f"- Results: {len(rows)} rows / {len(set(qids))} unique qids", f"- Accuracy recomputed: `{accuracy:.12f}`", f"- API ledger: {len(api_rows)} attempts, {api_success} successes, {api_fail} failures", f"- Canonical QA order hash: `{expected_order_hash}`", ""])
    if errors:
        md.extend(["## Errors", ""] + [f"- {item}" for item in errors] + [""])
    if warnings:
        md.extend(["## Warnings", ""] + [f"- {item}" for item in warnings] + [""])
    md.append("The report is provider-free; it does not alter source artifacts or issue API calls.")
    (run_dir / "audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="*", type=Path)
    args = parser.parse_args()
    run_dirs = args.run_dirs or [
        ROOT / "exp/cross_backbone/membench/c1_q_to_g_frozen_full",
        ROOT / "exp/cross_backbone/membench/c1_g_to_q_frozen_full",
    ]
    canonical = canonical_qa_manifest()
    reports = [audit_run(path.expanduser().resolve(), canonical) for path in run_dirs]
    print(json.dumps(reports, ensure_ascii=False, indent=2))
    if any(report["verdict"] == "FAIL" for report in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
