#!/usr/bin/env python3
"""E1: fresh M-step over all 43 non-Cat5 zero-F1 failures at A1 R2."""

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
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts/coevo_qa300")]

import run_quick_a1_a3 as quick
import run_staged_a1r2_m as staged

OUT = ROOT / "experiments/coevo_qa300/e1_all_zero_a1r2_m_20260912"
QUICK = ROOT / "experiments/coevo_qa300/quick_a1_a3_3round_20260912"
NARROW = ROOT / "experiments/coevo_qa300/staged_a1r2_m_20260912"
SOURCE = QUICK / "A1/rounds/r2"
SUBSET = ROOT / "refine-logs/subset_ablation_20260910_v3"
PREREG = ROOT / "experiments/coevo_qa300/E1_ALL_ZERO_PREREGISTRATION.md"
CONFIG = ROOT / "experiments/coevo_qa300/configs/E1_all_zero_A1R2_M.yaml"
SEED = 20260910
MODEL = "qwen3.6-flash"
EXPECTED_TARGETS = 43


def prepare() -> None:
    required = [
        SOURCE / "eval.jsonl", SOURCE / "theta.json", SOURCE / "memory_snapshot.json",
        QUICK / "A1/rounds/r3/eval.jsonl", PREREG, CONFIG, Path(__file__).resolve(),
        ROOT / "scripts/coevo_qa300/run_staged_a1r2_m.py",
        ROOT / "scripts/coevo_qa300/run_quick_a1_a3.py",
        SUBSET / "locomo_qa.json", SUBSET / "locomo_sessions.json",
        ROOT / "evolvemem/evolution.py", ROOT / "tests/test_scoped_delivery.py",
    ]
    if any(not path.exists() for path in required):
        raise RuntimeError("missing frozen prerequisite")
    r2 = quick.rows(SOURCE / "eval.jsonl")
    r3 = quick.rows(QUICK / "A1/rounds/r3/eval.jsonl")
    state = lambda values: [(x["qid"], x["prediction"], float(x["f1"])) for x in values]
    if state(r2) != state(r3):
        raise RuntimeError("A1 R2 and committed R3 answer/F1 states differ")
    if quick.load(SOURCE / "theta.json") != quick.load(QUICK / "A1/rounds/r3/theta.json"):
        raise RuntimeError("A1 R2 and committed R3 theta differ")
    if quick.load(SOURCE / "memory_snapshot.json") != quick.load(QUICK / "A1/rounds/r3/memory_snapshot.json"):
        raise RuntimeError("A1 R2 and committed R3 memory differ")
    manifest = {
        "version": "e1_all_zero_a1r2_m_v1", "seed": SEED, "model": MODEL,
        "source_f1": quick.score(r2),
        "source_memory_count": len(quick.load(SOURCE / "memory_snapshot.json")),
        "expected_target_count": EXPECTED_TARGETS,
        "files": {str(path.relative_to(ROOT)): quick.sha256(path) for path in required},
    }
    quick.save(OUT / "freeze_manifest.json", manifest)


def bootstrap(before: list[dict], after: list[dict]) -> dict:
    return staged.bootstrap(before, after, draws=10_000)


def analyze(qa: list[dict], before: list[dict], source_memories: list[dict], repaired: dict) -> dict:
    from table4_qa300.components import summarize_usage

    after = quick.rows(OUT / "rounds/r0/eval_after_M.jsonl")
    before_by = {row["qid"]: row for row in before}
    qmap = {q["meta"]["qid"]: q for q in qa}
    target_qids = set(repaired["processed_targets"])
    scoped_by_qid: dict[str, set[str]] = collections.defaultdict(set)
    new_by_id = {}
    for memory in repaired["new"]:
        memory_id = str(memory["memory_id"])
        new_by_id[memory_id] = memory
        for qid in memory.get("target_qids") or []:
            scoped_by_qid[str(qid)].add(memory_id)

    delivery_rows = []
    cross_qid_leaks = []
    non_target_changes = []
    comparison = []
    for row in after:
        qid = row["qid"]
        old = before_by[qid]
        final_ids = {
            str(item.get("memory_id"))
            for item in row["trajectory"]["retrieval"]["final_retrieved"]
        }
        expected = scoped_by_qid.get(qid, set())
        delivery_rows.append({
            "qid": qid, "injected_ids": sorted(expected),
            "final_context_intersection": sorted(expected & final_ids),
            "missing_from_final_context": sorted(expected - final_ids),
            "delivery_ok": expected <= final_ids,
            "fresh_or_inherited": (row.get("table4_lineage") or {}).get("type"),
        })
        for memory_id in final_ids & set(new_by_id):
            if qid not in (new_by_id[memory_id].get("target_qids") or []):
                cross_qid_leaks.append({"qid": qid, "memory_id": memory_id})
        if qid not in scoped_by_qid and (
            row["prediction"] != old["prediction"]
            or float(row["f1"]) != float(old["f1"])
            or (row.get("table4_lineage") or {}).get("type") != "inherited"
        ):
            non_target_changes.append(qid)
        comparison.append({
            "qid": qid, "category": int(row["category"]),
            "failure_class_before": (
                quick.classify(old, qmap[qid], source_memories) if qid in target_qids else None
            ),
            "admitted": qid in target_qids,
            "before_prediction": old["prediction"], "after_prediction": row["prediction"],
            "before_f1": float(old["f1"]), "after_f1": float(row["f1"]),
            "delta_f1": float(row["f1"]) - float(old["f1"]),
            "fresh_or_inherited": (row.get("table4_lineage") or {}).get("type"),
            "scoped_memory_ids": sorted(expected),
        })
    quick.write_rows(OUT / "rounds/r0/injection_context_audit.jsonl", delivery_rows)
    quick.write_rows(OUT / "comparison_table.jsonl", comparison)

    deltas = [row["delta_f1"] for row in comparison]
    target_rows = [row for row in comparison if row["admitted"]]
    hits = [row for row in target_rows if row["after_f1"] > 0]
    harmed = [row for row in comparison if row["delta_f1"] < 0]
    residual_targets = [row for row in target_rows if row["after_f1"] == 0]
    hit_by_class = collections.defaultdict(lambda: {"targets": 0, "hits": 0})
    for row in target_rows:
        key = row["failure_class_before"]
        hit_by_class[key]["targets"] += 1
        hit_by_class[key]["hits"] += int(row["after_f1"] > 0)
    for value in hit_by_class.values():
        value["hit_rate"] = value["hits"] / value["targets"] if value["targets"] else None

    boot = bootstrap(before, after)
    delivered = [row for row in delivery_rows if row["injected_ids"]]
    delivery_ok = bool(delivered) and all(row["delivery_ok"] for row in delivered)
    residual_reduction = 1 - len(residual_targets) / len(target_rows)
    conditions = {
        "target_hit_rate_at_least_30pct": len(hits) / len(target_rows) >= .30,
        "no_f1_regressions": not harmed,
        "paired_ci_excludes_zero": boot["ci95"][0] > 0 or boot["ci95"][1] < 0,
        "admitted_zero_residual_reduction_at_least_25pct": residual_reduction >= .25,
        "delivery_100pct_no_leak_non_targets_inherited": (
            delivery_ok and not cross_qid_leaks and not non_target_changes
        ),
    }
    report = {
        "status": "completed", "decision": "mechanism_pass" if all(conditions.values()) else "mechanism_fail",
        "seed": SEED, "model": MODEL,
        "control_f1": quick.score(before), "treatment_f1": quick.score(after),
        "gain": statistics.fmean(deltas), "bootstrap": boot,
        "admitted_targets": len(target_rows), "target_hits": len(hits),
        "target_hit_rate": len(hits) / len(target_rows),
        "mean_f1_gain_per_hit": statistics.fmean(row["delta_f1"] for row in hits) if hits else 0.0,
        "residual_targets": len(residual_targets), "residual_reduction": residual_reduction,
        "hit_by_failure_class": dict(hit_by_class),
        "improved": len(hits), "harmed": len(harmed), "unchanged": len(after) - len(hits) - len(harmed),
        "fresh": sum((row.get("table4_lineage") or {}).get("type") == "fresh" for row in after),
        "inherited": sum((row.get("table4_lineage") or {}).get("type") == "inherited" for row in after),
        "produced_targets": len(scoped_by_qid), "new_scoped_memory_rows": len(repaired["new"]),
        "delivery_targets": len(delivered), "delivery_rate": (
            sum(row["delivery_ok"] for row in delivered) / len(delivered) if delivered else 0.0
        ),
        "delivery_misses": [row["qid"] for row in delivered if not row["delivery_ok"]],
        "cross_qid_injection_leaks": cross_qid_leaks,
        "non_target_changes": non_target_changes,
        "conditions": conditions,
        "repair": {key: value for key, value in repaired.items() if key != "new"},
        "usage": summarize_usage(OUT),
    }
    if NARROW.joinpath("REPORT.json").exists():
        narrow = quick.load(NARROW / "REPORT.json")
        report["descriptive_narrow_comparison"] = {
            "narrow_targets": narrow["routed_target_count"],
            "narrow_hits": narrow["improved"],
            "narrow_hit_rate": narrow["improved"] / narrow["routed_target_count"],
            "narrow_gain": narrow["gain"],
            "warning": "Independent provider calls; descriptive, not a paired arm comparison.",
        }
    quick.save(OUT / "REPORT.json", report)
    quick.write_rows(OUT / "rounds/r0/residual_target_failures.jsonl", residual_targets)
    ci = boot["ci95"]
    lines = [
        "# E1 all-zero routed M-step", "",
        f"Decision: **{report['decision']}**. F1 {report['control_f1']*100:.3f} → "
        f"{report['treatment_f1']*100:.3f} (**{report['gain']*100:+.3f}pp**; paired "
        f"bootstrap 95% CI [{ci[0]*100:+.3f}, {ci[1]*100:+.3f}]).", "",
        "| Metric | Value |", "|---|---:|",
        f"| Targets / hits / residual | {len(target_rows)} / {len(hits)} / {len(residual_targets)} |",
        f"| Target hit rate | {report['target_hit_rate']*100:.1f}% |",
        f"| Mean F1 gain per hit | {report['mean_f1_gain_per_hit']*100:.1f}pp |",
        f"| Residual reduction | {residual_reduction*100:.1f}% |",
        f"| Improved / harmed / unchanged | {len(hits)} / {len(harmed)} / {len(after)-len(hits)-len(harmed)} |",
        f"| Produced targets / scoped rows | {len(scoped_by_qid)} / {len(repaired['new'])} |",
        f"| Scoped delivery | {sum(row['delivery_ok'] for row in delivered)}/{len(delivered)} |",
        f"| Fresh / inherited | {report['fresh']} / {report['inherited']} |",
        f"| Attempts / input tokens | {report['usage'].get('attempts',0)} / {report['usage'].get('input_tokens',0):,} |",
        "", "## Frozen mechanism criteria", "",
    ]
    lines.extend(f"- {name}: **{'PASS' if value else 'FAIL'}**" for name, value in conditions.items())
    lines += ["", "## Hit rate by starting failure class", "",
              "| Class | Targets | Hits | Hit rate |", "|---|---:|---:|---:|"]
    for key, value in sorted(hit_by_class.items()):
        lines.append(f"| {key} | {value['targets']} | {value['hits']} | {value['hit_rate']*100:.1f}% |")
    lines += ["", "## Improved targets", "",
              "| qid | Cat | Start class | After F1 |", "|---|---:|---|---:|"]
    for row in hits:
        lines.append(f"| {row['qid']} | {row['category']} | {row['failure_class_before']} | {row['after_f1']*100:.1f} |")
    lines += ["", "This single-replicate QA300 result is a mechanism screen, not paper evidence."]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    return report


def run() -> None:
    import fcntl
    from sentence_transformers import SentenceTransformer
    import run_frozen_memory_mechanism_ablation as m

    manifest = quick.load(OUT / "freeze_manifest.json")
    for rel, expected in manifest["files"].items():
        if quick.sha256(ROOT / rel) != expected:
            raise RuntimeError("freeze mismatch: " + rel)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        qa = quick.load(SUBSET / "locomo_qa.json")
        sessions = quick.load(SUBSET / "locomo_sessions.json")
        memories = quick.load(SOURCE / "memory_snapshot.json")
        before = quick.rows(SOURCE / "eval.jsonl")
        theta = quick.load(SOURCE / "theta.json")
        if len(qa) != 300 or len(before) != 300 or len(memories) != 5598:
            raise RuntimeError("frozen population mismatch")
        qmap = {q["meta"]["qid"]: q for q in qa}
        targets, admission = [], []
        for row in before:
            if int(row["category"]) == 5 or float(row["f1"]) != 0:
                continue
            qid = row["qid"]
            failure_class = quick.classify(row, qmap[qid], memories)
            admission.append({"qid": qid, "failure_class": failure_class, "route": "memory_step"})
            q = qmap[qid]
            targets.append({"qid": qid, "question": q["question"], "conversation_id": q["_sample_id"]})
        if len(targets) != EXPECTED_TARGETS:
            raise RuntimeError(f"expected {EXPECTED_TARGETS} targets, got {len(targets)}")
        quick.write_rows(OUT / "admission.jsonl", admission)
        quick.save(OUT / "repair_targets.json", targets)
        embed = SentenceTransformer(str(m.EMBED), device="cpu")
        witness = embed.encode(["witness", "witness"], normalize_embeddings=True)
        if abs(float((witness[0] * witness[1]).sum()) - 1) > 1e-5:
            raise RuntimeError("embedding witness failed")
        staged.OUT = OUT
        staged.CAP = int(os.environ.get("E3_REPAIR_CAP", "150"))
        ctx = staged.context(OUT, embed, qa, sessions, memories)
        repaired = staged.repair(ctx, targets, memories)
        final_memories = memories + repaired["new"]
        after = quick.eval_phase(ctx, "rounds/r0/eval_after_M", final_memories, qa, theta, before)
        quick.write_rows(OUT / "rounds/r0/eval_after_M.jsonl", after)
        quick.save(OUT / "rounds/r0/memory_snapshot.json", final_memories)
        (OUT / "rounds/r0/memory_snapshot_hash.txt").write_text(quick.digest(final_memories) + "\n")
        analyze(qa, before, memories, repaired)
        quick.save(OUT / "completed.json", {"status": "completed", "time": time.time()})


def package() -> dict:
    if not (OUT / "completed.json").exists():
        raise RuntimeError("experiment incomplete")
    files = [path for path in OUT.rglob("*") if path.is_file() and path.name != "bundle_verification.json"]
    files += [
        PREREG, CONFIG, Path(__file__).resolve(),
        ROOT / "scripts/coevo_qa300/run_staged_a1r2_m.py",
        ROOT / "scripts/coevo_qa300/run_quick_a1_a3.py",
        ROOT / "tests/test_scoped_delivery.py", ROOT / "evolvemem/evolution.py",
        ROOT / "evolvemem/extractor.py", ROOT / "evolvemem/multi_retriever.py",
        ROOT / "evolvemem/layer_metrics.py", ROOT / "evolvemem/self_guided_targeting.py",
        ROOT / "scripts/table4_qa300/evaluate.py", ROOT / "scripts/run_table4_qa300.py",
        ROOT / "scripts/table4_qa300/components.py",
        ROOT / "scripts/run_frozen_memory_mechanism_ablation.py",
        ROOT / "scripts/frozen_intent_plan.py", ROOT / "scripts/cookbook_membench/api.py",
        SOURCE / "eval.jsonl", SOURCE / "theta.json", SOURCE / "memory_snapshot.json",
        QUICK / "A1/rounds/r3/eval.jsonl", SUBSET / "locomo_qa.json",
        SUBSET / "locomo_sessions.json", NARROW / "REPORT.json",
    ]
    files = sorted(set(files))
    records = {str(path.relative_to(ROOT)): quick.sha256(path) for path in files}
    destination = ROOT / "artifacts/experiment_bundles/coevo_qa300_e1_all_zero_a1r2_m_20260912_ALL_DATA.tar.xz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destination, "w:xz", preset=6) as archive:
        for path in files:
            archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
        payload = json.dumps(records, sort_keys=True, indent=2).encode()
        info = tarfile.TarInfo("FILE_MANIFEST.json")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    with tarfile.open(destination, "r:xz") as archive:
        for rel, expected in records.items():
            stream = archive.extractfile(rel)
            if stream is None or hashlib.sha256(stream.read()).hexdigest() != expected:
                raise RuntimeError("bundle verification failed: " + rel)
    result = {
        "archive": str(destination), "bytes": destination.stat().st_size,
        "sha256": quick.sha256(destination), "verified_files": len(records),
        "lossless": True, "credentials_included": False,
        "within_100MB": destination.stat().st_size <= 100_000_000,
    }
    quick.save(OUT / "bundle_verification.json", result)
    if not result["within_100MB"]:
        raise RuntimeError("bundle exceeds 100 MB")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "run", "package", "all"])
    args = parser.parse_args()
    if args.command in {"prepare", "all"}:
        prepare()
    if args.command in {"run", "all"}:
        run()
    if args.command in {"package", "all"}:
        print(json.dumps(package(), indent=2))


if __name__ == "__main__":
    main()
