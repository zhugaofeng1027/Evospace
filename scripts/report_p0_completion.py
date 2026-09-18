#!/usr/bin/env python3
"""Validate, summarize, and package only the preregistered P0 blocks.

This intentionally does not inspect or package the P1 directories that live
next to the P0 runs.  Completion is determined from per-arm ``completed.json``
files rather than the mutable convenience ``status.json`` files (some launch
helpers rewrite those files during provider-free preparation).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import statistics
import tarfile
import time
from pathlib import Path

ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
BASE = ROOT / "experiments/p0_p1_completion_20260915"
ART = ROOT / "artifacts/experiment_bundles"
SEEDS = (20260910, 20260911, 20260912)
CAUSAL_ARMS = ("evolvemem", "adaptive", "alternating")


def load(path: Path):
    return json.loads(path.read_text())


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def trajectory_from(path: Path) -> list[dict]:
    completed = path / "completed.json"
    if not completed.exists():
        return []
    value = load(completed)
    return list(value.get("trajectory") or [])


def f1_percent(tr: list[dict]) -> list[float]:
    return [100.0 * float(x.get("f1", 0.0)) for x in tr]


def validate_freeze(root: Path) -> dict:
    manifest_path = root / "freeze_manifest.json"
    if not manifest_path.exists():
        return {"present": False, "ok": False, "errors": ["missing freeze_manifest.json"]}
    manifest = load(manifest_path)
    errors = []
    for rel, expected in (manifest.get("files") or {}).items():
        source = ROOT / rel
        if not source.exists():
            errors.append(f"missing source: {rel}")
        elif sha(source) != expected:
            errors.append(f"hash mismatch: {rel}")
    return {"present": True, "ok": not errors, "errors": errors,
            "manifest_sha256": sha(manifest_path)}


def p0a() -> dict:
    records: dict[str, dict] = {}
    missing = []
    freeze = {}
    for seed in SEEDS:
        seed_key = str(seed)
        records[seed_key] = {}
        seed_root = BASE / "fair_strategy" / f"seed_{seed}"
        freeze[seed_key] = validate_freeze(seed_root)
        for arm in CAUSAL_ARMS + ("alternating_replay",):
            root = seed_root / arm
            tr = trajectory_from(root)
            if arm in CAUSAL_ARMS and not tr:
                missing.append(f"seed_{seed}/{arm}/completed.json")
            if tr:
                vals = f1_percent(tr)
                records[seed_key][arm] = {
                    "rounds": len(vals),
                    "f1_percent": vals,
                    "r7_f1_percent": vals[-1],
                    "auc_percent_r0_r7": statistics.fmean(vals),
                    "actions": [x.get("action", x.get("switch", {}).get("action")) for x in tr],
                    "accepted": [x.get("accepted", x.get("guard", {}).get("decision")) for x in tr[1:]],
                }
    complete = not missing and all(freeze[str(s)]["ok"] for s in SEEDS)
    return {
        "status": "completed" if complete else "incomplete",
        "experiment": "p0_a_fair_strategy",
        "causal_arms": list(CAUSAL_ARMS),
        "diagnostic_arm": "alternating_replay",
        "seeds": list(SEEDS),
        "records": records,
        "missing": missing,
        "freeze": freeze,
        "claim_boundary": "Forward alternating is the causal comparison; semantic-first replay is diagnostic only. No fixed-order claim is made.",
    }


def p0b() -> dict:
    records: dict[str, dict] = {}
    missing = []
    freeze = {}
    for seed in SEEDS:
        key = str(seed)
        seed_root = BASE / "experience_setting" / f"seed_{seed}"
        freeze[key] = validate_freeze(seed_root)
        records[key] = {}
        for arm in ("E0", "E1"):
            report_path = seed_root / arm / "REPORT.json"
            completed_path = seed_root / arm / "completed.json"
            if not report_path.exists() or not completed_path.exists():
                missing.append(f"seed_{seed}/{arm}")
                continue
            report = load(report_path)
            tr = trajectory_from(seed_root / arm)
            records[key][arm] = {
                "r0_f1_percent": 100.0 * float(report.get("r0_f1", tr[0]["f1"] if tr else 0.0)),
                "r7_f1_percent": 100.0 * float(report.get("r7_f1", tr[-1]["f1"] if tr else 0.0)),
                "gain_pp": float(report.get("gain_pp", 0.0)),
                "trajectory_percent": f1_percent(tr),
                "actions": [x.get("action") for x in tr],
            }
    deltas = []
    for seed in SEEDS:
        key = str(seed)
        if set(records[key]) == {"E0", "E1"}:
            deltas.append(records[key]["E1"]["r7_f1_percent"] - records[key]["E0"]["r7_f1_percent"])
    complete = not missing and all(freeze[str(s)]["ok"] for s in SEEDS)
    return {
        "status": "completed" if complete else "incomplete",
        "experiment": "p0_b_experience_setting_multiseed",
        "arms": ["E0", "E1"], "seeds": list(SEEDS), "records": records,
        "paired_endpoint_deltas_pp": deltas,
        "pooled_mean_delta_pp": statistics.fmean(deltas) if deltas else None,
        "missing": missing, "freeze": freeze,
        "claim_boundary": "A positive experience benefit requires the preregistered paired interval; process differences are descriptive unless that interval excludes zero.",
    }


def p0c() -> dict:
    root = BASE / "transfer"
    report_path = root / "REPORT.json"
    result = load(report_path) if report_path.exists() else {"status": "incomplete"}
    freeze = validate_freeze(root)
    adapt = set()
    held = set()
    for name, target in (("adaptation_qids.json", adapt), ("heldout_qids.json", held)):
        path = root / name
        if path.exists():
            target.update(str(x) for x in load(path))
    checks = {
        "freeze_ok": freeze["ok"],
        "adaptation_n": len(adapt), "heldout_n": len(held),
        "split_disjoint": not (adapt & held),
        "heldout_result_rows": None,
    }
    heldout = result.get("heldout") or {}
    if heldout:
        checks["heldout_result_rows"] = heldout.get("n")
    complete = result.get("status") == "completed" and freeze["ok"] and len(adapt) == 252 and len(held) == 48 and not (adapt & held)
    return {
        "status": "completed" if complete else "incomplete",
        "experiment": "p0_c_conversation_heldout_transfer",
        "report": result, "checks": checks, "freeze": freeze,
        "claim_boundary": "One frozen policy evaluated on conversation-held-out questions; no held-out outcome enters adaptation.",
    }


def summarize() -> dict:
    result = {
        "suite": "p0_completion_20260915",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "p0_a": p0a(), "p0_b": p0b(), "p0_c": p0c(),
        "p1_included": False,
        "claim_boundary": "This report intentionally excludes all P1 blocks.",
    }
    result["status"] = "completed" if all(result[k]["status"] == "completed" for k in ("p0_a", "p0_b", "p0_c")) else "incomplete"
    save(BASE / "P0_REPORT.json", result)
    lines = ["# P0 completion suite", "", f"Status: **{result['status']}**", "", "| Block | Status |", "|---|---|",
             f"| P0-A fair strategy | {result['p0_a']['status']} |",
             f"| P0-B experience setting | {result['p0_b']['status']} |",
             f"| P0-C held-out transfer | {result['p0_c']['status']} |", "",
             "P1 blocks are intentionally excluded."]
    (BASE / "P0_REPORT.md").write_text("\n".join(lines) + "\n")
    return result


def selected_files() -> list[Path]:
    # Include only P0 subtrees and the P0 summary/preregistration.  Never walk
    # the sibling judge_swap/fresh_safety/rejection_history directories.
    roots = [BASE / "fair_strategy", BASE / "experience_setting", BASE / "transfer"]
    files = []
    for root in roots:
        if root.exists():
            files.extend(p for p in root.rglob("*") if p.is_file() and ".DS_Store" not in p.name)
    for path in (BASE / "P0_REPORT.json", BASE / "P0_REPORT.md", BASE / "PREREGISTRATION.md", BASE / "README.md",
                 ROOT / "scripts/report_p0_completion.py",
                 ROOT / "scripts/run_p0_transfer.py",
                 ROOT / "scripts/prepare_p0_transfer.py",
                 ROOT / "scripts/run_p0_fair_strategy_safe.py",
                 ROOT / "scripts/run_p0_completion_queue.py",
                 ROOT / "scripts/p0_audited_recovery.py",
                 ROOT / "scripts/run_p0_fair_strategy_recovery.py",
                 ROOT / "scripts/coevo_qa300/run_p0_fair_strategy.py",
                 ROOT / "scripts/coevo_qa300/run_p0_experience_multiseed.py",
                 ROOT / "tests/test_p0_audited_recovery.py"):
        if path.exists():
            files.append(path)
    return sorted(set(files))


def package() -> dict:
    result = load(BASE / "P0_REPORT.json") if (BASE / "P0_REPORT.json").exists() else summarize()
    ART.mkdir(parents=True, exist_ok=True)
    dest = ART / "p0_completion_20260915_ALL_DATA.tar.xz"
    files = selected_files()
    forbidden = [p for p in files if re.search(r"(^|/)[^/]*(key|secret|credential)[^/]*$", str(p), re.I) or p.suffix.lower() in {".env", ".pem"}]
    if forbidden:
        raise RuntimeError("credential-like file selected: " + ", ".join(str(x.relative_to(ROOT)) for x in forbidden))
    manifest = {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha(p)} for p in files}
    payload = json.dumps({"lossless": True, "p0_only": True, "files": manifest}, ensure_ascii=False, indent=2).encode()
    with tarfile.open(dest, "w:xz", preset=6) as tf:
        for p in files:
            tf.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        info = tarfile.TarInfo("FILE_MANIFEST.json"); info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    with tarfile.open(dest, "r:xz") as tf:
        for rel, expected in manifest.items():
            data = tf.extractfile(tf.getmember(rel)).read()
            if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
                raise RuntimeError("bundle verification failed: " + rel)
    verification = {
        "archive": str(dest), "bytes": dest.stat().st_size, "sha256": sha(dest),
        "source_files": len(files), "within_100MB": dest.stat().st_size <= 100_000_000,
        "credentials_included": False, "lossless": True, "p0_only": True,
        "suite_status": result.get("status"),
    }
    save(BASE / "P0_bundle_verification.json", verification)
    return verification


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["report", "package", "all"])
    args = ap.parse_args()
    if args.command in {"report", "all"}:
        print(json.dumps(summarize(), ensure_ascii=False, indent=2))
    if args.command in {"package", "all"}:
        print(json.dumps(package(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
