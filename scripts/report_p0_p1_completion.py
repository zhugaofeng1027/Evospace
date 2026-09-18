#!/usr/bin/env python3
"""Build a machine-readable status table for the P0/P1 completion suite."""
from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
BASE = ROOT / "experiments/p0_p1_completion_20260915"
ART = ROOT / "artifacts/experiment_bundles"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(path: Path):
    return json.loads(path.read_text())


def status(path: Path) -> str:
    p = path / "status.json"
    if p.exists():
        return str(load(p).get("status"))
    if (path / "REPORT.json").exists():
        return str(load(path / "REPORT.json").get("status", "completed"))
    return "missing"


def bundle(name: str, source: Path) -> dict:
    ART.mkdir(parents=True, exist_ok=True)
    dest = ART / f"p0_p1_{name}_ALL_DATA.tar.xz"
    files = [p for p in sorted(source.rglob("*")) if p.is_file() and ".DS_Store" not in p.name]
    manifest = {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha(p)} for p in files}
    with tarfile.open(dest, "w:xz", preset=6) as tf:
        for p in files:
            tf.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        payload = json.dumps({"source": str(source), "lossless": True, "files": manifest}, indent=2, sort_keys=True).encode()
        import io
        info = tarfile.TarInfo("FILE_MANIFEST.json"); info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    # Verify every archived regular file against its source hash.
    with tarfile.open(dest, "r:xz") as tf:
        listed = {m.name for m in tf.getmembers() if m.isfile()}
        for rel, expected in manifest.items():
            member = tf.getmember(rel)
            data = tf.extractfile(member).read()
            if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
                raise RuntimeError(f"bundle verification failed: {rel}")
    result = {"archive": str(dest), "bytes": dest.stat().st_size, "sha256": sha(dest), "source_files": len(files),
              "within_100MB": dest.stat().st_size <= 100_000_000, "credentials_included": False}
    (source / "bundle_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    blocks = {
        "p0_a_fair_strategy": BASE / "fair_strategy",
        "p0_b_experience_setting": BASE / "experience_setting",
        "p0_c_transfer": BASE / "transfer",
        "p1_a_judge_swap": BASE / "judge_swap",
        "p1_b_fresh_safety_invalid_attempt": BASE / "fresh_safety",
        "p1_b_fresh_safety": BASE / "fresh_safety_v2",
        "p1_c_rejection_history": BASE / "rejection_history",
    }
    records = {}
    for name, path in blocks.items():
        records[name] = {"path": str(path), "status": status(path), "exists": path.exists()}
        report = path / "REPORT.json"
        if report.exists():
            records[name]["report"] = load(report)
    output = {"suite": "p0_p1_completion_20260915", "blocks": records}
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "SUITE_STATUS.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    lines = ["# P0/P1 completion suite status", "", "| Block | Status |", "|---|---|"]
    for name, rec in records.items():
        lines.append(f"| {name} | {rec['status']} |")
    (BASE / "SUITE_STATUS.md").write_text("\n".join(lines) + "\n")
    # Bundle only blocks that have at least a freeze manifest/report; missing
    # transfer is reported rather than silently fabricated.
    bundles = {}
    for name, path in blocks.items():
        if path.exists() and any(path.rglob("freeze_manifest.json")):
            bundles[name] = bundle(name, path)
    output["bundles"] = bundles
    (BASE / "SUITE_STATUS.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"blocks": {k: v["status"] for k, v in records.items()}, "bundles": bundles}, indent=2))


if __name__ == "__main__": main()
