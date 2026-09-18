#!/usr/bin/env python3
"""Stream all frozen-global experiment artifacts into one JSONL file."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("exp/cluster-routed")
OUTPUT = ROOT / "frozen_global_3rollout_all_data.jsonl"
RUNS = [ROOT / f"frozen_global_repeat{i}" for i in range(1, 4)]
INPUTS = ROOT / "frozen_inputs"
EXTRA = [ROOT / "frozen_global_3rollout_report.json", ROOT / "frozen_global_3rollout_report.md"]

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def emit(f, value: dict) -> None:
    f.write(json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":")) + "\n")

def bundle(f, path: Path, run_id: str, base: Path) -> tuple[int, int]:
    name = str(path.relative_to(base))
    sha = digest(path)
    emit(f, {"record_type": "artifact_start", "run_id": run_id, "artifact": name, "source_sha256": sha})
    records = 0
    if path.suffix.lower() == ".json":
        emit(f, {"record_type": "artifact_json", "run_id": run_id, "artifact": name, "data": json.loads(path.read_text(encoding="utf-8"))})
        records = 1
    elif path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as source:
            for index, line in enumerate(source):
                if line.strip():
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        data = line.rstrip("\n")
                    emit(f, {"record_type": "artifact_record", "run_id": run_id, "artifact": name, "line_index": index, "data": data})
                    records += 1
    else:
        emit(f, {"record_type": "artifact_text", "run_id": run_id, "artifact": name, "data": path.read_text(encoding="utf-8", errors="replace")})
        records = 1
    emit(f, {"record_type": "artifact_end", "run_id": run_id, "artifact": name, "records": records, "source_sha256": sha})
    return 1, records

def main() -> None:
    files = records = 0
    with OUTPUT.open("w", encoding="utf-8") as out:
        emit(out, {"record_type": "bundle_header", "schema_version": 1, "description": "All data for frozen-global 3-rollout experiment"})
        for run in RUNS:
            for path in sorted(p for p in run.rglob("*") if p.is_file()):
                a, b = bundle(out, path, run.name, run); files += a; records += b
        for path in sorted(INPUTS.glob("*.json")):
            a, b = bundle(out, path, "frozen_inputs", INPUTS); files += a; records += b
        for path in EXTRA:
            if path.exists():
                a, b = bundle(out, path, "aggregate", ROOT); files += a; records += b
        emit(out, {"record_type": "bundle_footer", "files": files, "records": records})
    print(json.dumps({"output": str(OUTPUT), "files": files, "records": records, "bytes": OUTPUT.stat().st_size, "sha256": digest(OUTPUT)}, indent=2))

if __name__ == "__main__":
    main()
