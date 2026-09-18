#!/usr/bin/env python3
"""Package the zero-call three-setting replay with its exact inputs.

The full rollout directories contain provider logs and snapshots that are not
read by the replay.  We include every eval.jsonl and summary.json that the
replay reads, the replay program, and a hash manifest; this keeps the bundle
lossless for the reported computation while remaining comfortably below the
project's 100 MB artifact limit.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
OUT = ROOT / "experiments/coevo_qa300/experience_setting_replay_20260914"
RUNS = [
    ROOT / "experiments/coevo_qa300/experience_agent_online_20260914",
    ROOT / "experiments/coevo_qa300/experience_agent_rollout_v2_seed_20260911",
    ROOT / "experiments/coevo_qa300/experience_agent_rollout_v2_seed_20260912",
]
REPLAY = ROOT / "scripts/coevo_qa300/replay_experience_setting_policies.py"
DEST = ROOT / "artifacts/experiment_bundles/coevo_qa300_experience_setting_replay_20260914_ALL_DATA.tar.xz"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_bytes(tar: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    tar.addfile(info, io.BytesIO(payload))


def main() -> None:
    files = [
        OUT / "REPORT.json",
        OUT / "REPORT.md",
        REPLAY,
    ]
    for run in RUNS:
        files.extend(sorted((run / "rounds").glob("r*/eval.jsonl")))
        files.extend(sorted((run / "rounds").glob("r*/summary.json")))
    files = sorted({path.resolve() for path in files})
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing bundle inputs: " + ", ".join(missing))
    manifest = {
        str(path.relative_to(ROOT)): {
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in files
    }
    metadata = {
        "schema": "experience_setting_replay_bundle_v1",
        "provider_calls": 0,
        "lossless_for_replay_inputs": True,
        "included": "REPORT files, replay script, and every eval.jsonl/summary.json consumed by the replay",
        "omitted": "unread provider payloads, memory snapshots, and console logs from source rollouts",
        "source_rollouts": [str(path) for path in RUNS],
    }
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(DEST, "w:xz", preset=6) as tar:
        for path in files:
            tar.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
        add_bytes(tar, "BUNDLE_README.json", json.dumps(metadata, indent=2).encode())
        add_bytes(tar, "FILE_MANIFEST.json", json.dumps(manifest, indent=2, sort_keys=True).encode())
    result = {
        "archive": str(DEST),
        "bytes": DEST.stat().st_size,
        "sha256": sha256(DEST),
        "verified_files": len(files),
        "within_100MB": DEST.stat().st_size < 100_000_000,
        "credentials_included": False,
        "provider_calls": 0,
    }
    (OUT / "bundle_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["within_100MB"]:
        raise SystemExit("bundle exceeds 100 MB")


if __name__ == "__main__":
    main()
