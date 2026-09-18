#!/usr/bin/env python3
"""Create and verify the complete GPT-5.1 MemBench-504 experiment archive."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
RUN = ROOT / "exp/gpt51/membench/lowlevel504/seed_20260915"
FROZEN_CONFIG = (
    ROOT
    / "exp/main result/membench/qwen3.6-flash/lowlevel504/"
    "membench_lowlevel504_qwen_evolvemem2_rollout1/"
    "native_config_loop/evolution_summary.json"
)
OUTPUT = (
    ROOT
    / "artifacts/experiment_bundles/"
    "gpt51_membench_lowlevel504_evolvemem_vs_ours_"
    "seed_20260915_ALL_DATA.tar.xz"
)
SIZE_LIMIT = 100_000_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selected_files() -> list[Path]:
    files = {path for path in RUN.rglob("*") if path.is_file()}
    files.update(
        path
        for path in (ROOT / "data/membench/lowlevel504").rglob("*")
        if path.is_file()
    )
    files.add(ROOT / "data/membench/extracted_memories_lowlevel504.json")
    files.add(FROZEN_CONFIG)
    files.update((ROOT / "evolvemem").rglob("*.py"))
    files.update(
        {
            ROOT / "AGENTS.md",
            ROOT / "pyproject.toml",
            ROOT / "requirements.txt",
            ROOT / "run_benchmark.py",
            ROOT / "scripts/run_membench504_gpt51_sg.py",
            ROOT / "scripts/run_evolvemem2_multiseed.py",
            ROOT / "scripts/launch_gpt51_membench504_sg_guard.sh",
            ROOT / "scripts/package_gpt51_membench504_sg.py",
            ROOT / "tests/test_scoped_delivery.py",
            ROOT / "tests/test_query_scoped_memory_retrieval.py",
        }
    )
    missing = sorted(path for path in files if not path.is_file())
    if missing:
        raise FileNotFoundError(f"missing bundle inputs: {missing}")
    forbidden_names = {
        "gpt_key.yaml",
        "openai_key.yaml",
        ".env",
        ".env.local",
    }
    forbidden = sorted(path for path in files if path.name in forbidden_names)
    if forbidden:
        raise RuntimeError(f"credential files selected: {forbidden}")
    return sorted(files)


def main() -> None:
    files = selected_files()
    records = {
        str(path.relative_to(ROOT)): {
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in files
    }
    manifest = {
        "scope": (
            "Complete GPT-5.1 MemBench LowLevel-504 run data, including raw "
            "query trajectories, API attempt ledgers, successful and failed "
            "launch logs, source dataset, initial memories, frozen config, "
            "results, audits, and reproduction code."
        ),
        "credentials_excluded": [
            "gpt_key.yaml",
            "openai_key.yaml",
            ".env",
            ".env.local",
        ],
        "files": records,
    }
    manifest_bytes = json.dumps(
        manifest, ensure_ascii=False, indent=2, sort_keys=True
    ).encode("utf-8")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(OUTPUT, "w:xz", preset=9) as archive:
        for path in files:
            archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
        info = tarfile.TarInfo("BUNDLE_MANIFEST.json")
        info.size = len(manifest_bytes)
        archive.addfile(info, io.BytesIO(manifest_bytes))

    if OUTPUT.stat().st_size > SIZE_LIMIT:
        raise RuntimeError(
            f"complete archive is {OUTPUT.stat().st_size} bytes, above {SIZE_LIMIT}; "
            "no data was omitted"
        )

    with tarfile.open(OUTPUT, "r:xz") as archive:
        names = {member.name for member in archive.getmembers()}
        expected_names = set(records) | {"BUNDLE_MANIFEST.json"}
        if names != expected_names:
            raise RuntimeError("archive member set does not match manifest")
        embedded = json.loads(archive.extractfile("BUNDLE_MANIFEST.json").read())
        if embedded != manifest:
            raise RuntimeError("embedded manifest does not match source manifest")
        for name, record in records.items():
            payload = archive.extractfile(name).read()
            if len(payload) != record["bytes"]:
                raise RuntimeError(f"archive size mismatch: {name}")
            if hashlib.sha256(payload).hexdigest() != record["sha256"]:
                raise RuntimeError(f"archive SHA-256 mismatch: {name}")

    archive_sha256 = sha256(OUTPUT)
    checksum_path = OUTPUT.with_suffix(OUTPUT.suffix + ".sha256")
    checksum_path.write_text(
        f"{archive_sha256}  {OUTPUT.name}\n", encoding="ascii"
    )
    result = {
        "archive": str(OUTPUT),
        "bytes": OUTPUT.stat().st_size,
        "within_100MB": True,
        "sha256": archive_sha256,
        "checksum_file": str(checksum_path),
        "verified_files": len(records),
        "verification": "member set, byte size, and SHA-256 verified",
    }
    result_path = OUTPUT.with_suffix(OUTPUT.suffix + ".result.json")
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
