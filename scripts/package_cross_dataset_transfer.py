#!/usr/bin/env python3
"""Create lossless, credential-free bundles for the Table-6 transfer runs.

The project requires every completed experiment to have a reproducible data
bundle no larger than 100,000,000 bytes.  This script packages the evaluator
outputs (including embedded prompt/response trajectories), the exact target
inputs and SG memory snapshot, source configuration/provenance metadata, and
the code files whose hashes are recorded by the evaluator.  API key files are
never accepted as inputs and are rejected if they would otherwise be added.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
MAX_ARCHIVE_BYTES = 100_000_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_file():
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    raise ValueError(f"expected a regular file: {path}")


def safe_path(path: Path) -> None:
    forbidden = {
        "openai_key.yaml",
        "gpt_key.yaml",
        "api_key.yaml",
        ".env",
        ".env.local",
    }
    if path.name in forbidden or path.name.lower().endswith("_key.yaml"):
        raise RuntimeError(f"refusing to package credential-looking file: {path}")


def add_file(entries: dict[str, Path], arcname: str, path: Path) -> None:
    path = path.expanduser().resolve()
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(path)
    safe_path(path)
    if arcname in entries and entries[arcname] != path:
        raise RuntimeError(f"archive name collision: {arcname}")
    entries[arcname] = path


def add_tree(entries: dict[str, Path], arc_prefix: str, tree: Path) -> None:
    tree = tree.expanduser().resolve()
    if not tree.exists() or not tree.is_dir():
        raise FileNotFoundError(tree)
    for path in sorted(tree.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"refusing to package symlink: {path}")
        if path.is_file():
            rel = path.relative_to(tree).as_posix()
            add_file(entries, f"{arc_prefix.rstrip('/')}/{rel}", path)


def add_output(entries: dict[str, Path], output_dir: Path) -> None:
    add_tree(entries, "result", output_dir)


def code_files() -> list[Path]:
    relative = [
        "scripts/transfer/__init__.py",
        "scripts/transfer/README.md",
        "scripts/transfer/transfer.py",
        "scripts/transfer/run_cross_dataset.py",
        "scripts/package_cross_dataset_transfer.py",
        "evolvemem/api_cache.py",
        "evolvemem/benchmarks/base.py",
        "evolvemem/benchmarks/locomo.py",
        "evolvemem/benchmarks/membench.py",
        "evolvemem/evolution.py",
        "evolvemem/multi_retriever.py",
        "run_benchmark.py",
        "AGENTS.md",
    ]
    optional = ["README.md", "requirements.txt", "pyproject.toml"]
    paths = [ROOT / rel for rel in relative if (ROOT / rel).is_file()]
    paths.extend(ROOT / rel for rel in optional if (ROOT / rel).is_file())
    return paths


def git_metadata() -> dict[str, object]:
    def run(*args: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {
        "commit": run("rev-parse", "HEAD"),
        "worktree_status": run("status", "--short"),
    }


def specs() -> dict[str, dict[str, object]]:
    locomo_source = (
        ROOT
        / "exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/"
        / "seed_20260904"
    )
    membench_source = (
        ROOT
        / "exp/main result/membench/qwen3.6-flash/lowlevel504/"
        / "membench_lowlevel504_qwen_evolvemem2_rollout3/seed_20260908"
    )
    return {
        "qwen_locomo_to_membench": {
            "output": ROOT / "exp/cross_dataset/qwen_locomo_to_membench",
            "source_config": locomo_source / "memory_evolution/manifest.json",
            "source_run": locomo_source,
            "target_data": ROOT / "data/membench/lowlevel504/MemData",
            "target_memory": membench_source / "memory_evolution/round_2_committed_memories.json",
            "target_memory_source_run": membench_source,
            "description": "LoCoMo retrieval+harness -> MemBench evaluation with target three-round SG memory",
        },
        "qwen_membench_to_locomo": {
            "output": ROOT / "exp/cross_dataset/qwen_membench_to_locomo",
            "source_config": membench_source / "memory_evolution/manifest.json",
            "source_run": membench_source,
            "target_data": ROOT / "data/locomo10.json",
            "target_memory": locomo_source / "memory_evolution/round_3_committed_memories.json",
            "target_memory_source_run": locomo_source,
            "description": "MemBench retrieval+harness -> LoCoMo evaluation with target three-round SG memory",
        },
    }


def build_entries(spec: dict[str, object]) -> tuple[dict[str, Path], dict[str, object]]:
    entries: dict[str, Path] = {}
    output = Path(spec["output"])
    source_config = Path(spec["source_config"])
    source_run = Path(spec["source_run"])
    target_data = Path(spec["target_data"])
    target_memory = Path(spec["target_memory"])
    target_memory_source_run = Path(spec["target_memory_source_run"])

    add_output(entries, output)
    add_file(entries, "source/source_config_manifest.json", source_config)
    # Include only small source-run provenance files; raw source trajectories
    # are not needed to replay this frozen transfer and would duplicate the
    # exact trajectories already retained in result/query_results.jsonl.
    add_file(entries, "source/source_run_memory_evolution_manifest.json", source_config)
    for name in ["status.json", "round_1_decision.json", "round_2_decision.json", "round_3_decision.json"]:
        candidate = source_run / "memory_evolution" / name
        if candidate.exists():
            add_file(entries, f"source/{name}", candidate)

    if target_data.is_dir():
        add_tree(entries, "inputs/target_data", target_data)
    else:
        add_file(entries, "inputs/target_data" + target_data.suffix, target_data)
    add_file(entries, "inputs/target_memory.json", target_memory)
    for name in ["status.json", "round_1_decision.json", "round_2_decision.json", "round_3_decision.json"]:
        candidate = target_memory_source_run / "memory_evolution" / name
        if candidate.exists():
            add_file(entries, f"inputs/target_memory_provenance/{name}", candidate)

    for path in code_files():
        add_file(entries, f"code/{path.relative_to(ROOT).as_posix()}", path)

    file_records = []
    for arcname, path in sorted(entries.items()):
        file_records.append({
            "path": arcname,
            "source_path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    metadata = {
        "schema_version": 1,
        "created_at_unix": time.time(),
        "description": spec["description"],
        "protocol": "cross_dataset_source_harness_target_sg_memory",
        "credential_policy": "No API key or credential file is included; prompt/response trajectories are retained in result/query_results.jsonl.",
        "git": git_metadata(),
        "files": file_records,
    }
    return entries, metadata


def write_bundle(name: str, spec: dict[str, object], out_dir: Path) -> dict[str, object]:
    entries, metadata = build_entries(spec)
    archive = out_dir / f"{name}_ALL_DATA.tar.xz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    manifest_bytes = json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    with tarfile.open(archive, "w:xz", preset=6) as tar:
        info = tarfile.TarInfo("BUNDLE_MANIFEST.json")
        info.size = len(manifest_bytes)
        info.mtime = 0
        tar.addfile(info, io.BytesIO(manifest_bytes))
        for arcname, path in sorted(entries.items()):
            tar.add(str(path), arcname=arcname, recursive=False)

    # Re-open and verify every member against the pre-archive source hash.
    with tarfile.open(archive, "r:xz") as tar:
        member_names = set(tar.getnames())
        expected_names = {"BUNDLE_MANIFEST.json", *entries}
        if member_names != expected_names:
            raise RuntimeError(f"archive member mismatch for {name}")
        loaded = json.loads(tar.extractfile("BUNDLE_MANIFEST.json").read())
        by_name = {row["path"]: row for row in loaded["files"]}
        for arcname, source in entries.items():
            payload = tar.extractfile(arcname).read()
            if len(payload) != source.stat().st_size:
                raise RuntimeError(f"size mismatch for {name}:{arcname}")
            if hashlib.sha256(payload).hexdigest() != by_name[arcname]["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch for {name}:{arcname}")

    archive_sha = sha256(archive)
    report = {
        "archive": str(archive),
        "bytes": archive.stat().st_size,
        "within_100MB": archive.stat().st_size <= MAX_ARCHIVE_BYTES,
        "sha256": archive_sha,
        "verified_files": len(entries),
        "verification": "all archive members verified against SHA-256; credential policy checked",
    }
    if not report["within_100MB"]:
        raise RuntimeError(
            f"{archive} exceeds the 100,000,000-byte limit; no files were silently removed"
        )
    report_path = out_dir / f"{name}_bundle_verification.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", choices=sorted(specs()), action="append")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts/experiment_bundles",
    )
    args = parser.parse_args()
    selected = args.name or sorted(specs())
    all_specs = specs()
    reports = [write_bundle(name, all_specs[name], args.output_dir.expanduser().resolve()) for name in selected]
    print(json.dumps(reports, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
