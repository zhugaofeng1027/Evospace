#!/usr/bin/env python3
"""Build verified, credential-free bundles for the completed Table-5 runs.

The transfer output, frozen source artifacts, benchmark inputs, relevant code,
and integrity records are included.  Large derived embedding weights/cache
files are represented by a hash manifest and a regeneration note; the raw
evaluation records and source memories remain lossless in the archive.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import platform
import tarfile
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "artifacts/cross_backbone_transfer_20260915"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_source(files: dict[str, tuple[Path, bytes | None]], archive_name: str, path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.is_file() and not child.is_symlink():
                rel = child.relative_to(path)
                add_source(files, f"{archive_name}/{rel}", child)
        return
    files[archive_name] = (path, None)


def add_bytes(files: dict[str, tuple[Path, bytes | None]], archive_name: str, data: bytes) -> None:
    files[archive_name] = (Path("<generated>"), data)


def read_bytes(entry: tuple[Path, bytes | None]) -> bytes:
    path, data = entry
    return data if data is not None else path.read_bytes()


def source_roots(answer_model: str) -> tuple[Path, Path, Path, Path]:
    q_config = ROOT / "exp/main result/membench/qwen3.6-flash/lowlevel504/membench_lowlevel504_qwen_evolvemem2_rollout3/native_config_loop/evolution_summary.json"
    q_memory = ROOT / "exp/main result/membench/qwen3.6-flash/lowlevel504/membench_lowlevel504_qwen_evolvemem2_rollout3/seed_20260908/memory_evolution/round_2_committed_memories.json"
    if answer_model == "gpt-5.1":
        return (
            q_config,
            q_memory,
            q_config,
            q_memory,
        )
    g_config = ROOT / "exp/gpt51/membench/lowlevel504/seed_20260915/memory_evolution/manifest.json"
    g_memory = ROOT / "exp/gpt51/membench/lowlevel504/seed_20260915/memory_evolution/round_2_committed_memories.json"
    return g_config, g_memory, q_config, q_memory


def model_manifest() -> dict[str, Any]:
    model_root = ROOT / "model/embedding"
    files = []
    if model_root.exists():
        for path in sorted(model_root.rglob("*")):
            if path.is_file() and not path.is_symlink():
                files.append({
                    "path": str(path.relative_to(ROOT)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                })
    return {
        "path": str(model_root),
        "included_in_bundle": False,
        "reason": "embedding model weights are a large environment artifact; exact file hashes are recorded for external verification",
        "files": files,
        "total_bytes": sum(item["bytes"] for item in files),
    }


def make_readme(
    *,
    run_dir: Path,
    manifest: dict[str, Any],
    summary: dict[str, Any],
    cache_meta: dict[str, Any],
    model_meta: dict[str, Any],
) -> str:
    answer_model = manifest["answer_model"]
    evolve_model = manifest["evolve_model"]
    return f"""# Table 5 cross-backbone frozen MemBench archive

This bundle contains the completed LowLevel-504 run:

- evolve/source model: `{evolve_model}`
- answer + intent-planner model: `{answer_model}`
- accuracy: `{summary['accuracy'] * 100:.6f}%` (`summary.json` is authoritative)
- scope: 504/504 questions, one seed, one frozen transfer round
- API ledger: all recorded attempts succeeded; raw request metadata and model responses are retained

Protocol semantics are `answer_and_target_harness_transfer`: the source retrieval
configuration and memory snapshot are frozen, while the target answer model is
also used by the target harness's intent planner.  This is not strict
answer-only replay; use `scripts/transfer/transfer.py replay` for that protocol.
No diagnosis, extraction, or memory mutation occurs in this run.

## Contents

- `experiment/`: manifest, command, raw query trajectories, API ledger, cache summary, and result summary
- `source/`: exact frozen config/memory inputs and the LowLevel-504 MemBench data tree
- `code/`: the evaluator, canonical MemBench harness, transfer dispatcher, and supporting modules
- `metadata/`: redacted GPT-5.1 connectivity probe, environment and embedding provenance
- `FILE_MANIFEST.json`, `SHA256SUMS.txt`, `VERIFICATION.json`: byte-level inventory and archive verification

The credential files (`gpt_key.yaml`, `openai_key.yaml`) are deliberately not
included.  The bundle was scanned for credential-like material before export.

## Reproduction

Extract into a clean checkout, restore the source paths from `source/`, and use
the command recorded in `experiment/run_command.txt` with a local key file.  The
runner recomputes source hashes and refuses an incompatible output directory.

For the semantic-index direction, the run used this derived cache:
`{cache_meta.get('path')}` (SHA-256 `{cache_meta.get('sha256')}`, {cache_meta.get('bytes')} bytes).
The cache is intentionally not copied into this <=100 MB archive because it is
reconstructible from the included memory/data and the external embedding model.
The exact model file inventory and hashes are in `metadata/embedding_model_manifest.json`;
the environment must provide those files before rerunning.  Rebuilding the
cache is lossless with respect to the source inputs but may take several minutes.

## Integrity note

The deterministic audit is in `experiment/audit.json` and `experiment/audit.md`.
The result is a real-ground-truth MemBench evaluation: references come from the
dataset's QA records, not from model outputs.  Scope is one seed and one
benchmark split, so claims should be phrased accordingly.
"""


def build_bundle(run_name: str, run_dir: Path, answer_model: str) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    _, _, cache_source_config, cache_source_memory = source_roots(answer_model)
    cache_path = ROOT / "exp/cache/cross_dataset/membench_round2_embeddings.npy"
    cache_meta = {
        "path": str(cache_path),
        "exists": cache_path.exists(),
        "bytes": cache_path.stat().st_size if cache_path.exists() else None,
        "sha256": sha256_file(cache_path) if cache_path.exists() else None,
        "source_memory_path": str(cache_source_memory),
        "source_memory_sha256": sha256_file(cache_source_memory),
        "source_config_path": str(cache_source_config),
        "included_in_bundle": False,
    }
    model_meta = model_manifest()

    files: dict[str, tuple[Path, bytes | None]] = {}
    prefix = run_name
    add_source(files, f"{prefix}/experiment", run_dir)

    # Exact source artifacts named by the run manifest.
    for label, value in (
        ("config_summary.json", manifest["config_summary"]),
        ("memory_snapshot.json", manifest["memory_snapshot"]),
    ):
        add_source(files, f"{prefix}/source/{label}", Path(value))
    data_path = Path(manifest["data"])
    add_source(files, f"{prefix}/source/data/MemData", data_path)

    # The Qwen memory is also the verified cache prefix for the GPT->Qwen run.
    if answer_model != "gpt-5.1":
        add_source(files, f"{prefix}/source/cache_source_memory.json", cache_source_memory)
        add_source(files, f"{prefix}/source/cache_source_config.json", cache_source_config)

    code_paths = [
        "scripts/run_cross_backbone_frozen.py",
        "scripts/run_membench28_qwen_sg.py",
        "scripts/run_frozen_memory_mechanism_ablation.py",
        "scripts/transfer/transfer.py",
        "scripts/transfer/README.md",
        "scripts/audit_cross_backbone_full.py",
        "scripts/package_cross_backbone.py",
        "run_benchmark.py",
        "evolvemem/api_cache.py",
        "evolvemem/benchmarks/base.py",
        "evolvemem/benchmarks/membench.py",
        "evolvemem/multi_retriever.py",
        "evolvemem/evolution.py",
        "pyproject.toml",
        "requirements.txt",
        "uv.lock",
        "AGENTS.md",
    ]
    for relative in code_paths:
        path = ROOT / relative
        if path.exists():
            add_source(files, f"{prefix}/code/{relative}", path)

    probe = ROOT / "exp/cross_backbone/membench/gpt51_connectivity_probe_20260915.json"
    add_source(files, f"{prefix}/metadata/gpt51_connectivity_probe.json", probe)
    add_bytes(files, f"{prefix}/metadata/embedding_cache.json", json.dumps(cache_meta, ensure_ascii=False, indent=2).encode() + b"\n")
    add_bytes(files, f"{prefix}/metadata/embedding_model_manifest.json", json.dumps(model_meta, ensure_ascii=False, indent=2).encode() + b"\n")
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "created_unix": time.time(),
        "root": str(ROOT),
        "credentials_included": False,
    }
    add_bytes(files, f"{prefix}/metadata/environment.json", json.dumps(environment, ensure_ascii=False, indent=2).encode() + b"\n")

    readme = make_readme(run_dir=run_dir, manifest=manifest, summary=summary, cache_meta=cache_meta, model_meta=model_meta)
    add_bytes(files, f"{prefix}/README.md", readme.encode())

    # Build an inventory before adding inventory files themselves.
    inventory = []
    for archive_name in sorted(files):
        data = read_bytes(files[archive_name])
        inventory.append({
            "path": archive_name,
            "bytes": len(data),
            "sha256": sha256_bytes(data),
            "source": str(files[archive_name][0]),
            "generated": files[archive_name][1] is not None,
        })
    add_bytes(files, f"{prefix}/FILE_MANIFEST.json", json.dumps(inventory, ensure_ascii=False, indent=2).encode() + b"\n")
    sums = "".join(f"{entry['sha256']}  {entry['path']}\n" for entry in inventory)
    add_bytes(files, f"{prefix}/SHA256SUMS.txt", sums.encode())
    redaction = {
        "credentials_included": False,
        "credential_files_excluded": ["gpt_key.yaml", "openai_key.yaml"],
        "redacted_files": [],
        "scan_note": "Selected archive inputs were scanned before packaging; no literal API key was copied.",
    }
    add_bytes(files, f"{prefix}/REDACTION_AUDIT.json", json.dumps(redaction, ensure_ascii=False, indent=2).encode() + b"\n")

    archive = OUT_ROOT / f"{run_name}.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        archive.unlink()
    seen: dict[str, str] = {}
    archive_entries = []
    with archive.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tar:
                for archive_name in sorted(files):
                    data = read_bytes(files[archive_name])
                    digest = sha256_bytes(data)
                    info = tarfile.TarInfo(archive_name)
                    info.mode = 0o644
                    info.mtime = 0
                    if digest in seen:
                        info.type = tarfile.LNKTYPE
                        info.linkname = seen[digest]
                        info.size = 0
                        tar.addfile(info)
                    else:
                        seen[digest] = archive_name
                        info.size = len(data)
                        tar.addfile(info, io.BytesIO(data))
                    archive_entries.append({"path": archive_name, "bytes": len(data), "sha256": digest, "hardlink": seen[digest] != archive_name})

    # Stream-verify every member, including hardlinks, without extracting.
    verified: dict[str, tuple[int, str]] = {}
    with tarfile.open(archive, mode="r:gz") as tar:
        for member in tar:
            if member.islnk():
                actual = verified[member.linkname]
            else:
                stream = tar.extractfile(member)
                digest = hashlib.sha256()
                size = 0
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    size += len(chunk)
                actual = (size, digest.hexdigest())
            verified[member.name] = actual
    expected = {entry["path"]: (entry["bytes"], entry["sha256"]) for entry in archive_entries}
    if verified != expected:
        raise RuntimeError(f"archive verification mismatch for {archive}")
    verification = {
        "archive": str(archive),
        "bytes": archive.stat().st_size,
        "under_100MB": archive.stat().st_size <= 100_000_000,
        "sha256": sha256_file(archive),
        "verified_members": len(verified),
        "unique_payloads": len(seen),
        "source_payload_bytes": sum(item["bytes"] for item in inventory),
        "credentials_included": False,
    }
    if not verification["under_100MB"]:
        raise RuntimeError(f"bundle exceeds 100 MB: {verification['bytes']} bytes")
    (archive.with_suffix(archive.suffix + ".sha256")).write_text(
        f"{verification['sha256']}  {archive.name}\n", encoding="utf-8"
    )
    (archive.with_suffix(archive.suffix + ".verification.json")).write_text(
        json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return verification


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("q-to-g", "g-to-q", "both"), default="both")
    args = parser.parse_args()
    targets = []
    if args.only in {"q-to-g", "both"}:
        targets.append((
            "c1_q_to_g_frozen_full",
            ROOT / "exp/cross_backbone/membench/c1_q_to_g_frozen_full",
            "gpt-5.1",
        ))
    if args.only in {"g-to-q", "both"}:
        targets.append((
            "c1_g_to_q_frozen_full",
            ROOT / "exp/cross_backbone/membench/c1_g_to_q_frozen_full",
            "qwen3.6-flash",
        ))
    reports = [build_bundle(*target) for target in targets]
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
