#!/usr/bin/env python3
"""Run GPT-5.1 EvolveMem/SG memory evaluation on MemBench LowLevel-504.

The initial memory file may have been extracted by another model.  This
wrapper deliberately keeps that file frozen and only routes new configuration,
answer, locator, and targeted-extraction calls through the selected model.
The configuration-evolution phase is run separately with ``run_benchmark.py``;
this script consumes its frozen ``evolution_summary.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


DATA_DEFAULT = ROOT / "data/membench/lowlevel504/MemData"
MEMORIES_DEFAULT = ROOT / "data/membench/extracted_memories_lowlevel504.json"
EMBED_DEFAULT = ROOT / "model/embedding"
KEY_DEFAULT = ROOT / "gpt_key.yaml"


def full_system_out_for_seed(output_dir: Path, seed: int) -> Path:
    """Return the parent root expected by the generic memory-phase runner."""
    output_dir = output_dir.expanduser().resolve()
    seed_name = f"seed_{seed}"
    return output_dir.parent if output_dir.name == seed_name else output_dir


def sha256(path: Path) -> str:
    """Hash a file or directory deterministically without following links."""
    digest = hashlib.sha256()
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if not child.is_file() or child.is_symlink():
                continue
            digest.update(str(child.relative_to(path)).encode("utf-8"))
            digest.update(b"\0")
            with child.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        return digest.hexdigest()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config-summary", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=DATA_DEFAULT)
    parser.add_argument("--base-memories", type=Path, default=MEMORIES_DEFAULT)
    parser.add_argument("--embed-model", type=Path, default=EMBED_DEFAULT)
    parser.add_argument("--key-file", type=Path, default=KEY_DEFAULT)
    parser.add_argument("--model", default="gpt-5.1")
    parser.add_argument("--seed", type=int, default=20260915)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--locator-concurrency", type=int, default=32)
    parser.add_argument("--extraction-concurrency", type=int, default=32)
    parser.add_argument("--extraction-batch-size", type=int, default=8)
    parser.add_argument("--memory-rounds", type=int, default=3)
    parser.add_argument("--resume-from-round", type=int, default=0)
    parser.add_argument("--force-all-rounds", action="store_true")
    parser.add_argument(
        "--no-shadow",
        action="store_true",
        help="compare each SG candidate directly with the previous committed pass",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = args.output_dir.expanduser().resolve()
    data = args.data.expanduser().resolve()
    memories_path = args.base_memories.expanduser().resolve()
    embed_model = args.embed_model.expanduser().resolve()
    key_file = args.key_file.expanduser().resolve()
    config_summary_path = (
        args.config_summary.expanduser().resolve()
        if args.config_summary is not None
        else out / "native_config_loop" / "evolution_summary.json"
    )

    required = [data, memories_path, embed_model, key_file, config_summary_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("missing required input(s): " + ", ".join(missing))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        stream=sys.stdout,
        force=True,
    )

    # Imports are delayed so --help and input validation stay lightweight.
    from sentence_transformers import SentenceTransformer

    import run_frozen_memory_mechanism_ablation as memory_loop
    import run_membench28_qwen_sg as membench_sg
    import run_evolvemem2_multiseed as full_system
    from evolvemem.benchmarks import MemBenchAdapter
    from evolvemem.multi_retriever import RetrievalConfig
    from run_benchmark import _merge_samples_for_evolution, _load_key_config

    config_summary = json.loads(config_summary_path.read_text(encoding="utf-8"))
    allowed = set(RetrievalConfig.__dataclass_fields__)
    final_config = {
        key: value
        for key, value in config_summary["final_config"].items()
        if key in allowed
    }
    RetrievalConfig(**final_config)

    adapter = MemBenchAdapter(category_hints=True)
    samples = adapter.load(str(data), agent="FirstAgent")
    sessions, qa_items = _merge_samples_for_evolution(samples)
    if len(samples) != 504 or len(qa_items) != 504:
        raise RuntimeError(
            f"expected LowLevel-504 (samples=504, qa=504), "
            f"got samples={len(samples)}, qa={len(qa_items)}"
        )

    base_memories = json.loads(memories_path.read_text(encoding="utf-8"))
    memory_sample_ids = {
        str(memory.get("session_id") or "").split("::", 1)[0]
        for memory in base_memories
    }
    qa_sample_ids = {str(qa["_sample_id"]) for qa in qa_items}
    if memory_sample_ids != qa_sample_ids:
        missing_memory = sorted(qa_sample_ids - memory_sample_ids)[:10]
        extra_memory = sorted(memory_sample_ids - qa_sample_ids)[:10]
        raise RuntimeError(
            "memory/sample isolation mismatch; "
            f"missing_memory_samples={missing_memory}, "
            f"extra_memory_samples={extra_memory}"
        )

    key_cfg = dict(_load_key_config(str(key_file)))
    if not key_cfg.get("api_key") or not key_cfg.get("base_url"):
        raise RuntimeError("key file lacks api_key or base_url")

    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "GPT-5.1 MemBench LowLevel-504 EvolveMem plus SG",
        "model": args.model,
        "seed": args.seed,
        "data": str(data),
        "data_sha256": sha256(data),
        "base_memories": str(memories_path),
        "base_memory_sha256": sha256(memories_path),
        "base_memory_count": len(base_memories),
        "samples": len(samples),
        "queries": len(qa_items),
        "config_summary": str(config_summary_path),
        "config_summary_sha256": sha256(config_summary_path),
        "embed_model": str(embed_model),
        "embed_model_sha256": sha256(embed_model) if embed_model.is_file() else None,
        "key_file": str(key_file),
        "api_key_present": bool(key_cfg.get("api_key")),
        "temperature": 0.0,
        "reasoning_effort": args.reasoning_effort,
        "api_concurrency": args.concurrency,
        "locator_concurrency": args.locator_concurrency,
        "extraction_concurrency": args.extraction_concurrency,
        "extraction_batch_size": args.extraction_batch_size,
        "memory_rounds": args.memory_rounds,
        "resume_from_round": args.resume_from_round,
        "force_all_rounds": args.force_all_rounds,
        "shadow_passes": not args.no_shadow,
        "comparison_protocol": (
            "same-round-no-change-shadow"
            if not args.no_shadow else "direct-candidate-minus-previous-committed"
        ),
        "initial_memory_provenance": "Qwen-built frozen memory; no initial re-extraction",
        "arms": {
            "EvolveMem": "frozen-config baseline before SG additions",
            "Ours": "same baseline plus promoted query-scoped SG additions",
        },
        "cache_policy": "provider prefix cache allowed; no local answer replay",
    }
    write_json(out / "manifest.json", manifest)
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    # Reuse the generic memory-phase implementation, replacing only the
    # evaluator with the MemBench adapter-aware version.
    memory_loop.DATA = data
    memory_loop.SEED = args.seed
    memory_loop.NAMESPACE = f"membench-lowlevel504-gpt51-seed-{args.seed}"
    memory_loop.MODEL = args.model
    memory_loop.KEY_FILE = key_file
    memory_loop.REASONING_EFFORT = args.reasoning_effort
    memory_loop.evaluate = membench_sg.evaluate_membench
    membench_sg.DATA = data
    membench_sg.BASE_MEMORIES = memories_path
    membench_sg.MODEL = args.model
    membench_sg.SEED = args.seed
    full_system.OUT = full_system_out_for_seed(out, args.seed)
    full_system.BASE_MEMORIES = memories_path

    embedder = SentenceTransformer(str(embed_model), device="cpu")
    started = time.time()
    status = full_system.memory_phase(
        seed=args.seed,
        final_config=final_config,
        config_summary=config_summary,
        qa_items=qa_items,
        sessions=sessions,
        base_memories=base_memories,
        embedder=embedder,
        concurrency=args.concurrency,
        locator_concurrency=args.locator_concurrency,
        extraction_concurrency=args.extraction_concurrency,
        extraction_batch_size=args.extraction_batch_size,
        max_memory_rounds=args.memory_rounds,
        model=args.model,
        key_file=key_file,
        reasoning_effort=args.reasoning_effort,
        use_shadow=not args.no_shadow,
        resume_from_round=args.resume_from_round,
        force_all_rounds=args.force_all_rounds,
    )
    status["dataset"] = "MemBench FirstAgent LowLevel-504"
    status["elapsed_seconds_wrapper"] = time.time() - started
    write_json(out / "status.json", status)
    print(json.dumps(status, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
