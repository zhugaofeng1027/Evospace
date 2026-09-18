#!/usr/bin/env python3
"""Evaluate a frozen MemBench state with a different answer backbone.

This runner is deliberately *state-only*: it never diagnoses, extracts, or
updates a retrieval configuration or memory.  It reuses the project's normal
MemBench harness (including category hints, intent planning, isolated sample
indices, and query-scoped SG delivery) and changes only the runtime model.

The source configuration and memory snapshot must be supplied explicitly.  A
manifest records their hashes, the exact QA order, code hashes, and the target
model so a crossed cell cannot silently be mixed with another source run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shlex
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from evolvemem.multi_retriever import MultiViewIndex


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_tree(path: Path) -> str:
    """Hash a directory without including absolute paths or symlinks."""
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if not child.is_file() or child.is_symlink():
            continue
        digest.update(str(child.relative_to(path)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(child)))
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_memory_snapshot(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        rows = []
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_no} is not a JSON object")
                rows.append(value)
        return rows
    value = load_json(path)
    if isinstance(value, list) and all(isinstance(row, dict) for row in value):
        return value
    if isinstance(value, dict):
        for key in ("memories", "memory_snapshot", "data"):
            candidate = value.get(key)
            if isinstance(candidate, list) and all(
                isinstance(row, dict) for row in candidate
            ):
                return candidate
    raise ValueError(f"{path} is not a memory list or JSONL snapshot")


def build_fast_membench_indices(
    memories: list[dict[str, Any]],
    embedder: Any,
    *,
    query_scoped_targeting: bool,
    sample_ids: set[str] | None = None,
    embedding_cache: Path | None = None,
    embedding_cache_source_memory: Path | None = None,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Build isolated MemBench indices with at most one semantic encode pass.

    The historical SG helper calls ``SentenceTransformer.encode`` once per
    sample.  With 504 samples and a terminal GPT memory pool this repeats the
    same encoder setup hundreds of times and makes a frozen transfer smoke
    look hung.  We construct lexical/structured indices per sample, encode a
    single ordered pool, and attach the corresponding embedding slices.
    """
    selected = [
        memory for memory in memories
        if sample_ids is None
        or str(memory.get("session_id") or "").split("::", 1)[0] in sample_ids
    ]
    if not selected:
        raise ValueError("no memories remain after sample selection")
    grouped: dict[str, list[dict[str, Any]]] = {}
    positions: dict[str, list[int]] = {}
    for position, memory in enumerate(selected):
        sample_id = str(memory.get("session_id") or "").split("::", 1)[0]
        if not sample_id:
            raise ValueError("MemBench memory is missing a sample-prefixed session_id")
        grouped.setdefault(sample_id, []).append(memory)
        positions.setdefault(sample_id, []).append(position)

    all_embeddings = None
    embedding_cache_reused = 0
    embedding_cache_encoded = 0
    if embedder is not None:
        # MultiViewIndex owns the canonical embedding-text serialization; use
        # a no-embedder instance solely to avoid duplicating that formatting.
        text_index = MultiViewIndex(
            selected, None, query_scoped_targeting=query_scoped_targeting
        )
        if embedding_cache is not None:
            if embedding_cache_source_memory is None:
                raise ValueError(
                    "--embedding-cache requires --embedding-cache-source-memory"
                )
            import numpy as np

            cached = np.load(str(embedding_cache), mmap_mode="r")
            if cached.ndim != 2 or not cached.shape[0]:
                raise ValueError(f"invalid embedding cache shape: {cached.shape}")
            source_rows = load_memory_snapshot(embedding_cache_source_memory)
            source_active = [
                row for row in source_rows
                if str(row.get("status") or "active").lower() == "active"
            ]
            source_selected = [
                row for row in source_active
                if sample_ids is None
                or str(row.get("session_id") or "").split("::", 1)[0] in sample_ids
            ]
            source_index = MultiViewIndex(
                source_selected, None,
                query_scoped_targeting=query_scoped_targeting,
            )
            common = 0
            for source_text, target_text in zip(
                source_index.embed_texts, text_index.embed_texts
            ):
                if source_text != target_text:
                    break
                common += 1
            if common == 0 or cached.shape[0] < common:
                raise ValueError(
                    "embedding cache has no verified common prefix with target memory"
                )
            if cached.shape[1] <= 0:
                raise ValueError(f"invalid embedding dimension: {cached.shape}")
            all_embeddings = np.empty(
                (len(selected), cached.shape[1]), dtype=np.float32
            )
            all_embeddings[:common] = cached[:common]
            suffix = text_index.embed_texts[common:]
            if suffix:
                logging.getLogger("cross_backbone").info(
                    "Encoding %d target-only memories after reusing %d cached rows...",
                    len(suffix), common,
                )
                encoded = embedder.encode(
                    suffix,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                )
                if tuple(encoded.shape) != (len(suffix), cached.shape[1]):
                    raise ValueError(
                        "embedding model/cache dimension mismatch: "
                        f"encoded={getattr(encoded, 'shape', None)} cache={cached.shape}"
                    )
                all_embeddings[common:] = encoded
            embedding_cache_reused = common
            embedding_cache_encoded = len(suffix)
        else:
            logging.getLogger("cross_backbone").info(
                "Building one batched semantic index for %d memories...", len(selected)
            )
            all_embeddings = embedder.encode(
                text_index.embed_texts,
                show_progress_bar=False,
                normalize_embeddings=True,
            )

    indices: dict[str, Any] = {}
    for sample_id, sample_memories in grouped.items():
        item = MultiViewIndex(
            sample_memories,
            None,
            query_scoped_targeting=query_scoped_targeting,
        )
        if all_embeddings is not None:
            item.embedder = embedder
            item.embeddings = all_embeddings[positions[sample_id]]
        indices[sample_id] = item
    # Return counters separately so the evaluator's sample-id index mapping
    # remains free of sentinel keys.
    return indices, {
        "reused_rows": embedding_cache_reused,
        "encoded_rows": embedding_cache_encoded,
    }


def load_config(path: Path) -> dict[str, Any]:
    value = load_json(path)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    for key in ("frozen_config", "final_config", "config", "retrieval_config"):
        candidate = value.get(key)
        if isinstance(candidate, dict):
            return candidate
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=ROOT / "data/membench/lowlevel504/MemData")
    parser.add_argument("--config-summary", type=Path, required=True,
                        help="source evolution_summary.json or memory manifest.json")
    parser.add_argument("--memory-snapshot", type=Path, required=True,
                        help="source committed memory JSON/JSONL snapshot")
    parser.add_argument("--answer-model", required=True,
                        help="target answer model, e.g. qwen3.6-flash or gpt-5.1")
    parser.add_argument("--evolve-model", required=True,
                        help="model that produced the frozen state (metadata only)")
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--embed-model", type=Path,
                        default=ROOT / "model/embedding")
    parser.add_argument(
        "--embedding-cache", type=Path, default=None,
        help="optional .npy semantic embedding cache for a verified memory prefix",
    )
    parser.add_argument(
        "--embedding-cache-source-memory", type=Path, default=None,
        help="memory snapshot used to verify the embedding-cache row order",
    )
    parser.add_argument("--embedding-batch-size", type=int, default=256,
                        help="batch size used while building the frozen semantic index")
    parser.add_argument("--embedding-threads", type=int, default=4,
                        help="CPU torch threads for index construction")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260915)
    parser.add_argument("--api-concurrency", type=int, default=16)
    parser.add_argument("--max-qa", type=int, default=None,
                        help="deterministic prefix smoke cap; omit for all 504")
    parser.add_argument("--reasoning-effort", default=None,
                        choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"))
    parser.add_argument("--query-scoped", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="preserve target_qids scoped-memory delivery (default: true)")
    parser.add_argument("--force-embeddings", action="store_true",
                        help="build the embedding index even when config disables semantics")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        stream=sys.stdout,
        force=True,
    )

    data = args.data.expanduser().resolve()
    config_path = args.config_summary.expanduser().resolve()
    memory_path = args.memory_snapshot.expanduser().resolve()
    key_file = args.key_file.expanduser().resolve()
    embed_path = args.embed_model.expanduser().resolve()
    embedding_cache = (
        args.embedding_cache.expanduser().resolve()
        if args.embedding_cache else None
    )
    embedding_cache_source_memory = (
        args.embedding_cache_source_memory.expanduser().resolve()
        if args.embedding_cache_source_memory else None
    )
    out = args.output_dir.expanduser().resolve()
    required_paths = [data, config_path, memory_path, key_file]
    if embedding_cache is not None:
        required_paths.append(embedding_cache)
    if embedding_cache_source_memory is not None:
        required_paths.append(embedding_cache_source_memory)
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(path)
    if not data.is_dir():
        raise ValueError(f"MemBench data path must be a directory: {data}")

    # Import the existing project harness only after lightweight input checks.
    import run_frozen_memory_mechanism_ablation as memory_loop
    import run_membench28_qwen_sg as membench_sg
    from evolvemem.benchmarks import MemBenchAdapter
    from evolvemem.multi_retriever import RetrievalConfig
    from run_benchmark import _merge_samples_for_evolution

    # The legacy ablation module intentionally limits torch to one thread for
    # concurrent API calls.  Index construction is a separate CPU-bound phase;
    # restore a modest parallelism level here so a 90k-memory smoke does not
    # spend several minutes in a single-threaded encoder.
    import torch
    torch.set_num_threads(max(1, int(args.embedding_threads)))
    try:
        torch.set_num_interop_threads(max(1, int(args.embedding_threads)))
    except RuntimeError:
        # Another imported component may already have initialized inter-op
        # threads; the intra-op setting above is still effective.
        pass

    raw_config = load_config(config_path)
    allowed = set(RetrievalConfig.__dataclass_fields__)
    config = {key: value for key, value in raw_config.items() if key in allowed}
    retrieval_config = RetrievalConfig(**config)

    adapter = MemBenchAdapter(category_hints=True)
    samples = adapter.load(str(data), agent="FirstAgent")
    sessions, qa_items = _merge_samples_for_evolution(samples)
    if len(samples) != 504 or len(qa_items) != 504:
        raise RuntimeError(
            f"expected LowLevel-504 (samples=504, qa=504), "
            f"got samples={len(samples)}, qa={len(qa_items)}"
        )
    if args.max_qa is not None:
        if not 1 <= args.max_qa <= len(qa_items):
            raise ValueError("--max-qa must be between 1 and 504")
        # Adapter order is the canonical order used by the source runs.
        samples = samples[:args.max_qa]
        sessions, qa_items = _merge_samples_for_evolution(samples)

    memories = load_memory_snapshot(memory_path)
    active_memories = [
        memory for memory in memories
        if str(memory.get("status") or "active").lower() == "active"
    ]
    memory_sample_ids = {
        str(memory.get("session_id") or "").split("::", 1)[0]
        for memory in active_memories
        if memory.get("session_id")
    }
    qa_sample_ids = {str(qa["_sample_id"]) for qa in qa_items}
    if not qa_sample_ids.issubset(memory_sample_ids):
        missing = sorted(qa_sample_ids - memory_sample_ids)[:10]
        raise RuntimeError(f"memory/sample isolation mismatch; missing={missing}")

    qa_manifest = [
        {
            "qid": str((qa.get("meta") or {}).get("qid") or ""),
            "question": str(qa.get("question") or ""),
            "sample_id": str(qa.get("_sample_id") or ""),
            "ground_truth": str(
                ((qa.get("meta") or {}).get("extras") or {}).get("ground_truth") or ""
            ),
        }
        for qa in qa_items
    ]

    # The project's SG evaluator is the canonical harness for this benchmark.
    # It performs no diagnosis or memory writes when called for one frozen arm.
    memory_loop.OUT = out
    memory_loop.SEED = args.seed
    memory_loop.NAMESPACE = (
        f"cross-backbone-{args.evolve_model}-to-{args.answer_model}-seed-{args.seed}"
    )
    memory_loop.MODEL = args.answer_model
    memory_loop.KEY_FILE = key_file
    memory_loop.REASONING_EFFORT = args.reasoning_effort
    membench_sg.SEED = args.seed

    need_embeddings = args.force_embeddings or bool(
        retrieval_config.semantic_top_k
        or retrieval_config.weight_semantic
        or retrieval_config.mmr_diversity_weight
    )
    embedder = None
    if need_embeddings:
        if not embed_path.exists():
            raise FileNotFoundError(f"embedding model not found: {embed_path}")
        from sentence_transformers import SentenceTransformer
        base_embedder = SentenceTransformer(str(embed_path), device="cpu")

        class _BatchedEmbedder:
            def __init__(self, model: Any, batch_size: int) -> None:
                self.model = model
                self.batch_size = max(1, int(batch_size))

            def encode(self, *encode_args: Any, **encode_kwargs: Any) -> Any:
                encode_kwargs.setdefault("batch_size", self.batch_size)
                return self.model.encode(*encode_args, **encode_kwargs)

        embedder = _BatchedEmbedder(base_embedder, args.embedding_batch_size)

    configs = {
        str((qa.get("meta") or {}).get("qid") or ""): asdict(retrieval_config)
        for qa in qa_items
    }
    output_label = (
        f"frozen_{args.evolve_model}_to_{args.answer_model}"
        .replace("/", "_").replace(" ", "_")
    )
    round_dir = out / "CrossBackbone" / f"round_1_{output_label}"
    out.mkdir(parents=True, exist_ok=True)

    # Build the frozen sample-isolated index once, before entering the SG
    # evaluator.  Restricting a smoke run to its participating samples keeps
    # the diagnostic path cheap; the full experiment uses all 504 samples.
    prebuilt_indices, embedding_audit = build_fast_membench_indices(
        active_memories,
        embedder,
        query_scoped_targeting=bool(args.query_scoped),
        sample_ids={str(qa.get("_sample_id") or "") for qa in qa_items},
        embedding_cache=embedding_cache,
        embedding_cache_source_memory=embedding_cache_source_memory,
    )

    source_hashes = {
        "config_summary_sha256": sha256_file(config_path),
        "memory_snapshot_sha256": sha256_file(memory_path),
        "data_tree_sha256": sha256_tree(data),
        "embedding_cache_sha256": (
            sha256_file(embedding_cache) if embedding_cache is not None else None
        ),
        "embedding_cache_source_memory_sha256": (
            sha256_file(embedding_cache_source_memory)
            if embedding_cache_source_memory is not None else None
        ),
    }
    code_files = [
        ROOT / "scripts/run_cross_backbone_frozen.py",
        ROOT / "scripts/run_membench28_qwen_sg.py",
        ROOT / "scripts/run_frozen_memory_mechanism_ablation.py",
        ROOT / "evolvemem/evolution.py",
        ROOT / "evolvemem/multi_retriever.py",
        ROOT / "evolvemem/benchmarks/membench.py",
    ]
    code_hashes = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in code_files if path.exists()
    }
    manifest = {
        "experiment": "MemBench LowLevel-504 frozen cross-backbone answer evaluation",
        "protocol": "freeze retrieval config, harness, memory, embedding choice, and QA order; replace runtime answer backbone; no diagnosis/extraction/memory mutation",
        "evolve_model": args.evolve_model,
        "answer_model": args.answer_model,
        # The legacy frozen harness constructs its intent planner from the
        # same configured LLM as answer generation.  Keep this explicit so a
        # result is not mislabeled as strict answer-only transfer.
        "planner_model": args.answer_model,
        "protocol_semantics": "answer_and_target_harness_transfer",
        "seed": args.seed,
        "data": str(data),
        "config_summary": str(config_path),
        "memory_snapshot": str(memory_path),
        "key_file_name": key_file.name,
        "source_hashes": source_hashes,
        "code_hashes": code_hashes,
        "retrieval_config": asdict(retrieval_config),
        "retrieval_config_hash": sha256_json(asdict(retrieval_config)),
        "memory_count": len(active_memories),
        "memory_targeted_count": sum(
            bool(memory.get("target_qids")) for memory in active_memories
        ),
        "query_scoped_targeting": bool(args.query_scoped),
        "embed_model": str(embed_path) if need_embeddings else None,
        "embedding_index_built": need_embeddings,
        "embedding_batch_size": args.embedding_batch_size if need_embeddings else None,
        "embedding_threads": args.embedding_threads if need_embeddings else None,
        "embedding_cache": str(embedding_cache) if embedding_cache is not None else None,
        "embedding_cache_source_memory": (
            str(embedding_cache_source_memory)
            if embedding_cache_source_memory is not None else None
        ),
        "embedding_cache_reused_rows": embedding_audit["reused_rows"],
        "embedding_cache_encoded_rows": embedding_audit["encoded_rows"],
        "qa_count": len(qa_items),
        "qa_order_hash": sha256_json(qa_manifest),
        "qa_manifest": qa_manifest if args.max_qa is not None else None,
        "api_concurrency": args.api_concurrency,
        "reasoning_effort": args.reasoning_effort,
        "memory_mutations": 0,
        "target_phase": "answer_and_frozen_harness_only",
        "smoke": args.max_qa is not None,
        "created_at_unix": time.time(),
    }
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        old = load_json(manifest_path)
        immutable = ("source_hashes", "retrieval_config_hash", "qa_order_hash", "answer_model", "evolve_model")
        for key in immutable:
            if old.get(key) != manifest.get(key):
                raise RuntimeError(
                    f"existing output manifest conflicts on {key}; use a new --output-dir"
                )
    else:
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    (out / "run_command.txt").write_text(
        "python3 " + " ".join(shlex.quote(value) for value in sys.argv) + "\n",
        encoding="utf-8",
    )

    started = time.time()
    before_memory_hash = sha256_file(memory_path)
    rows = membench_sg.evaluate_membench(
        arm="CrossBackbone",
        round_id=1,
        label=output_label,
        memories=active_memories,
        qa_items=qa_items,
        configs=configs,
        embedder=embedder,
        concurrency=max(1, args.api_concurrency),
        query_scoped=bool(args.query_scoped),
        prebuilt_indices=prebuilt_indices,
    )
    after_memory_hash = sha256_file(memory_path)
    if before_memory_hash != after_memory_hash:
        raise RuntimeError("source memory snapshot changed during frozen evaluation")
    if len(rows) != len(qa_items):
        raise RuntimeError(f"incomplete result: {len(rows)}/{len(qa_items)}")

    by_qtype: dict[str, list[float]] = {}
    for row in rows:
        qtype = str(
            ((row.get("trajectory") or {}).get("input") or {}).get("qtype") or "unknown"
        )
        by_qtype.setdefault(qtype, []).append(float(row.get("f1") or 0.0))
    summary = {
        "experiment": manifest["experiment"],
        "evolve_model": args.evolve_model,
        "answer_model": args.answer_model,
        "planner_model": manifest["planner_model"],
        "protocol_semantics": manifest["protocol_semantics"],
        "primary_metric": "accuracy",
        "accuracy": sum(float(row.get("f1") or 0.0) for row in rows) / len(rows),
        "by_qtype": {
            key: {"accuracy": sum(values) / len(values), "n": len(values)}
            for key, values in sorted(by_qtype.items())
        },
        "queries": len(rows),
        "source_config_sha256": source_hashes["config_summary_sha256"],
        "source_memory_sha256": source_hashes["memory_snapshot_sha256"],
        "retrieval_config_hash": manifest["retrieval_config_hash"],
        "qa_order_hash": manifest["qa_order_hash"],
        "round": 1,
        "frozen": True,
        "memory_mutations": 0,
        "elapsed_seconds": time.time() - started,
        "result_path": str(round_dir / "query_results.jsonl"),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest["completed_at_unix"] = time.time()
    manifest["result_summary_sha256"] = sha256_file(out / "summary.json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
