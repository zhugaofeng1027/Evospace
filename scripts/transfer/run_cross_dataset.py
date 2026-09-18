#!/usr/bin/env python3
"""Run the Table-6 cross-dataset transfer protocol.

The protocol implemented here is intentionally asymmetric:

* the *source* dataset supplies only the frozen retrieval/harness
  configuration;
* the *target* dataset supplies its own adapter, QA order, scorer, and a
  target-native frozen memory snapshot (in this project the snapshot is the
  terminal three-round SG memory);
* no target answer/gold is used to change retrieval, memory, or stopping
  decisions during this run.

This is therefore ``cross-dataset transfer given target-adapted SG memory``
when the supplied target snapshot was produced by SG with target QA/gold.  It
must not be described as zero-shot memory generalization.

The runner deliberately calls ``EvolutionEngine._evaluate_qa`` only.  It does
not call ``evolve``, diagnose failures, extract memories, or mutate the input
snapshot.  Every answer/planner prompt and raw response is retained in the
per-QA trajectory written to ``query_results.jsonl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shlex
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from evolvemem.api_cache import APICacheTracker, make_tracked_llm_call
from evolvemem.benchmarks import LoCoMoAdapter, MemBenchAdapter
from evolvemem.evolution import EvolutionConfig, EvolutionEngine, _build_membench_indices
from evolvemem.multi_retriever import MultiViewIndex, RetrievalConfig
from run_benchmark import _load_key_config, _merge_samples_for_evolution


LOG = logging.getLogger("cross_dataset_transfer")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_path(path: Path) -> str | None:
    """Hash a file or directory deterministically, excluding symlinks."""
    if not path.exists():
        return None
    if path.is_file():
        return sha256_file(path)
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if not child.is_file() or child.is_symlink():
            continue
        digest.update(str(child.relative_to(path)).encode("utf-8"))
        digest.update(b"\0")
        with child.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    )


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_memory_snapshot(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows: list[dict[str, Any]] = []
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


def load_source_config(path: Path) -> tuple[dict[str, Any], str]:
    """Load the config object from a manifest or evolution summary."""
    value = load_json(path)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    for key in ("frozen_config", "final_config", "config", "retrieval_config"):
        candidate = value.get(key)
        if isinstance(candidate, dict):
            return candidate, key
    # A bare RetrievalConfig JSON is also accepted for small controlled tests.
    return value, "root"


_ADAPTER_PREFIXES = ("locomo_", "membench_", "longmemeval_")
_NON_TRANSFER_FIELDS = {"answer_model", "answer_model_ensemble"}


def project_source_config(
    raw_config: dict[str, Any],
    *,
    source_dataset: str,
    target_dataset: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Project source config onto the target benchmark's generic surface.

    Retrieval knobs and generic harness knobs are shared.  Adapter-specific
    prompt flags and source category overrides are not portable across the two
    benchmarks; they are dropped and the target adapter's defaults are used.
    The complete decision is recorded so a crossed cell cannot hide a silent
    config change.
    """
    if source_dataset == target_dataset:
        raise ValueError("cross-dataset runner requires different datasets")
    field_defs = RetrievalConfig.__dataclass_fields__
    projected: dict[str, Any] = {}
    kept: dict[str, Any] = {}
    dropped: dict[str, Any] = {}
    defaulted: dict[str, Any] = {}

    for name, field_def in field_defs.items():
        if name not in raw_config:
            default_value = field_def.default
            if default_value.__class__.__name__ == "_MISSING_TYPE":
                # All current fields have defaults; this is defensive for a
                # future required field.
                continue
            if hasattr(default_value, "factory"):
                default_value = default_value.factory()
            defaulted[name] = default_value
            continue
        value = raw_config[name]
        if name in _NON_TRANSFER_FIELDS or name.startswith(_ADAPTER_PREFIXES):
            dropped[name] = {
                "value": value,
                "reason": "source-model-or-source-adapter-specific; target defaults apply",
            }
            continue
        if name == "per_category_overrides":
            if value:
                dropped[name] = {
                    "value": value,
                    "reason": "category ids/types are benchmark-specific",
                }
            else:
                # Preserve an explicit empty map; it is semantically neutral.
                projected[name] = {}
                kept[name] = {}
            continue
        projected[name] = value
        kept[name] = value

    # Fields present in a source file but removed from the dataclass are
    # explicit provenance rather than silently ignored.
    unknown = sorted(set(raw_config) - set(field_defs))
    for name in unknown:
        dropped[name] = {
            "value": raw_config[name],
            "reason": "not recognized by target RetrievalConfig",
        }

    config = RetrievalConfig(**projected)
    projected = asdict(config)
    projection = {
        "source_dataset": source_dataset,
        "target_dataset": target_dataset,
        "kept": kept,
        "dropped": dropped,
        "defaulted": defaulted,
        "projected_config": projected,
        "projected_config_sha256": sha256_json(projected),
        "policy": (
            "keep benchmark-agnostic retrieval/harness fields; drop source "
            "adapter prompt flags, category overrides, and source model fields"
        ),
    }
    return projected, projection


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def default_target_data(dataset: str) -> Path:
    if dataset == "locomo":
        return ROOT / "data/locomo10.json"
    if dataset == "membench":
        return ROOT / "data/membench/lowlevel504/MemData"
    raise ValueError(dataset)


def load_target_qa(
    dataset: str,
    data_path: Path,
    *,
    agent: str,
) -> tuple[Any, list[tuple[str, str, list[dict]]], list[dict[str, Any]]]:
    if dataset == "locomo":
        adapter = LoCoMoAdapter()
        samples = adapter.load(str(data_path))
    elif dataset == "membench":
        adapter = MemBenchAdapter(category_hints=True)
        samples = adapter.load(str(data_path), agent=agent)
    else:
        raise ValueError(f"unsupported target dataset: {dataset}")
    sessions, qa_items = _merge_samples_for_evolution(samples)
    return adapter, sessions, qa_items


def qa_manifest_rows(qa_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for qa in qa_items:
        meta = qa.get("meta") or {}
        extras = meta.get("extras") or {} if isinstance(meta, dict) else {}
        rows.append({
            "qid": str(meta.get("qid") or "") if isinstance(meta, dict) else "",
            "sample_id": str(qa.get("_sample_id") or ""),
            "question": str(qa.get("question") or ""),
            "reference": str(qa.get("answer") or qa.get("adversarial_answer") or ""),
            "category": int(qa.get("category", 0) or 0),
            "qtype": str(meta.get("qtype") or "") if isinstance(meta, dict) else "",
            "ground_truth": str(extras.get("ground_truth") or "") if isinstance(extras, dict) else "",
        })
    return rows


def memory_sample_prefix(memory: dict[str, Any]) -> str:
    sid = memory.get("session_id") or memory.get("source_session_id") or ""
    return str(sid).split("::", 1)[0]


def validate_target_memory(
    target_dataset: str,
    memories: list[dict[str, Any]],
    qa_items: list[dict[str, Any]],
) -> dict[str, Any]:
    if not memories:
        raise ValueError("target memory snapshot is empty")
    active = [
        row for row in memories
        if str(row.get("status") or "active").lower() == "active"
    ]
    if not active:
        raise ValueError("target memory snapshot has no active memories")
    q_samples = {str(q.get("_sample_id") or "") for q in qa_items}
    memory_samples = {memory_sample_prefix(row) for row in active}
    missing = sorted(q_samples - memory_samples)
    if missing:
        raise ValueError(
            "target memory/sample isolation mismatch; missing sample prefixes: "
            + ", ".join(missing[:10])
        )
    target_qid_count = sum(bool(row.get("target_qids")) for row in active)
    return {
        "input_memory_count": len(memories),
        "active_memory_count": len(active),
        "sample_count": len(memory_samples),
        "targeted_memory_count": target_qid_count,
        "sample_prefix_hash": sha256_json(sorted(memory_samples)),
    }


def build_embedder(
    *,
    needed: bool,
    model_path: Path,
    batch_size: int,
    threads: int,
) -> Any:
    if not needed:
        return None
    if not model_path.exists():
        raise FileNotFoundError(f"embedding model not found: {model_path}")
    import torch
    torch.set_num_threads(max(1, int(threads)))
    try:
        torch.set_num_interop_threads(max(1, int(threads)))
    except RuntimeError:
        pass
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(model_path), device="cpu")

    class BatchedEmbedder:
        def __init__(self, inner: Any, size: int) -> None:
            self.inner = inner
            self.size = max(1, int(size))

        def encode(self, *args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("batch_size", self.size)
            return self.inner.encode(*args, **kwargs)

    return BatchedEmbedder(model, batch_size)


def build_target_index(
    target_dataset: str,
    memories: list[dict[str, Any]],
    embedder: Any,
    *,
    query_scoped: bool,
    sample_ids: set[str] | None = None,
    embedding_cache: Path | None = None,
) -> MultiViewIndex | dict[str, MultiViewIndex]:
    """Build target indexes without repeating semantic encoding per sample.

    ``_build_membench_indices`` is correct but constructs one encoder call per
    sample.  A LowLevel-504 memory pool has hundreds of samples, so this
    helper encodes the selected pool once and attaches contiguous slices to
    sample-isolated indexes.  The BM25/structured indexes remain isolated.
    """
    selected = memories
    if target_dataset == "membench" and sample_ids is not None:
        selected = [
            memory for memory in memories
            if memory_sample_prefix(memory) in sample_ids
        ]
    if not selected:
        raise ValueError("no target memories remain after sample selection")

    if target_dataset != "membench":
        index = _make_index_with_optional_embeddings(
            selected,
            embedder,
            query_scoped=query_scoped,
            embedding_cache=embedding_cache,
        )
        return index

    grouped: dict[str, list[dict[str, Any]]] = {}
    for memory in selected:
        sid = memory_sample_prefix(memory)
        if not sid:
            raise ValueError("MemBench memory is missing a sample-prefixed session_id")
        grouped.setdefault(sid, []).append(memory)

    all_embeddings = _load_or_encode_embeddings(
        selected, embedder, embedding_cache=embedding_cache
    )
    positions: dict[str, list[int]] = defaultdict(list)
    for position, memory in enumerate(selected):
        positions[memory_sample_prefix(memory)].append(position)
    indexes: dict[str, MultiViewIndex] = {}
    for sid, rows in grouped.items():
        # Build lexical/structured indices without a second encoder call.
        item = MultiViewIndex(rows, None, query_scoped_targeting=query_scoped)
        if all_embeddings is not None:
            item.embedder = embedder
            item.embeddings = all_embeddings[positions[sid]]
        indexes[sid] = item
    return indexes


def _load_or_encode_embeddings(
    memories: list[dict[str, Any]],
    embedder: Any,
    *,
    embedding_cache: Path | None,
) -> Any:
    if embedder is None:
        return None
    import numpy as np

    cache = embedding_cache
    if cache is not None and cache.exists() and cache.is_file():
        try:
            value = np.load(cache, mmap_mode="r")
            if len(value) == len(memories):
                LOG.info("loading semantic embeddings from %s", cache)
                return value
            LOG.warning("embedding cache length mismatch (%s != %s); rebuilding", len(value), len(memories))
        except Exception as exc:
            LOG.warning("cannot load embedding cache %s: %s; rebuilding", cache, exc)
    texts = []
    for memory in memories:
        parts = [str(memory.get("content") or "")]
        for key, label in (("keywords", "Keywords"), ("persons", "People"), ("entities", "Entities")):
            values = memory.get(key) or []
            if values:
                parts.append(f"{label}: " + ", ".join(str(v) for v in values))
        if memory.get("topic"):
            parts.append(f"Topic: {memory['topic']}")
        texts.append(" | ".join(parts))
    LOG.info("building one semantic index for %d target memories", len(texts))
    value = embedder.encode(
        texts,
        show_progress_bar=os.environ.get("EVOLVEMEM_ENCODE_PROGRESS") == "1",
        normalize_embeddings=True,
    )
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, value)
        LOG.info("saved semantic embeddings to %s", cache)
    return value


def _make_index_with_optional_embeddings(
    memories: list[dict[str, Any]],
    embedder: Any,
    *,
    query_scoped: bool,
    embedding_cache: Path | None,
) -> MultiViewIndex:
    embeddings = _load_or_encode_embeddings(
        memories, embedder, embedding_cache=embedding_cache
    )
    index = MultiViewIndex(memories, None, query_scoped_targeting=query_scoped)
    if embeddings is not None:
        index.embedder = embedder
        index.embeddings = embeddings
    return index


def _qid(qa: dict[str, Any]) -> str:
    meta = qa.get("meta") or {}
    return str(meta.get("qid") or "") if isinstance(meta, dict) else ""


def _result_to_row(result: Any, *, source_dataset: str, target_dataset: str) -> dict[str, Any]:
    value = asdict(result)
    return {
        "source_dataset": source_dataset,
        "evaluation_dataset": target_dataset,
        "qid": value.get("qid"),
        "qtype": value.get("qtype"),
        "category": value.get("category"),
        "question": value.get("question"),
        "prediction": value.get("prediction"),
        "reference": value.get("reference"),
        "primary": value.get("f1"),
        "metrics": value.get("metrics"),
        "retrieved_count": value.get("retrieved_count"),
        "retrieved_sources": value.get("retrieved_sources"),
        "retrieved_memory_ids": value.get("retrieved_memory_ids"),
        "retrieved_ids_sha256": value.get("retrieved_ids_sha256"),
        "context_sha256": value.get("context_sha256"),
        # This contains exact prompt messages and raw provider responses.
        "trajectory": value.get("trajectory"),
    }


def _mean_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    accum: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        metrics = row.get("metrics") or {}
        if isinstance(metrics, dict):
            for key, value in metrics.items():
                if value is None:
                    continue
                try:
                    accum[str(key)].append(float(value))
                except (TypeError, ValueError):
                    continue
        if not metrics and row.get("primary") is not None:
            accum["primary"].append(float(row["primary"]))
    return {
        key: sum(values) / len(values) if values else 0.0
        for key, values in sorted(accum.items())
    }


def _subcategory_summary(adapter: Any, qa_items: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    qa_by_qid = {_qid(qa): qa for qa in qa_items}
    accum: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        qa = qa_by_qid.get(str(row.get("qid")))
        if qa is None:
            continue
        key = "|".join(adapter.subcategory_of(qa))
        accum[key].append(float(row.get("primary") or 0.0))
    return {
        key: {"primary": sum(values) / len(values), "n": len(values)}
        for key, values in sorted(accum.items())
    }


def _index_size(index: MultiViewIndex | dict[str, MultiViewIndex]) -> int:
    if isinstance(index, dict):
        return sum(item.size for item in index.values())
    return index.size


def _tracker_summary(tracker: APICacheTracker) -> dict[str, Any]:
    try:
        value = tracker.write_summary()
        return value if isinstance(value, dict) else {}
    except Exception as exc:  # pragma: no cover - defensive audit path
        return {"summary_error": f"{type(exc).__name__}: {exc}"}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dataset", required=True, choices=("locomo", "membench"))
    p.add_argument("--target-dataset", "--eval-dataset", dest="target_dataset", required=True, choices=("locomo", "membench"))
    p.add_argument("--source-config", type=Path, required=True)
    p.add_argument("--source-run", type=Path, default=None)
    p.add_argument("--target-data", type=Path, default=None)
    p.add_argument("--target-memory", type=Path, required=True)
    p.add_argument("--target-memory-source-run", type=Path, default=None)
    p.add_argument("--target-memory-provenance", choices=("unsupervised_base", "target_adapted_with_gold"), default="target_adapted_with_gold")
    p.add_argument("--sg-rounds", type=int, default=3)
    p.add_argument("--agent", choices=("FirstAgent", "ThirdAgent"), default="FirstAgent")
    p.add_argument("--answer-model", default="qwen3.6-flash")
    p.add_argument("--evolve-model", default="qwen3.6-flash")
    p.add_argument("--key-file", type=Path, default=ROOT / "openai_key.yaml")
    p.add_argument("--embed-model", type=Path, default=ROOT / "model/embedding")
    p.add_argument("--embedding-batch-size", type=int, default=256)
    p.add_argument("--embedding-threads", type=int, default=4)
    p.add_argument("--embedding-cache", type=Path, default=None,
                   help="optional .npy cache for the target semantic embeddings")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20260915)
    p.add_argument("--api-concurrency", type=int, default=16)
    p.add_argument("--chunk-size", type=int, default=32)
    p.add_argument("--max-qa", type=int, default=None,
                   help="deterministic prefix smoke cap; omit for the full target set")
    p.add_argument("--reasoning-effort", choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"), default=None)
    p.add_argument("--query-scoped", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--allow-api-failures", action="store_true",
                   help="finish with an explicitly incomplete API audit instead of failing")
    p.add_argument("--verbose", action="store_true")
    return p


def _load_or_init_manifest(path: Path, initial: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        write_json(path, initial)
        return initial
    old = load_json(path)
    if not isinstance(old, dict):
        raise ValueError(f"existing manifest is not an object: {path}")
    immutable = (
        "protocol", "source_dataset", "evaluation_dataset", "source_config_sha256",
        "target_data_sha256", "target_memory_sha256", "projected_config_sha256",
        "answer_model", "evolve_model", "qid_order_hash",
    )
    for key in immutable:
        if key in old and key in initial and old[key] != initial[key]:
            raise RuntimeError(f"existing manifest conflicts on {key}; use a new output directory")
    return old


def run(args: argparse.Namespace) -> int:
    if args.source_dataset == args.target_dataset:
        raise SystemExit("source and target datasets must differ")
    if args.sg_rounds < 1:
        raise SystemExit("--sg-rounds must be positive")
    for raw_path in (args.source_config, args.target_memory, args.key_file):
        if not raw_path.expanduser().exists():
            raise FileNotFoundError(raw_path)
    data_path = (args.target_data or default_target_data(args.target_dataset)).expanduser().resolve()
    source_config_path = args.source_config.expanduser().resolve()
    target_memory_path = args.target_memory.expanduser().resolve()
    key_path = args.key_file.expanduser().resolve()
    source_run = args.source_run.expanduser().resolve() if args.source_run else None
    target_memory_source_run = (
        args.target_memory_source_run.expanduser().resolve()
        if args.target_memory_source_run else None
    )
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    raw_config, config_container = load_source_config(source_config_path)
    projected_dict, projection = project_source_config(
        raw_config,
        source_dataset=args.source_dataset,
        target_dataset=args.target_dataset,
    )
    projected_config = RetrievalConfig(**projected_dict)
    adapter, sessions, all_qa_items = load_target_qa(
        args.target_dataset, data_path, agent=args.agent
    )
    if args.max_qa is not None:
        if not 1 <= args.max_qa <= len(all_qa_items):
            raise ValueError(f"--max-qa must be between 1 and {len(all_qa_items)}")
        qa_items = all_qa_items[:args.max_qa]
    else:
        qa_items = all_qa_items
    if not qa_items:
        raise ValueError("target dataset yielded no QA items")
    qa_rows = qa_manifest_rows(qa_items)
    qid_order_hash = sha256_json(qa_rows)
    write_json(out / "target_qa_manifest.json", qa_rows)

    memories = load_memory_snapshot(target_memory_path)
    memory_validation = validate_target_memory(args.target_dataset, memories, qa_items)
    active_memories = [
        row for row in memories
        if str(row.get("status") or "active").lower() == "active"
    ]

    source_hashes = {
        "source_config_sha256": sha256_file(source_config_path),
        "source_run_sha256": sha256_path(source_run) if source_run else None,
        "target_data_sha256": sha256_path(data_path),
        "target_memory_sha256": sha256_file(target_memory_path),
        "target_memory_source_run_sha256": (
            sha256_path(target_memory_source_run)
            if target_memory_source_run else None
        ),
    }
    code_files = [
        Path(__file__),
        ROOT / "evolvemem/evolution.py",
        ROOT / "evolvemem/multi_retriever.py",
        ROOT / "evolvemem/benchmarks/base.py",
        ROOT / "evolvemem/benchmarks/locomo.py",
        ROOT / "evolvemem/benchmarks/membench.py",
        ROOT / "evolvemem/api_cache.py",
        ROOT / "run_benchmark.py",
    ]
    code_hashes = {
        _display_path(path): sha256_file(path)
        for path in code_files if path.exists() and path.is_file()
    }
    manifest_initial: dict[str, Any] = {
        "experiment": "Cross-dataset source harness / target SG-memory transfer",
        "protocol": "cross_dataset_source_harness_target_sg_memory",
        "status": "RUNNING",
        "source_dataset": args.source_dataset,
        "evaluation_dataset": args.target_dataset,
        "evolve_model": args.evolve_model,
        "answer_model": args.answer_model,
        "planner_model": args.answer_model if projected_config.enable_intent_planning else None,
        "protocol_semantics": "source_retrieval_and_generic_harness_target_adapter_and_memory",
        "source_config": _display_path(source_config_path),
        "source_config_container": config_container,
        "source_run": _display_path(source_run) if source_run else None,
        "source_config_sha256": source_hashes["source_config_sha256"],
        "source_run_sha256": source_hashes["source_run_sha256"],
        "target_data": _display_path(data_path),
        "target_data_sha256": source_hashes["target_data_sha256"],
        "target_memory": _display_path(target_memory_path),
        "target_memory_sha256": source_hashes["target_memory_sha256"],
        "target_memory_source_run": _display_path(target_memory_source_run) if target_memory_source_run else None,
        "target_memory_source_run_sha256": source_hashes["target_memory_source_run_sha256"],
        "target_memory_provenance": args.target_memory_provenance,
        "target_gold_used": args.target_memory_provenance == "target_adapted_with_gold",
        "generalization_label": (
            "cross-dataset transfer given target-adapted SG memory"
            if args.target_memory_provenance == "target_adapted_with_gold"
            else "cross-dataset transfer with unsupervised target-native memory"
        ),
        "sg_rounds": args.sg_rounds,
        "target_adapter": type(adapter).__name__,
        "target_primary_metric": adapter.primary_metric,
        "target_agent": args.agent if args.target_dataset == "membench" else None,
        "target_memory_validation": memory_validation,
        "memory_count": len(active_memories),
        "memory_mutations": 0,
        "memory_hash_before": source_hashes["target_memory_sha256"],
        "memory_hash_after": None,
        "retrieval_config": asdict(projected_config),
        "projected_config_sha256": projection["projected_config_sha256"],
        "config_projection": projection,
        "target_qa_count": len(qa_items),
        "target_qa_order_hash": qid_order_hash,
        "qid_order_hash": qid_order_hash,
        "target_qa_manifest": _display_path(out / "target_qa_manifest.json"),
        "query_scoped_targeting": bool(args.query_scoped),
        "seed": args.seed,
        "api_concurrency": args.api_concurrency,
        "chunk_size": args.chunk_size,
        "reasoning_effort": args.reasoning_effort,
        "code_hashes": code_hashes,
        "source_hashes": source_hashes,
        # A caller may pass an explicit cap equal to the complete target size
        # (for example, ``--max-qa 504`` when MemBench has 504 questions).
        # That is still a full run and must be eligible for a table cell.
        "smoke": args.max_qa is not None and args.max_qa < len(all_qa_items),
        "max_qa": args.max_qa,
        "created_at_unix": time.time(),
        "completed_at_unix": None,
    }
    manifest_path = out / "manifest.json"
    manifest = _load_or_init_manifest(manifest_path, manifest_initial)
    # Keep a redacted, reproducible invocation.  The key path is recorded by
    # basename only; no key material is ever copied to the output.
    (out / "run_command.txt").write_text(
        "python3 " + " ".join(
            shlex.quote(str(value)) for value in sys.argv
            if str(value) != str(key_path)
        ) + "\n",
        encoding="utf-8",
    )

    logging.getLogger("evolvemem").setLevel(logging.INFO)
    need_embeddings = bool(
        projected_config.semantic_top_k
        or projected_config.weight_semantic
        or projected_config.mmr_diversity_weight
    )
    embedding_cache = args.embedding_cache.expanduser().resolve() if args.embedding_cache else None
    embedder = build_embedder(
        needed=need_embeddings,
        model_path=args.embed_model.expanduser().resolve(),
        batch_size=args.embedding_batch_size,
        threads=args.embedding_threads,
    )
    index = build_target_index(
        args.target_dataset,
        active_memories,
        embedder,
        query_scoped=bool(args.query_scoped),
        sample_ids={str(qa.get("_sample_id") or "") for qa in qa_items}
        if args.target_dataset == "membench" else None,
        embedding_cache=embedding_cache,
    )
    manifest["index_size"] = _index_size(index)
    manifest["embedding_index_built"] = need_embeddings
    manifest["embedding_model"] = _display_path(args.embed_model.expanduser().resolve()) if need_embeddings else None
    manifest["embedding_batch_size"] = args.embedding_batch_size if need_embeddings else None
    manifest["embedding_threads"] = args.embedding_threads if need_embeddings else None
    write_json(manifest_path, manifest)

    key_config = dict(_load_key_config(str(key_path)))
    key_config.update({
        "model": args.answer_model,
        "temperature": 0.0,
        "seed": args.seed,
        "cache_bypass": False,
    })
    if args.reasoning_effort is not None:
        key_config["reasoning_effort"] = args.reasoning_effort
    tracker = APICacheTracker(
        ledger_path=out / "api_calls.jsonl",
        summary_path=out / "api_cache_summary.json",
    )
    tracker.load_existing_ledger()
    llm = make_tracked_llm_call(key_config, tracker)
    engine = EvolutionEngine(
        llm_call=llm,
        embedder=embedder,
        config=EvolutionConfig(
            max_rounds=1,
            api_concurrency=max(1, args.api_concurrency),
            cache_dir=str(out / "cache"),
            results_dir=str(out / "engine_trace"),
            freeze_memories=True,
            stage0_tracking=False,
        ),
        adapter=adapter,
        llm_call_factory=lambda _model: llm,
    )

    result_path = out / "query_results.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if result_path.exists():
        with result_path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                qid = str(row.get("qid") or "")
                if not qid or qid in existing:
                    raise RuntimeError(f"duplicate/empty qid in {result_path}:{line_no}")
                existing[qid] = row
    qid_set = {_qid(qa) for qa in qa_items}
    unknown = sorted(set(existing) - qid_set)
    if unknown:
        raise RuntimeError(f"existing results contain qids outside this target order: {unknown[:5]}")

    started = time.time()
    try:
        with result_path.open("a", encoding="utf-8") as output:
            pending = [qa for qa in qa_items if _qid(qa) not in existing]
            chunk_size = max(1, int(args.chunk_size))
            for start in range(0, len(pending), chunk_size):
                chunk = pending[start:start + chunk_size]
                LOG.info(
                    "evaluating %s -> %s: %d-%d/%d",
                    args.source_dataset, args.target_dataset,
                    start + 1, min(start + len(chunk), len(pending)), len(pending),
                )
                results = engine._evaluate_qa(index, chunk, projected_config)
                for result in results:
                    row = _result_to_row(
                        result,
                        source_dataset=args.source_dataset,
                        target_dataset=args.target_dataset,
                    )
                    qid = str(row.get("qid") or "")
                    if qid in existing:
                        continue
                    output.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                    output.flush()
                    existing[qid] = row
                LOG.info("completed %d/%d", len(existing), len(qa_items))
    except KeyboardInterrupt:
        manifest["status"] = "INTERRUPTED"
        manifest["partial_result_count"] = len(existing)
        manifest["elapsed_seconds"] = time.time() - started
        manifest["memory_hash_after"] = sha256_file(target_memory_path)
        write_json(manifest_path, manifest)
        raise

    if set(existing) != qid_set:
        manifest["status"] = "INCOMPLETE"
        manifest["partial_result_count"] = len(existing)
        manifest["elapsed_seconds"] = time.time() - started
        write_json(manifest_path, manifest)
        raise RuntimeError(f"incomplete result: {len(existing)}/{len(qa_items)}")

    # Rewrite in canonical target QA order.  This keeps resumption and hash
    # comparison deterministic even when the engine evaluates concurrently.
    ordered_rows = [existing[_qid(qa)] for qa in qa_items]
    result_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in ordered_rows),
        encoding="utf-8",
    )
    api_summary = _tracker_summary(tracker)
    failed_calls = int(api_summary.get("failed_calls", api_summary.get("failed_responses", 0)) or 0)
    empty_responses = int(api_summary.get("empty_responses", 0) or 0)
    if (failed_calls or empty_responses) and not args.allow_api_failures:
        manifest["status"] = "API_AUDIT_FAILED"
        manifest["api_summary"] = api_summary
        manifest["memory_hash_after"] = sha256_file(target_memory_path)
        write_json(manifest_path, manifest)
        raise RuntimeError(
            f"API audit failed: failed_calls={failed_calls}, empty_responses={empty_responses}; "
            "use --allow-api-failures only for an explicitly non-table result"
        )

    mean_primary = (
        sum(float(row.get("primary") or 0.0) for row in ordered_rows)
        / len(ordered_rows)
    )
    summary = {
        "experiment": manifest["experiment"],
        "protocol": manifest["protocol"],
        "source_dataset": args.source_dataset,
        "evaluation_dataset": args.target_dataset,
        "generalization_label": manifest["generalization_label"],
        "source_config_sha256": source_hashes["source_config_sha256"],
        "target_data_sha256": source_hashes["target_data_sha256"],
        "target_memory_sha256": source_hashes["target_memory_sha256"],
        "target_memory_provenance": args.target_memory_provenance,
        "target_gold_used": manifest["target_gold_used"],
        "sg_rounds": args.sg_rounds,
        "answer_model": args.answer_model,
        "planner_model": manifest["planner_model"],
        "primary_metric": adapter.primary_metric,
        "primary": mean_primary,
        "all_metrics_mean": _mean_metrics(ordered_rows),
        "subcategory_scores": _subcategory_summary(adapter, qa_items, ordered_rows),
        "queries": len(ordered_rows),
        "qid_order_hash": qid_order_hash,
        "retrieval_config_hash": projection["projected_config_sha256"],
        "memory_count": len(active_memories),
        "index_size": _index_size(index),
        "memory_mutations": 0,
        "memory_hash_after": sha256_file(target_memory_path),
        "api_summary": api_summary,
        "api_audit_passed": not failed_calls and not empty_responses,
        "elapsed_seconds": time.time() - started,
        "result_path": _display_path(result_path),
    }
    write_json(out / "summary.json", summary)
    manifest.update({
        "status": "COMPLETE" if not (failed_calls or empty_responses) else "COMPLETE_WITH_API_FAILURES",
        "completed_at_unix": time.time(),
        "memory_hash_after": summary["memory_hash_after"],
        "api_summary": api_summary,
        "api_audit_passed": summary["api_audit_passed"],
        "result_count": len(ordered_rows),
        "result_path": _display_path(result_path),
        "summary_path": _display_path(out / "summary.json"),
        "result_sha256": sha256_file(result_path),
        "result_summary_sha256": sha256_file(out / "summary.json"),
        "elapsed_seconds": summary["elapsed_seconds"],
        "smoke": args.max_qa is not None and args.max_qa < len(all_qa_items),
        "max_qa": args.max_qa,
    })
    write_json(manifest_path, manifest)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


def main() -> int:
    args = parser().parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        stream=sys.stdout,
        force=True,
    )
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
