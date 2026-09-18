#!/usr/bin/env python3
"""E2: offline locator/extractor audit with zero provider calls."""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import math
import re
import statistics
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evolvemem.layer_metrics import answer_token_coverage, evidence_session_ids, normalized_tokens

OUT = ROOT / "experiments/coevo_qa300/e2_offline_locator_extractor_20260912"
HIST = ROOT / "exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed"
DATA = ROOT / "data/locomo10.json"
NARROW = ROOT / "experiments/coevo_qa300/staged_a1r2_m_20260912"
E1 = ROOT / "experiments/coevo_qa300/e1_all_zero_a1r2_m_20260912"
PREREG = ROOT / "experiments/coevo_qa300/E2_OFFLINE_AUDIT_PREREGISTRATION.md"
PREREG_ORIGINAL = ROOT / "experiments/coevo_qa300/E2_OFFLINE_AUDIT_PREREGISTRATION_ORIGINAL.md"
AMENDMENT = ROOT / "experiments/coevo_qa300/E2_OFFLINE_AUDIT_AMENDMENT.md"
CONFIG = ROOT / "experiments/coevo_qa300/configs/E2_offline_locator_extractor.yaml"
SEEDS = (20260903, 20260904, 20260905)
EXPECTED_ROUNDS = {20260903: (1, 2, 3, 4), 20260904: (1, 2, 3), 20260905: (1, 2, 3)}
THRESHOLD = 0.75
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "did",
    "do", "does", "for", "from", "had", "has", "have", "he", "her", "his",
    "how", "in", "is", "it", "of", "on", "or", "she", "that", "the", "their",
    "they", "this", "to", "was", "were", "what", "when", "where", "which",
    "who", "why", "with", "would", "you",
}


def load(path: Path):
    return json.loads(path.read_text())


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")


def write_rows(path: Path, values: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(v, ensure_ascii=False, default=str) + "\n" for v in values))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tokens(value) -> list[str]:
    return [token for token in normalized_tokens(value) if token not in STOPWORDS]


def bm25_rank(query: str, documents: list[tuple[str, str]]) -> list[str]:
    """Small deterministic BM25 implementation; stable ties use document id."""
    docs = [(doc_id, tokens(text)) for doc_id, text in documents]
    n = len(docs)
    avgdl = statistics.fmean(len(doc) for _, doc in docs) if docs else 0.0
    df = collections.Counter()
    for _, doc in docs:
        df.update(set(doc))
    query_tokens = tokens(query)
    scored = []
    for doc_id, doc in docs:
        tf = collections.Counter(doc)
        score = 0.0
        for term in query_tokens:
            if not tf[term]:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf[term] + 1.5 * (1 - 0.75 + 0.75 * len(doc) / (avgdl or 1))
            score += idf * tf[term] * 2.5 / denom
        scored.append((score, doc_id))
    return [doc_id for _, doc_id in sorted(scored, key=lambda item: (-item[0], item[1]))]


def catalog_text(item: dict) -> str:
    values = [item.get("summary", ""), item.get("date", "")]
    for key in ("persons", "topics", "entities"):
        values.extend(str(x) for x in item.get(key) or [])
    return " ".join(values)


def flatten_turns(turns) -> list[str]:
    """Render the exact dia_id/speaker/text fields used by the extractor prompt."""
    result = []
    for turn in turns or []:
        if isinstance(turn, dict):
            speaker = str(turn.get("speaker") or "").strip()
            body = str(turn.get("text") or "").strip()
            dia_id = str(turn.get("dia_id") or "?").strip()
            text = f"[{dia_id}] {speaker or '?'}: {body}"
        else:
            text = str(turn)
        if text.strip():
            result.append(text.strip())
    return result


def build_gold() -> tuple[dict[str, dict], dict[str, list[str]]]:
    qmap, session_turns = {}, {}
    for sample in load(DATA):
        sample_id = str(sample["sample_id"])
        conversation = sample["conversation"]
        for key, value in conversation.items():
            if re.fullmatch(r"session_\d+", key):
                turns = value
                if isinstance(turns, str):
                    try:
                        turns = json.loads(turns)
                    except json.JSONDecodeError:
                        turns = []
                session_turns[f"{sample_id}::{key}"] = flatten_turns(turns)
        for index, qa in enumerate(sample.get("qa") or []):
            qid = f"{sample_id}-{index}"
            qmap[qid] = {
                "qid": qid, "sample_id": sample_id, "question": qa["question"],
                "answer": qa.get("answer") or qa.get("adversarial_answer", ""),
                "category": int(qa.get("category", 0)),
                "evidence": qa.get("evidence") or [],
                "gold_sessions": sorted(evidence_session_ids(qa.get("evidence") or [], sample_id)),
            }
    return qmap, session_turns


def historical_paths() -> list[tuple[int, int, Path, Path]]:
    result = []
    for seed, rounds_expected in EXPECTED_ROUNDS.items():
        base = HIST / f"seed_{seed}/memory_evolution/EvolveMem2"
        for round_id in rounds_expected:
            directory = base / f"round_{round_id}_sg_scoped"
            locator = directory / "locator/results.jsonl"
            extraction = directory / "extraction/batch_results.jsonl"
            required = [locator, extraction, directory / "targets.jsonl",
                        directory / "summary.json", directory / "new_memories.json"]
            missing = [str(path) for path in required if not path.exists()]
            if missing:
                raise RuntimeError(f"incomplete historical round seed={seed} r={round_id}: {missing}")
            result.append((seed, round_id, locator, extraction))
    return result


def load_e1_records(qmap, session_turns) -> list[dict]:
    repair = load(E1 / "repair/completed.json")
    memories_by_qid = collections.defaultdict(list)
    for memory in repair["new"]:
        for qid in memory.get("target_qids") or []:
            memories_by_qid[str(qid)].append(memory)
    records = []
    for path in sorted((E1 / "repair/locations").glob("*.json")):
        locator = load(path)
        record = event_record(
            seed=20260910, round_id=0, locator=locator,
            memories=memories_by_qid.get(str(locator["qid"]), []), qmap=qmap,
            session_turns=session_turns, source="E1_all_zero",
        )
        if record:
            records.append(record)
    return records


def extractor_by_qid(extraction_rows: list[dict]) -> dict[str, list[dict]]:
    result = collections.defaultdict(list)
    for batch in extraction_rows:
        target_qids = [str(qid) for qid in batch.get("target_qids") or []]
        for qid in target_qids:
            matching = [
                memory for memory in batch.get("memories") or []
                if qid in [str(x) for x in memory.get("target_qids") or []]
            ]
            result[qid].extend(matching)
    return result


def locator_candidates(row: dict) -> dict[str, list[str]]:
    selected = [str(x) for x in row.get("selected_session_ids") or []]
    catalog = (row.get("request_payload") or {}).get("session_catalog") or []
    lexical = bm25_rank(
        row["question"],
        [(str(item["session_id"]), catalog_text(item)) for item in catalog],
    )
    unseen = [session_id for session_id in lexical if session_id not in selected[:2]]
    return {
        "llm_1": selected[:1], "llm_2": selected[:2],
        "lexical_2": lexical[:2], "lexical_3": lexical[:3], "lexical_4": lexical[:4],
        "llm2_plus_lex1": selected[:2] + unseen[:1],
        "llm2_plus_lex2": selected[:2] + unseen[:2],
    }


def fallback_coverage(
    question: str, answer: str, selected_sessions: list[str],
    session_turns: dict[str, list[str]], k: int,
) -> float:
    utterances = []
    for session_id in selected_sessions:
        for index, text in enumerate(session_turns.get(session_id, [])):
            utterances.append((f"{session_id}@@{index}", text))
    ranked = bm25_rank(question, utterances)
    lookup = {key: text for key, text in utterances}
    # Ranking and selection are entirely gold-free. Gold answers are used only
    # after the top-k list has been frozen, to score lexical coverage.
    chosen = ranked[:k]
    return answer_token_coverage(answer, " ".join(lookup[key] for key in chosen))


def event_record(
    *, seed, round_id, locator: dict, memories: list[dict],
    qmap: dict[str, dict], session_turns: dict[str, list[str]], source: str,
) -> dict | None:
    qid = str(locator["qid"])
    if qid not in qmap or not qmap[qid]["gold_sessions"]:
        return None
    gold = qmap[qid]
    gold_sessions = set(gold["gold_sessions"])
    candidates = locator_candidates(locator)
    strict_memories = [m for m in memories if str(m.get("session_id") or "") in gold_sessions]
    strict_single = max(
        (answer_token_coverage(gold["answer"], m.get("content", "")) for m in strict_memories),
        default=0.0,
    )
    strict_union = answer_token_coverage(
        gold["answer"], " ".join(str(m.get("content") or "") for m in strict_memories),
    )
    all_single = max(
        (answer_token_coverage(gold["answer"], m.get("content", "")) for m in memories),
        default=0.0,
    )
    raw_gold_union = answer_token_coverage(
        gold["answer"],
        " ".join(text for sid in gold_sessions for text in session_turns.get(sid, [])),
    )
    selected = candidates["llm_2"]
    raw_selected_gold_union = answer_token_coverage(
        gold["answer"],
        " ".join(text for sid in selected if sid in gold_sessions
                 for text in session_turns.get(sid, [])),
    )
    return {
        "source": source, "seed": seed, "round": round_id, "qid": qid,
        "category": gold["category"],
        "source_failure_layer": locator.get("source_failure_layer"),
        "gold_sessions": sorted(gold_sessions), "selected_sessions": selected,
        **{f"{name}_hit": bool(set(values) & gold_sessions) for name, values in candidates.items()},
        **{f"{name}_session_recall": len(set(values) & gold_sessions) / len(gold_sessions)
           for name, values in candidates.items()},
        "extracted_memory_count": len(memories),
        "strict_gold_session_memory_count": len(strict_memories),
        "strict_single_coverage": strict_single,
        "strict_union_coverage": strict_union,
        "all_session_single_coverage": all_single,
        "raw_gold_session_union_coverage": raw_gold_union,
        "raw_selected_gold_session_union_coverage": raw_selected_gold_union,
        "llm_2_full_session_recall": gold_sessions.issubset(set(selected)),
        "strict_union_ge75": strict_union >= THRESHOLD,
        "raw_gold_union_ge75": raw_gold_union >= THRESHOLD,
        "raw_selected_gold_union_ge75": raw_selected_gold_union >= THRESHOLD,
        "fallback_top1_strict_coverage": fallback_coverage(
            gold["question"], gold["answer"], selected, session_turns, 1,
        ),
        "fallback_top2_strict_coverage": fallback_coverage(
            gold["question"], gold["answer"], selected, session_turns, 2,
        ),
        "fallback_top4_strict_coverage": fallback_coverage(
            gold["question"], gold["answer"], selected, session_turns, 4,
        ),
    }


def rates(records: list[dict], keys: list[str]) -> dict:
    return {
        key: sum(bool(row[key]) for row in records) / len(records) if records else None
        for key in keys
    }


def summarize_group(records: list[dict]) -> dict:
    locator_keys = [
        "llm_1_hit", "llm_2_hit", "lexical_2_hit", "lexical_3_hit", "lexical_4_hit",
        "llm2_plus_lex1_hit", "llm2_plus_lex2_hit",
    ]
    locator_hits = [row for row in records if row["llm_2_hit"]]
    full_recall = [row for row in records if row["llm_2_full_session_recall"]]
    session_recall_keys = [key.replace("_hit", "_session_recall") for key in locator_keys]
    total_gold = sum(len(row["gold_sessions"]) for row in records)
    return {
        "n": len(records), "unique_qids": len({row["qid"] for row in records}),
        "locator_hit_rates": rates(records, locator_keys),
        "locator_macro_session_recall": {
            key: statistics.fmean(row[key] for row in records) if records else None
            for key in session_recall_keys
        },
        "locator_micro_session_recall": {
            key: (sum(row[key] * len(row["gold_sessions"]) for row in records) / total_gold
                  if total_gold else None)
            for key in session_recall_keys
        },
        "locator_hit_n": len(locator_hits),
        "strict_extraction_ge75_given_locator_hit": (
            sum(row["strict_union_ge75"] for row in locator_hits) / len(locator_hits)
            if locator_hits else None
        ),
        "strict_single_extraction_ge75_given_locator_hit": (
            sum(row["strict_single_coverage"] >= THRESHOLD for row in locator_hits) / len(locator_hits)
            if locator_hits else None
        ),
        "raw_gold_session_ge75_given_locator_hit": (
            sum(row["raw_gold_union_ge75"] for row in locator_hits) / len(locator_hits)
            if locator_hits else None
        ),
        "raw_selected_gold_session_ge75_given_locator_hit": (
            sum(row["raw_selected_gold_union_ge75"] for row in locator_hits) / len(locator_hits)
            if locator_hits else None
        ),
        "full_session_recall_n": len(full_recall),
        "strict_extraction_ge75_given_full_session_recall": (
            sum(row["strict_union_ge75"] for row in full_recall) / len(full_recall)
            if full_recall else None
        ),
        "raw_gold_session_ge75_given_full_session_recall": (
            sum(row["raw_gold_union_ge75"] for row in full_recall) / len(full_recall)
            if full_recall else None
        ),
        "fallback_top4_ge75_given_locator_hit": (
            sum(row["fallback_top4_strict_coverage"] >= THRESHOLD for row in locator_hits)
            / len(locator_hits) if locator_hits else None
        ),
        "fallback_top1_ge75_given_locator_hit": (
            sum(row["fallback_top1_strict_coverage"] >= THRESHOLD for row in locator_hits)
            / len(locator_hits) if locator_hits else None
        ),
        "fallback_top2_ge75_given_locator_hit": (
            sum(row["fallback_top2_strict_coverage"] >= THRESHOLD for row in locator_hits)
            / len(locator_hits) if locator_hits else None
        ),
    }


def unique_qid_summary(records: list[dict]) -> dict:
    grouped = collections.defaultdict(list)
    for row in records:
        grouped[row["qid"]].append(row)
    hit_keys = ["llm_1_hit", "llm_2_hit", "lexical_2_hit", "lexical_3_hit",
                "lexical_4_hit", "llm2_plus_lex1_hit", "llm2_plus_lex2_hit"]
    recall_keys = [key.replace("_hit", "_session_recall") for key in hit_keys]
    return {
        "n_unique_qids": len(grouped),
        "qid_macro_mean_occurrence_hit_rate": {
            key: statistics.fmean(statistics.fmean(float(row[key]) for row in values)
                                  for values in grouped.values())
            for key in hit_keys
        },
        "qid_macro_mean_occurrence_session_recall": {
            key: statistics.fmean(statistics.fmean(row[key] for row in values)
                                  for values in grouped.values())
            for key in recall_keys
        },
    }


def load_narrow_records(qmap, session_turns) -> list[dict]:
    residual = {row["qid"] for row in rows(NARROW / "residual_16_audit.jsonl")}
    repair = load(NARROW / "repair/completed.json")
    memories_by_qid = collections.defaultdict(list)
    for memory in repair["new"]:
        for qid in memory.get("target_qids") or []:
            memories_by_qid[str(qid)].append(memory)
    locations = {}
    for path in (NARROW / "repair/locations").glob("*.json"):
        row = load(path)
        locations[str(row["qid"])] = row
    result = []
    for qid in sorted(residual):
        record = event_record(
            seed=20260910, round_id=0, locator=locations[qid],
            memories=memories_by_qid[qid], qmap=qmap,
            session_turns=session_turns, source="staged_residual16",
        )
        if record:
            result.append(record)
    return result


def prepare() -> None:
    paths = [PREREG, PREREG_ORIGINAL, AMENDMENT, CONFIG, Path(__file__).resolve(), DATA,
             ROOT / "evolvemem/layer_metrics.py", ROOT / "evolvemem/extractor.py",
             ROOT / "evolvemem/self_guided_targeting.py", NARROW / "residual_16_audit.jsonl",
             NARROW / "repair/completed.json", E1 / "REPORT_CORRECTED.json"]
    for _, _, locator, extraction in historical_paths():
        paths.extend([locator, extraction])
    paths.extend((NARROW / "repair/locations").glob("*.json"))
    paths.extend((E1 / "repair/locations").glob("*.json"))
    paths.extend((E1 / "repair/tasks").glob("*.json"))
    paths.append(E1 / "repair/completed.json")
    for seed, round_id, locator, _ in historical_paths():
        directory = locator.parents[1]
        paths.extend([directory / "targets.jsonl", directory / "summary.json",
                      directory / "new_memories.json",
                      directory / "locator/api_calls.jsonl",
                      directory / "locator/api_cache_summary.json",
                      directory / "extraction/api_calls.jsonl",
                      directory / "extraction/api_cache_summary.json"])
    if any(not path.exists() for path in paths):
        raise RuntimeError("missing E2 input")
    manifest = {
        "version": "e2_offline_v2_audit_corrected", "provider_calls_allowed": 0,
        "historical_seed_count": len(SEEDS), "historical_round_files": len(historical_paths()),
        "files": {str(path.relative_to(ROOT)): sha256(path) for path in sorted(set(paths))},
    }
    save(OUT / "freeze_manifest.json", manifest)


def run() -> None:
    manifest = load(OUT / "freeze_manifest.json")
    for rel, expected in manifest["files"].items():
        if sha256(ROOT / rel) != expected:
            raise RuntimeError("freeze mismatch: " + rel)
    qmap, session_turns = build_gold()
    historical = []
    source_integrity = {}
    for seed, round_id, locator_path, extraction_path in historical_paths():
        locator_rows = rows(locator_path)
        extraction_rows = rows(extraction_path)
        target_rows = rows(locator_path.parents[1] / "targets.jsonl")
        round_summary = load(locator_path.parents[1] / "summary.json")
        new_memories = load(locator_path.parents[1] / "new_memories.json")
        memories_by_qid = extractor_by_qid(extraction_rows)
        target_qids = [str(row["qid"]) for row in target_rows]
        locator_qids = [str(row["qid"]) for row in locator_rows]
        extraction_qids = sorted({str(qid) for row in extraction_rows for qid in row.get("target_qids") or []})
        selected_pairs = {
            (str(row["qid"]), str(session_id))
            for row in locator_rows for session_id in row.get("selected_session_ids") or []
        }
        extraction_pairs = {
            (str(qid), str(row.get("session_id") or ""))
            for row in extraction_rows for qid in row.get("target_qids") or []
        }
        source_integrity[f"seed_{seed}_r{round_id}"] = {
            "targets": len(target_rows), "locator_rows": len(locator_rows),
            "extraction_batches": len(extraction_rows),
            "target_qids_equal_locator_qids": target_qids == locator_qids,
            "locator_qids_missing_from_extraction_batches": sorted(set(locator_qids) - set(extraction_qids)),
            "selected_qid_session_pairs": len(selected_pairs),
            "extraction_qid_session_pairs": len(extraction_pairs),
            "selected_pairs_missing_from_extraction": sorted(selected_pairs - extraction_pairs),
            "extraction_pairs_not_selected_by_locator": sorted(extraction_pairs - selected_pairs),
            "summary_counts_match": {
                "target_queries": round_summary.get("target_queries") == len(target_rows),
                "locator_assignments": round_summary.get("locator_assignments") == len(selected_pairs),
                "extraction_batches": round_summary.get("extraction_batches") == len(extraction_rows),
                "new_memories": round_summary.get("new_memories") == len(new_memories),
                "failure_layers": round_summary.get("target_failure_layers") == dict(collections.Counter(
                    str(row.get("source_failure_layer")) for row in target_rows
                )),
            },
        }
        integrity = source_integrity[f"seed_{seed}_r{round_id}"]
        if not integrity["target_qids_equal_locator_qids"] or \
                integrity["selected_pairs_missing_from_extraction"] or \
                integrity["extraction_pairs_not_selected_by_locator"] or \
                not all(integrity["summary_counts_match"].values()):
            raise RuntimeError(f"historical source-integrity failure seed={seed} r={round_id}")
        for locator in locator_rows:
            record = event_record(
                seed=seed, round_id=round_id, locator=locator,
                memories=memories_by_qid.get(str(locator["qid"]), []),
                qmap=qmap, session_turns=session_turns, source="historical_full",
            )
            if record:
                historical.append(record)
    narrow = load_narrow_records(qmap, session_turns)
    e1_records = load_e1_records(qmap, session_turns)
    write_rows(OUT / "historical_events.jsonl", historical)
    write_rows(OUT / "staged_residual16_events.jsonl", narrow)
    write_rows(OUT / "e1_events.jsonl", e1_records)

    by_seed_round = {}
    for key in sorted({(row["seed"], row["round"]) for row in historical}):
        group = [row for row in historical if (row["seed"], row["round"]) == key]
        by_seed_round[f"seed_{key[0]}_r{key[1]}"] = {
            "occurrence": summarize_group(group), "unique_qid": unique_qid_summary(group)
        }
    by_layer = {}
    for layer in sorted({str(row["source_failure_layer"]) for row in historical}):
        group = [row for row in historical if str(row["source_failure_layer"]) == layer]
        by_layer[layer] = {
            "occurrence": summarize_group(group), "unique_qid": unique_qid_summary(group)
        }

    narrow_misses = [row for row in narrow if not row["llm_2_hit"]]
    narrow_hits = [row for row in narrow if row["llm_2_hit"]]
    recovered_hybrid4 = sum(row["llm2_plus_lex2_hit"] for row in narrow_misses)
    fallback_successes = sum(
        row["fallback_top4_strict_coverage"] >= THRESHOLD for row in narrow_hits
    )
    historical_summary = summarize_group(historical)
    query_hit_gain = (
        historical_summary["locator_hit_rates"]["llm2_plus_lex2_hit"]
        - historical_summary["locator_hit_rates"]["llm_2_hit"]
    )

    by_qid = collections.defaultdict(list)
    for row in historical:
        by_qid[row["qid"]].append(row)
    failed_occurrences = [
        row for row in historical if row["llm_2_hit"] and not row["strict_union_ge75"]
    ]
    natural_retry_recoverable = sum(
        any(other["strict_union_ge75"] for other in by_qid[row["qid"]])
        for row in failed_occurrences
    )
    gates = {
        "locator_hybrid_recovers_at_least_4_of_8_staged_misses": recovered_hybrid4 >= 4,
        "locator_historical_query_hit_gain_at_least_5pp": query_hit_gain >= .05,
        "extractive_fallback_recovers_at_least_4_of_8_staged_locator_hits": fallback_successes >= 4,
    }
    report = {
        "status": "completed", "provider_calls": 0, "answer_calls": 0,
        "historical": historical_summary, "by_seed_round": by_seed_round,
        "historical_unique_qid": unique_qid_summary(historical),
        "e1_secondary": summarize_group(e1_records),
        "by_source_failure_layer": by_layer,
        "historical_target_round_records_raw": sum(
            len(rows(locator)) for _, _, locator, _ in historical_paths()
        ),
        "historical_evaluable_records": len(historical),
        "source_integrity": source_integrity,
        "staged_residual16": {
            **summarize_group(narrow), "locator_misses": len(narrow_misses),
            "hybrid4_recovers_from_current_misses": recovered_hybrid4,
            "locator_hits": len(narrow_hits),
            "current_strict_extraction_ge75_on_hits": sum(row["strict_union_ge75"] for row in narrow_hits),
            "fallback_top4_ge75_on_hits": fallback_successes,
        },
        "natural_retry": {
            "locator_hit_extraction_failure_occurrences": len(failed_occurrences),
            "recoverable_by_another_existing_qid_occurrence": natural_retry_recoverable,
            "recovery_rate": natural_retry_recoverable / len(failed_occurrences) if failed_occurrences else None,
        },
        "gates": gates,
        "locator_candidate_decision": "advance_to_E3" if all(list(gates.values())[:2]) else "do_not_advance",
        "extractor_candidate_decision": "advance_to_E3" if gates["extractive_fallback_recovers_at_least_4_of_8_staged_locator_hits"] else "do_not_advance",
        "limitations": [
            "Historical rows repeat qids across seeds/rounds and are not independent questions.",
            "LLM logs contain only top2; hybrid top3/top4 is a lexical supplement candidate, not an evaluated LLM reranker.",
            "Answer-token coverage is lexical and can undercount paraphrastic or inferential evidence.",
            "The original preregistration used the word recall for a query-level hit metric; this corrected report labels Hit@k and separately reports macro/micro evidence-session recall.",
        ],
    }
    save(OUT / "REPORT.json", report)
    keys = historical_summary["locator_hit_rates"]
    lines = [
        "# E2 offline locator/extractor audit", "",
        f"Analyzed **{len(historical):,}** evaluable target-round locator records across "
        f"three seeds and {len(historical_paths())} SG rounds, with **zero provider and zero answer calls**.", "",
        "## Raw comparison table", "",
        "| Population | N | LLM Hit@1 | LLM Hit@2 | BM25 Hit@2 | BM25 Hit@4 | LLM2+lex1 Hit@3 | LLM2+lex2 Hit@4 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Historical target-rounds | {len(historical):,} | {keys['llm_1_hit']*100:.1f}% | "
        f"{keys['llm_2_hit']*100:.1f}% | {keys['lexical_2_hit']*100:.1f}% | "
        f"{keys['lexical_4_hit']*100:.1f}% | {keys['llm2_plus_lex1_hit']*100:.1f}% | "
        f"{keys['llm2_plus_lex2_hit']*100:.1f}% |",
    ]
    nsum = report["staged_residual16"]; nr = nsum["locator_hit_rates"]
    lines.append(
        f"| Staged residual 16 | {len(narrow)} | {nr['llm_1_hit']*100:.1f}% | "
        f"{nr['llm_2_hit']*100:.1f}% | {nr['lexical_2_hit']*100:.1f}% | "
        f"{nr['lexical_4_hit']*100:.1f}% | {nr['llm2_plus_lex1_hit']*100:.1f}% | "
        f"{nr['llm2_plus_lex2_hit']*100:.1f}% |"
    )
    macro = historical_summary["locator_macro_session_recall"]
    micro = historical_summary["locator_micro_session_recall"]
    lines += ["", "## Evidence-session recall (multi-gold aware)", "",
              "| Aggregation | LLM@1 | LLM@2 | Summary BM25@2 | Summary BM25@4 | LLM2+lex1@3 | LLM2+lex2@4 |",
              "|---|---:|---:|---:|---:|---:|---:|",
              f"| Macro over target-rounds | {macro['llm_1_session_recall']*100:.1f}% | {macro['llm_2_session_recall']*100:.1f}% | {macro['lexical_2_session_recall']*100:.1f}% | {macro['lexical_4_session_recall']*100:.1f}% | {macro['llm2_plus_lex1_session_recall']*100:.1f}% | {macro['llm2_plus_lex2_session_recall']*100:.1f}% |",
              f"| Micro over evidence sessions | {micro['llm_1_session_recall']*100:.1f}% | {micro['llm_2_session_recall']*100:.1f}% | {micro['lexical_2_session_recall']*100:.1f}% | {micro['lexical_4_session_recall']*100:.1f}% | {micro['llm2_plus_lex1_session_recall']*100:.1f}% | {micro['llm2_plus_lex2_session_recall']*100:.1f}% |"]
    lines += ["", "## Historical extraction diagnostics", "",
              "| Population | Locator hits | Current union≥.75 | Current max-single≥.75 | Raw selected∩gold ceiling≥.75 | Oracle all-gold ceiling≥.75 | Fallback top1/top2/top4≥.75 |",
              "|---|---:|---:|---:|---:|---:|---:|",
              f"| Historical | {historical_summary['locator_hit_n']:,} | "
              f"{historical_summary['strict_extraction_ge75_given_locator_hit']*100:.1f}% | "
              f"{historical_summary['strict_single_extraction_ge75_given_locator_hit']*100:.1f}% | "
              f"{historical_summary['raw_selected_gold_session_ge75_given_locator_hit']*100:.1f}% | "
              f"{historical_summary['raw_gold_session_ge75_given_locator_hit']*100:.1f}% | "
              f"{historical_summary['fallback_top1_ge75_given_locator_hit']*100:.1f}% / {historical_summary['fallback_top2_ge75_given_locator_hit']*100:.1f}% / {historical_summary['fallback_top4_ge75_given_locator_hit']*100:.1f}% |",
              f"| Staged residual 16 | {len(narrow_hits)} | "
              f"{nsum['strict_extraction_ge75_given_locator_hit']*100:.1f}% | "
              f"{nsum['strict_single_extraction_ge75_given_locator_hit']*100:.1f}% | "
              f"{nsum['raw_selected_gold_session_ge75_given_locator_hit']*100:.1f}% | "
              f"{nsum['raw_gold_session_ge75_given_locator_hit']*100:.1f}% | "
              f"{nsum['fallback_top1_ge75_given_locator_hit']*100:.1f}% / {nsum['fallback_top2_ge75_given_locator_hit']*100:.1f}% / {nsum['fallback_top4_ge75_given_locator_hit']*100:.1f}% |",
              "", "## E1 fixed-state secondary scope", "",
              "E1 admitted 43 targets but exhausted its 150-call budget after processing 42; "
              "therefore 42 locator records are auditable here. Of those, 24/42 hit at least "
              "one gold session in LLM top-2; 9/24 locator-hit cases reached strict extraction "
              "coverage ≥0.75.",
              "", "## Gates", ""]
    lines.extend(f"- {name}: **{'PASS' if value else 'FAIL'}**" for name, value in gates.items())
    lines += ["", "## Key findings", "",
              "1. **Observation:** the table reports query-level Hit@k. Macro and micro "
              "gold-session recall are stored separately in REPORT.json; hybrid values are "
              "offline candidate results, not reranker results.",
              "2. **Observation:** raw selected∩gold coverage is the prompt-faithful attainable "
              "ceiling after partial locator recall; all-gold coverage is reported only as an oracle ceiling.",
              "3. **Interpretation:** component gates determine whether either candidate is "
              "worth an E3 answer-evaluated run.",
              "4. **Implication:** repeated target-rounds support operational diagnosis, not "
              "independent-sample confidence claims.",
              "", "## Suggested next experiment", "",
              "Advance only candidates whose frozen gate passes. If neither passes, redesign "
              "offline before spending provider or answer calls."]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    save(OUT / "completed.json", {"status": "completed", "time": time.time(), "provider_calls": 0})


def package() -> dict:
    if not (OUT / "completed.json").exists():
        raise RuntimeError("E2 incomplete")
    inputs = [DATA, PREREG, PREREG_ORIGINAL, AMENDMENT, CONFIG, Path(__file__).resolve(),
              ROOT / "evolvemem/layer_metrics.py", ROOT / "evolvemem/extractor.py",
              ROOT / "evolvemem/self_guided_targeting.py",
              NARROW / "residual_16_audit.jsonl", NARROW / "repair/completed.json",
              E1 / "REPORT_CORRECTED.json"]
    for _, _, locator, extraction in historical_paths():
        inputs.extend([locator, extraction])
    inputs.extend((NARROW / "repair/locations").glob("*.json"))
    inputs.extend((NARROW / "repair/tasks").glob("*.json"))
    inputs.extend((E1 / "repair/locations").glob("*.json"))
    inputs.extend((E1 / "repair/tasks").glob("*.json"))
    inputs.append(E1 / "repair/completed.json")
    for _, _, locator, _ in historical_paths():
        directory = locator.parents[1]
        inputs.extend([directory / "targets.jsonl", directory / "summary.json",
                       directory / "new_memories.json",
                       directory / "locator/api_calls.jsonl",
                       directory / "locator/api_cache_summary.json",
                       directory / "extraction/api_calls.jsonl",
                       directory / "extraction/api_cache_summary.json"])
    files = sorted(set([p for p in OUT.rglob("*") if p.is_file() and p.name != "bundle_verification.json"] + inputs))
    records = {str(path.relative_to(ROOT)): sha256(path) for path in files}
    destination = ROOT / "artifacts/experiment_bundles/coevo_qa300_e2_offline_locator_extractor_20260912_ALL_DATA.tar.xz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destination, "w:xz", preset=6) as archive:
        for path in files:
            archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
        payload = json.dumps(records, sort_keys=True, indent=2).encode()
        info = tarfile.TarInfo("FILE_MANIFEST.json")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    with tarfile.open(destination, "r:xz") as archive:
        for rel, expected in records.items():
            stream = archive.extractfile(rel)
            if stream is None or hashlib.sha256(stream.read()).hexdigest() != expected:
                raise RuntimeError("bundle verification failed: " + rel)
    result = {
        "archive": str(destination), "bytes": destination.stat().st_size,
        "sha256": sha256(destination), "verified_files": len(records),
        "lossless": True, "credentials_included": False,
        "within_100MB": destination.stat().st_size <= 100_000_000,
    }
    save(OUT / "bundle_verification.json", result)
    if not result["within_100MB"]:
        raise RuntimeError("bundle exceeds 100 MB")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "run", "package", "all"])
    args = parser.parse_args()
    if args.command in {"prepare", "all"}:
        prepare()
    if args.command in {"run", "all"}:
        run()
    if args.command in {"package", "all"}:
        print(json.dumps(package(), indent=2))


if __name__ == "__main__":
    main()
