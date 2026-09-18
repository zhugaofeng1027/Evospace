#!/usr/bin/env python3
"""Fresh paired D vs D+targeted-evidence extraction experiment."""
from __future__ import annotations

import argparse
import json
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path('/Users/zhugaofeng/project/EvolveMemory-cluster')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import run_three_arm_fresh_reeval as shared
from evolvemem.api_cache import APICacheTracker, make_tracked_llm_call
from evolvemem.benchmarks import LoCoMoAdapter
from evolvemem.extractor import ExtractionConfig, MemoryExtractor
from evolvemem.layer_metrics import compute_layer_metrics, evidence_session_ids
from evolvemem.multi_retriever import MultiViewIndex
from run_benchmark import _load_key_config, _merge_samples_for_evolution


SOURCE_D = ROOT / 'exp/ablation study/locomo/qwen3.6-flash/evolvemem_arm_d_fresh_reeval'
OUT = ROOT / 'exp/ablation study/locomo/qwen3.6-flash/evolvemem_targeted_extraction_paired'
NAMESPACE = 'targeted-extraction-paired-full-locomo-20260902-v1'
ANSWER_COVERAGE_THRESHOLD = 0.75


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def normalized_content(memory: dict) -> str:
    return ' '.join(str(memory.get('content') or '').lower().split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--concurrency', type=int, default=256)
    parser.add_argument('--extraction-concurrency', type=int, default=64)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    existing_outputs = [path for path in OUT.rglob('*') if path.is_file()]
    if existing_outputs and not args.resume:
        raise FileExistsError(
            f'experiment output is not empty: {OUT}; use --resume to continue'
        )
    OUT.mkdir(parents=True, exist_ok=True)

    adapter = LoCoMoAdapter()
    samples = adapter.load(str(shared.DATA))
    sessions, qa_items = _merge_samples_for_evolution(samples)
    session_map = {session_id: (date_str, turns) for session_id, date_str, turns in sessions}
    qa_by_qid = {shared.qid_of(qa): qa for qa in qa_items}
    memories = json.loads(shared.MEMORIES.read_text())
    if len(qa_items) != 1986 or len(memories) != 5149:
        raise ValueError('full-LoCoMo inputs do not match the expected experiment')

    source_rows = load_jsonl(SOURCE_D / 'D/query_results.jsonl')
    memory_sessions = {str(memory.get('session_id') or '') for memory in memories}
    targets = []
    layer_audit = []
    for row in source_rows:
        trajectory = row['trajectory']
        input_data = trajectory['input']
        extras = (input_data.get('meta') or {}).get('extras') or {}
        metrics = compute_layer_metrics(
            reference=row['reference'],
            memories=memories,
            retrieved=trajectory['retrieval']['final_retrieved'],
            evidence=extras.get('evidence') or [],
            sample_id=str(input_data.get('sample_id') or ''),
            score=float(row['f1']),
            answer_coverage_threshold=ANSWER_COVERAGE_THRESHOLD,
        )
        layer_audit.append({'qid': row['qid'], 'f1': row['f1'], **metrics})
        if float(row['f1']) != 0.0:
            continue
        evidence_sessions = set(metrics['evidence_session_ids'])
        eligible_sessions = sorted(evidence_sessions & memory_sessions)
        if not eligible_sessions or metrics['answer_in_evidence_memory']:
            continue
        qa = qa_by_qid[str(row['qid'])]
        targets.append({
            'qid': str(row['qid']),
            'question': str(row['question']),
            'reference': str(row['reference']),
            'evidence_ids': list(extras.get('evidence') or []),
            'evidence_session_ids': eligible_sessions,
            'qa': qa,
        })

    by_session: dict[str, list[dict]] = defaultdict(list)
    for target in targets:
        for session_id in target['evidence_session_ids']:
            by_session[session_id].append(target)
    if not targets or not by_session:
        raise ValueError('no targeted extraction candidates were identified')

    (OUT / 'source_layer_audit.jsonl').write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in layer_audit)
    )
    (OUT / 'targets.jsonl').write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in targets)
    )

    key_cfg = dict(_load_key_config(str(ROOT / 'openai_key.yaml')))
    key_cfg.update({
        'temperature': 0.0,
        'seed': 20260902,
        'cache_bypass': True,
        'cache_bypass_namespace': NAMESPACE,
    })
    extraction_dir = OUT / 'extraction'
    extraction_dir.mkdir(parents=True, exist_ok=True)
    extraction_tracker = APICacheTracker(
        ledger_path=extraction_dir / 'api_calls.jsonl',
        summary_path=extraction_dir / 'api_cache_summary.json',
    )
    extraction_llm = make_tracked_llm_call(key_cfg, extraction_tracker)
    extractor = MemoryExtractor(
        extraction_llm,
        ExtractionConfig(
            max_retries=3,
            llm_max_tokens=4096,
            llm_temperature=0.0,
            min_restatement_words=3,
        ),
    )
    write_lock = threading.Lock()
    extraction_log = extraction_dir / 'session_results.jsonl'
    completed_extractions: dict[str, dict] = {}
    if args.resume and extraction_log.exists():
        for row in load_jsonl(extraction_log):
            if row.get('success'):
                completed_extractions[str(row['session_id'])] = row
        extraction_log.write_text(
            ''.join(
                json.dumps(row, ensure_ascii=False) + '\n'
                for _, row in sorted(completed_extractions.items())
            )
        )

    def extract_one(session_id: str, session_targets: list[dict]) -> dict:
        if session_id not in session_map:
            return {'session_id': session_id, 'success': False, 'error': 'missing session'}
        date_str, turns = session_map[session_id]
        result = extractor.extract_targeted_evidence(
            turns=turns,
            session_id=session_id,
            date_str=date_str,
            targets=session_targets,
        )
        row = {
            'session_id': session_id,
            'target_qids': sorted({target['qid'] for target in session_targets}),
            'success': result.success,
            'error': result.error,
            'memories': result.memories,
        }
        with write_lock:
            with extraction_log.open('a') as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        return row

    session_results = list(completed_extractions.values())
    pending_sessions = {
        session_id: session_targets
        for session_id, session_targets in by_session.items()
        if session_id not in completed_extractions
    }
    with ThreadPoolExecutor(
        max_workers=min(args.extraction_concurrency, len(pending_sessions) or 1)
    ) as pool:
        futures = {
            pool.submit(extract_one, session_id, session_targets): session_id
            for session_id, session_targets in sorted(pending_sessions.items())
        }
        for completed, future in enumerate(as_completed(futures), 1):
            session_results.append(future.result())
            if completed % 20 == 0 or completed == len(futures):
                print(
                    f'extraction: {completed}/{len(futures)} pending sessions '
                    f'({len(completed_extractions)} reused)',
                    flush=True,
                )
    extraction_tracker.write_summary()

    existing = {normalized_content(memory) for memory in memories}
    targeted_memories = []
    for result in session_results:
        for memory in result.get('memories') or []:
            key = normalized_content(memory)
            if key and key not in existing:
                existing.add(key)
                targeted_memories.append(memory)
    augmented_memories = memories + targeted_memories
    (OUT / 'targeted_memories.json').write_text(
        json.dumps(targeted_memories, ensure_ascii=False, indent=2)
    )
    (OUT / 'augmented_memories.json').write_text(
        json.dumps(augmented_memories, ensure_ascii=False)
    )

    d_manifest = json.loads((SOURCE_D / 'manifest.json').read_text())
    base = d_manifest['simplified_global_config']
    cat5 = d_manifest['cat5_exception_config']
    treatments = {
        shared.qid_of(qa): cat5 if int(qa.get('category', 0)) == 5 else base
        for qa in qa_items
    }
    embedder = shared.SentenceTransformer(str(shared.EMBED), device='cpu')
    shared.OUT = OUT
    shared.NAMESPACE = NAMESPACE
    control_index = MultiViewIndex(memories, embedder)
    shared.run_arm(
        'control_D', qa_items, treatments, control_index, embedder,
        key_cfg, args.concurrency,
    )
    treatment_index = MultiViewIndex(augmented_memories, embedder)
    shared.run_arm(
        'targeted_D', qa_items, treatments, treatment_index, embedder,
        key_cfg, args.concurrency,
    )

    manifest = {
        'experiment': 'D vs D plus failure-driven targeted evidence extraction',
        'date': '2026-09-02',
        'queries': len(qa_items),
        'base_memories': len(memories),
        'target_queries': len(targets),
        'target_sessions': len(by_session),
        'new_targeted_memories': len(targeted_memories),
        'augmented_memories': len(augmented_memories),
        'answer_coverage_threshold': ANSWER_COVERAGE_THRESHOLD,
        'target_definition': (
            'source D f1=0; gold evidence session has extracted memories; '
            'gold answer token coverage in those memories is below 0.75'
        ),
        'gold_answer_in_extraction_prompt': False,
        'namespace': NAMESPACE,
        'seed': 20260902,
        'temperature': 0.0,
        'api_concurrency': args.concurrency,
        'extraction_concurrency': args.extraction_concurrency,
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
