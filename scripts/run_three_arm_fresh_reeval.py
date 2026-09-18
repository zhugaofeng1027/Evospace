#!/usr/bin/env python3
"""Fresh full-LoCoMo A/B/C re-evaluation with qid-aligned treatments."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path('/Users/zhugaofeng/project/EvolveMemory-cluster')
sys.path.insert(0, str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import torch
from sentence_transformers import SentenceTransformer

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from evolvemem.api_cache import APICacheTracker, make_tracked_llm_call
from evolvemem.benchmarks import LoCoMoAdapter
from evolvemem.evolution import EvolutionConfig, EvolutionEngine
from evolvemem.multi_retriever import MultiViewIndex, RetrievalConfig
from run_benchmark import _load_key_config, _merge_samples_for_evolution

RR084 = Path('/Users/zhugaofeng/Documents/EvolveMem/.tmp/policy-card-core-20260826/experiments/rr084_native_parity/native_full_20260821T060554Z')
RR085 = ROOT / 'exp/baseline/locomo/qwen3.6-flash/evolvemem_query_level/native_full_20260821T070720Z'
MEMORIES = ROOT / 'data/Users/zhugaofeng/project/EvolveMemory-cluster/data/extracted_memories.json'
DATA = ROOT / 'data/locomo10.json'
EMBED = ROOT / 'model/embedding'
OUT = ROOT / 'exp/ablation study/locomo/qwen3.6-flash/evolvemem_three_arm_fresh_reeval'
NAMESPACE = 'three-arm-full-locomo-20260901-v1'


def qid_of(qa: dict[str, Any]) -> str:
    return str((qa.get('meta') or {}).get('qid') or '')


def load_configs() -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    analysis = json.loads((RR084 / 'analysis.json').read_text())
    global_info = analysis['global']
    best_round = int(global_info['best_round'])
    arm_a = next(row['retrieval_config'] for row in global_info['trajectory']
                 if int(row['round']) == best_round)
    per_query = {}
    with (RR085 / 'query_compact_results.jsonl').open() as handle:
        for line in handle:
            row = json.loads(line)
            per_query[str(row['unit'])] = row['final_config']
    arm_c = dict(arm_a)
    arm_c.update({
        'locomo_cat1_single_fact': True,
        'locomo_cat2_temporal_format': True,
        'locomo_cat3_inferential_nuanced': True,
        'locomo_cat4_verbatim_copy': True,
        'locomo_cat5_mcq': True,
    })
    return arm_a, per_query, arm_c


def serialize_result(result: Any, arm: str, config_id: str) -> dict[str, Any]:
    value = asdict(result)
    return {
        'arm': arm,
        'qid': value.get('qid'),
        'qtype': value.get('qtype'),
        'category': value.get('category'),
        'question': value.get('question'),
        'prediction': value.get('prediction'),
        'reference': value.get('reference'),
        'f1': value.get('f1'),
        'metrics': value.get('metrics'),
        'retrieved_count': value.get('retrieved_count'),
        'retrieved_sources': value.get('retrieved_sources'),
        'config_id': config_id,
        'trajectory': value.get('trajectory'),
    }


def config_key(config: dict[str, Any]) -> str:
    import hashlib
    raw = json.dumps(config, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def run_arm(
    arm: str,
    qa_items: list[dict[str, Any]],
    config_by_qid: dict[str, dict[str, Any]],
    index: MultiViewIndex,
    embedder: Any,
    key_cfg: dict[str, Any],
    concurrency: int,
) -> None:
    arm_dir = OUT / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    ledger = arm_dir / 'api_calls.jsonl'
    if ledger.exists():
        ledger.unlink()
    tracker = APICacheTracker(
        ledger_path=ledger,
        summary_path=arm_dir / 'api_cache_summary.json',
    )
    llm = make_tracked_llm_call(key_cfg, tracker)
    engine = EvolutionEngine(
        llm_call=llm,
        embedder=embedder,
        config=EvolutionConfig(
            max_rounds=1,
            api_concurrency=concurrency,
            cache_dir=str(arm_dir / 'cache'),
            results_dir=str(arm_dir),
        ),
        adapter=LoCoMoAdapter(),
        llm_call_factory=lambda _: llm,
    )
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    configs: dict[str, dict[str, Any]] = {}
    for qa in qa_items:
        qid = qid_of(qa)
        config = config_by_qid[qid]
        key = config_key(config)
        configs[key] = config
        groups[key].append(qa)

    output_path = arm_dir / 'query_results.jsonl'
    completed = set()
    if output_path.exists():
        for line in output_path.open():
            completed.add(json.loads(line)['qid'])
    started = time.time()
    with output_path.open('a') as output:
        for group_number, (key, group) in enumerate(groups.items(), 1):
            pending = [qa for qa in group if qid_of(qa) not in completed]
            if not pending:
                continue
            config = RetrievalConfig(**configs[key])
            results = engine._evaluate_qa(index, pending, config)
            for result in results:
                output.write(json.dumps(serialize_result(result, arm, key), ensure_ascii=False) + '\n')
                output.flush()
            print(f'{arm}: group {group_number}/{len(groups)}, completed {len(completed) + sum(1 for _ in output_path.open())}/{len(qa_items)}', flush=True)
    tracker.write_summary()
    rows = [json.loads(line) for line in output_path.open()]
    meta = {
        'arm': arm,
        'n_queries': len(rows),
        'mean_f1': sum(float(row['f1']) for row in rows) / len(rows),
        'config_count': len(groups),
        'config_table': configs,
        'temperature': float(key_cfg.get('temperature', 0.0)),
        'seed': key_cfg.get('seed'),
        'cache_bypass': bool(key_cfg.get('cache_bypass', False)),
        'cache_bypass_namespace': key_cfg.get(
            'cache_bypass_namespace', NAMESPACE,
        ),
        'api_concurrency': concurrency,
        'duration_seconds': time.time() - started,
    }
    (arm_dir / 'summary.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--concurrency', type=int, default=256)
    parser.add_argument('--arms', default='A,B,C')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    adapter = LoCoMoAdapter()
    samples = adapter.load(str(DATA))
    _, qa_items = _merge_samples_for_evolution(samples)
    if len(qa_items) != 1986:
        raise ValueError(f'expected 1986 queries, got {len(qa_items)}')
    memories = json.loads(MEMORIES.read_text())
    if len(memories) != 5149:
        raise ValueError(f'expected 5149 memories, got {len(memories)}')
    embedder = SentenceTransformer(str(EMBED), device='cpu')
    index = MultiViewIndex(memories, embedder)
    arm_a, per_query, arm_c = load_configs()
    qids = {qid_of(qa) for qa in qa_items}
    if set(per_query) != qids:
        raise ValueError('per-query config mapping does not match the 1986-QA dataset')
    treatments = {
        'A': {qid: arm_a for qid in qids},
        'B': per_query,
        'C': {qid: arm_c for qid in qids},
    }
    key_cfg = dict(_load_key_config(str(ROOT / 'openai_key.yaml')))
    key_cfg.update({
        'temperature': 0.0,
        'seed': 20260901,
        'cache_bypass': True,
        'cache_bypass_namespace': NAMESPACE,
    })
    manifest = {
        'experiment': 'full-LoCoMo three-arm fresh re-evaluation',
        'arms': {
            'A': 'RR084 global best-round incumbent configuration',
            'B': 'RR085 per-query final configuration',
            'C': 'Arm A plus all five LoCoMo category handlers',
        },
        'data': str(DATA),
        'memories': str(MEMORIES),
        'memory_count': len(memories),
        'query_count': len(qa_items),
        'namespace': NAMESPACE,
        'seed': 20260901,
        'temperature': 0.0,
        'api_concurrency': args.concurrency,
        'arm_a_config': arm_a,
        'arm_c_config': arm_c,
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    for arm in [item.strip() for item in args.arms.split(',') if item.strip()]:
        run_arm(arm, qa_items, treatments[arm], index, embedder, key_cfg, args.concurrency)


if __name__ == '__main__':
    main()
