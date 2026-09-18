#!/usr/bin/env python3
"""Run Arm D: simplified global config with an explicit Cat5 exception."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path('/Users/zhugaofeng/project/EvolveMemory-cluster')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import run_three_arm_fresh_reeval as shared
from evolvemem.benchmarks import LoCoMoAdapter
from evolvemem.multi_retriever import MultiViewIndex
from run_benchmark import _load_key_config, _merge_samples_for_evolution


OUT = ROOT / 'exp/ablation study/locomo/qwen3.6-flash/evolvemem_arm_d_fresh_reeval'
NAMESPACE = 'arm-d-full-locomo-20260901-v1'
ABC = ROOT / 'exp/ablation study/locomo/qwen3.6-flash/evolvemem_three_arm_fresh_reeval'
MAIN_CONFIG_ID = '2a166cfbe8e62d65'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--concurrency', type=int, default=256)
    args = parser.parse_args()

    samples = LoCoMoAdapter().load(str(shared.DATA))
    _, qa_items = _merge_samples_for_evolution(samples)
    if len(qa_items) != 1986:
        raise ValueError(f'expected 1986 queries, got {len(qa_items)}')
    memories = json.loads(shared.MEMORIES.read_text())
    if len(memories) != 5149:
        raise ValueError(f'expected 5149 memories, got {len(memories)}')

    b_summary = json.loads((ABC / 'B/summary.json').read_text())
    base = dict(b_summary['config_table'][MAIN_CONFIG_ID])
    cat5 = dict(base)
    cat5['locomo_cat5_mcq'] = True
    treatments = {}
    counts = {'simplified_global': 0, 'cat5_exception': 0}
    for qa in qa_items:
        qid = shared.qid_of(qa)
        if int(qa.get('category', 0)) == 5:
            treatments[qid] = cat5
            counts['cat5_exception'] += 1
        else:
            treatments[qid] = base
            counts['simplified_global'] += 1
    if counts != {'simplified_global': 1540, 'cat5_exception': 446}:
        raise ValueError(f'unexpected category split: {counts}')

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        'experiment': 'full-LoCoMO Arm D fresh re-evaluation',
        'arm': 'D: simplified global config plus explicit Cat5 MCQ exception',
        'data': str(shared.DATA),
        'memories': str(shared.MEMORIES),
        'memory_count': len(memories),
        'query_count': len(qa_items),
        'assignment_counts': counts,
        'namespace': NAMESPACE,
        'seed': 20260901,
        'temperature': 0.0,
        'api_concurrency': args.concurrency,
        'base_config_id_from_arm_b': MAIN_CONFIG_ID,
        'simplified_global_config': base,
        'cat5_exception_config': cat5,
        'implementation_note': (
            'Two explicit per-query configs are used instead of per_category_overrides so the '
            'LoCoMo answer-prompt handler flag is present in the effective execution config.'
        ),
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    key_cfg = dict(_load_key_config(str(ROOT / 'openai_key.yaml')))
    key_cfg.update({
        'temperature': 0.0,
        'seed': 20260901,
        'cache_bypass': True,
        'cache_bypass_namespace': NAMESPACE,
    })
    embedder = shared.SentenceTransformer(str(shared.EMBED), device='cpu')
    index = MultiViewIndex(memories, embedder)
    shared.OUT = OUT
    shared.NAMESPACE = NAMESPACE
    shared.run_arm('D', qa_items, treatments, index, embedder, key_cfg, args.concurrency)


if __name__ == '__main__':
    main()
