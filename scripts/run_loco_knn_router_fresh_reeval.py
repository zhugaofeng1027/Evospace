#!/usr/bin/env python3
"""Conversation-held-out same-category 1-NN router and fresh evaluation."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path('/Users/zhugaofeng/project/EvolveMemory-cluster')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import run_three_arm_fresh_reeval as shared
from evolvemem.benchmarks import LoCoMoAdapter
from evolvemem.multi_retriever import MultiViewIndex
from run_benchmark import _load_key_config, _merge_samples_for_evolution


ABC = ROOT / 'exp/ablation study/locomo/qwen3.6-flash/evolvemem_three_arm_fresh_reeval'
ARM_D = ROOT / 'exp/ablation study/locomo/qwen3.6-flash/evolvemem_arm_d_fresh_reeval'
OUT = ROOT / 'exp/ablation study/locomo/qwen3.6-flash/evolvemem_loco_knn_router_fresh_reeval'
NAMESPACE = 'loco-knn-router-full-locomo-20260901-v1'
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

    b_rows = [
        json.loads(line) for line in (ABC / 'B/query_results.jsonl').open()
    ]
    b_by_qid = {str(row['qid']): row for row in b_rows}
    b_summary = json.loads((ABC / 'B/summary.json').read_text())
    config_table = b_summary['config_table']
    d_manifest = json.loads((ARM_D / 'manifest.json').read_text())
    d_base = d_manifest['simplified_global_config']
    d_cat5 = d_manifest['cat5_exception_config']

    qids = [shared.qid_of(qa) for qa in qa_items]
    if set(qids) != set(b_by_qid):
        raise ValueError('query-level labels do not match full-LoCoMo qids')

    embedder = shared.SentenceTransformer(str(shared.EMBED), device='cpu')
    questions = [str(qa['question']) for qa in qa_items]
    vectors = np.asarray(
        embedder.encode(
            questions,
            batch_size=128,
            show_progress_bar=True,
            normalize_embeddings=True,
        ),
        dtype=np.float32,
    )
    categories = np.array([int(qa.get('category', 0)) for qa in qa_items])
    conversations = np.array([str(qa.get('_sample_id') or '') for qa in qa_items])

    treatments = {}
    assignments = []
    for idx, qa in enumerate(qa_items):
        qid = qids[idx]
        category = int(categories[idx])
        held_out = conversations[idx]
        if category == 5:
            treatments[qid] = d_cat5
            assignments.append({
                'qid': qid,
                'conversation_id': held_out,
                'category': category,
                'question': qa['question'],
                'assignment_type': 'cat5_d_fallback',
                'selected_config_id': shared.config_key(d_cat5),
                'neighbor_qid': None,
                'neighbor_conversation_id': None,
                'neighbor_similarity': None,
                'neighbor_original_config_id': None,
            })
            continue

        candidates = np.flatnonzero(
            (conversations != held_out) & (categories == category)
        )
        if not len(candidates):
            raise ValueError(f'no training candidates for qid={qid}, category={category}')
        similarities = vectors[candidates] @ vectors[idx]
        neighbor_idx = int(candidates[int(np.argmax(similarities))])
        neighbor_qid = qids[neighbor_idx]
        neighbor_config_id = str(b_by_qid[neighbor_qid]['config_id'])
        if neighbor_config_id == MAIN_CONFIG_ID:
            selected = d_base
            assignment_type = 'global_fallback'
        else:
            if neighbor_config_id not in config_table:
                raise ValueError(f'missing training config {neighbor_config_id}')
            selected = config_table[neighbor_config_id]
            assignment_type = 'knn_exception'
        treatments[qid] = selected
        assignments.append({
            'qid': qid,
            'conversation_id': held_out,
            'category': category,
            'question': qa['question'],
            'assignment_type': assignment_type,
            'selected_config_id': shared.config_key(selected),
            'neighbor_qid': neighbor_qid,
            'neighbor_conversation_id': conversations[neighbor_idx],
            'neighbor_similarity': float(similarities.max()),
            'neighbor_original_config_id': neighbor_config_id,
        })

    assignment_by_qid = {row['qid']: row for row in assignments}
    for qa in qa_items:
        qid = shared.qid_of(qa)
        qa.setdefault('meta', {})['router_assignment'] = assignment_by_qid[qid]

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'assignments.jsonl').open('w') as handle:
        for row in assignments:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    assignment_counts = Counter(row['assignment_type'] for row in assignments)
    selected_config_counts = Counter(row['selected_config_id'] for row in assignments)
    manifest = {
        'experiment': 'full-LoCoMo leave-one-conversation-out 1-NN router',
        'router': {
            'folds': 10,
            'held_out_unit': 'conversation',
            'features': 'normalized local question embeddings',
            'neighbor_pool': 'same category, other nine conversations only',
            'k': 1,
            'cat5_policy': 'always Arm D Cat5 exception config',
            'fallback_policy': 'Arm D simplified global config',
            'exception_policy': 'inherit nearest training query final config',
            'held_out_labels_used': False,
            'held_out_scores_used': False,
            'held_out_configs_used': False,
        },
        'assignment_counts': dict(assignment_counts),
        'selected_config_count': len(selected_config_counts),
        'selected_config_counts': dict(selected_config_counts),
        'data': str(shared.DATA),
        'memories': str(shared.MEMORIES),
        'memory_count': len(memories),
        'query_count': len(qa_items),
        'namespace': NAMESPACE,
        'seed': 20260901,
        'temperature': 0.0,
        'api_concurrency': args.concurrency,
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print('assignment_counts:', dict(assignment_counts), flush=True)
    print('selected_config_count:', len(selected_config_counts), flush=True)

    key_cfg = dict(_load_key_config(str(ROOT / 'openai_key.yaml')))
    key_cfg.update({
        'temperature': 0.0,
        'seed': 20260901,
        'cache_bypass': True,
        'cache_bypass_namespace': NAMESPACE,
    })
    index = MultiViewIndex(memories, embedder)
    shared.OUT = OUT
    shared.NAMESPACE = NAMESPACE
    shared.run_arm(
        'LOCO_KNN', qa_items, treatments, index, embedder, key_cfg, args.concurrency,
    )


if __name__ == '__main__':
    main()
