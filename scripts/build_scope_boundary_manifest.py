#!/usr/bin/env python3
"""Freeze the three-patch scope-boundary pilot from audited candidates."""
from __future__ import annotations
import csv, json
from pathlib import Path

ROOT = Path('/Users/zhugaofeng/project/EvolveMemory-cluster')
PILOT = ROOT / 'exp/locomo/qwen3.6-flash/patch_scope_learning_pilot'
OUT = ROOT / 'exp/locomo/qwen3.6-flash/patch_scope_boundary_pilot/manifest.json'

CHOICES = {
    'P04': {'related': ['conv-42-0', 'conv-42-1'], 'hard': ['conv-42-84', 'conv-42-105']},
    'P28': {'related': ['conv-44-46', 'conv-44-129'], 'hard': ['conv-44-22', 'conv-44-59']},
    'P30': {'related': ['conv-44-34', 'conv-44-117'], 'hard': ['conv-44-114', 'conv-44-26']},
}

def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

patches = {r['patch_id']: r for r in rows(PILOT / 'candidate_patches_audit.csv')}
candidates = {(r['patch_id'], r['candidate_qid']): r for r in rows(PILOT / 'scope_candidates_audited_assistant.csv')}
units = []
seen = set()
for pid, choice in CHOICES.items():
    p = patches[pid]
    if p['category'] == '5':
        raise RuntimeError(f'{pid} is Cat5')
    if any(p[k].lower() != 'yes' for k in ('keep_patch', 'fact_supported', 'target_match', 'provenance_ok')):
        raise RuntimeError(f'{pid} failed patch audit')
    target = p['qid']
    qids = [target] + choice['related'] + choice['hard']
    if len(qids) != len(set(qids)) or seen.intersection(qids):
        raise RuntimeError(f'query overlap in {pid}')
    seen.update(qids)
    def make(qid):
        r = candidates[(pid, qid)]
        if r['human_keep'].lower() != 'yes':
            raise RuntimeError(f'{pid}/{qid} not human-approved')
        return {'qid': qid, 'question': r['candidate_question'], 'reference': r['candidate_reference'], 'category': r['candidate_category'], 'conflict_type': r['human_conflict_type']}
    units.append({
        'patch_id': pid,
        'category': int(p['category']),
        'target': {'qid': target, 'question': p['question'], 'reference': p['reference']},
        'patch': {'content': p['patch_content'], 'session_id': p['session_id'], 'dia_ids': [x for x in p['dia_ids'].split(',') if x]},
        'related': [make(q) for q in choice['related']],
        'hard_negative': [make(q) for q in choice['hard']],
    })

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({
    'experiment': 'scope boundary paired pilot',
    'status': 'ready_to_run',
    'backbone': 'qwen3.6-flash',
    'patches': 3,
    'queries_per_patch': {'target': 1, 'related': 2, 'hard_negative': 2},
    'unique_query_count': len(seen),
    'replicates_per_condition': 2,
    'conditions': ['no_patch', 'forced_patch_visible'],
    'cat5_policy': 'excluded',
    'invalid_policy': "empty, '{', parse fallback, or truncated answers are invalid and excluded from paired scoring",
    'units': units,
}, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'output': str(OUT), 'patches': 3, 'unique_qids': len(seen)}, indent=2))
