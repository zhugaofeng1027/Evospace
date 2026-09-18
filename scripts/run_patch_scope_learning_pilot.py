#!/usr/bin/env python3
"""Evaluate frozen patch-scope arms on the offline pilot manifest.

This runner evaluates scope policies only. It does not learn rules or select
examples using answer feedback; a learned policy must be supplied as a frozen
JSON gate file.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path('/Users/zhugaofeng/project/EvolveMemory-cluster')
sys.path.insert(0, str(ROOT))
import run_three_arm_fresh_reeval as shared
from evolvemem.benchmarks import LoCoMoAdapter
from run_benchmark import _merge_samples_for_evolution

PILOT = ROOT / 'exp/patch_scope_learning_pilot'
MANIFEST = PILOT / 'pilot_manifest.json'
BASE_MEMORIES = ROOT / 'data/Users/zhugaofeng/project/EvolveMemory-cluster/data/extracted_memories.json'
CONFIG = ROOT / 'exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/seed_20260903/config_evolution/native_config_loop/evolution_summary.json'
EMBED = ROOT / 'model/embedding'


def load_scope_memories(arm: str, manifest: dict, qa_items: list[dict]) -> list[dict]:
    patches = json.loads((PILOT / 'candidate_patches.json').read_text())
    patch_by_id = {f'P{i:02d}': row for i, row in enumerate(patches, 1)}
    qa_by_qid = {str((qa.get('meta') or {}).get('qid')): qa for qa in qa_items}
    all_by_conv: dict[str, list[str]] = {}
    for qid in qa_by_qid:
        all_by_conv.setdefault(qid.rsplit('-', 1)[0], []).append(qid)
    learned = {}
    gate_path = PILOT / 'learned_gate.json'
    if arm == 'learned_gate':
        if not gate_path.exists():
            raise FileNotFoundError(f'learned_gate arm requires frozen gate file: {gate_path}')
        learned = json.loads(gate_path.read_text())

    additions = []
    for unit in manifest['units']:
        patch_id = unit['patch_id']
        patch = patch_by_id[patch_id]
        target = str(patch['qid'])
        related = [str(row['qid']) for row in unit['related']]
        if arm == 'strict_qid':
            visible = [target]
        elif arm == 'fixed_gate':
            visible = [target] + related
        elif arm == 'conversation_open':
            visible = list(all_by_conv.get(target.rsplit('-', 1)[0], [target]))
        elif arm == 'learned_gate':
            visible = list(learned.get(patch_id, [target]))
        else:
            raise ValueError(f'unknown arm: {arm}')
        additions.append({
            'content': patch['patch_content'],
            'keywords': [],
            'timestamp': None,
            'location': None,
            'persons': [],
            'entities': [],
            'topic': f'pilot_patch_{patch_id}',
            'session_id': patch['session_id'],
            'verbatim_spans': patch.get('verbatim_spans') or [],
            'dia_ids': patch.get('dia_ids') or [],
            'target_qids': sorted(set(visible)),
            'source_patch_id': patch_id,
            'scope_arm': arm,
        })
    return json.loads(BASE_MEMORIES.read_text()) + additions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=('strict_qid', 'fixed_gate', 'learned_gate', 'conversation_open', 'direct_original_retrieval_baseline'), required=True)
    parser.add_argument('--concurrency', type=int, default=32)
    parser.add_argument('--seed', type=int, default=20260903)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    if args.arm == 'direct_original_retrieval_baseline':
        raise NotImplementedError('direct-original-retrieval baseline requires a separate non-memory index adapter')
    samples = LoCoMoAdapter().load(str(shared.DATA))
    _, all_qa = _merge_samples_for_evolution(samples)
    selected = {unit['target']['qid'] for unit in manifest['units']}
    selected.update(q['qid'] for unit in manifest['units'] for q in unit['related'])
    selected.update(q['qid'] for unit in manifest['units'] for q in unit['hard_negative'])
    qa_items = [qa for qa in all_qa if str((qa.get('meta') or {}).get('qid')) in selected]
    expected_unique = int(manifest.get('unique_query_count', manifest['total_query_slots']))
    if len(qa_items) != expected_unique:
        raise RuntimeError(f'manifest/query mismatch: selected={len(qa_items)} expected_unique={expected_unique}')
    config = json.loads(CONFIG.read_text())['final_config']
    memories = load_scope_memories(args.arm, manifest, all_qa)
    out = PILOT / 'runs' / f'{args.arm}_seed_{args.seed}'
    if args.dry_run:
        print(json.dumps({'arm': args.arm, 'queries': len(qa_items), 'memories': len(memories), 'output': str(out)}, indent=2))
        return
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'output already exists: {out}')
    out.mkdir(parents=True, exist_ok=True)
    key_cfg = dict(shared._load_key_config(str(ROOT / 'openai_key.yaml')))
    key_cfg.update({'temperature': 0.0, 'seed': args.seed, 'cache_bypass': False, 'prompt_cache_key': f'patch-scope-pilot:{args.arm}:v1'})
    shared.OUT = out
    shared.NAMESPACE = f'patch-scope-pilot-{args.arm}-{args.seed}'
    embedder = shared.SentenceTransformer(str(EMBED), device='cpu')
    configs = {str((qa.get('meta') or {}).get('qid')): config for qa in qa_items}
    index = shared.MultiViewIndex(memories, embedder, query_scoped_targeting=True)
    shared.run_arm(args.arm, qa_items, configs, index, embedder, key_cfg, args.concurrency)


if __name__ == '__main__':
    main()
