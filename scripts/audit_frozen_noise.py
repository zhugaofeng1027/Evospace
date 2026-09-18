#!/usr/bin/env python3
"""Audit cross-rollout query noise for frozen-global experiments."""
from __future__ import annotations
import json, statistics
from collections import Counter
from pathlib import Path

ROOT = Path('/Users/zhugaofeng/project/EvolveMemory-cluster/exp/cluster-routed')
RUNS = [ROOT / f'frozen_global_repeat{i}' for i in (1, 2, 3)]
OUT = ROOT / 'frozen_global_noise_audit.json'

def main() -> None:
    values = {}
    actions = {}
    temperatures = Counter()
    cache_scopes = Counter()
    for run_index, run in enumerate(RUNS, 1):
        api = run / 'api_calls.jsonl'
        for line in api.open():
            row = json.loads(line)
            temperatures[str(row.get('temperature'))] += 1
            cache_scopes[str(row.get('cache_scope'))] += 1
        for path in sorted(run.glob('round_*/raw_results.jsonl')):
            round_id = int(path.parent.name.split('_')[1])
            for line in path.open():
                row = json.loads(line)
                qid = row['qid']
                key = (round_id, qid)
                values.setdefault(key, {})[run_index] = float(row.get('primary', 0.0))
                routing = ((row.get('trajectory') or {}).get('input') or {}).get('cluster_routing') or {}
                actions.setdefault(key, {})[run_index] = routing.get('selected_action_id')

    rounds = []
    high_variance = {}
    for round_id in range(8):
        rows = []
        for (r, qid), per_run in values.items():
            if r != round_id or len(per_run) != 3:
                continue
            xs = [per_run[i] for i in (1, 2, 3)]
            rows.append({'qid': qid, 'values': xs, 'mean': statistics.mean(xs),
                         'sd': statistics.stdev(xs)})
        means = [x['mean'] for x in rows]
        rounds.append({'round': round_id, 'n_queries': len(rows),
                       'mean_f1': statistics.mean(means) if means else None,
                       'sd_query_means': statistics.stdev(means) if len(means) > 1 else None,
                       'mean_cross_run_query_sd': statistics.mean(x['sd'] for x in rows) if rows else None,
                       'max_cross_run_query_sd': max((x['sd'] for x in rows), default=None),
                       'n_query_sd_ge_0_3': sum(x['sd'] >= 0.3 for x in rows)})
        high_variance[str(round_id)] = sorted(rows, key=lambda x: (-x['sd'], x['qid']))[:32]

    action_flips = []
    for (round_id, qid), per_run in actions.items():
        if len(per_run) == 3 and len(set(per_run.values())) > 1:
            action_flips.append({'round': round_id, 'qid': qid, 'actions': per_run})
    result = {
        'experiment': 'frozen-global cluster routing',
        'runs': [r.name for r in RUNS],
        'metric': 'primary (Token-F1)',
        'rounds': rounds,
        'high_variance_top32_by_round': high_variance,
        'action_flip_count': len(action_flips),
        'action_flips': action_flips,
        'api_temperature_counts': dict(temperatures),
        'api_cache_scope_counts': dict(cache_scopes),
        'interpretation': {
            'cross_run_query_sd_is_not_round_mean_se': True,
            'k5_requires_cache_bypass_or_unique_sampling_key': True,
            'temperature_zero_does_not_guarantee_provider_determinism': True,
        },
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'path': str(OUT), 'action_flip_count': len(action_flips),
                      'temperature_counts': dict(temperatures)}, ensure_ascii=False))

if __name__ == '__main__':
    main()
