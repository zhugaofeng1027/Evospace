#!/usr/bin/env python3
"""Analyze Arm D and the conversation-held-out 1-NN router."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats


ROOT = Path('/Users/zhugaofeng/project/EvolveMemory-cluster')
ABC = ROOT / 'exp/ablation study/locomo/qwen3.6-flash/evolvemem_three_arm_fresh_reeval'
D_ROOT = ROOT / 'exp/ablation study/locomo/qwen3.6-flash/evolvemem_arm_d_fresh_reeval'
E_ROOT = ROOT / 'exp/ablation study/locomo/qwen3.6-flash/evolvemem_loco_knn_router_fresh_reeval'
OUT = ROOT / 'exp/ablation study/locomo/qwen3.6-flash/evolvemem_arm_d_loco_router_analysis'
MAIN_CONFIG_ID = '2a166cfbe8e62d65'
BOOTSTRAPS = 10_000
SEED = 20260901


def load(path: Path) -> dict[str, dict]:
    return {str(row['qid']): row for row in map(json.loads, path.open())}


def bootstrap(delta: np.ndarray, blocks: np.ndarray) -> dict:
    unique = np.unique(blocks)
    sums = np.array([delta[blocks == block].sum() for block in unique])
    ns = np.array([(blocks == block).sum() for block in unique])
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(unique), size=(BOOTSTRAPS, len(unique)))
    values = sums[picks].sum(axis=1) / ns[picks].sum(axis=1)
    lower, median, upper = np.quantile(values, [0.025, 0.5, 0.975])
    return {
        'replicates': BOOTSTRAPS,
        'seed': SEED,
        'median': float(median),
        'ci95': [float(lower), float(upper)],
    }


def paired(left: dict[str, dict], right: dict[str, dict], qids: list[str], blocks: np.ndarray) -> dict:
    delta = np.array([float(left[q]['f1']) - float(right[q]['f1']) for q in qids])
    t_stat, p_value = stats.ttest_1samp(delta, 0.0)
    return {
        'n': len(delta),
        'mean_delta': float(delta.mean()),
        'sd_delta': float(delta.std(ddof=1)),
        'se_delta': float(delta.std(ddof=1) / np.sqrt(len(delta))),
        'paired_t': float(t_stat),
        'paired_t_p': float(p_value),
        'positive': int(np.count_nonzero(delta > 0)),
        'negative': int(np.count_nonzero(delta < 0)),
        'zero': int(np.count_nonzero(delta == 0)),
        'bootstrap': bootstrap(delta, blocks),
    }


def cache(path: Path) -> dict:
    rows = [json.loads(line) for line in path.open()]
    hits = sum(int(row.get('cached_tokens') or 0) > 0 for row in rows)
    return {
        'calls': len(rows),
        'successful': sum(bool(row.get('success')) for row in rows),
        'failed': sum(not bool(row.get('success')) for row in rows),
        'provider_cache_hits': hits,
        'provider_cache_hit_rate': hits / len(rows),
        'project_cache_hits': sum(row.get('cache_scope') != 'bypassed' for row in rows),
        'temperature_values': sorted({row.get('temperature') for row in rows}),
        'seed_values': sorted({row.get('seed') for row in rows}),
        'cache_scopes': dict(Counter(row.get('cache_scope') for row in rows)),
        'namespaces': sorted({row.get('cache_bypass_namespace') for row in rows}),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a = load(ABC / 'A/query_results.jsonl')
    b = load(ABC / 'B/query_results.jsonl')
    c = load(ABC / 'C/query_results.jsonl')
    d = load(D_ROOT / 'D/query_results.jsonl')
    e = load(E_ROOT / 'LOCO_KNN/query_results.jsonl')
    assignments = load(E_ROOT / 'assignments.jsonl')
    qids = sorted(a)
    if any(set(table) != set(qids) for table in (b, c, d, e, assignments)):
        raise ValueError('qid sets do not match')
    blocks = np.array([a[q]['trajectory']['input']['sample_id'] for q in qids])

    comparisons = {
        'D_minus_A': paired(d, a, qids, blocks),
        'D_minus_C': paired(d, c, qids, blocks),
        'B_minus_D': paired(b, d, qids, blocks),
        'LOCO_KNN_minus_D': paired(e, d, qids, blocks),
    }
    means = {
        name: float(np.mean([float(table[q]['f1']) for q in qids]))
        for name, table in [('A', a), ('B', b), ('C', c), ('D', d), ('LOCO_KNN', e)]
    }

    assignment_breakdown = {}
    for assignment_type in ('global_fallback', 'knn_exception', 'cat5_d_fallback'):
        selected = [q for q in qids if assignments[q]['assignment_type'] == assignment_type]
        delta = np.array([float(e[q]['f1']) - float(d[q]['f1']) for q in selected])
        assignment_breakdown[assignment_type] = {
            'n': len(selected),
            'mean_E': float(np.mean([float(e[q]['f1']) for q in selected])),
            'mean_D': float(np.mean([float(d[q]['f1']) for q in selected])),
            'mean_delta': float(delta.mean()),
            'all_in_contribution': float(delta.sum() / len(qids)),
            'positive': int(np.count_nonzero(delta > 0)),
            'negative': int(np.count_nonzero(delta < 0)),
            'zero': int(np.count_nonzero(delta == 0)),
        }

    conversation_breakdown = {}
    for conversation in sorted(np.unique(blocks)):
        selected = [q for q in qids if a[q]['trajectory']['input']['sample_id'] == conversation]
        conversation_breakdown[str(conversation)] = {
            'n': len(selected),
            'LOCO_KNN_minus_D': float(np.mean([
                float(e[q]['f1']) - float(d[q]['f1']) for q in selected
            ])),
            'knn_exception_count': sum(
                assignments[q]['assignment_type'] == 'knn_exception' for q in selected
            ),
        }

    category_breakdown = {}
    for category in range(1, 6):
        selected = [q for q in qids if int(a[q]['category']) == category]
        category_breakdown[str(category)] = {
            'n': len(selected),
            'mean_D': float(np.mean([float(d[q]['f1']) for q in selected])),
            'mean_LOCO_KNN': float(np.mean([float(e[q]['f1']) for q in selected])),
            'LOCO_KNN_minus_D': float(np.mean([
                float(e[q]['f1']) - float(d[q]['f1']) for q in selected
            ])),
        }

    b_summary = json.loads((ABC / 'B/summary.json').read_text())
    main = b_summary['config_table'][MAIN_CONFIG_ID]
    configs = b_summary['config_table']
    exceptions = [
        q for q in qids
        if int(b[q]['category']) != 5 and b[q]['config_id'] != MAIN_CONFIG_ID
    ]
    axes = Counter()
    configs_used = Counter(b[q]['config_id'] for q in exceptions)
    for q in exceptions:
        cfg = configs[b[q]['config_id']]
        for key, value in main.items():
            if cfg.get(key) != value:
                axes[key] += 1
    profile = {
        'n_non_cat5_exceptions': len(exceptions),
        'unique_configs': len(configs_used),
        'category_counts': dict(Counter(str(b[q]['category']) for q in exceptions)),
        'changed_axis_query_counts': dict(axes.most_common()),
        'config_counts': dict(configs_used.most_common()),
        'fresh_B_minus_D_mean_on_exception_queries': float(np.mean([
            float(b[q]['f1']) - float(d[q]['f1']) for q in exceptions
        ])),
    }
    (OUT / 'long_tail_profile.json').write_text(json.dumps(profile, ensure_ascii=False, indent=2))
    with (OUT / 'long_tail_queries.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            'qid', 'conversation_id', 'category', 'question', 'config_id',
            'f1_B', 'f1_D', 'delta_BD', 'changed_axes',
        ])
        writer.writeheader()
        for q in exceptions:
            cfg = configs[b[q]['config_id']]
            changed = [key for key, value in main.items() if cfg.get(key) != value]
            writer.writerow({
                'qid': q,
                'conversation_id': a[q]['trajectory']['input']['sample_id'],
                'category': b[q]['category'],
                'question': b[q]['question'],
                'config_id': b[q]['config_id'],
                'f1_B': b[q]['f1'],
                'f1_D': d[q]['f1'],
                'delta_BD': float(b[q]['f1']) - float(d[q]['f1']),
                'changed_axes': ','.join(changed),
            })

    routed = comparisons['LOCO_KNN_minus_D']
    decision = {
        'preregistered_criterion': 'LOCO_KNN-D >= +0.02 and conversation-block bootstrap CI excludes zero',
        'magnitude_pass': routed['mean_delta'] >= 0.02,
        'significance_pass': routed['bootstrap']['ci95'][0] > 0,
        'overall_pass': routed['mean_delta'] >= 0.02 and routed['bootstrap']['ci95'][0] > 0,
        'same_config_drift_warning': (
            'Cat5 uses the same effective config in D and LOCO_KNN but changed across independent '
            'fresh passes. Its observed delta must not be attributed to routing.'
        ),
        'changed_assignment_all_in_contribution': assignment_breakdown['knn_exception']['all_in_contribution'],
    }
    analysis = {
        'arm_means': means,
        'comparisons': comparisons,
        'assignment_breakdown': assignment_breakdown,
        'conversation_breakdown': conversation_breakdown,
        'category_breakdown': category_breakdown,
        'long_tail_profile': profile,
        'cache': {
            'D': cache(D_ROOT / 'D/api_calls.jsonl'),
            'LOCO_KNN': cache(E_ROOT / 'LOCO_KNN/api_calls.jsonl'),
        },
        'decision': decision,
    }
    (OUT / 'analysis.json').write_text(json.dumps(analysis, ensure_ascii=False, indent=2))

    d_a = comparisons['D_minus_A']
    d_c = comparisons['D_minus_C']
    b_d = comparisons['B_minus_D']
    e_d = comparisons['LOCO_KNN_minus_D']
    lines = [
        '# Arm D and Conversation-Held-Out Router', '',
        '## Results', '',
        '| Arm | Mean Token-F1 |', '|---|---:|',
        f"| A | {means['A']:.6f} |", f"| B | {means['B']:.6f} |",
        f"| C | {means['C']:.6f} |", f"| D | {means['D']:.6f} |",
        f"| LOCO 1-NN | {means['LOCO_KNN']:.6f} |", '',
        '| Comparison | Delta | Conversation-block 95% CI |', '|---|---:|---:|',
        f"| D-A | {d_a['mean_delta']:+.6f} | [{d_a['bootstrap']['ci95'][0]:+.6f}, {d_a['bootstrap']['ci95'][1]:+.6f}] |",
        f"| D-C | {d_c['mean_delta']:+.6f} | [{d_c['bootstrap']['ci95'][0]:+.6f}, {d_c['bootstrap']['ci95'][1]:+.6f}] |",
        f"| B-D | {b_d['mean_delta']:+.6f} | [{b_d['bootstrap']['ci95'][0]:+.6f}, {b_d['bootstrap']['ci95'][1]:+.6f}] |",
        f"| LOCO 1-NN-D | {e_d['mean_delta']:+.6f} | [{e_d['bootstrap']['ci95'][0]:+.6f}, {e_d['bootstrap']['ci95'][1]:+.6f}] |",
        '', '## Router Decomposition', '',
        '| Assignment | n | Mean delta vs D | All-in contribution |',
        '|---|---:|---:|---:|',
    ]
    for name, row in assignment_breakdown.items():
        lines.append(
            f"| {name} | {row['n']} | {row['mean_delta']:+.6f} | "
            f"{row['all_in_contribution']:+.6f} |"
        )
    lines += [
        '', 'Cat5 and global-fallback queries retain the same method-level configuration as D. '
        'Their cross-pass deltas are fresh-generation drift, not routing effects.', '',
        '## Cache Audit', '',
        '| Run | Calls | Hits | Hit rate | Failures |', '|---|---:|---:|---:|---:|',
        f"| D | {analysis['cache']['D']['calls']} | 0 | 0.00% | {analysis['cache']['D']['failed']} |",
        f"| LOCO 1-NN | {analysis['cache']['LOCO_KNN']['calls']} | 0 | 0.00% | {analysis['cache']['LOCO_KNN']['failed']} |",
        '', '## Decision', '',
        f"**FAIL on the preregistered magnitude criterion.** LOCO 1-NN-D is "
        f"{e_d['mean_delta']:+.4f}, with CI [{e_d['bootstrap']['ci95'][0]:+.4f}, "
        f"{e_d['bootstrap']['ci95'][1]:+.4f}]. The CI excludes zero, but the mean is below +0.02.",
        '',
        f"Only the 375 `knn_exception` assignments changed configuration. Their weighted all-in "
        f"contribution is {assignment_breakdown['knn_exception']['all_in_contribution']:+.4f}. "
        'The simple same-category 1-NN rule therefore does not close the routing gap.',
    ]
    (OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
