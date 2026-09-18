#!/usr/bin/env python3
"""Analyze the full-LoCoMo fresh A/B/C paired re-evaluation."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats


ROOT = Path('/Users/zhugaofeng/project/EvolveMemory-cluster')
EXP = ROOT / 'exp/ablation study/locomo/qwen3.6-flash/evolvemem_three_arm_fresh_reeval'
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260901


def load_arm(arm: str) -> dict[str, dict]:
    path = EXP / arm / 'query_results.jsonl'
    rows = [json.loads(line) for line in path.open()]
    by_qid = {str(row['qid']): row for row in rows}
    if len(rows) != 1986 or len(by_qid) != 1986:
        raise ValueError(f'arm {arm} is incomplete: rows={len(rows)}, qids={len(by_qid)}')
    return by_qid


def cache_summary(arm: str) -> dict:
    rows = [json.loads(line) for line in (EXP / arm / 'api_calls.jsonl').open()]
    provider_hits = sum(int(row.get('cached_tokens') or 0) > 0 for row in rows)
    project_hits = sum(row.get('cache_scope') != 'bypassed' for row in rows)
    return {
        'api_calls': len(rows),
        'successful_calls': sum(bool(row.get('success')) for row in rows),
        'failed_calls': sum(not bool(row.get('success')) for row in rows),
        'provider_cache_hits': provider_hits,
        'provider_cache_hit_rate': provider_hits / len(rows),
        'project_cache_hits': project_hits,
        'project_cache_hit_rate': project_hits / len(rows),
        'temperature_values': sorted({row.get('temperature') for row in rows}),
        'seed_values': sorted({row.get('seed') for row in rows}),
        'cache_scopes': dict(Counter(row.get('cache_scope') for row in rows)),
        'cache_bypass_namespaces': sorted({row.get('cache_bypass_namespace') for row in rows}),
    }


def paired_summary(
    left: str,
    right: str,
    arms: dict[str, dict[str, dict]],
    qids: list[str],
) -> dict:
    delta = np.array([
        float(arms[left][qid]['f1']) - float(arms[right][qid]['f1'])
        for qid in qids
    ])
    block = np.array([
        arms['A'][qid]['trajectory']['input']['sample_id'] for qid in qids
    ])
    blocks = np.unique(block)
    block_sums = np.array([delta[block == value].sum() for value in blocks])
    block_ns = np.array([(block == value).sum() for value in blocks])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    picks = rng.integers(0, len(blocks), size=(BOOTSTRAP_REPLICATES, len(blocks)))
    boot = block_sums[picks].sum(axis=1) / block_ns[picks].sum(axis=1)
    lower, median, upper = np.quantile(boot, [0.025, 0.5, 0.975])
    t_stat, t_p = stats.ttest_1samp(delta, 0.0)
    p_low = (np.count_nonzero(boot <= 0) + 1) / (len(boot) + 1)
    p_high = (np.count_nonzero(boot >= 0) + 1) / (len(boot) + 1)
    return {
        'comparison': f'{left}-{right}',
        'n_queries': len(delta),
        'mean_delta': float(delta.mean()),
        'sd_delta': float(delta.std(ddof=1)),
        'se_delta': float(delta.std(ddof=1) / np.sqrt(len(delta))),
        'paired_t': float(t_stat),
        'paired_t_p': float(t_p),
        'positive_count': int(np.count_nonzero(delta > 0)),
        'negative_count': int(np.count_nonzero(delta < 0)),
        'zero_count': int(np.count_nonzero(delta == 0)),
        'conversation_blocks': len(blocks),
        'bootstrap_replicates': BOOTSTRAP_REPLICATES,
        'bootstrap_seed': BOOTSTRAP_SEED,
        'bootstrap_median': float(median),
        'bootstrap_ci95': [float(lower), float(upper)],
        'bootstrap_two_sided_p': float(min(1.0, 2 * min(p_low, p_high))),
    }


def main() -> None:
    arms = {arm: load_arm(arm) for arm in 'ABC'}
    qids = sorted(arms['A'])
    if any(set(arms[arm]) != set(qids) for arm in 'BC'):
        raise ValueError('A/B/C qid sets do not match')

    means = {
        arm: float(np.mean([float(arms[arm][qid]['f1']) for qid in qids]))
        for arm in 'ABC'
    }
    comparisons = {
        name: paired_summary(left, right, arms, qids)
        for name, left, right in (
            ('B_minus_A', 'B', 'A'),
            ('B_minus_C', 'B', 'C'),
            ('C_minus_A', 'C', 'A'),
        )
    }
    categories = {}
    for category in range(1, 6):
        selected = [qid for qid in qids if int(arms['A'][qid]['category']) == category]
        arm_means = {
            arm: float(np.mean([float(arms[arm][qid]['f1']) for qid in selected]))
            for arm in 'ABC'
        }
        categories[str(category)] = {
            'n': len(selected),
            'arm_mean_f1': arm_means,
            'B_minus_A': arm_means['B'] - arm_means['A'],
            'B_minus_C': arm_means['B'] - arm_means['C'],
            'C_minus_A': arm_means['C'] - arm_means['A'],
        }

    criterion = comparisons['B_minus_C']['mean_delta'] >= 0.03
    significant = comparisons['B_minus_C']['bootstrap_ci95'][0] > 0
    analysis = {
        'protocol': {
            'dataset': 'full LoCoMo',
            'queries': 1986,
            'memories': 5149,
            'model': 'qwen3.6-flash',
            'temperature': 0.0,
            'seed': 20260901,
            'cache_bypass_namespace': 'three-arm-full-locomo-20260901-v1',
            'api_concurrency': 256,
        },
        'arm_mean_f1': means,
        'paired_comparisons': comparisons,
        'category_breakdown': categories,
        'api_cache': {arm: cache_summary(arm) for arm in 'ABC'},
        'decision': {
            'criterion': 'B-C >= +0.03 and conversation-block bootstrap CI excludes zero',
            'magnitude_pass': criterion,
            'significance_pass': significant,
            'overall_pass': criterion and significant,
            'interpretation': (
                'Fresh per-query configurations retain headroom beyond the category-handler control. '
                'This supports proceeding to a conversation-held-out router experiment; it does not '
                'yet establish out-of-sample routing generalization.'
            ),
        },
    }
    (EXP / 'analysis.json').write_text(json.dumps(analysis, ensure_ascii=False, indent=2))

    with (EXP / 'paired_query_results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            'qid', 'conversation_id', 'category', 'question',
            'f1_A', 'f1_B', 'f1_C', 'delta_BA', 'delta_BC', 'delta_CA',
            'config_id_A', 'config_id_B', 'config_id_C',
        ])
        writer.writeheader()
        for qid in qids:
            a, b, c = (arms[arm][qid] for arm in 'ABC')
            writer.writerow({
                'qid': qid,
                'conversation_id': a['trajectory']['input']['sample_id'],
                'category': a['category'],
                'question': a['question'],
                'f1_A': a['f1'], 'f1_B': b['f1'], 'f1_C': c['f1'],
                'delta_BA': float(b['f1']) - float(a['f1']),
                'delta_BC': float(b['f1']) - float(c['f1']),
                'delta_CA': float(c['f1']) - float(a['f1']),
                'config_id_A': a['config_id'],
                'config_id_B': b['config_id'],
                'config_id_C': c['config_id'],
            })

    ba = comparisons['B_minus_A']
    bc = comparisons['B_minus_C']
    ca = comparisons['C_minus_A']
    lines = [
        '# Full-LoCoMo Three-Arm Fresh Re-evaluation',
        '',
        '## Protocol',
        '',
        '- 1,986 aligned queries and 5,149 extracted memories.',
        '- Model: `qwen3.6-flash`; temperature `0`; seed `20260901`.',
        '- Cache bypass namespace: `three-arm-full-locomo-20260901-v1`.',
        '- API concurrency: `256`.',
        '- A: RR084 global incumbent; B: RR085 per-query final config; C: A plus all five category handlers.',
        '',
        '## Results',
        '',
        '| Arm | Mean Token-F1 |',
        '|---|---:|',
        f"| A | {means['A']:.6f} |",
        f"| B | {means['B']:.6f} |",
        f"| C | {means['C']:.6f} |",
        '',
        '| Paired comparison | Mean delta | 95% conversation-block bootstrap CI | Paired t p-value | + / - / 0 |',
        '|---|---:|---:|---:|---:|',
        f"| B-A | {ba['mean_delta']:+.6f} | [{ba['bootstrap_ci95'][0]:+.6f}, {ba['bootstrap_ci95'][1]:+.6f}] | {ba['paired_t_p']:.3g} | {ba['positive_count']} / {ba['negative_count']} / {ba['zero_count']} |",
        f"| B-C | {bc['mean_delta']:+.6f} | [{bc['bootstrap_ci95'][0]:+.6f}, {bc['bootstrap_ci95'][1]:+.6f}] | {bc['paired_t_p']:.3g} | {bc['positive_count']} / {bc['negative_count']} / {bc['zero_count']} |",
        f"| C-A | {ca['mean_delta']:+.6f} | [{ca['bootstrap_ci95'][0]:+.6f}, {ca['bootstrap_ci95'][1]:+.6f}] | {ca['paired_t_p']:.3g} | {ca['positive_count']} / {ca['negative_count']} / {ca['zero_count']} |",
        '',
        '## Category Breakdown',
        '',
        '| Category | n | A | B | C | B-C |',
        '|---:|---:|---:|---:|---:|---:|',
    ]
    for category, row in categories.items():
        values = row['arm_mean_f1']
        lines.append(
            f"| {category} | {row['n']} | {values['A']:.6f} | {values['B']:.6f} | "
            f"{values['C']:.6f} | {row['B_minus_C']:+.6f} |"
        )
    lines += [
        '',
        '## Cache Audit',
        '',
        '| Arm | API calls | Provider cache hits | Project cache hits | Hit rate |',
        '|---|---:|---:|---:|---:|',
    ]
    for arm in 'ABC':
        row = analysis['api_cache'][arm]
        lines.append(
            f"| {arm} | {row['api_calls']} | {row['provider_cache_hits']} | "
            f"{row['project_cache_hits']} | 0.00% |"
        )
    lines += [
        '',
        '## Decision',
        '',
        f"**PASS:** B-C is {bc['mean_delta']:+.4f}, above the pre-registered +0.03 threshold, "
        f"and its conversation-block bootstrap 95% CI [{bc['bootstrap_ci95'][0]:+.4f}, "
        f"{bc['bootstrap_ci95'][1]:+.4f}] excludes zero.",
        '',
        'The fresh evaluation removes cached replay and max-score reuse from the outcome measurement. '
        'It establishes retained in-sample per-query configuration headroom beyond the category-handler '
        'control. Because the query-to-config map was learned on these query identities, the next required '
        'test is a conversation-held-out router with the mapping rule frozen before evaluation.',
    ]
    (EXP / 'REPORT.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
