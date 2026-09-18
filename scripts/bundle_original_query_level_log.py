#!/usr/bin/env python3
"""Bundle original and query-level EvolveMem logs into one compact gzip JSONL."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path('/Users/zhugaofeng/project/EvolveMemory-cluster')
ORIGINAL = ROOT / 'exp/baseline/locomo/astron-code-latest/evolvemem_original_runs'
QUERY = ROOT / 'exp/baseline/locomo/qwen3.6-flash/evolvemem_query_level/native_full_20260821T070720Z'
LOG = ROOT / 'exp/baseline/locomo/mixed-model-and-legacy/evolvemem_original_vs_query_level_experiment_log.md'
OUT = ROOT / 'exp/baseline/locomo/mixed-model-and-legacy/evolvemem_original_vs_query_level_full_log.jsonl.gz'


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def fingerprint(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def emit(handle: Any, record: dict[str, Any]) -> None:
    handle.write((json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n').encode())


def compact_memory(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {'value': value}
    result = {key: value[key] for key in (
        'rank', 'memory_id', 'source', 'score', 'timestamp', 'location', 'topic'
    ) if key in value}
    if 'content' in value:
        content = str(value['content'])
        result['content'] = content[:500] + ('...' if len(content) > 500 else '')
    return result


def compact_original_query(row: dict[str, Any], configs: dict[str, Any]) -> dict[str, Any]:
    trajectory = row.get('trajectory') or {}
    retrieval = trajectory.get('retrieval') or {}
    steps = []
    for step in retrieval.get('steps', []):
        if not isinstance(step, dict):
            continue
        compact = {key: step[key] for key in ('strategy', 'query', 'reference_date') if key in step}
        config = step.get('config')
        if isinstance(config, dict):
            config_id = fingerprint(config)
            configs.setdefault(config_id, config)
            compact['config_id'] = config_id
        compact['retrieved'] = [compact_memory(item) for item in step.get('retrieved', [])]
        steps.append(compact)
    reasoning = []
    for stage in trajectory.get('reasoning', []):
        if isinstance(stage, dict):
            reasoning.append({key: stage[key] for key in (
                'stage', 'retrieved_count', 'mode', 'model', 'parsed'
            ) if key in stage})
    return {
        'record_type': 'original_query_trajectory',
        **{key: row[key] for key in (
            'qid', 'qtype', 'category', 'subcategory', 'question', 'prediction',
            'reference', 'metrics', 'primary', 'retrieved_count', 'retrieved_sources'
        ) if key in row},
        'retrieval': {
            'reference_date': retrieval.get('reference_date'),
            'steps': steps,
            'final_retrieved': [compact_memory(item) for item in retrieval.get('final_retrieved', [])],
        },
        'reasoning': reasoning,
        'output': trajectory.get('output'),
    }


def config_diff(previous: dict[str, Any] | None, current: dict[str, Any]) -> dict[str, Any]:
    if previous is None:
        return current
    return {key: current.get(key) for key in sorted(set(previous) | set(current))
            if previous.get(key) != current.get(key)}


def compact_query_level(row: dict[str, Any], configs: dict[str, Any]) -> dict[str, Any]:
    rounds = []
    previous = None
    for item in row.get('trajectory', []):
        config = item.get('retrieval_config') or {}
        config_id = fingerprint(config)
        configs.setdefault(config_id, config)
        rounds.append({
            'round': item.get('round'),
            'f1': item.get('f1'),
            'category_f1': item.get('category_f1'),
            'memory_count': item.get('memory_count'),
            'config_id': config_id,
            'config_diff_from_previous': config_diff(previous, config),
            'action_decisions': item.get('improvements', []),
        })
        previous = config
    best_rows = []
    for best in row.get('best_rows', []):
        best_rows.append({key: best[key] for key in (
            'qid', 'qtype', 'category', 'subcategory', 'question', 'prediction',
            'reference', 'metrics', 'primary', 'retrieved_count', 'retrieved_sources'
        ) if key in best})
    final_config = row.get('final_config') or {}
    final_id = fingerprint(final_config)
    configs.setdefault(final_id, final_config)
    return {
        'record_type': 'query_level_query_trajectory',
        'qid': row.get('unit'),
        'scope': row.get('scope'),
        'best_round': row.get('best_round'),
        'best_f1': row.get('best_f1'),
        'final_config_id': final_id,
        'total_duration': row.get('total_duration'),
        'rounds': rounds,
        'best_answer_rows': best_rows,
    }


def main() -> None:
    original_count = 0
    query_count = 0
    with gzip.open(OUT, 'wb', compresslevel=9) as out:
        emit(out, {
            'record_type': 'bundle_header',
            'schema_version': 1,
            'created_date': '2026-09-01',
            'description': 'Original/global EvolveMem and per-query EvolveMem experiment log with action decisions and query trajectories.',
            'sources': [str(ORIGINAL), str(QUERY)],
            'size_policy': 'Repeated configs deduplicated; raw prompts, full contexts and API responses omitted.',
        })
        emit(out, {'record_type': 'experiment_log_markdown', 'content': LOG.read_text()})

        for run in sorted(path for path in ORIGINAL.iterdir() if path.is_dir()):
            configs: dict[str, Any] = {}
            round_records = []
            for round_path in sorted(run.glob('round_[0-9].json')):
                value = load(round_path)
                config = value.get('config') or {}
                config_id = fingerprint(config)
                configs.setdefault(config_id, config)
                compact = dict(value)
                compact.pop('config', None)
                compact['config_id'] = config_id
                round_records.append(compact)
            proposals = []
            proposal_path = run / 'meta_proposals.jsonl'
            if proposal_path.exists():
                proposals = [json.loads(line) for line in proposal_path.open() if line.strip()]
            emit(out, {
                'record_type': 'original_run_metadata',
                'run_id': run.name,
                'run_meta': load(run / 'run_meta.json'),
                'evolution_final': load(run / 'evolution_final.json'),
                'evolution_summary': load(run / 'evolution_summary.json'),
                'round_action_decisions': round_records,
                'meta_proposals': proposals,
            })
            for raw in sorted(run.glob('round_*/raw_results.jsonl')):
                round_id = int(raw.parent.name.split('_')[1])
                for line in raw.open():
                    row = compact_original_query(json.loads(line), configs)
                    row['run_id'] = run.name
                    row['round'] = round_id
                    emit(out, row)
                    original_count += 1
            emit(out, {'record_type': 'original_run_config_table', 'run_id': run.name,
                       'configs': configs})

        query_configs: dict[str, Any] = {}
        emit(out, {
            'record_type': 'query_level_run_metadata',
            'run_meta': load(QUERY / 'run_meta.json'),
            'analysis': load(QUERY / 'analysis.json'),
            'cluster_summary': load(QUERY / 'action_clusters/cluster_summary.json'),
            'cluster_action_effects_summary': load(QUERY / 'cluster_action_effects/summary.json'),
            'quota_interruption_audit': load(QUERY / 'quota_interruption_audit.json'),
        })
        with (QUERY / 'query_compact_results.jsonl').open() as source:
            for line in source:
                emit(out, compact_query_level(json.loads(line), query_configs))
                query_count += 1
        emit(out, {'record_type': 'query_level_config_table', 'configs': query_configs})
        emit(out, {
            'record_type': 'bundle_footer',
            'original_query_round_records': original_count,
            'query_level_query_records': query_count,
        })

    size = OUT.stat().st_size
    print(json.dumps({
        'path': str(OUT),
        'bytes': size,
        'MiB': round(size / 1048576, 2),
        'original_query_round_records': original_count,
        'query_level_query_records': query_count,
    }))
    if size >= 100 * 1024 * 1024:
        raise SystemExit('output exceeds 100 MiB')


if __name__ == '__main__':
    main()
