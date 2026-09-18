#!/usr/bin/env python3
"""Create one compact, loss-aware bundle for frozen-global rollouts.

The bundle is JSONL inside gzip so it can be streamed and inspected without
loading the 800MB raw artifact set into memory.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

ROOT = Path('/Users/zhugaofeng/project/EvolveMemory-cluster/exp/cluster-routed')
RUNS = [ROOT / f'frozen_global_repeat{i}' for i in (1, 2, 3)]
OUT = ROOT / 'frozen_global_3rollout_key_data.jsonl.gz'


def load(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def fp(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def compact_config(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    # Keep the knobs that determine retrieval/execution; omit redundant flags.
    keys = ('semantic_top_k', 'keyword_top_k', 'structured_top_k', 'max_context',
            'enable_entity_swap', 'entity_swap_semantic_k', 'entity_swap_keyword_k',
            'fusion_mode', 'weight_semantic', 'weight_keyword', 'weight_structured',
            'reflection_rounds', 'answer_style', 'per_category_overrides',
            'enable_query_decomposition', 'decomposition_max_subqs',
            'decomposition_merge_top_k', 'enable_intent_planning', 'intent_max_subqs',
            'intent_merge_top_k', 'intent_final_context', 'enable_answer_verification',
            'verification_style', 'mmr_diversity_weight', 'mmr_candidate_pool')
    return {k: value[k] for k in keys if k in value}


def compact_memory(item: Any) -> dict[str, Any]:
    if not isinstance(item, dict):
        return {'value': item}
    out = {k: item[k] for k in ('rank', 'memory_id', 'source', 'score', 'timestamp',
                                'location', 'topic', 'session_id') if k in item}
    # Content is useful for auditing retrieved evidence; cap pathological payloads.
    if 'content' in item:
        content = str(item['content'])
        out['content'] = content[:500] + ('…' if len(content) > 500 else '')
    return out


def compact_candidate(c: Any) -> dict[str, Any]:
    if not isinstance(c, dict):
        return {'value': c}
    keys = ('action_id', 'source', 'native_rank', 'native_score', 'expected_lift_pp',
            'atomic', 'provenance', 'eligible', 'ineligible_reason',
            'cluster_adjustment', 'final_score', 'patch')
    return {k: c[k] for k in keys if k in c}


def compact_trajectory(t: dict[str, Any]) -> dict[str, Any]:
    inp = t.get('input') or {}
    routing = inp.get('cluster_routing') or {}
    retrieval = t.get('retrieval') or {}
    execution = t.get('execution') or {}
    output = t.get('output') or {}
    evolution = t.get('cluster_evolution') or {}
    selection = evolution.get('next_action_selection') or {}
    # The top-level record already carries qid/question/answer/metrics. Keep the
    # trajectory's input and execution linkage, but replace repeated full configs
    # with fingerprints resolved in the run metadata.
    route = {k: routing[k] for k in ('cluster_id', 'posterior', 'confidence',
                                      'assignment_type', 'action_id', 'native_action_id',
                                      'selected_action_id', 'applied_override',
                                      'selection_round') if k in routing}
    for source_key, out_key in (('global_config_without_cluster', 'global_config_fp'),
                                ('effective_config_with_cluster', 'effective_config_fp')):
        if source_key in routing:
            route[out_key] = fp(routing[source_key])
    route['selection'] = {k: selection[k] for k in ('round_id', 'query_id',
                         'feedback_attribution_action_id', 'cluster_action_id',
                         'selected_action_id', 'cluster_id', 'assignment_type',
                         'posterior', 'override') if k in selection}
    route['candidates'] = [compact_candidate(c) for c in selection.get('candidates', [])]
    route['ineligible_candidates'] = selection.get('ineligible_candidates', [])

    steps = []
    for step in retrieval.get('steps', []):
        if not isinstance(step, dict):
            continue
        item = {k: step[k] for k in ('strategy', 'query', 'reference_date') if k in step}
        if 'config' in step:
            item['config_fp'] = fp(step['config'])
        item['retrieved'] = [compact_memory(x) for x in step.get('retrieved', [])]
        steps.append(item)
    result = {
        'input': {k: inp[k] for k in ('qid', 'qtype', 'category', 'question', 'reference',
                                      'sample_id', 'meta') if k in inp},
        'cluster_routing': route,
        'retrieval': {'reference_date': retrieval.get('reference_date'),
                      'steps': steps,
                      'final_retrieved': [compact_memory(x) for x in retrieval.get('final_retrieved', [])]},
        'execution': {k: (fp(v) if isinstance(v, dict) else v) for k, v in execution.items()},
        'output': output,
    }
    # Preserve short structured reasoning/post-processing signals, never prompts.
    reasoning = t.get('reasoning')
    if isinstance(reasoning, list):
        result['reasoning'] = [{k: x[k] for k in ('stage', 'parsed', 'answer', 'reasoning') if k in x}
                               for x in reasoning if isinstance(x, dict)]
    if 'feedback' in t:
        result['feedback'] = t['feedback']
    return result


def write_record(handle: Any, record: dict[str, Any]) -> None:
    handle.write((json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n').encode())


def main() -> None:
    with gzip.open(OUT, 'wb', compresslevel=9) as out:
        write_record(out, {'record_type': 'bundle_meta', 'schema_version': 1,
                           'source_runs': [str(p) for p in RUNS],
                           'omitted': ['memory snapshots', 'api request/response payloads',
                                       'full repeated configs', 'raw console logs']})
        total_queries = 0
        for run in RUNS:
            meta = load(run / 'run_meta.json') or {}
            manifest = load(run / 'run_manifest.json') or {}
            summaries = {name: load(run / name) for name in
                         ('evolution_final.json', 'evolution_summary.json', 'cluster_state.json',
                          'cluster_summary.json', 'api_cache_summary.json')}
            configs: dict[str, Any] = {}
            for raw in run.glob('round_*/raw_results.jsonl'):
                with raw.open() as handle:
                    for line in handle:
                        rec = json.loads(line)
                        tr = rec.get('trajectory') or {}
                        ri = tr.get('input') or {}
                        rr = ri.get('cluster_routing') or {}
                        for key in ('global_config_without_cluster', 'effective_config_with_cluster'):
                            if key in rr:
                                configs.setdefault(fp(rr[key]), compact_config(rr[key]))
                        for step in (tr.get('retrieval') or {}).get('steps', []):
                            if isinstance(step, dict) and 'config' in step:
                                configs.setdefault(fp(step['config']), compact_config(step['config']))
            write_record(out, {'record_type': 'run_meta', 'run_id': run.name, 'meta': meta,
                               'manifest': manifest, 'summaries': summaries,
                               'config_table': configs})
            for summary_path in sorted(run.glob('round_*/summary.json')):
                write_record(out, {'record_type': 'round_summary', 'run_id': run.name,
                                   'round': summary_path.parent.name, 'summary': load(summary_path)})
            for raw in sorted(run.glob('round_*/raw_results.jsonl')):
                round_name = raw.parent.name
                with raw.open() as handle:
                    for line in handle:
                        rec = json.loads(line)
                        compact = {k: rec[k] for k in ('qid', 'qtype', 'category', 'subcategory',
                                                       'question', 'prediction', 'reference',
                                                       'metrics', 'primary', 'retrieved_count',
                                                       'retrieved_sources', 'retrieved_memory_ids',
                                                       'retrieved_ids_sha256', 'context_sha256') if k in rec}
                        compact['record_type'] = 'query_trajectory'
                        compact['run_id'] = run.name
                        compact['round'] = round_name
                        compact['trajectory'] = compact_trajectory(rec.get('trajectory') or {})
                        write_record(out, compact)
                        total_queries += 1
        write_record(out, {'record_type': 'bundle_end', 'query_trajectory_records': total_queries})
    size = OUT.stat().st_size
    print(json.dumps({'path': str(OUT), 'bytes': size, 'MiB': round(size / 1048576, 2),
                      'query_trajectory_records': total_queries}, ensure_ascii=False))
    if size >= 100 * 1024 * 1024:
        raise SystemExit('bundle exceeds 100 MiB')


if __name__ == '__main__':
    main()
