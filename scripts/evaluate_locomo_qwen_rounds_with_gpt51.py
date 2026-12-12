#!/usr/bin/env python3
"""Fresh GPT-5.1 evaluation of Qwen LoCoMo R0--R7 evaluated configurations."""
from __future__ import annotations
import argparse
import csv
import json
import logging
from pathlib import Path
import shutil
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from scripts.transfer.bundle_inputs import collect_round_settings, digest, dump, write_bundle

SOURCE = ROOT / 'exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/seed_20260903/config_evolution/native_config_loop'
DATA = ROOT / 'data/locomo10.json'
MEMORY = ROOT / 'data/extracted_memories.json'


def metrics(rows):
    assert len(rows) == 1986 and len({r['qid'] for r in rows}) == 1986
    result = {}
    for cat in range(1, 6):
        subset = [r for r in rows if int(r['category']) == cat]
        result[f'Cat{cat}'] = 100 * sum(r['f1'] for r in subset) / len(subset)
    result['Overall'] = 100 * sum(r['f1'] for r in rows) / len(rows)
    return result


def package(out, secret):
    """Include complete run data and inputs; model/runtime are recorded dependencies."""
    files = {f for f in out.rglob('*') if f.is_file() and f.name != 'run.log'}
    for base in [ROOT / 'evolvemem']:
        for f in base.rglob('*'):
            if f.is_file() and '__pycache__' not in f.parts:
                if base.name == 'evolvemem' and f.suffix != '.py': continue
                files.add(f)
    for f in [ROOT / 'scripts/transfer/bundle_inputs.py', DATA, MEMORY, ROOT / 'run_benchmark.py', ROOT / 'pyproject.toml', ROOT / 'requirements.txt',
              ROOT / 'AGENTS.md', ROOT / 'scripts/evaluate_locomo_qwen_rounds_with_gpt51.py']:
        files.add(f)
    # Snapshot the live log before packaging so hash verification is stable.
    if (out / 'run.log').exists():
        shutil.copyfile(out / 'run.log', out / 'completed_run.log')
        files.add(out / 'completed_run.log')
    return write_bundle(files, ROOT, out, secret)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=SOURCE, help='Directory containing round_0.json through round_7.json')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--concurrency', type=int, default=8)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    source = args.source.resolve()
    out = args.output_dir.resolve()
    if not args.prepare_only and (out == ROOT or ROOT not in out.parents):
        parser.error('Use a dedicated output directory under the checkout for bundling.')
    out.mkdir(parents=True, exist_ok=True)
    settings = collect_round_settings(source, metric='source_qwen_f1')
    for s in settings:
        dst = out / 'configs' / f"round_{s['round']}.json"
        if dst.exists(): assert json.loads(dst.read_text()) == s
        else: dump(dst, s)
        src = source / f"round_{s['round']}.json"
        dest = out / 'source' / src.name; dest.parent.mkdir(exist_ok=True)
        if dest.exists(): assert digest(src) == digest(dest)
        else: shutil.copy2(src, dest)
    if args.prepare_only:
        print('Prepared 8 evaluated configurations:', out)
        return
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s %(message)s')
    from sentence_transformers import SentenceTransformer
    import torch
    import httpx
    import openai
    import run_frozen_memory_mechanism_ablation as memory_loop
    from evolvemem.benchmarks import LoCoMoAdapter
    from evolvemem.multi_retriever import RetrievalConfig
    from run_benchmark import _merge_samples_for_evolution, _load_key_config

    cfg = dict(_load_key_config(str(ROOT / 'gpt_key.yaml')))
    secret = str(cfg['api_key'])
    lock = threading.Lock()
    current_round = {'round': -1}
    class RecordingTransport(httpx.HTTPTransport):
        def handle_request(self, request):
            request.read()
            event = {'timestamp': time.time(), 'round': current_round['round'],
                     'request': json.loads(request.content)}
            try:
                response = super().handle_request(request)
                response.read()
                event.update(status_code=response.status_code,
                             response=response.text)
                return response
            except Exception as e:
                event.update(error_type=type(e).__name__, error=str(e))
                raise
            finally:
                line = json.dumps(event, ensure_ascii=False).replace(secret, '[REDACTED]')
                with lock:
                    with (out / 'raw_api_attempts.jsonl').open('a') as f: f.write(line + '\n')
    original_client = openai.OpenAI
    def recorded_client(**kw):
        kw['http_client'] = httpx.Client(transport=RecordingTransport(), timeout=120.0)
        kw['timeout'] = 120.0
        return original_client(**kw)
    openai.OpenAI = recorded_client

    code_dir = out / 'code'; code_dir.mkdir(exist_ok=True)
    for name in ['evaluate_locomo_qwen_rounds_with_gpt51.py',
                 'run_frozen_memory_mechanism_ablation.py', 'run_three_arm_fresh_reeval.py',
                 'run_cross_backbone_frozen.py']:
        shutil.copy2(ROOT / 'scripts' / name, code_dir / name)
    samples = LoCoMoAdapter().load(str(DATA))
    sessions, qa = _merge_samples_for_evolution(samples)
    memories = json.loads(MEMORY.read_text())
    assert len(qa) == 1986 and len(memories) == 5149
    dump(out / 'qa_inputs.json', qa)
    dump(out / 'manifest.json', {
        'model': 'gpt-5.1', 'seed': 20260915, 'source': str(source),
        'config_field': 'evaluated_config', 'rounds': list(range(8)),
        'memory': str(MEMORY), 'memory_sha256': digest(MEMORY),
        'memory_count': len(memories), 'queries_per_round': 1986,
        'concurrency': args.concurrency, 'category_hints': False,
        'fresh_per_round': True, 'reasoning_effort': None,
        'sampling_note': 'GPT-5.1 request omits temperature as in original runner; seed=20260915.',
        'memory_updates': False, 'config_updates': False,
        'runtime_python': sys.version, 'torch': torch.__version__,
        'embedding_model_files': {f.name: digest(f) for f in (ROOT/'model/embedding').rglob('*') if f.is_file()},
        'code_hashes': {f.name: digest(f) for f in code_dir.iterdir()},
    })
    (out/'README.md').write_text(
        'GPT-5.1 fresh evaluation of Qwen LoCoMo seed20260903 evaluated_config at R0--R7.\n'
        'Each round uses all 1,986 questions and the same frozen 5,149 initial memories.\n'
        'No GPT-side configuration evolution or memory repair. Identical settings are still evaluated afresh.\n'
        'Runtime: project .venv; dependencies recorded in pyproject.toml/requirements.txt.\n'
        'External dependencies: local model/embedding weights (hashes in manifest), gpt_key.yaml credentials (excluded).\n'
        'Place bundled code/*.py into project scripts/ to reproduce.\n'
        'Run: .venv/bin/python scripts/evaluate_locomo_qwen_rounds_with_gpt51.py --source "'+str(out / 'source')+'" --output-dir outputs/new-replay --concurrency '+str(args.concurrency)+'\n')
    from evolvemem.multi_retriever import MultiViewIndex
    from evolvemem.api_cache import APICacheTracker, make_tracked_llm_call
    from evolvemem.evolution import EvolutionConfig, EvolutionEngine
    import run_three_arm_fresh_reeval as shared
    cfg.update(model='gpt-5.1', seed=20260915, cache_bypass=False)
    cfg.pop('reasoning_effort', None)
    torch.set_num_threads(4)
    embedder = SentenceTransformer(str(ROOT/'model/embedding'), device='cpu')
    dump(out/'status.json', {'status': 'BUILDING_INDEX', 'completed_rounds': []})
    print('BUILDING_INDEX: 5149 frozen memories', flush=True)
    index = MultiViewIndex(memories, embedder, query_scoped_targeting=False)
    print('INDEX_READY', flush=True)
    results = []
    for setting in settings:
        r = setting['round']; current_round['round'] = r
        config = RetrievalConfig(**setting['config'])
        rd = out/'evaluations'/f'round_{r}'
        rd.mkdir(parents=True, exist_ok=True)
        tracker = APICacheTracker(ledger_path=rd/'api_calls.jsonl', summary_path=rd/'api_cache_summary.json')
        tracker.load_existing_ledger()
        llm = make_tracked_llm_call(cfg, tracker)
        engine = EvolutionEngine(llm_call=llm, embedder=embedder,
            config=EvolutionConfig(max_rounds=1, api_concurrency=args.concurrency,
                cache_dir=str(rd/'cache'), results_dir=str(rd)),
            adapter=LoCoMoAdapter(), llm_call_factory=lambda _: llm)
        output = rd/'query_results.jsonl'
        rows = [json.loads(l) for l in output.read_text().splitlines()] if output.exists() else []
        done = {x['qid'] for x in rows}
        assert len(done) == len(rows)
        pending = [q for q in qa if shared.qid_of(q) not in done]
        for start in range(0, len(pending), 32):
            dump(out/'status.json', {'status':'RUNNING', 'current_round':r,
                'completed_questions_current_round':len(rows),
                'completed_rounds':[x['round'] for x in results]})
            batch = engine._evaluate_qa(index, pending[start:start+32], config)
            new = [shared.serialize_result(x, 'GPT51_on_Qwen_settings', shared.config_key(setting['config'])) for x in batch]
            with output.open('a') as handle:
                for row in new: handle.write(json.dumps(row, ensure_ascii=False)+'\n')
            rows.extend(new)
            tracker.write_summary()
            print(f'PROGRESS R{r}: completed_questions={len(rows)}/1986', flush=True)
        memory_loop.write_cache_summary(tracker, f'locomo-transfer-R{r}', minimum_successful_responses=memory_loop.required_answer_generation_calls(rows), require_all_logical_successes=True)
        result = {'round':r, 'source_promotion':setting['source_promotion'], **metrics(rows)}
        dump(rd/'summary.json', result)
        results.append(result)
        dump(out/'round_metrics.json', results)
        print('ROUND_COMPLETE', json.dumps(result), flush=True)
    with (out/'round_metrics.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    dump(out/'status.json', {'status': 'COMPLETE', 'completed_rounds': list(range(8)), 'results': results})
    print('VERIFIED_BUNDLE', package(out, secret), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        logging.exception('Run failed; completed outputs and every recorded API attempt remain on disk.')
        raise
