#!/usr/bin/env python3
"""Fresh GPT-5.1 evaluation of Qwen MemBench R0--R7 evaluated configurations."""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tarfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
SOURCE = ROOT / 'exp/main result/membench/qwen3.6-flash/lowlevel504/membench_lowlevel504_qwen_evolvemem2_rollout1/native_config_loop'
DATA = ROOT / 'data/membench/lowlevel504/MemData'
MEMORY = ROOT / 'data/membench/extracted_memories_lowlevel504.json'
GROUPS = {'Recall': {'simple', 'knowledge_update'},
          'Reasoning': {'comparative', 'aggregative', 'conditional'},
          'Robustness': {'post_processing', 'noisy'}}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''): h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n')
    temp.replace(path)


def collect_round_settings(source):
    settings = []
    for r in range(8):
        path = source / f'round_{r}.json'
        row = json.loads(path.read_text())
        assert row['round'] == r
        config = row['evaluated_config']
        assert isinstance(config, dict) and config
        assert config.get('answer_model') is None and not config.get('answer_model_ensemble')
        settings.append({'round': r, 'config': config,
                         'source_promotion': row['promotion_label'],
                         'source_qwen_accuracy': row['f1'],
                         'source_sha256': digest(path)})
    return settings


def metrics(rows):
    assert len(rows) == 504 and len({r['qid'] for r in rows}) == 504
    result = {}
    for name, categories in GROUPS.items():
        subset = [r for r in rows if r['qid'].split('/')[1] in categories]
        assert len(subset) == (216 if name == 'Reasoning' else 144)
        result[name] = 100 * sum(r['metrics']['accuracy'] for r in subset) / len(subset)
    result['Overall'] = 100 * sum(r['metrics']['accuracy'] for r in rows) / len(rows)
    result['correct'] = sum(r['metrics']['accuracy'] for r in rows)
    return result


def package(out):
    """Include complete run data and inputs; model/runtime are recorded dependencies."""
    files = {f: str(f.relative_to(ROOT)) for f in out.rglob('*') if f.is_file() and f.name != 'run.log'}
    for base in [ROOT / 'data/membench/lowlevel504', ROOT / 'evolvemem']:
        for f in base.rglob('*'):
            if f.is_file() and '__pycache__' not in f.parts:
                if base.name == 'evolvemem' and f.suffix != '.py': continue
                files[f] = str(f.relative_to(ROOT))
    for f in [MEMORY, ROOT / 'run_benchmark.py', ROOT / 'pyproject.toml', ROOT / 'requirements.txt',
              ROOT / 'AGENTS.md', ROOT / 'tests/test_qwen_round_transfer.py']:
        files[f] = str(f.relative_to(ROOT))
    for f in (out / 'code').rglob('*.py'): files[f] = str(f.relative_to(ROOT))
    # Snapshot the live log before packaging so hash verification is stable.
    if (out / 'run.log').exists():
        shutil.copyfile(out / 'run.log', out / 'completed_run.log')
        files[out / 'completed_run.log'] = str((out / 'completed_run.log').relative_to(ROOT))
    forbidden = {'gpt_key.yaml', 'openai_key.yaml', '.env', '.env.local'}
    assert not any(f.name in forbidden for f in files)
    records = {name: {'bytes': f.stat().st_size, 'sha256': digest(f)} for f, name in files.items()}
    archive = ROOT / 'artifacts/experiment_bundles' / (out.name + '_ALL_DATA.tar.xz')
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'w:xz', preset=6) as t:
        for f, name in sorted(files.items()): t.add(f, arcname=name, recursive=False)
        for name, value in [('BUNDLE_MANIFEST.json', json.dumps(records, indent=2).encode()),
                            ('SHA256SUMS.txt', ''.join(f"{r['sha256']}  {n}\n" for n,r in records.items()).encode())]:
            info = tarfile.TarInfo(name); info.size = len(value); t.addfile(info, io.BytesIO(value))
    with tarfile.open(archive) as t:
        for name, rec in records.items():
            assert hashlib.sha256(t.extractfile(name).read()).hexdigest() == rec['sha256'], name
    assert archive.stat().st_size <= 100_000_000, 'Complete bundle exceeds 100 MB; no files omitted.'
    dump(out / 'bundle_result.json', {'archive': str(archive), 'bytes': archive.stat().st_size,
                                    'sha256': digest(archive), 'integrity_verified': True})
    return archive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--concurrency', type=int, default=8)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    settings = collect_round_settings(SOURCE)
    for s in settings:
        dst = out / 'configs' / f"round_{s['round']}.json"
        if dst.exists(): assert json.loads(dst.read_text()) == s
        else: dump(dst, s)
        src = SOURCE / f"round_{s['round']}.json"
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
    import run_membench28_qwen_sg as evaluator
    import run_frozen_memory_mechanism_ablation as memory_loop
    from run_cross_backbone_frozen import build_fast_membench_indices
    from evolvemem.benchmarks import MemBenchAdapter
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
    for name in ['evaluate_qwen_rounds_with_gpt51.py', 'run_membench28_qwen_sg.py',
                 'run_frozen_memory_mechanism_ablation.py', 'run_three_arm_fresh_reeval.py',
                 'run_cross_backbone_frozen.py']:
        shutil.copy2(ROOT / 'scripts' / name, code_dir / name)
    samples = MemBenchAdapter(category_hints=True).load(str(DATA), agent='FirstAgent')
    sessions, qa = _merge_samples_for_evolution(samples)
    memories = json.loads(MEMORY.read_text())
    assert len(samples) == len(qa) == 504 and len(memories) == 91190
    dump(out / 'qa_inputs.json', qa)
    dump(out / 'manifest.json', {
        'model': 'gpt-5.1', 'seed': 20260915, 'source': str(SOURCE),
        'config_field': 'evaluated_config', 'rounds': list(range(8)),
        'memory': str(MEMORY), 'memory_sha256': digest(MEMORY),
        'memory_count': len(memories), 'queries_per_round': 504,
        'concurrency': args.concurrency, 'category_hints': True,
        'fresh_per_round': True, 'reasoning_effort': None,
        'sampling_note': 'GPT-5.1 request omits temperature as in original runner; seed=20260915.',
        'memory_updates': False, 'config_updates': False,
        'runtime_python': sys.version, 'torch': torch.__version__,
        'embedding_model_files': {f.name: digest(f) for f in (ROOT/'model/embedding').rglob('*') if f.is_file()},
        'code_hashes': {f.name: digest(f) for f in code_dir.iterdir()},
    })
    (out/'README.md').write_text(
        'GPT-5.1 fresh evaluation of Qwen MemBench rollout1 evaluated_config at R0--R7.\n'
        'Each round uses all 504 questions and the same frozen 91,190 initial memories.\n'
        'No GPT-side configuration evolution or memory repair. Identical settings are still evaluated afresh.\n'
        'Runtime: project .venv; dependencies recorded in pyproject.toml/requirements.txt.\n'
        'External dependencies: local model/embedding weights (hashes in manifest), gpt_key.yaml credentials (excluded).\n'
        'Place bundled code/*.py into project scripts/ to reproduce.\n'
        'Run: .venv/bin/python scripts/evaluate_qwen_rounds_with_gpt51.py --output-dir '+str(out)+' --concurrency 8\n')
    memory_loop.OUT = out / 'evaluations'
    memory_loop.SEED = evaluator.SEED = 20260915
    memory_loop.MODEL = evaluator.MODEL = 'gpt-5.1'
    memory_loop.KEY_FILE = ROOT/'gpt_key.yaml'
    memory_loop.REASONING_EFFORT = None
    evaluator.DATA = memory_loop.DATA = DATA
    evaluator.BASE_MEMORIES = MEMORY
    torch.set_num_threads(4)
    embedder = SentenceTransformer(str(ROOT/'model/embedding'), device='cpu')
    dump(out/'status.json', {'status': 'BUILDING_INDEX', 'completed_rounds': []})
    indices, audit = build_fast_membench_indices(memories, embedder, query_scoped_targeting=False)
    assert len(indices) == 504
    dump(out/'index_audit.json', audit)
    results = []
    for setting in settings:
        r = setting['round']; current_round['round'] = r
        config = setting['config']; RetrievalConfig(**config)
        dump(out/'status.json', {'status': 'RUNNING', 'current_round': r, 'completed_rounds': [x['round'] for x in results]})
        rows = evaluator.evaluate_membench(
            arm='GPT51_on_Qwen_settings', round_id=r, label='evaluated_config',
            memories=memories, qa_items=qa,
            configs={memory_loop.qid_of(q): config for q in qa}, embedder=embedder,
            concurrency=args.concurrency, query_scoped=False, prebuilt_indices=indices)
        result = {'round': r, 'source_promotion': setting['source_promotion'], **metrics(rows)}
        results.append(result)
        dump(out/'round_metrics.json', results)
        print('ROUND_COMPLETE', json.dumps(result), flush=True)
    with (out/'round_metrics.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    dump(out/'status.json', {'status': 'COMPLETE', 'completed_rounds': list(range(8)), 'results': results})
    print('VERIFIED_BUNDLE', package(out), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        logging.exception('Run failed; completed outputs and every recorded API attempt remain on disk.')
        raise
