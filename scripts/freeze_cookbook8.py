"""Build two explicit new manifests; never rewrite legacy experiment freezes."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'refine-logs/cookbook8_20260910';out.mkdir(exist_ok=True)
locroot=ROOT/'refine-logs/repair_strategy_step0_v2_20260907';loc=json.loads((locroot/'public_start.json').read_text())
mem=json.loads((ROOT/'refine-logs/cookbook_membench_20260910/inputs.json').read_text())
specs=[dict(benchmark='locomo',n=1986,data='data/locomo10.json',memories=str((locroot/'inputs/M0.json').relative_to(ROOT)),baseline=str((locroot/'inputs/M0_fresh_baseline.jsonl').relative_to(ROOT)),config=loc['frozen_config'],F0=loc['T1_T2_eligible_qids'],S0=loc['fixed_safety_qids']),dict(benchmark='membench',n=504,data=mem['data'],memories=mem['memories'],baseline=mem['baseline_source'],config=mem['config'],F0=mem['F0'],S0=mem['S0'])]
for spec in specs:
 files=set((ROOT/'scripts').rglob('*.py'))|set((ROOT/'evolvemem').rglob('*.py'))|{ROOT/'run_benchmark.py',out/'PROTOCOL.md',ROOT/'tests/test_cookbook8.py'}
 for k in ['data','memories','baseline']:
  p=ROOT/spec[k];files.update(p.rglob('*.json') if p.is_dir() else [p])
 hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
 manifest=dict(version='cookbook8_same_pool_v1',spec=spec,seed=20260910,max_passes=8,max_candidates=7,intervention_cap=1109,files=hashes)
 dest=out/(spec['benchmark']+'_manifest.json');dest.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
 print(spec['benchmark'],len(files),hashlib.sha256(dest.read_bytes()).hexdigest())
