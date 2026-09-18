"""Independent cookbook entry point. Preflight only unless --live is explicit."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cookbook_v1.executor import Executor
from cookbook_v1.backend import Backend
from cookbook_v1.core import digest

ROOT=Path(__file__).resolve().parents[1]
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--manifest',type=Path,required=True)
 parser.add_argument('--output',type=Path,required=True)
 parser.add_argument('--live',action='store_true')
 args=parser.parse_args();manifest=json.loads(args.manifest.read_text())
 for rel,expected in manifest['files'].items():
  if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=expected:raise ValueError('freeze changed: '+rel)
 if not args.live:
  print('OFFLINE PREFLIGHT PASS; no API calls; live launch requires reviewed manifest');return
 if not manifest.get('live_ready',False):raise RuntimeError('manifest is offline review only; live readiness not certified')
 import run_strategy_smoke_qa300_r2 as s
 from cookbook_v1.transport import Transport
 from evolvemem.benchmarks import LoCoMoAdapter
 from run_benchmark import _merge_samples_for_evolution
 from sentence_transformers import SentenceTransformer
 from frozen_intent_plan import FrozenIntentEngine
 pre=ROOT/'refine-logs/strategy_smoke_qa300_20260907';q=s.read(pre/'qa300_qids.json')
 sessions,qa=_merge_samples_for_evolution(LoCoMoAdapter().load(str(s.m.DATA)))
 qa=sorted([x for x in qa if s.m.qid_of(x) in set(q['qids'])],key=s.m.qid_of)
 if len(qa)!=300:raise ValueError('QA300 required')
 cfg=s.read(pre/'inputs/public_start.json')['frozen_config'];configs={s.m.qid_of(x):cfg for x in qa}
 m0=s.read(pre/'inputs/M0.json');seed=manifest['seed']
 s.OUT=args.output;s.SEED=seed;s.m.OUT=args.output;s.m.SEED=seed;s.m.MODEL='qwen3.6-flash';s.build_plans(qa,cfg)
 embed=SentenceTransformer(str(s.m.EMBED),device='cpu')
 context={'retrieval_config':cfg,'answer_config':cfg,'plan_hash':digest(FrozenIntentEngine.plans),'prompt_code_hashes':manifest['files'],'model_parameters':manifest['model_parameters'],'qa_hash':digest(qa),'freeze_hash':digest(manifest)}
 transport=Transport(args.output,qa,configs,embed,sessions,seed)
 backend=Backend(args.output/'scientific_units',transport,m0,q['F0'],q['S0'],context,seed)
 Executor(args.output/'selector',backend,digest(manifest)).run(dict(T=0,L=0,E=0,I=0,A=0,K=0))
if __name__=='__main__':main()
