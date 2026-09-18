"""Full cookbook search on MemBench LowLevel504; no T2, no LoCoMo resume."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import sys,json,hashlib,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cookbook_membench.core import digest
from cookbook_membench.executor import Executor,save
from cookbook_membench.backend import Backend
from cookbook_membench.transport import Transport
from cookbook_membench import coordinates
from cookbook_membench.api import Client
ROOT=Path(__file__).resolve().parents[1]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--live',action='store_true');args=ap.parse_args()
 manifest=json.loads(args.manifest.read_text())
 for rel,h in manifest['files'].items():
  if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=h:raise RuntimeError('freeze mismatch: '+rel)
 if not args.live:print('OFFLINE PREFLIGHT PASS');return
 import run_strategy_smoke_qa300_r2 as s
 from evolvemem.benchmarks import MemBenchAdapter
 from run_benchmark import _merge_samples_for_evolution
 from sentence_transformers import SentenceTransformer
 from frozen_intent_plan import FrozenIntentEngine
 prep=args.manifest.parent;public=json.loads((prep/'inputs.json').read_text());cfg=public['config'];seed=manifest['seed']
 sessions,qa=_merge_samples_for_evolution(MemBenchAdapter(category_hints=True).load(str(ROOT/public['data']),agent='FirstAgent'))
 qa=sorted(qa,key=s.m.qid_of)
 if len(qa)!=504 or len({q['_sample_id'] for q in qa})!=504:raise RuntimeError('504 distinct samples required')
 coordinates.QID_TO_SAMPLE={s.m.qid_of(q):q['_sample_id'] for q in qa}
 m0=json.loads((ROOT/public['memories']).read_text());configs={s.m.qid_of(q):cfg for q in qa}
 s.OUT=args.output;s.SEED=seed;s.m.OUT=args.output;s.m.SEED=seed;s.m.MODEL='qwen3.6-flash'
 def api(d,cap,temp=0.):return Client(s.m.key_config(str(d),temperature=temp),d/'provider_attempts.jsonl',cap)
 s.api=api
 embed=SentenceTransformer(str(s.m.EMBED),device='cpu');v=embed.encode(['witness','witness'],normalize_embeddings=True)
 if abs(float((v[0]*v[1]).sum())-1)>1e-5:raise RuntimeError('embedding witness')
 s.build_plans(qa,cfg)
 context={'retrieval_config':cfg,'answer_config':cfg,'plan_hash':digest(FrozenIntentEngine.plans),'prompt_code_hashes':manifest['files'],'model_parameters':manifest['model_parameters'],'qa_hash':digest(qa),'freeze_hash':digest(manifest)}
 t=Transport(args.output,qa,configs,embed,sessions,seed,cap=manifest['intervention_cap'])
 b=Backend(args.output/'scientific_units',t,m0,public['F0'],public['S0'],context,seed)
 Executor(args.output/'selector',b,digest(manifest)).run(dict(T=0,L=0,E=0,I=0,A=0,K=0))
 s.status(status='completed')
if __name__=='__main__':main()
