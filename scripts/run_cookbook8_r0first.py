"""Explicit offline preflight / live entry for LoCoMo and MemBench eight-pass search."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import argparse,hashlib,json,sys,time,importlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from cookbook_v3.executor import save
from cookbook_v3.core import digest
from cookbook8_r0first.search import Search,Backend

def preflight(manifest):
 for rel,h in manifest['files'].items():
  if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=h:raise RuntimeError('freeze mismatch: '+rel)
 spec=manifest['spec'];rows=[json.loads(l) for l in (ROOT/spec['baseline']).read_text().splitlines() if l.strip()]
 if len(rows)!=spec['n'] or len({r['qid'] for r in rows})!=spec['n']:raise ValueError('historical pool mismatch')
 if set(spec['F0']) & set(spec['S0']) or set(spec['F0']+spec['S0'])!={r['qid'] for r in rows}:raise ValueError('cohorts mismatch')
 if any(r['f1']!=0 for r in rows if r['qid'] in set(spec['F0'])):raise ValueError('F0 must be historical failures')
 if manifest['max_passes']!=8 or manifest['max_candidates']!=7:raise ValueError('wrong budget')
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--output',type=Path);ap.add_argument('--live',action='store_true');a=ap.parse_args()
 manifest=json.loads(a.manifest.read_text());rows=preflight(manifest);spec=manifest['spec']
 print(f"PREFLIGHT PASS benchmark={spec['benchmark']} n={spec['n']} pass_cap=8 candidates<=7 TLEI=16 A=outer K=single",flush=True)
 if not a.live:return
 if not a.output:raise ValueError('--output required for live')
 out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
 # Outer lock covers planning as well as search, preventing duplicate launches.
 import fcntl
 with (out/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  binding=out/'freeze_manifest.json'
  if binding.exists() and json.loads(binding.read_text())!=manifest:raise ValueError('output belongs to different freeze')
  save(binding,manifest)
  import run_strategy_smoke_qa300_r2 as s
  from evolvemem.benchmarks import MemBenchAdapter,LoCoMoAdapter
  from run_benchmark import _merge_samples_for_evolution
  from sentence_transformers import SentenceTransformer
  from frozen_intent_plan import FrozenIntentEngine
  from cookbook_membench.api import Client
  from cookbook8_r0first.transport import create
  benchmark=spec['benchmark'];adapter=MemBenchAdapter(category_hints=True) if benchmark=='membench' else LoCoMoAdapter()
  samples=adapter.load(str(ROOT/spec['data']),**({'agent':'FirstAgent'} if benchmark=='membench' else {}))
  sessions,qa=_merge_samples_for_evolution(samples);qa=sorted(qa,key=s.m.qid_of)
  if {s.m.qid_of(q) for q in qa}!={r['qid'] for r in rows}:raise RuntimeError('QA input mismatch')
  if benchmark=='membench':
   from cookbook_membench import coordinates
   coordinates.QID_TO_SAMPLE={s.m.qid_of(q):q['_sample_id'] for q in qa}
  seed=manifest['seed'];cfg=spec['config'];m0=json.loads((ROOT/spec['memories']).read_text())
  s.OUT=out;s.SEED=seed;s.m.OUT=out;s.m.SEED=seed;s.m.MODEL='qwen3.6-flash'
  def api(d,cap,temp=0.):
   client=Client(s.m.key_config(str(d),temperature=temp),d/'provider_attempts.jsonl',cap)
   def invoke(*args,**kwargs):
    print(f'API begin stage={d.relative_to(out)} attempt={client.started+1}/{cap}',flush=True)
    result=client(*args,**kwargs)
    print(f'API finish stage={d.relative_to(out)} attempts={client.started}',flush=True);return result
   # Existing repair adapter reads started after the task; use a forwarding object.
   class Logged:
    @property
    def started(self):return client.started
    def __call__(self,*args,**kwargs):return invoke(*args,**kwargs)
   return Logged()
  s.api=api
  print('embedding_model_loading (local; no API)',flush=True)
  embed=SentenceTransformer(str(s.m.EMBED),device='cpu')
  witness=embed.encode(['witness','witness'],normalize_embeddings=True)
  if abs(float((witness[0]*witness[1]).sum())-1)>1e-5:raise RuntimeError('embedding witness')
  print(f'planning_start n={len(qa)}; frozen once per seed',flush=True);s.build_plans(qa,cfg);print('planning_complete',flush=True)
  context=dict(freeze_hash=digest(manifest),plan_hash=digest(FrozenIntentEngine.plans),config=cfg,seed=seed)
  t=create(benchmark,out,qa,{s.m.qid_of(q):cfg for q in qa},embed,sessions,seed,cap=manifest['intervention_cap'])
  b=Backend(out/'units',t,m0,rows,spec['F0'],spec['S0'],context,benchmark,seed)
  Search(out/'search',b).run();save(out/'process_exit.json',{'status':'completed','time':time.time()})

if __name__=='__main__':main()
