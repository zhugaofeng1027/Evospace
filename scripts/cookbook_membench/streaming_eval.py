"""Sample-isolated MemBench evaluator, full queue and per-query completion."""
import json,os,threading
from concurrent.futures import ThreadPoolExecutor,as_completed
from .api import Client,STOP
from .executor import save
from .core import digest
from frozen_intent_plan import FrozenIntentEngine
from evolvemem.benchmarks import MemBenchAdapter
from evolvemem.evolution import EvolutionConfig,_build_membench_indices
from evolvemem.multi_retriever import RetrievalConfig

def evaluate(t,name,n,label,mem,p,seed_rows):
 s=t.s;m=s.m;phase=t.out/name/f'round_{n}_{label}_stream';phase.mkdir(parents=True,exist_ok=True);path=phase/'query_results.jsonl'
 existing=s.jr(path);byqid={r['qid']:r for r in existing}
 if len(byqid)!=len(existing):raise RuntimeError('duplicate checkpoint')
 wanted={m.qid_of(q) for q in t.qa}
 if not set(byqid)<=wanted:raise RuntimeError('foreign checkpoint qid')
 pending=[q for q in t.qa if m.qid_of(q) not in byqid]
 if not pending:return list(byqid.values()),phase
 local=threading.local()
 def call(*args,**kw):return local.client(*args,**kw)
 call.model_name='qwen3.6-flash';call.base_url=m.key_config('identity',temperature=0.)['base_url']
 engine=FrozenIntentEngine(llm_call=call,embedder=t.embed,config=EvolutionConfig(max_rounds=1,api_concurrency=256),adapter=MemBenchAdapter(category_hints=True),llm_call_factory=lambda _:call)
 indices=_build_membench_indices(mem,t.embed,query_scoped_targeting=bool(p['I']))
 cfg=next(iter(t.configs.values()));ret=RetrievalConfig(**cfg);cid=m.shared.config_key(cfg)
 def work(q):
  if STOP.is_set():raise RuntimeError('global provider stop before query')
  qid=m.qid_of(q);d=phase/'requests'/digest(qid)
  local.client=Client(m.key_config(str(d),temperature=0.),d/'provider_attempts.jsonl',15)
  result=engine._evaluate_qa(indices,[q],ret,True)[0]
  row=m.shared.serialize_result(result,name,cid)
  # Recompute lexical diagnostic against this sample only and visible entries.
  from evolvemem.layer_metrics import compute_layer_metrics
  visible=[x for x in indices[q['_sample_id']].memories if not p['I'] or not x.get('target_qids') or qid in x['target_qids']]
  row['trajectory']['layer_metrics']=compute_layer_metrics(reference=q['answer'],memories=visible,retrieved=row['trajectory']['retrieval']['final_retrieved'],evidence=[],sample_id=q['_sample_id'],score=row['f1'])
  return row
 print(f'{name} R{n} {label}: restored={len(byqid)}/504 workers=256 unbatched',flush=True)
 with path.open('a') as output:
  pool=ThreadPoolExecutor(max_workers=256)
  futures=[pool.submit(work,q) for q in pending]
  try:
   for f in as_completed(futures):
    row=f.result();output.write(json.dumps(row,ensure_ascii=False)+'\n');output.flush();os.fsync(output.fileno());byqid[row['qid']]=row
    count=len(byqid);s.status(status='running',arm=name,round=n,stage=label,completed=count,total_qids=504,batching=False,workers=256)
    if count%25==0 or count==504:print(f'{name} R{n} {label}: completed={count}/504',flush=True)
  except BaseException:
   STOP.set()
   for f in futures:f.cancel()
   raise
  finally:pool.shutdown(wait=True,cancel_futures=True)
 if set(byqid)!=wanted:raise RuntimeError('incomplete pass')
 return list(byqid.values()),phase
