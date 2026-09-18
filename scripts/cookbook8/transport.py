"""Sample-aware full-queue QA; per-query durable transport and observable stages."""
import importlib,json,os,threading,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from cookbook_v3.core import digest
from cookbook_v3.executor import save
from cookbook_v3.request_witness import audit
from cookbook_membench.api import Client,STOP

def create(benchmark,*args,**kwargs):
 base=importlib.import_module(('cookbook_membench' if benchmark=='membench' else 'cookbook_v3')+'.repair_transport').Transport
 class Transport(base):
  def evaluate(self,name,n,label,mem,p):return evaluate(self,benchmark,name,n,label,mem,p)
  def request_audit(self,a,b,cohort):return audit(a,b,cohort,all(r.get('cookbook_v2_request_parameters_verified') for r in a+b))
 return Transport(*args,**kwargs)

def cache_usage(phase):
 totals={'input':0,'cached':0,'output':0,'finished':0,'errors':0}
 for path in phase.rglob('provider_attempts.jsonl'):
  for line in path.open():
   try:e=json.loads(line)
   except ValueError:continue
   if e.get('event')!='finish':continue
   totals['finished']+=1;totals['errors']+=not e.get('success',False)
   u=(e.get('response') or {}).get('usage') or {}
   totals['input']+=u.get('prompt_tokens',0) or 0;totals['output']+=u.get('completion_tokens',0) or 0
   totals['cached']+=(u.get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0
 totals['input_token_cache_hit']=f"{100*totals['cached']/totals['input']:.2f}%" if totals['input'] else 'N/A'
 return totals

def validate_events(events):
 starts={e['id'] for e in events if e.get('event')=='start'}
 finishes={e['id']:e for e in events if e.get('event')=='finish'}
 if starts-set(finishes):raise RuntimeError('unresolved provider attempts; recovery audit required')
 if any(e.get('success') is False and ('quota' in e.get('error','').lower() or 'circuit' in e.get('error','').lower()) for e in finishes.values()):
  raise RuntimeError('quota-failed phase requires explicit recovery audit')

def evaluate(t,benchmark,name,n,label,mem,p,seed_rows=None):
 from frozen_intent_plan import FrozenIntentEngine
 from evolvemem.benchmarks import MemBenchAdapter,LoCoMoAdapter
 from evolvemem.evolution import EvolutionConfig,_membench_sample_id_from_session
 from evolvemem.multi_retriever import RetrievalConfig,MultiViewIndex
 from evolvemem.api_cache import _prepare_explicit_cache_messages
 phase=t.out/name/f'round_{n}_{label}';phase.mkdir(parents=True,exist_ok=True)
 path=phase/'query_results.jsonl';identity=digest({'mem':mem,'p':p,'seed':t.seed,'configs':t.configs})
 ident=phase/'identity.json'
 if ident.exists() and json.loads(ident.read_text())['hash']!=identity:raise RuntimeError('changed phase identity')
 save(ident,{'hash':identity,'memory_count':len(mem)})
 rows=t.s.jr(path);byqid={r['qid']:r for r in rows};wanted={t.s.m.qid_of(q) for q in t.qa}
 if len(byqid)!=len(rows) or not set(byqid)<=wanted:raise RuntimeError('invalid checkpoint qids')
 for file in phase.rglob('provider_attempts.jsonl'):validate_events(t.s.jr(file))
 if set(byqid)==wanted:return rows
 local=threading.local()
 def call(*a,**kw):return local.client(*a,**kw)
 call.model_name='qwen3.6-flash';call.base_url=t.s.m.key_config('identity',temperature=0.)['base_url']
 engine=FrozenIntentEngine(llm_call=call,embedder=t.embed,config=EvolutionConfig(max_rounds=1,api_concurrency=256),adapter=MemBenchAdapter(category_hints=True) if benchmark=='membench' else LoCoMoAdapter(),llm_call_factory=lambda _:call)
 print(f'{name}: index_start memories={len(mem)} benchmark={benchmark}',flush=True)
 if benchmark=='membench':
  groups={}
  for m in mem:
   sid=_membench_sample_id_from_session(m.get('session_id'))
   if not sid:raise ValueError('missing sample id')
   groups.setdefault(sid,[]).append(m)
  index={}
  for i,(sid,items) in enumerate(groups.items(),1):
   print(f'{name}: index_sample_start={i}/{len(groups)} sample={sid} memories={len(items)}',flush=True)
   index[sid]=MultiViewIndex(items,t.embed,query_scoped_targeting=bool(p['I']))
   print(f'{name}: index_sample_done={i}/{len(groups)}',flush=True)
 else:
  index=MultiViewIndex(mem,t.embed,query_scoped_targeting=bool(p['I']))
 print(f'{name}: index_complete; QA restored={len(rows)}/{len(wanted)} workers=256 unbatched',flush=True)
 cfg=next(iter(t.configs.values()));ret=RetrievalConfig(**cfg);cid=t.s.m.shared.config_key(cfg)
 incumbent={r['qid']:r for r in (seed_rows or [])}; affected=[]
 if incumbent:
  from evolvemem.evolution import _serialize_retrieved
  from evolvemem.multi_retriever import retrieve_multiview
  for q in t.qa:
   qid=t.s.m.qid_of(q);old=incumbent.get(qid)
   if old is None: affected.append(q);continue
   ix=index[q['_sample_id']] if benchmark=='membench' else index;ix.set_query_scope(str(qid));category=int(q.get('category',0))
   trace={'retrieval':{'steps':[]}}
   got=engine._retrieve_with_intent_planning(ix,q['question'],ret,category,None,trace=trace) if ret.enable_intent_planning else retrieve_multiview(ix,q['question'],config=ret,category=category,reference_date=None)
   sig=digest(_serialize_retrieved(got));oldsig=old.get('context_sha256') or digest(old.get('trajectory',{}).get('retrieval',{}).get('final_retrieved',[]))
   if sig!=oldsig:affected.append(q)
  for q in t.qa:
   if q not in affected:
    row=dict(incumbent[t.s.m.qid_of(q)]);row['reused_incumbent_answer']=True;byqid[row['qid']]=row
  print(f'{name}: local_context_diff affected={len(affected)}/{len(t.qa)}; inherited={len(t.qa)-len(affected)}; no API for signature pass',flush=True)
 else: affected=list(t.qa)
 def work(q):
  if STOP.is_set():raise RuntimeError('provider global stop')
  qid=t.s.m.qid_of(q);d=phase/'requests'/digest(qid);journal=d/'provider_attempts.jsonl'
  local.client=Client(t.s.m.key_config(str(d),temperature=0.),journal,15)
  result=engine._evaluate_qa(index,[q],ret,True)[0]
  row=t.s.m.shared.serialize_result(result,name,cid)
  if benchmark=='membench':
   from evolvemem.layer_metrics import compute_layer_metrics
   visible=[x for x in index[q['_sample_id']].memories if not p['I'] or not x.get('target_qids') or qid in x['target_qids']]
   row['trajectory']['layer_metrics']=compute_layer_metrics(reference=q['answer'],memories=visible,retrieved=row['trajectory']['retrieval']['final_retrieved'],evidence=[],sample_id=q['_sample_id'],score=row['f1'])
  plan=FrozenIntentEngine.plans[qid]
  intents=[s for s in row['trajectory']['retrieval']['steps'] if s['strategy']=='intent_planning']
  if plan.get('bypass'):
   if intents:raise RuntimeError('bypass witness failed')
  elif len(intents)!=1 or intents[0]['subqueries']!=plan['queries']:raise RuntimeError('frozen plan witness failed')
  events=t.s.jr(journal);validate_events(events)
  requests={digest(e['request']['messages']):e['request'] for e in events if e['event']=='start'}
  for step in row['trajectory']['reasoning']:
   if step['stage'] not in ('answer_generation','answer_verification','cat5_freeform_retry'):raise RuntimeError('unsupported answer stage')
   if step.get('skipped'):
    if step.get('reason')!='no_retrieved_context' or row['trajectory']['retrieval']['final_retrieved']:raise RuntimeError('invalid skipped answer branch')
    continue
   r=requests.get(digest(_prepare_explicit_cache_messages(step['messages'])[0]))
   expected=dict(model='qwen3.6-flash',temperature=0.,seed=t.seed,max_completion_tokens=256 if step['stage']=='answer_verification' else 1024 if benchmark=='membench' else 512,extra_body={'enable_thinking':False})
   if r is None or any(r.get(k)!=v for k,v in expected.items()):raise RuntimeError('provider parameter witness failed')
  row['cookbook_v2_request_parameters_verified']=True
  return row
 pool=ThreadPoolExecutor(max_workers=256)
 futures=[pool.submit(work,q) for q in affected if t.s.m.qid_of(q) not in byqid]
 try:
  with path.open('a') as out:
   for f in as_completed(futures):
    row=f.result();out.write(json.dumps(row,ensure_ascii=False)+'\n');out.flush();os.fsync(out.fileno());byqid[row['qid']]=row
    count=len(byqid)
    if count%25==0 or count==len(wanted):
     usage=cache_usage(phase);save(phase/'usage.json',usage)
     print(f'{name}: QA completed={count}/{len(wanted)} workers=256 unbatched input_token_cache_hit={usage["input_token_cache_hit"]}',flush=True)
 except BaseException:
  STOP.set()
  for f in futures:f.cancel()
  raise
 finally:pool.shutdown(wait=True,cancel_futures=True)
 return list(byqid.values())
