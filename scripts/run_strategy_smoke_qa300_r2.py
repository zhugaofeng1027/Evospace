"""QA300 smoke only. Fresh phase-isolated requests; drain checkpoint at P5 midpoint."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import sys,json,hashlib,statistics,random,time,copy,logging
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_frozen_memory_mechanism_ablation as m
from repair_scheduler_live_api import DurableAPI
from repair_strategy_config import host_admission,paired_admission,should_continue,RepairStrategy
from repair_scheduler_budget import plan_under_attempt_cap
from evolvemem.extractor import MemoryExtractor,ExtractionConfig
from evolvemem.evolution import EvolutionEngine
from evolvemem.self_guided_targeting import build_session_catalog,locate_sessions
from evolvemem.benchmarks import LoCoMoAdapter
from run_benchmark import _merge_samples_for_evolution
from continue_evolvemem2_sg import scoped_exposure_audit
from sentence_transformers import SentenceTransformer
from frozen_intent_plan import FrozenIntentEngine,binding,digest
ROOT=m.ROOT;OUT=ROOT/'exp/locomo/qwen3.6-flash/strategy_smoke_qa300_r2_20260907';PRE=ROOT/'refine-logs/strategy_smoke_qa300_20260907';SEED=20260908

def read(p):return json.loads(p.read_text())
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2));os.replace(t,p)
def sig(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def jr(p):return m.load_jsonl(p) if p.exists() else []
def status(**x):save(OUT/'status.json',dict(time=time.time(),**x))
def factory(cfg,tracker):return DurableAPI(cfg,Path(tracker.ledger_path).parent/'provider_attempts.jsonl',2250,tracker)
def api(d,cap,temp=0):return DurableAPI(m.key_config(str(d),temperature=temp),d/'provider_attempts.jsonl',cap)
def parallel(f,x):
 with ThreadPoolExecutor(max_workers=64) as pool:return list(pool.map(f,x))
def evaluate(arm,n,label,mem,qa,configs,embed,scoped):
 phase=OUT/arm/f'round_{n}_{label}';result=phase/'query_results.jsonl'
 if result.exists():return jr(result)
 data=[]
 for part in range(2):
  status(status='running',arm=arm,round=n,stage=label,part=part)
  rows=m.evaluate(arm=arm,round_id=n,label=f'{label}_part{part}',memories=mem,qa_items=qa[part*150:(part+1)*150],configs=configs,embedder=embed,concurrency=256,query_scoped=scoped)
  for row in rows:
   steps=row['trajectory']['retrieval']['steps'];intent=[x for x in steps if x['strategy']=='intent_planning']
   plan=FrozenIntentEngine.plans[row['qid']]
   if plan.get('bypass'):assert not intent
   else:assert len(intent)==1 and intent[0]['subqueries']==plan['queries'],row['qid']
  save(OUT/arm/f'round_{n}_{label}_part{part}'/'plan_witness.json',{'queries':len(rows),'plan_sha256':sig(FrozenIntentEngine.plans),'all_subqueries_match':True,'answer_mode':'fresh_phase_isolated_DurableAPI'})
  data.extend(rows)
  if arm=='v_hand' and n==1 and label=='candidate' and part==0 and not (OUT/'resume_authorized.json').exists():
   save(OUT/'drained_checkpoint.json',{'pid':os.getpid(),'completed_qids':[r['qid'] for r in rows],'phase':str(phase),'inflight':0,'time':time.time()})
   status(status='awaiting_external_kill',stage='P5_half_drained')
   while True:time.sleep(1)
 phase.mkdir(parents=True,exist_ok=True);m.write_jsonl(result,sorted(data,key=lambda r:r['qid']));save(phase/'memory_identity.json',{'sha256':sig(mem),'count':len(mem)})
 return data

def paired(a,b,ids,seed,path):
 aa={r['qid']:r for r in a};bb={r['qid']:r for r in b};qs=sorted(set(aa)&set(bb)&set(ids))
 blocks=sorted({q.rsplit('-',1)[0] for q in qs});ds={q:bb[q]['f1']-aa[q]['f1'] for q in qs};rng=random.Random(seed)
 indexes=[[rng.randrange(len(blocks)) for _ in blocks] for _ in range(10000)] if blocks else []
 sums=[sum(ds[q] for q in qs if q.rsplit('-',1)[0]==c) for c in blocks];ns=[sum(q.rsplit('-',1)[0]==c for q in qs) for c in blocks]
 means=[sum(sums[i] for i in idx)/sum(ns[i] for i in idx) for idx in indexes]
 save(path,{'qids':qs,'deltas':ds,'blocks':blocks,'bootstrap_indices':indexes,'seed':seed})
 return {'n':len(qs),'mean_delta_f1':statistics.mean(ds.values()) if ds else None,'conversation_block_bootstrap_95_ci':[m.quantile(means,.025),m.quantile(means,.975)] if means else [None,None]}

def native(d,rows,mem,sessions):
 if (d/'completed.json').exists():return read(d/'new_memories.json')
 missing=m.missing_keywords_native(rows,mem);save(d/'diagnosis.json',{'missing_keywords':missing,'triggered':len(missing)>5})
 live=api(d,150,.1);record=[]
 def capture(messages,max_tokens,temperature):
  response=live(messages,max_tokens,temperature)
  if not response:raise RuntimeError('native transport incomplete')
  record.append({'messages':messages,'max_tokens':max_tokens,'temperature':temperature,'response':response});save(d/'recorded_responses.json',record);return response
 ext=MemoryExtractor(capture,ExtractionConfig());existing=' '.join(x.get('content','').lower() for x in mem);new=[];requests=[]
 for sid,date,turns in sessions:
  if len(missing)<=5:break
  text=' '.join(t.get('text','').lower() for t in turns);matches=[w for w in missing[:10] if w.lower() in text]
  joined=' '.join(x.get('content','').lower() for x in mem if x.get('session_id')==sid)
  if not any(w.lower() not in joined for w in matches):continue
  requests.append(sid);r=ext.extract_session(turns,sid,date)
  for x in r.memories:
   key=x['content'].lower().strip()[:80]
   if key not in existing:new.append(x);existing+=' '+x['content'].lower()
 if any(e['event']=='finish' and not e.get('success') for e in jr(d/'provider_attempts.jsonl')):raise RuntimeError('native provider error; incomplete')
 cursor=iter(record);consumed=[]
 def replay(messages,max_tokens,temperature):
  r=next(cursor);assert r['messages']==messages and r['max_tokens']==max_tokens and r['temperature']==temperature
  consumed.append(r);return r['response']
 host=SimpleNamespace(extractor=MemoryExtractor(replay,ExtractionConfig()))
 expected=EvolutionEngine._targeted_extraction(host,sessions,mem,missing[:10]) if len(missing)>5 else []
 assert len(consumed)==len(record) and sig(expected)==sig(new)
 save(d/'fixture.json',{'status':'PASS','mode':'new_recorded_response_dual_path','full_memory_hash_equal':True,'count':len(new),'requested_sessions':requests,'responses':len(record),'historical_equivalence_claim':False})
 save(d/'new_memories.json',new);save(d/'completed.json',{'provider_attempts':live.started});return new

def sg(d,targets,mem,sessions,n):
 if (d/'completed.json').exists():return read(d/'new_memories.json'),set(read(d/'selection.json')['selected_qids'])
 save(d/'targets.json',targets)
 if len(targets)*3>150:raise RuntimeError('locator reservation exceeds smoke budget')
 if (d/'locations.json').exists():locs=read(d/'locations.json');L=sum(e['event']=='start' for e in jr(d/'locator/provider_attempts.jsonl'))
 else:
  llm=api(d/'locator',max(1,3*len(targets)));catalogs={m.sample_id_of(t):build_session_catalog(mem,m.sample_id_of(t)) for t in targets}
  locs=parallel(lambda t:locate_sessions(llm_call=llm,qid=t['qid'],question=t['question'],session_catalog=catalogs[m.sample_id_of(t)],top_k=2),targets)
  if any(not x.get('raw_response') for x in locs):raise RuntimeError('locator transport incomplete')
  L=llm.started;save(d/'locations.json',locs)
 lm={x['qid']:x for x in locs};cs=[{'qid':t['qid'],'question':t['question'],'score':0.,'session_ids':lm[t['qid']]['selected_session_ids']} for t in targets]
 selection=plan_under_attempt_cap(cs,150,L,SEED+n,1.,batch_size=8,attempts_per_batch=1)
 selection['budget_mode']='actual_attempts_task_cap_3_sequential_no_outcome_resampling'
 save(d/'selection.json',selection)
 tasks=selection['tasks'];sm={sid:(date,turns) for sid,date,turns in sessions}
 results=[]
 for t in tasks:
  p=d/'tasks'/(sig(t)+'.json');task_dir=d/'extraction'/sig(t)
  if p.exists():results.append(read(p));continue
  spent=sum(e['event']=='start' for f in (d/'extraction').rglob('provider_attempts.jsonl') for e in jr(f)) if (d/'extraction').exists() else 0
  own=sum(e['event']=='start' for e in jr(task_dir/'provider_attempts.jsonl'))
  remaining=150-L-spent
  if remaining<=0 and own==0:
   save(d/'budget_exhausted.json',{'locator':L,'extraction':spent,'pending_task':t,'completed_tasks':len(results)})
   raise RuntimeError('Intervention cap reached before all planned tasks; no posthoc partial-cohort evaluation')
  llm=api(task_dir,min(3,own+remaining))
  extractor=MemoryExtractor(llm,ExtractionConfig(max_retries=3,llm_max_tokens=4096,llm_temperature=0.,min_restatement_words=3))
  date,turns=sm[t['session_id']];r=extractor.extract_targeted_evidence(turns,t['session_id'],date,targets=t['targets'])
  x={'task':t,'success':r.success,'error':r.error,'memories':r.memories,'provider_attempts':llm.started}
  save(p,x);results.append(x)
 save(d/'batch_results.json',results)
 extraction_spent=sum(e['event']=='start' for f in (d/'extraction').rglob('provider_attempts.jsonl') for e in jr(f))
 assert L+extraction_spent<=150
 new=[];seen={' '.join(x['content'].lower().split()) for x in mem}
 for r in results:
  for x in r['memories']:
   key=' '.join(x['content'].lower().split())
   if key not in seen:seen.add(key);new.append(x)
 save(d/'new_memories.json',new);save(d/'completed.json',{'locator_attempts':L,'extraction_attempts':extraction_spent,'budget':150})
 return new,set(selection['selected_qids'])

def build_plans(qa,cfg):
 path=OUT/'seed_plans.json'
 if path.exists():plans=read(path)
 else:
  def work(q):
   qid=m.qid_of(q);d=OUT/'planning'/qid;record=d/'plan.json'
   if record.exists():return qid,read(record)
   if int(q.get('category',0))==5:
    x={'binding':binding(qid,q['question'],cfg['intent_max_subqs'],SEED,cfg),'queries':[q['question']],'queries_hash':digest([q['question']]),'calls':[],'bypass':'category5'}
    save(record,x);return qid,x
   llm=api(d,3,0.);calls=[]
   def capture(*args):
    result=llm(*args);calls.append({'args':args,'raw_response':result});return result
   obj=SimpleNamespace(INTENT_PLAN_PROMPT=EvolutionEngine.INTENT_PLAN_PROMPT,llm_call=capture)
   queries=EvolutionEngine._plan_intent_queries(obj,q['question'],cfg['intent_max_subqs'])
   events=jr(d/'provider_attempts.jsonl')
   if not any(e['event']=='finish' and e.get('success') for e in events):raise RuntimeError('Plan transport incomplete')
   x={'binding':binding(qid,q['question'],cfg['intent_max_subqs'],SEED,cfg),'queries':queries,'queries_hash':digest(queries),'calls':calls}
   save(record,x);return qid,x
  plans=dict(parallel(work,qa));save(path,plans)
 assert set(plans)=={m.qid_of(q) for q in qa}
 for q in qa:assert plans[m.qid_of(q)]['binding']==binding(m.qid_of(q),q['question'],cfg['intent_max_subqs'],SEED,cfg)
 FrozenIntentEngine.plans=plans;FrozenIntentEngine.plan_seed=SEED;FrozenIntentEngine.plan_config=cfg
 save(OUT/'plan_freeze.json',{'sha256':sig(plans),'qid_count':len(plans),'before_any_QA':not bool(list(OUT.glob('*/*/query_results.jsonl'))),'scope':'one_seed_all_r2_passes'})

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 for rel,h in read(OUT/'freeze_manifest.json').items():
  assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h,rel
 m.OUT=OUT;m.SEED=SEED;m.MODEL='qwen3.6-flash';m.make_tracked_llm_call=factory
 q=read(PRE/'qa300_qids.json');f0=set(q['F0']);s0=set(q['S0']);allq=set(q['qids'])
 base=read(OUT/'inputs/R1_committed.json');assert len(base)==5219
 assert sig(base)=='fabd3786cfa5cfc30d7a4363622c71b2005ae2ce6c0181e05c70b5d3e58dfb3a'
 sessions,qa=_merge_samples_for_evolution(LoCoMoAdapter().load(str(m.DATA)));qa=sorted([x for x in qa if m.qid_of(x) in allq],key=m.qid_of);assert len(qa)==300
 cfg=read(PRE/'inputs/public_start.json')['frozen_config'];configs={m.qid_of(x):cfg for x in qa}
 build_plans(qa,cfg)
 m.EvolutionEngine=FrozenIntentEngine
 embed=SentenceTransformer(str(m.EMBED),device='cpu');w=embed.encode(['smoke witness','smoke witness'],normalize_embeddings=True);assert abs(float((w[0]*w[1]).sum())-1)<1e-5
 baseline=[] # v2 uses a fresh v_hand shadow; no reused QA responses
 for arm in ['v_hand']:
  mem=copy.deepcopy(base);prev=baseline;first=None;last_candidate=None
  for n in range(2,3):
   d=OUT/arm/f'round_{n}';decision=d/'decision.json'
   if decision.exists():
    x=read(decision);mem=read(d/'committed_memories.json');prev=jr(d/'committed_rows.jsonl');first=first or jr(OUT/arm/'round_2_shadow/query_results.jsonl')
    last_candidate=read(d/'candidate_memory_hash.json')['hash']
    if x['continue']:continue
    break
   shadow=evaluate(arm,n,'shadow',mem,qa,configs,embed,arm=='v_hand');first=first or shadow
   eligible=[r for r in shadow if r['qid'] in f0 and r['f1']==0]
   if arm=='v0':new=native(d/'repair',eligible,mem,sessions);targets={r['qid'] for r in eligible}
   else:new,targets=sg(d/'repair',eligible,mem,sessions,n)
   candidate_mem=mem+new;last_candidate=sig(candidate_mem);save(d/'candidate_memory_hash.json',{'hash':last_candidate})
   candidate=evaluate(arm,n,'candidate',candidate_mem,qa,configs,embed,arm=='v_hand')
   net=paired(shadow,candidate,allq,SEED+100+n,d/'net_pair.json');target=paired(shadow,candidate,targets,SEED+200+n,d/'target_pair.json');safety=paired(shadow,candidate,s0,SEED+300+n,d/'S0_pair.json');nt=paired(shadow,candidate,allq-targets,SEED+400+n,d/'non_target_pair.json')
   context=m.retrieval_context_audit(shadow,candidate,allq-targets);scontext=m.retrieval_context_audit(shadow,candidate,s0);exposure=scoped_exposure_audit(candidate,new,targets);trans=m.answer_context_transitions(shadow,candidate,targets)
   if arm=='v0':ad=host_admission(statistics.mean(r['f1'] for r in candidate),statistics.mean(r['f1'] for r in prev));promoted=ad['committed']
   else:
    promoted=paired_admission(additions=len(new),net_ci_low=net['conversation_block_bootstrap_95_ci'][0],gained_context=trans.get('false->true',0),lost_context=trans.get('true->false',0),scoped=True,unauthorized_exposures=exposure['non_target_scoped_memory_exposures'],non_target_context_changes=context['ordered_context_changes'],non_target_ci_high=nt['conversation_block_bootstrap_95_ci'][1]);ad={'committed':promoted}
   if promoted:mem=candidate_mem;prev=candidate
   else:prev=shadow
   would_continue=should_continue(RepairStrategy(K=1),promoted,net['mean_delta_f1'],*net['conversation_block_bootstrap_95_ci'],n)
   cont=False # only R2 authorized
   save(d/'committed_memories.json',mem);m.write_jsonl(d/'committed_rows.jsonl',prev)
   save(decision,{'arm':arm,'round':n,'promoted':promoted,'admission':ad,'continue':cont,'stop_reason':'r2_single_round_authorization','would_continue':would_continue,'paired_candidate_delta':net,'target_delta':target,'F0_delta':paired(shadow,candidate,f0,SEED+500+n,d/'F0_pair.json'),'S0_delta':safety,'non_target_delta':nt,'context_audit':context,'S0_context_audit':scontext,'exposure_audit':exposure,'transitions':trans,'selected_qids':sorted(targets),'memory_count':len(mem),'S0_noninferiority_report_only':safety['conversation_block_bootstrap_95_ci'][0]>=-.005})
   if not cont:break
  if sig(mem)!=last_candidate:terminal=evaluate(arm,0,'terminal',mem,qa,configs,embed,arm=='v_hand')
  else:terminal=prev
  calibration=terminal if sig(mem)==sig(base) else evaluate(arm,2,'calibration',base,qa,configs,embed,True)
  save(OUT/'calibration.json',{'pair':paired(first,calibration,allq,SEED+1200,OUT/'calibration_pair.json'),'S0':paired(first,calibration,s0,SEED+1201,OUT/'calibration_S0_pair.json'),'context':m.retrieval_context_audit(first,calibration,allq),'same_memory_hash':sig(base),'plan_hash':sig(FrozenIntentEngine.plans)})
  save(OUT/arm/'terminal_summary.json',{'memory_hash':sig(mem),'mean_f1':statistics.mean(r['f1'] for r in terminal),'meta_delta':paired(first,terminal,allq,SEED+900,OUT/arm/'meta_pair.json')})
 status(status='completed',scope='smoke_only')
if __name__=='__main__':
 try:main()
 except BaseException as e:
  status(status='incomplete',error=type(e).__name__+': '+str(e));raise
