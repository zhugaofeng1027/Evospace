"""QA300 provider adapter. No fixed-path runner main or repair dispatch is used.

Reuses the established frozen-plan QA primitive and DurableAPI journals only.
Interventions are serial to make the shared attempt cap exact.
"""
import json
from pathlib import Path
from .core import digest
from .executor import save
from .coordinates import route,normalize_new

class Transport:
 def __init__(self,out,qa,configs,embed,sessions,seed,cap=150):
  import run_strategy_smoke_qa300_r2 as s
  from frozen_intent_plan import FrozenIntentEngine
  self.s=s;self.out=Path(out);self.qa=qa;self.configs=configs;self.embed=embed;self.sessions=sessions;self.seed=seed;self.cap=cap
  s.OUT=self.out;s.SEED=seed;s.m.OUT=self.out;s.m.SEED=seed
  s.m.make_tracked_llm_call=s.factory;s.m.EvolutionEngine=FrozenIntentEngine
 def evaluate(self,name,n,label,mem,p):
  return self.s.evaluate(name,n,label,mem,self.qa,self.configs,self.embed,bool(p['I']))
 def baseline(self,mem,p):
  # Scope is part of the complete signature: use distinct baseline groups.
  return self.evaluate('shared_M0_I'+str(p['I']),0,'baseline',mem,p)
 def audit(self,a,b,new,targets):
  from continue_evolvemem2_sg import scoped_exposure_audit
  ids={r['qid'] for r in a}-targets
  exposed=scoped_exposure_audit(b,new,targets)
  # Also detect a scoped entry leaking to a different selected target.
  wrong_target=0
  for row in b:
   if row['qid'] not in targets:continue
   for hit in row['trajectory']['retrieval']['final_retrieved']:
    matches=[x for x in new if (x.get('content'),x.get('session_id'),x.get('dia_ids'))==(hit.get('content'),hit.get('session_id'),hit.get('dia_ids'))]
    if matches and all(x.get('target_qids') and row['qid'] not in x['target_qids'] for x in matches):wrong_target+=1
  trans=self.s.m.answer_context_transitions(a,b,targets)
  ctx=self.s.m.retrieval_context_audit(a,b,ids)
  return {'exposures':exposed['non_target_scoped_memory_exposures']+wrong_target,'gained_context':trans.get('false->true',0),'lost_context':trans.get('true->false',0),'context_changes':ctx['ordered_context_changes'],'exposure_detail':exposed,'context_detail':ctx}
 def repair(self,name,n,p,eligible,mem,posterior):
  from evolvemem.extractor import MemoryExtractor,ExtractionConfig
  from evolvemem.self_guided_targeting import locate_sessions
  d=self.out/name/f'round_{n}'/'repair';done=d/'completed.json'
  if done.exists():return json.loads(done.read_text())
  def spent():return sum(e['event']=='start' for f in d.rglob('provider_attempts.jsonl') for e in self.s.jr(f))
  def locate(row,catalog):
   path=d/'locations'/(row['qid']+'.json')
   if path.exists():return json.loads(path.read_text())
   phase=d/'locator'/row['qid'];own=sum(e['event']=='start' for e in self.s.jr(phase/'provider_attempts.jsonl'))
   remaining=self.cap-spent()
   if remaining<=0:raise RuntimeError('locator cap exhausted; incomplete')
   llm=self.s.api(phase,min(3,own+remaining))
   value=locate_sessions(llm_call=llm,qid=row['qid'],question=row['question'],session_catalog=catalog,top_k=2)
   if not value.get('raw_response'):raise RuntimeError('locator transport incomplete')
   save(path,value);return value
  routing_path=d/'routing.json'
  if routing_path.exists():routing=json.loads(routing_path.read_text())
  else:
   routing=route(p,eligible,mem,self.sessions,locate,posterior,spent,self.cap,self.seed+n)
   save(routing_path,routing)
  session_map={sid:(date,turns) for sid,date,turns in self.sessions};results=[]
  for task in routing['selection']['tasks']:
   key=digest(task);record=d/'tasks'/(key+'.json');phase=d/'extraction'/key
   if record.exists():results.append(json.loads(record.read_text()));continue
   own=sum(e['event']=='start' for e in self.s.jr(phase/'provider_attempts.jsonl'));remaining=self.cap-spent()
   if remaining<=0 and own==0:raise RuntimeError('cap exhausted before planned tasks complete; incomplete')
   # Native E0 keeps extractor retry semantics, but remains under global cap.
   task_limit=3 if p['E'] else 15
   live=self.s.api(phase,min(task_limit,own+max(0,remaining)),0. if p['E'] else .1)
   def llm(*args,**kwargs):
    response=live(*args,**kwargs)
    if not response:raise RuntimeError('extraction transport exhausted; incomplete')
    return response
   cfg=ExtractionConfig(max_retries=3,llm_max_tokens=4096,llm_temperature=0.,min_restatement_words=3) if p['E'] else ExtractionConfig()
   ext=MemoryExtractor(llm,cfg);date,turns=session_map[task['session_id']]
   value=ext.extract_targeted_evidence(turns,task['session_id'],date,targets=task['targets']) if p['E'] else ext.extract_session(turns,task['session_id'],date)
   # Completed invalid extraction is an observed extraction failure. Unresolved
   # provider requests are rejected by DurableAPI before any resume operation.
   events=self.s.jr(phase/'provider_attempts.jsonl')
   if {e['id'] for e in events if e['event']=='start'}-{e['id'] for e in events if e['event']=='finish'}:raise RuntimeError('unresolved extraction; incomplete')
   result={'task':task,'success':value.success,'error':value.error,'memories':value.memories,'provider_attempts':live.started}
   save(record,result);results.append(result)
  new,dropped=normalize_new(p,results,mem)
  result={'routing':routing,'tasks':results,'new':new,'dropped_unbound':dropped,'attempts':spent(),'cap':self.cap}
  if result['attempts']>self.cap:raise RuntimeError('attempt cap exceeded')
  save(done,result);return result
