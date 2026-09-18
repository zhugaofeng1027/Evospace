"""Full-LoCoMo QA adapter with explicit request parameter verification."""
from pathlib import Path
import json
from .repair_transport import Transport as Base
from .executor import save
from .core import digest
from .request_witness import audit
from evolvemem.api_cache import _prepare_explicit_cache_messages

class Transport(Base):
 def evaluate(self,name,n,label,mem,p):
  from frozen_intent_plan import FrozenIntentEngine
  phase=self.out/name/f'round_{n}_{label}';result=phase/'query_results.jsonl'
  if result.exists():return self.s.jr(result)
  from .streaming_eval import evaluate
  data=[];ledger_dirs=[]
  # Migration only: already completed historical batches retain their scores.
  for old in sorted((self.out/name).glob(f'round_{n}_{label}_part*')):
   path=old/'query_results.jsonl'
   if path.exists():
    oldrows=self.s.jr(path)
    if oldrows:data.extend(oldrows);ledger_dirs.append(old)
  rows,streamdir=evaluate(self,name,n,label,mem,p,data)
  ledger_dirs.append(streamdir)
  by_messages={}
  for ledger in ledger_dirs:
   events=[e for event_path in ledger.rglob('provider_attempts.jsonl') for e in self.s.jr(event_path)]
   for e in events:
    if e['event']=='start':by_messages.setdefault(digest(e['request']['messages']),[]).append(e['request'])
  for row in rows:
   plan=FrozenIntentEngine.plans[row['qid']]
   intents=[x for x in row['trajectory']['retrieval']['steps'] if x['strategy']=='intent_planning']
   if plan.get('bypass'):
    if intents:raise RuntimeError('unexpected planner in bypass')
   elif len(intents)!=1 or intents[0]['subqueries']!=plan['queries']:raise RuntimeError('plan witness failed')
   for step in row['trajectory']['reasoning']:
    if step['stage'] not in ('answer_generation','answer_verification','cat5_freeform_retry'):raise RuntimeError('unsupported answer stage')
    messages=_prepare_explicit_cache_messages(step['messages'])[0]
    requests=by_messages.get(digest(messages),[])
    if not requests:raise RuntimeError('answer trace missing provider request')
    expected={'model':'qwen3.6-flash','temperature':0.,'seed':self.seed,'max_completion_tokens':256 if step['stage']=='answer_verification' else 1024,'extra_body':{'enable_thinking':False}}
    if any({k:r.get(k) for k in expected}!=expected for r in requests):raise RuntimeError('provider parameter mismatch')
   row['cookbook_v2_request_parameters_verified']=True
  data=rows
  save(phase/'plan_request_witness.json',{'n':len(rows),'all_verified':True,'plan_hash':digest(FrozenIntentEngine.plans),'batching':False})
  phase.mkdir(parents=True,exist_ok=True);self.s.m.write_jsonl(result,sorted(data,key=lambda r:r['qid']));save(phase/'memory_identity.json',{'count':len(mem),'hash':digest(mem)})
  return data
 def baseline(self,mem,p):
  effective=p['I'] if any(m.get('target_qids') for m in mem) else 0
  return self.evaluate('shared_M0_I'+str(effective),0,'baseline',mem,{**p,'I':effective})
 def request_audit(self,a,b,s0):
  params=all(r.get('cookbook_v2_request_parameters_verified') for r in a+b)
  return audit(a,b,s0,params)
