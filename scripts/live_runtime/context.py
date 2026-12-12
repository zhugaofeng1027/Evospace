"""Provider accounting and frozen intent plans for a live evaluation."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

from evolvemem.evolution import EvolutionEngine
from .storage import save
from .components import digest
from .api import Client
from .intent import FrozenIntentEngine, binding, digest as plan_digest

def jr(path):return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()] if Path(path).exists() else []
def write_rows(path,rows):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));os.replace(tmp,path)

class Context:
 def api(self,d,cap,temp=0.):
  d=Path(d);log=d/'provider_attempts.jsonl';events=jr(log)
  starts={e['id'] for e in events if e['event']=='start'};ends={e['id'] for e in events if e['event']=='finish'}
  if starts-ends:raise RuntimeError('unresolved provider attempt: recovery audit required')
  if any(e.get('error') and ('quota' in e['error'].lower() or 'circuit' in e['error'].lower()) for e in events):raise RuntimeError('quota failed phase: recovery audit required')
  # cap supplied as additional allowance in serial repair; own calls already charged.
  cfg=self.m.key_config(str(d),temperature=temp);cfg['seed']=self.seed
  client=Client(cfg,log,len(starts)+cap)
  if '/repair/' in str(d):
   class Logged:
    model_name=client.model_name;base_url=client.base_url
    def __call__(_, *args,**kw):
     print(f'API start {d.relative_to(self.out)} attempt={client.started+1}',flush=True)
     result=client(*args,**kw)
     print(f'API finish {d.relative_to(self.out)} attempts={client.started}',flush=True);return result
   return Logged()
  return client
 def plans(self,qa,label):
  d=self.out/label
  def one(q):
   qid=q['meta']['qid'];path=d/digest(qid)/'plan.json'
   if path.exists():value=json.loads(path.read_text())
   else:
    if int(q.get('category',0))==5:queries=[q['question']];bypass=True
    else:
     llm=self.api(path.parent,3,0.);obj=SimpleNamespace(INTENT_PLAN_PROMPT=EvolutionEngine.INTENT_PLAN_PROMPT,llm_call=llm)
     queries=EvolutionEngine._plan_intent_queries(obj,q['question'],self.cfg['intent_max_subqs']);bypass=False
    value=dict(binding=binding(qid,q['question'],self.cfg['intent_max_subqs'],self.seed,self.cfg),queries=queries,queries_hash=plan_digest(queries),bypass=bypass);save(path,value)
   if value['binding']!=binding(qid,q['question'],self.cfg['intent_max_subqs'],self.seed,self.cfg):raise RuntimeError('plan binding')
   return qid,value
  with ThreadPoolExecutor(max_workers=256) as pool:
   for i,(qid,value) in enumerate(pool.map(one,qa),1):
    FrozenIntentEngine.plans[qid]=value
    if i%25==0 or i==len(qa):print(f'{label}: planning={i}/{len(qa)}',flush=True)
  FrozenIntentEngine.plan_seed=self.seed;FrozenIntentEngine.plan_config=self.cfg
