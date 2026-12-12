"""Seed-scoped, immutable planner records; answers are never replayed here."""
import hashlib,inspect,json,threading
from evolvemem.evolution import EvolutionEngine

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def binding(qid,question,max_n,seed,config):
 return {'qid':qid,'question':question,'max_n':max_n,'seed':seed,'config_hash':digest(config),'prompt_hash':digest(EvolutionEngine.INTENT_PLAN_PROMPT),'planner_source_hash':digest(inspect.getsource(EvolutionEngine._plan_intent_queries))}
class FrozenIntentEngine(EvolutionEngine):
 plans={};plan_seed=None;plan_config=None
 def __init__(self,*a,**kw):super().__init__(*a,**kw);self._plan_thread=threading.local()
 def _retrieve_with_intent_planning(self,index,question,ret_config,category,ref_date,trace=None):
  qid=str(getattr(index._query_scope,'qid',''))
  if not qid:raise RuntimeError('Missing thread-local qid for frozen plan')
  self._plan_thread.qid=qid
  return super()._retrieve_with_intent_planning(index,question,ret_config,category,ref_date,trace)
 def _plan_intent_queries(self,question,max_n):
  qid=getattr(self._plan_thread,'qid',None)
  record=self.plans.get(qid)
  expected=binding(qid,question,max_n,self.plan_seed,self.plan_config)
  if record is None or record['binding']!=expected:raise RuntimeError('Frozen planner binding missing or mismatched')
  if digest(record['queries'])!=record['queries_hash']:raise RuntimeError('Frozen plan content mutated')
  return list(record['queries'])
