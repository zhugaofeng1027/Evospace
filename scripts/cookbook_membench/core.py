"""Pure recipe automaton and evaluation identity. No provider calls."""
import copy,hashlib,json
from dataclasses import asdict
from repair_strategy_config import RepairStrategy

SIGMA=0.007236748996008407
RECIPES=[('t0_diagnostic_starvation',{'T':1}),('stale_gate',{'A':1}),('collateral',{'I':1}),('extraction_gap',{'E':1}),('localization_gap',{'L':1}),('residual',{'K':1})]
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def valid(p):
 RepairStrategy(**p)
 if p['T'] not in (0,1):raise ValueError('T2 removed: T must be 0 or 1')
 return p

def triggered(p,d):
 valid(p)
 n=d['targets'];coverage=d['t0_diagnostic_coverage']
 yes=[p['T']==0 and coverage is not None and coverage<.5,
      p['A']==0 and d['admission_label'] in ('REJECTED','SOFT_ADOPT') and abs(d['admission_delta'])<2*SIGMA,
      p['I']==0 and (d['exposures']>0 or d['s0_delta']<-SIGMA),
      p['E']==0 and n>0 and d['no_answer_in_new_memory']>=.3*n,
      p['L']==0 and n>0 and d['answer_in_memory_not_context']>=.3*n,
      p['K']==0 and d['committed'] and d['committed_gain']>=.01 and d['remaining_targets']>=20]
 return [dict(name=name,proposal=change) for (name,change),match in zip(RECIPES,yes) if match]

def evaluation_signature(memories,p,context):
 # Scope is explicit: conservative identity; no inferred equivalence across I values.
 required={'retrieval_config','answer_config','plan_hash','prompt_code_hashes','model_parameters','qa_hash'}
 if not required<=set(context):raise ValueError('incomplete evaluation identity')
 return digest({'ordered_memories':memories,'scope_mode':p['I'] if any(m.get('target_qids') for m in memories) else 'no_scoped_entries','context':context})

class Selector:
 def __init__(self,incumbent,diagnosis,state=None):
  if state is not None:
   valid(state['incumbent'])
   if state.get('proposal') is not None:valid(state['proposal'])
   for recipe in state['queue']:
    if recipe['proposal'].get('T')==2:raise ValueError('Legacy T2 queue requires explicit migration')
   self.state=copy.deepcopy(state);return
  self.state={'incumbent':valid(copy.deepcopy(incumbent)),'diagnosis':copy.deepcopy(diagnosis),'queue':triggered(incumbent,diagnosis),'proposal':None,'used':[],'tried':[],'trace':[],'stopped':False}
 def _extend(self):
  st=self.state
  for i,recipe in enumerate(st['queue']):
   if i in st['used']:continue
   st['used'].append(i);proposal={**st['proposal'],**recipe['proposal']}
   if proposal==st['proposal']:continue
   if sum(proposal[k]!=st['incumbent'][k] for k in proposal)>5:return False
   st['proposal']=valid(proposal);return True
  return False
 def next(self):
  st=self.state
  if st['stopped'] or len(st['tried'])>=8:return None
  if st['proposal'] is None:
   st['proposal']=copy.deepcopy(st['incumbent']);st['used']=[]
   for _ in range(3):
    if not self._extend():break
  while st['proposal']==st['incumbent'] or digest(st['proposal']) in st['tried']:
   if not self._extend():st['stopped']=True;return None
  return copy.deepcopy(st['proposal'])
 def observe(self,result,diagnosis=None):
  st=self.state;p=st['proposal']
  if p is None:raise ValueError('no pending proposal')
  if result.get('incomplete'):raise RuntimeError('Infrastructure incomplete: selector must not advance')
  key=digest(p)
  if key in st['tried']:raise ValueError('duplicate observation')
  if result['accepted'] and diagnosis is None:raise ValueError('accepted result requires own diagnosis')
  st['tried'].append(key);st['trace'].append({'policy':copy.deepcopy(p),'result':copy.deepcopy(result)})
  if result['accepted']:
   if diagnosis is None:raise ValueError('accepted result requires own diagnosis')
   st.update(incumbent=copy.deepcopy(p),diagnosis=copy.deepcopy(diagnosis),queue=triggered(p,diagnosis),proposal=None,used=[])
  else:
   # Identity is a gain rejection, never a safety escalation.
   if not result.get('identity') and result.get('exposures',0)>0 and p['I']==0:
    candidate={**p,'I':1}
    if sum(candidate[k]!=st['incumbent'][k] for k in candidate)<=5:
     st['proposal']=candidate
     for i,r in enumerate(st['queue']):
      if r['name']=='collateral' and i not in st['used']:st['used'].append(i)
     return
   if not self._extend():st['stopped']=True
