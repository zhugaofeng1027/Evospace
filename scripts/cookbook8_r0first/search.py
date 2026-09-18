import copy,json,statistics
from pathlib import Path
from cookbook_v3.core import digest,triggered
from cookbook_v3.executor import save

V0=dict(T=0,L=0,E=0,I=0,A=1,K=0)
def valid(p):
 if set(p)!=set(V0) or p['A']!=1 or p['K']!=0 or any(p[k] not in (0,1) for k in 'TLEI'):
  raise ValueError('Only binary T/L/E/I are searchable; A=1 K=0 fixed')
 return p

def queue(p,d):
 return [r for r in triggered(valid(p),d) if set(r['proposal'])<=set('TLEI')]

def propose(inc,recipes,proposal=None,used=0):
 p=dict(proposal or inc);limit=3 if proposal is None else 1
 changed=0
 while used<len(recipes) and changed<limit:
  nxt={**p,**recipes[used]['proposal']};used+=1
  if nxt!=p:p=nxt;changed+=1
 return (valid(p) if p!=inc and changed else None),used

class Search:
 def __init__(self,out,backend):
  self.out=Path(out);self.b=backend;self.out.mkdir(parents=True,exist_ok=True)
 def run(self):
  import fcntl
  with (self.out/'lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   return self._run()
 def _run(self):
  path=self.out/'state.json'
  if path.exists():state=json.loads(path.read_text())
  else:
   first=self.b.initial()
   state=dict(initial=getattr(self.b,'r0',first),incumbent=first,queue=queue(V0,first['diagnosis']),proposal=None,used=0,tried=[],trace=[])
   save(path,state)
  self.b.bind_initial(state['initial'])
  while len(state['tried'])<7:
   inc=state['incumbent'];p,used=propose(inc['policy'],state['queue'],state['proposal'],state['used'])
   if p is None:break
   if digest(p) in state['tried']:
    state.update(proposal=p,used=used);save(path,state);continue
   name='candidate_'+digest(p)[:16]
   self.b._incumbent_rows=inc.get('rows',[])
   candidate=self.b.execute(name,p)
   decision=self.b.compare(name,inc,candidate,confirmation=False)
   state['tried'].append(digest(p));state['trace'].append(dict(policy=p,decision=decision,run_id=name))
   if decision['accepted']:
    state.update(incumbent=candidate,queue=queue(p,candidate['diagnosis']),proposal=None,used=0)
   elif decision.get('exposures',0)>0 and not p['I']:
    # Insert safety change as next deterministic extension, not a hidden pass.
    recipes=list(state['queue']);recipes.insert(used,dict(name='safety_extension',proposal={'I':1}))
    state.update(proposal=p,used=used,queue=recipes)
   else:state.update(proposal=p,used=used)
   save(path,state)
  final=dict(state=state,claim='same-pool online search; no train/test split or dedicated fresh confirmation')
  save(self.out/'completed.json',final);return final

class Backend:
 def __init__(self,out,t,m0,rows,f0,s0,context,benchmark,seed):
  import importlib
  self.out=Path(out);self.t=t;self.m0=m0;self.rows=rows;self.f0=set(f0);self.s0=set(s0);self.context=context;self.seed=seed
  package='cookbook_membench' if benchmark=='membench' else 'cookbook_v3'
  self.stats=importlib.import_module(package+'.statistics');self.coords=importlib.import_module(package+'.coordinates')
  if self.f0 & self.s0 or self.f0|self.s0!={r['qid'] for r in rows}:raise ValueError('cohort mismatch')
  self.allq=self.f0|self.s0
 def bind_initial(self,state):
  self.rows=state['rows']
  self.f0={r['qid'] for r in self.rows if r['f1']==0 and int(r.get('category',0))!=5}
  self.s0=self.allq-self.f0
  save(self.out/'cohorts.json',dict(F0=sorted(self.f0),S0=sorted(self.s0),source='fresh R0 on unmodified M0; Cat5 excluded from repair'))
 def initial(self):
  path=self.out/'r0_M0'/'state.json'
  if path.exists():
   state=json.loads(path.read_text());self.bind_initial(state);return state
  print('R0: evaluate unmodified M0 FIRST; no repair or extraction',flush=True)
  rows=self.evaluate('r0_M0',self.m0,V0)
  state=dict(run_id='r0_M0',policy=dict(V0),memories=self.m0,rows=rows,target_qids=[],new_memory_count=0)
  self.bind_initial(state)
  eligible=[r for r in rows if r['qid'] in self.f0]
  qualified,_=self.coords.t0_targets(eligible,self.m0)
  gaps=[r['trajectory']['layer_metrics'] for r in eligible]
  n=len(eligible)
  state['diagnosis']=dict(targets=n,eligible=n,t0_diagnostic_coverage=len(qualified)/n if n else None,
   admission_label='INITIAL_UNREPAIRED',admission_delta=0.,exposures=0,s0_delta=0.,
   no_answer_in_new_memory=sum(not x['answer_in_memory'] for x in gaps),
   answer_in_memory_not_context=sum(bool(x['answer_in_memory'] and not x['answer_in_context']) for x in gaps),
   committed=False,committed_gain=0.,remaining_targets=n,
   extraction_signal_source='R0 existing memory answer-coverage proxy, not failed new extraction')
  save(path,state);self.r0=state; self._incumbent_rows=rows
  # Initial policy is executed only after R0 feedback exists.
  first=self.execute('pi0',V0)
  return first
 def evaluate(self,label,mem,p,seed_rows=None):
  ledger=self.out/'pass_ledger.json';state=json.loads(ledger.read_text()) if ledger.exists() else {}
  signature=digest(dict(memories=mem,policy=p,context=self.context))
  if label in state and state[label]['signature']!=signature:raise ValueError('pass input changed')
  if label not in state:
   if len(state)>=8:raise RuntimeError('8-pass hard budget exhausted')
   state[label]=dict(signature=signature,status='reserved');save(ledger,state)
  print(f'PASS {list(state).index(label)+1}/8 {label}: begin',flush=True)
  try: rows=self.t.evaluate(label,0,'qa',mem,p,seed_rows=seed_rows)
  except TypeError as exc:
   if 'seed_rows' not in str(exc): raise
   rows=self.t.evaluate(label,0,'qa',mem,p)
  if len(rows)!=len(self.allq) or {r['qid'] for r in rows}!=self.allq:raise RuntimeError('incomplete QA')
  state[label]['status']='completed';save(ledger,state)
  print(f'PASS {list(state).index(label)+1}/8 {label}: complete score={statistics.mean(r["f1"] for r in rows):.6f}',flush=True)
  return rows
 def execute(self,name,p):
  valid(p);path=self.out/name/'state.json'
  if path.exists():return json.loads(path.read_text())
  eligible=[r for r in self.rows if r['qid'] in self.f0 and r['f1']==0]
  print(f'{name}: repair from M0; R0_eligible={len(eligible)} policy={p}',flush=True)
  repair=self.t.repair(name,1,p,eligible,copy.deepcopy(self.m0))
  mem=self.m0+repair['new'];rows=self.evaluate(name,mem,p,seed_rows=getattr(self,'_incumbent_rows',None))
  targets=set(repair['routing']['selection']['selected_qids'])
  audit=self.t.audit(self.rows,rows,repair['new'],targets)
  delta=statistics.mean(self.stats.paired(self.rows,rows,self.allq).values())
  safety=statistics.mean(self.stats.paired(self.rows,rows,self.s0).values()) if self.s0 else 0.
  # Historical comparison supplies recipe diagnostics only, never an acceptance.
  synthetic=dict(admission=dict(committed=True,label='OUTER_PENDING',delta=delta),net={'mean_delta_f1':delta},S0={'mean_delta_f1':safety},exposure={'non_target_scoped_memory_exposures':audit['exposures']})
  diagnosis=self.coords.diagnose(p,self.rows,rows,rows,self.f0,repair,synthetic)
  result=dict(run_id=name,policy=p,memories=mem,rows=rows,target_qids=sorted(targets),diagnosis=diagnosis,new_memory_count=len(repair['new']))
  save(path,result);return result
 def compare(self,name,a,b,confirmation=False):
  d=self.out/name/'comparison'
  gain=self.stats.bootstrap([self.stats.paired(a['rows'],b['rows'],self.allq)],self.seed,d/'gain.json')
  safety=self.stats.bootstrap([self.stats.paired(a['rows'],b['rows'],self.s0)],self.seed+1,d/'safety.json') if self.s0 else {'corrected_lower':0.,'n':0,'reason':'empty S0, no safety cohort'}
  audit=self.t.audit(a['rows'],b['rows'],b['memories'][len(self.m0):],set(b['target_qids']))
  witness=self.t.request_audit(a['rows'],b['rows'],self.s0)
  structural=bool(b['policy']['I']) and audit['exposures']==0 and witness['passed']
  # Retain previous conservative alpha=.05/16 lower for both checks; no second look.
  safe=structural or safety['corrected_lower']>=-.005
  exposure_ok=not b['policy']['I'] or audit['exposures']==0
  identity=digest((a['memories'],a['policy']['I'] if any(m.get('target_qids') for m in a['memories']) else 0))==digest((b['memories'],b['policy']['I'] if any(m.get('target_qids') for m in b['memories']) else 0))
  # Fresh identity confirmation remains reported, never called a policy gain.
  good=gain['corrected_lower']>0 and not identity
  result=dict(accepted=good and safe and exposure_ok,identity=identity,gain=gain['mean_delta_f1'],gain_lower=gain['corrected_lower'],safety_lower=safety['corrected_lower'],exposures=audit['exposures'],structural_safety=structural,reasons=[k for k,v in [('gain',good),('safety',safe),('exposure',exposure_ok)] if not v],confirmation=confirmation,reused_development_scores=not confirmation)
  save(d/'witness.json',witness);save(d/'decision.json',result)
  print(f'{name}: OUTER decision={result}',flush=True);return result
