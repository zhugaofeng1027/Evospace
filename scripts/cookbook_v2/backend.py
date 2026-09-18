"""Scientific execution unit independent of the fixed-path search scripts.

Transport implements evaluate/repair. It cannot select recipes or decide gates.
"""
import copy
import statistics
from dataclasses import asdict
from .core import evaluation_signature
from .executor import save
from .coordinates import diagnose
from .statistics import paired,bootstrap,gate
from repair_strategy_config import RepairStrategy,host_admission,paired_admission,should_continue
from repair_scheduler_policy import Policy

class Backend:
 def __init__(self, directory, transport, m0, f0, s0, context, seed):
  from pathlib import Path
  self.directory=Path(directory);self.transport=transport;self.m0=m0
  self.f0=set(f0);self.s0=set(s0);self.allq=self.f0|self.s0
  if self.f0 & self.s0:raise ValueError('cohort overlap')
  self.context=context;self.seed=seed
 def pair(self,a,b,ids,path,offset=0):
  return bootstrap([paired(a,b,ids)],self.seed+offset,path)
 def execute(self,name,p):
  from .executor import Executor
  # This store shares the same atomic unit format, with a full protocol context.
  store=Executor(self.directory/name,self.transport,self.context['freeze_hash'])
  baseline=store.unit('baseline',lambda:{'rows':self.transport.baseline(self.m0,p)})['rows']
  mem=copy.deepcopy(self.m0);previous=baseline;policy=Policy(.5)
  last=None;latest=None;committed_targets=set()
  for n in range(1,4 if p['K'] else 2):
   d=self.directory/name/f'round_{n}'
   def round_unit():
    shadow=self.transport.evaluate(name,n,'shadow',mem,p)
    eligible=[r for r in shadow if r['qid'] in self.f0 and r['f1']==0]
    repair=self.transport.repair(name,n,p,eligible,mem,policy)
    candidate_mem=mem+repair['new']
    candidate=self.transport.evaluate(name,n,'candidate',candidate_mem,p)
    targets=set(repair['routing']['selection']['selected_qids']);non_targets=self.allq-targets
    net=self.pair(shadow,candidate,self.allq,d/'net.json',n)
    safety=self.pair(shadow,candidate,self.s0,d/'S0.json',100+n)
    nt=self.pair(shadow,candidate,non_targets,d/'non_target.json',200+n)
    self.pair(shadow,candidate,self.f0,d/'F0.json',300+n)
    if targets:self.pair(shadow,candidate,targets,d/'target.json',400+n)
    audit=self.transport.audit(shadow,candidate,repair['new'],targets)
    if p['A']==0:
     ad=host_admission(statistics.mean(r['f1'] for r in candidate),statistics.mean(r['f1'] for r in previous))
    else:
     yes=paired_admission(additions=len(repair['new']),net_ci_low=net['conversation_block_bootstrap_95_ci'][0],gained_context=audit['gained_context'],lost_context=audit['lost_context'],scoped=bool(p['I']),unauthorized_exposures=audit['exposures'],non_target_context_changes=audit['context_changes'],non_target_ci_high=nt['conversation_block_bootstrap_95_ci'][1])
     ad={'committed':yes,'label':'PROMOTED' if yes else 'REJECTED','delta':net['mean_delta_f1']}
    committed_mem=candidate_mem if ad['committed'] else mem
    rows=candidate if ad['committed'] else shadow
    decision={'admission':ad,'net':net,'S0':safety,'audit':audit,'exposure':{'non_target_scoped_memory_exposures':audit['exposures']}}
    diagnosis=diagnose(p,shadow,candidate,rows,self.f0,repair,decision)
    groups=repair['routing']['selection'].get('groups',{})
    differences=paired(shadow,candidate,targets)
    if p['T']==2:
     policy.update(n,[{'qid':q,'group':groups[q],'success':differences[q]>0} for q in sorted(targets)])
    cont=should_continue(RepairStrategy(**p),ad['committed'],net['mean_delta_f1'],*net['conversation_block_bootstrap_95_ci'],n)
    save(d/'decision.json',{**decision,'diagnosis':diagnosis,'continue':cont,'posterior':asdict(policy)})
    return {'memories':committed_mem,'rows':rows,'diagnosis':diagnosis,'continue':cont,'posterior':asdict(policy),'committed_targets':sorted(targets) if ad['committed'] else [],'candidate_signature':evaluation_signature(candidate_mem,p,self.context)}
   latest=store.unit(f'round_{n}',round_unit)
   mem=latest['memories'];previous=latest['rows'];policy=Policy(**latest['posterior']);last=latest['candidate_signature'];committed_targets.update(latest['committed_targets'])
   if not latest['continue']:break
  signature=evaluation_signature(mem,p,self.context)
  # Actual submitted terminal is evaluated after rollback, except complete M0
  # identity may use the explicitly shared baseline in the same planning group.
  if signature==evaluation_signature(self.m0,p,self.context):terminal=baseline;source='shared_M0_score'
  elif signature==last:terminal=previous;source='last_committed_candidate'
  else:terminal=self.transport.evaluate(name,0,'terminal',mem,p);source='fresh_terminal'
  return {'run_id':name,'policy':p,'signature':signature,'memories':mem,'rows':terminal,'terminal_score_source':source,'target_qids':sorted(committed_targets),'diagnosis':latest['diagnosis']}
 def compare(self,name,incumbent,candidate):
  d=self.directory/name/'meta'
  # Existing terminal scores are reused only for M0; other states get fresh
  # comparison passes, preserving independent internal and meta gate feedback.
  def rows(state,label):
   if state['signature']==evaluation_signature(self.m0,state['policy'],self.context):return self.transport.baseline(self.m0,state['policy'])
   return self.transport.evaluate(name,0,label,state['memories'],state['policy'])
  a=rows(incumbent,'meta_incumbent');b=rows(candidate,'meta_candidate')
  gain=self.pair(a,b,self.allq,d/'gain.json',800)
  for label,ids in [('S0_noCat5',{r['qid'] for r in a if r['qid'] in self.s0 and int(r['category'])!=5}),('Cat3',{r['qid'] for r in a if int(r['category'])==3})]:
   if ids:self.pair(a,b,ids,d/(label+'.json'),803)
  first=paired(a,b,self.s0);safe=bootstrap([first],self.seed+801,d/'safety_1.json')
  audit=self.transport.audit(a,b,candidate['memories'][len(self.m0):],set(candidate['target_qids']))
  exp=audit['exposures']
  witness=self.transport.request_audit(a,b,self.s0)
  save(d/'answer_program_witness.json',witness)
  structural=bool(candidate['policy']['I']) and exp==0 and witness['passed']
  result=gate(gain['corrected_lower'],safe['corrected_lower'],exp,bool(candidate['policy']['I']),1)
  if structural:
   result.update(accepted=gain['corrected_lower']>0,repeat_safety=False,reasons=[] if gain['corrected_lower']>0 else ['gain'],safety_mode='answer_program_invariance')
  else:result['safety_mode']='statistical_noninferiority'
  if result['repeat_safety']:
   aa=self.transport.evaluate(name,0,'safety_repeat_incumbent',incumbent['memories'],incumbent['policy'])
   bb=self.transport.evaluate(name,0,'safety_repeat_candidate',candidate['memories'],candidate['policy'])
   safe=bootstrap([first,paired(aa,bb,self.s0)],self.seed+802,d/'safety_2.json')
   exp=max(exp,self.transport.audit(aa,bb,candidate['memories'][len(self.m0):],set(candidate['target_qids']))['exposures'])
   result=gate(gain['corrected_lower'],safe['corrected_lower'],exp,bool(candidate['policy']['I']),2)
  result.update(gain=gain['mean_delta_f1'],safety=safe['mean_delta_f1'])
  return result
