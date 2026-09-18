import copy
import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cookbook_v1.core import Selector,triggered,evaluation_signature
from cookbook_v1.coordinates import scoped_bind,normalize_new
from cookbook_v1.executor import Executor

P=dict(T=0,L=0,E=0,I=0,A=0,K=0)
D=dict(targets=39,t0_diagnostic_coverage=7/39,admission_label='REJECTED',admission_delta=-.0071149,exposures=97,s0_delta=-.0134,no_answer_in_new_memory=39,answer_in_memory_not_context=17,committed=False,committed_gain=0.,remaining_targets=39,budget_bound=None)

class Tests(unittest.TestCase):
 def test_trigger_order(self):
  self.assertEqual([x['name'] for x in triggered(P,D)],['t0_diagnostic_starvation','stale_gate','collateral','extraction_gap','localization_gap'])
 def test_zero_denominator_and_t1(self):
  self.assertNotIn('t0_diagnostic_starvation',[x['name'] for x in triggered(P,{**D,'t0_diagnostic_coverage':None})])
  self.assertNotIn('t0_diagnostic_starvation',[x['name'] for x in triggered({**P,'T':1},D)])
 def test_localization_without_e(self):
  self.assertIn('localization_gap',[x['name'] for x in triggered(P,D)])
 def test_identity_extends(self):
  s=Selector(P,D);self.assertEqual(s.next(),{**P,'T':1,'A':1,'I':1})
  s.observe({'accepted':False,'identity':True,'exposures':100})
  self.assertEqual(s.next(),{**P,'T':1,'A':1,'I':1,'E':1})
  s.observe({'accepted':False});self.assertEqual(s.next(),{**P,'T':1,'A':1,'I':1,'E':1,'L':1})
  s.observe({'accepted':False});self.assertIsNone(s.next())
 def test_incomplete_no_mutation(self):
  s=Selector(P,D);s.next();old=copy.deepcopy(s.state)
  with self.assertRaises(RuntimeError):s.observe({'incomplete':True})
  self.assertEqual(old,s.state)
  with self.assertRaises(ValueError):s.observe({'accepted':True})
  self.assertEqual(old,s.state)
 def test_restore_pending(self):
  s=Selector(P,D);p=s.next();r=Selector(P,D,json.loads(json.dumps(s.state)))
  self.assertEqual(p,r.next());r.observe({'accepted':False});s.observe({'accepted':False});self.assertEqual(s.state,r.state)
 def test_accept_rebuilds(self):
  s=Selector(P,D);p=s.next();s.observe({'accepted':True}, {**D,'no_answer_in_new_memory':0,'answer_in_memory_not_context':0,'committed':True,'committed_gain':.02})
  self.assertEqual(s.next(),{**p,'K':1})
 def test_signature_all_fields(self):
  c=dict(retrieval_config={},answer_config={},plan_hash='a',prompt_code_hashes={},model_parameters={},qa_hash='b')
  m=[{'content':'a'},{'content':'b'}];base=evaluation_signature(m,P,c)
  self.assertNotEqual(base,evaluation_signature(m[::-1],P,c))
  self.assertNotEqual(base,evaluation_signature(m,{**P,'I':1},c))
  for key in c:self.assertNotEqual(base,evaluation_signature(m,P,{**c,key:'changed'}))
  with self.assertRaises(ValueError):evaluation_signature(m,P,{})
 def test_scoped_binding(self):
  m={'content':'abc','session_id':'conv-1::s1'}
  self.assertEqual(scoped_bind(m,['conv-1-1','conv-2-1'],'conv-1::s1')['target_qids'],['conv-1-1'])
  results=[{'task':{'session_id':'conv-1::s1','targets':[{'qid':'conv-1-1'},{'qid':'conv-2-1'}]},'memories':[m]}]
  new,_=normalize_new({**P,'T':1,'I':1},results,[])
  self.assertEqual(new[0]['target_qids'],['conv-1-1'])
 def test_all96_normalization(self):
  for t,l,e,i,a,k in itertools.product(range(3),*[range(2)]*5):
   p=dict(T=t,L=l,E=e,I=i,A=a,K=k)
   result={'task':{'session_id':'conv-1::s1','targets':[{'qid':'conv-1-1'}]},'memories':[{'session_id':'conv-1::s1','content':'specific fact','target_qids':['conv-1-1']}]}
   new,_=normalize_new(p,[result],[])
   self.assertEqual(len(new),1)
   if i:self.assertEqual(new[0]['target_qids'],['conv-1-1'])
 def test_resume_no_repeat_units(self):
  class Backend:
   def __init__(self):self.calls=[];self.fail=True
   def execute(self,name,p):
    self.calls.append(name)
    return {'signature':'same','diagnosis':D,'policy':p}
   def compare(self,*args):raise AssertionError('identity must not call meta')
  b=Backend()
  with tempfile.TemporaryDirectory() as d:
   one=Executor(d,b,'freeze').run(P);n=len(b.calls)
   two=Executor(d,b,'freeze').run(P)
   self.assertEqual(one,two);self.assertEqual(len(b.calls),n)
   self.assertEqual(len(one['selector']['trace']),3)
   with self.assertRaises(ValueError):Executor(d,b,'different').run(P)
if __name__=='__main__':unittest.main()

class BoundaryTests(unittest.TestCase):
 def test_gate_boundaries(self):
  from cookbook_v1.statistics import gate
  self.assertTrue(gate(.01,-.005,0,True,1)['accepted'])
  self.assertTrue(gate(.01,-.010,0,True,1)['repeat_safety'])
  self.assertFalse(gate(.01,-.010,0,True,2)['repeat_safety'])
  self.assertFalse(gate(0,-.007,0,True,1)['repeat_safety'])
  self.assertEqual(gate(-.01,-.02,3,True,1)['reasons'],['gain','safety','exposure'])
 def test_all96_routing(self):
  from unittest.mock import patch
  from cookbook_v1.coordinates import route
  from repair_scheduler_policy import Policy
  rows=[dict(qid='conv-1-1',question='where',category=1,trajectory={'layer_metrics':{'failure_layer':'extraction_gap'}})]
  diag=dict(missing_keywords=['one','two','three','four','five','six'],triggered=True,qid_keyword_origins={'conv-1-1':['one']})
  with patch('cookbook_v1.coordinates.t0_targets',return_value=(rows,diag)),patch('cookbook_v1.coordinates.build_session_catalog',return_value=[]),patch('cookbook_v1.coordinates.rank_sessions_by_overlap',return_value=['conv-1::s1']):
   for t,l,e,i,a,k in itertools.product(range(3),*[range(2)]*5):
    p=dict(T=t,L=l,E=e,I=i,A=a,K=k)
    result=route(p,rows,[],[('conv-1::s1','date',[{'text':'one'}])],lambda r,c:{'selected_session_ids':['conv-1::s1'],'assignment_type':'llm','decisions':[{'confidence':.9},{'confidence':.5}]},Policy(.5),lambda:0,150,1)
    self.assertEqual(result['selection']['selected_qids'],['conv-1-1'])
    self.assertEqual(result['selection']['tasks'][0]['session_id'],'conv-1::s1')
 def test_t2_update_restore(self):
  from dataclasses import asdict
  from repair_scheduler_policy import Policy
  p=Policy(.5);g='extraction_gap|fact|high'
  p.update(1,[dict(qid='a',group=g,success=True)])
  r=Policy(**json.loads(json.dumps(asdict(p))))
  self.assertEqual(p.score(g),r.score(g));self.assertGreater(r.score(g),.5)
  self.assertEqual(r.score('extraction_gap|fact|missing'),.5)
  with self.assertRaises(ValueError):r.update(1,[])
 def test_safety_escalation(self):
  s=Selector(P,{**D,'exposures':0,'s0_delta':0,'answer_in_memory_not_context':0})
  p=s.next();self.assertEqual(p['I'],0)
  s.observe({'accepted':False,'exposures':1,'reasons':['gain','safety']})
  self.assertEqual(s.next(),{**p,'I':1})
 def test_resume_after_backend_before_selector(self):
  class B:
   def __init__(self):self.calls=[];self.compares=0
   def execute(self,name,p):self.calls.append(name);return dict(signature=name,diagnosis=D,policy=p)
   def compare(self,*args):
    self.compares+=1
    if self.compares==1:raise RuntimeError('simulated interruption')
    return dict(accepted=False,exposures=0)
  b=B()
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(RuntimeError):Executor(d,b,'f').run(P)
   self.assertEqual(len(b.calls),2)
   Executor(d,b,'f').run(P)
   self.assertEqual(len(b.calls),4) # v0 and three unique candidates total
 def test_cap8(self):
  s=Selector(P,D);s.state['tried']=['x']*8
  self.assertIsNone(s.next())

class BackendTests(unittest.TestCase):
 def test_real_round_controller_mock_transport(self):
  from unittest.mock import patch
  from cookbook_v1.backend import Backend
  calls=[]
  rows=[{'qid':'conv-1-1','f1':0.},{'qid':'conv-2-1','f1':1.}]
  class T:
   def baseline(self,*args):return rows
   def evaluate(self,name,n,label,mem,p):calls.append(label);return rows
   def repair(self,*args):return {'new':[],'routing':{'selection':{'selected_qids':['conv-1-1'],'groups':{}}}}
   def audit(self,*args):return dict(exposures=0,gained_context=0,lost_context=0,context_changes=0)
  context=dict(retrieval_config={},answer_config={},plan_hash='x',prompt_code_hashes={},model_parameters={},qa_hash='q',freeze_hash='f')
  def quick(pairs,seed,path,draws=0):return {'mean_delta_f1':0.,'conversation_block_bootstrap_95_ci':[0.,0.],'corrected_lower':0.}
  with tempfile.TemporaryDirectory() as d,patch('cookbook_v1.backend.bootstrap',side_effect=quick),patch('cookbook_v1.backend.diagnose',return_value=D):
   b=Backend(d,T(),[],['conv-1-1'],['conv-2-1'],context,1)
   result=b.execute('test',P)
   self.assertEqual(result['memories'],[]);self.assertEqual(result['terminal_score_source'],'shared_M0_score')
   self.assertEqual(calls,['shadow','candidate'])
   again=b.execute('test',P);self.assertEqual(result,again);self.assertEqual(len(calls),2)
 def test_scoped_cross_conversation_is_dropped(self):
  result={'task':{'session_id':'conv-1::s1','targets':[{'qid':'conv-2-1'}]},'memories':[{'session_id':'conv-1::s1','content':'abc'}]}
  new,n=normalize_new({**P,'I':1},[result],[])
  self.assertEqual((new,n),([],1))

class TransportTests(unittest.TestCase):
 def test_extraction_dispatch_and_resume(self):
  from types import SimpleNamespace
  from unittest.mock import patch
  from cookbook_v1.transport import Transport
  from repair_scheduler_policy import Policy
  class API:
   started=0
   def __call__(self,*args,**kw):self.started+=1;return 'valid'
  calls=[]
  class Extractor:
   def __init__(self,llm,cfg):self.llm=llm
   def result(self,turns,sid,date,targets=None):
    self.llm([],10,0);calls.append('E1' if targets is not None else 'E0')
    return SimpleNamespace(success=True,error='',memories=[dict(content='specific value',session_id=sid,target_qids=['conv-1-1'])])
   def extract_session(self,*a):return self.result(*a)
   def extract_targeted_evidence(self,*a,targets):return self.result(*a,targets=targets)
  task={'session_id':'conv-1::s1','targets':[{'qid':'conv-1-1','question':'x'}]}
  routing={'diagnostic_qids':['conv-1-1'],'selection':{'tasks':[task],'selected_qids':['conv-1-1'],'budget_bound':0}}
  with tempfile.TemporaryDirectory() as d,patch('evolvemem.extractor.MemoryExtractor',Extractor),patch('cookbook_v1.transport.route',return_value=routing):
   t=Transport.__new__(Transport);t.out=Path(d);t.seed=1;t.cap=150;t.sessions=[('conv-1::s1','date',[])];t.s=SimpleNamespace(api=lambda *a:API(),jr=lambda p:[])
   for e in (0,1):
    p={**P,'T':1,'I':1,'E':e}
    result=t.repair('e'+str(e),1,p,[],[],Policy(.5))
    self.assertEqual(result['new'][0]['target_qids'],['conv-1-1'])
    before=len(calls);self.assertEqual(result,t.repair('e'+str(e),1,p,[],[],Policy(.5)));self.assertEqual(before,len(calls))
   self.assertEqual(calls,['E0','E1'])
 def test_no_capacity_does_not_extract(self):
  from types import SimpleNamespace
  from unittest.mock import patch
  from cookbook_v1.transport import Transport
  from repair_scheduler_policy import Policy
  routing={'selection':{'tasks':[{'session_id':'conv-1::s1','targets':[]}],'selected_qids':[]}}
  with tempfile.TemporaryDirectory() as d,patch('cookbook_v1.transport.route',return_value=routing):
   t=Transport.__new__(Transport);t.out=Path(d);t.seed=1;t.cap=0;t.sessions=[]
   t.s=SimpleNamespace(api=lambda *a: (_ for _ in ()).throw(AssertionError('must not call API')),jr=lambda p:[])
   with self.assertRaisesRegex(RuntimeError,'cap exhausted'):t.repair('cap',1,P,[],[],Policy(.5))

class LockTests(unittest.TestCase):
 def test_duplicate_executor_lock(self):
  import fcntl
  with tempfile.TemporaryDirectory() as d:
   with (Path(d)/'executor.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with self.assertRaisesRegex(RuntimeError,'another executor'):Executor(d,None,'f').run(P)
