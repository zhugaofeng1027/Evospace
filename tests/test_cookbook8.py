"""Offline contract tests: budgets, recovery, score semantics and isolation."""
import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cookbook8.search import Search,Backend,V0,valid,queue,propose
from cookbook8.transport import validate_events

def diagnosis():return dict(targets=40,t0_diagnostic_coverage=.1,admission_label='OUTER_PENDING',admission_delta=0.,exposures=1,s0_delta=0.,no_answer_in_new_memory=40,answer_in_memory_not_context=20,committed=True,committed_gain=.1,remaining_targets=30)
class Fake:
 def __init__(self):self.calls=[]
 def execute(self,name,p):self.calls.append(name);return dict(run_id=name,policy=p,diagnosis=diagnosis())
 def compare(self,name,a,b,confirmation=False):return dict(accepted=False,exposures=0)
class Tests(unittest.TestCase):
 def test_space(self):
  import itertools
  for values in itertools.product((0,1),repeat=4):valid({**V0,**dict(zip('TLEI',values))})
  for key,value in [('T',2),('A',0),('K',1)]:
   with self.assertRaises(ValueError):valid({**V0,key:value})
 def test_recipe_does_not_search_AK(self):
  q=queue(V0,diagnosis());self.assertEqual([next(iter(r['proposal'])) for r in q],['T','I','E','L'])
  p,n=propose(V0,q);self.assertEqual(p,dict(T=1,I=1,E=1,L=0,A=1,K=0));self.assertEqual(n,3)
  p,n=propose(V0,q,p,n);self.assertEqual(p['L'],1)
 def test_no_confirmation_and_resume(self):
  with tempfile.TemporaryDirectory() as tmp:
   f=Fake();result=Search(tmp,f).run();self.assertEqual(len(f.calls),3)
   self.assertNotIn('confirmation',result);before=list(f.calls);Search(tmp,f).run();self.assertEqual(f.calls,before)
 def test_seven_candidate_cap(self):
  # Seven distinct policies supplied to exercise cap independently of recipes.
  counter=iter(range(1,16))
  def nextp(*a,**kw):
   i=next(counter);return {**V0,**{k:(i>>j)&1 for j,k in enumerate('TLEI')}},i
  with tempfile.TemporaryDirectory() as tmp,patch('cookbook8.search.propose',nextp):
   f=Fake();Search(tmp,f).run();self.assertEqual(len(f.calls),8)
 def test_durable_pass_cap(self):
  class T:
   def evaluate(self,*args):return [dict(qid='q',f1=0)]
  with tempfile.TemporaryDirectory() as tmp:
   b=object.__new__(Backend);b.out=Path(tmp);b.t=T();b.context={};b.allq={'q'}
   for i in range(8):b.evaluate(str(i),[],V0)
   b.evaluate('0',[],V0)
   with self.assertRaises(RuntimeError):b.evaluate('8',[],V0)
   with self.assertRaises(ValueError):b.evaluate('0',[{}],V0)
 def test_incomplete_reserves_same_slot(self):
  class T:
   fail=True
   def evaluate(self,*a):
    if self.fail:raise RuntimeError('incomplete')
    return [dict(qid='q',f1=1)]
  with tempfile.TemporaryDirectory() as tmp:
   b=object.__new__(Backend);b.out=Path(tmp);b.t=T();b.context={};b.allq={'q'}
   with self.assertRaises(RuntimeError):b.evaluate('v0',[],V0)
   b.t.fail=False;b.evaluate('v0',[],V0)
   self.assertEqual(len(json.loads((Path(tmp)/'pass_ledger.json').read_text())),1)
 def test_transport_fail_closed(self):
  with self.assertRaises(RuntimeError):validate_events([dict(event='start',id=1)])
  with self.assertRaises(RuntimeError):validate_events([dict(event='start',id=1),dict(event='finish',id=1,success=False,error='quota')])
  validate_events([dict(event='start',id=1),dict(event='finish',id=1,success=True)])
 def test_benchmark_pair_blocks(self):
  from cookbook_v3.statistics import bootstrap as loc
  from cookbook_membench.statistics import bootstrap as mem
  with tempfile.TemporaryDirectory() as tmp:
   self.assertEqual(len(loc([{'conv-1-1':1,'conv-1-2':0}],1,Path(tmp)/'l',draws=10)['blocks']),1)
   self.assertEqual(len(mem([{'sample-a':1,'sample-b':0}],1,Path(tmp)/'m',draws=10)['blocks']),2)

class RealEvaluatorMockTests(unittest.TestCase):
 def test_real_evaluator_both_benchmarks_no_provider(self):
  from types import SimpleNamespace
  from dataclasses import asdict
  import run_frozen_memory_mechanism_ablation as m
  from cookbook8.transport import evaluate
  from frozen_intent_plan import FrozenIntentEngine,binding,digest as plan_digest
  from evolvemem.multi_retriever import RetrievalConfig
  from evolvemem.api_cache import _prepare_explicit_cache_messages
  class FakeClient:
   def __init__(self,cfg,path,cap):self.cfg=cfg;self.path=Path(path);self.started=0;self.path.parent.mkdir(parents=True,exist_ok=True)
   def __call__(self,messages,max_tokens=4096,temperature=.1):
    self.started+=1
    request=dict(messages=_prepare_explicit_cache_messages(messages)[0],model='qwen3.6-flash',temperature=0.,seed=123,max_completion_tokens=max_tokens,extra_body={'enable_thinking':False})
    with self.path.open('a') as f:
     f.write(json.dumps(dict(event='start',id=self.started,request=request))+'\n')
     f.write(json.dumps(dict(event='finish',id=self.started,success=True,response={'usage':{'prompt_tokens':100,'completion_tokens':1,'prompt_tokens_details':{'cached_tokens':50}}}))+'\n')
    return self.cfg['fake_answer']
  for benchmark in ['locomo','membench']:
   with self.subTest(benchmark=benchmark),tempfile.TemporaryDirectory() as tmp:
    qid='conv-1-1' if benchmark=='locomo' else 'First/simple/1';sample='conv-1' if benchmark=='locomo' else 'sample_one'
    q=dict(question='Where is home?',answer='Sweden',category=4 if benchmark=='locomo' else 0,_sample_id=sample,meta=dict(qid=qid,qtype='simple',extras={'choices':{'A':'Sweden','B':'France'},'ground_truth':'A'}))
    cfg=asdict(RetrievalConfig(semantic_top_k=1,keyword_top_k=0,structured_top_k=0,enable_intent_planning=True,enable_answer_verification=False))
    plans={qid:dict(binding=binding(qid,q['question'],cfg['intent_max_subqs'],123,cfg),queries=[q['question']],queries_hash=plan_digest([q['question']]))}
    def jr(p):return [json.loads(l) for l in Path(p).read_text().splitlines()] if Path(p).exists() else []
    mm=SimpleNamespace(qid_of=m.qid_of,shared=m.shared,key_config=lambda *a,**kw:dict(base_url='mock',fake_answer='A' if benchmark=='membench' else 'Sweden'))
    import numpy as np
    class Embed:
     def encode(self,x,**kw):return np.ones(3)/np.sqrt(3) if isinstance(x,str) else np.ones((len(x),3))/np.sqrt(3)
    from cookbook_membench.api import STOP
    STOP.clear()
    t=SimpleNamespace(out=Path(tmp),qa=[q],s=SimpleNamespace(m=mm,jr=jr),seed=123,embed=Embed(),configs={qid:cfg})
    memory=[dict(content='Home is Sweden',session_id=sample+'::s',dia_ids=['1'])]
    with patch('cookbook8.transport.Client',FakeClient),patch.object(FrozenIntentEngine,'plans',plans),patch.object(FrozenIntentEngine,'plan_seed',123),patch.object(FrozenIntentEngine,'plan_config',cfg):
     rows=evaluate(t,benchmark,'v0',0,'qa',memory,V0)
     self.assertEqual(len(rows),1);self.assertEqual(rows[0]['f1'],1.)
     self.assertTrue(rows[0]['cookbook_v2_request_parameters_verified'])
     # Completed same-slot restore does not issue another provider call.
     with patch('cookbook8.transport.Client',side_effect=AssertionError('unexpected repeat')):
      self.assertEqual(evaluate(t,benchmark,'v0',0,'qa',memory,V0),rows)
     empty=evaluate(t,benchmark,'empty',0,'qa',[],V0) if benchmark=='locomo' else None
     if empty:self.assertTrue(empty[0]['trajectory']['reasoning'][0]['skipped'])

if __name__=='__main__':unittest.main()
