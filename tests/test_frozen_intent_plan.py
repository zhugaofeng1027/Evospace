import sys,threading,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from live_runtime.intent import FrozenIntentEngine,binding,digest
class Tests(unittest.TestCase):
 def make(self):
  e=object.__new__(FrozenIntentEngine);e._plan_thread=threading.local();e._plan_thread.qid='q1';e.plan_seed=42;e.plan_config={'intent_max_subqs':2};e.plans={'q1':{'binding':binding('q1','question',2,42,e.plan_config),'queries':['question','detail'],'queries_hash':digest(['question','detail'])}};return e
 def test_no_provider_call(self):
  e=self.make();e.llm_call=lambda *a: self.fail('planner replay called provider')
  self.assertEqual(e._plan_intent_queries('question',2),['question','detail'])
 def test_missing_qid(self):
  e=self.make();e._plan_thread.qid='q2'
  with self.assertRaises(RuntimeError):e._plan_intent_queries('question',2)
 def test_config_seed_question_drift(self):
  for attr,value in [('plan_seed',43),('plan_config',{})]:
   e=self.make();setattr(e,attr,value)
   with self.assertRaises(RuntimeError):e._plan_intent_queries('question',2)
  with self.assertRaises(RuntimeError):self.make()._plan_intent_queries('other',2)
 def test_tampering(self):
  e=self.make();e.plans['q1']['queries'].append('tamper')
  with self.assertRaises(RuntimeError):e._plan_intent_queries('question',2)
 def test_caller_cannot_mutate(self):
  e=self.make();e._plan_intent_queries('question',2).append('caller')
  self.assertEqual(len(e._plan_intent_queries('question',2)),2)
if __name__=='__main__':unittest.main()
