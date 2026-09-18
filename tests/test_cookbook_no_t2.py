import unittest,sys,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cookbook_v3.core import valid,triggered,RECIPES,Selector
class Tests(unittest.TestCase):
 def test_64(self):
  for vals in itertools.product((0,1),repeat=6):valid(dict(zip('TLEIAK',vals)))
 def test_reject_t2(self):
  with self.assertRaises(ValueError):valid(dict(T=2,L=0,E=0,I=0,A=0,K=0))
 def test_six_recipes(self):
  self.assertEqual(len(RECIPES),6)
  self.assertFalse(any(x[1].get('T')==2 for x in RECIPES))
 def test_budget_cannot_propose_t2(self):
  p=dict(T=1,L=1,E=1,I=1,A=1,K=1)
  d=dict(targets=2,t0_diagnostic_coverage=0,admission_label='REJECTED',admission_delta=0,exposures=0,s0_delta=0,no_answer_in_new_memory=0,answer_in_memory_not_context=0,committed=False,committed_gain=0,remaining_targets=2,budget_bound=100)
  self.assertEqual(triggered(p,d),[])
if __name__=='__main__':unittest.main()
