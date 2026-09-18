import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from strategy_cookbook_offline import matches
class Tests(unittest.TestCase):
 def d(self):return dict(targets=0,target_coverage=None,t0_diagnostic_coverage=None,admission_label='REJECTED',admission_delta=-1.,sigma_pass=.007,exposures=0,s0_delta=0.,no_answer_in_new_memory=0,answer_in_memory_not_context=0,committed=False,committed_gain=0.,remaining_targets=0,budget_bound=None)
 def p(self):return dict(T=0,A=0,I=0,E=0,L=0,K=0)
 def test_zero_target_not_extraction_trigger(self):self.assertEqual(matches(self.p(),self.d()),[])
 def test_coverage_definitions_differ(self):
  d=self.d();d.update(targets=39,target_coverage=1.,t0_diagnostic_coverage=7/39)
  self.assertEqual(matches(self.p(),d),[]);self.assertEqual(matches(self.p(),d,'t0_diagnostic_coverage')[0][0],'targets_starved')
 def test_skip_already_enabled(self):
  p=self.p();p.update(A=1,I=1,E=1,L=1);d=self.d();d.update(targets=10,exposures=5,no_answer_in_new_memory=10,answer_in_memory_not_context=10,admission_delta=0.)
  self.assertEqual(matches(p,d),[])
 def test_localization_needs_answer_in_memory_and_E(self):
  p=self.p();d=self.d();d.update(targets=10,answer_in_memory_not_context=3);self.assertEqual(matches(p,d),[]);p['E']=1;self.assertEqual(matches(p,d)[0][0],'localization_gap')
if __name__=='__main__':unittest.main()
