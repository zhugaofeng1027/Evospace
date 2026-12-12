import importlib.util
import sys
import unittest
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'scripts/repair/repair_scheduler_policy.py'
s=importlib.util.spec_from_file_location('repair_scheduler_policy',p);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)

class SchedulerTests(unittest.TestCase):
 def test_exact_small_population_inclusion_differs_from_slot(self):
  c=[{'qid':'a','score':1.},{'qid':'b','score':0.},{'qid':'c','score':0.}]
  p=m.probabilities(c);self.assertAlmostEqual(sum(p.values()),1)
  inclusion={q:p[q] for q in p}
  for first in p:
   second=m.probabilities([x for x in c if x['qid']!=first])
   for q in second:inclusion[q]+=p[first]*second[q]
  self.assertAlmostEqual(sum(inclusion.values()),2)
  self.assertNotAlmostEqual(inclusion['a'],p['a'])
 def test_support_and_uniform_ties(self):
  p=m.probabilities([{'qid':str(i),'score':1} for i in range(3)])
  self.assertTrue(all(abs(v-1/3)<1e-12 for v in p.values()))
 def test_no_replacement_reproducibility(self):
  c=[{'qid':str(i),'score':i} for i in range(10)];a=m.select(c,5,42)
  self.assertEqual(a,m.select(list(reversed(c)),5,42));self.assertEqual(len({x['selected_qid'] for x in a}),5)
 def test_decay_leaves_prior_fixed_and_missing_unobserved(self):
  p=m.Policy(.4,counts={'g':[2,1]});p.update(1,[{'qid':'a','group':'g','success':None}]);self.assertEqual(p.counts['g'],[1.4,.7]);self.assertAlmostEqual(p.score('g'),3.4/7.1)
 def test_frozen_state_and_duplicate_round(self):
  p=m.Policy(.4,frozen=True,counts={'g':[2,1]});p.update(1,[{'qid':'a','group':'g','success':True}]);self.assertEqual(p.counts['g'],[2,1])
  with self.assertRaises(ValueError):p.update(1,[])
 def test_invalid_batch_does_not_mutate(self):
  p=m.Policy(.4);bad=[{'qid':'a','group':'g','success':True}]*2
  with self.assertRaises(ValueError):p.update(1,bad)
  self.assertEqual(p.counts,{});self.assertEqual(p.last_round,0)
 def test_margin_fallback_and_invalid(self):
  for a,b in [(2,1),(.1,.8),(float('nan'),.2)]:self.assertIsNone(m.locator_margin({'assignment_type':'llm','decisions':[{'confidence':a},{'confidence':b}]}))
  self.assertIsNone(m.locator_margin({'assignment_type':'lexical_fallback'}))
 def test_group_gold_identity_not_inputs(self):
  self.assertEqual(m.group('answer_gap',4,.2,.2),'answer_gap|fact|low')
  with self.assertRaises(ValueError):m.group('answer_gap',5,.2,.2)
if __name__=='__main__':unittest.main()
