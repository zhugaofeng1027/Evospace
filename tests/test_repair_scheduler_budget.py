import sys,unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from scripts.repair.repair_scheduler_budget import pack,plan,plan_under_attempt_cap,AttemptLedger

def c(q,ss,score=1):return {'qid':q,'question':'Question '+q,'session_ids':ss,'score':score}
class BudgetTests(unittest.TestCase):
 def test_provider_cap_includes_locator_and_nested_retries(self):
  r=plan_under_attempt_cap([c('a',['s','t'])],20,2,1)
  self.assertEqual(r['reserved_extraction_attempts'],18)
  self.assertEqual(r['remaining_unallocated_attempts'],0)
  self.assertEqual(plan_under_attempt_cap([c('a',['s','t'])],19,2,1)['selected_qids'],[])
  with self.assertRaises(ValueError):plan_under_attempt_cap([],1,2,1)
 def test_packing_sort_boundary(self):
  cs=[c(str(i),['s']) for i in range(9)];ts=pack(list(reversed(cs)))
  self.assertEqual([len(t['targets']) for t in ts],[8,1]);self.assertEqual(ts,pack(cs))
 def test_zero_increment_candidates_at_full_cap(self):
  p=plan([c('a',['s']),c('b',['s'])],1,1)
  self.assertEqual(len(p['selected_qids']),2);self.assertEqual(p['trace'][1]['batch_count_before'],p['trace'][1]['batch_count_after'])
 def test_two_sessions_cannot_partially_select(self):
  self.assertEqual(plan([c('a',['s','t'])],1,1)['selected_qids'],[])
 def test_cap_and_probabilities_every_slot(self):
  p=plan([c(str(i),['s'+str(i%4),'t'+str(i%3)],i%2) for i in range(30)],4,42)
  self.assertLessEqual(len(p['tasks']),4)
  for t in p['trace']:
   self.assertAlmostEqual(sum(t['conditional_probabilities'].values()),1)
   self.assertEqual(set(t['conditional_probabilities']),set(t['feasible_qids']))
   self.assertTrue(all(t['candidate_total_batch_costs'][q]<=4 for q in t['feasible_qids']))
 def test_duplicate_assignments_rejected(self):
  with self.assertRaises(ValueError):plan([c('a',['s','s'])],1,1)
 def test_reservations_atomic_and_spent_not_refunded(self):
  l=AttemptLedger({'repair':2});l.reserve('x','repair',2);a=l.start_attempt('x');l.finish_attempt(a,'lost_response');l.close('x')
  self.assertEqual(l.snapshot()['buckets']['repair']['remaining_unreserved'],1)
  self.assertEqual(l.snapshot()['unknown_token_attempts'],1)
  with self.assertRaises(RuntimeError):l.reserve('y','repair',2)
 def test_concurrent_cap(self):
  l=AttemptLedger({'repair':3});l.reserve('x','repair',3)
  def start(_):
   try:return l.start_attempt('x')
   except RuntimeError:return None
  with ThreadPoolExecutor(max_workers=8) as p:r=list(p.map(start,range(10)))
  self.assertEqual(sum(x is not None for x in r),3)
 def test_inflight_and_duplicate_finish(self):
  l=AttemptLedger({'eval':1});l.reserve('x','eval',1);a=l.start_attempt('x')
  with self.assertRaises(ValueError):l.close('x')
  l.finish_attempt(a,'success',10,2)
  with self.assertRaises(ValueError):l.finish_attempt(a,'success',10,2)
  l.close('x');self.assertEqual(l.snapshot()['known_prompt_tokens'],10)
if __name__=='__main__':unittest.main()
