import sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_qa300_selection as run
from qa300_selection_rules import t0_targets,select_move,ACTIONS
from repair_strategy_config import RepairStrategy
class Tests(unittest.TestCase):
 def test_t0_provenance_not_all_failures(self):
  rows=[{'qid':'c-1','f1':0,'reference':'violet crimson orange indigo yellow scarlet purple'},{'qid':'c-2','f1':0,'reference':'known'}]
  selected,d=t0_targets(rows,[{'content':'known'}]);self.assertEqual([r['qid'] for r in selected],['c-1']);self.assertTrue(d['triggered'])
  self.assertEqual(t0_targets(rows[:1],[{'content':rows[0]['reference']}])[0],[])
 def test_meta_requires_all_gates(self):
  self.assertTrue(select_move(.01,'PASS',True))
  for args in [(0,'PASS',True),(.01,'FAIL',True),(.01,'REPEAT_ONCE',True),(.01,'PASS',False)]:self.assertFalse(select_move(*args))
 def test_controls_keep_v0_origin(self):
  self.assertEqual(ACTIONS['control_A'],RepairStrategy(A=1));self.assertEqual(ACTIONS['control_K'],RepairStrategy(K=1));self.assertEqual(ACTIONS['bundle_LEI'].T,0)
 def exercise(self,gain,policy):
  calls=[]
  def evaluate(name,n,label,*args):calls.append((n,label));return [{'qid':'c-1','f1':1 if label=='candidate' else 0,'reference':'value'}]
  def native(d,*args):run.s.save(d/'new_memories.json',[{'content':str(d)}]);return [{'content':str(d)}]
  def pair(*args):return {'n':1,'mean_delta_f1':gain,'conversation_block_bootstrap_95_ci':[gain-.001,gain+.001]}
  with tempfile.TemporaryDirectory() as td,patch.object(run,'OUT',Path(td)),patch.object(run.s,'evaluate',evaluate),patch.object(run.s,'native',native),patch.object(run.s,'paired',pair),patch.object(run.s.m,'retrieval_context_audit',return_value={'ordered_context_changes':0}),patch.object(run.s.m,'answer_context_transitions',return_value={'false->true':1}),patch.object(run.s,'scoped_exposure_audit',return_value={'non_target_scoped_memory_exposures':0}):
   result=run.run_strategy('mock',policy,[],[{'qid':'c-1','f1':0}],[],{},None,[],{'c-1'},set(),{'c-1'})
   count=len(calls);again=run.run_strategy('mock',policy,[],[],[],{},None,[],set(),set(),set());self.assertEqual(count,len(calls));self.assertEqual(result,again)
   return result,calls
 def test_rejection_true_terminal_resume(self):
  r,c=self.exercise(-.02,RepairStrategy(A=1));self.assertFalse(r['last_candidate_is_terminal']);self.assertIn((0,'terminal'),c);self.assertEqual(r['memory_count'],0)
 def test_k_stops_at_three(self):
  r,c=self.exercise(.02,RepairStrategy(A=1,K=1));self.assertEqual(r['rounds'],3);self.assertEqual(len(c),6);self.assertTrue(r['last_candidate_is_terminal'])
if __name__=='__main__':unittest.main()
