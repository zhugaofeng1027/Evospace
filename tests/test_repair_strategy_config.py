import sys,unittest,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from repair_strategy_config import *

class ConfigTests(unittest.TestCase):
    def test_space(self):
        ids={RepairStrategy(*v).strategy_id for v in itertools.product(range(3),*([range(2)]*5))}
        self.assertEqual(len(ids),96)
        with self.assertRaises(ValueError):RepairStrategy(T=True)
        with self.assertRaises(ValueError):RepairStrategy(E=2)

    def test_host_boundaries(self):
        self.assertEqual(host_admission(.003,0)['label'],'SOFT_ADOPT')
        self.assertEqual(host_admission(.0031,0)['label'],'PROMOTED')
        self.assertFalse(host_admission(0,0)['committed'])
        self.assertFalse(host_admission(-.001,0)['committed'])

    def test_outer_safety(self):
        x=dict(corrected_ci_low=.001,s0_ci_low=-.005,scoped=True,unauthorized_exposures=0)
        self.assertTrue(outer_gate(**x))
        self.assertFalse(outer_gate(**{**x,'unauthorized_exposures':1}))
        self.assertFalse(outer_gate(**{**x,'s0_ci_low':-.0051}))
        self.assertFalse(outer_gate(**{**x,'corrected_ci_low':0}))

    def test_terminal(self):
        self.assertTrue(needs_terminal_pass('candidate','old'))
        self.assertFalse(needs_terminal_pass('candidate','candidate'))

    def test_scoped_binding(self):
        self.assertIsNone(bind_scoped_memory({'content':'fact'},['conv-41-4'],'conv-26::session_1'))
        self.assertEqual(bind_scoped_memory({'content':'fact'},['conv-26-4','conv-41-4'],'conv-26::session_1')['target_qids'],['conv-26-4'])

    def test_stop(self):
        s=RepairStrategy(K=1)
        self.assertTrue(should_continue(s,True,.01,.001,.02,1))
        self.assertFalse(should_continue(s,False,.02,.001,.03,1))
        self.assertFalse(should_continue(s,True,.02,.001,.03,3))
        self.assertFalse(should_continue(s,True,.02,-.001,.03,1))

    def test_inner_not_outer(self):
        x=dict(additions=1,net_ci_low=.001,gained_context=1,lost_context=0,scoped=False,unauthorized_exposures=4,non_target_context_changes=2,non_target_ci_high=.001)
        self.assertTrue(paired_admission(**x))
        self.assertFalse(paired_admission(**{**x,'scoped':True}))
        self.assertFalse(paired_admission(**{**x,'gained_context':0}))

if __name__=='__main__':unittest.main()
