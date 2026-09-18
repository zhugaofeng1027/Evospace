import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import simulate_repair_strategy_v2 as s

class V2Tests(unittest.TestCase):
    def test_bundle_crosses_barrier_noiseless(self):
        for land in ['interaction_ELI','interaction_ELT']:
            self.assertAlmostEqual(s.search(land,0,'coordinate','bonferroni12',1)['true_gain'],.006)
            r=s.search(land,0,'bundle','bonferroni12',1)
            self.assertAlmostEqual(r['true_gain'],.057)
            self.assertTrue(r['H3_two_accepted_moves'])

    def test_null_noiseless(self):
        for algo in ['coordinate','bundle']:
            r=s.search('null',0,algo,'bonferroni12',1)
            self.assertFalse(r['any_false_accept']);self.assertEqual(r['final_strategy'],s.V0)

    def test_budget_and_moves(self):
        for algo in ['coordinate','bundle']:
            for seed in range(40):
                r=s.search('interaction_ELI',.001,algo,'nominal',seed)
                self.assertLessEqual(r['candidate_count'],12)
                self.assertEqual(len({t['id'] for t in r['trace']}),r['candidate_count'])
                for t in r['trace']:
                    changed={k for k in s.KEYS if t['candidate'][k]!=t['parent'][k]}
                    self.assertEqual(changed,set(t['move']))
                    self.assertLessEqual(len(changed),3 if algo=='bundle' else 1)

    def test_reproducible(self):
        self.assertEqual(s.search('proxy_additive',.001,'bundle','nominal',3),s.search('proxy_additive',.001,'bundle','nominal',3))

    def test_T_alternatives(self):
        ns=list(s.neighbors(s.V0,('E','L','T')))
        self.assertEqual(len(ns),2);self.assertEqual({n['T'] for n in ns},{1,2})

    def test_gate_acceptance(self):
        for seed in range(30):
            r=s.search('null',.002,'bundle','bonferroni12',seed)
            for t in r['trace']:
                if t['accepted']:self.assertTrue(t['passed']);self.assertGreater(t['ci_lower'],0)

if __name__=='__main__':unittest.main()
