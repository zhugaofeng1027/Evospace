import importlib.util
import random
import unittest
from pathlib import Path

p=Path(__file__).resolve().parents[1]/'scripts/simulate_repair_strategy_step0.py'
spec=importlib.util.spec_from_file_location('sim',p);s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)

class SimulationTests(unittest.TestCase):
    def test_space(self):
        states=[dict(zip(s.KEYS,x)) for x in s.itertools.product(*(range(len(s.OPTIONS[k])) for k in s.KEYS))]
        self.assertEqual(len({s.sid(x) for x in states}),96)
        self.assertEqual(s.sid(s.HAND),s.sid(dict(reversed(list(s.HAND.items())))))

    def test_null_noiseless(self):
        r=s.search('all_null',0,1,random.Random(1))
        self.assertEqual(r['final_strategy'],s.V0)
        self.assertEqual(r['candidate_evaluations'],7)

    def test_unmeasured_components_not_forced(self):
        r=s.search('literal_proxy_unknown_zero',0,1,random.Random(1))
        self.assertEqual(r['final_strategy'],{'T':0,'L':1,'E':0,'I':1,'A':0,'K':1})
        self.assertAlmostEqual(r['true_gain'],.037)

    def test_interaction_barrier(self):
        r=s.search('interaction_barrier',0,1,random.Random(1))
        self.assertAlmostEqual(s.effect(s.HAND,'interaction_barrier'),.057)
        self.assertAlmostEqual(r['true_gain'],.006)

    def test_cap_and_single_coordinate(self):
        for seed in range(30):
            r=s.search('distributed_bundle_unknown_A_zero',.005,1,random.Random(seed))
            self.assertLessEqual(len(r['trace']),12)
            self.assertEqual(len({x['candidate_id'] for x in r['trace']}),len(r['trace']))
            for t in r['trace']:
                self.assertEqual(sum(t['candidate'][k]!=t['parent'][k] for k in s.KEYS),1)

    def test_determinism(self):
        self.assertEqual(s.search('all_null',.01,2,random.Random(19)),s.search('all_null',.01,2,random.Random(19)))

    def test_noise_scaling(self):
        a=s.search('all_null',.01,1,random.Random(19))['trace'][0]
        b=s.search('all_null',.01,2,random.Random(19))['trace'][0]
        wa=a['normal_proxy_ci'][1]-a['normal_proxy_ci'][0]
        wb=b['normal_proxy_ci'][1]-b['normal_proxy_ci'][0]
        self.assertAlmostEqual(wa/wb,2**.5)

if __name__=='__main__':unittest.main()
