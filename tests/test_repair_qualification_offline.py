import importlib.util
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[1]
def load(name):
 spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py')
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
q=load('qualify_repair_rules_offline');g=load('build_p1_controlled_witnesses')
class OfflineQualificationTests(unittest.TestCase):
 def test_combined_evidence_references(self):
  self.assertEqual(q.evidence_ids(['D1:2, D3 : 4','D1:2']),['D1:2','D3:4'])
 def test_coverage_is_conversation_scoped(self):
  self.assertEqual(q.source_coverage(['D1:2'],['other::session_1'],'this'),'no_annotated_sessions')
 def test_missing_annotation_is_not_zero_coverage(self):
  self.assertEqual(q.source_coverage([],[],'this'),'no_annotated_evidence')
 def test_partial_coverage(self):
  self.assertEqual(q.source_coverage(['D1:2','D3:4'],['c::session_1'],'c'),'some_annotated_sessions')
 def test_gate_ignores_query_identity(self):
  self.assertTrue(g.fixed_gate({'recipient':'Dave'},{'recipient':'Dave','qid':'new','gold':'ignored'}))
  self.assertFalse(g.fixed_gate({'recipient':'Dave'},{'recipient':'Calvin','qid':'same'}))
 def test_gate_does_not_extend_snapshot(self):
  self.assertFalse(g.fixed_gate({'as_of':'2023-03-27'},{'as_of':'2023-11-22'}))
if __name__=='__main__':unittest.main()
