"""Protocol tests: evidence binding, isolation and fixed-context interventions."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

P=Path(__file__).resolve().parents[1]/'scripts/repair_rule_pilot.py'
spec=importlib.util.spec_from_file_location('repair_pilot',P)
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)

class RepairProtocolTests(unittest.TestCase):
 def setUp(self):
  self.source={'session_id':'c::session_1','turns':[{'dia_id':'D1:1','text':'Alice owns two dogs.'},{'dia_id':'D1:2','text':'Bob owns one cat.'}]}
  self.item={'lossless_restatement':'Alice owns two dogs.','source_dia_ids':['D1:1'],'verbatim_spans':['two dogs'],'target_qids':['q1']}
 def test_span_must_belong_to_cited_turn(self):
  wrong={**self.item,'source_dia_ids':['D1:2']}
  accepted,errors=p.validate_entries([wrong],self.source,'q1')
  self.assertEqual(accepted,[]);self.assertIn('span_citation_mismatch',errors)
 def test_cross_query_scope_is_rejected(self):
  accepted,errors=p.validate_entries([{**self.item,'target_qids':['q1','q2']}],self.source,'q1')
  self.assertEqual(accepted,[]);self.assertIn('invalid_scope',errors)
 def test_valid_patch_has_provenance(self):
  accepted,errors=p.validate_entries([self.item],self.source,'q1')
  self.assertFalse(errors);self.assertEqual(accepted[0]['dia_ids'],['D1:1'])
 def test_budget_preserves_complete_entries(self):
  accepted,_=p.validate_entries([self.item],self.source,'q1')
  self.assertEqual(p.budget_patch(accepted,2),[])
  self.assertEqual(p.budget_patch(accepted,30),accepted)
 def test_noop_prompt_identical_patch_only_appended(self):
  r={'fixed_context':'OLD CONTEXT','answer_messages':[{'role':'user','content':'Question?\nOLD CONTEXT\nRules'}]}
  self.assertEqual(p.patched_messages(r,''),r['answer_messages'])
  self.assertEqual(p.patched_messages(r,'PATCH')[0]['content'],'Question?\nOLD CONTEXT\n\nPATCH\nRules')
  self.assertNotIn('PATCH',r['answer_messages'][0]['content'])
 def test_tampered_input_is_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);p.dump(root/'x.json',{'a':1})
   p.dump(root/'manifest.json',{'artifact_hashes':{'x.json':p.filehash(root/'x.json')}})
   p.verify_inputs(root);p.dump(root/'x.json',{'a':2})
   with self.assertRaises(ValueError):p.verify_inputs(root)
 def test_invalid_schema_never_falls_back(self):
  self.assertEqual(p.validate_entries(None,self.source,'q1'),([],['invalid_schema']))

 def test_truncated_checkpoint_resumes_without_api_retry(self):
  with tempfile.TemporaryDirectory() as d:
   api=p.API.__new__(p.API)
   api.args=SimpleNamespace(out=Path(d),model='qwen3.6-flash',seed=7)
   messages=[{'role':'user','content':'question'}]
   request={'model':'qwen3.6-flash','messages':messages,'max_completion_tokens':1024,
    'temperature':0.0,'seed':7,'extra_body':{'enable_thinking':False}}
   p.dump(Path(d)/'calls/answer_test.json',{'request_sha256':p.digest(request),
    'success':False,'finish_reason':'length','response':'{"reasoning":"unfinished'})
   # No client is installed: any retry would fail this test.
   self.assertEqual(api.call('answer_test',messages,1024),'{'+'"reasoning":"unfinished')

if __name__=='__main__':unittest.main()
