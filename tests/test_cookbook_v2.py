import unittest,sys,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cookbook_v2.core import evaluation_signature
from cookbook_v2.request_witness import audit
class WitnessTests(unittest.TestCase):
 def row(self):
  return {'qid':'conv-1-1','question':'q','category':5,'trajectory':{'execution':{'effective_retrieval_config':{'reflection_rounds':0}},'retrieval':{'final_retrieved':[]},'reasoning':[{'stage':'answer_generation','messages':[{'role':'user','content':'fixed'}],'context':'ctx','retrieved_count':0,'model':'m','base_url':'u'}]}}
 def test_identical(self):
  self.assertTrue(audit([self.row()],[self.row()],{'conv-1-1'},True)['passed'])
 def test_unknown_parameters(self):
  self.assertFalse(audit([self.row()],[self.row()],{'conv-1-1'},False)['passed'])
 def test_prompt_changed(self):
  r=self.row();r['trajectory']['reasoning'][0]['messages'][0]['content']='changed'
  self.assertFalse(audit([self.row()],[r],{'conv-1-1'},True)['passed'])
 def test_conditional_retry_not_intervention(self):
  r=self.row();r['trajectory']['reasoning'].append({'stage':'cat5_freeform_retry','messages':[]})
  self.assertTrue(audit([self.row()],[r],{'conv-1-1'},True)['passed'])
 def test_missing_trace_fails(self):
  r=self.row();r['trajectory']['reasoning']=[]
  self.assertFalse(audit([self.row()],[r],{'conv-1-1'},True)['passed'])
 def test_new_branch_fails(self):
  r=self.row();r['trajectory']['reasoning'].append({'stage':'new_branch','messages':[]})
  self.assertFalse(audit([self.row()],[r],{'conv-1-1'},True)['passed'])
 def test_scope_identity(self):
  c=dict(retrieval_config={},answer_config={},plan_hash='p',prompt_code_hashes={},model_parameters={},qa_hash='q')
  p={'I':0};m=[{'content':'a'}]
  self.assertEqual(evaluation_signature(m,p,c),evaluation_signature(m,{'I':1},c))
  m[0]['target_qids']=['q'];self.assertNotEqual(evaluation_signature(m,p,c),evaluation_signature(m,{'I':1},c))
if __name__=='__main__':unittest.main()

class FullChunkTest(unittest.TestCase):
 def test_1986_not_truncated_to_300(self):
  import tempfile
  from types import SimpleNamespace
  from cookbook_v2.transport import Transport
  from frozen_intent_plan import FrozenIntentEngine
  sizes=[]
  with tempfile.TemporaryDirectory() as d:
   t=Transport.__new__(Transport);t.out=Path(d);t.seed=1;t.qa=[{'qid':str(i)} for i in range(1986)];t.configs={};t.embed=None
   old=FrozenIntentEngine.plans
   FrozenIntentEngine.plans={str(i):{'bypass':True} for i in range(1986)}
   def ev(**kw):
    sizes.append(len(kw['qa_items']));return [{'qid':q['qid'],'trajectory':{'reasoning':[],'retrieval':{'steps':[]}}} for q in kw['qa_items']]
   t.s=SimpleNamespace(status=lambda **kw:None,jr=lambda p:[],m=SimpleNamespace(evaluate=ev,write_jsonl=lambda p,rows:p.write_text('')))
   try:r=t.evaluate('test',1,'shadow',[],{'I':1})
   finally:FrozenIntentEngine.plans=old
   self.assertEqual(len(r),1986);self.assertEqual(sizes,[150]*13+[36])
