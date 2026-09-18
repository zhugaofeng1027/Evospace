import sys,tempfile,json,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_strategy_smoke_qa300 as s
class SmokeTests(unittest.TestCase):
 def test_native_dual_path(self):
  class Fake:
   started=0
   def __call__(self,*a):
    self.started+=1
    return json.dumps([{'lossless_restatement':'Alice bought a violet bicycle yesterday morning.','keywords':['violet'],'persons':['Alice']}])
  old=s.api;s.api=lambda *a:Fake()
  try:
   with tempfile.TemporaryDirectory() as td:
    rows=[{'f1':0,'reference':'violet crimson orange purple indigo yellow scarlet'}]
    sessions=[('conv-26::session_1','2023-01-01',[{'speaker':'Alice','text':'I bought a violet bicycle yesterday morning.'}])]
    p=Path(td);a=s.native(p,rows,[],sessions)
    self.assertEqual(len(a),1);self.assertEqual(s.read(p/'fixture.json')['status'],'PASS')
    self.assertEqual(s.native(p,rows,[],sessions),a)
  finally:s.api=old
 def test_bootstrap_empty_and_complete(self):
  with tempfile.TemporaryDirectory() as td:
   a=[{'qid':'conv-26-0','f1':0}];b=[{'qid':'conv-26-0','f1':1}]
   r=s.paired(a,b,{'conv-26-0'},1,Path(td)/'p.json');self.assertEqual(r['conversation_block_bootstrap_95_ci'],[1,1])
   self.assertIsNone(s.paired(a,b,set(),1,Path(td)/'e.json')['mean_delta_f1'])
 def test_full_pass_checkpoint(self):
  old=s.OUT;old_eval=s.m.evaluate
  calls=[]
  def fake(**kw):calls.append(kw['label']);return [{'qid':str(x),'f1':0} for x in kw['qa_items']]
  try:
   with tempfile.TemporaryDirectory() as td:
    s.OUT=Path(td);s.m.evaluate=fake
    a=s.evaluate('v0',1,'shadow',[],list(range(300)),{},None,False)
    b=s.evaluate('v0',1,'shadow',[],list(range(300)),{},None,False)
    self.assertEqual(len(a),300);self.assertEqual(len(b),300);self.assertEqual(len(calls),2)
  finally:s.OUT=old;s.m.evaluate=old_eval
if __name__=='__main__':unittest.main()
