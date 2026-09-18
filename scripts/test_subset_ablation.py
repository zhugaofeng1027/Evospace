import sys,tempfile,json
from pathlib import Path
from types import SimpleNamespace
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'scripts')]
import subset_ablation.repair as mod
from subset_ablation.runner import scope_new
from cookbook_v3.executor import save
assert scope_new([{'content':'x','target_qids':['a','b'],'repair_origin_target_qids':['a']}])[0]['target_qids']==['a']
try:scope_new([{'content':'x'}]);raise AssertionError()
except RuntimeError:pass
calls=[]
class Extractor:
 def __init__(self,*a):pass
 def extract_session(self,turns,sid,date):calls.append('summary');return SimpleNamespace(success=True,error=None,memories=[{'content':'new','session_id':sid}])
 def extract_targeted_evidence(self,turns,sid,date,targets):calls.append('targeted');return SimpleNamespace(success=True,error=None,memories=[{'content':'new','session_id':sid}])
mod.MemoryExtractor=Extractor;mod.build_session_catalog=lambda *a:[];mod.rank_sessions_by_overlap=lambda *a:['sample::s0'];mod.locate_sessions=lambda **kw: {'raw_response':'ok','selected_session_ids':['sample::s0']}
with tempfile.TemporaryDirectory() as tmp:
 for v in ['no_L','no_E','no_T']:
  c=SimpleNamespace(out=Path(tmp)/v,m0=[],sessions=[('sample::s0','',[{'text':'source'}])],repair_cap=3,variant=v)
  c.api=lambda *a:None
  rr=mod.repair(c,v,[{'qid':'q','question':'question','conversation_id':'sample'}],[])
  assert rr['new'][0]['target_qids']==['q']
  before=len(calls);assert mod.repair(c,v,[],[])==rr;assert len(calls)==before
assert calls==['targeted','summary','targeted'],calls
print('PASS scope restoration, L/E dispatch, qid metadata, completed-phase resume; zero API')

with tempfile.TemporaryDirectory() as tmp:
 c=SimpleNamespace(out=Path(tmp),m0=[],sessions=[('sample::s0','',[{'text':'source'}])],repair_cap=3,variant='no_E');c.api=lambda *a:None
 before=len(calls);rr=mod.repair(c,'no_E',[{'qid':'q1','question':'one','conversation_id':'sample'},{'qid':'q2','question':'two','conversation_id':'sample'}],[])
 assert len(calls)==before+1
 assert rr['new'][0]['target_qids']==['q1','q2']
 print('PASS shared-session extraction reused once, qid scope union preserved')
