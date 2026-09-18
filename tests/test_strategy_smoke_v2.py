import sys,json,tempfile,unittest,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_strategy_smoke_qa300_v2 as s
import supervise_strategy_smoke_qa300_v2 as supervisor
from repair_scheduler_budget import plan_under_attempt_cap
class V2Tests(unittest.TestCase):
 def test_historical_38_targets_all_fit_initial_charge(self):
  d=s.ROOT/'exp/locomo/qwen3.6-flash/strategy_smoke_qa300_20260907/v_hand/round_1/repair'
  locs=s.read(d/'locations.json');cs=[{'qid':x['qid'],'question':'q','score':0.,'session_ids':x['selected_session_ids']} for x in locs]
  plan=plan_under_attempt_cap(cs,150,38,s.SEED+1,1.,attempts_per_batch=1)
  self.assertEqual(len(plan['selected_qids']),38);self.assertEqual(len(plan['tasks']),65)
 def test_resume_ignores_summary_but_detects_raw_change(self):
  old=supervisor.OUT
  try:
   with tempfile.TemporaryDirectory() as td:
    supervisor.OUT=Path(td);d=Path(td)/'v_hand/round_1_candidate_part0';d.mkdir(parents=True)
    for name in ['provider_attempts.jsonl','api_calls.jsonl','query_results.jsonl','api_cache_summary.json']:(d/name).write_text('{}')
    before=supervisor.snapshot();self.assertEqual(len(before),3)
    (d/'api_cache_summary.json').write_text('{"rewritten":true}')
    self.assertEqual(before,supervisor.snapshot())
    (d/'query_results.jsonl').write_text('{"changed":true}')
    self.assertNotEqual(before,supervisor.snapshot())
  finally:supervisor.OUT=old
 def test_task_attempt_charge_and_resume(self):
  old_api=s.api;old_ext=s.MemoryExtractor
  class FakeAPI:
   def __init__(self,d,cap):self.d=d;self.cap=cap;self.started=0
  class FakeExtractor:
   def __init__(self,llm,cfg):self.llm=llm
   def extract_targeted_evidence(self,*args,**kwargs):
    self.llm.d.mkdir(parents=True,exist_ok=True);self.llm.started=1
    (self.llm.d/'provider_attempts.jsonl').write_text(json.dumps({'event':'start','id':1})+'\n'+json.dumps({'event':'finish','id':1,'success':True})+'\n')
    return type('Result',(),{'success':True,'error':None,'memories':[]})()
  s.api=lambda d,cap,*args:FakeAPI(d,cap);s.MemoryExtractor=FakeExtractor
  try:
   with tempfile.TemporaryDirectory() as td:
    d=Path(td);s.save(d/'locations.json',[{'qid':'c-1','selected_session_ids':['s']}]);s.save(d/'locator/unused.json',{})
    new,selected=s.sg(d,[{'qid':'c-1','question':'q'}],[],[('s','date',[])],1)
    self.assertEqual(selected,{'c-1'});self.assertEqual(s.read(d/'completed.json')['extraction_attempts'],1)
    self.assertEqual(s.sg(d,[],[],[],1),(new,selected))
  finally:s.api=old_api;s.MemoryExtractor=old_ext
if __name__=='__main__':unittest.main()
