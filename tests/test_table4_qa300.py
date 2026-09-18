import sys,json,tempfile,unittest,copy
from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from table4_qa300.components import source_payload,parse_probes,randomized_targets,fixed_targets,bind_new

class Contracts(unittest.TestCase):
 def setUp(self):
  self.session=('conv-1::s','date',[{'dia_id':'D1','text':'Alice lives in Sweden.','speaker':'A','gold':'LEAK'}])
  self.qa=[{'question':'Where does Alice live?','answer':'Sweden','category':4,'_sample_id':'conv-1','meta':{'qid':'conv-1-1','extras':{'evidence':['SECRET']}}}]
 def test_source_payload_excludes_eval_channels(self):
  payload=source_payload(self.session,[{'session_id':'conv-1::s','content':'Alice lives in Sweden.','ground_truth':'LEAK2'},{'session_id':'conv-2::s','content':'FOREIGN'}]);text=json.dumps(payload)
  for value in ['LEAK','LEAK2','FOREIGN','SECRET']:self.assertNotIn(value,text)
  self.assertEqual(set(payload),{'session_id','date','turns','existing_memories','probe_count'})
 def test_probe_source_validation(self):
  record={'question':'Where does Alice live?','answer':'Sweden','quote':'Alice lives in Sweden.','dia_ids':['D1']}
  self.assertEqual(len(parse_probes(json.dumps([record]),self.session)[0]),1)
  for key,value in [('answer','Norway'),('quote','invented'),('dia_ids',['other'])]:self.assertFalse(parse_probes(json.dumps([{**record,key:value}]),self.session)[0])
 def test_scalar_id_is_single_id_not_split_or_coerced(self):
  r={'question':'Where?','answer':'Sweden','quote':'Alice lives in Sweden.','dia_ids':'D1'}
  scalar=parse_probes(json.dumps([r]),self.session)
  self.assertEqual(scalar,parse_probes(json.dumps([{**r,'dia_ids':['D1']}]),self.session))
  for ids in ['D1,D2','unknown','',None,1,{'id':'D1'},['unknown']]:
   self.assertFalse(parse_probes(json.dumps([{**r,'dia_ids':ids}]),self.session)[0])
  self.assertFalse(parse_probes(json.dumps([{**r,'quote':'invented'}]),self.session)[0])
 def test_random_independent_of_gold_or_scores(self):
  changed=copy.deepcopy(self.qa);changed[0]['answer']='LEAK';changed[0]['meta']['extras']={}
  self.assertEqual(randomized_targets(self.qa,7),randomized_targets(changed,7))
  self.assertEqual(set(randomized_targets(self.qa,7)[0]),{'qid','question','conversation_id'})
 def test_sg_selection_only_score(self):
  self.assertEqual(len(fixed_targets(self.qa,[{'qid':'conv-1-1','f1':0}])),1)
  self.assertFalse(fixed_targets(self.qa,[{'qid':'conv-1-1','f1':1}]))
 def test_same_conversation_scope_for_probes(self):
  rows=bind_new([{'session_id':'conv-1::s','content':'Sweden','target_qids':['probe-1']}],{'conv-1':['conv-1-1','conv-1-2']})
  self.assertEqual(rows[0]['target_qids'],['conv-1-1','conv-1-2']);self.assertEqual(rows[0]['repair_origin_target_qids'],['probe-1'])
  with self.assertRaises(ValueError):bind_new([{'session_id':'conv-2::s'}],{'conv-1':['conv-1-1']})

class EvaluatorContracts(unittest.TestCase):
 def test_exact_preview_partial_reuse_and_resume(self):
  import numpy as np
  import run_frozen_memory_mechanism_ablation as m
  from table4_qa300.evaluate import evaluate
  from frozen_intent_plan import FrozenIntentEngine,binding,digest
  from evolvemem.multi_retriever import RetrievalConfig
  from cookbook_membench.api import STOP
  STOP.clear()
  class Embed:
   def encode(self,x,**kw):return np.ones(3)/np.sqrt(3) if isinstance(x,str) else np.ones((len(x),3))/np.sqrt(3)
  calls=[]
  class LLM:
   model_name='qwen3.6-flash';base_url='mock'
   def __call__(self,*a,**kw):calls.append(a);return 'Sweden'
  qa=[dict(question='Where is Alice?',answer='Sweden',category=4,_sample_id='conv-1',meta=dict(qid='conv-1-1',extras={})),dict(question='Where is Bob?',answer='Sweden',category=5,_sample_id='conv-2',meta=dict(qid='conv-2-1',extras={}))]
  cfg=asdict(RetrievalConfig(semantic_top_k=1,keyword_top_k=0,structured_top_k=0,enable_intent_planning=True,enable_answer_verification=True))
  plans={q['meta']['qid']:{'binding':binding(q['meta']['qid'],q['question'],cfg['intent_max_subqs'],1,cfg),'queries':[q['question']],'queries_hash':digest([q['question']])} for q in qa}
  mem=[{'content':'Alice is in Sweden','session_id':'conv-1::s','dia_ids':['D1'],'target_qids':['conv-1-1']},{'content':'Bob is in Sweden','session_id':'conv-2::s','dia_ids':['D1'],'target_qids':['conv-2-1']}]
  def jr(p):return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
  def write(p,rows):p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
  with tempfile.TemporaryDirectory() as tmp,patch.object(FrozenIntentEngine,'plans',plans),patch.object(FrozenIntentEngine,'plan_seed',1),patch.object(FrozenIntentEngine,'plan_config',cfg):
   ctx=SimpleNamespace(out=Path(tmp),seed=1,base_url='mock',cfg=cfg,embed=Embed(),jr=jr,api=lambda *a:LLM(),serialize=m.shared.serialize_result,cfg_id=m.shared.config_key(cfg),write_rows=write)
   baseline=evaluate(ctx,'frozen',mem,qa);count=len(calls)
   same=evaluate(ctx,'same',mem,qa,baseline);self.assertEqual(len(calls),count);self.assertTrue(all(r['table4_lineage']['type']=='inherited' for r in same))
   changed=copy.deepcopy(mem);changed[0]['content']='Alice is currently living in Sweden'
   partial=evaluate(ctx,'partial',changed,qa,baseline);self.assertEqual(partial[1]['f1'],baseline[1]['f1']);self.assertEqual(partial[1]['table4_lineage']['type'],'inherited');self.assertEqual(partial[0]['table4_lineage']['type'],'fresh');self.assertGreater(len(calls),count)
   count=len(calls);evaluate(ctx,'partial',changed,qa,baseline);self.assertEqual(len(calls),count)

class RepairBudget(unittest.TestCase):
 def test_exact_actual_cap_and_binding(self):
  from table4_qa300.repair import repair
  from table4_qa300.components import summarize_usage
  calls=[]
  class Extractor:
   def __init__(self,llm,cfg):self.llm=llm
   def extract_targeted_evidence(self,turns,sid,date,targets):
    self.llm('extract');return SimpleNamespace(success=True,error=None,memories=[{'content':'new '+sid,'session_id':sid,'target_qids':[targets[0]['qid']]}])
  with tempfile.TemporaryDirectory() as tmp:
   def api(d,cap,temp):
    path=Path(d)/'provider_attempts.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
    def llm(*a,**kw):
     calls.append(a)
     with path.open('a') as f:f.write(json.dumps({'event':'start','id':1})+'\n'+json.dumps({'event':'finish','id':1,'success':True})+'\n')
     return 'valid'
    return llm
   def locate(**kw):kw['llm_call']('locate');return {'raw_response':'valid','selected_session_ids':['conv-1::s1','conv-1::s2']}
   ctx=SimpleNamespace(out=Path(tmp),m0=[],sessions=[('conv-1::s1','',[]),('conv-1::s2','',[])],repair_cap=3,api=api,qid_directory={'conv-1':['conv-1-1','conv-1-2']})
   targets=[{'qid':'conv-1-1','question':'q1','conversation_id':'conv-1'},{'qid':'conv-1-2','question':'q2','conversation_id':'conv-1'}]
   with patch('table4_qa300.repair.MemoryExtractor',Extractor),patch('table4_qa300.repair.locate_sessions',locate):
    result=repair(ctx,'fixed_sg',targets,[]);self.assertEqual(result['attempts'],3);self.assertEqual(len(calls),3);self.assertTrue(result['budget_exhausted']);self.assertEqual(len(result['new']),2)
    self.assertTrue(all(x['target_qids']==['conv-1-1','conv-1-2'] for x in result['new']))
    repair(ctx,'fixed_sg',targets,[]);self.assertEqual(len(calls),3)

if __name__=='__main__':unittest.main()
