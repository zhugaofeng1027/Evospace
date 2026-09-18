import unittest,sys,itertools
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cookbook_membench import coordinates as c
from cookbook_membench.core import valid,triggered
class Tests(unittest.TestCase):
 def setUp(self):c.QID_TO_SAMPLE={'First/simple/topic/1':'sample_one','First/simple/topic/2':'sample_two'}
 def test_scope_explicit_map(self):
  self.assertEqual(c.scoped_bind({},list(c.QID_TO_SAMPLE),'sample_one::s')['target_qids'],['First/simple/topic/1'])
 def test_no_cross_sample_dedup(self):
  q='First/simple/topic/1';r={'task':{'session_id':'sample_one::s','targets':[{'qid':q}]},'memories':[{'content':'same fact','session_id':'sample_one::s'}]}
  new,_=c.normalize_new(dict(T=1,L=0,E=0,I=1,A=1,K=0),[r],[{'content':'same fact','session_id':'sample_two::s'}]);self.assertEqual(len(new),1)
 def test_global_foreign_memory_does_not_hide_gap(self):
  r={'qid':'First/simple/topic/1','f1':0,'reference':'alpha bravo charlie delta epsilon foxtrot golf'}
  selected,diag=c.t0_targets([r],[{'session_id':'sample_two::s','content':r['reference']}]);self.assertEqual(len(selected),1)
 def test_no_t2(self):
  with self.assertRaises(ValueError):valid(dict(T=2,L=0,E=0,I=0,A=0,K=0))
 def test_all64_routes(self):
  q='First/simple/topic/1';r={'qid':q,'question':'where','f1':0,'reference':'alpha bravo charlie delta epsilon foxtrot golf'}
  with patch.object(c,'build_session_catalog',return_value=[]),patch.object(c,'rank_sessions_by_overlap',return_value=['sample_one::s']):
   for values in itertools.product([0,1],repeat=6):
    p=dict(zip('TLEIAK',values));route=c.route(p,[r],[],[('sample_one::s','',[{'text':'alpha'}])],lambda *a:{'selected_session_ids':['sample_one::s']},lambda:0,100,1)
    self.assertEqual(route['selection']['tasks'][0]['session_id'],'sample_one::s')
 def test_bootstrap_sample_ids(self):
  import tempfile
  from cookbook_membench.statistics import bootstrap
  with tempfile.TemporaryDirectory() as d:
   x=bootstrap([{'a/x/1':1.,'a/x/2':0.}],1,Path(d)/'x.json',draws=100)
   self.assertEqual(len(x['blocks']),2)
if __name__=='__main__':unittest.main()

class ApiTests(unittest.TestCase):
 def test_quota_one_attempt_and_global_stop(self):
  import tempfile,json
  from unittest.mock import patch
  from cookbook_membench.api import Client,STOP,InfrastructureStop
  STOP.clear()
  with tempfile.TemporaryDirectory() as d,patch('repair_scheduler_live_api.OpenAI') as ctor:
   original=ctor.return_value.chat.completions.create
   original.side_effect=RuntimeError('insufficient_quota')
   path=Path(d)/'api.jsonl';a=Client({'api_key':'not-real','base_url':'https://invalid','model':'qwen3.6-flash'},path,15)
   with self.assertRaises(InfrastructureStop):a([{'role':'user','content':'hello'}])
   with self.assertRaises(InfrastructureStop):a([{'role':'user','content':'again'}])
   self.assertEqual(original.call_count,1);es=[json.loads(l) for l in path.read_text().splitlines()]
   self.assertEqual([e['event'] for e in es],['start','finish']);self.assertTrue(STOP.is_set())
  STOP.clear()
 def test_accuracy_is_mcq_not_text_f1(self):
  from evolvemem.benchmarks import MemBenchAdapter
  a=MemBenchAdapter();qa={'meta':{'extras':{'ground_truth':'B','choices':{'A':'wrong','B':'correct'}}}}
  self.assertEqual(a.score('B','correct',qa),1.)
  self.assertEqual(a.score('A','correct',qa),0.)
