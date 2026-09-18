import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from repair_scheduler_live_api import DurableAPI
class LiveApiTests(unittest.TestCase):
 def test_retry_journal_and_recovery(self):
  with tempfile.TemporaryDirectory() as tmp,patch('repair_scheduler_live_api.OpenAI') as ctor,patch('repair_scheduler_live_api.time.sleep'):
   response=MagicMock();response.choices[0].message.content='ok';response.model_dump.return_value={'text':'ok'}
   call=ctor.return_value.chat.completions.create;call.side_effect=[RuntimeError('network'),response]
   cfg={'api_key':'SECRET','base_url':'https://example.invalid','model':'qwen3.6-flash'};p=Path(tmp)/'log.jsonl';a=DurableAPI(cfg,p,2)
   self.assertEqual(a([{'role':'user','content':'hi'}]),'ok');self.assertEqual(a.started,2)
   self.assertEqual(len(p.read_text().splitlines()),4);self.assertNotIn('SECRET',p.read_text());self.assertEqual(ctor.call_args.kwargs['max_retries'],0)
   b=DurableAPI(cfg,p,2);self.assertEqual(b([{'role':'user','content':'hi'}]),'ok');self.assertEqual(call.call_count,2)
   with self.assertRaises(RuntimeError):b([{'role':'user','content':'different'}])
 def test_unresolved_not_resent(self):
  with tempfile.TemporaryDirectory() as tmp,patch('repair_scheduler_live_api.OpenAI') as ctor:
   p=Path(tmp)/'log.jsonl';p.write_text(json.dumps({'event':'start','id':1})+'\n')
   with self.assertRaises(RuntimeError):DurableAPI({'api_key':'SECRET'},p,2)
   ctor.assert_not_called()
if __name__=='__main__':unittest.main()
