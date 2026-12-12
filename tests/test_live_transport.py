import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from live_runtime.transport import DurableAPI
class LiveApiTests(unittest.TestCase):
 def test_retry_journal_and_recovery(self):
  with tempfile.TemporaryDirectory() as tmp,patch('live_runtime.transport.OpenAI') as ctor,patch('live_runtime.transport.time.sleep'):
   response=MagicMock();response.choices[0].message.content='ok';response.model_dump.return_value={'text':'ok'}
   call=ctor.return_value.chat.completions.create;call.side_effect=[RuntimeError('network'),response]
   cfg={'api_key':'SECRET','base_url':'https://example.invalid','model':'qwen3.6-flash'};p=Path(tmp)/'log.jsonl';a=DurableAPI(cfg,p,2)
   self.assertEqual(a([{'role':'user','content':'hi'}]),'ok');self.assertEqual(a.started,2)
   self.assertEqual(len(p.read_text().splitlines()),4);self.assertNotIn('SECRET',p.read_text());self.assertEqual(ctor.call_args.kwargs['max_retries'],0)
   b=DurableAPI(cfg,p,2);self.assertEqual(b([{'role':'user','content':'hi'}]),'ok');self.assertEqual(call.call_count,2)
   with self.assertRaises(RuntimeError):b([{'role':'user','content':'different'}])
 def test_unresolved_not_resent(self):
  with tempfile.TemporaryDirectory() as tmp,patch('live_runtime.transport.OpenAI') as ctor:
   p=Path(tmp)/'log.jsonl';p.write_text(json.dumps({'event':'start','id':1})+'\n')
   with self.assertRaises(RuntimeError):DurableAPI({'api_key':'SECRET'},p,2)
   ctor.assert_not_called()


def test_quota_one_attempt_and_global_stop(tmp_path):
    import pytest
    from live_runtime.api import Client, InfrastructureStop, STOP

    log = tmp_path / 'attempts.jsonl'
    cfg = {'api_key': 'test', 'base_url': 'https://example.invalid', 'model': 'qwen3.6-flash'}
    STOP.clear()
    try:
        with patch('live_runtime.transport.OpenAI') as ctor:
            create = ctor.return_value.chat.completions.create
            create.side_effect = RuntimeError('insufficient_quota')
            client = Client(cfg, log, 15)
            for question in ('hello', 'again'):
                with pytest.raises(InfrastructureStop):
                    client([{'role': 'user', 'content': question}])
            assert create.call_count == 1
            assert STOP.is_set()
            assert [json.loads(line)['event'] for line in log.read_text().splitlines()] == ['start', 'finish']
    finally:
        STOP.clear()
