import sys,unittest,threading
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from scripts.repair.guided_safety import decide,lower_bound
from scripts.repair.repair_scheduler_budget import AttemptLedger
class Tests(unittest.TestCase):
 def test_boundaries(self):
  self.assertEqual(decide(-.005,1),'PASS');self.assertEqual(decide(-.01,1),'REPEAT_ONCE');self.assertEqual(decide(-.01001,1),'FAIL');self.assertEqual(decide(-.006,2),'FAIL')
 def test_replicate_pairing(self):
  x=lower_bound([{'c-1':.1,'d-1':.1},{'c-1':-.1,'d-1':-.1}],4,1000);self.assertEqual(x['lower'],0)
  with self.assertRaises(ValueError):lower_bound([{'c-1':0},{'d-1':0}],4,100)
 def test_concurrent_cap(self):
  ledger=AttemptLedger({'repair':3});ledger.reserve('task','repair',3);ids=[]
  def call():
   try:ids.append(ledger.start_attempt('task'))
   except RuntimeError:pass
  ts=[threading.Thread(target=call) for _ in range(20)]
  for t in ts:t.start()
  for t in ts:t.join()
  self.assertEqual(len(ids),3);self.assertEqual(len(set(ids)),3)
  with self.assertRaises(ValueError):ledger.close('task')
  for aid in ids:ledger.finish_attempt(aid,'success',1,1)
  ledger.close('task');self.assertEqual(ledger.snapshot()['buckets']['repair']['attempts_spent'],3)
if __name__=='__main__':unittest.main()
