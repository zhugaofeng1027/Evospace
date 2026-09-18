import sys,threading,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cookbook_v2.streaming_eval import run_queue
class QueueTests(unittest.TestCase):
 def test_more_than150_can_start(self):
  barrier=threading.Barrier(160);lock=threading.Lock();seen=[]
  def work(i):
   if i<160:barrier.wait(timeout=10)
   return i
  run_queue(list(range(400)),work,seen.append,256)
  self.assertEqual(sorted(seen),list(range(400)))
 def test_completions_stream_before_slow_task(self):
  release=threading.Event();seen=[]
  def work(i):
   if i==0:
    if not release.wait(10):raise RuntimeError('completion was batch blocked')
   return i
  def record(i):
   seen.append(i)
   if i==1:release.set()
  run_queue([0,1],work,record,2)
  self.assertEqual(seen,[1,0])
 def test_failure_propagates(self):
  with self.assertRaises(ValueError):run_queue([1],lambda i:(_ for _ in ()).throw(ValueError('fail')),lambda r:None)
if __name__=='__main__':unittest.main()
