import unittest
from pathlib import Path
from transformers import AutoTokenizer
from common import trim_context
class BudgetTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.t=AutoTokenizer.from_pretrained(str(Path(__file__).resolve().parents[2]/'model/qwen3-tokenizer'),local_files_only=True)
 def test_unchanged(self):
  s='[Context 1] A fact. 日期：昨天。';v,n,k=trim_context(s,self.t,100);self.assertEqual(s,v);self.assertEqual(n,k)
 def test_prefix_bound(self):
  s=('[Context 1] 这是原始记忆。 Date: 2026-09-11 😀\n'*100)
  for cap in [1,2,7,64,128]:
   v,n,k=trim_context(s,self.t,cap);self.assertTrue(s.startswith(v));self.assertLessEqual(k,cap);self.assertGreater(n,cap)
if __name__=='__main__':unittest.main()
