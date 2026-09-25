import json
from pathlib import Path
import tempfile
import unittest
from scripts.evaluate_qwen_rounds_with_gpt51 import collect_round_settings

class ConfigSelectionTest(unittest.TestCase):
    def test_uses_evaluated_config_even_for_rejected_rounds(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for i in range(8):
                (p/f'round_{i}.json').write_text(json.dumps({
                    'round':i,'evaluated_config':{'max_context':i+1},
                    'config':{'max_context':99},'incumbent_after':{'max_context':98},
                    'promotion_label':'REJECTED','f1':.5}))
            settings=collect_round_settings(p)
            self.assertEqual([x['config']['max_context'] for x in settings],list(range(1,9)))
            self.assertTrue(all(x['source_promotion']=='REJECTED' for x in settings))
