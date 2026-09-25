"""Exercise continuation control flow without network or model loading."""
import ast
import json
import statistics
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.no_shadow_protocol import should_promote_without_shadow


class ContinuationTest(unittest.TestCase):
    def run_case(self, force):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            phase = root / 'seed_1/memory_evolution'
            phase.mkdir(parents=True)
            def write(path, obj):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(obj))
            previous = [{'qid': 'q', 'f1': 0.5}]
            baseline = [{'qid': 'q', 'f1': 0.0}]
            for r in (1, 2):
                write(phase / f'round_{r}_decision.json', {'round': r, 'sg_promoted': True})
            write(phase / 'round_2_committed_memories.json', [{'content': 'R2 checkpoint'}])
            write(phase / 'status.json', {'status': 'COMPLETE', 'decisions': [{'round': 2}]})
            calls = []
            def evaluate(**kw):
                calls.append(kw['round_id'])
                self.assertEqual(kw['memories'][0]['content'], 'R2 checkpoint')
                return [{'qid': 'q', 'f1': 0.4}]
            def paired(old, new, **kw):
                self.assertEqual(old, previous)  # Rejected candidates must not become incumbent.
                return {'previous_mean_f1': .5, 'current_mean_f1': .4,
                        'mean_delta_f1': -.1, 'conversation_block_bootstrap_95_ci': [-.2, 0]}
            loop = SimpleNamespace(
                qid_of=lambda q: q['qid'],
                load_jsonl=lambda p: baseline if 'round_0_' in str(p) else previous,
                evaluate=evaluate,
                sg_scoped_additions=lambda **kw: ([{'content': 'candidate'}], {'q'}),
                paired_summary=paired,
                answer_context_transitions=lambda *a: {'false->true': 1},
                retrieval_context_audit=lambda *a: {},
            )
            class Config:
                __dataclass_fields__ = {}
                def __init__(self, **kw): pass
            tree = ast.parse(Path('scripts/run_evolvemem2_multiseed.py').read_text())
            fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'memory_phase')
            env = dict(OUT=root, Path=Path, json=json, statistics=statistics, time=time,
                       memory_loop=loop, RetrievalConfig=Config, write_json=write,
                       should_promote_without_shadow=should_promote_without_shadow)
            exec(compile(ast.Module(body=[fn], type_ignores=[]), '<memory_phase>', 'exec'), env)
            result = env['memory_phase'](
                seed=1, final_config={}, config_summary={'best_round': 7, 'best_primary': .7},
                qa_items=[{'qid': 'q'}], sessions=[], base_memories=[], embedder=None,
                concurrency=1, locator_concurrency=1, extraction_concurrency=1,
                extraction_batch_size=1, max_memory_rounds=7, model='test', key_file=Path('unused'),
                reasoning_effort=None, use_shadow=False, resume_from_round=2, force_all_rounds=force)
            self.assertEqual(result['terminal_f1'], .5)
            self.assertEqual(json.loads((phase / 'round_2_decision.json').read_text()),
                             {'round': 2, 'sg_promoted': True})
            return calls

    def test_resume_runs_only_r3_through_r7_despite_rejection(self):
        self.assertEqual(self.run_case(True), [3, 4, 5, 6, 7])

    def test_normal_early_stop_still_stops_on_rejection(self):
        self.assertEqual(self.run_case(False), [3])
