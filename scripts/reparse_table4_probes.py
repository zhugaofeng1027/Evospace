"""Offline repair of derived probe records; original logs remain immutable."""
import sys,json,hashlib
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from run_table4_qa300 import generate_probes
from types import SimpleNamespace
from evolvemem.benchmarks import LoCoMoAdapter
from run_benchmark import _merge_samples_for_evolution
run=ROOT/'exp/locomo/qwen3.6-flash/table4_qa300_20260910';out=ROOT/'refine-logs/table4_probe_parser_v2'
originals=[p for p in run.rglob('*') if p.is_file() and 'parser_v2' not in p.name]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
before={str(p.relative_to(ROOT)):sha(p) for p in originals}
sessions,_=_merge_samples_for_evolution(LoCoMoAdapter().load(str(ROOT/'data/locomo10.json')))
assert len(list((run/'source_probes').glob('*/probes.json')))==len(sessions)==272
ctx=SimpleNamespace(root_out=run,sessions=sessions)
# Existing records only: ctx has no api/m0, so a generation call fails closed.
probes=generate_probes(ctx)
records=[json.loads(p.read_text()) for p in (run/'source_probes').glob('*/probes_parser_v2.json')]
errors=Counter(e for r in records for e in r['errors'])
assert all(sha(ROOT/p)==h for p,h in before.items())
result={'sessions':len(records),'sessions_with_valid_probe':sum(bool(r['probes']) for r in records),'valid_probes':len(probes),'errors':dict(errors),'original_files_unchanged':len(before),'new_api_calls':0,'threshold':.7,'passed':sum(bool(r['probes']) for r in records)>=.7*len(records)}
(out/'AUDIT.json').write_text(json.dumps(result,indent=2));(out/'original_hashes.json').write_text(json.dumps(before,indent=2));print(json.dumps(result))
