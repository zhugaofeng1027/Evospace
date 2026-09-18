"""User-requested post-hoc threshold ablation, separate output and original baseline."""
import run_table4_membench252 as base
import time,hashlib,shutil
from pathlib import Path
from types import SimpleNamespace
from table4_membench.repair_no_threshold import repair
from table4_membench.components import summarize_usage
from frozen_intent_plan import FrozenIntentEngine
R=base.ROOT;SOURCE=R/'exp/membench/qwen3.6-flash/table4_qa252_20260910';OUT=R/'exp/membench/qwen3.6-flash/table4_qa252_coverage_no_threshold_20260910';PRE=R/'refine-logs/table4_membench252_20260910'

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 print('Queued after original four-arm run; no API while waiting',flush=True)
 while not (SOURCE/'completed.json').exists():
  exitfile=SOURCE/'process_exit.json'
  if exitfile.exists():raise RuntimeError('Original run incomplete; do not rerun baseline')
  time.sleep(30)
 import run_frozen_memory_mechanism_ablation as m
 from sentence_transformers import SentenceTransformer
 man=base.json.loads((PRE/'freeze_manifest.json').read_text());cfg=man['config'];qa=base.json.loads((PRE/'qa.json').read_text());sessions=base.json.loads((PRE/'sessions.json').read_text());m0=base.json.loads((PRE/'M0.json').read_text())
 files=dict(man['files'])
 for f in [Path(__file__),R/'scripts/table4_membench/repair_no_threshold.py',OUT/'PROTOCOL.md']:
  files[str(f.relative_to(R))]=hashlib.sha256(f.read_bytes()).hexdigest()
 for f in SOURCE.glob('seed_*/frozen/*'):
  if f.is_file():files[str(f.relative_to(R))]=hashlib.sha256(f.read_bytes()).hexdigest()
 for f in SOURCE.glob('seed_*/eval_planning/*/plan.json'):files[str(f.relative_to(R))]=hashlib.sha256(f.read_bytes()).hexdigest()
 for f,h in files.items():assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h,f
 base.save(OUT/'freeze_manifest.json',{**man,'version':'coverage_threshold_posthoc_v1','files':files})
 embed=SentenceTransformer(str(m.EMBED),device='cpu');reports={}
 for seed in man['seeds']:
  ctx=base.Context();ctx.out=OUT/f'seed_{seed}';ctx.out.mkdir(exist_ok=True);ctx.root_out=OUT;ctx.m=m;ctx.seed=seed;ctx.cfg=cfg;ctx.cfg_id=m.shared.config_key(cfg);ctx.m0=m0;ctx.sessions=sessions;ctx.embed=embed;ctx.qa=qa;ctx.repair_cap=126;ctx.serialize=m.shared.serialize_result;ctx.jr=base.jr;ctx.write_rows=base.write_rows;m.SEED=seed;ctx.base_url=m.key_config('identity',temperature=0.)['base_url'];ctx.qid_directory={q['_sample_id']:[q['meta']['qid']] for q in qa}
  shutil.copytree(SOURCE/f'seed_{seed}/frozen',ctx.out/'frozen',dirs_exist_ok=True)
  FrozenIntentEngine.plans={}
  for f in (SOURCE/f'seed_{seed}/eval_planning').glob('*/plan.json'):
   d=base.json.loads(f.read_text());FrozenIntentEngine.plans[d['binding']['qid']]=d
  FrozenIntentEngine.plan_seed=seed;FrozenIntentEngine.plan_config=cfg
  baseline=base.jr(ctx.out/'frozen/query_results.jsonl');print(f'seed={seed} coverage without >5 threshold repair_start',flush=True)
  rr=repair(ctx,'coverage',[],baseline);rows=base.evaluate(ctx,'coverage/qa',m0+rr['new'],qa,baseline=baseline)
  reports[str(seed)]=base.summarize(ctx,baseline,{'frozen':baseline,'coverage':rows})
 base.save(OUT/'FINAL_REPORT.json',{'per_seed':reports,'note':'Post-hoc threshold ablation. Original Frozen cost inherited, not new API; original coverage preserved.','new_usage':{str(s):summarize_usage(OUT/f'seed_{s}/coverage') for s in man['seeds']}});base.save(OUT/'completed.json',{'status':'completed'})
if __name__=='__main__':main()
