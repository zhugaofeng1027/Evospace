"""Frozen MemBench QA252 four-arm experiment. Explicit --live only."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import sys,json,hashlib,random,argparse,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from run_table4_qa300 import Context,jr,write_rows
from table4_membench.components import fixed_targets,randomized_targets,summarize_usage
from table4_membench.evaluate import evaluate
from table4_membench.repair import repair
from cookbook_v3.executor import save
import numpy as np

def summarize(ctx,baseline,arms):
 old={r['qid']:r for r in baseline};keys=sorted(old);groups={t:[q for q in keys if old[q]['qtype']==t] for t in sorted({r['qtype'] for r in baseline})};report={}
 for arm,rows in arms.items():
  vals={r['qid']:r for r in rows};delta={q:vals[q]['metrics']['accuracy']-old[q]['metrics']['accuracy'] for q in keys};boot=np.zeros(20000);rng=np.random.default_rng(ctx.seed)
  for qs in groups.values():
   ds=np.array([delta[q] for q in qs]);idx=rng.integers(len(qs),size=(20000,len(qs)));boot+=ds[idx].sum(1)/len(keys)
  f0=[q for q in keys if old[q]['metrics']['accuracy']==0];s0=sorted(set(keys)-set(f0));rep=json.loads((ctx.out/arm/'repair/completed.json').read_text()) if arm!='frozen' else {}
  comp=json.loads((ctx.out/arm/('qa/completed.json' if arm!='frozen' else 'completed.json')).read_text())
  report[arm]={'accuracy':statistics.mean(vals[q]['metrics']['accuracy'] for q in keys),'gain':statistics.mean(delta.values()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'three_comparison_ci':np.quantile(boot,[.05/6,1-.05/6]).tolist(),'improved':sum(v>0 for v in delta.values()),'harmed':sum(v<0 for v in delta.values()),'unchanged':sum(v==0 for v in delta.values()),'F0_n':len(f0),'S0_n':len(s0),'F0_gain':statistics.mean(delta[q] for q in f0) if f0 else None,'S0_gain':statistics.mean(delta[q] for q in s0) if s0 else None,'new_memories':len(rep.get('new',[])),'repair_calls':rep.get('attempts',0),'fresh':comp['new_fresh'],'inherited':comp['inherited'],'usage':summarize_usage(ctx.out/arm),'categories':{t:statistics.mean(delta[q] for q in qs) for t,qs in groups.items()}}
 save(ctx.out/'REPORT.json',report);return report

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--live',action='store_true');a=ap.parse_args();man=json.loads(a.manifest.read_text())
 for rel,h in man['files'].items():
  assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h,rel
 from evolvemem.benchmarks import MemBenchAdapter
 from run_benchmark import _merge_samples_for_evolution
 sessions,qa=_merge_samples_for_evolution(MemBenchAdapter(category_hints=True).load(str(ROOT/man['data']),agent='FirstAgent'))
 wanted=set(json.loads((ROOT/man['subset']).read_text())['qids']);qa=sorted([q for q in qa if q['meta']['qid'] in wanted],key=lambda q:q['meta']['qid']);samples={q['_sample_id'] for q in qa};sessions=[s for s in sessions if s[0].split('::')[0] in samples];m0=json.loads((ROOT/man['M0']).read_text())
 assert len(qa)==len(wanted)==252;assert all(sum(q['meta']['qtype']==t for q in qa)==36 for t in {q['meta']['qtype'] for q in qa});assert all(m['session_id'].split('::')[0] in samples for m in m0)
 print(f'preflight PASS: QA={len(qa)} sample_units={len(samples)} sessions={len(sessions)} M0={len(m0)}; four arms; no Probe',flush=True)
 if not a.live:return
 import fcntl
 a.output.mkdir(parents=True,exist_ok=True)
 with (a.output/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  dest=a.output/'freeze_manifest.json'
  if dest.exists():assert json.loads(dest.read_text())==man
  save(dest,man)
  import run_frozen_memory_mechanism_ablation as m
  from sentence_transformers import SentenceTransformer
  print('embedding initialization (local, zero API)',flush=True);embed=SentenceTransformer(str(m.EMBED),device='cpu');v=embed.encode(['witness','witness'],normalize_embeddings=True);assert abs(float((v[0]*v[1]).sum())-1)<1e-5
  reports={}
  for seed in man['seeds']:
   ctx=Context();ctx.out=a.output/f'seed_{seed}';ctx.out.mkdir(parents=True,exist_ok=True);ctx.root_out=a.output;ctx.m=m;ctx.seed=seed;ctx.cfg=man['config'];ctx.cfg_id=m.shared.config_key(ctx.cfg);ctx.m0=m0;ctx.sessions=sessions;ctx.embed=embed;ctx.qa=qa;ctx.repair_cap=man['repair_cap'];ctx.serialize=m.shared.serialize_result;ctx.jr=jr;ctx.write_rows=write_rows
   m.SEED=seed;ctx.base_url=m.key_config('identity',temperature=0.)['base_url'];ctx.qid_directory={sid:sorted(q['meta']['qid'] for q in qa if q['_sample_id']==sid) for sid in samples}
   print(f'seed={seed}: R0 existing M0 full QA before any repair',flush=True);ctx.plans(qa,'eval_planning');baseline=evaluate(ctx,'frozen',m0,qa);arms={'frozen':baseline}
   targets={'random':randomized_targets(qa,seed),'fixed_sg':fixed_targets(qa,baseline),'coverage':[]};random.Random(seed).shuffle(targets['fixed_sg'])
   for arm in ['random','coverage','fixed_sg']:
    print(f'seed={seed} arm={arm} repair_start cap={ctx.repair_cap}',flush=True);save(ctx.out/arm/'trigger_targets.json',targets[arm]);r=repair(ctx,arm,targets[arm],baseline);arms[arm]=evaluate(ctx,arm+'/qa',m0+r['new'],qa,baseline=baseline)
   reports[str(seed)]=summarize(ctx,baseline,arms);save(ctx.out/'cost_ledger.json',{'total':summarize_usage(ctx.out),'planning':summarize_usage(ctx.out/'eval_planning')})
  report={'per_seed':reports,'mean_accuracy':{arm:statistics.mean(r[arm]['accuracy'] for r in reports.values()) for arm in arms},'usage':summarize_usage(a.output),'scope':'source-sample','metric':'accuracy','n':252};save(a.output/'FINAL_REPORT.json',report)
  lines=['# MemBench QA252 four arms','','| Seed | Arm | Accuracy % | Gain pp | Improved/harmed | New memories | Repair calls | Fresh/inherited | API calls | Tokens |','|---|---|---:|---:|---|---:|---:|---|---:|---:|']
  for seed,rr in reports.items():
   for arm,x in rr.items():
    u=x['usage'];lines.append(f"| {seed} | {arm} | {x['accuracy']*100:.3f} | {x['gain']*100:+.3f} | {x['improved']}/{x['harmed']} | {x['new_memories']} | {x['repair_calls']} | {x['fresh']}/{x['inherited']} | {u.get('attempts',0)} | {u.get('input_tokens',0)+u.get('output_tokens',0)} |")
  (a.output/'REPORT.md').write_text('\n'.join(lines)+'\n');save(a.output/'completed.json',{'status':'completed','usage':report['usage']})
if __name__=='__main__':main()
