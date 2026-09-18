"""Four single-coordinate mechanism ablations, isolated from previous experiments."""
import json,copy,random,hashlib,statistics,shutil
from pathlib import Path
import numpy as np
from run_table4_qa300 import Context,jr,write_rows
from table4_qa300.components import fixed_targets,digest,summarize_usage,bind_new
from cookbook_v3.executor import save
from subset_ablation.repair import repair
from frozen_intent_plan import FrozenIntentEngine
from run_frozen_memory_mechanism_ablation import missing_keywords_native
from evolvemem.layer_metrics import answer_token_coverage

ROOT=Path(__file__).resolve().parents[2]

class RecoveryContext(Context):
 def api(self,d,cap,temp=0.):
  d=Path(d);events=jr(d/'provider_attempts.jsonl');pending={e['id'] for e in events if e.get('event')=='start'}-{e['id'] for e in events if e.get('event')=='finish'}
  if pending:
   audit=json.loads((ROOT/'refine-logs/subset_ablation_20260910_v3/recovery.json').read_text())
   rel=str(d.relative_to(self.root_out))
   if rel not in audit['approved_recovery_phases']:raise RuntimeError('unreviewed unresolved phase')
   re=jr(d/'audited_recovery/provider_attempts.jsonl');used=len([e for e in events+re if e.get('event')=='start']);remaining=min(cap,max(0,3-used))
   if remaining<=0:raise RuntimeError('task retry budget exhausted')
   save(d/'recovery_note.json',{'status':'old attempt outcome unknown, charged, not a scientific failure','prior_ids':sorted(pending),'new_attempt_limit':remaining})
   return super().api(d/'audited_recovery',remaining,temp)
  if "/repair/" in str(d):
   cap=min(cap,max(0,3-len([e for e in events if e.get("event")=="start"])))
  return super().api(d,cap,temp)


def scope_new(records):
 out=[]
 for item in records:
  m=copy.deepcopy(item);orig=m.pop('repair_origin_target_qids',None)
  if not orig:raise RuntimeError('missing original qid scope')
  m['target_qids']=orig;m.pop('table4_scope',None);out.append(m)
 return out

def pairs(a,b):
 old={r['qid']:r['f1'] for r in a};assert set(old)=={r['qid'] for r in b}
 return {r['qid']:r['f1']-old[r['qid']] for r in b}

def interval(delta,qa,benchmark,seed):
 rng=np.random.default_rng(seed);qs=sorted(delta)
 if benchmark=='locomo':
  blocks=sorted({q['_sample_id'] for q in qa});mapping={q['meta']['qid']:q['_sample_id'] for q in qa};ss=np.array([sum(delta[q] for q in qs if mapping[q]==b) for b in blocks]);nn=np.array([sum(mapping[q]==b for q in qs) for b in blocks]);ix=rng.integers(len(blocks),size=(20000,len(blocks)));x=ss[ix].sum(1)/nn[ix].sum(1)
 else:
  x=np.zeros(20000)
  for t in sorted({q['meta']['qtype'] for q in qa}):
   ids=[q['meta']['qid'] for q in qa if q['meta']['qtype']==t];ds=np.array([delta[q] for q in ids]);ix=rng.integers(len(ids),size=(20000,len(ids)));x+=ds[ix].sum(1)/len(qs)
 return {'ci95':np.quantile(x,[.025,.975]).tolist(),'four_comparison_ci':np.quantile(x,[.05/8,1-.05/8]).tolist()}

def execute(man,out):
 import run_frozen_memory_mechanism_ablation as m
 from sentence_transformers import SentenceTransformer
 from table4_membench.index_reuse import IndexPool
 import table4_membench.evaluate as me
 import table4_qa300.evaluate as le
 # No dynamic modification of running historical workers; this is a fresh process.
 me.MultiViewIndex=IndexPool();le.MultiViewIndex=IndexPool(max_entries=6)
 embed=SentenceTransformer(str(m.EMBED),device='cpu');allreports={}
 for benchmark in man['benchmarks']:
  spec=man['benchmarks'][benchmark];qa=json.loads((ROOT/spec['qa']).read_text());sessions=json.loads((ROOT/spec['sessions']).read_text());m0=json.loads((ROOT/spec['M0']).read_text());source=ROOT/spec['source'];ev=me.evaluate if benchmark=='membench' else le.evaluate
  for seed in man['seeds']:
   ctx=RecoveryContext();ctx.out=out/benchmark/f'seed_{seed}';ctx.out.mkdir(parents=True,exist_ok=True);ctx.root_out=out;ctx.m=m;ctx.seed=seed;ctx.cfg=spec['config'];ctx.cfg_id=m.shared.config_key(ctx.cfg);ctx.m0=m0;ctx.sessions=sessions;ctx.embed=embed;ctx.qa=qa;ctx.repair_cap=spec['cap'];ctx.serialize=m.shared.serialize_result;ctx.jr=jr;ctx.write_rows=write_rows;m.SEED=seed;ctx.base_url=m.key_config('identity',temperature=0.)['base_url'];ctx.qid_directory={sid:[q['meta']['qid'] for q in qa if q['_sample_id']==sid] for sid in {q['_sample_id'] for q in qa}}
   prior=ROOT/'exp/ablation/subset_sg_20260910_v2'/benchmark/f'seed_{seed}'
   for variant in ['no_T','no_L','no_E']:
    old=prior/variant/'repair';dest=ctx.out/variant/'repair'
    if old.exists() and not dest.exists():
     shutil.copytree(old,dest);save(ctx.out/variant/'imported_repair_usage.json',{'source':str(old),'usage':summarize_usage(old)})
   src=source/f'seed_{seed}';baseline=jr(src/'frozen/query_results.jsonl');write_rows(ctx.out/'baseline.jsonl',baseline)
   FrozenIntentEngine.plans={}
   for f in (src/'eval_planning').glob('*/plan.json'):
    v=json.loads(f.read_text());FrozenIntentEngine.plans[v['binding']['qid']]=v
   FrozenIntentEngine.plan_seed=seed;FrozenIntentEngine.plan_config=ctx.cfg
   targets=fixed_targets(qa,baseline);random.Random(seed).shuffle(targets);save(ctx.out/'eligible_targets.json',targets)
   fullrepair=json.loads((src/'fixed_sg/repair/completed.json').read_text());fullnew=scope_new(fullrepair['new']);arms={'frozen':baseline};repairs={}
   for variant in (['full','no_T','no_L','no_E','no_I'] if benchmark=='locomo' else ['full','no_T','no_L','no_E']):
    ctx.variant=variant;print(f'{benchmark} seed={seed} variant={variant}',flush=True)
    selected=targets
    if variant in ['full','no_I']:
     rr=copy.deepcopy(fullrepair);rr['new']=copy.deepcopy(fullnew);rr['reused_from']=str(src/'fixed_sg/repair/completed.json')
     if variant=='no_I':
      for memory in rr['new']:memory['repair_origin_target_qids']=memory.pop('target_qids',[])
     save(ctx.out/variant/'repair/completed.json',rr)
    else:
     if variant=='no_T':
      eligible_ids={t['qid'] for t in targets};eligible_rows=[r for r in baseline if r['qid'] in eligible_ids];words=missing_keywords_native(eligible_rows,m0);chosen={r['qid'] for r in eligible_rows if set(words[:10])&set(missing_keywords_native([r],m0))};selected=[t for t in targets if t['qid'] in chosen]
      save(ctx.out/variant/'trigger.json',{'words':words,'threshold':'nonempty; >5 removed per user','selected':sorted(chosen)})
     save(ctx.out/variant/'trigger_targets.json',selected);rr=repair(ctx,variant,selected,baseline)
    if variant not in ['full','no_I']:
     rr['new']=[scope_new([mm])[0] if mm.get('repair_origin_target_qids') else mm for mm in rr['new']];rr['scope']='strict_query';save(ctx.out/variant/'repair/completed.json',rr)
    repairs[variant]=rr
    arms[variant]=ev(ctx,variant+'/qa',m0+rr['new'],qa,baseline=baseline)
   full=arms['full'];report={}
   for name,rows in arms.items():
    ds=pairs(baseline,rows);df=pairs(full,rows);rr=repairs.get(name,{});new=rr.get('new',[]);targets_ids={t['qid'] for t in targets};withmemory={qid for mm in new for qid in mm.get('target_qids',mm.get('repair_origin_target_qids',[]))};newkeys={(mm.get('session_id'),mm.get('content')) for mm in new};hits={row['qid'] for row in rows if any((h.get('session_id'),h.get('content')) in newkeys for h in row['trajectory']['retrieval']['final_retrieved'])}
    source_tasks=src/'fixed_sg/repair/tasks' if name in ['full','no_I'] else ctx.out/name/'repair/tasks';tasks=[json.loads(f.read_text()) for f in source_tasks.glob('*.json')];located={v['task']['target']['qid'] for v in tasks};successful={v['task']['target']['qid'] for v in tasks if v.get('success')};f0={r['qid'] for r in baseline if r['f1']==0};s0=set(ds)-f0
    references={r['qid']:r['reference'] for r in baseline};sample_of={q['meta']['qid']:q['_sample_id'] for q in qa}
    source_text={sid:' '.join(t.get('text','') for t in turns) for sid,_,turns in sessions}
    source_proxy={v['task']['target']['qid'] for v in tasks if answer_token_coverage(references[v['task']['target']['qid']],source_text.get(v['task']['session_id'],''))>=.75}
    memory_proxy={qid for qid in targets_ids if answer_token_coverage(references[qid],' '.join(mm.get('content','') for mm in new if mm.get('session_id','').split('::')[0]==sample_of[qid] and (not mm.get('target_qids') or qid in mm['target_qids'])))>=.75}
    report[name]={'score':statistics.mean(r['f1'] for r in rows),'delta_vs_full':statistics.mean(df.values()),'delta_vs_frozen':statistics.mean(ds.values()),**interval(df,qa,benchmark,seed),'improved':sum(v>0 for v in ds.values()),'harmed':sum(v<0 for v in ds.values()),'F0':{'n':len(f0),'gain':statistics.mean(ds[q] for q in f0) if f0 else None},'S0':{'n':len(s0),'gain':statistics.mean(ds[q] for q in s0) if s0 else None},'new_memories':len(new),'repair_calls_logical':rr.get('attempts',0),'repair_reused':name in ['full','no_I'],'new_usage':new_usage(ctx.out/name),'imported_repair':read_completed(ctx.out/name/'imported_repair_usage.json') if (ctx.out/name/'imported_repair_usage.json').exists() else None,'funnel':{'eligible':len(targets),'source_answer_lexical_proxy':{'n':len(source_proxy),'denominator':len(located),'threshold':.75},'new_memory_answer_lexical_proxy':{'n':len(memory_proxy),'denominator':len(targets_ids),'threshold':.75},'selected':rr.get('target_count',0),'has_extraction_task':len(located),'successful_task_targets':len(successful),'new_memory_targets':len(withmemory&targets_ids),'new_memory_retrieved_targets':len(hits&targets_ids),'improved_eligible':sum(ds[q]>0 for q in targets_ids),'note':'task existence is routing coverage, NOT gold localization recall; answer-in-memory requires separately labeled lexical proxy'},'qa':read_completed(ctx.out/name/'qa/completed.json') if name!='frozen' else {'inherited_baseline':True}}
   save(ctx.out/'REPORT.json',report);allreports[f'{benchmark}/{seed}']=report
 save(out/'FINAL_REPORT.json',{'per_run':allreports,'reference':'fixed strict-query-scoped SG; Frozen reused, signatures checked for all variant QA; not automatically selected','ledger_including_imported_usage':summarize_usage(out),'unknown_prior_attempt_note':'One pre-revision request has unknown outcome and remains charged; see recovery.json, not a verified repair failure.'})
 lines=['# Subset component ablation (fixed SG mechanism)','','| Dataset/seed | Arm | Score % | Delta vs full pp | Memories | Logical repair calls |','|---|---|---:|---:|---:|---:|']
 for run,rr in allreports.items():
  for name,d in rr.items():lines.append(f"| {run} | {name} | {d['score']*100:.3f} | {d['delta_vs_full']*100:+.3f} | {d['new_memories']} | {d['repair_calls_logical']} |")
 (out/'REPORT.md').write_text('\n'.join(lines));save(out/'completed.json',{'status':'completed'})

def read_completed(p):return json.loads(p.read_text())

def new_usage(path):
 result=summarize_usage(path);file=path/'imported_repair_usage.json'
 if file.exists():
  imported=json.loads(file.read_text())['usage']
  for key in ['attempts','finished','success','errors','input_tokens','output_tokens','cached_input_tokens','unresolved']:
   result[key]=result.get(key,0)-imported.get(key,0)
  result['input_token_cache_hit']=result.get('cached_input_tokens',0)/result['input_tokens'] if result.get('input_tokens') else None
 return result
