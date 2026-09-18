from pathlib import Path
import sys,json,hashlib,math
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from transformers import AutoTokenizer
TOKENIZER=ROOT/'model/qwen3-tokenizer'
OUT=ROOT/'refine-logs/context_budget_20260911'
def render(items):
 parts=[]
 for i,m in enumerate(items,1):
  lines=[f"[Context {i}] {m['content']}"]
  for key,label in [('timestamp','Time'),('location','Location'),('persons','Persons'),('topic','Topic')]:
   if m.get(key):lines.append('  '+label+': '+(', '.join(m[key]) if key=='persons' else str(m[key])))
  parts.append('\n'.join(lines))
 return '\n\n'.join(parts)
def sources():
 roots={'locomo':ROOT/'exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed','membench':ROOT/'exp/main result/membench/qwen3.6-flash/lowlevel504'}
 for ds,root in roots.items():
  pat='seed_*/memory_evolution' if ds=='locomo' else 'membench_lowlevel504_qwen_evolvemem2_rollout*/seed_*/memory_evolution'
  for p in sorted(root.glob(pat)):
   decisions=[(int(f.stem.split('_')[1]),json.loads(f.read_text())) for f in p.glob('round_*_decision.json')]
   accepted=[i for i,d in decisions if d.get('sg_promoted') is True]
   if not accepted:continue
   for method,label in [('frozen','round_0_frozen_config_baseline'),('ours',f'round_{max(accepted)}_candidate')]:
    f=p/'EvolveMem2'/label/'query_results.jsonl'
    if f.exists():yield ds,method,p.parent.name,f
if __name__=='__main__':
 OUT.mkdir(parents=True,exist_ok=True)
 tok=AutoTokenizer.from_pretrained(TOKENIZER,local_files_only=True);summary=[];manifest=[];lengths=[]
 for ds,m,seed,f in sources():
  rows=[json.loads(l) for l in f.open()];expected=1986 if ds=='locomo' else 504
  if len(rows)!=expected:continue
  if len({r['qid'] for r in rows})!=expected:raise ValueError('Duplicate qid')
  vals=[]
  for r in rows:
   ctx=render(r['trajectory']['retrieval']['final_retrieved'])
   messages=[m['content'] for stage in r['trajectory']['reasoning'] if stage.get('stage')=='answer_generation' for m in stage.get('messages',[]) if m.get('role')=='user']
   if ctx and (not messages or not any(ctx in text for text in messages)):raise ValueError('Context rendering mismatch: '+r['qid'])
   n=len(tok.encode(ctx,add_special_tokens=False));vals.append(n);lengths.append({'dataset':ds,'method':m,'seed':seed,'source':str(f.relative_to(ROOT)),'qid':r['qid'],'context_tokens':n})
  vals.sort();pct=lambda q:vals[math.ceil(q*len(vals))-1]
  summary.append({'dataset':ds,'method':m,'seed':seed,'n':len(vals),'mean':sum(vals)/len(vals),'p50':pct(.5),'p90':pct(.9),'p95':pct(.95),'p99':pct(.99),'max':max(vals)})
  manifest.append({'dataset':ds,'method':m,'seed':seed,'path':str(f.relative_to(ROOT)),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()})
 budgets={ds:math.ceil(max(s['p95'] for s in summary if s['dataset']==ds)/512)*512 for ds in ['locomo','membench']}
 result={'rule':'max per-source p95 across complete frozen/committed-final runs; round up to 512 tokens; scores not used','budgets':budgets,'summary':summary,'sources':manifest}
 (OUT/'calibration.json').write_text(json.dumps(result,indent=2));(OUT/'lengths.jsonl').write_text(''.join(json.dumps(d)+'\n' for d in lengths))
 print(json.dumps(result,indent=2))
