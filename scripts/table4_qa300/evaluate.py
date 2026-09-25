"""Exact production retrieval/prompt dry run; calls only for changed program inputs."""
import copy,json,os
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import asdict
from pathlib import Path
from .components import digest,summarize_usage
from cookbook_v3.executor import save
from cookbook_membench.api import STOP
from frozen_intent_plan import FrozenIntentEngine
from evolvemem.evolution import EvolutionConfig,_serialize_retrieved
from evolvemem.multi_retriever import MultiViewIndex,RetrievalConfig
from evolvemem.benchmarks import LoCoMoAdapter

class PreviewDone(BaseException):
 def __init__(self,data):self.data=data

def runtime_model_binding(ctx):
 return {'model':str(getattr(ctx,'model','qwen3.6-flash')),'base_url':ctx.base_url,'seed':ctx.seed,'temperature':0.0,'thinking':False,'verification_max_tokens':256}

def evaluation_worker_count(ctx):
 try:value=int(getattr(ctx,'concurrency',16))
 except (TypeError,ValueError):value=16
 return max(1,min(64,value))

class PreviewEngine(FrozenIntentEngine):
 def _generate_answer(self,question,retrieved,category,qa=None,trace=None,stage='answer_generation'):
  if stage!='answer_generation':raise RuntimeError('preview cannot model reflection')
  self.preview=dict(question=question,category=category,retrieved=_serialize_retrieved(retrieved),config=asdict(self._current_ret_config))
  if not retrieved:raise PreviewDone({**self.preview,'skipped':'no_retrieved_context','choices':(qa or {}).get('meta',{}).get('extras',{}).get('choices')})
  return super()._generate_answer(question,retrieved,category,qa,trace,stage)

def row_signature(row,model_binding):
 t=row['trajectory'];first=t['reasoning'][0]
 core=dict(question=row['question'],category=row['category'],retrieved=t['retrieval']['final_retrieved'],config=t['execution']['effective_retrieval_config'])
 if first.get('skipped'):
  if first.get('reason')!='no_retrieved_context':raise RuntimeError('unsupported skipped branch')
  core.update(skipped='no_retrieved_context',choices=t['input']['qa'].get('meta',{}).get('extras',{}).get('choices'))
 else:core.update(messages=first['messages'],max_tokens=512,temperature=0.)
 return digest({'program':core,'model_binding':model_binding})

def preview_signature(index,q,cfg,embed,model_binding):
 if cfg.get('reflection_rounds') or cfg.get('enable_coverage_reflection') or cfg.get('answer_model_ensemble'):raise RuntimeError('unsupported model-dependent preview')
 def intercept(messages,max_tokens=4096,temperature=.1):raise PreviewDone({**engine.preview,'messages':messages,'max_tokens':max_tokens,'temperature':temperature})
 intercept.model_name=model_binding['model'];intercept.base_url=model_binding['base_url']
 engine=PreviewEngine(llm_call=intercept,embedder=embed,config=EvolutionConfig(max_rounds=1,api_concurrency=1),adapter=LoCoMoAdapter())
 try:engine._evaluate_qa(index,[q],RetrievalConfig(**cfg),True)
 except PreviewDone as done:return digest({'program':done.data,'model_binding':model_binding})
 raise RuntimeError('preview reached end without initial answer')

def evaluate(ctx,label,mem,qa,baseline=None):
 d=ctx.out/label;d.mkdir(parents=True,exist_ok=True);path=d/'query_results.jsonl'
 binding=runtime_model_binding(ctx)
 identity=digest({'mem':mem,'qa':qa,'config':ctx.cfg,'seed':ctx.seed,'baseline':baseline})
 completed=d/'completed.json'
 if completed.exists():
  result=json.loads(completed.read_text())
  if result['identity']!=identity:raise RuntimeError('phase binding mismatch')
  return [json.loads(l) for l in path.read_text().splitlines()]
 print(f'{label}: index_start memories={len(mem)} queries={len(qa)} (local, zero API)',flush=True)
 index=MultiViewIndex(mem,ctx.embed,query_scoped_targeting=True)
 existing={r['qid']:r for r in ctx.jr(d/'fresh_rows.jsonl')};old={r['qid']:r for r in baseline or []};combined={};changed=[];witness=[]
 for i,q in enumerate(qa,1):
  qid=q['meta']['qid'];signature=preview_signature(index,q,ctx.cfg,ctx.embed,binding)
  same=qid in old and signature==row_signature(old[qid],binding)
  witness.append({'qid':qid,'candidate_signature':signature,'incumbent_signature':row_signature(old[qid],binding) if qid in old else None,'inherited':same})
  if same:
   row=copy.deepcopy(old[qid]);row['table4_lineage']={'type':'inherited','baseline_phase':row.get('table4_lineage',{}).get('phase','frozen'),'signature':signature};combined[qid]=row
  elif qid in existing:combined[qid]=existing[qid]
  else:changed.append((q,signature))
  if i%50==0 or i==len(qa):print(f'{label}: local_input_preview={i}/{len(qa)} changed={sum(not x["inherited"] for x in witness)}',flush=True)
 save(d/'input_witness.json',{'identity':identity,'queries':witness,'inherited':sum(x['inherited'] for x in witness),'changed':sum(not x['inherited'] for x in witness)})
 def work(pair):
  q,signature=pair;qid=q['meta']['qid'];phase=d/'requests'/digest(qid)
  llm=ctx.api(phase,15,0.)
  engine=FrozenIntentEngine(llm_call=llm,embedder=ctx.embed,config=EvolutionConfig(max_rounds=1,api_concurrency=1),adapter=LoCoMoAdapter())
  row=ctx.serialize(engine._evaluate_qa(index,[q],RetrievalConfig(**ctx.cfg),True)[0],label,ctx.cfg_id)
  if row_signature(row,binding)!=signature:raise RuntimeError('runtime input signature differs from zero-API preview')
  row['table4_lineage']={'type':'fresh','phase':label,'signature':signature};return row
 workers=evaluation_worker_count(ctx);pool=ThreadPoolExecutor(max_workers=workers);futures=[pool.submit(work,p) for p in changed]
 try:
  with (d/'fresh_rows.jsonl').open('a') as f:
   for i,future in enumerate(as_completed(futures),1):
    row=future.result();f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno());combined[row['qid']]=row
    if i%25==0 or i==len(changed):
     u=summarize_usage(d);hit=u['input_token_cache_hit'];print(f'{label}: QA fresh={i}/{len(changed)} result_rows={len(combined)}/{len(qa)} workers={workers} input_token_cache_hit={hit:.2%}' if hit is not None else f'{label}: QA fresh={i}/{len(changed)} cache=N/A',flush=True)
 except BaseException:
  STOP.set()
  for f in futures:f.cancel()
  raise
 finally:pool.shutdown(wait=True,cancel_futures=True)
 if set(combined)!={q['meta']['qid'] for q in qa}:raise RuntimeError('incomplete result set')
 rows=[combined[q['meta']['qid']] for q in qa];ctx.write_rows(path,rows)
 save(completed,{'identity':identity,'n':len(rows),'new_fresh':len(changed),'inherited':sum(x['inherited'] for x in witness),'usage':summarize_usage(d)})
 return rows
