#!/usr/bin/env python3
"""LLM semantic judge for the frozen S1 evidence-scope affected set."""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, random, re, statistics, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import run_frozen_memory_mechanism_ablation as ml
from evolvemem.api_cache import APICacheTracker
from repair_scheduler_live_api import DurableAPI

OUT=ROOT/'experiments/scope_spectrum_20260913/judge_evidence'
S1=ROOT/'experiments/scope_spectrum_20260913'
KEY=ROOT/'gpt_key.yaml'

def load(p): return json.loads(Path(p).read_text())
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+'\n');t.replace(p)
def write_jsonl(p,xs):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(''.join(json.dumps(x,ensure_ascii=False,default=str)+'\n' for x in xs));t.replace(p)
def rows(p): return [json.loads(x) for x in Path(p).open() if x.strip()]
def parse(text):
 text=str(text).strip(); m=re.search(r'\{.*\}',text,re.S)
 if not m: raise ValueError('no JSON object')
 x=json.loads(m.group(0))
 for k in ('question_score','evidence_score'):
  if k not in x: raise ValueError('missing '+k)
  x[k]=max(0.0,min(1.0,float(x[k])))
 return x
def block_ci(deltas, qids):
 blocks={}
 for q,d in zip(qids,deltas): blocks.setdefault(q.rsplit('-',1)[0],[]).append(d)
 ids=sorted(blocks); rng=random.Random(20260903); draws=[]
 for _ in range(10000):
  vals=[d for bid in (rng.choice(ids) for _ in ids) for d in blocks[bid]]
  draws.append(statistics.fmean(vals))
 return [sorted(draws)[250],sorted(draws)[9749]]

def run(concurrency, swap=False):
 ml.SEED=20260903
 freeze=load(S1/'freeze_manifest.json'); qids=set(freeze['scopes']['evidence']['fresh_qids'])
 qa0={str(x['qid']):x for x in rows(S1/'scope2_evidence/eval.jsonl')}
 qbase={str(x['qid']):x for x in rows(S1/'scope1_question/eval.jsonl')}
 items=[]
 for q in sorted(qids):
  a=qbase[q]; b=qa0[q]; items.append({'qid':q,'question':a['question'],'reference':a['reference'],'answer_question':a['prediction'],'answer_evidence':b['prediction'],'baseline_f1':a['f1'],'evidence_f1':b['f1']})
 existing={x['qid']:x for x in rows(OUT/'results.jsonl')} if (OUT/'results.jsonl').exists() else {}
 cfg=ml._load_key_config(str(KEY)); cfg.update({'temperature':0.0,'seed':20260903,'cache_bypass':False})
 tracker=APICacheTracker(ledger_path=OUT/'api_usage.jsonl',summary_path=OUT/'api_cache_summary.json')
 client=DurableAPI(cfg,OUT/'provider_attempts.jsonl',len(existing)+len(items)*6,tracker=tracker)
 def one(item):
  if item['qid'] in existing:return existing[item['qid']]
  aa,bb=(item['answer_evidence'],item['answer_question']) if swap else (item['answer_question'],item['answer_evidence'])
  la,lb=('evidence-scope','question-scoped') if swap else ('question-scoped','evidence-scope')
  prompt='''You are a strict semantic evaluator for question answering. Judge whether each answer correctly answers the question given the reference answer. Do not penalize harmless verbosity, wording, punctuation, date formatting, or paraphrase. Penalize contradictions, unsupported added facts, wrong values, and abstentions. Return JSON only with numeric fields question_score and evidence_score in [0,1] (1=correct, 0=incorrect), plus a short reason. Here question_score refers to the question-scoped answer and evidence_score to the evidence-scoped answer, regardless of whether it is shown as A or B.\n\nQUESTION: {q}\nREFERENCE: {r}\nANSWER A ({la}): {a}\nANSWER B ({lb}): {b}'''.format(q=item['question'],r=item['reference'],la=la,lb=lb,a=aa,b=bb)
  raw=client([{'role':'system','content':'You evaluate semantic correctness only.'},{'role':'user','content':prompt}],1000,0.0)
  try: parsed=parse(raw)
  except Exception:
   try:
    raw2=client([{'role':'system','content':'Return only valid JSON.'},{'role':'user','content':prompt+'\nJSON object only.'}],1000,0.0);parsed=parse(raw2)
   except Exception as exc:
    # Keep one malformed provider response from aborting the full audit.
    return {**item,'judge_error':type(exc).__name__,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()}
  return {**item,**parsed,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()}
 with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
  out=[]
  for i,x in enumerate(pool.map(one,items),1):
   out.append(x)
   if i%25==0 or i==len(items):
    write_jsonl(OUT/'results.partial.jsonl',out)
    print('judge {}/{}'.format(i,len(items)),flush=True)
 write_jsonl(OUT/'results.jsonl',out)
 ml.write_cache_summary(tracker, 'scope_spectrum_judge:evidence_affected', minimum_successful_responses=len(items))
 valid=[x for x in out if 'judge_error' not in x]
 dif=[x['evidence_score']-x['question_score'] for x in valid]; ids=[x['qid'] for x in valid]
 def report_field(field):
  vals=[x[field] for x in valid]; return {'mean':statistics.fmean(vals),'correct_ge_0_75':sum(v>=.75 for v in vals),'n':len(vals)}
 result={'n':len(out),'valid_n':len(valid),'judge_errors':len(out)-len(valid),'question_scope':report_field('question_score'),'evidence_scope':report_field('evidence_score'),
  'mean_delta_evidence_minus_question':statistics.fmean(dif) if dif else None,'paired_block_bootstrap_95_ci':block_ci(dif,ids) if dif else None,
  'improved':sum(d>.25 for d in dif),'harmed':sum(d<-.25 for d in dif),'unchanged':sum(abs(d)<=.25 for d in dif),
  'token_f1_mean_delta':statistics.fmean(x['evidence_f1']-x['baseline_f1'] for x in out),
  'usage':load(OUT/'api_cache_summary.json') if (OUT/'api_cache_summary.json').exists() else {}}
 save(OUT/'REPORT.json',result)
 (OUT/'REPORT.md').write_text('# S1 evidence-scope semantic judge\n\n'+json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--concurrency',type=int,default=64);p.add_argument('--swap',action='store_true');p.add_argument('--output-dir');a=p.parse_args()
 if a.output_dir: OUT=Path(a.output_dir)
 run(a.concurrency,a.swap)
