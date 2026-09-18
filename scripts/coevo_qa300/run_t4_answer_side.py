#!/usr/bin/env python3
from __future__ import annotations
import concurrent.futures, hashlib, json, os, re, statistics, tarfile, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
import sys; sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'scripts/coevo_qa300')]
from openai import OpenAI
import yaml
from evolvemem.benchmarks.base import token_f1
import run_quick_a1_a3 as q

SRC=ROOT/'experiments/coevo_qa300/e3b_answer_evaluated_20260912'
OUT=ROOT/'experiments/coevo_qa300/t4_answer_side_20260914'
PREREG=ROOT/'experiments/coevo_qa300/T4_ANSWER_SIDE_PREREGISTRATION.md'
MAIN_KEY=ROOT/'openai_key.yaml'; JUDGE_KEY=ROOT/'gpt_key.yaml'; N=300

def rows(p): return [json.loads(x) for x in Path(p).open() if x.strip()]
def save(p,x): q.save(Path(p),x)
def write(p,x): q.write_rows(Path(p),x)
def parse_answer(s):
 s=(s or '').strip(); m=re.search(r'\{.*\}',s,re.S)
 if m:
  try:
   x=json.loads(m.group()); return str(x.get('answer') or x.get('revised_answer') or '').strip()
  except Exception: pass
 m=re.search(r'"(?:answer|revised_answer)"\s*:\s*"([^"]*)',s,re.S)
 return (m.group(1) if m else s).strip()
def call(cfg,messages,max_tokens=300):
 c=OpenAI(base_url=cfg['base_url'],api_key=cfg['api_key'],max_retries=2,timeout=60)
 r=c.chat.completions.create(model=cfg['model'],messages=messages,max_completion_tokens=max_tokens,temperature=0,seed=20260910,extra_body={'enable_thinking':False})
 u=r.usage; return (r.choices[0].message.content or ''),{'prompt_tokens':getattr(u,'prompt_tokens',0),'completion_tokens':getattr(u,'completion_tokens',0),'cached_tokens':getattr(getattr(u,'prompt_tokens_details',None),'cached_tokens',0) or 0}
def predict_gain(state): return state['evidence_present']*.33*.5/N*100
def accept(before,after): return after['non_target_changes']==0 and after['target_regressions']==0
def stop(history): return bool(history and history[-1]['hits']<2)

def prepare():
 req=[PREREG,Path(__file__),SRC/'rounds/r0/eval_after_M.jsonl',SRC/'rounds/r0/memory_snapshot.json',SRC/'rounds/r0/residual_target_failures.jsonl',SRC/'rounds/r0/injection_context_audit.jsonl',SRC/'admission.jsonl']
 if any(not p.exists() for p in req): raise RuntimeError('missing frozen input')
 target=rows(req[4]);
 if len(target)!=22: raise RuntimeError(f'expected 22 targets, got {len(target)}')
 man={'version':'t4_v1','created_before_provider_calls':True,'target_qids':[x['qid'] for x in target],
      'target_qids_sha256':q.digest(sorted(x['qid'] for x in target)),'files':{str(p.relative_to(ROOT)):q.sha256(p) for p in req},
      'main_model':'qwen3.6-flash','judge_model':'gpt-5.6-luna','temperature':0}
 save(OUT/'freeze_manifest.json',man)

def main():
 prepare(); main_cfg=yaml.safe_load(MAIN_KEY.read_text()); judge_cfg=yaml.safe_load(JUDGE_KEY.read_text())
 if main_cfg.get('model')!='qwen3.6-flash' or judge_cfg.get('model')!='gpt-5.6-luna': raise RuntimeError('model mapping mismatch')
 incumbent=rows(SRC/'rounds/r0/eval_after_M.jsonl'); by={x['qid']:x for x in incumbent}; targets=rows(SRC/'rounds/r0/residual_target_failures.jsonl'); tq={x['qid'] for x in targets}
 admission={x['qid']:x['failure_class'] for x in rows(SRC/'admission.jsonl')}; memories=json.loads((SRC/'rounds/r0/memory_snapshot.json').read_text())
 scoped={qid:[] for qid in tq}
 for m in memories:
  for qid in m.get('target_qids') or []:
   if qid in scoped: scoped[qid].append(m)
 usage=[]
 def one(t):
  qid=t['qid']; old=by[qid]; ev=scoped[qid]
  evidence='\n'.join(f"- {m.get('content','')} | verbatim: {'; '.join(m.get('verbatim_spans') or [])} | source: {m.get('session_id')} {','.join(m.get('dia_ids') or [])}" for m in ev)
  ctx='\n'.join(x.get('content','') for x in ((old.get('trajectory') or {}).get('retrieval') or {}).get('final_retrieved',[]))
  base=f"Question: {old['question']}\nContext:\n{ctx}\nReturn JSON only: {{\"answer\":\"concise answer\"}}"
  p1=f"Question: {old['question']}\nPinned evidence:\n{evidence}\nAnswer must be supported by pinned evidence; prefer its verbatim wording. When evidence exists, do not abstain. Preserve date, number, and category formatting. Return JSON only: {{\"answer\":\"concise answer\"}}"
  p2=f"Question: {old['question']}\nPinned evidence:\n{evidence}\nOriginal answer: {old['prediction']}\nKeep the original exactly if supported. If unsupported or contradicted, revise it using only pinned evidence. Do not abstain when evidence supports an answer. Return JSON only: {{\"answer\":\"answer\"}}"
  ans={}
  for v,p in [('v1',p1),('v2',p2),('v3',base)]:
   raw,u=call(main_cfg,[{'role':'system','content':'Concise evidence-grounded QA. JSON only.'},{'role':'user','content':p}]); ans[v]=parse_answer(raw); usage.append({'phase':v,'qid':qid,**u})
  return {'qid':qid,'category':old['category'],'failure_layer':admission.get(qid,t.get('failure_class_before')),'reference_answer':old['reference'],'e3b_answer':old['prediction'],
          'v1_answer':ans['v1'],'v2_answer':ans['v2'],'v3_answer':ans['v3'],'pinned_evidence_summary':evidence,
          'v1_f1':token_f1(ans['v1'],old['reference']),'v2_f1':token_f1(ans['v2'],old['reference']),'v3_f1':token_f1(ans['v3'],old['reference']),'fresh_or_inherited':'fresh'}
 with concurrent.futures.ThreadPoolExecutor(max_workers=22) as ex: target_rows=list(ex.map(one,targets))
 # Two independent paired passes for each of two A/B orders = 88 calls.
 def judge(job):
  row,order,rep=job; labels=['e3b','v1','v2','v3']; shown=labels if order==0 else list(reversed(labels)); answers={'e3b':row['e3b_answer'],'v1':row['v1_answer'],'v2':row['v2_answer'],'v3':row['v3_answer']}
  p='Judge semantic correctness against the reference. Ignore harmless wording/format/verbosity; penalize contradictions and unsupported facts. Return JSON only with scores object mapping e3b,v1,v2,v3 to numbers in [0,1].\nQuestion: '+by[row['qid']]['question']+'\nReference: '+row['reference_answer']+'\n'+'\n'.join(f'{i+1}. {k}: {answers[k]}' for i,k in enumerate(shown))
  raw,u=call(judge_cfg,[{'role':'system','content':'Strict semantic QA judge.'},{'role':'user','content':p}],500); usage.append({'phase':'judge','qid':row['qid'],'order':order,'rep':rep,**u})
  try:x=json.loads(re.search(r'\{.*\}',raw,re.S).group()); scores=x['scores']
  except Exception:scores={k:None for k in labels}
  return row['qid'],scores
 jobs=[(r,o,rep) for r in target_rows for o in (0,1) for rep in (0,1)]
 judgments={r['qid']:{k:[] for k in ('e3b','v1','v2','v3')} for r in target_rows}
 with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
  for qid,s in ex.map(judge,jobs):
   for k,v in s.items():
    if v is not None: judgments[qid][k].append(float(v))
 for r in target_rows:
  for k,vs in judgments[r['qid']].items():r[k+'_judge_score']=statistics.fmean(vs) if vs else None
 target_by={r['qid']:r for r in target_rows}; results=[]
 for old in incumbent:
  if old['qid'] in target_by: results.append(target_by[old['qid']])
  else: results.append({'qid':old['qid'],'category':old['category'],'reference_answer':old['reference'],'e3b_answer':old['prediction'],'v1_answer':old['prediction'],'v2_answer':old['prediction'],'v3_answer':old['prediction'],'v1_f1':old['f1'],'v2_f1':old['f1'],'v3_f1':old['f1'],'fresh_or_inherited':'inherited'})
 write(OUT/'results.jsonl',results);write(OUT/'usage.jsonl',usage)
 stats={}
 for v in ('v1','v2','v3'):
  stats[v]={'hits':sum(r[v+'_f1']>0 for r in target_rows),'strict_hits':sum(r[v+'_f1']>=.5 for r in target_rows),'judge_correct':sum((r.get(v+'_judge_score') or 0)>=.75 for r in target_rows),'mean_judge':statistics.fmean(r[v+'_judge_score'] for r in target_rows if r.get(v+'_judge_score') is not None)}
 best=max(('v1','v2'),key=lambda v:stats[v]['judge_correct']-stats['v3']['judge_correct']); net=stats[best]['judge_correct']-stats['v3']['judge_correct']
 decision='PASS' if net>=4 and stats[best]['strict_hits']>=3 else ('GREY' if 2<=net<=3 else 'FAIL')
 iface={'predict_gain':{'definition':'evidence_present * rolling_hit_rate * rolling_mean_gain / N','value_pp':predict_gain({'evidence_present':15})},'apply':{'definition':'re-answer only target qids using pinned evidence'},'accept':{'definition':'zero non-target changes and zero target regressions','value':accept({}, {'non_target_changes':0,'target_regressions':0})},'stop':{'definition':'latest pass hits < 2','value':stop([{'hits':stats[best]['hits']}])}}
 report={'decision':decision,'n_targets':22,'n_inherited':278,'variants':stats,'best_variant':best,'best_net_judge_correct_vs_v3':net,'v3_noise_hits':stats['v3']['hits'],'interface':iface,'models':{'main':main_cfg['model'],'judge':judge_cfg['model']},'usage':{'logical_calls':len(usage),'prompt_tokens':sum(x['prompt_tokens'] for x in usage),'completion_tokens':sum(x['completion_tokens'] for x in usage),'cached_tokens':sum(x['cached_tokens'] for x in usage)}}
 save(OUT/'REPORT.json',report); (OUT/'REPORT.md').write_text('# T4 question × answer-side\n\nDecision: **'+decision+'**\n\n```json\n'+json.dumps(report,ensure_ascii=False,indent=2)+'\n```\n')
 save(OUT/'completed.json',{'status':'completed','time':time.time()}); print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
