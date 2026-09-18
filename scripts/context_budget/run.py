"""Budget-matched QA only; reuse immutable native context snapshots."""
import sys,os,json,time,hashlib,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT),str(ROOT/'baseline/Locomo/full_single_seed')]
if (ROOT/'baseline/BUILD_ONLY.json').exists():
 raise SystemExit('QA paused by user: complete memory construction only')
# Import our helper explicitly to avoid other modules named common.
import importlib.util
spec=importlib.util.spec_from_file_location('budget_common',HERE/'common.py');bc=importlib.util.module_from_spec(spec);spec.loader.exec_module(bc)
from calibrate import render
from runtime import audit
from transformers import AutoTokenizer
from evolvemem.benchmarks import LoCoMoAdapter,MemBenchAdapter
from evolvemem.benchmarks.base import BenchmarkAdapter
from evolvemem.benchmarks.metrics import f1_multiset,bleu_n
import yaml
DS=sys.argv[1];assert DS in ['locomo','membench']
PLAN=ROOT/'refine-logs/context_budget_20260911';freeze=json.loads((PLAN/'FREEZE.json').read_text())
for n,h in freeze['files'].items():
 if hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h:raise RuntimeError('Frozen file changed: '+n)
cal=json.loads((PLAN/'calibration.json').read_text());CAP=cal['budgets'][DS]
BASE=ROOT/'exp'/DS/'qwen3.6-flash/baselines_full_single_seed_20260911';OUT=ROOT/'exp'/DS/'qwen3.6-flash/context_budget_20260911';OUT.mkdir(parents=True,exist_ok=True)
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False));tmp.replace(p)
tok=AutoTokenizer.from_pretrained(ROOT/'model/qwen3-tokenizer',local_files_only=True)
creds=yaml.safe_load((ROOT/'openai_key.yaml').read_text());os.environ.update(OPENAI_API_KEY=creds['api_key'],OPENAI_BASE_URL=creds['base_url'])
audit(OUT/'api_attempts.jsonl',BASE/'provider_slots')
from openai import OpenAI,APITimeoutError,APIConnectionError
client=OpenAI(timeout=120,max_retries=0)
adapter=LoCoMoAdapter() if DS=='locomo' else MemBenchAdapter(category_hints=True)
samples=adapter.load(str(ROOT/('data/locomo10.json' if DS=='locomo' else 'data/membench/lowlevel504/MemData')))
qas={q['meta']['qid']:q for s in samples for q in s.qa_pairs};sample_qid={s.sample_id:s.qa_pairs[0]['meta']['qid'] for s in samples}
expected=1986 if DS=='locomo' else 504;assert len(qas)==expected
methods=['bm25','mem0','a-mem','frozen','ours'] if DS=='locomo' else ['recent','memgpt','memorybank','frozen','ours']
source_seed='seed_20260905' if DS=='locomo' else 'seed_20260906'
fixed={}
for m in ['frozen','ours']:
 src=next(s for s in cal['sources'] if s['dataset']==DS and s['method']==m and s['seed']==source_seed)
 f=ROOT/src['path'];assert hashlib.sha256(f.read_bytes()).hexdigest()==src['sha256']
 fixed[m]=[(r['qid'],render(r['trajectory']['retrieval']['final_retrieved']),str(f.relative_to(ROOT)),src['sha256'],None) for r in map(json.loads,f.open())]
def inputs(method):
 if method in fixed:return fixed[method]
 rows=[]
 files=(BASE/'answers'/method).glob('*.json') if DS=='locomo' else (BASE/method).glob('*/answer.json')
 for f in files:
  d=json.loads(f.read_text());qid=d['qid'] if DS=='locomo' else sample_qid[f.parent.name]
  ctx=d['retrieval']['context'] if DS=='locomo' else d['context']
  rows.append((qid,ctx,str(f.relative_to(ROOT)),hashlib.sha256(f.read_bytes()).hexdigest(),d))
 return rows
def prepare(method,row):
 qid,context,source,digest,old=row;q=qas[qid];ctx,before,after=bc.trim_context(context,tok,CAP)
 system,user=BenchmarkAdapter.build_answer_prompt(None,q['question'],ctx,{}) if DS=='locomo' else adapter.build_answer_prompt(q['question'],ctx,q)
 prompt=[{'role':'system','content':system},{'role':'user','content':user}]
 record={'method':method,'qid':qid,'context':ctx,'context_tokens_before':before,'context_tokens':after,'cap':CAP,'prompt':prompt,'source':source,'source_sha256':digest,'seed':20260911}
 # Existing baseline responses only: same prompt, known original run seed/model/temp.
 reusable=old is not None and old.get('prompt')==prompt and old.get('raw_response',{}).get('choices')
 return record,old if reusable else None
halt=threading.Event()
def answer(task):
 record,old=task;method=record['method'];qid=record['qid'];key=hashlib.sha256(qid.encode()).hexdigest();dest=OUT/'answers'/method/(key+'.json')
 if dest.exists() or halt.is_set():return
 save(OUT/'inputs'/method/(key+'.json'),record)
 try:
  if old is None:
   kw=dict(model='qwen3.6-flash',messages=record['prompt'],temperature=0,seed=20260911)
   if DS=='locomo':kw['response_format']={'type':'json_object'}
   for attempt in range(6):
    try:raw=client.chat.completions.create(**kw).model_dump();break
    except (APITimeoutError,APIConnectionError):
     if attempt==5:raise
     time.sleep(2**(attempt+1))
  else:raw=old['raw_response']
  content=raw['choices'][0]['message']['content'];q=qas[qid]
  if DS=='locomo':
   try:v=json.loads(content);pred=v.get('answer','') if isinstance(v,dict) else ''
   except (ValueError,TypeError):pred=''
   if not isinstance(pred,str):pred=''
   ref=q['meta']['extras'].get('adversarial_answer') if q['category']==5 else q['answer']
   metrics={'f1':f1_multiset(pred,str(ref)),'bleu_1':bleu_n(pred,str(ref),1)}
  else:
   pred=content.strip() if isinstance(content,str) and content.strip() in 'ABCD' and len(content.strip())==1 else ''
   metrics={'accuracy':adapter.score(pred,q['answer'],q)}
  record.update(prediction=pred,metrics=metrics,raw_response=raw,reused=old is not None)
  save(dest,record)
 except Exception as e:
  save(OUT/'failures'/method/(key+'.json'),{'qid':qid,'type':type(e).__name__,'error':str(e)});halt.set();raise
while not halt.is_set():
 tasks=[]
 for method in methods:
  for row in inputs(method):
   dest=OUT/'answers'/method/(hashlib.sha256(row[0].encode()).hexdigest()+'.json')
   if not dest.exists():tasks.append(prepare(method,row))
 if tasks:
  print('Ready QA',len(tasks),'cap',CAP,flush=True)
  with ThreadPoolExecutor(max_workers=256) as pool:
   futures=[pool.submit(answer,t) for t in tasks]
   for f in as_completed(futures):f.result()
 report={}
 for method in methods:
  rows=[json.loads(p.read_text()) for p in (OUT/'answers'/method).glob('*.json')]
  report[method]={'n':len(rows),'reused':sum(r['reused'] for r in rows),'mean_context_tokens':sum(r['context_tokens'] for r in rows)/len(rows) if rows else None,'metrics':{k:100*sum(r['metrics'][k] for r in rows)/len(rows) for k in (['f1','bleu_1'] if DS=='locomo' else ['accuracy'])} if rows else {}}
 done=all(r['n']==expected for r in report.values());save(OUT/'progress.json',{'status':'complete' if done else 'waiting_for_native_results','methods':report,'cap':CAP});print(json.dumps(report),flush=True)
 if done:save(OUT/'FINAL_REPORT.json',report);break
 time.sleep(30)
