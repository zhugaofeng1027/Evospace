"""Table4: source-probe versus real-failure targeting, same host. Explicit live flag."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import sys,json,hashlib,copy,random,time,argparse,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from cookbook_v3.executor import save
from table4_qa300.components import *
from table4_qa300.evaluate import evaluate
from table4_qa300.repair import repair
from cookbook_membench.api import Client,STOP
from frozen_intent_plan import FrozenIntentEngine,binding,digest as plan_digest
from evolvemem.evolution import EvolutionEngine

PROBE_PROMPT='''Generate exactly five distinct short factual question-answer probes from the supplied source session. Use only the supplied session and memory, never external knowledge. Each answer must occur verbatim inside one quoted utterance. Return a JSON array only; each object has question, answer, quote, dia_ids. quote must be an exact substring of a source utterance and dia_ids must identify that utterance. Questions should be self-contained, naming the people involved. Do not mention benchmark questions.\nSOURCE:\n'''

def jr(path):return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()] if Path(path).exists() else []
def write_rows(path,rows):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));os.replace(tmp,path)

class Context:
 def api(self,d,cap,temp=0.):
  d=Path(d);log=d/'provider_attempts.jsonl';events=jr(log)
  starts={e['id'] for e in events if e['event']=='start'};ends={e['id'] for e in events if e['event']=='finish'}
  if starts-ends:raise RuntimeError('unresolved provider attempt: recovery audit required')
  if any(e.get('error') and ('quota' in e['error'].lower() or 'circuit' in e['error'].lower()) for e in events):raise RuntimeError('quota failed phase: recovery audit required')
  # cap supplied as additional allowance in serial repair; own calls already charged.
  cfg=self.m.key_config(str(d),temperature=temp);cfg['seed']=self.seed
  client=Client(cfg,log,len(starts)+cap)
  if '/repair/' in str(d):
   class Logged:
    model_name=client.model_name;base_url=client.base_url
    def __call__(_, *args,**kw):
     print(f'API start {d.relative_to(self.out)} attempt={client.started+1}',flush=True)
     result=client(*args,**kw)
     print(f'API finish {d.relative_to(self.out)} attempts={client.started}',flush=True);return result
   return Logged()
  return client
 def plans(self,qa,label):
  d=self.out/label
  def one(q):
   qid=q['meta']['qid'];path=d/digest(qid)/'plan.json'
   if path.exists():value=json.loads(path.read_text())
   else:
    if int(q.get('category',0))==5:queries=[q['question']];bypass=True
    else:
     llm=self.api(path.parent,3,0.);obj=SimpleNamespace(INTENT_PLAN_PROMPT=EvolutionEngine.INTENT_PLAN_PROMPT,llm_call=llm)
     queries=EvolutionEngine._plan_intent_queries(obj,q['question'],self.cfg['intent_max_subqs']);bypass=False
    value=dict(binding=binding(qid,q['question'],self.cfg['intent_max_subqs'],self.seed,self.cfg),queries=queries,queries_hash=plan_digest(queries),bypass=bypass);save(path,value)
   if value['binding']!=binding(qid,q['question'],self.cfg['intent_max_subqs'],self.seed,self.cfg):raise RuntimeError('plan binding')
   return qid,value
  with ThreadPoolExecutor(max_workers=256) as pool:
   for i,(qid,value) in enumerate(pool.map(one,qa),1):
    FrozenIntentEngine.plans[qid]=value
    if i%25==0 or i==len(qa):print(f'{label}: planning={i}/{len(qa)}',flush=True)
  FrozenIntentEngine.plan_seed=self.seed;FrozenIntentEngine.plan_config=self.cfg

def generate_probes(ctx):
 d=ctx.root_out/'source_probes';d.mkdir(parents=True,exist_ok=True)
 def one(session):
  original=d/digest(session[0])/'probes.json'
  path=original.with_name('probes_parser_v2.json')
  if path.exists():return json.loads(path.read_text())
  if original.exists():
   old=json.loads(original.read_text());events=jr(original.parent/'provider_attempts.jsonl')
   outputs=[e['output'] for e in events if e.get('event')=='finish' and e.get('success') and e.get('output')]
   if not outputs:raise RuntimeError('missing raw probe response; cannot reparse')
   probes,errors=parse_probes(outputs[-1],session)
   record={**old,'probes':probes,'errors':errors,'parser_version':2,'reparsed_from':str(original),'raw_output_hash':digest(outputs[-1])};save(path,record);return record
  payload=source_payload(session,ctx.m0);llm=ctx.api(path.parent,3,0.)
  raw=llm([{'role':'system','content':'You create verifiable factual probes grounded only in source dialogue.'},{'role':'user','content':PROBE_PROMPT+json.dumps(payload,ensure_ascii=False)}],2048,0.)
  probes,errors=parse_probes(raw,session);record={'source_session':session[0],'generation_seed':ctx.seed,'payload_hash':digest(payload),'probes':probes,'errors':errors};save(path,record);return record
 with ThreadPoolExecutor(max_workers=256) as pool:
  records=[]
  for i,r in enumerate(pool.map(one,ctx.sessions),1):
   records.append(r)
   if i%25==0 or i==len(ctx.sessions):print(f'probe_generation: sessions={i}/{len(ctx.sessions)} valid_probes={sum(len(x["probes"]) for x in records)}',flush=True)
 probes=[q for r in records for q in r['probes']];write_rows(d/'probe_questions_parser_v2.jsonl',probes)
 if sum(bool(x['probes']) for x in records)<.7*len(records):raise RuntimeError('probe provenance qualification failed (<70% sessions have valid probes)')
 return probes

def summarize(ctx,baseline,arms):
 from cookbook_v3.statistics import paired,bootstrap
 report={};qids={r['qid'] for r in baseline};s0={r['qid'] for r in baseline if r['f1']>0};f0=qids-s0
 for name,rows in arms.items():
  delta=paired(baseline,rows,qids);stats=bootstrap([delta],ctx.seed,ctx.out/name/'paired_statistics.json',draws=20000)
  # Table4 nominal CI plus predeclared four-comparison correction.
  import numpy as np
  blocks=sorted({q.rsplit('-',1)[0] for q in qids});sums=np.array([sum(v for q,v in delta.items() if q.rsplit('-',1)[0]==b) for b in blocks]);ns=np.array([sum(q.rsplit('-',1)[0]==b for q in qids) for b in blocks]);rng=np.random.default_rng(ctx.seed)
  idx=rng.integers(len(blocks),size=(20000,len(blocks)));samples=sums[idx].sum(1)/ns[idx].sum(1)
  report[name]={'mean_f1':statistics.mean(r['f1'] for r in rows),'gain':statistics.mean(delta.values()),'improved':sum(v>0 for v in delta.values()),'harmed':sum(v<0 for v in delta.values()),'unchanged':sum(v==0 for v in delta.values()),'nominal_95_ci':stats['conversation_block_bootstrap_95_ci'],'four_comparison_ci':list(np.quantile(samples,[.05/8,1-.05/8])),'F0_n':len(f0),'S0_n':len(s0),'F0_gain':statistics.mean(delta[q] for q in f0) if f0 else None,'S0_gain':statistics.mean(delta[q] for q in s0) if s0 else None,'usage':summarize_usage(ctx.out/name)}
 for name,rows in arms.items():
  if name=='frozen':continue
  repair_result=json.loads((ctx.out/name/'repair/completed.json').read_text());new=repair_result['new']
  newkeys={(m.get('content'),m.get('session_id')) for m in new};newhits=[];foreign=[]
  for row in rows:
   hits=[h for h in row['trajectory']['retrieval']['final_retrieved'] if (h.get('content'),h.get('session_id')) in newkeys]
   if hits:newhits.append(row['qid'])
   if any(str(h.get('session_id','')).split('::')[0]!=row['qid'].rsplit('-',1)[0] for h in hits):foreign.append(row['qid'])
  report[name]['repair']={k:repair_result[k] for k in ['target_count','task_count','attempts','cap','budget_exhausted']}
  report[name]['repair'].update(new_memories=len(new),evaluated_qids_retrieving_new=len(newhits),cross_conversation_exposure_qids=foreign)
  if foreign:raise RuntimeError('conversation scope audit failed')
 for name,rows in arms.items():
  delta=paired(baseline,rows,qids)
  report[name]['categories']={str(c):{'n':sum(r['category']==c for r in rows),'gain':statistics.mean(delta[r['qid']] for r in rows if r['category']==c)} for c in sorted({r['category'] for r in rows})}
 save(ctx.out/'REPORT.json',report)
 lines=['# Table4 QA300 single-seed smoke',f'Seed={ctx.seed}; same-pool, inherited unchanged program inputs; no claim of independent generalization.','', '|Arm|F1|Gain pp|+/-/=|','|---|---:|---:|---|']
 for name,r in report.items():lines.append(f'|{name}|{r["mean_f1"]*100:.3f}|{r["gain"]*100:+.3f}|{r["improved"]}/{r["harmed"]}/{r["unchanged"]}|')
 (ctx.out/'REPORT.md').write_text('\n'.join(lines)+'\n')

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--output',type=Path);parser.add_argument('--live',action='store_true');args=parser.parse_args();manifest=json.loads(args.manifest.read_text())
 for rel,h in manifest['files'].items():
  if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=h:raise RuntimeError('freeze mismatch '+rel)
 if not args.live:print('TABLE4 OFFLINE PREFLIGHT PASS; no API');return
 if not args.output:raise ValueError('output required')
 root_out=args.output.resolve();root_out.mkdir(parents=True,exist_ok=True)
 import fcntl
 with (root_out/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  freeze=root_out/'freeze_manifest.json'
  if freeze.exists() and json.loads(freeze.read_text())!=manifest:raise RuntimeError('run belongs to other freeze')
  save(freeze,manifest)
  import run_frozen_memory_mechanism_ablation as m
  from evolvemem.benchmarks import LoCoMoAdapter
  from run_benchmark import _merge_samples_for_evolution
  from sentence_transformers import SentenceTransformer
  public=json.loads((ROOT/manifest['public_start']).read_text());wanted=set(json.loads((ROOT/manifest['qa300']).read_text())['qids']);sessions,qa=_merge_samples_for_evolution(LoCoMoAdapter().load(str(ROOT/'data/locomo10.json')));qa=sorted([q for q in qa if q['meta']['qid'] in wanted],key=lambda q:q['meta']['qid']);m0=json.loads((ROOT/manifest['M0']).read_text())
  if len(qa)!=300 or len({q['meta']['qid'] for q in qa})!=300:raise RuntimeError('wrong QA300 pool')
  if len(m0)!=5149 or len(sessions)!=272:raise RuntimeError('unexpected public start/session count')
  print('TABLE4 starting: QA300; M0=5149; sessions=272; two seeds; conversation-visible; no cookbook',flush=True)
  print('local embedding model initialization and kernel witness (zero API)',flush=True)
  embed=SentenceTransformer(str(m.EMBED),device='cpu');v=embed.encode(['witness','witness'],normalize_embeddings=True)
  if abs(float((v[0]*v[1]).sum())-1)>1e-5:raise RuntimeError('embedding witness failed')
  probes=None
  for seed in manifest['seeds']:
   ctx=Context();ctx.out=root_out/f'seed_{seed}';ctx.out.mkdir(parents=True,exist_ok=True);ctx.root_out=root_out;ctx.m=m;ctx.seed=seed;ctx.cfg=public['frozen_config'];ctx.cfg_id=m.shared.config_key(ctx.cfg);ctx.m0=m0;ctx.sessions=sessions;ctx.embed=embed;ctx.qa=qa;ctx.repair_cap=manifest['repair_cap'];ctx.serialize=m.shared.serialize_result;ctx.jr=jr;ctx.write_rows=write_rows
   m.SEED=seed;ctx.base_url=m.key_config('identity',temperature=0.)['base_url'];ctx.qid_directory={conv:sorted(q['meta']['qid'] for q in qa if q['_sample_id']==conv) for conv in {q['_sample_id'] for q in qa}}
   ctx.plans(qa,'eval_planning');baseline=evaluate(ctx,'frozen',m0,qa);arms={'frozen':baseline}
   sg_targets=fixed_targets(qa,baseline);random.Random(seed).shuffle(sg_targets)
   targets={'random':randomized_targets(qa,seed),'fixed_sg':sg_targets,'coverage':[]}
   for arm in ['random','coverage','fixed_sg']:
    save(ctx.out/arm/'trigger_targets.json',targets[arm]);r=repair(ctx,arm,targets[arm],baseline);arms[arm]=evaluate(ctx,arm+'/qa',m0+r['new'],qa,baseline=baseline)
   if probes is None:probes=generate_probes(ctx)
   ctx.plans(probes,'probe_planning');probe_rows=evaluate(ctx,'probe_feedback',m0,probes)
   probe_targets=fixed_targets(probes,probe_rows);random.Random(seed).shuffle(probe_targets);save(ctx.out/'probe'/'trigger_targets.json',probe_targets)
   r=repair(ctx,'probe',probe_targets,baseline);arms['probe']=evaluate(ctx,'probe/qa',m0+r['new'],qa,baseline=baseline)
   summarize(ctx,baseline,arms);save(ctx.out/'cost_ledger.json',{'seed_total':summarize_usage(ctx.out),'shared_source_probe_generation':summarize_usage(ctx.root_out/'source_probes'),'eval_planning':summarize_usage(ctx.out/'eval_planning'),'probe_planning':summarize_usage(ctx.out/'probe_planning'),'probe_feedback':summarize_usage(ctx.out/'probe_feedback'),'arms':{a:summarize_usage(ctx.out/a) for a in arms},'shared_generation_note':'generated once with first seed; charged once in global total; show both full and amortized costs'})
  reports={str(seed):json.loads((root_out/f'seed_{seed}'/'REPORT.json').read_text()) for seed in manifest['seeds']}
  save(root_out/'FINAL_REPORT.json',{'per_seed':reports,'mean_f1':{arm:statistics.mean(r[arm]['mean_f1'] for r in reports.values()) for arm in arms},'usage':summarize_usage(root_out),'scope':'conversation','protocol':'source-probe-inspired; same-pool sparse QA; not official MemMA/AMA replication'})
  save(root_out/'completed.json',{'seeds':manifest['seeds'],'status':'completed','usage':summarize_usage(root_out)})
if __name__=='__main__':main()
