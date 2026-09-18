"""Isolated four-arm, two-round fresh SG scheduling screening."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import copy,json,hashlib,statistics,random,sys,time,traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_frozen_memory_mechanism_ablation as m
from continue_evolvemem2_sg import scoped_exposure_audit
from repair_scheduler_policy import Policy,group,locator_margin
from repair_scheduler_budget import plan_under_attempt_cap,digest
from repair_scheduler_live_api import DurableAPI
from evolvemem.self_guided_targeting import build_session_catalog,locate_sessions
from evolvemem.extractor import MemoryExtractor,ExtractionConfig
from evolvemem.benchmarks import LoCoMoAdapter
from run_benchmark import _merge_samples_for_evolution
from sentence_transformers import SentenceTransformer
ROOT=m.ROOT;OUT=ROOT/'exp/locomo/qwen3.6-flash/repair_scheduler_live_20260907'
H=ROOT/'exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/seed_20260903/memory_evolution'
ARMS=['random','fewest_attempts','frozen','online'];SEED=20260907

def read(p):return json.loads(p.read_text())
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2));os.replace(tmp,p)
def pool_map(fn,xs):
 with ThreadPoolExecutor(max_workers=24) as pool:return list(pool.map(fn,xs))
def factory(cfg,tracker):
 return DurableAPI(cfg,Path(tracker.ledger_path).parent/'provider_attempts.jsonl',30000,tracker)
def stage_api(d,cap):return DurableAPI(m.key_config('scheduler',temperature=0.),d/'provider_attempts.jsonl',cap)
def additions(arm,n,previous,memories,sessions,pol,attempts):
 d=OUT/arm/f'round_{n}_sg_scoped';d.mkdir(parents=True,exist_ok=True)
 if (d/'completed.json').exists():
  x=read(d/'completed.json');return read(d/'new_memories.json'),x['selected_qids'],x['feedback_unavailable_qids'],read(d/'features.json')
 targets=[{'qid':r['qid'],'question':r['question'],'sample_id':m.sample_id_of(r),'category':r['category'],'source_f1':r['f1'],'source_failure_layer':r['trajectory']['layer_metrics']['failure_layer']} for r in previous if r['f1']==0 and r['category'] in [1,2,3,4]]
 save(d/'targets.json',targets)
 if len(targets)*3>1109:raise RuntimeError('Full locator worst-case cost exceeds intervention cap; no partial biased localization')
 if (d/'locator/results.json').exists():locations=read(d/'locator/results.json');L=sum(x.get('event')=='start' for x in m.load_jsonl(d/'locator/provider_attempts.jsonl'))
 else:
  api=stage_api(d/'locator',3*len(targets));cats={t['sample_id']:build_session_catalog(memories,t['sample_id']) for t in targets}
  def loc(t):return locate_sessions(llm_call=api,qid=t['qid'],question=t['question'],session_catalog=cats[t['sample_id']],top_k=2)
  locations=pool_map(loc,targets);L=api.started;save(d/'locator/results.json',locations)
  if any(not r['raw_response'] for r in locations):raise RuntimeError('Locator transport failure: phase incomplete')
 lm={r['qid']:r for r in locations};features=[]
 for t in targets:
  g=group(t['source_failure_layer'],t['category'],locator_margin(lm[t['qid']]),.2)
  features.append(dict(t,group=g,session_ids=lm[t['qid']]['selected_session_ids'],prior_attempts=attempts.get(t['qid'],0)))
 save(d/'features.json',features)
 cs=[dict(f,score=0. if arm=='random' else -f['prior_attempts'] if arm=='fewest_attempts' else pol.score(f['group'])) for f in features]
 selected=plan_under_attempt_cap(cs,1109,L,SEED+n,1. if arm=='random' else .2)
 if (d/'selection.json').exists():assert read(d/'selection.json')==selected
 else:save(d/'selection.json',selected)
 tasks=selected['tasks'];sessionmap={sid:(date,turns) for sid,date,turns in sessions}
 api=stage_api(d/'extraction',9*len(tasks));extractor=MemoryExtractor(api,ExtractionConfig(max_retries=3,llm_max_tokens=4096,llm_temperature=0.,min_restatement_words=3))
 def ext(t):
  p=d/'extraction/tasks'/f"{hashlib.sha256(t['task_id'].encode()).hexdigest()}.json"
  if p.exists():return read(p)
  date,turns=sessionmap[t['session_id']];r=extractor.extract_targeted_evidence(turns=turns,session_id=t['session_id'],date_str=date,targets=t['targets'])
  x={'task_id':t['task_id'],'session_id':t['session_id'],'target_qids':[q['qid'] for q in t['targets']],'success':r.success,'error':r.error,'memories':r.memories};save(p,x);return x
 result=pool_map(ext,tasks);result.sort(key=lambda r:r['task_id']);save(d/'extraction/batch_results.json',result)
 bad=sorted({q for r in result if not r['success'] for q in r['target_qids']})
 seen={' '.join(x.get('content','').lower().split()) for x in memories};new=[]
 for r in result:
  for x in r['memories']:
   key=' '.join(x.get('content','').lower().split())
   if key and key not in seen:seen.add(key);new.append(x)
 save(d/'new_memories.json',new);save(d/'completed.json',{'selected_qids':selected['selected_qids'],'feedback_unavailable_qids':bad,'locator_provider_attempts':L,'extraction_provider_attempts':api.started,'intervention_cap':1109})
 return new,selected['selected_qids'],bad,features

def main():
 pre=read(OUT/'common_r1.json');assert read(OUT/'preflight/result.json')['success']
 for rel,h in pre['source_hashes'].items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h
 m.OUT=OUT;m.SEED=SEED;m.MODEL='qwen3.6-flash';m.make_tracked_llm_call=factory
 samples=LoCoMoAdapter().load(str(m.DATA));sessions,qa=_merge_samples_for_evolution(samples);assert len(qa)==1986
 configs={m.qid_of(q):read(H/'manifest.json')['frozen_config'] for q in qa};allq=set(configs)
 embed=SentenceTransformer(str(m.EMBED),device='cpu')
 # Actual numerical witness, not import-only environment verification.
 witness=embed.encode(['memory budget','memory budget'],normalize_embeddings=True);assert abs(float((witness[0]*witness[1]).sum())-1)<1e-5
 save(OUT/'embedding_witness.json',{'identical_text_cosine':float((witness[0]*witness[1]).sum()),'device':'cpu'})
 order=ARMS[:];random.Random(SEED).shuffle(order);save(OUT/'arm_order.json',order)
 state={}
 for arm in ARMS:
  state[arm]={'memories':read(H/'round_1_committed_memories.json'),'rows':m.load_jsonl(H/'EvolveMem2/round_1_candidate/query_results.jsonl'),
   'policy':Policy(pre['p0'],frozen=arm!='online',counts=copy.deepcopy(pre['counts'])),'attempts':Counter(pre['prior_target_occurrences'])}
 for n in [2,3]:
  for arm in order:
   st=state[arm];pol=st['policy'];dp=OUT/arm/f'round_{n}_decision.json'
   if dp.exists():
    dec=read(dp);st['memories']=read(OUT/arm/f'round_{n}_committed_memories.json');st['rows']=m.load_jsonl(OUT/arm/f"round_{n}_{'candidate' if dec['promoted'] else 'no_change_shadow'}/query_results.jsonl");pol.counts=dec['policy_counts_after'];pol.last_round=n-1;st['attempts'].update(dec['selected_qids']);continue
   print(f'START {arm} R{n}',flush=True);save(OUT/'status.json',{'status':'running','arm':arm,'round':n,'stage':'repair','time':time.time()})
   initial=copy.deepcopy(pol.counts);new,selected,bad,features=additions(arm,n,st['rows'],st['memories'],sessions,pol,st['attempts'])
   for label,mem in [('no_change_shadow',st['memories']),('candidate',st['memories']+new)]:
    save(OUT/'status.json',{'status':'running','arm':arm,'round':n,'stage':label,'time':time.time()})
    result=m.evaluate(arm=arm,round_id=n,label=label,memories=mem,qa_items=qa,configs=configs,embedder=embed,concurrency=32,query_scoped=True)
    if label=='no_change_shadow':shadow=result
    else:candidate=result
   sq=set(selected);non=allq-sq
   net=m.paired_summary(shadow,candidate,bootstrap_seed=SEED+n);nt=m.paired_summary(shadow,candidate,qids=non,bootstrap_seed=SEED+100+n)
   transitions=m.answer_context_transitions(shadow,candidate,sq);context=m.retrieval_context_audit(shadow,candidate,non);exposure=scoped_exposure_audit(candidate,new,sq)
   safe=exposure['zero_non_target_scoped_memory_exposure'] and (context['zero_non_target_context_change'] or nt['conversation_block_bootstrap_95_ci'][1]>=0)
   promoted=bool(new and net['mean_delta_f1']>=0 and transitions.get('false->true',0)>transitions.get('true->false',0) and safe)
   sm={r['qid']:r for r in shadow};cm={r['qid']:r for r in candidate};fm={r['qid']:r for r in features}
   feedback=[{'qid':q,'group':fm[q]['group'],'success':None if q in bad else cm[q]['f1']>sm[q]['f1']} for q in selected]
   pol.update(n-1,feedback);st['attempts'].update(selected)
   if promoted:st['memories']+=new;st['rows']=candidate
   else:st['rows']=shadow
   dec={'arm':arm,'round':n,'promoted':promoted,'selected_qids':selected,'unavailable_feedback_qids':bad,'feedback':feedback,'policy_counts_before':initial,'policy_counts_after':pol.counts,
    'paired_candidate_delta':net,'non_target_delta':nt,'context_audit':context,'exposure_audit':exposure,'transitions':transitions,'committed_f1':statistics.mean(r['f1'] for r in st['rows'])}
   save(OUT/arm/f'round_{n}_committed_memories.json',st['memories']);save(dp,dec);print(f"DONE {arm} R{n}: promoted={promoted}, committed={dec['committed_f1']:.6f}",flush=True)
 save(OUT/'status.json',{'status':'completed','time':time.time()})
if __name__=='__main__':
 try:main()
 except Exception as e:
  save(OUT/'status.json',{'status':'failed','error':type(e).__name__+': '+str(e),'time':time.time()});raise
