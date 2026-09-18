"""Full LoCoMo v0 baseline and calibration only; no strategy search dispatch."""
import json,hashlib,statistics,copy,time
from pathlib import Path
import run_strategy_smoke_qa300_r2 as s
from frozen_intent_plan import FrozenIntentEngine
from guided_safety import lower_bound
ROOT=s.ROOT;OUT=ROOT/'exp/locomo/qwen3.6-flash/guided_v0_full_20260908';SEED=20260909

def factory(cfg,tracker):return s.DurableAPI(cfg,Path(tracker.ledger_path).parent/'provider_attempts.jsonl',30000,tracker)
def evaluate(label,mem,qa,cfg,embed):
 s.status(status='running',stage=label)
 rows=s.m.evaluate(arm='v0',round_id=0,label=label,memories=mem,qa_items=qa,configs=cfg,embedder=embed,concurrency=256,query_scoped=False)
 assert len(rows)==len({r['qid'] for r in rows})==1986
 for row in rows:
  plan=FrozenIntentEngine.plans[row['qid']];intent=[x for x in row['trajectory']['retrieval']['steps'] if x['strategy']=='intent_planning']
  if plan.get('bypass'):assert not intent
  else:assert len(intent)==1 and intent[0]['subqueries']==plan['queries'],row['qid']
 p=OUT/'v0'/f'round_0_{label}';s.save(p/'memory_identity.json',{'hash':s.sig(mem),'count':len(mem)});s.save(p/'plan_witness.json',{'qid_count':len(rows),'plan_hash':s.sig(FrozenIntentEngine.plans),'all_match':True});return rows

def main():
 OUT.mkdir(parents=True,exist_ok=True);s.OUT=OUT;s.SEED=SEED;s.m.OUT=OUT;s.m.SEED=SEED;s.m.MODEL='qwen3.6-flash';s.m.make_tracked_llm_call=factory
 for rel,h in s.read(OUT/'freeze_manifest.json').items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h,rel
 q=s.read(OUT/'cohorts.json');allq=set(q['qids']);f0=set(q['F0']);s0=set(q['S0']);assert (len(allq),len(f0),len(s0))==(1986,319,1667)
 mem=s.read(s.PRE/'inputs/M0.json');assert len(mem)==5149
 sessions,qa=s._merge_samples_for_evolution(s.LoCoMoAdapter().load(str(s.m.DATA)));qa=sorted(qa,key=s.m.qid_of);assert {s.m.qid_of(x) for x in qa}==allq
 cfg=s.read(s.PRE/'inputs/public_start.json')['frozen_config'];configs={s.m.qid_of(x):cfg for x in qa}
 s.status(status='running',stage='planning');s.build_plans(qa,cfg);s.m.EvolutionEngine=FrozenIntentEngine
 embed=s.SentenceTransformer(str(s.m.EMBED),device='cpu');w=embed.encode(['frozen witness','frozen witness'],normalize_embeddings=True);assert abs(float(w[0]@w[1])-1)<1e-5
 baseline=evaluate('baseline',mem,qa,configs,embed);shadow=evaluate('shadow',mem,qa,configs,embed)
 cal={'whole':s.paired(baseline,shadow,allq,SEED+1,OUT/'calibration_all_pair.json'),'S0':s.paired(baseline,shadow,s0,SEED+2,OUT/'calibration_S0_pair.json'),'context':s.m.retrieval_context_audit(baseline,shadow,allq)}
 delta={r['qid']:r['f1'] for r in shadow};bd={r['qid']:r['f1'] for r in baseline};cal['single_look_S0']=lower_bound([{q:delta[q]-bd[q] for q in s0}],SEED+3);s.save(OUT/'calibration.json',cal)
 d=OUT/'v0'/'repair';s.status(status='running',stage='native_repair')
 original_api=s.api
 s.api=lambda path,cap,temp=0:original_api(path,1109,temp)
 new=s.native(d,[r for r in shadow if r['qid'] in f0 and r['f1']==0],mem,sessions)
 candidate_mem=mem+new;candidate=evaluate('candidate',candidate_mem,qa,configs,embed)
 admission=s.host_admission(statistics.mean(r['f1'] for r in candidate),statistics.mean(r['f1'] for r in baseline))
 promoted=admission['committed'];committed=candidate_mem if promoted else mem
 s.save(OUT/'v0'/'committed_memories.json',committed)
 targets={r['qid'] for r in shadow if r['qid'] in f0 and r['f1']==0}
 decision={'scope':'v0_reference_not_search_movement','strategy':{'T':0,'L':0,'E':0,'I':0,'A':0,'K':0},'admission':admission,'promoted':promoted,'new_memories':len(new),'selected_qids':sorted(targets),'paired_candidate_delta':s.paired(shadow,candidate,allq,SEED+100,OUT/'net_pair.json'),'F0':s.paired(shadow,candidate,f0,SEED+200,OUT/'F0_pair.json'),'S0':s.paired(shadow,candidate,s0,SEED+300,OUT/'S0_pair.json'),'targets':s.paired(shadow,candidate,targets,SEED+400,OUT/'targets_pair.json'),'S0_context':s.m.retrieval_context_audit(shadow,candidate,s0),'memory_hash':s.sig(committed),'memory_count':len(committed)}
 s.save(OUT/'v0'/'decision.json',decision)
 terminal=candidate if promoted else evaluate('terminal',committed,qa,configs,embed)
 s.save(OUT/'v0'/'terminal_summary.json',{'memory_hash':s.sig(committed),'mean_f1':statistics.mean(r['f1'] for r in terminal),'meta_pair':s.paired(shadow,terminal,allq,SEED+900,OUT/'terminal_pair.json'),'last_candidate_used':promoted})
 s.status(status='completed',scope='v0_only_no_controls_or_search')
if __name__=='__main__':
 try:main()
 except BaseException as e:
  s.save(OUT/'status.json',{'status':'incomplete','error':type(e).__name__+': '+str(e),'time':time.time()});raise
