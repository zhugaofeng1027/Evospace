"""Three predeclared QA300 development comparisons; full-run processes untouched."""
import copy,json,hashlib,statistics,random
from pathlib import Path
from dataclasses import asdict
import run_strategy_smoke_qa300_r2 as s
from frozen_intent_plan import FrozenIntentEngine
from qa300_selection_rules import ACTIONS,t0_targets,select_move
from repair_strategy_config import RepairStrategy
from guided_safety import lower_bound,decide
ROOT=s.ROOT;OUT=ROOT/'exp/locomo/qwen3.6-flash/qa300_selection_20260908';SEED=20260910

def corrected(a,b,ids,seed,path,prior=None):
 aa={r['qid']:r['f1'] for r in a};bb={r['qid']:r['f1'] for r in b};delta={q:bb[q]-aa[q] for q in sorted(ids)};pairs=[delta] if prior is None else [prior,delta]
 result=lower_bound(pairs,seed);rng=random.Random(seed);n=len(result['blocks']);indices=[[rng.randrange(n) for _ in range(n)] for _ in range(result['draws'])]
 s.save(path,{'replicate_deltas':pairs,'statistics':result,'bootstrap_indices':indices});return result,delta

def run_strategy(name,policy,base,baseline,qa,configs,embed,sessions,f0,s0,allq):
 summary=OUT/name/'strategy_result.json'
 if summary.exists():return s.read(summary)
 mem=copy.deepcopy(base);prev=baseline;first=None;union=set();added=[];last_hash=None
 for n in range(1,4 if policy.K else 2):
  d=OUT/name/f'round_{n}';path=d/'decision.json'
  if path.exists():
   dec=s.read(path);mem=s.read(d/'committed_memories.json');prev=s.jr(d/'committed_rows.jsonl');first=first or s.jr(OUT/name/'round_1_shadow/query_results.jsonl');last_hash=dec['candidate_hash'];union.update(dec['selected_qids'])
   if dec['promoted']:added.extend(s.read(d/'repair/new_memories.json'))
   if dec['continue']:continue
   break
  shadow=s.evaluate(name,n,'shadow',mem,qa,configs,embed,bool(policy.I));first=first or shadow
  eligible=[r for r in shadow if r['qid'] in f0 and r['f1']==0]
  if policy.L:
   selected,diagnosis=t0_targets(eligible,mem);s.save(d/'T0_composition.json',diagnosis)
   new,targets=s.sg(d/'repair',selected,mem,sessions,n)
  else:
   new=s.native(d/'repair',eligible,mem,sessions);targets={r['qid'] for r in eligible}
  union.update(targets);candidate_mem=mem+new;last_hash=s.sig(candidate_mem)
  candidate=s.evaluate(name,n,'candidate',candidate_mem,qa,configs,embed,bool(policy.I))
  net=s.paired(shadow,candidate,allq,SEED+100+n,d/'net_pair.json');target=s.paired(shadow,candidate,targets,SEED+200+n,d/'target_pair.json');safe=s.paired(shadow,candidate,s0,SEED+300+n,d/'S0_pair.json');nt=s.paired(shadow,candidate,allq-targets,SEED+400+n,d/'non_target_pair.json');ctx=s.m.retrieval_context_audit(shadow,candidate,allq-targets);ex=s.scoped_exposure_audit(candidate,new,targets);trans=s.m.answer_context_transitions(shadow,candidate,targets)
  if policy.A:
   promoted=s.paired_admission(additions=len(new),net_ci_low=net['conversation_block_bootstrap_95_ci'][0],gained_context=trans.get('false->true',0),lost_context=trans.get('true->false',0),scoped=bool(policy.I),unauthorized_exposures=ex['non_target_scoped_memory_exposures'],non_target_context_changes=ctx['ordered_context_changes'],non_target_ci_high=nt['conversation_block_bootstrap_95_ci'][1]);ad={'committed':promoted}
  else:ad=s.host_admission(statistics.mean(r['f1'] for r in candidate),statistics.mean(r['f1'] for r in prev));promoted=ad['committed']
  if promoted:mem=candidate_mem;prev=candidate;added.extend(new)
  else:prev=shadow
  cont=s.should_continue(policy,promoted,net['mean_delta_f1'],*net['conversation_block_bootstrap_95_ci'],n)
  s.save(d/'committed_memories.json',mem);s.m.write_jsonl(d/'committed_rows.jsonl',prev)
  s.save(path,{'strategy':asdict(policy),'round':n,'promoted':promoted,'admission':ad,'continue':cont,'candidate_hash':last_hash,'committed_hash':s.sig(mem),'selected_qids':sorted(targets),'net':net,'target':target,'F0':s.paired(shadow,candidate,f0,SEED+500+n,d/'F0_pair.json'),'S0':safe,'non_target':nt,'exposure':ex,'context':ctx,'transitions':trans})
  if not cont:break
 terminal=prev if s.sig(mem)==last_hash else s.evaluate(name,0,'terminal',mem,qa,configs,embed,bool(policy.I))
 s.save(OUT/name/'terminal_memories.json',mem);s.save(OUT/name/'committed_additions.json',added)
 result={'name':name,'strategy':asdict(policy),'terminal_hash':s.sig(mem),'terminal_F1':statistics.mean(r['f1'] for r in terminal),'target_union':sorted(union),'last_candidate_is_terminal':s.sig(mem)==last_hash,'memory_count':len(mem),'rounds':n}
 s.save(summary,result);return result

def compare(name,policy,v0,base,qa,configs,embed,allq,s0):
 d=OUT/'meta'/name;decision=d/'decision.json'
 if decision.exists():return s.read(decision)
 initial=s.read(OUT/'v0/terminal_memories.json');candidate_mem=s.read(OUT/name/'terminal_memories.json')
 a=s.evaluate('meta_'+name,0,'reference',initial,qa,configs,embed,False);b=s.evaluate('meta_'+name,0,'candidate',candidate_mem,qa,configs,embed,bool(policy.I));m0=s.evaluate('meta_'+name,0,'M0',base,qa,configs,embed,bool(policy.I))
 gain,_=corrected(a,b,allq,SEED+701,d/'gain_corrected.json');safe,prior=corrected(m0,b,s0,SEED+702,d/'S0_look1.json');safety_state=decide(safe['lower'],1)
 added=s.read(OUT/name/'committed_additions.json');targets=set(s.read(OUT/name/'strategy_result.json')['target_union']);ex=s.scoped_exposure_audit(b,added,targets);zero=(not policy.I or ex['non_target_scoped_memory_exposures']==0);repeat=False
 if gain['lower']>0 and zero and safety_state=='REPEAT_ONCE':
  repeat=True;rm=s.evaluate('meta_'+name,1,'safety_M0',base,qa,configs,embed,bool(policy.I));rc=s.evaluate('meta_'+name,1,'safety_candidate',candidate_mem,qa,configs,embed,bool(policy.I));safe,_=corrected(rm,rc,s0,SEED+703,d/'S0_look2.json',prior);safety_state=decide(safe['lower'],2)
  ex2=s.scoped_exposure_audit(rc,added,targets);zero=zero and (not policy.I or ex2['non_target_scoped_memory_exposures']==0);s.save(d/'look2_exposure.json',ex2)
 accepted=select_move(gain['lower'],safety_state,zero)
 result={'action':name,'proposed_from':'v0','candidate_policy':asdict(policy),'gain_corrected':gain,'S0_final':safe,'safety_state':safety_state,'repeat_executed':repeat,'zero_exposure_requirement_pass':zero,'exposure':ex,'accepted':accepted,'main_incumbent_updated':name=='bundle_LEI' and accepted,'structurally_identical_terminal':s.sig(initial)==s.sig(candidate_mem),'gain95':s.paired(a,b,allq,SEED+710,d/'gain95.json'),'S0_95':s.paired(m0,b,s0,SEED+711,d/'S0_95.json')}
 for cat,ids in [('Cat5',{r['qid'] for r in m0 if int(r['category'])==5}&s0),('without_Cat5',{r['qid'] for r in m0 if int(r['category'])!=5}&s0)]:result['S0_'+cat]=s.paired(m0,b,ids,SEED+712,d/('S0_'+cat+'.json'))
 s.save(decision,result);return result

def main():
 s.OUT=OUT;s.SEED=SEED;s.m.OUT=OUT;s.m.SEED=SEED;s.m.MODEL='qwen3.6-flash';s.m.make_tracked_llm_call=s.factory
 for rel,h in s.read(OUT/'freeze_manifest.json').items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h,rel
 q=s.read(s.PRE/'qa300_qids.json');allq=set(q['qids']);f0=set(q['F0']);s0=set(q['S0']);base=s.read(s.PRE/'inputs/M0.json')
 sessions,qa=s._merge_samples_for_evolution(s.LoCoMoAdapter().load(str(s.m.DATA)));qa=sorted([q for q in qa if s.m.qid_of(q) in allq],key=s.m.qid_of);cfg=s.read(s.PRE/'inputs/public_start.json')['frozen_config'];configs={s.m.qid_of(q):cfg for q in qa}
 s.status(status='running',stage='planning');s.build_plans(qa,cfg);s.m.EvolutionEngine=FrozenIntentEngine;embed=s.SentenceTransformer(str(s.m.EMBED),device='cpu')
 baseline=s.evaluate('shared',0,'baseline',base,qa,configs,embed,False);v0=run_strategy('v0',RepairStrategy(),base,baseline,qa,configs,embed,sessions,f0,s0,allq);incumbent='v0';trace=[]
 for name,policy in ACTIONS.items():
  run_strategy(name,policy,base,baseline,qa,configs,embed,sessions,f0,s0,allq)
  result=compare(name,policy,v0,base,qa,configs,embed,allq,s0)
  if result['main_incumbent_updated']:incumbent=name
  trace.append(result);s.save(OUT/'search_state.json',{'main_incumbent':incumbent,'completed_actions':[r['action'] for r in trace],'trace':trace,'scope':'development_only_not_multistep_learning'})
 s.status(status='completed',scope='QA300_three_actions_only')
if __name__=='__main__':
 try:main()
 except BaseException as e:
  s.save(OUT/'status.json',{'status':'incomplete','error':type(e).__name__+': '+str(e)});raise
