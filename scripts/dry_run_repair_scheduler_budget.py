"""Four-arm planning only, using historical features and synthetic prior fixtures.
No API calls, no QA outcomes, no OPE, no learning comparison.
"""
from pathlib import Path
from collections import Counter
import ast,copy,hashlib,json,math,subprocess
from repair_scheduler_policy import Policy
from repair_scheduler_budget import pack,plan,AttemptLedger,digest
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'exp/locomo/qwen3.6-flash/repair_scheduler_budget_dryrun_20260907'
H=ROOT/'exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/seed_20260903/memory_evolution/EvolveMem2'
FEATURES=ROOT/'exp/locomo/qwen3.6-flash/repair_scheduler_spec_20260907/feature_rows.json'
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def dump(name,x):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def replay_old_packing(loc,batch_size=8):
 # Independent transcription of historical sg_scoped_additions packing; no model import.
 by={}
 for r in sorted(loc,key=lambda r:str(r['qid'])):
  for sid in r['selected_session_ids']:by.setdefault(sid,[]).append({'qid':r['qid'],'question':r['question'],'evidence_ids':[]})
 return [{'task_id':f'{sid}::batch_{i//batch_size:03d}','session_id':sid,'targets':ts[i:i+batch_size]}
  for sid,ts in sorted(by.items()) for i in range(0,len(ts),batch_size)]
def telemetry(path):
 rs=rows(path)
 return {'logical_calls':len(rs),'provider_attempts':sum(int(r['attempts']) for r in rs),
  'successful_logical_calls':sum(bool(r['success']) for r in rs),
  'prompt_tokens_reported':sum(int(r.get('prompt_tokens') or 0) for r in rs),
  'completion_tokens_reported':sum(int(r.get('completion_tokens') or 0) for r in rs),
  'boundary':'Historical aggregate telemetry only. Failed-attempt tokens may not be reported. Not the cost of the selected subset.'}
def mock_execute(n_locator,tasks):
 # One provider attempt succeeds except a deterministic retry/lost-response fixture.
 l=AttemptLedger({'repair':3*n_locator+9*len(tasks),'evaluation':0})
 for i in range(n_locator):
  tid=f'locator_{i}';l.reserve(tid,'repair',3);a=l.start_attempt(tid);l.finish_attempt(a,'success',100,10);l.close(tid)
 for i,t in enumerate(tasks):
  tid=t['task_id'];l.reserve(tid,'repair',9)
  if i%11==0:
   a=l.start_attempt(tid);l.finish_attempt(a,'lost_response')
  a=l.start_attempt(tid);l.finish_attempt(a,'success',200,20);l.close(tid)
 return {'simulation_only':True,'tokens':'Artificial constants; not model usage','ledger':l.snapshot()}
def main():
 OUT.mkdir(parents=True,exist_ok=True);features=json.loads(FEATURES.read_text());sources={str(FEATURES.relative_to(ROOT)):hashlib.sha256(FEATURES.read_bytes()).hexdigest()}
 summary=[];parity=[];costs=[];states=[]
 groups=sorted({r['group'] for r in features if not r['group'].endswith('|missing')})
 prior={g:[1.+i%3,1.] for i,g in enumerate(groups)}
 dump('synthetic_prior_fixture.json',{'simulation_only':True,'not_R1_posterior':True,'p0':.5,'counts':prior})
 for n in range(1,5):
  d=H/f'round_{n}_sg_scoped';lp=d/'locator/results.jsonl';bp=d/'extraction/batch_results.jsonl'
  loc=rows(lp);lm={r['qid']:r for r in loc};old=rows(bp)
  for p in [lp,bp,d/'locator/api_calls.jsonl',d/'extraction/api_calls.jsonl']:
   sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
  allc=[{'qid':r['qid'],'question':r['question'],'session_ids':r['selected_session_ids']} for r in loc]
  packed=pack(allc);expected=replay_old_packing(loc);assert packed==expected
  oldmap={r['task_id']:r['target_qids'] for r in old}
  assert {t['task_id']:sorted(x['qid'] for x in t['targets']) for t in packed}==oldmap
  parity.append({'round':n,'full_historical_batches':len(old),'exact_old_packing_and_target_membership_match':True})
  fs=[r for r in features if r['round']==n];candidates=[{'qid':r['qid'],'question':lm[r['qid']]['question'],
   'session_ids':lm[r['qid']]['selected_session_ids'],'group':r['group'],'prior_target_occurrences_proxy':r['prior_target_occurrences']} for r in fs]
  full=len(pack(candidates));cap=full//2
  frozen=Policy(.5,frozen=True,counts=copy.deepcopy(prior));online=Policy(.5,counts=copy.deepcopy(prior))
  perarm={}
  for arm in ['random','fewest_target_occurrences_proxy','frozen_fixture','online_no_feedback_fixture']:
   pol=online if arm.startswith('online') else frozen
   cs=[dict(c,score=(0. if arm=='random' else -c['prior_target_occurrences_proxy'] if arm.startswith('fewest') else pol.score(c['group']))) for c in candidates]
   result=plan(cs,cap,20260907+n,1. if arm=='random' else .2)
   result.update(arm=arm,round=n,mechanical_only=True,common_historical_pool=True,posterior_source='synthetic fixture, not observed feedback')
   dump(f'round_{n}/{arm}_plan.json',result);mock=mock_execute(len(cs),result['tasks']);dump(f'round_{n}/{arm}_mock_calls.json',mock)
   perarm[arm]=result
   summary.append({'round':n,'arm':arm,'candidate_qids':len(cs),'full_noncat5_batches':full,'half_batch_cap':cap,
    'selected_qids':len(result['selected_qids']),'selected_batches':len(result['tasks']),'unused_batch_slots':result['unused_batch_slots'],
    'locator_nominal_calls_if_fresh':len(cs),'extraction_nominal_calls_if_no_retry':len(result['tasks']),
    'worst_case_repair_attempt_cap':3*len(cs)+9*cap,
    'no_retry_locator_plus_extraction_ratio_to_full':(len(cs)+len(result['tasks']))/(len(cs)+full),
    'actual_new_api_calls':0,'qa_gain':None})
  assert perarm['frozen_fixture']['selected_qids']==perarm['online_no_feedback_fixture']['selected_qids']
  states.append({'round':n,'frozen_online_same_without_feedback':True,'initial_count_hash':digest(prior),'post_count_hash':digest(online.counts),'updated_with_historical_outcomes':False})
  costs.append({'round':n,'locator':telemetry(d/'locator/api_calls.jsonl'),'extraction':telemetry(d/'extraction/api_calls.jsonl')})
 dump('packing_parity.json',parity);dump('historical_call_inventory.json',costs);dump('state_checks.json',states);dump('source_hashes.json',sources)
 dump('summary.json',{'status':'mechanical_dry_run_only','new_experiment_api_calls':0,'arms':summary,
  'no_learning_inference':'Historical pools are replayed unchanged; synthetic priors; no branch memory evolution or reward feedback. Frozen=online here is a control invariant, not null learning evidence.'})
 r=subprocess.run([str(ROOT/'.venv/bin/python'),'-m','unittest','discover','-s','tests','-p','test_repair_scheduler*.py','-v'],cwd=ROOT,capture_output=True,text=True)
 dump('tests.json',{'command':r.args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr});assert r.returncode==0
 print(json.dumps({'rows':len(summary),'packing_checks':len(parity),'tests_exit_code':r.returncode,'summary':summary},ensure_ascii=False))
if __name__=='__main__':main()
