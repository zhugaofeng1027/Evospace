"""Offline recipe audit. Does not execute repair or provider calls."""
import json,statistics
from pathlib import Path
from qa300_selection_rules import t0_targets
from evolvemem.layer_metrics import answer_token_coverage
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'exp/locomo/qwen3.6-flash/qa300_selection_20260908'
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def matches(policy,d,coverage_key='target_coverage'):
 n=d['targets'];out=[]
 # Skip already-active coordinates; zero targets do not satisfy 0 >= .3*0.
 if policy['T']==0 and d[coverage_key] is not None and d[coverage_key]<.5:out.append(('targets_starved',{'T':1}))
 if policy['A']==0 and d['admission_label'] in ('REJECTED','SOFT_ADOPT') and abs(d['admission_delta'])<2*d['sigma_pass']:out.append(('stale_gate',{'A':1}))
 if policy['I']==0 and (d['exposures']>0 or d['s0_delta']<-d['sigma_pass']):out.append(('collateral',{'I':1}))
 if policy['E']==0 and n>0 and d['no_answer_in_new_memory']>=.3*n:out.append(('extraction_gap',{'E':1}))
 if policy['L']==0 and policy['E']==1 and n>0 and d['answer_in_memory_not_context']>=.3*n:out.append(('localization_gap',{'L':1}))
 if policy['K']==0 and d['committed'] and d['committed_gain']>=.01 and d['remaining_targets']>=20:out.append(('residual',{'K':1}))
 if policy['T']==1 and d['budget_bound'] is not None and d['budget_bound']>0:out.append(('budget_bound',{'T':2}))
 return out

def diagnose(arm,sigma):
 p=RUN/arm/'round_1';d=read(p/'decision.json');a=rows(RUN/arm/'round_1_shadow/query_results.jsonl');b=rows(RUN/arm/'round_1_candidate/query_results.jsonl');f0=set(read(ROOT/'refine-logs/strategy_smoke_qa300_20260907/qa300_qids.json')['F0']);eligible=[r for r in a if r['qid'] in f0 and r['f1']==0];base=read(ROOT/'refine-logs/strategy_smoke_qa300_20260907/inputs/M0.json');t0,provenance=t0_targets(eligible,base);new=read(p/'repair/new_memories.json');bm={r['qid']:r for r in b};selected=d['selected_qids'];details=[]
 for q in selected:
  row=bm[q];conv=q.rsplit('-',1)[0];visible=[m for m in new if str(m.get('session_id','')).split('::')[0]==conv and (not m.get('target_qids') or q in m['target_qids'])];coverage=max([answer_token_coverage(row['reference'],m.get('content','')) for m in visible],default=0.);lm=row['trajectory']['layer_metrics'];details.append({'qid':q,'new_memory_answer_token_coverage':coverage,'new_answer_proxy':coverage>=.75,'whole_bank_answer_proxy':lm['answer_in_memory'],'context_answer_proxy':lm['answer_in_context']})
 decision_ad=d['admission'];committed=rows(p/'committed_rows.jsonl')
 diag={'eligible':len(eligible),'targets':len(selected),'target_coverage':len(selected)/len(eligible) if eligible else None,'t0_diagnostic_coverage':len(t0)/len(eligible) if eligible else None,'t0_diagnostic_qids':[r['qid'] for r in t0],'admission_label':decision_ad.get('label','UNLABELED'),'admission_delta':decision_ad.get('delta',d['net']['mean_delta_f1']),'sigma_pass':sigma,'exposures':d['exposure']['non_target_scoped_memory_exposures'],'s0_delta':d['S0']['mean_delta_f1'],'no_answer_in_new_memory':sum(not r['new_answer_proxy'] for r in details),'no_answer_in_whole_memory':sum(not r['whole_bank_answer_proxy'] for r in details),'answer_in_memory_not_context':sum(r['whole_bank_answer_proxy'] and not r['context_answer_proxy'] for r in details),'committed':d['promoted'],'committed_gain':d['net']['mean_delta_f1'] if d['promoted'] else 0.,'remaining_targets':sum(r['qid'] in f0 and r['f1']==0 for r in committed),'budget_bound':None,'budget_bound_reason':'not recorded as target truncation by native path; unknown not imputed zero','per_target':details}
 return diag

def main():
 out=ROOT/'refine-logs/strategy_cookbook_review_20260908';means=[]
 for f in RUN.glob('*/*/memory_identity.json'):
  if read(f).get('sha256')=='6bf7329a13e5bec7fe1510940720d2a7cc17e5a1e2cbcd58c2897f0121ae6289':means.append({'path':str(f.relative_to(ROOT)),'mean_f1':statistics.mean(r['f1'] for r in rows(f.parent/'query_results.jsonl'))})
 sigma=statistics.stdev(r['mean_f1'] for r in means);policy=dict(T=0,L=0,E=0,I=0,A=0,K=0);d=diagnose('v0',sigma)
 result={'new_api_calls':0,'sigma_pass':sigma,'sigma_sources':means,'diagnosis_v0':d,'literal_recipe_matches':matches(policy,d),'proposed_diagnostic_coverage_matches':matches(policy,d,'t0_diagnostic_coverage'),'not_a_policy_search':True,'not_a_prediction_of_acceptance':True}
 (out/'AUDIT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['sigma_sources','diagnosis_v0']},ensure_ascii=False));print(json.dumps({k:v for k,v in d.items() if k!='per_target'},ensure_ascii=False))
if __name__=='__main__':main()
