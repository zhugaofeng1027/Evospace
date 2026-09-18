"""Independently recompute feasible costs from session counts, not pack()."""
from pathlib import Path
from collections import Counter
import hashlib,json,math
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'exp/locomo/qwen3.6-flash/repair_scheduler_budget_dryrun_20260907'
H=ROOT/'exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/seed_20260903/memory_evolution/EvolveMem2'
def main():
 slots=0
 for p in sorted(OUT.glob('round_*/*_plan.json')):
  r=json.loads(p.read_text());n=r['round'];lm={x['qid']:x for x in map(json.loads,(H/f'round_{n}_sg_scoped/locator/results.jsonl').read_text().splitlines())}
  selected=[];count=Counter()
  for t in r['trace']:
   costs={}
   for q in t['candidate_total_batch_costs']:
    c=count+Counter(lm[q]['selected_session_ids']);costs[q]=sum(math.ceil(v/8) for v in c.values())
   assert costs==t['candidate_total_batch_costs']
   feasible={q for q,v in costs.items() if v<=r['batch_cap']};assert feasible==set(t['feasible_qids'])
   best=max(t['scores'].values());ties={q for q,s in t['scores'].items() if s==best}
   for q in feasible:
    expected=r['epsilon']/len(feasible)+(1-r['epsilon'])*(q in ties)/len(ties)
    assert abs(expected-t['conditional_probabilities'][q])<1e-12
   q=t['selected_qid'];assert q in feasible and q not in selected;selected.append(q);count.update(lm[q]['selected_session_ids']);slots+=1
  assert selected==r['selected_qids'];assert sum(math.ceil(v/8) for v in count.values())==len(r['tasks'])
  for q in r['unselected_qids']:
   c=count+Counter(lm[q]['selected_session_ids']);assert sum(math.ceil(v/8) for v in c.values())>r['batch_cap']
 for p in OUT.glob('round_*/*_mock_calls.json'):
  l=json.loads(p.read_text())['ledger']
  for bucket,cap in l['caps'].items():
   spent=sum(a['bucket']==bucket for a in l['attempts'].values());assert spent==l['buckets'][bucket]['attempts_spent'];assert spent<=cap
 for rel,expected in json.loads((OUT/'source_hashes.json').read_text()).items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==expected
 result={'status':'passed','plans':16,'independently_checked_slots':slots,'checks':['session-count cost and feasible set','epsilon probabilities','no replacement','maximal stop','provider attempts charged','historical input hashes'],'semantic_or_qa_evaluation':False}
 (OUT/'independent_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
