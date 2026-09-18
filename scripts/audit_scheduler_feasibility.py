"""Historical feature/cost inventory, not policy evaluation. Zero API calls."""
from pathlib import Path
from collections import Counter
import hashlib,json,statistics
from repair_scheduler_policy import locator_margin,group,Policy,select
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'exp/locomo/qwen3.6-flash/repair_scheduler_spec_20260907'
H=ROOT/'exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/seed_20260903/memory_evolution/EvolveMem2'
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def dump(name,x):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
 OUT.mkdir(parents=True,exist_ok=True);inputs={};rounds=[];r1=[];attempts=Counter();feature_rows=[]
 for n in range(1,5):
  d=H/f'round_{n}_sg_scoped'
  paths={k:d/p for k,p in [('targets','targets.jsonl'),('locator','locator/results.jsonl'),('batches','extraction/batch_results.jsonl')]}
  for p in paths.values():inputs[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
  ts=rows(paths['targets']);loc={r['qid']:r for r in rows(paths['locator'])};bs=rows(paths['batches'])
  eligible=[t for t in ts if t['category'] in [1,2,3,4]]
  margins=[locator_margin(loc[t['qid']]) for t in eligible]
  if n==1:r1=[x for x in margins if x is not None]
  for t,margin in zip(eligible,margins):
   feature_rows.append({'round':n,'qid':t['qid'],'source_f1':t['source_f1'],'layer':t.get('source_failure_layer'),'category':t['category'],
    'margin':margin,'prior_target_occurrences':attempts[t['qid']], 'assignment_type':loc[t['qid']]['assignment_type']})
   attempts[t['qid']]+=1
  rounds.append({'round':n,'all_targets':len(ts),'noncat5_targets':len(eligible),'source_f1_values':dict(Counter(str(t['source_f1']) for t in eligible)),
   'locator_assignments':dict(Counter(loc[t['qid']]['assignment_type'] for t in eligible)),
   'valid_margin_count':sum(x is not None for x in margins),'missing_invalid_margin_count':sum(x is None for x in margins),
   'margin_min':min(x for x in margins if x is not None),'margin_max':max(x for x in margins if x is not None),
   'unique_margin_count':len({x for x in margins if x is not None}),
   'all_category_extraction_batches':len(bs),'batch_target_count_histogram':dict(Counter(str(len(b['target_qids'])) for b in bs))})
 threshold=statistics.median(r1)
 for r in feature_rows:r['group']=group(r['layer'],r['category'],r['margin'],threshold)
 dump('feature_rows.json',feature_rows);dump('source_hashes.json',inputs)
 dump('feasibility.json',{'new_experiment_api_calls':0,'historical_seed':20260903,'rounds':rounds,
  'r1_median_margin_threshold':threshold,'r1_group_counts':dict(Counter(r['group'] for r in feature_rows if r['round']==1)),
  'margin_interpretation':'LLM self-reported score difference; not calibrated confidence. Schema lacks defined scale; observed validity does not fix construct validity.',
  'attempts_interpretation':'Prior targeting occurrences only, not verified successful API attempts.',
  'evaluation_status':'No historical selection reward replay, no OPE estimate, no fresh QA'})
 # Mechanical demo only; no empirical reward enters this example.
 c=[{'qid':str(i),'score':.5 if i<3 else .2} for i in range(6)]
 dump('synthetic_selection_trace.json',{'simulation_only':True,'seed':20260907,'epsilon':.2,'trace':select(c,3,20260907)})
 print(json.dumps({'threshold':threshold,'rounds':rounds},ensure_ascii=False))
if __name__=='__main__':main()
