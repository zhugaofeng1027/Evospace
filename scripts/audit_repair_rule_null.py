#!/usr/bin/env python3
"""Offline influence audit and complete historical target-case export. No API."""
from pathlib import Path
from collections import Counter,defaultdict
import difflib,hashlib,json,math,statistics
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'exp/locomo/qwen3.6-flash/repair_rule_transfer_pilot_20260906_v2'
OUT=P/'null_audit'
H=ROOT/'exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/seed_20260903/memory_evolution/EvolveMem2'
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def write_rows(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in x))
def sig(m):return (m.get('content'),m.get('session_id'),tuple(m.get('dia_ids') or []))
def direction(d):return 'improved' if d>1e-12 else 'harmed' if d< -1e-12 else 'tied'
def exact_sign(w,l):
 n=w+l
 return {'wins':w,'losses':l,'discordant':n,'one_sided_p_improvement':sum(math.comb(n,k) for k in range(w,n+1))/2**n if n else 1.0,
 'two_sided_p':min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n) if n else 1.}
a=read(P/'scored_answers.json');gold=read(P/'scoring_gold.json');qids=sorted(gold);arms=sorted({x['arm'] for x in a})
by={(q,arm):[x for x in a if x['qid']==q and x['arm']==arm] for q in qids for arm in arms}
means={k:statistics.mean(x['f1'] for x in v) for k,v in by.items()}
comparisons={};per_query=[]
for control in ['original','static','reflection','no_patch']:
 ds={q:means[q,'operators']-means[q,control] for q in qids};cnt=Counter(direction(v) for v in ds.values())
 comparisons[control]={**exact_sign(cnt['improved'],cnt['harmed']),'ties':cnt['tied'],'mean_delta':statistics.mean(ds.values()),
 'leave_one_conversation_out':{c:statistics.mean(v for q,v in ds.items() if q.rsplit('-',1)[0]!=c) for c in sorted({q.rsplit('-',1)[0] for q in qids})},
 'leave_one_query_out':{q:statistics.mean(v for k,v in ds.items() if k!=q) for q in qids}}
for q in qids:
 per_query.append({'qid':q,'category':gold[q]['category'],'original':means[q,'original'],'operators':means[q,'operators'],
 'delta':means[q,'operators']-means[q,'original'],'direction':direction(means[q,'operators']-means[q,'original']),
 'same_prediction_vectors':tuple(x['prediction'] for x in sorted(by[q,'original'],key=lambda x:x['replicate']))==tuple(x['prediction'] for x in sorted(by[q,'operators'],key=lambda x:x['replicate']))})
summary={'verdict':'null_no_positive_evidence_of_learning','comparisons':comparisons,
 'original_comparison_cat3':dict(Counter(x['direction'] for x in per_query if x['category']==3)),
 'repeat_consistency':{arm:{'same_f1':sum(len({x['f1'] for x in by[q,arm]})==1 for q in qids),'same_prediction_text':sum(len({x['prediction'] for x in by[q,arm]})==1 for q in qids)} for arm in arms},
 'identical_prediction_vectors_operators_original':sum(x['same_prediction_vectors'] for x in per_query),
 'different_patch_bundles':sum(read(P/'patches'/f'{q}_operators.json')['patch_sha256']!=read(P/'patches'/f'{q}_original.json')['patch_sha256'] for q in qids),
 'statistical_boundary':'Post-hoc exact sign tests are descriptive; query independence is not guaranteed within conversations. Null is failure to demonstrate gain, not equivalence or proof of no learnable mechanism.'}
dump(OUT/'summary.json',summary);dump(OUT/'per_query.json',per_query)
dump(OUT/'sweden_case.json',{'qid':'conv-26-11','interpretation':'operators adds an extra source-supported entry from D4:3; not a pure same-evidence rewording comparison',
 'original':read(P/'patches/conv-26-11_original.json'),'operators':read(P/'patches/conv-26-11_operators.json'),
 'answers':[x for x in a if x['qid']=='conv-26-11']})
# Export every historical target, including ties. No model-made taxonomy claims.
raw_data=read(ROOT/'data/locomo10.json');turns={}
for conv in raw_data:
 for session,items in conv['conversation'].items():
  if isinstance(items,list) and session.startswith('session_'):
   turns[f"{conv['sample_id']}::{session}"]={t.get('dia_id'):t for t in items}
corpus=[];round_counts={};inputs=[]
for n in range(1,5):
 paths={k:H/f'round_{n}_{suffix}'/name for k,suffix,name in [
  ('before','no_change_shadow','query_results.jsonl'),('after','candidate','query_results.jsonl'),
  ('targets','sg_scoped','targets.jsonl'),('patches','sg_scoped','new_memories.json')]}
 targets=rows(paths['targets']);before={x['qid']:x for x in rows(paths['before'])};after={x['qid']:x for x in rows(paths['after'])};patches=read(paths['patches'])
 for key,path in paths.items():
  inputs.append({'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
  vals=([before[t['qid']] for t in targets] if key=='before' else [after[t['qid']] for t in targets] if key=='after' else targets if key=='targets' else patches)
  # These exports preserve all fields of all contributing rows; unused non-target
  # rows of historical full-benchmark logs are not input to this target-only audit.
  write_rows(OUT/'historical_inputs'/f'round_{n}_{key}.jsonl',vals)
 cnt=Counter()
 for t in targets:
  q=t['qid'];b=before[q];c=after[q];delta=c['f1']-b['f1'];outcome=direction(delta);cnt[outcome]+=1
  bundle=[p for p in patches if q in p.get('target_qids',[])]
  old=b['trajectory']['retrieval']['final_retrieved'];new=c['trajectory']['retrieval']['final_retrieved'];newsigs={sig(x) for x in new}
  exposed=[p for p in bundle if sig(p) in newsigs]
  cited=[{'session_id':p['session_id'],'dia_id':di,'turn':turns.get(p['session_id'],{}).get(di)} for p in bundle for di in p.get('dia_ids',[])]
  contextdiff=list(difflib.unified_diff([x.get('content','') for x in old],[x.get('content','') for x in new],fromfile='shadow_context',tofile='candidate_context',lineterm=''))
  corpus.append({'case_id':f'R{n}:{q}','round':n,'qid':q,'category':t['category'],'question':t['question'],'reference':b['reference'],
   'source_failure_layer':t['source_failure_layer'],'before_prediction':b['prediction'],'after_prediction':c['prediction'],
   'before_f1':b['f1'],'after_f1':c['f1'],'delta_f1':delta,'outcome':outcome,
   'proposed_bundle':bundle,'exposed_bundle':exposed,'cited_source_turns':cited,'retrieved_context_diff':contextdiff,
   'failure_type':None,'failure_type_status':'unannotated; pipeline layer/category is not repair taxonomy',
   'semantic_harm_verified':False,'credit_level':'bundle association; not isolated operation causality',
   'eligible_for_contrast_review':bool(exposed),'minimal_memory_edit_pair':None})
 round_counts[str(n)]=dict(cnt)
write_rows(OUT/'historical_target_cases.jsonl',corpus)
write_rows(OUT/'historical_harmed_targets.jsonl',[c for c in corpus if c['outcome']=='harmed'])
dump(OUT/'historical_inventory.json',{'round_counts':round_counts,'all_target_occurrences':len(corpus),
 'harm_occurrences':sum(c['outcome']=='harmed' for c in corpus),'unique_harmed_qids':len({c['qid'] for c in corpus if c['outcome']=='harmed'}),
 'harmed_with_new_bundle_exposed':sum(c['outcome']=='harmed' and bool(c['exposed_bundle']) for c in corpus),
 'complete_original_row_exports':'historical_inputs; contains all target rows, not unrelated non-target historical questions','sources':inputs,
 'note':'No fabricated same-type pairing. Semantic cause and minimal-edit matching require review before examples qualify.'})
print(json.dumps({'original':comparisons['original'],'historical_round_counts':round_counts,'harm_total':sum(c['outcome']=='harmed' for c in corpus)},ensure_ascii=False))
