#!/usr/bin/env python3
"""Validate and merge disjoint Codex preliminary reviews; no semantic auto-labeling."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'exp/locomo/qwen3.6-flash/repair_rule_bounded_gate_20260906'
QUAL=ROOT/'exp/locomo/qwen3.6-flash/repair_rule_qualification_20260906'
def read(p):return json.loads(p.read_text())
def write(name,x):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
 pool=read(QUAL/'p1_candidate_pool.json');poolmap={q['qid']:q for q in pool}
 availability={q['qid']:q for q in read(QUAL/'p1_source_availability.json')}
 turns={}
 for c in read(ROOT/'data/locomo10.json'):
  for sid,items in c['conversation'].items():
   if sid.startswith('session_') and isinstance(items,list):
    for t in items:
     turns[c['sample_id'],t['dia_id']]={'session_id':c['sample_id']+'::'+sid,'session_date':c['conversation'].get(sid+'_date_time'),'turn':t}
 merged={};trace_hashes={};assigned=set()
 for part in ['a','b']:
  p=OUT/f'source_review_trace_part_{part}.json';trace=read(p)
  assert trace['review_status'] not in ['in_progress','pending','incomplete'], trace['review_status']
  trace_hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
  for path,expected in trace['input_sha256'].items():
   inputpath=ROOT/path if path.startswith(('data/','scripts/')) else QUAL/path
   assert hashlib.sha256(inputpath.read_bytes()).hexdigest()==expected, path
  scope=set(trace['scope']['assigned_sample_ids']);assert not assigned & scope;assigned |= scope
  for batch in trace['reviewed_batches']:
   reviewed=set(batch['selected_unique_session_ids_read_in_full_with_dates']);assert batch['sample_id'] in scope
   assert len(batch['decisions'])==batch['query_count']
   for decision in batch['decisions']:
    qid=decision['qid'];assert qid in poolmap and qid not in merged
    q=poolmap[qid];assert q['sample_id']==batch['sample_id']
    assert set(q['source_session_ids'])<=reviewed
    assert decision['label'] in ['sufficient','insufficient','ambiguous','reference_conflict','modality_missing']
    assert decision['rationale'].strip()
    citations=[]
    for modality,key in [('text','supporting_text_turn_ids'),('caption','supporting_caption_turn_ids')]:
     for turn_id in decision[key]:
      assert (q['sample_id'],turn_id) in turns,(qid,turn_id)
      source=turns[q['sample_id'],turn_id]
      citations.append({'modality':modality,'selected_session':source['session_id'] in q['source_session_ids'],**source})
    merged[qid]={**q,**decision,'source_citations':citations,'selected_full_sessions_reviewed':True,
     'review_class':'Codex source-based preliminary; same-family provisional; not human or blind',
     'review_part':part,'human_adjudication_complete':False,'coverage_proxy':availability[qid]['coverage_proxy']}
 assert len(merged)==150 and set(merged)==set(poolmap)
 rows=[merged[q['qid']] for q in pool]
 write('evidence_sufficiency_review.json',rows)
 summary={'queries':150,'labels':dict(Counter(r['label'] for r in rows)),
  'by_category':{str(cat):dict(Counter(r['label'] for r in rows if r['category']==cat)) for cat in [1,2,3,4]},
  'coverage_proxy_cross_tab':{proxy:dict(Counter(r['label'] for r in rows if r['coverage_proxy']==proxy)) for proxy in sorted({r['coverage_proxy'] for r in rows})},
  'new_experiment_api_calls':0,'human_adjudication_complete':False,'reviewer_agreement_measured':False,
  'trace_sha256':trace_hashes,'validation':'150 distinct exact pool qids; disjoint reviewers; source hashes and all citation IDs resolve; full selected-session read confirmed in reviewer traces',
  'scope':'Composite preliminary labels, not QA outcomes or causal diagnosis. Evidence citations may point to unselected sessions to explain missing premises. No image inspection; caption channel assessed only.'}
 write('evidence_review_summary.json',summary)
 print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
