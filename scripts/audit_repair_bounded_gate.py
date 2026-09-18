#!/usr/bin/env python3
"""Reproduce offline context and scoped-index witnesses; never calls an API."""
from pathlib import Path
from collections import Counter
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'exp/locomo/qwen3.6-flash/repair_rule_bounded_gate_20260906'
QUAL=ROOT/'exp/locomo/qwen3.6-flash/repair_rule_qualification_20260906'
HIST=ROOT/'exp/locomo/qwen3.6-flash/repair_rule_transfer_pilot_20260906_v2/null_audit/historical_inputs'
# Explicit source-based Codex annotations, not automatically inferred semantics.
NOTES={
'R1:conv-41-18':('retained','Rob invited John', 'Rob remains in prompt; generic colleague moves to rank 1. Local non-mention also added. Not evidence deletion.'),
'R1:conv-42-148':('retained','to spread the joy', 'Joy-bearing memory remains; nervous cooking-show memory enters. Event/answer selection confounded with context changes.'),
'R1:conv-44-74':('removed','Andrew feels discouraged but determined', 'Explicit emotional summary removed; tough housing-search entries added. Multiple other context changes; not isolated substitution.'),
'R1:conv-47-109':('retained',"puppy was vaccinated", 'Vaccination remains at rank 3 beside routine examination. New adoption patch does not assert the narrower clinic answer.'),
'R1:conv-47-34':('removed','James added Nuuk', 'Nuuk entry removed. Answer also changes countries to cities; geography mapping and trip timing are separate requirements.'),
'R1:conv-48-101':('retained','bought one year ago in Paris', 'Relative-time entry remains. Seraphim/Susie and temporal anchors compete; not generic replacement.'),
'R2:conv-50-53':('retained','support system consisting of friends and his team', 'Friends/team remains rank 2 and Dave support rank 3. Buddy already existed; inverse-direction support also enters.'),
'R3:conv-26-65':('retained','Some close friends of Caroline were unable', 'Unsupportive-friends fact remains, moves lower. Generic patch coexists with specific evidence.'),
'R3:conv-47-4':('retained','John has been playing drums for one month', 'One-month fact remains and dated March 27 patch is also added. Global non-mention conflicts with usable temporal premises.'),
'R4:conv-42-82':('removed','Nate made colorful bowls of coconut', 'Only final slot changes by content, but coconut milk memories remain ranks 11 and 16. Stronger made-recipe statement removed; not total entity disappearance.')}
def read(p):return json.loads(p.read_text())
def dump(name,obj):
 OUT.mkdir(parents=True,exist_ok=True);(OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def signature(m):return (m['content'],m.get('session_id'),tuple(m.get('dia_ids') or []))
def analyze_harms():
 rows=[];hashes={}
 for h in read(QUAL/'reviewed_harms.json'):
  if not h['source_backed_answer_loss_candidate']:continue
  c=h['source_case'];cid=c['case_id'];n=c['round'];q=c['qid'];pair={}
  for side in ['before','after']:
   p=HIST/f'round_{n}_{side}.jsonl';hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
   pair[side]=next(json.loads(s) for s in p.read_text().splitlines() if json.loads(s)['qid']==q)
  old=pair['before']['trajectory']['retrieval']['final_retrieved'];new=pair['after']['trajectory']['retrieval']['final_retrieved']
  disposition,needle,note=NOTES[cid]
  before_matches=[i+1 for i,m in enumerate(old) if needle in m['content']]
  after_matches=[i+1 for i,m in enumerate(new) if needle in m['content']]
  assert before_matches and bool(after_matches)==(disposition=='retained')
  oldsig={signature(m) for m in old};newsig={signature(m) for m in new}
  prompts={side:[r for r in pair[side]['trajectory']['reasoning'] if r.get('stage')=='answer_generation'] for side in pair}
  prompt_presence={side:any(needle in msg['content'] for step in prompts[side] for msg in step['messages']) for side in pair}
  assert prompt_presence['before'] and prompt_presence['after']==(disposition=='retained')
  rows.append({'case_id':cid,'qid':q,'question':c['question'],'reference_unchanged':c['reference'],
   'before_prediction':c['before_prediction'],'after_prediction':c['after_prediction'],
   'key_old_fact_status':disposition,'key_fact_substring':needle,'before_ranks':before_matches,'after_ranks':after_matches,'key_fact_in_generation_prompt':prompt_presence,
   'review_note':note,'before_context':old,'after_context':new,
   'removed_memories':[m for m in old if signature(m) not in newsig],
   'added_memories':[m for m in new if signature(m) not in oldsig],
   'same_slot_content_count':sum(a['content']==b['content'] for a,b in zip(old,new)),
   'answer_generation_records':prompts,'exposed_bundle':c['exposed_bundle'],
   'reference_evidence':h['reference_evidence'],'single_patch_causality_verified':False,
   'review_class':'Codex source-based preliminary; retrospective, not blind or human'})
 dump('harm_context_review.json',rows);dump('historical_source_hashes.json',hashes)
 attempts=[]
 for cid in ['R1:conv-44-74','R1:conv-47-34','R4:conv-42-82']:
  r=next(x for x in rows if x['case_id']==cid)
  attempts.append({'case_id':cid,'candidate_operation':'retain source-supported specific/complete old evidence when new entry is less specific, incomplete, or non-equivalent',
   'observed_old_new_context_contrast':True,'distinct_qid':True,
   'independent_check_pair_with_success_vs_failure':False,'frozen_rule_tested':False,'qualified':False,
   'reason':'This is one harmful trajectory, not a held-out success-versus-harm contrast for a previously frozen rule. '+r['review_note']})
 dump('specificity_contrast_attempts.json',attempts)
 within=[]
 for removed,retained,family in [
  ('R1:conv-44-74','R1:conv-41-18','specific answer becomes generic'),
  ('R1:conv-47-34','R1:conv-47-109','answer loses a supported item'),
  ('R4:conv-42-82','R3:conv-26-65','specific supported component omitted')]:
  within.append({'removed_case':removed,'retained_case':retained,'descriptive_family':family,
   'status':'not_qualified','both_outcomes_harmful':True,'same_minimal_operation':False,
   'rule_generation_check_split':False,'independent_source_events_verified':False,
   'interpretation':'Contrasts context disappearance with answer omission despite retained evidence. Both sides are selected harms; this is not a successful-vs-failed repair pair and does not establish rule utility.'})
 dump('within_harm_contrast_pairs.json',within)
 return {'cases':len(rows),'key_old_fact_status':dict(Counter(r['key_old_fact_status'] for r in rows)),
  'distinct_qid_displacement_candidates':3,'qualified_contrast_pairs':0,'qualified_rules':0,
  'caution':'retained/removed applies only to explicitly identified key old fact, not whole-context sufficiency or causal mechanisms'}
def scope_witness():
 from evolvemem.multi_retriever import MultiViewIndex
 base=[{'content':'woodland seed','topic':'woodland','persons':['Alice']}, {'content':'woodland bridge','topic':'woodland','persons':['Alice']}]
 patch={'content':'hidden unrelated fact','persons':['Woodland'],'target_qids':['target']}
 a=MultiViewIndex(base,query_scoped_targeting=True);b=MultiViewIndex(base+[patch],query_scoped_targeting=True)
 a.set_query_scope('other');b.set_query_scope('other')
 before=a.seed_entity_expand([0],min_score=.5);after=b.seed_entity_expand([0],min_score=.5)
 assert before==[(1,.9)] and after==[] and not b._memory_visible(2)
 out={'type':'synthetic implementation counterexample, not benchmark QA','base':base,'hidden_patch':patch,'query_scope':'other',
 'method':'seed_entity_expand([0], min_score=0.5)','before':before,'after':after,
 'hidden_patch_visible':b._memory_visible(2),'new_api_calls':0,
 'explanation':'Index construction strips all person-name tokens from shared topic_token_index before query filtering. A hidden patch can remove a base topic token.',
 'scope_limit':'KG expansion branch only; inspected historical configuration disables KG expansion. Does not explain historical main-table regressions.',
 'code_sha256':hashlib.sha256((ROOT/'evolvemem/multi_retriever.py').read_bytes()).hexdigest()}
 dump('scope_counterexample.json',out);return out
def inspect_answer_policy():
 rows=[]
 for c in read(OUT/'harm_context_review.json'):
  n=int(c['case_id'].split(':')[0][1:]);r={'case_id':c['case_id'],'question':c['question']}
  for side in ['before','after']:
   raw=next(json.loads(line) for line in (HIST/f'round_{n}_{side}.jsonl').read_text().splitlines() if json.loads(line)['qid']==c['qid'])
   steps=raw['trajectory']['reasoning'];a=next(step for step in steps if step['stage']=='answer_generation')
   text='\n'.join(x['content'] for x in a['messages']);ctx=a.get('context','')
   policy=text.split(ctx,1)[-1] if ctx and ctx in text else None
   r[side]={'policy_suffix':policy,'single_fact_instruction':'SINGLE-FACT lookup' in text,
    'parsed_generation':a.get('parsed'),'final_verified_prediction':raw['prediction'],'verification':[step for step in steps if step['stage']=='answer_verification']}
  rows.append(r)
 dump('answer_policy_inspection.json',{'review_class':'descriptive prompt inspection, not causal intervention','rows':rows})
if __name__=='__main__':
 s=analyze_harms();scope_witness();inspect_answer_policy();dump('context_summary.json',dict(s,new_api_calls=0));print(json.dumps(s,ensure_ascii=False))
