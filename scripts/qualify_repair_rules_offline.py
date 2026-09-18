#!/usr/bin/env python3
"""Offline harm triage, contrast eligibility and P1 source-availability audit.
No model calls; preserves historical scores and records reviewer uncertainty.
"""
from collections import Counter
from pathlib import Path
import hashlib,json,random,re
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'exp/locomo/qwen3.6-flash/repair_rule_transfer_pilot_20260906_v2'
OUT=ROOT/'exp/locomo/qwen3.6-flash/repair_rule_qualification_20260906'
H=ROOT/'exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/seed_20260903/memory_evolution/EvolveMem2'

def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def evidence_ids(values):
 return sorted({re.sub(r'\s+','',x).upper() for v in values for x in re.findall(r'D\d+\s*:\s*\d+',str(v),re.I)})
def source_coverage(ids,selected,sample_id):
 expected={f'{sample_id}::session_{re.match(r"D(\d+):",i)[1]}' for i in ids}
 if not expected:return 'no_annotated_evidence'
 overlap=expected & set(selected)
 return 'all_annotated_sessions' if overlap==expected else 'some_annotated_sessions' if overlap else 'no_annotated_sessions'
def wordset(v):return set(re.findall(r'[a-z0-9]+',str(v).lower()))

def main():
 corpus=rows(P/'null_audit/historical_target_cases.jsonl'); harm=[x for x in corpus if x['outcome']=='harmed']
 annotations=read(OUT/'review_annotations.json');raw=read(ROOT/'data/locomo10.json');qmap={};sessions={}
 for conv in raw:
  sid=conv['sample_id'];c=conv['conversation']
  for i,q in enumerate(conv['qa']):qmap[f'{sid}-{i}']=q
  for key,ts in c.items():
   if re.fullmatch(r'session_\d+',key):sessions[f'{sid}::{key}']={'date':c.get(key+'_date_time'),'turns':ts}
 reviewed=[]
 loss_labels={'specificity_loss_observed','semantic_regression_observed','partial_answer_loss_observed','answer_type_and_coverage_loss','temporal_anchor_error_observed'}
 for x in harm:
  if x['after_prediction'].strip() in ['{','']:
   gate='invalid_output';label=gate;note='Invalid generation cannot supply a memory-content harm label; retain scored zero.'
  elif not x['exposed_bundle']:
   gate='no_patch_exposure';label=gate;note='No new bundle exposed. Do not credit unseen patches with loss.'
  elif x['category']==5:
   gate='cat5_separate';label=gate;note='Adversarial/name-swap protocol requires separate review; excluded from natural Cat1-4 P1.'
  else:
   gate='source_review';label,note=annotations['cases'][x['case_id']]
  q=qmap[x['qid']];sid=x['qid'].rsplit('-',1)[0];refs=[]
  for eid in evidence_ids(q.get('evidence',[])):
   session=f'{sid}::session_{re.match(r"D(\d+):",eid)[1]}'
   for t in sessions[session]['turns']:
    if t.get('dia_id')==eid:refs.append({'session_id':session,'session_date':sessions[session]['date'],'turn':t})
  reviewed.append({'case_id':x['case_id'],'qid':x['qid'],'category':x['category'],'triage_gate':gate,
   'review_label':label,'review_note':note,'source_backed_answer_loss_candidate':label in loss_labels,
   'single_patch_causal_harm_verified':False,'reference_evidence':refs,'source_case':x})
 assert sum(r['triage_gate']=='source_review' for r in reviewed)==len(annotations['cases'])
 dump(OUT/'reviewed_harms.json',reviewed)
 # Three proposed comparison pairs; each has a different semantic/effect limitation.
 pairs=[
  {'pair_id':'absence_1','type':'negation_scope','left':'R3:conv-47-4','right':'R1:conv-44-8',
   'expected_boundary':'Treat local non-mention as scoped extraction status; preserve directly spoken no-pets state.',
   'source_distinction_supported':True,'qualification_status':'retrospective_example_only',
   'limitation':'Both examples used in formulating the rule; no withheld historical test or isolated rule effect.'},
  {'pair_id':'absence_2','type':'negation_scope','left':'R3:conv-48-75','right':'R1:conv-41-146',
   'expected_boundary':'Separate no-game-mentioned metadata from an explicitly spoken lack of impact.',
   'source_distinction_supported':True,'qualification_status':'effect_label_ambiguous',
   'limitation':'The game gold name is an inference beyond the literal description; the before/after effect is not an unambiguous source-only harm label.'},
  {'pair_id':'absence_3','type':'negation_scope','left':'R4:conv-48-46','right':'R1:conv-49-111',
   'expected_boundary':'Separate no-duration-mentioned metadata from explicit inability to do intense workouts.',
   'source_distinction_supported':True,'qualification_status':'effect_label_rejected',
   'limitation':'Left starts from an incorrect duration; right swim-to-swimming gain is lexical, not a factual repair.'}]
 index={x['case_id']:x for x in corpus}
 for pair in pairs:pair['cases']=[index[pair['left']],index[pair['right']]]
 dump(OUT/'contrast_pair_review.json',pairs)
 candidate={'id':'scoped_absence','type':'negation_scope','origin':'analyst hypothesis from offline source review; not an automatically learned rule',
  'trigger':'The proposed memory asserts that information is absent/not specified based on the currently selected excerpt.',
  'edit':'Keep that observation as locator/extraction status with an explicit source scope; do not promote it to a conversation-wide negative fact or let it override other cited evidence.',
  'evidence_requirements':'For a world-negative fact, require a source statement that actually asserts the negation about the same entity/relation/time. Mere non-mention is insufficient.',
  'exceptions':['Preserve explicit speaker negation, including no pets at the stated time and inability to do an activity.','A later change or lack of activity does not refute an earlier dated event.','Preserve premises for downstream inference; do not replace a no-fabrication requirement with a universal no-inference rule.'],
  'discriminative_qualification_pairs_passed':0,'required':3,'eligible_for_paid_rule_evaluation':False,
  'reason':'Structural examples exist, but no three independent, separately checked, unambiguous historical repair-effect contrasts have passed. No causal attribution claimed.'}
 dump(OUT/'candidate_rule.json',candidate)
 # Lock an unused natural-question candidate pool before any further generation.
 previous=read(P/'manifest.json')
 excluded=set(previous['recipient_qids'])|set(previous['donor_qids'])|{x['qid'] for x in harm}
 inspected_positive={x['qid'] for x in corpus if x['category']!=5 and x['exposed_bundle'] and x['before_f1']==0 and x['after_f1']>=.99 and x['before_prediction'].strip()!='{'}
 excluded|=inspected_positive
 eligible=[x for x in corpus if x['round']==1 and x['category']!=5 and x['qid'] not in excluded]
 rng=random.Random(20260907);groups={}
 for x in sorted(eligible,key=lambda x:x['qid']):groups.setdefault(x['qid'].rsplit('-',1)[0],[]).append(x)
 for g in groups.values():rng.shuffle(g)
 chosen=[]
 while len(chosen)<150 and any(groups.values()):
  for sid in sorted(groups):
   if groups[sid] and len(chosen)<150:chosen.append(groups[sid].pop())
 assert len(chosen)==150
 loc_path=H/'round_1_sg_scoped/locator/results.jsonl';loc={x['qid']:x for x in rows(loc_path)}
 pool=[];gold_only={};availability=[];source_bank={}
 for x in chosen:
  qid=x['qid'];sid=qid.rsplit('-',1)[0];q=qmap[qid];sel=loc[qid]['selected_session_ids'];eids=evidence_ids(q.get('evidence',[]))
  for s in sel:source_bank[s]=sessions[s]
  ref=str(q.get('answer') or q.get('adversarial_answer',''));gold_only[qid]={'reference':ref,'evidence_ids':eids}
  pool.append({'qid':qid,'sample_id':sid,'category':x['category'],'question':x['question'],
   'source_session_ids':sel,'fixed_context_input':f'previous bundle: null_audit/historical_inputs/round_1_before.jsonl; qid={qid}',
   'content_variants_ready':False,'condition_gate_ready':False})
  evidence_turns=[]
  for eid in eids:
   s=f'{sid}::session_{re.match(r"D(\d+):",eid)[1]}'
   evidence_turns.extend(t for t in sessions.get(s,{}).get('turns',[]) if t.get('dia_id')==eid)
  gt=wordset(ref);located_text=' '.join(t.get('text','') for s in sel for t in sessions[s]['turns'])
  prooftext=' '.join(t.get('text','') for t in evidence_turns)
  captiontext=' '.join(t.get('blip_caption','') for t in evidence_turns)
  availability.append({'qid':qid,'category':x['category'],'coverage_proxy':source_coverage(eids,sel,sid),
   'annotated_turns_with_caption':sum(bool(t.get('blip_caption')) for t in evidence_turns),
   'all_gold_words_in_located_text':bool(gt) and gt<=wordset(located_text),
   'all_gold_words_in_annotated_text':bool(gt) and gt<=wordset(prooftext),
   'caption_adds_gold_words':bool((gt & wordset(captiontext))-wordset(prooftext)),
   'semantic_sufficiency':'not_adjudicated; session/word coverage is only a proxy'})
 dump(OUT/'p1_candidate_pool.json',pool);dump(OUT/'p1_scoring_sidecar.json',gold_only)
 dump(OUT/'p1_source_bank.json',source_bank);dump(OUT/'p1_source_availability.json',availability)
 # Concrete provenance witnesses for the source/modality distinction.
 witness_specs=[('conv-41-68',['D1:3'],'Reference asks December2023 but evidence is dated December2022.'),
 ('conv-47-31',['D16:9','D16:13'],'Gold19 days conflicts with July11 departure and July20 return.'),
 ('conv-48-119',['D8:16','D10:6'],'Gold image caption is from session8; selected patch used a different image in session10.'),
 ('conv-26-48',['D8:4','D5:6'],'Cup/bowl evidence partly resides in captions, which the text-only extractor omits.')]
 witnesses=[]
 for qid,ids,note in witness_specs:
  sid=qid.rsplit('-',1)[0];ts=[]
  for eid in ids:
   s=f'{sid}::session_{re.match(r"D(\d+):",eid)[1]}'
   ts.extend({'session_id':s,'session_date':sessions[s]['date'],'turn':t} for t in sessions[s]['turns'] if t.get('dia_id')==eid)
  witnesses.append({'qid':qid,'question':qmap[qid]['question'],'reference':qmap[qid].get('answer'), 'note':note,'turns':ts})
 dump(OUT/'source_boundary_witnesses.json',witnesses)
 summary={'status':'offline_qualification_complete_not_ready_for_paid_evaluation','new_api_calls':0,
  'harm_occurrences':len(harm),'triage_gates':dict(Counter(x['triage_gate'] for x in reviewed)),
  'review_labels':dict(Counter(x['review_label'] for x in reviewed)),
  'source_backed_answer_loss_candidates':sum(x['source_backed_answer_loss_candidate'] for x in reviewed),
  'single_patch_causal_harms_verified':0,'rules_qualified':0,'contrast_pairs_qualified':0,
  'p1_candidate_queries':150,'p1_eligible_before_sampling':len(eligible),
  'p1_conversations':len({x['sample_id'] for x in pool}),'p1_categories':dict(Counter(x['category'] for x in pool)),
  'p1_coverage_proxy':dict(Counter(x['coverage_proxy'] for x in availability)),
  'p1_caption_adds_gold_words':sum(x['caption_adds_gold_words'] for x in availability),
  'p1_gate_status':'Unimplemented: semantic entity/relation/time applicability must be reviewed; a qid whitelist is not a learned gate.',
  'pool_claim_boundary':'Held out from current discovery cases only, not from all prior benchmark exposure; same-pool protocol.',
  'sources':{str(p.relative_to(ROOT)):sha(p) for p in [P/'null_audit/historical_target_cases.jsonl',OUT/'review_annotations.json',ROOT/'data/locomo10.json',loc_path]},
  'outputs_sha256':{p.name:sha(p) for p in sorted(OUT.glob('*.json')) if p.name!='summary.json'}}
 dump(OUT/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
