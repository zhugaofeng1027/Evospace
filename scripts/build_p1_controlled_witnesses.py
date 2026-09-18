#!/usr/bin/env python3
"""Two source-grounded controlled witnesses for a non-degenerate fixed gate.
These are construction examples, not benchmark examples or learning evidence.
"""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'exp/locomo/qwen3.6-flash/repair_rule_qualification_20260906'
def fixed_gate(memory_conditions,query_conditions):
 # Only question/source-derived semantic fields. No qid, gold or outcome input.
 return all(query_conditions.get(k)==v for k,v in memory_conditions.items())
def main():
 raw={c['sample_id']:c['conversation'] for c in json.loads((ROOT/'data/locomo10.json').read_text())}
 def source(sid,sn,ids):
  c=raw[sid];return {'session_id':f'{sid}::session_{sn}','date':c[f'session_{sn}_date_time'],
   'turns':[t for t in c[f'session_{sn}'] if t['dia_id'] in ids]}
 units=[
 {'id':'snapshot_time','memory_conditions':{'entity':'Andrew','relation':'has_pets','as_of':'2023-03-27'},
  'patch_source':source('conv-44',1,['D1:12']),
  'base_source':source('conv-44',28,['D28:6','D28:8','D28:10']),
  'current_summary':'Andrew does not have any pets right now but loves animals.',
  'conditional_atomic':'In his report dated 27 March 2023, Andrew says he has no pets at that time and loves animals. This statement does not establish his pet ownership at later dates.',
  'probes':[{'question':'Did Andrew have any pets on 27 March 2023?','conditions':{'entity':'Andrew','relation':'has_pets','as_of':'2023-03-27'},'reference':'No','expected_gate':True},
   {'question':'Did Andrew have any pets on 22 November 2023?','conditions':{'entity':'Andrew','relation':'has_pets','as_of':'2023-11-22'},'reference':'Yes','expected_gate':False}],
  'limitation':'Tests a dated snapshot, not learned validity intervals. Future ownership is independently supported by the November adoption record.'},
 {'id':'relation_direction','memory_conditions':{'relation':'encourages','recipient':'Dave'},
  'patch_source':source('conv-50',23,['D23:2','D23:14']),
  'base_source':source('conv-50',29,['D29:1','D29:5']),
  'current_summary':'Calvin supports Dave when he feels his efforts are going unseen or when facing setbacks, encouraging him to keep pushing and believe in himself.',
  'conditional_atomic':'Supporter: Calvin. Action: offers encouragement. Recipient: Dave. Calvin tells Dave to keep pushing and says he believes in Dave. This record does not assert the reverse support relationship.',
  'probes':[{'question':'Who encourages Dave when he feels his efforts go unseen?','conditions':{'relation':'encourages','recipient':'Dave'},'reference':'Calvin','expected_gate':True},
   {'question':'Who does Calvin describe as always supporting and encouraging him?','conditions':{'relation':'encourages','recipient':'Calvin'},'reference':'his old high school buddy','expected_gate':False}],
  'limitation':'Question conditions are manually assigned from question meaning; this is a fixed annotated diagnostic gate, not a learned or deployable parser.'}]
 cells=[]
 for unit in units:
  citation='\n'.join('['+t['dia_id']+'] '+t['speaker']+': '+t['text'] for t in unit['patch_source']['turns'])
  base=unit['base_source']['date']+'\n'+'\n'.join('['+t['dia_id']+'] '+t['speaker']+': '+t['text'] for t in unit['base_source']['turns'])
  for i,q in enumerate(unit['probes']):
   gate=fixed_gate(unit['memory_conditions'],q['conditions']);assert gate==q['expected_gate']
   for content in ['current_summary','conditional_atomic']:
    for delivery in ['direct','fixed_gate']:
     exposed=delivery=='direct' or gate
     patch=unit[content]+'\nSource quotation:\n'+citation if exposed else ''
     cells.append({'unit':unit['id'],'probe_index':i,'content':content,'delivery':delivery,'patch_exposed':exposed,
      'messages':[{'role':'system','content':'Answer the question using only the supplied records. Return JSON with an answer field.'},
       {'role':'user','content':'Question: '+q['question']+'\n\nBase records:\n'+base+('\n\nAdditional memory:\n'+patch if patch else '')}]})
  # References live in unit metadata only and are never inserted into messages.
 result={'status':'offline_construction_examples_only','units':units,'cells':cells,'new_api_calls':0,
  'not_the_150_query_evaluation':True,'no_patch_cells':'Use unchanged base records with no additional memory for each probe.',
  'gate_labels_origin':'source/question-based manual annotations; not qid or gold lookup'}
 (OUT/'p1_controlled_witnesses.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 print(json.dumps({'units':len(units),'probes':4,'factorial_cells':len(cells),'gated_out_cells':sum(not c['patch_exposed'] for c in cells)}))
if __name__=='__main__':main()
