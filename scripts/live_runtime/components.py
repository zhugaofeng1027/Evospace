import hashlib,json,random,re
from collections import Counter

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def source_payload(session,memories):
 sid,date,turns=session
 return {'session_id':sid,'date':date,'turns':[{k:t[k] for k in ('dia_id','speaker','text') if k in t} for t in turns],
         'existing_memories':[m.get('content','') for m in memories if m.get('session_id')==sid], 'probe_count':5}
def no_gold_target(q):
 return {'qid':q['meta']['qid'],'question':q['question'],'conversation_id':q['_sample_id']}
def fixed_targets(qa,baseline):
 scores={r['qid']:r['f1'] for r in baseline}
 return [no_gold_target(q) for q in qa if int(q.get('category',0))!=5 and scores[q['meta']['qid']]==0]
def randomized_targets(qa,seed):
 targets=[no_gold_target(q) for q in qa if int(q.get('category',0))!=5];random.Random(seed).shuffle(targets);return targets

def parse_probes(raw,session):
 sid,date,turns=session;text=raw.strip()
 if text.startswith('```'):text='\n'.join(text.splitlines()[1:-1])
 try:items=json.loads(text)
 except ValueError:return [],['invalid_json']
 if not isinstance(items,list):return [],['not_array']
 turntext={str(t.get('dia_id','')):str(t.get('text','')) for t in turns};valid=[];errors=[];seen=set()
 for i,p in enumerate(items[:5]):
  if not isinstance(p,dict):errors.append('not_object');continue
  question=str(p.get('question','')).strip();answer=str(p.get('answer','')).strip();quote=str(p.get('quote','')).strip();ids=p.get('dia_ids')
  if isinstance(ids,str):ids=[ids]
  if not question or not answer or not quote or not isinstance(ids,list) or not ids or any(str(x) not in turntext for x in ids):errors.append('missing_or_foreign_source');continue
  if not any(quote in turntext[str(x)] for x in ids):errors.append('quote_not_verbatim');continue
  if answer.lower() not in quote.lower():errors.append('answer_not_literal_in_quote');continue
  if question.lower() in seen:errors.append('duplicate_question');continue
  seen.add(question.lower());qid=sid.split('::')[0]+'-probe-'+digest(sid)[:12]+'-'+str(i)
  valid.append({'question':question,'answer':answer,'category':4,'_sample_id':sid.split('::')[0],
   'meta':{'qid':qid,'qtype':'source_probe','extras':{}},'probe_source':{'session_id':sid,'quote':quote,'dia_ids':[str(x) for x in ids]}})
 return valid,errors

def bind_new(memories,qid_directory):
 bound=[]
 for memory in memories:
  m=dict(memory);conv=str(m.get('session_id','')).split('::')[0];ids=qid_directory.get(conv)
  if not ids:raise ValueError('unbound or foreign source conversation')
  m['repair_origin_target_qids']=m.pop('target_qids',[]);m['target_qids']=sorted(ids);m['table4_scope']='conversation'
  bound.append(m)
 return bound

def summarize_usage(root):
 counts=Counter()
 for p in root.rglob('provider_attempts.jsonl'):
  starts=set();ends=set()
  for line in p.read_text().splitlines():
   try:e=json.loads(line)
   except ValueError:continue
   if e.get('event')=='start':starts.add(e['id']);counts['attempts']+=1
   elif e.get('event')=='finish':
    ends.add(e['id']);counts['finished']+=1;counts['success' if e.get('success') else 'errors']+=1
    u=(e.get('response') or {}).get('usage') or {}
    counts['input_tokens']+=u.get('prompt_tokens',0) or 0;counts['output_tokens']+=u.get('completion_tokens',0) or 0
    counts['cached_input_tokens']+=(u.get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0
  counts['unresolved']+=len(starts-ends)
 counts['input_token_cache_hit']=counts['cached_input_tokens']/counts['input_tokens'] if counts['input_tokens'] else None
 return dict(counts)
