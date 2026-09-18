"""Independent T/L/E/I dispatch, scheduling and diagnostic extraction."""
from collections import defaultdict
from run_frozen_memory_mechanism_ablation import missing_keywords_native
from repair_scheduler_budget import plan_under_attempt_cap
from .core import valid
from evolvemem.self_guided_targeting import build_session_catalog,rank_sessions_by_overlap
from evolvemem.layer_metrics import answer_token_coverage

QID_TO_SAMPLE={}
def conv(q):return QID_TO_SAMPLE[q]
def t0_targets(rows,memories):
 local={}
 for m in memories:local.setdefault(m.get('session_id','').split('::')[0],[]).append(m)
 origins={r['qid']:missing_keywords_native([r],local.get(conv(r['qid']),[])) for r in rows}
 words=list(dict.fromkeys(w for r in rows for w in origins[r['qid']]))[:20]
 eligible=[r for r in rows if len(words)>5 and set(origins[r['qid']])&set(words[:10])]
 return eligible,{'missing_keywords':words,'triggered':len(words)>5,'used_keywords':words[:10] if len(words)>5 else [],'qid_keyword_origins':{r['qid']:sorted(set(origins[r['qid']])&set(words[:10])) for r in eligible},'semantics':'sample-local answer-text gaps, stable global first20/first10 coverage heuristic; not native MemBench certification'}
def scoped_bind(memory,qids,session_id):
 ids=sorted(q for q in qids if conv(q)==session_id.split('::')[0])
 return {**memory,'target_qids':ids} if ids else None

def route(p,eligible,memories,sessions,locate,spent,cap,seed):
 valid(p)
 qualified,diagnosis=t0_targets(eligible,memories)
 targets=qualified if p['T']==0 and p['L']==1 else eligible
 # t0_targets returns keyword map even when native session trigger is absent.
 if p['T']==0 and len(diagnosis['missing_keywords'])<=5:targets=[]
 native=p['T']==0 and p['L']==0
 locations={};native_tasks=[]
 if native:
  for sid,date,turns in sessions:
   text=' '.join(t.get('text','').lower() for t in turns);joined=' '.join(m.get('content','').lower() for m in memories if m.get('session_id')==sid)
   words=[w for w in diagnosis['missing_keywords'][:10] if w in text and w not in joined] if targets else []
   if not words:continue
   mapped=[r for r in qualified if conv(r['qid'])==sid.split('::')[0] and set(diagnosis['qid_keyword_origins'][r['qid']])&set(words)]
   native_tasks.append({'session_id':sid,'targets':[{'qid':r['qid'],'question':r['question'],'evidence_ids':[]} for r in mapped]})
 else:
  for r in targets:
   catalog=build_session_catalog(memories,conv(r['qid']))
   loc=locate(r,catalog) if p['L'] else {'qid':r['qid'],'selected_session_ids':rank_sessions_by_overlap(r['question'],catalog)[:2],'assignment_type':'lexical_fallback'}
   if not loc['selected_session_ids']:raise RuntimeError('No sessions available; incomplete localization')
   if any(sid.split('::')[0]!=conv(r['qid']) for sid in loc['selected_session_ids']):raise ValueError('cross-conversation localization')
   locations[r['qid']]=loc
 if native:
  if p['E']==0:tasks=native_tasks
  else:tasks=[{**t,'targets':t['targets'][i:i+8]} for t in native_tasks for i in range(0,len(t['targets']),8)]
  selection={'selected_qids':[r['qid'] for r in targets],'unselected_qids':[],'tasks':tasks,'trace':[],'budget_bound':None,'native_session_trigger':True}
 else:
  cs=[]
  for r in targets:
   cs.append({'qid':r['qid'],'question':r['question'],'session_ids':locations[r['qid']]['selected_session_ids'],'score':0.})
  selection=plan_under_attempt_cap(cs,cap,spent(),seed,1.,batch_size=8 if p['E'] else max(1,len(cs)),attempts_per_batch=1)
  selection['budget_bound']=len(selection['unselected_qids'])
 # E1 cannot operate with an unbound target set; E0/I1 may later drop unbound native output.
 return {'diagnosis':diagnosis,'diagnostic_qids':[r['qid'] for r in qualified],'locations':locations,'selection':selection}

def normalize_new(p,results,memories):
 new=[];dropped=0
 for result in results:
  task=result['task'];sample=task['session_id'].split('::')[0]
  local=[m for m in memories+new if m.get('session_id','').split('::')[0]==sample]
  existing=' '.join(m.get('content','').lower() for m in local);seen={' '.join(m.get('content','').lower().split()) for m in local}
  allowed={t['qid'] for t in task['targets']}
  for original in result['memories']:
   m=dict(original)
   if m.get('session_id')!=task['session_id']:raise ValueError('extractor session mismatch')
   if p['I']:
    ids=allowed if p['E']==0 else set(m.get('target_qids',[]))&allowed
    m=scoped_bind(m,ids,task['session_id'])
    if m is None:dropped+=1;continue
   elif p['E']:
    # Explicit global visibility; preserve provenance elsewhere, remove the admission filter.
    m.pop('target_qids',None)
   content=m.get('content','');key=' '.join(content.lower().split())
   duplicate=content.lower().strip()[:80] in existing if p['E']==0 else key in seen
   if duplicate:continue
   new.append(m);existing+=' '+content.lower();seen.add(key)
 return new,dropped

def diagnose(p,shadow,candidate,committed_rows,f0,repair,round_decision):
 eligible=[r for r in shadow if r['qid'] in f0 and r['f1']==0];selected=set(repair['routing']['selection']['selected_qids']);qualified=set(repair['routing']['diagnostic_qids']);new=repair['new'];cm={r['qid']:r for r in candidate};task_qids={t['qid'] for r in repair['tasks'] for t in r['task']['targets']};got=set();exposed=set();noentry=absent=banknotcontext=0
 for q in selected:
  row=cm[q];visible=[m for m in new if str(m.get('session_id','')).split('::')[0]==conv(q) and (not p['I'] or q in m.get('target_qids',[]))]
  if visible:got.add(q)
  else:noentry+=1
  if max((answer_token_coverage(row['reference'],m.get('content','')) for m in visible),default=0)<.75:absent+=1
  lm=row['trajectory']['layer_metrics'];banknotcontext+=bool(lm['answer_in_memory'] and not lm['answer_in_context'])
  retrieved=row['trajectory']['retrieval']['final_retrieved'];keys={(m.get('content'),m.get('session_id')) for m in visible}
  if any((m.get('content'),m.get('session_id')) in keys for m in retrieved):exposed.add(q)
 n=len(eligible);ad=round_decision['admission']
 return {'sigma_fixed_f1':0.007236748996008407,'targets':len(selected),'eligible':n,'t0_diagnostic_coverage':len(qualified)/n if n else None,'coverage':{k:{'count':len(v),'denominator':n,'fraction':len(v)/n if n else None,'qids':sorted(v)} for k,v in [('selected',selected),('diagnostic',qualified),('actual_tasks',task_qids),('got_memory',got),('entered_context',exposed)]},'admission_label':ad.get('label','REJECTED' if not ad['committed'] else 'PROMOTED'),'admission_delta':ad['delta'],'exposures':round_decision['exposure']['non_target_scoped_memory_exposures'],'s0_delta':round_decision['S0']['mean_delta_f1'],'no_answer_in_new_memory':absent,'no_new_entry':noentry,'entry_without_answer':absent-noentry,'answer_in_memory_not_context':banknotcontext,'committed':ad['committed'],'committed_gain':round_decision['net']['mean_delta_f1'] if ad['committed'] else 0.,'remaining_targets':sum(r['qid'] in f0 and r['f1']==0 for r in committed_rows),'budget_bound':repair['routing']['selection']['budget_bound']}
