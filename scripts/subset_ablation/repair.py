"""Serial hard-budget repair with identical targeted L1/E1 for three arms."""
import json,random
from pathlib import Path
from cookbook_v3.executor import save
from table4_qa300.components import digest,bind_new,summarize_usage
from evolvemem.extractor import MemoryExtractor,ExtractionConfig
from evolvemem.self_guided_targeting import locate_sessions,build_session_catalog,rank_sessions_by_overlap
from run_frozen_memory_mechanism_ablation import missing_keywords_native

def repair(ctx,arm,targets,baseline):
 d=ctx.out/arm/'repair';d.mkdir(parents=True,exist_ok=True);done=d/'completed.json'
 if done.exists():return json.loads(done.read_text())
 def spent():return summarize_usage(d).get('attempts',0)
 remaining=lambda:max(0,ctx.repair_cap-spent())
 extracted=[];existing={' '.join(m.get('content','').lower().split()) for m in ctx.m0};task_count=0;stopped=False;processed=[]
 sessions={s[0]:s for s in ctx.sessions};native=[]
 if arm=='coverage':
  words=missing_keywords_native(baseline,ctx.m0)
  if len(words)>5:
   joined=' '.join(m.get('content','').lower() for m in ctx.m0)
   native=[sid for sid,_,turns in ctx.sessions if any(w in ' '.join(t.get('text','').lower() for t in turns) and w not in joined for w in words[:10])]
  save(d/'native_trigger.json',{'missing_keywords':words,'triggered':len(words)>5,'selected_sessions':native,'uses_evaluation_reference':True,'scope_adapted':'conversation','claim':'native coverage/extraction adapter; not pure trigger ablation'})
  targets=[{'qid':'native-'+digest(sid)[:12],'question':'','conversation_id':sid.split('::')[0],'native_session':sid} for sid in native]
 for j,target in enumerate(targets):
  tid=digest(target);locpath=d/'locations'/(tid+'.json')
  if arm=='coverage':selected=[target['native_session']]
  elif ctx.variant=='no_L':
   catalog=build_session_catalog(ctx.m0,target['conversation_id']);selected=rank_sessions_by_overlap(target['question'],catalog)[:2]
   save(locpath,{'selected_session_ids':selected,'assignment_type':'lexical'})
  elif locpath.exists():selected=json.loads(locpath.read_text())['selected_session_ids']
  else:
   if remaining()<=0:stopped=True;break
   catalog=build_session_catalog(ctx.m0,target['conversation_id']);phase=d/'locator'/tid
   llm=ctx.api(phase,min(3,remaining()),0.)
   loc=locate_sessions(llm_call=llm,qid=target['qid'],question=target['question'],session_catalog=catalog,top_k=2)
   if not loc.get('raw_response'):raise RuntimeError('unresolved localization')
   selected=loc['selected_session_ids']
   if any(not sid.startswith(target['conversation_id']+'::') for sid in selected):raise RuntimeError('foreign localization')
   save(locpath,loc)
  for sid in selected:
   if sid not in sessions:raise ValueError('locator returned unknown session')
   key=digest([tid,sid]);record=d/'tasks'/(key+'.json');phase=d/'extraction'/key
   shared=d/'session_summaries'/(digest(sid)+'.json')
   if record.exists():result=json.loads(record.read_text())
   elif ctx.variant=='no_E' and shared.exists():
    result=json.loads(shared.read_text());result['task']={'target':target,'session_id':sid};save(record,result)
   else:
    if remaining()<=0:stopped=True;break
    cap=min(15 if arm=='coverage' else 3,remaining());llm=ctx.api(phase,cap,0. if arm!='coverage' else .1)
    conf=ExtractionConfig(max_retries=3,llm_max_tokens=4096,llm_temperature=0.,min_restatement_words=3) if arm!='coverage' else ExtractionConfig()
    extractor=MemoryExtractor(llm,conf);_,date,turns=sessions[sid]
    if ctx.variant=='no_E':value=extractor.extract_session(turns,sid,date)
    elif arm=='coverage':value=extractor.extract_session(turns,sid,date)
    else:value=extractor.extract_targeted_evidence(turns,sid,date,targets=[{'qid':target['qid'],'question':target['question'],'evidence_ids':[]}])
    result={'task':{'target':target,'session_id':sid},'success':value.success,'error':value.error,'memories':value.memories}
    save(record,result)
    if ctx.variant=='no_E':save(shared,result)
   task_count+=1
   for memory in result['memories']:
    memory={**memory,'target_qids':[target['qid']]}
    if memory.get('session_id')!=sid:raise RuntimeError('source session mismatch')
    content=' '.join(memory.get('content','').lower().split())
    if content and content not in existing:existing.add(content);extracted.append(memory)
    elif ctx.variant=='no_E' and content:
     for earlier in extracted:
      if earlier.get('session_id')==sid and ' '.join(earlier.get('content','').lower().split())==content:
       earlier['target_qids']=sorted(set(earlier.get('target_qids',[]))|{target['qid']})
  processed.append(target['qid'])
  print(f'{arm}: repair targets={j+1}/{len(targets)} tasks={task_count} new_before_binding={len(extracted)} calls={spent()}/{ctx.repair_cap}',flush=True)
  if stopped:break
 new=extracted
 result={'new':new,'processed_targets':processed,'target_count':len(targets),'task_count':task_count,'attempts':spent(),'cap':ctx.repair_cap,'budget_exhausted':stopped,'scope':'conversation','ledger':summarize_usage(d)}
 if result['attempts']>ctx.repair_cap:raise RuntimeError('repair cap exceeded')
 save(done,result);return result
