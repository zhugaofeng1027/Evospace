"""Batch-preserving offline planner and thread-safe provider-attempt ledger.
No API client. A live adapter must call start_attempt before EVERY HTTP attempt.
"""
from collections import Counter,defaultdict
from copy import deepcopy
import hashlib,json,random,threading
from .repair_scheduler_policy import probabilities

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def pack(candidates,batch_size=8):
    if type(batch_size) is not int or batch_size<1:raise ValueError('invalid batch size')
    if len({c['qid'] for c in candidates})!=len(candidates):raise ValueError('duplicate qid')
    sessions=defaultdict(list)
    for c in sorted(candidates,key=lambda c:c['qid']):
        if not c['session_ids'] or len(set(c['session_ids']))!=len(c['session_ids']):raise ValueError('empty or duplicate session assignments')
        for sid in c['session_ids']:
            sessions[sid].append({'qid':c['qid'],'question':c['question'],'evidence_ids':[]})
    return [{'task_id':f'{sid}::batch_{start//batch_size:03d}','session_id':sid,'targets':ts[start:start+batch_size]}
        for sid,ts in sorted(sessions.items()) for start in range(0,len(ts),batch_size)]

def plan(candidates,batch_cap,seed,epsilon=.2,batch_size=8):
    if type(batch_cap) is not int or batch_cap<0:raise ValueError('invalid batch cap')
    # Validate all assignments even when budget is zero.
    pack(candidates,batch_size)
    rng=random.Random(seed);remaining=sorted(deepcopy(candidates),key=lambda c:c['qid']);selected=[];trace=[]
    while remaining:
        costs={c['qid']:len(pack(selected+[c],batch_size)) for c in remaining}
        feasible=[c for c in remaining if costs[c['qid']]<=batch_cap]
        if not feasible:break
        p=probabilities(feasible,epsilon);u=rng.random();total=0.;chosen=feasible[-1]
        for c in feasible:
            total+=p[c['qid']]
            if u<total:chosen=c;break
        before=len(pack(selected,batch_size));selected.append(chosen)
        trace.append({'slot':len(trace),'feasible_qids':[c['qid'] for c in feasible],
            'conditional_probabilities':p,'selected_qid':chosen['qid'],'selected_slot_probability':p[chosen['qid']],
            'marginal_inclusion_probability':None,'scores':{c['qid']:c['score'] for c in feasible},
            'candidate_total_batch_costs':costs,'batch_count_before':before,'batch_count_after':costs[chosen['qid']],
            'batch_cap':batch_cap,'random_uniform':u})
        remaining=[c for c in remaining if c['qid']!=chosen['qid']]
    tasks=pack(selected,batch_size)
    return {'selected_qids':[c['qid'] for c in selected],'tasks':tasks,'trace':trace,'batch_cap':batch_cap,
        'unused_batch_slots':batch_cap-len(tasks),'unselected_qids':[c['qid'] for c in remaining],
        'stop_reason':'exhausted_candidates' if not remaining else 'no_feasible_candidate',
        'candidate_sha256':digest(candidates),'plan_sha256':digest(tasks),'seed':seed,'epsilon':epsilon}

def plan_under_attempt_cap(candidates,provider_cap,locator_attempts_spent,seed,epsilon=.2,batch_size=8,attempts_per_batch=9):
    """After all locator calls complete, reserve worst-case extraction retries.
    Caller supplies a common cap and measured provider attempts, not logical calls.
    Unused retry reserves never trigger post-outcome resampling in this round.
    """
    for v in [provider_cap,locator_attempts_spent,attempts_per_batch]:
        if type(v) is not int or v<0: raise ValueError('invalid call budget')
    if attempts_per_batch==0 or locator_attempts_spent>provider_cap: raise ValueError('locator exceeds cap')
    cap=(provider_cap-locator_attempts_spent)//attempts_per_batch
    result=plan(candidates,cap,seed,epsilon,batch_size)
    result.update(provider_attempt_cap=provider_cap,locator_attempts_spent=locator_attempts_spent,
        reserved_extraction_attempts=len(result['tasks'])*attempts_per_batch,
        remaining_unallocated_attempts=provider_cap-locator_attempts_spent-len(result['tasks'])*attempts_per_batch)
    return result

class AttemptLedger:
    """Reserve worst-case attempts; charge before dispatch, never refund attempts.
    Lost responses remain charged and token usage unknown. In-memory mock adapter only.
    """
    def __init__(self,caps):
        if any(type(v) is not int or v<0 for v in caps.values()):raise ValueError('invalid cap')
        self.caps=dict(caps);self.tasks={};self.attempts={};self.events=[];self.lock=threading.RLock()
    def _committed(self,bucket):
        return sum(t['used']+(0 if t['closed'] else t['reserved']-t['used']) for t in self.tasks.values() if t['bucket']==bucket)
    def reserve(self,task_id,bucket,attempts):
        with self.lock:
            if task_id in self.tasks or bucket not in self.caps or type(attempts) is not int or attempts<1:raise ValueError('invalid reservation')
            if self._committed(bucket)+attempts>self.caps[bucket]:raise RuntimeError('budget exceeded')
            self.tasks[task_id]={'bucket':bucket,'reserved':attempts,'used':0,'closed':False}
            self.events.append({'event':'reserve','task_id':task_id,'bucket':bucket,'attempts':attempts})
    def start_attempt(self,task_id):
        with self.lock:
            t=self.tasks[task_id]
            if t['closed'] or t['used']>=t['reserved']:raise RuntimeError('no attempt reservation')
            t['used']+=1;aid=f'{task_id}::attempt_{t["used"]}'
            self.attempts[aid]={'task_id':task_id,'bucket':t['bucket'],'status':'in_flight','prompt_tokens':None,'completion_tokens':None}
            self.events.append({'event':'start','attempt_id':aid,'task_id':task_id});return aid
    def finish_attempt(self,aid,status,prompt_tokens=None,completion_tokens=None):
        with self.lock:
            if status not in ['success','error','lost_response']:raise ValueError('invalid status')
            for v in [prompt_tokens,completion_tokens]:
                if v is not None and (type(v) is not int or v<0):raise ValueError('invalid tokens')
            a=self.attempts[aid]
            if a['status']!='in_flight':raise ValueError('duplicate completion')
            a.update(status=status,prompt_tokens=prompt_tokens,completion_tokens=completion_tokens)
            self.events.append({'event':'finish','attempt_id':aid,'status':status,'prompt_tokens':prompt_tokens,'completion_tokens':completion_tokens})
    def close(self,task_id):
        with self.lock:
            t=self.tasks[task_id]
            if t['closed'] or any(a['task_id']==task_id and a['status']=='in_flight' for a in self.attempts.values()):raise ValueError('task not closable')
            t['closed']=True;self.events.append({'event':'close','task_id':task_id})
    def snapshot(self):
        with self.lock:
            return {'caps':self.caps,'tasks':deepcopy(self.tasks),'attempts':deepcopy(self.attempts),'events':deepcopy(self.events),
                'buckets':{b:{'attempts_spent':sum(t['used'] for t in self.tasks.values() if t['bucket']==b),
                    'committed_or_spent':self._committed(b),'remaining_unreserved':self.caps[b]-self._committed(b)} for b in self.caps},
                'known_prompt_tokens':sum(a['prompt_tokens'] or 0 for a in self.attempts.values()),
                'known_completion_tokens':sum(a['completion_tokens'] or 0 for a in self.attempts.values()),
                'unknown_token_attempts':sum(a['prompt_tokens'] is None or a['completion_tokens'] is None for a in self.attempts.values())}
