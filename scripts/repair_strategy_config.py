"""Validated strategy configuration and pure admission logic. No API execution."""
from dataclasses import dataclass,asdict
import hashlib,json

@dataclass(frozen=True)
class RepairStrategy:
    T:int=0
    L:int=0
    E:int=0
    I:int=0
    A:int=0
    K:int=0

    def __post_init__(self):
        for k,v in asdict(self).items():
            if type(v) is not int or v not in range(3 if k=='T' else 2):
                raise ValueError(f'Invalid {k}: {v!r}')

    @property
    def strategy_id(self):
        return hashlib.sha256(json.dumps(asdict(self),sort_keys=True,separators=(',',':')).encode()).hexdigest()

def host_admission(candidate_mean, previous_committed_mean):
    """Matches local elitist config-loop strict inequalities, not full memory-hook equivalence."""
    delta=candidate_mean-previous_committed_mean
    if delta>.003:return {'committed':True,'label':'PROMOTED','delta':delta}
    if delta>0:return {'committed':True,'label':'SOFT_ADOPT','delta':delta}
    return {'committed':False,'label':'REJECTED','delta':delta}

def paired_admission(*, additions, net_ci_low, gained_context, lost_context,
                     scoped, unauthorized_exposures, non_target_context_changes, non_target_ci_high):
    """Strategy-internal A1 from attachment; outer S0 gate is separate."""
    safety=(not scoped or unauthorized_exposures==0) and (non_target_context_changes==0 or non_target_ci_high>=0)
    return bool(additions and net_ci_low>0 and gained_context>lost_context and safety)

def outer_gate(*, corrected_ci_low, s0_ci_low, scoped, unauthorized_exposures):
    return corrected_ci_low>0 and s0_ci_low>=-.005 and (not scoped or unauthorized_exposures==0)

def needs_terminal_pass(last_candidate_memory_hash, committed_memory_hash):
    return last_candidate_memory_hash!=committed_memory_hash

def should_continue(strategy, committed, net_delta, ci_low, ci_high, round_number):
    return bool(strategy.K and committed and round_number<3 and net_delta>=.01 and not ci_low<=0<=ci_high)

def bind_scoped_memory(memory, qids, session_id):
    """Drop unbound E0 entries; only same-conversation qids may receive them."""
    conv=session_id.split('::',1)[0]
    valid=sorted({q for q in qids if q.rsplit('-',1)[0]==conv})
    return {**memory,'target_qids':valid} if valid else None
