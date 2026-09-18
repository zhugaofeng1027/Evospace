"""Offline policy primitives. No experiment runner or API client.

Propensities are conditional slot probabilities, never marginal inclusion rates.
"""
from dataclasses import dataclass, field
import math
import random

LAYERS=('answer_gap','retrieval_gap','extraction_gap')
CATEGORIES={1:'fact',4:'fact',2:'time',3:'reasoning'}

def group(layer,category,margin,threshold):
    if layer not in LAYERS or category not in CATEGORIES: raise ValueError('ineligible features')
    if margin is None: return layer+'|'+CATEGORIES[category]+'|missing'
    if not math.isfinite(margin) or not 0<=margin<=1: raise ValueError('invalid margin')
    return layer+'|'+CATEGORIES[category]+'|'+('high' if margin>threshold else 'low')

def locator_margin(record):
    if record.get('assignment_type')!='llm': return None
    ds=record.get('decisions',[])
    if len(ds)<2: return None
    try: a,b=(float(x['confidence']) for x in ds[:2])
    except (KeyError,ValueError,TypeError): return None
    if not all(math.isfinite(x) and 0<=x<=1 for x in (a,b)) or a<b: return None
    return round(a-b,12)

@dataclass
class Policy:
    p0: float
    n0: float=5.
    decay: float=.7
    frozen: bool=False
    counts: dict=field(default_factory=dict)
    last_round: int=0

    def __post_init__(self):
        if not 0<self.p0<1 or self.n0<=0 or not 0<self.decay<=1: raise ValueError('invalid prior')

    def score(self,key):
        if key.endswith('|missing'): return self.p0
        s,f=self.counts.get(key,(0.,0.))
        return (self.n0*self.p0+s)/(self.n0+s+f)

    def update(self,round_id,observations):
        """One completed batch per round; None denotes unavailable feedback.
        qid is only an integrity key, not a predictor. No sequential updates within a round.
        """
        if round_id!=self.last_round+1: raise ValueError('nonconsecutive or duplicate round')
        seen=set()
        for o in observations:
            if o['qid'] in seen: raise ValueError('duplicate feedback')
            seen.add(o['qid'])
            if o['success'] is not None and type(o['success']) is not bool: raise ValueError('nonbinary outcome')
        if not self.frozen:
            counts={k:[self.decay*s,self.decay*f] for k,(s,f) in self.counts.items()}
            for o in observations:
                if o['success'] is None or o['group'].endswith('|missing'): continue
                counts.setdefault(o['group'],[0.,0.])[0 if o['success'] else 1]+=1
            self.counts=counts
        self.last_round=round_id


def probabilities(candidates,epsilon=.2):
    """Candidates already satisfy budget/eligibility constraints. Uniform max-score ties."""
    if not 0<=epsilon<=1 or not candidates: raise ValueError('invalid sampling inputs')
    if len({c['qid'] for c in candidates})!=len(candidates): raise ValueError('duplicate candidate')
    if any(not math.isfinite(c['score']) for c in candidates): raise ValueError('nonfinite score')
    best=max(c['score'] for c in candidates)
    winners={c['qid'] for c in candidates if c['score']==best}
    return {c['qid']:epsilon/len(candidates)+(1-epsilon)/len(winners)*(c['qid'] in winners) for c in candidates}


def select(candidates,k,seed,epsilon=.2):
    if not 0<=k<=len(candidates): raise ValueError('invalid k')
    rng=random.Random(seed);remaining=sorted(candidates,key=lambda c:c['qid']);trace=[]
    for slot in range(k):
        p=probabilities(remaining,epsilon);u=rng.random();cumulative=0.;chosen=remaining[-1]
        for c in remaining:
            cumulative+=p[c['qid']]
            if u<cumulative: chosen=c;break
        trace.append({'slot':slot,'eligible_qids':[c['qid'] for c in remaining],
            'scores':{c['qid']:c['score'] for c in remaining},'conditional_probabilities':p,
            'selected_qid':chosen['qid'],'selected_slot_probability':p[chosen['qid']],
            'random_uniform':u,'marginal_inclusion_probability':None})
        remaining=[c for c in remaining if c['qid']!=chosen['qid']]
    return trace
