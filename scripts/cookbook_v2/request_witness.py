"""Fixed answer-program inputs, including stochastic conditional branches.

This certifies observed inputs to the SAME frozen answer program, not equality
of sampled continuations or a distribution-free future score guarantee.
"""
from .core import digest


def answer_kernel(row):
    trace=row['trajectory'];steps=trace['reasoning'];cfg=trace['execution']['effective_retrieval_config']
    if cfg.get('reflection_rounds',0)!=0:raise ValueError('reflection unsupported')
    if not steps or steps[0].get('stage')!='answer_generation':raise ValueError('missing first answer')
    if any(s['stage'] not in ('answer_generation','answer_verification','cat5_freeform_retry') or 'messages' not in s for s in steps):raise ValueError('unknown/incomplete answer branch')
    initial=steps[0]
    # Under the frozen code, verification only additionally reads the sampled
    # answer. Cat5 fallback reads that answer, category, count and MCQ flag, and
    # reuses the same question/retrieved records. Include all those fixed inputs.
    return digest({'messages':initial['messages'],'context':initial['context'],
        'retrieved_count':initial['retrieved_count'],'retrieved':trace['retrieval']['final_retrieved'],
        'question':row['question'],'category':row['category'],'config':cfg,
        'model':initial['model'],'base_url':initial['base_url']})


def audit(a,b,cohort,provider_parameters_equal):
    aa={r['qid']:r for r in a};bb={r['qid']:r for r in b};changed=[];unknown=[]
    for q in sorted(cohort):
        try:
            if answer_kernel(aa[q])!=answer_kernel(bb[q]):changed.append(q)
        except (KeyError,ValueError,TypeError):unknown.append(q)
    return {'n':len(cohort),'changed_qids':changed,'unknown_qids':unknown,
        'provider_parameters_equal':provider_parameters_equal,
        'passed':bool(cohort) and provider_parameters_equal and not changed and not unknown,
        'claim':'same inputs to frozen answer program incl. verification/Cat5 fallback, conditional on unchanged provider kernel; not equal realized scores'}
