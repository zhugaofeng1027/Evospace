"""Frozen conversation-block paired bootstrap and two-look outer gate."""
import random
import statistics
from .executor import save


def paired(rows_a, rows_b, cohort):
    a={r['qid']:r['f1'] for r in rows_a};b={r['qid']:r['f1'] for r in rows_b}
    ids=set(cohort)
    if not ids <= a.keys() or not ids <= b.keys():raise ValueError('incomplete cohort')
    return {q:b[q]-a[q] for q in sorted(ids)}


def bootstrap(pairs, seed, path, draws=100000):
    if not pairs or len(pairs)>2:raise ValueError('invalid replicates')
    keys=set(pairs[0])
    if not keys or any(set(p)!=keys for p in pairs):raise ValueError('cohort mismatch')
    values={q:statistics.mean(p[q] for p in pairs) for q in sorted(keys)}
    blocks=sorted({q for q in keys})
    sums=[sum(v for q,v in values.items() if q==c) for c in blocks]
    counts=[sum(q==c for q in keys) for c in blocks]
    rng=random.Random(seed);samples=[]
    # Exact generator, seed, block order and input differences are sufficient to
    # reconstruct every draw; avoid redundant multi-megabyte index arrays.
    for _ in range(draws):
        indices=[rng.randrange(len(blocks)) for _ in blocks]
        samples.append(sum(sums[i] for i in indices)/sum(counts[i] for i in indices))
    samples.sort()
    def quantile(q):
        pos=(len(samples)-1)*q;i=int(pos)
        return samples[i]+(samples[min(i+1,len(samples)-1)]-samples[i])*(pos-i)
    result={'n':len(keys),'mean_delta_f1':statistics.mean(values.values()),
            'conversation_block_bootstrap_95_ci':[quantile(.025),quantile(.975)],
            'corrected_lower':quantile(.05/16),'corrected_upper':quantile(1-.05/16),
            'replicates':len(pairs),'seed':seed,'draws':draws,'blocks':blocks,
            'paired_differences':pairs,'generator':'random.Random(seed).randrange(len(blocks)); block-count draws per replicate',
            'finite_sample_fwer_guarantee':False,'resampling_unit':'MemBench sample (one query per sample)'}
    save(path,result);return result


def gate(gain, safety, exposures, scoped, look):
    safety_pass=safety>=-.005
    gain_pass=gain>0
    exposure_pass=not scoped or exposures==0
    repeat=look==1 and -.010<=safety<-.005 and gain_pass and exposure_pass
    reasons=[]
    if not gain_pass:reasons.append('gain')
    if not safety_pass:reasons.append('safety')
    if not exposure_pass:reasons.append('exposure')
    return {'accepted':gain_pass and safety_pass and exposure_pass,
            'repeat_safety':repeat,'reasons':reasons,'exposures':exposures,
            'gain_lower':gain,'safety_lower':safety,'look':look}
