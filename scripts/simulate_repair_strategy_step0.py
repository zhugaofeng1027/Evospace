"""Offline sensitivity study, NOT an empirical strategy search. Stdlib only; no API."""
import hashlib
import itertools
import json
import math
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'refine-logs/repair_strategy_step0_20260907'
KEYS = ['T', 'L', 'E', 'I', 'A', 'K']
ORDER = ['E', 'I', 'L', 'A', 'T', 'K']
OPTIONS = {
    'T': ['host_keyword_gap', 'all_zero_f1', 'scheduler_posterior'],
    'L': ['keyword_lexical', 'self_guided_llm_top2'],
    'E': ['restatement_summary', 'verbatim_span_provenance'],
    'I': ['global_visible', 'query_scoped'],
    'A': ['round_mean_threshold', 'shadow_paired_ci'],
    'K': ['single_round', 'until_stop'],
}
V0 = dict.fromkeys(KEYS, 0)
HAND = {k: 1 for k in KEYS}

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')

def sid(s):
    return hashlib.sha256(json.dumps(s, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def effect(s, landscape):
    # All effect surfaces are declared assumptions. No component effect is fitted.
    if landscape == 'all_null':
        return 0.0
    if landscape == 'literal_proxy_unknown_zero':
        return .018*s['L'] + .013*s['I'] + .006*s['K']
    if landscape == 'distributed_bundle_unknown_A_zero':
        return .012*s['E'] + .018*s['L'] + .013*s['I'] + .008*(s['T'] > 0) + .006*s['K']
    if landscape == 'interaction_barrier':
        return .051*s['E']*s['L']*(s['T'] > 0) + .006*s['K']
    raise ValueError(landscape)

def search(landscape, sigma, repeats, rng, cap=12):
    # sigma means SD of one independent full-pass mean, NOT query SD.
    # Corrected strategy utility = terminal - own shadow: SD sqrt(2)*sigma.
    sd = math.sqrt(2)*sigma/math.sqrt(repeats)
    se_delta = 2*sigma/math.sqrt(repeats)
    current = V0.copy()
    incumbent = effect(current, landscape) + rng.gauss(0, sd)
    seen = {sid(current)}
    trace, accepted_components = [], set()
    passes = 2*repeats  # v0 evaluated in addition to <=12 proposals
    any_false_accept = False
    for sweep in range(2):
        changed = False
        for key in ORDER:
            eligible = []
            parent = current.copy()
            for option in range(len(OPTIONS[key])):
                candidate = {**parent, key: option}
                if option == parent[key] or sid(candidate) in seen:
                    continue
                if len(trace) >= cap:
                    break
                seen.add(sid(candidate))
                truth = effect(candidate, landscape)
                value = truth + rng.gauss(0, sd)
                delta = value-incumbent
                # Optimistic safety null: all true non-target effects are zero.
                # Scoped exposure passes by construction, not by a real audit.
                safety = rng.gauss(0, se_delta)
                passes += (6 if candidate['K'] else 2)*repeats
                gate = delta > 1.96*se_delta and abs(safety) <= 1.96*se_delta
                row = {'sweep': sweep+1, 'component': key, 'parent': parent,
                       'candidate': candidate, 'candidate_id': sid(candidate),
                       'true_effect': truth, 'observed_utility': value,
                       'true_edge_delta': truth-effect(parent, landscape),
                       'observed_edge_delta': delta, 'normal_proxy_ci': [delta-1.96*se_delta, delta+1.96*se_delta],
                       'safety_observed_delta': safety, 'gate_pass': gate, 'accepted': False}
                trace.append(row)
                if gate:
                    # Cost tie-break proxy; no provider costs have been measured.
                    efficiency = value/(6 if candidate['K'] else 2)
                    eligible.append((value, efficiency, candidate, row))
            if eligible:
                value, _, current, row = max(eligible, key=lambda e: (e[0], e[1], sid(e[2])))
                row['accepted'] = True
                incumbent = value
                accepted_components.add(key)
                any_false_accept |= row['true_edge_delta'] <= 0
                changed = True
            if len(trace) >= cap:
                break
        if not changed or len(trace) >= cap:
            break
    truth = effect(current, landscape)
    return {'final_strategy': current, 'exact_hand_T1': current == HAND,
            'hand_family_T1_or_T2': all(current[k] == 1 for k in KEYS if k != 'T') and current['T'] in (1, 2),
            'true_gain': truth, 'selected_observed_gain': incumbent,
            'true_H1_size_only': truth >= .03, 'true_H2_size_only': truth-effect(HAND, landscape) >= -.01,
            'H3_observed_three_components': len(accepted_components) >= 3,
            'H3_true_positive_components': len({r['component'] for r in trace if r['accepted'] and r['true_edge_delta'] > 0}),
            'kill_all_components_undetected': len(accepted_components) == 0,
            'kill_H3_below_three': len(accepted_components) < 3,
            'kill_true_gain_below_1pp': truth < .01,
            'any_false_accept': any_false_accept,
            'accepted_components': sorted(accepted_components),
            'candidate_evaluations': len(trace), 'upper_proxy_search_passes': passes, 'trace': trace}

def wilson(k, n):
    z=1.96; p=k/n; d=1+z*z/n
    center=(p+z*z/(2*n))/d
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [center-half, center+half]

def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    strategies=[dict(zip(KEYS, v)) for v in itertools.product(*(range(len(OPTIONS[k])) for k in KEYS))]
    spec={'status': 'OFFLINE_ONLY_NOT_AUTHORIZED_FOR_API', 'options': OPTIONS,
          'strategies': [{'id': sid(s), 'strategy': s} for s in strategies],
          'v0': V0, 'v_hand_primary_for_simulation': HAND,
          'v_hand_alternative': {**HAND, 'T': 2}, 'order': ORDER,
          'candidate_cap_excluding_v0': 12, 'maximum_sweeps': 2,
          'same_pool': True, 'network_calls': 0,
          'execution_semantics_pending': ['host equivalence', 'T2 initial policy state and budget', 'M0/R1 mismatch', 'changing target-set safety cohort', 'K multi-round terminal shadow', 'H3 kill ambiguity']}
    params={'seed':20260908, 'trials_per_cell':1000, 'sigmas_per_independent_pass':[.005,.0075,.01],
            'independent_repeats':[1,2], 'landscapes':['all_null','literal_proxy_unknown_zero','distributed_bundle_unknown_A_zero','interaction_barrier'],
            'noise':'Gaussian full-pass means; independent terminal and shadow; incumbent observation retained; no conversation bootstrap emulated',
            'safety':'true non-target delta zero, independent normal noise; scoped exposure assumed zero; optimistic sensitivity only',
            'landscape_formulas':{'all_null':'0','literal_proxy_unknown_zero':'.018 L + .013 I + .006 K; proxy assignments NOT isolated effects',
              'distributed_bundle_unknown_A_zero':'.012 E + .018 L + .013 I + .008 1[T>0] + .006 K; hypothetical allocation, not fitted',
              'interaction_barrier':'.051 E L 1[T>0] + .006 K; hypothetical interaction, not measured'},
            'not_estimated':['empirical convergence probability','actual API cost','component causal effect','block-bootstrap CI','generalization']}
    dump(OUT/'strategy_space.json',spec);dump(OUT/'simulation_parameters.json',params)
    dump(OUT/'freeze_manifest.json', {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [OUT/'strategy_space.json',OUT/'simulation_parameters.json',OUT/'inputs/REPAIR_STRATEGY_EVOLUTION_PLAN_v1.md',Path(__file__)]})
    return params

def main():
    params=freeze(); summary=[]
    with (OUT/'synthetic_trials.jsonl').open('w') as f:
        for li, landscape in enumerate(params['landscapes']):
            for si,sigma in enumerate(params['sigmas_per_independent_pass']):
                for repeats in params['independent_repeats']:
                    results=[]
                    for trial in range(params['trials_per_cell']):
                        seed=params['seed']+li*1000000+si*100000+repeats*10000+trial
                        r=search(landscape,sigma,repeats,random.Random(seed))
                        f.write(json.dumps({'synthetic':True,'landscape':landscape,'sigma':sigma,'repeats':repeats,'trial':trial,'seed':seed,**r},separators=(',',':'))+'\n')
                        results.append(r)
                    row={'landscape':landscape,'sigma':sigma,'repeats':repeats,'trials':len(results)}
                    for metric in ['exact_hand_T1','hand_family_T1_or_T2','true_H1_size_only','true_H2_size_only','H3_observed_three_components','kill_all_components_undetected','kill_H3_below_three','kill_true_gain_below_1pp','any_false_accept']:
                        k=sum(r[metric] for r in results); row[metric]={'rate':k/len(results),'monte_carlo_wilson_95_ci':wilson(k,len(results))}
                    for metric in ['true_gain','selected_observed_gain','candidate_evaluations','upper_proxy_search_passes']:
                        row[metric+'_mean']=statistics.mean(r[metric] for r in results)
                    row['components']={k:{'selected_rate':sum(k in r['accepted_components'] for r in results)/len(results),
                         'false_accept_trial_rate':sum(any(t['accepted'] and t['component']==k and t['true_edge_delta']<=0 for t in r['trace']) for r in results)/len(results)} for k in KEYS}
                    summary.append(row)
    dump(OUT/'simulation_summary.json',summary)
    mde=[]
    for sigma in params['sigmas_per_independent_pass']:
        for repeats in [1,2,3]:
            se=2*sigma/math.sqrt(repeats)
            mde.append({'sigma':sigma,'repeats':repeats,'delta_standard_error':se,'nominal_95_ci_halfwidth_pp':196*se,
                        'MDE_80pct_power_pp':100*(1.96+.8416212336)*se,
                        'MDE_80pct_bonferroni_12_pp':100*(statistics.NormalDist().inv_cdf(1-.05/24)+.8416212336)*se})
    dump(OUT/'mde.json',mde)
    dump(OUT/'cost_ledger.json',{'new_api_calls':0,'new_provider_tokens':0,'synthetic_trials':24000,'note':'Simulated pass counts are upper proxies, not observed costs. 12 K=1 candidates plus v0 can require 74 passes per replicate before hand/confirmation; 25-36 is not a hard bound.'})
    print(json.dumps({'cells':len(summary),'trials':24000,'new_api_calls':0,'output':str(OUT)}))

if __name__=='__main__':main()
