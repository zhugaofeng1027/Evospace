"""Frozen bundle versus coordinate simulation, empirically informed noise only."""
from pathlib import Path
import hashlib,itertools,json,math,random,statistics
from simulate_repair_strategy_step0 import OPTIONS,KEYS,V0,HAND,sid

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'refine-logs/repair_strategy_step0_v2_20260907'
SINGLES=[('E',),('I',),('L',),('A',),('T',),('K',)]
BUNDLES=[('E','L'),('E','L','I'),('E','L','T')]
def dump(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def effect(s,land):
    if land=='null':return 0.
    if land=='proxy_additive':return .018*s['L']+.013*s['I']+.006*s['K']
    if land=='interaction_ELI':return .051*s['E']*s['L']*s['I']+.006*s['K']
    if land=='interaction_ELT':return .051*s['E']*s['L']*(s['T']>0)+.006*s['K']
    raise ValueError(land)
def neighbors(parent,move):
    for vals in itertools.product(*([v for v in range(len(OPTIONS[k])) if v!=parent[k]] for k in move)):
        yield {**parent,**dict(zip(move,vals))}
def search(land,sigma,algo,gate,seed):
    rng=random.Random(seed);sd=math.sqrt(2)*sigma;se=2*sigma
    z=1.96 if gate=='nominal' else statistics.NormalDist().inv_cdf(1-.05/24)
    current=V0.copy();obs=rng.gauss(0,sd);seen={sid(current)};trace=[];passes=2;accepted=0
    families=([BUNDLES] if algo=='bundle' else [])+[[m] for m in SINGLES]
    for sweep in range(2):
        change=False
        for family in families:
            parent=current.copy();good=[]
            for move in family:
                for candidate in neighbors(parent,move):
                    if sid(candidate) in seen or len(trace)>=12:continue
                    seen.add(sid(candidate));truth=effect(candidate,land);value=truth+rng.gauss(0,sd)
                    delta=value-obs;safety=rng.gauss(0,se)
                    passed=delta>z*se and abs(safety)<=1.96*se
                    row={'sweep':sweep+1,'move':list(move),'parent':parent,'candidate':candidate,'id':sid(candidate),
                         'true_delta':truth-effect(parent,land),'observed_delta':delta,'ci_lower':delta-z*se,
                         'safety_delta':safety,'passed':passed,'accepted':False}
                    trace.append(row);passes+=6 if candidate['K'] else 2
                    if passed:good.append((value,value/(6 if candidate['K'] else 2),candidate,row))
            if good:
                obs,_,current,row=max(good,key=lambda x:(x[0],x[1],sid(x[2])))
                row['accepted']=True;accepted+=1;change=True
            if len(trace)>=12:break
        if not change or len(trace)>=12:break
    truth=effect(current,land)
    # Three fresh independent replicate means for each of terminal, v0, hand.
    # Each replicate uses strategy terminal minus own shadow, shared terminal
    # across both contrasts. This is a Gaussian power proxy, not real seeds.
    finals=[truth+rng.gauss(0,sd) for _ in range(3)]
    zeros=[rng.gauss(0,sd) for _ in range(3)]
    hands=[effect(HAND,land)+rng.gauss(0,sd) for _ in range(3)]
    d0=statistics.mean(a-b for a,b in zip(finals,zeros));dh=statistics.mean(a-b for a,b in zip(finals,hands))
    half=1.96*se/math.sqrt(3)
    return {'synthetic':True,'landscape':land,'sigma':sigma,'algorithm':algo,'gate':gate,'seed':seed,
      'final_strategy':current,'true_gain':truth,'H3_two_accepted_moves':accepted>=2,
      'true_gain_ge_3pp':truth>=.03,'kill_true_gain_lt_1pp':truth<.01,
      'any_false_accept':any(t['accepted'] and t['true_delta']<=0 for t in trace),
      'confirm_H1_proxy':d0>=.03 and d0-half>0,'confirm_H2_proxy':dh-half>=-.01,
      'confirm_delta0':d0,'confirm_delta_hand':dh,'confirmation_halfwidth':half,
      'candidate_count':len(trace),'search_pass_upper_proxy':passes,
      'confirmation_execution_pass_upper_proxy':3*((6 if current['K'] else 2)+2+6),
      'trace':trace}
def main():
    cal=json.loads((OUT/'noise_calibration.json').read_text())
    noises={'shadow_n4':cal['shadow_sample_sd_n4'],'drift_converted':cal['drift_R2_to_R5_single_pass_equivalent_if_independent'],
            'drift_raw_conservative':cal['drift_R2_to_R5_sd'],'block_SE_sensitivity':cal['block_SE_equivalent_sigma_sensitivity']}
    params={'seed':20260908,'trials_per_cell':1000,'noise_inputs':noises,'landscapes':['null','proxy_additive','interaction_ELI','interaction_ELT'],
            'algorithms':['coordinate','bundle'],'gates':['nominal','bonferroni12'],'candidate_cap':12,'sweeps':2,
            'bundle_family':BUNDLES,'single_families':SINGLES,'proposals_in_family':'change every named component; all alternative values; same incumbent within family; choose largest corrected observed gain, cost-proxy tie break',
            'primary_gate':'bonferroni12','primary_search':'bundle','noise_only_empirical':True,
            'effect_assumptions':{'null':'0','proxy_additive':'.018 L+.013 I+.006 K (not isolated measurements)',
             'interaction_ELI':'.051 E L I+.006 K (hypothetical)','interaction_ELT':'.051 E L 1[T>0]+.006 K (hypothetical)'},
            'safety':'optimistic true non-target delta zero, independent Gaussian noise, scoped exposure assumed zero',
            'family_false_accept_screen':'report Wilson upper CI; primary null criterion upper<=5% per noise input, not an empirical guarantee',
            'M0_binding':'public_start.json; all candidate memories and posterior state reset',
            'truth_claims':'H1/H2 confirmation is synthetic Gaussian proxy, not real 3-seed evidence; no exact-hand convergence criterion'}
    dump('simulation_parameters.json',params)
    dump('strategy_space.json',{'options':OPTIONS,'v0':V0,'v_hand':HAND,'strategies':[{'strategy':dict(zip(KEYS,x)),'id':sid(dict(zip(KEYS,x)))} for x in itertools.product(*(range(len(OPTIONS[k])) for k in KEYS))]})
    paths=[OUT/'simulation_parameters.json',OUT/'strategy_space.json',OUT/'public_start.json',OUT/'PREREGISTRATION.md',Path(__file__),ROOT/'scripts/simulate_repair_strategy_step0.py']
    dump('freeze_manifest.json',[{'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths])
    summaries=[];cell=0
    with (OUT/'synthetic_trials.jsonl').open('w') as f:
        for label,sigma in noises.items():
            for land in params['landscapes']:
                for algo in params['algorithms']:
                    for gate in params['gates']:
                        rs=[]
                        for trial in range(1000):
                            r=search(land,sigma,algo,gate,20260908+cell*10000+trial);r['noise_label']=label;r['trial']=trial
                            rs.append(r);f.write(json.dumps(r,separators=(',',':'))+'\n')
                        row={'noise_label':label,'sigma':sigma,'landscape':land,'algorithm':algo,'gate':gate,'trials':1000}
                        for key in ['H3_two_accepted_moves','true_gain_ge_3pp','kill_true_gain_lt_1pp','any_false_accept','confirm_H1_proxy','confirm_H2_proxy']:
                            p=sum(r[key] for r in rs)/1000;d=1+1.96**2/1000
                            c=(p+1.96**2/2000)/d;h=1.96*math.sqrt(p*(1-p)/1000+1.96**2/4000000)/d
                            row[key]={'rate':p,'wilson95':[c-h,c+h]}
                        for key in ['true_gain','candidate_count','search_pass_upper_proxy','confirmation_execution_pass_upper_proxy']:
                            row[key+'_mean']=statistics.mean(r[key] for r in rs)
                        row['both_confirmation_proxy_rate']=sum(r['confirm_H1_proxy'] and r['confirm_H2_proxy'] for r in rs)/1000
                        summaries.append(row);cell+=1
    dump('simulation_summary.json',summaries)
    mde=[]
    for label,sigma in noises.items():
        for repeats in [1,2,3]:
            for gate in params['gates']:
                z=1.96 if gate=='nominal' else statistics.NormalDist().inv_cdf(1-.05/24)
                se=2*sigma/math.sqrt(repeats)
                mde.append({'noise_label':label,'repeats':repeats,'gate':gate,'MDE80_pp':100*(z+.8416212336)*se})
    dump('mde.json',mde);dump('cost_ledger.json',{'new_API_calls':0,'synthetic_trials':64000,'costs_are_upper_proxies_not_provider_measurements':True,'maximum_search_passes_per_algorithm':74,'maximum_confirmation_execution_passes':42,'note':'No assumption bundle search reduces cost. Retry/diagnosis/locator/extraction and quota preflight cost must be added in real execution.'})
    print(json.dumps({'cells':cell,'trials':64000,'new_API_calls':0}))
if __name__=='__main__':main()
