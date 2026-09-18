"""Read-only historical calibration, copy exact inputs; no model/API imports."""
from pathlib import Path
import hashlib,itertools,json,math,random,shutil,statistics

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'refine-logs/repair_strategy_step0_v2_20260907'
H=ROOT/'exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/seed_20260903/memory_evolution'
LIVE=ROOT/'exp/locomo/qwen3.6-flash/repair_scheduler_live_20260907'
def dump(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def rows(p):return [json.loads(l) for l in p.read_text().splitlines()]
def main():
    (OUT/'inputs').mkdir(parents=True,exist_ok=True);sources=[]
    def copy(p,name):
        dest=OUT/'inputs'/name;shutil.copyfile(p,dest)
        x={'original':str(p.relative_to(ROOT)),'copy':str(dest.relative_to(OUT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()};sources.append(x);return x
    base=ROOT/'data/Users/zhugaofeng/project/EvolveMemory-cluster/data/extracted_memories.json'
    b=copy(base,'M0.json');assert len(json.loads(base.read_text()))==5149
    baseline=H/'EvolveMem2/round_0_frozen_config_baseline/query_results.jsonl'
    br=rows(baseline);assert len(br)==1986
    bm=copy(baseline,'M0_fresh_baseline.jsonl');copy(H/'manifest.json','historical_manifest.json')
    copy(LIVE/'runtime_manifest.json','live_runtime_manifest.json')
    copy(LIVE/'common_r1.json','live_common_r1.json')
    for name in ['run_repair_scheduler_live.py','run_evolvemem2_multiseed.py','run_frozen_memory_mechanism_ablation.py','run_three_arm_fresh_reeval.py']:
        copy(ROOT/'scripts'/name,name)
    cfg=json.loads((H/'manifest.json').read_text())['frozen_config']
    dump('public_start.json',{'M0':b,'baseline':bm,'memory_count':5149,'query_count':1986,'baseline_f1':statistics.mean(r['f1'] for r in br),
        'frozen_config':cfg,'source_seed':20260903,'source_model':'qwen3.6-flash',
        'binding_evidence':'Local code chain BASE_MEMORIES=memory_loop.MEMORIES=shared.MEMORIES plus historical manifest count; no historical cryptographic attestation of original bytes. Freeze current file hash for v2.',
        'baseline_use':'Historical anchor/cohort only, not fresh answer reuse for new candidate evaluation.',
        'T1_T2_eligible_qids':sorted(r['qid'] for r in br if r['f1']==0 and int(r['category'])!=5),
        'fixed_safety_qids':sorted(r['qid'] for r in br if r['f1']>0 or int(r['category'])==5),
        'same_pool':True})
    arms=['fewest_attempts','frozen','online','random'];rs=[]
    for arm in arms:
        p=LIVE/arm/'round_2_no_change_shadow/query_results.jsonl';copy(p,f'shadow_{arm}.jsonl');rs.append({r['qid']:r for r in rows(p)})
    qids=sorted(rs[0]);assert all(set(r)==set(qids) for r in rs)
    assert all(len({(r[q]['reference'],r[q]['question'],r[q]['config_id']) for r in rs})==1 for q in qids)
    means=[statistics.mean(r[q]['f1'] for q in qids) for r in rs];sd=statistics.stdev(means)
    blocks=sorted({q.rsplit('-',1)[0] for q in qids});counts=[];sums=[]
    for block in blocks:
        qs=[q for q in qids if q.rsplit('-',1)[0]==block];counts.append(len(qs));res=[0.0]*4
        for q in qs:
            values=[r[q]['f1'] for r in rs];avg=statistics.mean(values)
            res=[a+v-avg for a,v in zip(res,values)]
        sums.append(res)
    rng=random.Random(20260908);boot=[]
    for _ in range(5000):
        idx=[rng.randrange(len(blocks)) for _ in blocks];n=sum(counts[i] for i in idx)
        boot.append([sum(sums[i][j] for i in idx)/n for j in range(4)])
    av=[statistics.mean(v[j] for v in boot) for j in range(4)]
    cov=[[sum((v[j]-av[j])*(v[k]-av[k]) for v in boot)/(len(boot)-1) for k in range(4)] for j in range(4)]
    contrasts=[]
    for positive in itertools.combinations(range(4),2):
        weights=[1 if j in positive else -1 for j in range(4)]
        se=math.sqrt(max(0,sum(weights[j]*cov[j][k]*weights[k] for j in range(4) for k in range(4))))
        contrasts.append({'weights':weights,'bootstrap_centered_SE':se})
    drift=[]
    for n in range(1,6):
        p=H/f'round_{n}_decision.json';copy(p,p.name);d=json.loads(p.read_text())
        v=d.get('previous_to_shadow_drift') or d.get('fresh_no_op_vs_previous');drift.append(v['mean_delta_f1'])
    ds=statistics.stdev(drift[1:]);eff=statistics.median(r['bootstrap_centered_SE'] for r in contrasts)/2
    dump('noise_calibration.json',{'arms':arms,'pass_means':means,'shadow_sample_sd_n4':sd,
        'drift_R1_to_R5':drift,'drift_R2_to_R5_sd':ds,'drift_R2_to_R5_single_pass_equivalent_if_independent':ds/math.sqrt(2),
        'drift_all5_sd':statistics.stdev(drift),'blocks':blocks,'counts':counts,'block_residual_sums':sums,
        'block_bootstrap_replicates':5000,'block_residual_bootstrap_covariance':cov,'four_pass_contrasts':contrasts,
        'block_SE_equivalent_sigma_sensitivity':eff,
        'limits':['Four shadow runs only, one seed, shared R1 state (5675), not M0; transfers noise calibration only.',
          'R2-R5 drift SD is difference SD across different memory states, not four repeats of a single fixed memory.',
          'Block bootstrap conditions on four observed runs; query-centered residuals remove common task difficulty, preserve paired covariance. Not a calibrated distribution for future interventions.',
          'sigma-equivalent for block SE is sensitivity, not a new independent-pass SD.']})
    dump('input_manifest.json',sources)
    print(json.dumps({'shadow_sd':sd,'drift_sd':ds,'drift_single_pass_equivalent':ds/math.sqrt(2),'block_sigma_sensitivity':eff,'M0':5149}))
if __name__=='__main__':main()
