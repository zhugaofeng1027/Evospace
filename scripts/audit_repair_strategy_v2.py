"""Stream independent checks and produce reviewable offline report."""
import hashlib,json,math,statistics
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'refine-logs/repair_strategy_step0_v2_20260907'
def read(n):return json.loads((OUT/n).read_text())
def dump(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
    counts=defaultdict(lambda:defaultdict(float));total=0
    metrics=['H3_two_accepted_moves','true_gain_ge_3pp','kill_true_gain_lt_1pp','any_false_accept','confirm_H1_proxy','confirm_H2_proxy']
    for line in (OUT/'synthetic_trials.jsonl').open():
        r=json.loads(line);assert r['synthetic'];assert len(r['trace'])==r['candidate_count']<=12
        assert len({t['id'] for t in r['trace']})==len(r['trace'])
        z=1.96 if r['gate']=='nominal' else statistics.NormalDist().inv_cdf(1-.05/24)
        se=2*r['sigma']
        for t in r['trace']:
            changed=[k for k in t['parent'] if t['parent'][k]!=t['candidate'][k]]
            assert set(changed)==set(t['move']) and len(changed)<=(1 if r['algorithm']=='coordinate' else 3)
            h=hashlib.sha256(json.dumps(t['candidate'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
            assert h==t['id'];assert math.isclose(t['ci_lower'],t['observed_delta']-z*se)
            assert t['passed']==(t['ci_lower']>0 and abs(t['safety_delta'])<=1.96*se)
            if t['accepted']:assert t['passed']
        assert r['H3_two_accepted_moves']==(sum(t['accepted'] for t in r['trace'])>=2)
        assert r['any_false_accept']==any(t['accepted'] and t['true_delta']<=0 for t in r['trace'])
        key=(r['noise_label'],r['landscape'],r['algorithm'],r['gate']);c=counts[key];c['n']+=1
        for m in metrics:c[m]+=r[m]
        for m in ['true_gain','candidate_count','search_pass_upper_proxy','confirmation_execution_pass_upper_proxy']:c[m]+=r[m]
        total+=1
    assert total==64000 and len(counts)==64
    summary=read('simulation_summary.json')
    for r in summary:
        c=counts[(r['noise_label'],r['landscape'],r['algorithm'],r['gate'])];assert c['n']==1000
        for m in metrics:assert r[m]['rate']==c[m]/1000
        for m in ['true_gain','candidate_count','search_pass_upper_proxy','confirmation_execution_pass_upper_proxy']:
            assert math.isclose(r[m+'_mean'],c[m]/1000,abs_tol=1e-12)
    for e in read('input_manifest.json'):
        assert hashlib.sha256((OUT/e['copy']).read_bytes()).hexdigest()==e['sha256']
    for e in read('freeze_manifest.json'):
        assert hashlib.sha256((ROOT/e['path']).read_bytes()).hexdigest()==e['sha256']
    cal=read('noise_calibration.json');ps=read('public_start.json')
    assert ps['memory_count']==len(read('inputs/M0.json'))==5149
    assert set(ps['T1_T2_eligible_qids']).isdisjoint(ps['fixed_safety_qids'])
    assert len(ps['T1_T2_eligible_qids'])+len(ps['fixed_safety_qids'])==1986
    nulls=[r for r in summary if r['algorithm']=='bundle' and r['gate']=='bonferroni12' and r['landscape']=='null']
    dump('audit.json',{'status':'PASS','trials':total,'cells':64,'hashes_checked':True,'M0_count':5149,
      'fixed_target_pool':len(ps['T1_T2_eligible_qids']),'fixed_safety_pool':len(ps['fixed_safety_qids']),
      'primary_null_Wilson_upper_below_5pct_all_noise_cases':all(r['any_false_accept']['wilson95'][1]<=.05 for r in nulls),
      'new_API_calls':0,'not_claimed':['real strategy gains','real safety guarantee','actual 3-seed confirmation','official host reproduction verified']})
    lines=['# 第0步 v2：实测噪声、束搜索与放行边界','',
      '**离线校准通过：降低噪声后，预设互补情景中的束搜索能取得≥3pp，校正门控的全零家族误接受率上界低于5%。真实效应、真实安全与H3仍待验证；未启动任何API实验。**','',
      '共64格×1000次=64000合成轨迹；空间仍为96个策略，单坐标与束搜索各≤12候选；v1完整保留。','',
      '## 1. 噪声纠正','',
      f"四臂R2 shadow同状态均值SD（n=4）={cal['shadow_sample_sd_n4']:.10f}；各均值={cal['pass_means']}。用户该数复算一致。",
      f"R2–R5漂移分差SD={cal['drift_R2_to_R5_sd']:.10f}；独立等方差假设下换成单pass={cal['drift_R2_to_R5_single_pass_equivalent_if_independent']:.10f}。包含R1的五个分差SD={cal['drift_all5_sd']:.10f}。不能选择性把分差SD当单passSD，也不能称这些跨记忆状态的漂移为同一状态重复。",'',
      f"10个conversation的配对残差按block重采样5000次，保存4×4协方差及六种四pass对比SE。其SE/2中位数={cal['block_SE_equivalent_sigma_sensitivity']:.10f}，作为额外敏感性，不称重复运行SD。均值SD很小不等于conversation-block CI同样窄。",
      '四shadow只有一个seed四次运行，且记忆为R1后的5675条；对M0噪声的外推仍有限。模拟只使用实测噪声，不拟合组件收益。','',
      '## 2. 公共起点与策略状态','',
      f"已复制并hash绑定5149条M0、冻结D和1986题round0 fresh基线（F1={ps['baseline_f1']*100:.4f}）。固定候选池{len(ps['T1_T2_eligible_qids'])}题、共同安全池{len(ps['fixed_safety_qids'])}题，集合互斥且覆盖全体。历史baseline只作锚点，真跑重新评测。",
      'T2冷启动p0=.5/n0=5/空计数，不继承R1；T0诊断关键词、T1固定随机、T2后验排序的候选规则及qid适配语义见PREREGISTRATION。当前路径/数量可追溯，但未声称原历史运行保留过当前M0的哈希，也未完成官方宿主路径一致性验证。','',
      '## 3. 主结果（Bonferroni12，合成情景）','',
      '| 噪声 | 情景 | 搜索 | ≥3pp频率 | ≥2接受移动 | 平均真收益pp | 平均候选数 |',
      '|---|---|---|---:|---:|---:|---:|']
    for r in summary:
        if r['gate']=='bonferroni12' and r['noise_label'] in ['shadow_n4','block_SE_sensitivity'] and r['landscape']!='null':
            lines.append(f"| {r['noise_label']} | {r['landscape']} | {r['algorithm']} | {r['true_gain_ge_3pp']['rate']*100:.1f}% | {r['H3_two_accepted_moves']['rate']*100:.1f}% | {r['true_gain_mean']*100:.2f} | {r['candidate_count_mean']:.2f} |")
    lines+=['','束族含EL、ELI、ELT，后接各单项；先评估同族再择优。模拟的互补面已人为把收益放在这些束上，因此通过只能证明设计能跨越该类障碍，不证明真实世界一定互补或有5.1pp收益。',
      'H3不是终点质量的同义词：一个束就可能完成主要改善，K的第二次增益较小。按shadow噪声ELI/ELT束搜索H3仅47.8%/34.8%；block敏感性进一步下降。H3应保留独立待验证项，不能因为终点分数高就替它过线。','',
      '## 4. 误接受与MDE','',
      '| 噪声 | 束搜索门控 | 全零至少一次误接受 | Wilson95上界 |','|---|---|---:|---:|']
    for r in summary:
        if r['algorithm']=='bundle' and r['landscape']=='null':
            lines.append(f"| {r['noise_label']} | {r['gate']} | {r['any_false_accept']['rate']*100:.1f}% | {r['any_false_accept']['wilson95'][1]*100:.2f}% |")
    lines+=['','| 噪声 | 单重复名义MDE80 pp | 单重复校正MDE80 pp |','|---|---:|---:|']
    for label in read('simulation_parameters.json')['noise_inputs']:
        r=[r for r in read('mde.json') if r['noise_label']==label and r['repeats']==1]
        lines.append(f"| {label} | {r[0]['MDE80_pp']:.3f} | {r[1]['MDE80_pp']:.3f} |")
    lines+=['','MDE为Gaussian已知方差近似；校正门控比单次95%更保守。安全仍是假设真非目标效应零且CI含零的乐观代理，因此不能声称真实非干扰已验证。全零率也是条件模拟校准，不是任意自适应搜索的误报定理。','',
      '## 5. 成本与真实执行待复核项','',
      '束搜索未减少本实现候选数，常接近12上限；不沿用“束移动必然省成本”。账本中的74pass仅是内部循环上界，统一终态/M0评分可能另加26pass，保守搜索上界100pass/算法。3seed三策略内部执行至多42pass，统一终态对照另记；不是25–36pass加6pass即可完成。',
      'H1/H2终点确认明确3seed同时比较v0/v*/v_hand；同池，不当成未见对话泛化。确认模拟只是Gaussian代理，真实bootstrap需保存seed/conversation配对。',
      'PREREGISTRATION里提出的真实安全非劣容忍度0.5pp是待复核新增选项，未冻结为已获用户批准，也未用于模拟结论；可以保留原CI含零口径，但不能把“不显著”解释为安全保证。另需复核T0宿主等价fixture及K终态评分成本。',
      '**下一步：本包交用户复核，决定真实安全判据和预算后再实现/干跑执行器；本次没有真跑、补R3、修改旧验收或跨模型调用。**','',
      '## 复现','',
      '用包内inputs可直接运行模拟与审计：`python3 scripts/simulate_repair_strategy_v2.py`；`python3 scripts/audit_repair_strategy_v2.py`。模拟依赖随包v1模块的常量。`prepare_repair_strategy_v2.py`是历史取证脚本，需要原仓库路径；取证原始副本已全部随包，不必重新取证。测试：`python3 -m unittest discover -s tests -p test_repair_strategy_v2.py -v`。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(read('audit.json'),ensure_ascii=False))
if __name__=='__main__':main()
