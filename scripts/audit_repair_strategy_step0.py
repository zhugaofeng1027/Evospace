"""Independently inspect all synthetic traces and write a Chinese review report."""
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'refine-logs/repair_strategy_step0_20260907'

def read(n):return json.loads((OUT/n).read_text())
def write(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sid(s):return hashlib.sha256(json.dumps(s,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def main():
    space=read('strategy_space.json'); params=read('simulation_parameters.json')
    ids={x['id'] for x in space['strategies']};assert len(ids)==96
    groups={};count=0
    for line in (OUT/'synthetic_trials.jsonl').open():
        r=json.loads(line);assert r['synthetic'] is True
        assert len(r['trace'])<=12
        assert len({t['candidate_id'] for t in r['trace']})==len(r['trace'])
        accepted=set(); false=False
        for t in r['trace']:
            assert t['candidate_id']==sid(t['candidate']) and t['candidate_id'] in ids
            assert sum(t['candidate'][k]!=t['parent'][k] for k in t['parent'])==1
            se=2*r['sigma']/math.sqrt(r['repeats'])
            assert math.isclose(t['normal_proxy_ci'][0],t['observed_edge_delta']-1.96*se)
            gate=t['normal_proxy_ci'][0]>0 and abs(t['safety_observed_delta'])<=1.96*se
            assert t['gate_pass']==gate
            if t['accepted']:
                assert gate;accepted.add(t['component']);false|=t['true_edge_delta']<=0
        assert r['accepted_components']==sorted(accepted)
        assert r['H3_observed_three_components']==(len(accepted)>=3)
        assert r['any_false_accept']==false
        key=(r['landscape'],r['sigma'],r['repeats'])
        groups.setdefault(key,[]).append(r);count+=1
    assert count==24000 and len(groups)==24
    summary=read('simulation_summary.json')
    for row in summary:
        rs=groups[(row['landscape'],row['sigma'],row['repeats'])];assert len(rs)==1000
        for metric in ['exact_hand_T1','hand_family_T1_or_T2','true_H1_size_only','true_H2_size_only','H3_observed_three_components','any_false_accept']:
            assert row[metric]['rate']==sum(r[metric] for r in rs)/len(rs)
        for metric in ['true_gain','selected_observed_gain','candidate_evaluations','upper_proxy_search_passes']:
            assert math.isclose(row[metric+'_mean'],statistics.mean(r[metric] for r in rs))
    for entry in read('input_manifest.json'):
        assert hashlib.sha256((OUT/entry['copy']).read_bytes()).hexdigest()==entry['sha256']
    for name,h in read('freeze_manifest.json').items():
        p=OUT/name
        if not p.exists():p=OUT/'inputs'/name
        if not p.exists():p=ROOT/'scripts'/name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h
    audit={'status':'PASS','synthetic_trials_checked':count,'cells':24,'unique_strategies':96,
           'checks':['strategy hash and single-coordinate edges','candidate cap and no repeated candidates','normal-proxy CI and safety gate','accepted components and false accepts','summary recomputed from all traces','input and frozen code hashes'],
           'new_api_calls':0,'python':sys.version,'limits':'This validates simulator bookkeeping, not empirical component effects or true convergence.'}
    write('audit.json',audit)
    evidence=[
        {'claim':'coverage→SG ≈5.1pp','source':'inputs/02_REPORT.md','observed':'SG-scoped R1 DiD +0.0508, CI [0.0433,0.0592]','interpretation':'bundle effect, not E/T/L isolated contrast'},
        {'claim':'unscoped harm ≈1.3pp','source':'inputs/00_REPORT.md','observed':'non-target delta −0.012873; SG full delta +0.044231','interpretation':'non-target subgroup quantity; cannot assign +1.3pp to whole-dataset I effect'},
        {'claim':'oracle→SG ≈1.8pp','source':['inputs/00_REPORT.md','inputs/01_REPORT.md'],'observed':'0.044231 minus 0.025778 = 0.018453; target counts 464 versus 246','interpretation':'different interventions and target populations, not lexical→LLM coordinate contrast; oracle absent from 96-space'},
        {'claim':'iteration +0.6pp','source':'inputs/02_REPORT.md','observed':'this source has R2 +0.0050, CI [−0.0028,0.0116]','interpretation':'proposal +0.006 retained only as scenario parameter, not exact verified universal effect'},
        {'claim':'E/A isolated effects','observed':'not available in supplied evidence','interpretation':'zero imputation is assumption, not estimated null'},
        {'claim':'sigma_round 0.005–0.010','source':'inputs/REPAIR_STRATEGY_EVOLUTION_PLAN_v1.md','interpretation':'given range; not newly calibrated SD; noise/covariance interpretation unresolved'},
        {'claim':'M0=5149 and common_r1','source':['inputs/04_manifest.json','inputs/05_round_1_committed_memories.json','inputs/03_common_r1.json'],'observed':{'base_memory_count':read('inputs/04_manifest.json')['base_memory_count'],'R1_committed_memory_count':len(read('inputs/05_round_1_committed_memories.json'))},'interpretation':'different states; real execution must bind one exact snapshot plus matching baseline'},
    ]
    write('evidence_audit.json',evidence)
    lines=['# 修复策略进化第 0 步：结果与复核建议','',
      '**结论：完成 96 策略空间冻结和 24,000 次离线敏感性模拟；不放行真实搜索。不是方法判死，也没有真实策略进化的正/负实验结论。**','',
      '新增 API 调用为 0；每个假设面×噪声×重复次数运行1000次。输入、公式、随机种子、全部合成轨迹、代码与测试均随包交付。没有 search_trace.json 或 final_strategy.json 冒充真实实验。','',
      '## 1. 已完成与冻结边界','',
      '策略枚举与搜索顺序按附件保留，96个唯一SHA256策略id；最多12个新候选，不含v0；至多两遍。主模拟v_hand的T=1，另报T=1或2的集合匹配。所有真实模块实现、公共M0绑定和后续API工作仍待用户复核。','',
      '## 2. 证据不能拆成独立组件收益','',
      '| 附件量 | 查到的证据 | 第0步处理 |','|---|---|---|',
      '| coverage→SG +5.1pp | SG-scoped整套R1 DiD +5.08pp | 不归到E单组件 |',
      '| 隔离消除−1.3pp | unscoped非目标子集−1.2873pp | 不能当全体题的I增益 |',
      '| oracle→SG +1.8pp | 两次干预收益之差；目标数246 vs 464 | 不是L0→L1直接配对 |',
      '| 迭代+0.6pp | 已核查来源R2 +0.50pp，CI跨零 | +0.6只作附件情景参数 |',
      '| E/A与sigma | 无独立效应；sigma未重新定标 | 均标记假设 |','',
      '现有 common_r1 引用的R1已提交记忆为5675条，附件M0为5149条；不可直接复用为同一公共起点。审计依据是随包报告和快照，不是本次重新执行的因果分析。','',
      '## 3. 模拟结果（均为假设条件下的频率）','',
      '24格中命中完整人工策略集合均为0/1000。每格零成功的95% Wilson上界约0.383%，但这不是现实搜索成功概率。E或A被人为设零且只允许显著提升，精确回到人工策略的要求与输入假设冲突；不能据此判死方向。','',
      '| 假设面 | 单pass σ | 独立重复 | ≥3组件可检出 | 平均真收益pp | 至少一次误接受 | 平均候选数 |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        if r['sigma'] in (.005,.01):
            lines.append(f"| {r['landscape']} | {r['sigma']:.3f} | {r['repeats']} | {100*r['H3_observed_three_components']['rate']:.1f}% | {100*r['true_gain_mean']:.2f} | {100*r['any_false_accept']['rate']:.1f}% | {r['candidate_evaluations_mean']:.2f} |")
    lines += ['',
      'literal_proxy把1.8/1.3/0.6pp分别假设给L/I/K，其余置零；distributed_bundle人为把组合收益拆给E/L/I/T；interaction_barrier要求E、L、T同时开启才出现5.1pp。三者都不是已测真实效应面。全零面至少一次误接受约9.5–12.6%，说明逐步95%CI不等于全搜索5%误报控制。','',
      '互补效应情景下，即使无噪声、人工策略有5.7pp收益，严格单坐标搜索仍只能取得K的0.6pp：增加重复无法跨过需要同时改变多个组件的障碍。7项单元测试包括这个反例。','',
      '## 4. MDE与成本','',
      '假设σ是独立单pass均值的标准差，候选与当前分别做终态−影子，共四个独立均值，差值SE=2σ/√r。下面是两侧95%CI、80%功效的正态近似；真实conversation-block协方差未测，不能称真实MDE。','',
      '| σ | 重复r | 80%功效MDE pp | 12比较Bonferroni敏感性 pp |','|---|---:|---:|---:|']
    for r in read('mde.json'):
        lines.append(f"| {r['sigma']:.4f} | {r['repeats']} | {r['MDE_80pct_power_pp']:.2f} | {r['MDE_80pct_bonferroni_12_pp']:.2f} |")
    lines += ['',
      '两次独立重复不等于K=1的两轮修复：后者改变记忆与效应，不能按√2降噪。504题也不自动增加功效；需独立定标且MemBench主指标与LoCoMo F1不同。重复评测减少生成噪声，不等于增加独立对话。','',
      '25–36 pass只是估算，第二遍候选可继承K=1；12个候选都按3轮上界计，加v0可达74 pass/重复，尚未加人工参照和终点确认。平均模拟pass仅是上界代理，未模拟API调用或真正停机。','',
      '## 5. 用户复核后建议的下一版','',
      '1. 保留96枚举空间，先绑定5149条M0及对应fresh基线；明确T2初始状态、T0与T1/T2目标集差异及统一非目标安全cohort。','2. 不用“回到v_hand概率≥50%”作经验闸门；优先看预算内获得收益、与人工策略的质量差及未知组件的可辨识性。','3. 从已有完整配对日志估计候选−当前的对话级协方差，无法识别的组件保留未知；之后才决定是否增加重复或换数据集。','4. 若正式允许bundle跳跃，应作为预注册新搜索器或独立对照；本次严格单坐标实现不暗改。','5. 将H3失败（少于3）与强杀死条件（全不可检出）分开；明确H2非劣CI、内部A时序、K终态影子和多重比较方案。','6. 真跑仍等待本包复核。预算调度R3、转移门修订和跨backbone未执行。','',
      '## 6. 复现与交付','',
      '仓库根目录运行 `python3 scripts/simulate_repair_strategy_step0.py`，再运行 `python3 scripts/audit_repair_strategy_step0.py`；测试 `python3 -m unittest discover -s tests -p test_repair_strategy_step0.py -v`。仅标准库，无需API密钥。重新运行会覆盖本次模拟输出，复核建议在解压副本中进行。','',
      'audit.json核验24000轨迹、24格汇总、边约束、门控、输入和冻结代码哈希。压缩包只含本次第0步数据及实际使用的历史证据副本，不重复打包此前整个付费实验。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(audit,ensure_ascii=False))

if __name__=='__main__':main()
