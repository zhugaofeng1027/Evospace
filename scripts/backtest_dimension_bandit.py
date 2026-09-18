#!/usr/bin/env python3
"""Offline contextual-bandit replay for global/category/memory operators.
No provider calls. Rewards are logged paired gains divided by logged attempt cost.
"""
import json, math, statistics
from pathlib import Path
ROOT=Path('/Users/zhugaofeng/project/EvolveMemory-cluster')
BASE=ROOT/'exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed'
OUT=ROOT/'experiments/scope_scheduler_backtest_20260913'

def load(p): return json.loads(Path(p).read_text())
def gain(d): return float((d or {}).get('mean_delta_f1') or 0)
def attempts(root):
    n=0
    for p in root.rglob('api_cache_summary.json'):
        try:n+=int(load(p).get('provider_attempts') or load(p).get('logical_calls') or 0)
        except Exception:pass
    return max(n,1)

rows=[]
for sd in sorted(BASE.glob('seed_*')):
    seed=sd.name.split('_')[-1]; croot=sd/'config_evolution/native_config_loop'; mroot=sd/'memory_evolution'
    history={'global':[],'category':[],'memory':[]}; nseen={'global':0,'category':0,'memory':0}
    cfg={int(p.stem.split('_')[-1]):load(p) for p in croot.glob('round_[0-9].json')}
    for r in sorted(cfg):
        if r==0: continue
        d=cfg[r]; prev=cfg.get(r-1,{})
        actual_gain=float(d.get('f1',0))-float(prev.get('f1',0))
        imp=' '.join(d.get('improvements') or [])
        actual='category' if any(k in imp for k in ('locomo_cat','per_category_overrides')) else 'global'
        cost=max(1,attempts(croot/f'round_{r}'))
        # Contextual score: empirical posterior mean reward/call + offline priors.
        pri={'global':0.05,'category':0.03,'memory':0.02}
        pred={a:(statistics.fmean(history[a]) if history[a] else pri[a])/cost for a in pri}
        chosen=max(pred,key=pred.get)
        rows.append({'seed':seed,'stage':'config','round':r,'actual':actual,'chosen':chosen,'pred':pred,'gain':actual_gain,'cost':cost})
        history[actual].append(actual_gain); nseen[actual]+=1
    md={int(p.name.split('_')[1]):load(p) for p in mroot.glob('round_*_decision.json') if p.name.split('_')[1].isdigit()}
    for r in sorted(md):
        d=md[r]; actual_gain=gain(d.get('candidate_minus_shadow')); target=int(d.get('sg_target_queries') or 0)
        cost=max(1,attempts(mroot/f'round_{r}_sg_scoped'))
        hit=.33 if not history['memory'] else max(.05,min(.8,history['memory'][-1]*1986/max(target,1)/.41))
        mem_pred=target*hit*.41/1986
        pri={'global':0.05,'category':0.03,'memory':mem_pred}
        pred={a:(statistics.fmean(history[a]) if history[a] else pri[a])/cost for a in pri}
        chosen=max(pred,key=pred.get)
        rows.append({'seed':seed,'stage':'memory','round':r,'actual':'memory','chosen':chosen,'pred':pred,'gain':actual_gain,'cost':cost})
        history['memory'].append(actual_gain); nseen['memory']+=1

for x in rows:x['match']=x['chosen']==x['actual']
summary={'n_rows':len(rows),'matches':sum(x['match'] for x in rows),'match_rate':sum(x['match'] for x in rows)/len(rows),
 'config_rows':sum(x['stage']=='config' for x in rows),'memory_rows':sum(x['stage']=='memory' for x in rows),
 'memory_match_rate':sum(x['match'] for x in rows if x['stage']=='memory')/sum(x['stage']=='memory' for x in rows),
 'caveats':['offline replay is observational, not counterfactual','Tier-1 checklist is not serialized; category signal uses logged switch/proposal text']}
OUT.mkdir(parents=True,exist_ok=True);(OUT/'BANDIT_REPORT.json').write_text(json.dumps(summary,indent=2)+'\n');(OUT/'BANDIT_ROWS.json').write_text(json.dumps(rows,indent=2)+'\n')
lines=['# Offline dimension bandit replay','',json.dumps(summary,indent=2),'','|seed|stage|round|actual|chosen|gain|cost|match|','|---|---|---:|---|---|---:|---:|---|']
for x in rows:lines.append(f"|{x['seed']}|{x['stage']}|{x['round']}|{x['actual']}|{x['chosen']}|{x['gain']:.4f}|{x['cost']}|{'yes' if x['match'] else 'no'}|")
(OUT/'BANDIT_REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(summary))
