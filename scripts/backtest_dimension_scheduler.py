#!/usr/bin/env python3
"""Zero-call backtest of the three proposed scheduler signals.

This is deliberately an audit/proxy: historical logs do not contain a frozen
Tier-1 checklist, so the category signal is reconstructed from category-switch
differences in proposed configs and diagnosis text.
"""
import json, statistics
from pathlib import Path

ROOT=Path('/Users/zhugaofeng/project/EvolveMemory-cluster')
BASE=ROOT/'exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed'
OUT=ROOT/'experiments/scope_scheduler_backtest_20260913'

def load(p): return json.loads(Path(p).read_text())
def f(x,k): return float(x.get(k,0) or 0)

rows=[]
for seed_dir in sorted(BASE.glob('seed_*')):
    seed=seed_dir.name.split('_')[-1]
    croot=seed_dir/'config_evolution/native_config_loop'
    cfg={int(p.stem.split('_')[-1]):load(p) for p in croot.glob('round_[0-9].json')}
    prev_global=[]
    for r in sorted(cfg):
        if r==0: continue
        cur,pre=cfg[r],cfg.get(r-1,{})
        gain=f(cur,'f1')-f(pre,'f1')
        proposed=cur.get('proposed_next_config') or {}
        current=cur.get('config') or {}
        cat_keys=[k for k in proposed if k.startswith('locomo_cat') and proposed.get(k)!=current.get(k)]
        actual='category' if cat_keys else 'global'
        # pre-run proxy: recent committed config gains, with a small prior
        pred_global=max(prev_global[-2:],default=0.0)
        pred_cat=0.05*len(cat_keys)
        rows.append({'seed':seed,'stage':'config','round':r,'actual_dimension':actual,
                     'pred_global':pred_global,'pred_category':pred_cat,'pred_memory':0.0,
                     'actual_gain':gain,'accepted':bool(cur.get('state_committed') or cur.get('gate_passed')),
                     'evidence':'config_gain_history/category_switch_delta'})
        if cur.get('gate_passed'): prev_global.append(gain)
    mroot=seed_dir/'memory_evolution'
    md={int(p.name.split('_')[1]):load(p) for p in mroot.glob('round_*_decision.json') if p.name.split('_')[1].isdigit()}
    prior_hit,prior_gain=.33,.41
    for r in sorted(md):
        d=md[r]; target=int(d.get('sg_target_queries') or 0)
        actual_gain=f(d.get('candidate_minus_shadow') or {},'mean_delta_f1')
        pred_mem=target*prior_hit*prior_gain/1986
        rows.append({'seed':seed,'stage':'memory','round':r,'actual_dimension':'memory',
                     'pred_global':0.0,'pred_category':0.0,'pred_memory':pred_mem,
                     'actual_gain':actual_gain,'accepted':bool(d.get('sg_promoted')),
                     'evidence':'target_queries*rolling_hit_rate*rolling_per_hit_gain/N'})
        t=d.get('target_candidate_minus_shadow') or {}
        # Update rolling estimates from this round only after scoring it.
        zero_to_positive=t.get('zero_to_positive')
        if zero_to_positive is not None and target:
            prior_hit=max(0.0,min(1.0,float(zero_to_positive)/target))
        elif target:
            prior_hit=max(0.05,min(0.8,actual_gain*1986/target/.41))
        if target and prior_hit>0: prior_gain=max(0.05,min(1.0,actual_gain*1986/target/prior_hit))

OUT.mkdir(parents=True,exist_ok=True)
(OUT/'backtest_rows.json').write_text(json.dumps(rows,indent=2)+'\n')
for row in rows: row['winner']=max(('global','category','memory'),key=lambda k:row['pred_'+k])
summary={'n_rows':len(rows),'config_rows':sum(r['stage']=='config' for r in rows),'memory_rows':sum(r['stage']=='memory' for r in rows),
 'winner_matches_actual':sum(r['winner']==r['actual_dimension'] for r in rows),
 'winner_match_rate':sum(r['winner']==r['actual_dimension'] for r in rows)/len(rows),
 'caveat':'category signal is a proxy; historical Tier-1 checklist is not serialized'}
(OUT/'REPORT.json').write_text(json.dumps(summary,indent=2)+'\n')
lines=['# Dimension scheduler backtest (zero provider calls)','',json.dumps(summary,indent=2),'','|seed|stage|round|actual|pred global|pred category|pred memory|actual gain|winner|match|','|---|---|---:|---|---:|---:|---:|---:|---|---|']
for r in rows:
 lines.append(f"|{r['seed']}|{r['stage']}|{r['round']}|{r['actual_dimension']}|{r['pred_global']:.4f}|{r['pred_category']:.4f}|{r['pred_memory']:.4f}|{r['actual_gain']:.4f}|{r['winner']}|{'yes' if r['winner']==r['actual_dimension'] else 'no'}|")
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(summary))
