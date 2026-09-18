from pathlib import Path
import json,statistics
import report_strategy_smoke_qa300 as base
P=base.ROOT/'exp/locomo/qwen3.6-flash/strategy_smoke_qa300_r2_20260907'
def main():
 base.OUT=P;base.main();d=json.loads((P/'v_hand/round_2/decision.json').read_text());cal=json.loads((P/'calibration.json').read_text());cost=json.loads((P/'cost_ledger.json').read_text());q=json.loads((P.parent.parent.parent.parent/'refine-logs/strategy_smoke_qa300_20260907/qa300_qids.json').read_text()) if False else None
 shadow={r['qid']:r for r in base.rows(P/'v_hand/round_2_shadow/query_results.jsonl')};cand={r['qid']:r for r in base.rows(P/'v_hand/round_2_candidate/query_results.jsonl')}
 cf=P/'v_hand/round_2_calibration/query_results.jsonl';cf=cf if cf.exists() else P/'v_hand/round_0_terminal/query_results.jsonl';cr={r['qid']:r for r in base.rows(cf)}
 hits=success=cached=inputs=ctokens=output=0
 for f in P.rglob('provider_attempts.jsonl'):
  events=base.rows(f);starts={e['id'] for e in events if e['event']=='start'};ends={e['id'] for e in events if e['event']=='finish'};assert starts==ends
  for e in events:
   if e['event']!='finish' or not e.get('success'):continue
   u=e['response'].get('usage') or {};c=(u.get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0;success+=1;cached+=c>0;inputs+=u.get('prompt_tokens',0);ctokens+=c;output+=u.get('completion_tokens',0)
 cat3=[qid for qid in d['selected_qids'] if int(shadow[qid]['trajectory']['input']['category'])==3] if any('category' in r['trajectory']['input'] for r in shadow.values()) else [qid for qid in d['selected_qids'] if int(shadow[qid]['trajectory']['input']['qa']['category'])==3]
 audit={'attempts':sum(x['attempts'] for x in cost),'errors':sum(x['errors'] for x in cost),'unresolved':sum(len(x['unresolved']) for x in cost),'request_cache_hit':cached/success,'input_cache_fraction':ctokens/inputs,'input_tokens':inputs,'cached_tokens':ctokens,'output_tokens':output,'calibration_answer_equal':sum(shadow[q]['answer']==cr[q]['answer'] for q in shadow) if 'answer' in next(iter(shadow.values())) else None,'cat3_targets':len(cat3),'cat3_improved':sum(cand[q]['f1']>shadow[q]['f1'] for q in cat3),'calibration':cal,'search_executed':False}
 (P/'FINAL_AUDIT.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
 lines=['# QA300 R2 与冻结规划校准','','仅真实第二轮检查，无搜索；3个QA pass。','','| cohort | n | F1增益pp | 95%CI pp |','|---|---:|---:|---|']
 for label,key in [('全体','paired_candidate_delta'),('目标','target_delta'),('F0','F0_delta'),('S0','S0_delta')]:
  x=d[key];lo,hi=x['conversation_block_bootstrap_95_ci'];delta=x['mean_delta_f1'];lines.append(f'| {label} | {x["n"]} | {100*delta if delta is not None else None} | {None if lo is None else [100*lo,100*hi]} |')
 lines+=['',f"提交={d['promoted']}；K would_continue={d['would_continue']}；实际按授权停止。",'',f"Shadow F1={statistics.mean(r['f1'] for r in shadow.values())*100:.3f}；candidate={statistics.mean(r['f1'] for r in cand.values())*100:.3f}。",'', '## 校准与成本','',json.dumps(audit,ensure_ascii=False,indent=2),'','仅一个同状态配对，不从中声称稳定sigma、全集安全功效或策略学习。S0门槛不放宽。']
 (P/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(audit,ensure_ascii=False))
if __name__=='__main__':main()
