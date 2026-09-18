from pathlib import Path
import json,hashlib,statistics
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'exp/locomo/qwen3.6-flash/strategy_smoke_qa300_20260907'
def rows(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def main():
 ledger=[]
 for f in sorted(OUT.rglob('provider_attempts.jsonl')):
  es=rows(f);starts={e['id']:e for e in es if e['event']=='start'};ends={e['id']:e for e in es if e['event']=='finish'}
  usages=[e.get('response',{}).get('usage') or {} for e in ends.values()]
  ledger.append({'stage':str(f.parent.relative_to(OUT)),'attempts':len(starts),'success':sum(bool(e.get('success')) for e in ends.values()),'errors':sum(not e.get('success') for e in ends.values()),'unresolved':sorted(set(starts)-set(ends)),'input_tokens':sum(u.get('prompt_tokens',0) for u in usages),'output_tokens':sum(u.get('completion_tokens',0) for u in usages),'cached_tokens':sum((u.get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0 for u in usages)})
 decisions=[{'path':str(p.relative_to(OUT)),**json.loads(p.read_text())} for p in sorted(OUT.glob('*/round_*/decision.json'))]
 terminals={p.parent.name:json.loads(p.read_text()) for p in OUT.glob('*/terminal_summary.json')}
 result={'status':json.loads((OUT/'status.json').read_text()),'decisions':decisions,'terminals':terminals,'costs':ledger,'provider_billing_reconciliation':'UNAVAILABLE_client_provider_attempts_only','scope':'smoke_not_search_or_paper'}
 (OUT/'results_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 (OUT/'cost_ledger.json').write_text(json.dumps(ledger,indent=2))
 lines=['# QA300 smoke真实结果','',f"状态：{result['status']}",'','只作执行链路核验，不进入搜索或论文。供应商账单未获取，客户端记录不得冒充供应商账单对账。','','| 策略 | 轮 | 提交 | 配对F1变化pp | 实际目标数 |','|---|---:|---|---:|---:|']
 for d in decisions:lines.append(f"| {d['arm']} | {d['round']} | {d['promoted']} | {100*d['paired_candidate_delta']['mean_delta_f1']:.3f} | {len(d['selected_qids'])} |")
 for a,t in terminals.items():lines.append(f"\n{a}真实提交终态F1：{100*t['mean_f1']:.3f}；相对本策略M0 shadow：{100*t['meta_delta']['mean_delta_f1']:.3f}pp。")
 (OUT/'SMOKE_REPORT.md').write_text('\n'.join(lines)+'\n')
 print(json.dumps({'status':result['status'],'rounds':len(decisions),'terminals':terminals,'attempts':sum(x['attempts'] for x in ledger),'errors':sum(x['errors'] for x in ledger)},ensure_ascii=False))
if __name__=='__main__':main()
