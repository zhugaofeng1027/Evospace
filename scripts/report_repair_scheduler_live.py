"""Report actual completed fresh screening; never imputes missing arm results."""
from pathlib import Path
from collections import Counter
import json,statistics
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'exp/locomo/qwen3.6-flash/repair_scheduler_live_20260907'
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def main():
 pre=read(OUT/'common_r1.json');source=next(ROOT/k for k in pre['source_hashes'] if k.endswith('round_1_candidate/query_results.jsonl'))
 baseline=statistics.mean(r['f1'] for r in rows(source));arms={}
 for arm in ['random','fewest_attempts','frozen','online']:
  ds=sorted((OUT/arm).glob('round_*_decision.json'));record=[]
  for p in ds:
   d=read(p);n=d['round'];events=[e for f in (OUT/arm).glob(f'round_{n}_*/**/provider_attempts.jsonl') for e in rows(f)]
   finishes=[e for e in events if e['event']=='finish'];usage=[e.get('response',{}).get('usage') or {} for e in finishes]
   record.append({'round':n,'promoted':d['promoted'],'committed_f1':d['committed_f1'],'gain_from_shared_R1_pp':100*(d['committed_f1']-baseline),
    'selected':len(d['selected_qids']),'valid_feedback':sum(f['success'] is not None for f in d['feedback']),'candidate_success':sum(f['success'] is True for f in d['feedback']),
    'candidate_delta_pp':100*d['paired_candidate_delta']['mean_delta_f1'],'non_target_delta_pp':100*d['non_target_delta']['mean_delta_f1'],
    'provider_attempts':sum(e['event']=='start' for e in events),'failed_provider_attempts':sum(not e['success'] for e in finishes),
    'known_prompt_tokens':sum(u.get('prompt_tokens',0) for u in usage),'known_completion_tokens':sum(u.get('completion_tokens',0) for u in usage),'missing_usage_attempts':sum(not u for u in usage)})
  arms[arm]=record
 complete=all(len(r)==2 for r in arms.values());result={'complete':complete,'shared_R1_f1':baseline,'arms':arms,'claim_status':'single_seed_screening_not_confirmatory' if complete else 'incomplete_no_winner','same_pool':True}
 (OUT/'results_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 lines=['# 调度策略真实筛查结果','',f'完成状态：{complete}。共同 R1 F1={baseline*100:.4f}。单 seed，只作筛查。','', '| 臂 | 轮 | 提交 | 提交状态F1 | 相对R1 pp | provider尝试 |','|---|---:|---|---:|---:|---:|']
 for arm,rs in arms.items():
  for r in rs:lines.append(f"|{arm}|{r['round']}|{r['promoted']}|{r['committed_f1']*100:.4f}|{r['gain_from_shared_R1_pp']:+.4f}|{r['provider_attempts']}|")
 lines+=['','不同实际成本必须按共同成本阶梯前沿比较，表中终点不能直接宣称同预算赢家。拒绝候选保留影子状态；fresh漂移可使提交状态分数变化。缺失调用/未完成臂不填0。', '完整原始请求、响应和错误在各阶段 provider_attempts.jsonl，原 QA 行及验收在 query_results.jsonl 和 decision.json。']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
