from pathlib import Path
import json,hashlib,statistics
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'exp/locomo/qwen3.6-flash/strategy_smoke_qa300_20260907'
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(l) for l in p.read_text().splitlines()]
def main():
 before=read(P/'resume_before.json');changed=[rel for rel,h in before.items() if hashlib.sha256((P/rel).read_bytes()).hexdigest()!=h]
 critical=[rel for rel in before if rel.endswith(('provider_attempts.jsonl','api_calls.jsonl','query_results.jsonl'))]
 assert all(rel not in changed for rel in critical)
 passes=[]
 for f in sorted(P.glob('*/round_*/query_results.jsonl')):
  if '_part' in f.parent.name:continue
  r=rows(f);assert len(r)==len({x['qid'] for x in r})==300
  passes.append({'phase':str(f.parent.relative_to(P)),'queries':300,'mean_f1':statistics.mean(x['f1'] for x in r)})
 means=[statistics.mean(r['f1'] for r in rows(P/rel/'query_results.jsonl')) for rel in ['shared/round_0_baseline','v0/round_1_shadow','v_hand/round_1_shadow']]
 sd=statistics.stdev(means);tot={'attempts':0,'success':0,'error':0,'cached_requests':0,'input_tokens':0,'cached_tokens':0,'output_tokens':0};errors=[]
 for f in P.rglob('provider_attempts.jsonl'):
  es=rows(f);starts={e['id'] for e in es if e['event']=='start'};ends={e['id'] for e in es if e['event']=='finish'};assert starts==ends
  tot['attempts']+=len(starts)
  for e in es:
   if e['event']!='finish':continue
   if not e.get('success'):tot['error']+=1;errors.append({'stage':str(f.parent.relative_to(P)),'error':e.get('error')});continue
   tot['success']+=1;u=e['response'].get('usage') or {};c=(u.get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0
   tot['cached_requests']+=c>0;tot['input_tokens']+=u.get('prompt_tokens',0);tot['cached_tokens']+=c;tot['output_tokens']+=u.get('completion_tokens',0)
 d0=read(P/'v0/round_1/decision.json');dh=read(P/'v_hand/round_1/decision.json');new=read(P/'v_hand/round_1/repair/new_memories.json')
 a={'scope':'smoke_only_not_search_or_paper','full_passes':passes,'total_answer_rows':sum(x['queries'] for x in passes),'same_M0_pass_means':means,'sigma300_pass_mean_sample_sd':sd,'same_M0_pair_differences':[means[j]-means[i] for i in range(3) for j in range(i+1,3)],'totals':tot,'errors':errors,
 'resume':{'original_supervisor_check':'FAIL_all_files_equal','changed_files':changed,'raw_api_and_query_files_unchanged':True,'critical_files_checked':critical,'interpretation':'Derived api_cache_summary rewritten during same-stage resume; raw request/response and query files unchanged. Original FAIL preserved.'},
 'checks':{'A':'PASS_current_local_dual_path_67_memories_not_historical_upstream_certification','B':'PARTIAL_round_costs_in_separate_ledger_no_F0_cohort_summary','C':'PASS_phase_isolated_dispatch_no_content_hash_disjoint_requirement','D':'PASS_raw_records_unchanged_original_all_file_check_FAIL','E':'FAIL_zero_errors_requirement_3_timeouts_provider_billing_UNAVAILABLE','F':'WAIVED_user_explicit','G':'PARTIAL_v0_within_2sigma_PASS_v_hand_target_CI_lower_equals_zero_FAIL','H':'PARTIAL_stop_and_real_terminal_pass_checked_no_real_round2'},'v_hand_new_memories':len(new),'full_search_allowed':False}
 (P/'FINAL_AUDIT.json').write_text(json.dumps(a,ensure_ascii=False,indent=2)+'\n')
 lines=['# QA300 smoke 最终核验','', '**结果：7个完整pass、2100条答案已完成；两臂均回滚，未通过全量搜索放行标准。**','', '| 策略 | shadow F1 | candidate F1 | 配对变化pp（95%CI） | 目标数 | 目标变化pp（95%CI） | 提交 |','|---|---:|---:|---|---:|---|---|']
 for arm,d in [('v0',d0),('v_hand',dh)]:
  ss=statistics.mean(r['f1'] for r in rows(P/arm/'round_1_shadow/query_results.jsonl'));cs=statistics.mean(r['f1'] for r in rows(P/arm/'round_1_candidate/query_results.jsonl'));net=d['paired_candidate_delta'];t=d['target_delta']
  lines.append(f"| {arm} | {ss*100:.2f} | {cs*100:.2f} | {net['mean_delta_f1']*100:+.2f} [{net['conversation_block_bootstrap_95_ci'][0]*100:.2f}, {net['conversation_block_bootstrap_95_ci'][1]*100:.2f}] | {t['n']} | {t['mean_delta_f1']*100:+.2f} [{t['conversation_block_bootstrap_95_ci'][0]*100:.2f}, {t['conversation_block_bootstrap_95_ci'][1]*100:.2f}] | 否 |")
 lines += ['',f"v0提出67条，双路径录制响应回放一致；v_hand提出{len(new)}条，未授权qid新增记忆暴露为0。v0目标36题；v_hand有38个合格目标，但150次干预上限在38次定位后只容纳12个按9次预留的抽取批，最终选择7题。实际抽取消耗14次，预留未用额度不能事后补选。",'',
 '这说明按44/319线性缩小干预预算导致目标覆盖远低于方案预期，不能直接对照历史约+0.2的目标均值来判断方法成功。v_hand的目标CI下界等于0，正对照要求未通过；没有进入第二轮，因此没有真实多轮学习证据。','',
 f"P1/P2/P4同M0 pass均值为{[round(x*100,4) for x in means]}，样本SD={sd*100:.4f}pp。v0 candidate-shadow −1.2211pp位于±2SD（±{2*sd*100:.4f}pp）内，v0方向检查通过。三次均值只作小样本描述，不是可靠噪声定标。",'',
 '两臂最终记忆均为同一个M0。补跑终态F1分别60.64和58.64；后者相对其shadow−3.16pp不应解释为记忆损伤，因为未提交任何新增记忆。它显示fresh输出变化，仍需检查输出有效性/协议差异，不能用终态均值排名证明策略优劣。','',
 f"原始日志：{tot['attempts']}次provider尝试、{tot['success']}次成功、{tot['error']}次超时失败，均已记录且无未决请求。未发现429。请求缓存命中{100*tot['cached_requests']/tot['success']:.2f}%，输入token缓存比例{100*tot['cached_tokens']/tot['input_tokens']:.2f}%。",'',
 '恢复测试：第一批原始provider/API日志和150条答案哈希全部不变；仅api_cache_summary.json在恢复检查时被重写。原监督器把所有文件不变作为断言，因派生汇总变化而失败，原失败记录未覆盖。新增审计只澄清原始记录完整性，并非把整个旧检查重写为PASS。','',
 '机械检查：A当前双路径PASS；B部分字段仍缺（固定F0汇总、轮级成本内联），成本已有独立账本；C按真实dispatch口径通过；D原始记录通过、旧汇总断言失败；E三次超时且无供应商账单，不能通过“零失败/供应商对账”；F由用户取消；G中v0通过、v_hand正对照失败；H停止与真实终态已验证，R2链路仅mock、未实跑。','',
 '建议下一步先修报告/恢复审计器并澄清150次预算的覆盖目标，再预注册修订后的smoke；不要直接进入全量策略搜索，也不要事后补题或更改本次分数。']
 (P/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(a,ensure_ascii=False))
if __name__=='__main__':main()
