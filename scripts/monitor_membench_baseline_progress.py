"""Read-only MemBench Lowlevel504 baseline monitor, standard Python only."""
import argparse,json,sys,time
from pathlib import Path
from monitor_baseline_progress import read,bar,cache_rate,alive
ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'exp/membench/qwen3.6-flash/baselines_full_single_seed_20260911'

def snapshot(p):
    d=read(p/'progress.json');proc=read(p/'process.json')
    lines=[time.strftime('%Y-%m-%d %H:%M:%S')+' | MemBench baseline 实时进度',
           'Lowlevel-504 · qwen3.6-flash · 建库一次 + 单 seed QA',
           '共享 BGE；MemBench 独立 API 上限 256，双实验总上限 512；4 个独立样本任务。']
    input_tokens=cached_tokens=known=0
    for f in p.glob('*/*/answer.json'):
        u=read(f).get('raw_response',{}).get('usage') or {}
        detail=u.get('prompt_tokens_details') or {}
        if detail.get('cached_tokens') is not None:
            known+=1;input_tokens+=u.get('prompt_tokens',0);cached_tokens+=detail['cached_tokens']
    lines.append('已完成 QA cache hit rate='+ (f'{cached_tokens/input_tokens:.2%} ({cached_tokens:,}/{input_tokens:,} input tokens；{known} 次有字段)' if input_tokens else '等待首个含缓存字段的响应'))
    alln=0
    for method,label in [('recent','RecentMem'),('memgpt','MemGPT'),('memorybank','MemBank')]:
        n=len(list((p/method).glob('*/completed.json')));alln+=n
        built=len(list((p/method).glob('*/memory_state.json')))
        lines.extend(['',label+' 建库 '+bar(built,504),'          答题 '+bar(n,504)])
    lines.insert(3,'总答题 '+bar(alln,1512))
    lines.extend(['','当前任务：'])
    for method in ['recent','memgpt','memorybank']:
        for q in sorted((p/method).glob('*/progress.json')):
            if (q.parent/'completed.json').exists():continue
            x=read(q);error=read(q.parent/'failure.json')
            lines.append(f"  {method} {q.parent.name} {x.get('stage')} "+bar(x.get('completed',0),x.get('total',1))+' | cache hit rate='+cache_rate(q.parent/'api_attempts.jsonl')+(' | failure='+str(error) if error else ''))
    lines.append(f"调度器 PID={proc.get('pid','?')} {alive(proc.get('pid'))}；状态={d.get('status','启动中')}")
    if d.get('failure'):lines.append('错误：'+d['failure'])
    report=read(p/'FINAL_REPORT.json')
    if report:lines.append('报告状态：'+report.get('status','?'))
    return '\n'.join(lines)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--run',type=Path,default=DEFAULT);a.add_argument('--once',action='store_true');a.add_argument('--interval',type=float,default=2);args=a.parse_args()
    try:
        while True:
            if not args.once and sys.stdout.isatty():print('\033[2J\033[H',end='')
            print(snapshot(args.run),flush=True)
            if args.once:break
            time.sleep(max(.5,args.interval))
    except KeyboardInterrupt:pass
