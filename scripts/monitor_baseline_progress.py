"""Read-only baseline build/QA progress. Standard library only; no API calls."""
import argparse,json,os,re,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'exp/locomo/qwen3.6-flash/baselines_full_single_seed_20260911'

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}

def tail(path,size=65536):
    try:
        with path.open('rb') as f:
            f.seek(0,2);f.seek(max(0,f.tell()-size));return f.read().decode(errors='replace')
    except OSError:return ''

def bar(n,total):
    ratio=min(1,max(0,n/total)) if total else 0
    return '['+'█'*int(28*ratio)+'░'*(28-int(28*ratio))+f'] {ratio:6.1%} ({n}/{total})'

def alive(pid):
    if not pid:return '未知'
    try:os.kill(int(pid),0);return '运行中'
    except ProcessLookupError:return '已退出'
    except (ValueError,PermissionError):return '未知'

_cache_stats={}
def cache_rate(path):
    try:
        stamp=(path.stat().st_size,path.stat().st_mtime)
        if path in _cache_stats and _cache_stats[path][0]==stamp:return _cache_stats[path][1]
        known=total=cached=inputs=0
        for line in path.open():
            try:r=json.loads(line)
            except ValueError:continue
            if r.get('event')!='response' or r.get('status')!=200:continue
            total+=1;u=r.get('body',{}).get('usage') or {};d=u.get('prompt_tokens_details') or {}
            if 'cached_tokens' in d:
                known+=1;cached+=d['cached_tokens'] or 0;inputs+=u.get('prompt_tokens',0)
        value=(f'{cached/inputs:.2%}' if inputs else 'N/A')+f' (字段 {known}/{total})'
        _cache_stats[path]=(stamp,value);return value
    except OSError:return 'N/A'

def snapshot(run):
    d=read(run/'progress.json');jobs=d.get('jobs',[])
    lines=[time.strftime('%Y-%m-%d %H:%M:%S')+' | baseline 实时进度',
           'LoCoMo 全集 · qwen3.6-flash · 建库一次 + 单 seed QA',
           '进度分别按建库任务/答案数量统计，不代表剩余时间比例。']
    counts={m:len(list((run/'answers'/m).glob('*.json'))) for m in ['bm25','mem0','a-mem']}
    lines.append('总答题 '+bar(sum(counts.values()),5958))
    lines.append('QA cache hit rate='+cache_rate(run/'qa_api_attempts.jsonl'))
    for m,label in [('bm25','BM25-RAG'),('mem0','Mem0'),('a-mem','A-Mem')]:
        done=sum(j.get('status') in ['complete','complete_reused'] for j in jobs if j['method']==m)
        lines.extend(['',f'{label:8s} 建库 '+bar(done,10),f'{"":8s} 答题 '+bar(counts[m],1986)])
    active=[j for j in jobs if j.get('status')=='running']
    lines.extend(['',f'当前建库任务：{len(active)} 个（API 并发上限 256）'])
    for j in active:
        path=run/'logs'/f"{j['method']}_{j['sample_id']}.log"
        log=tail(path);matches=re.findall(r'build (\d+)/(\d+)',log)
        detail=bar(*map(int,matches[-1])) if matches else '初始化 / 等待第一条建库记录'
        age=f'{time.time()-path.stat().st_mtime:.0f}s' if path.exists() else '未知'
        lines.append(f"  {j['method']:5s} {j['sample_id']:8s} {detail} | {alive(j.get('pid'))} | 日志 {age} 前 | cache hit rate={cache_rate(run/'builds'/j['method']/j['sample_id']/'api_attempts.jsonl')}")
    proc=read(run/'process.json')
    lines.extend(['',f"调度器 PID={proc.get('pid','?')} {alive(proc.get('pid'))}；halted={d.get('halted','?')}；QA 失败={d.get('qa_failed','?')}"])
    if proc.get('shared_embedding'):
        pidfile=run/'shared_embedding.pid'
        try:pid=int(pidfile.read_text())
        except (OSError,ValueError):pid=None
        lines.append('共享本地 BGE 服务：'+alive(pid))
    report=read(run/'FINAL_REPORT.json')
    if report:lines.append('LoCoMo 报告状态：'+str(report.get('status')))
    # Discover the follow-on baseline run only, excluding cookbook/Table4 experiments.
    base=ROOT/'exp/membench/qwen3.6-flash'
    runs=sorted(base.glob('baselines_full_single_seed_*'),key=lambda p:p.stat().st_mtime) if base.exists() else []
    lines.append('')
    if not runs:lines.append('MemBench Lowlevel-504：等待接续，尚未发现运行目录。')
    else:
        p=runs[-1];r=read(p/'FINAL_REPORT.json');s=read(p/'progress.json')
        lines.append('MemBench Lowlevel-504：'+str(p.name))
        lines.append('状态：'+str(r.get('status',s.get('status','准备中'))))
        for m in ['recent','memgpt','memorybank']:
            n=r.get('methods',{}).get(m,{}).get('n')
            if n is not None:lines.append(m+' QA '+bar(n,504))
        if s:lines.append('进度记录：'+json.dumps(s,ensure_ascii=False)[:500])
    return '\n'.join(lines)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=DEFAULT)
    parser.add_argument('--once',action='store_true')
    parser.add_argument('--interval',type=float,default=2)
    args=parser.parse_args()
    try:
        while True:
            if not args.once and sys.stdout.isatty():print('\033[2J\033[H',end='')
            print(snapshot(args.run),flush=True)
            if args.once:break
            time.sleep(max(.5,args.interval))
    except KeyboardInterrupt:pass
