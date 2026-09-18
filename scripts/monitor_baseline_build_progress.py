"""Read-only A-Mem/MemBank construction monitor. No QA or provider calls."""
import argparse,json,re,sys,time
from pathlib import Path
from monitor_baseline_progress import read,bar,alive,tail
ROOT=Path(__file__).resolve().parents[1]
BASE='qwen3.6-flash/baselines_full_single_seed_20260911'
_stats={}
def cache(path):
    # Incremental ledger scan; partial trailing records are retried next refresh.
    try:
        size=path.stat().st_size
        pos,total,known,tokens,hits=_stats.get(path,(0,0,0,0,0))
        if size<pos:pos=total=known=tokens=hits=0
        with path.open('rb') as f:
            f.seek(pos)
            while True:
                line=f.readline()
                if not line or not line.endswith(b'\n'):break
                pos=f.tell()
                try:r=json.loads(line)
                except ValueError:continue
                if r.get('event')!='response' or r.get('status')!=200 or r.get('stage','build')!='build':continue
                total+=1;u=r.get('body',{}).get('usage') or {};v=(u.get('prompt_tokens_details') or {}).get('cached_tokens')
                if v is not None:known+=1;tokens+=u.get('prompt_tokens',0);hits+=v
        _stats[path]=(pos,total,known,tokens,hits)
        return (f'{hits/tokens:.2%}' if tokens else 'N/A')+f'（字段 {known}/{total}）'
    except OSError:return 'N/A'
def snapshot():
    loc=ROOT/'exp/locomo'/BASE;mem=ROOT/'exp/membench'/BASE
    l=read(loc/'progress.json');m=read(mem/'progress.json')
    lines=[time.strftime('%Y-%m-%d %H:%M:%S')+' | A-Mem / MemBank 建库进度',
           '仅建库；QA 暂停。百分比为已完成库数量，不代表剩余时间。']
    for run,label,total,done in [(loc,'A-Mem · LoCoMo',10,len(list((loc/'builds/a-mem').glob('*/RETRIEVAL_COMPLETE.json')))),(mem,'MemBank · Lowlevel-504',504,len(list((mem/'memorybank').glob('*/memory_state.json'))))]:
        proc=read(run/'process.json')
        lines+=['',label+' '+bar(done,total),f"调度器 PID={proc.get('pid','?')} {alive(proc.get('pid'))}"]
        if run==loc:
            for j in l.get('jobs',[]):
                if j.get('method')!='a-mem' or j.get('status')!='running':continue
                out=loc/'builds/a-mem'/j['sample_id'];log=loc/'logs'/('a-mem_'+j['sample_id']+'.log')
                matches=re.findall(r'build (\d+)/(\d+)',tail(log))
                cursor=read(out/'build_cursor.json').get('completed_turns')
                progress=bar(cursor if cursor is not None else int(matches[-1][0]),int(matches[-1][1])) if matches else f'已保存 {cursor or 0} turns；恢复/初始化中'
                lines.append(f"  {j['sample_id']} {progress} | {alive(j.get('pid'))} | input_token_cache_hit={cache(out/'api_attempts.jsonl')}")
            if l.get('halted'):lines.append('状态：已暂停，查看 run.log 中最新错误')
        else:
            pending=[]
            for p in (mem/'memorybank').glob('*/progress.json'):
                if (p.parent/'memory_state.json').exists():continue
                pending.append(p)
            for p in sorted(pending,key=lambda x:x.stat().st_mtime,reverse=True)[:4]:
                d=read(p);age=int(time.time()-p.stat().st_mtime)
                lines.append(f"  {p.parent.name} {bar(d.get('completed',0),d.get('total',1))} | {d.get('stage','?')} | 更新 {age}s 前 | input_token_cache_hit={cache(p.parent/'api_attempts.jsonl')}")
            lines.append(f"活跃调度任务：{len(m.get('active',[]))}；状态={m.get('status','未知')}")
            if m.get('failure'):lines.append('错误：'+str(m['failure']))
    lines+=['','缓存率按建库成功响应的 cached_tokens / input_tokens 计算；缺字段显示 N/A。','Ctrl+C 只退出监控，不停止实验。']
    return '\n'.join(lines)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--once',action='store_true');p.add_argument('--interval',type=float,default=5);a=p.parse_args()
    try:
        while True:
            text=snapshot()
            if not a.once and sys.stdout.isatty():print('\033[2J\033[H',end='')
            print(text,flush=True)
            if a.once:break
            time.sleep(max(1,a.interval))
    except KeyboardInterrupt:pass
if __name__=='__main__':main()
