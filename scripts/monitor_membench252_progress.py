"""Read-only terminal progress from durable phase completions and run.log."""
import argparse,json,re,time,sys
from pathlib import Path
DEFAULT=Path(__file__).resolve().parents[1]/'exp/membench/qwen3.6-flash/table4_qa252_20260910'

def read(path):
 try:return json.loads(path.read_text())
 except (OSError,ValueError):return {}

def bar(value,width=28):
 n=int(width*min(1,max(0,value)));return '['+'█'*n+'░'*(width-n)+']'

def snapshot(root):
 phases=[]
 for seed in [20260910,20260911]:
  p=root/f'seed_{seed}'
  phases.append((seed,'Frozen QA',p/'frozen/completed.json'))
  for arm in ['random','coverage','fixed_sg']:
   phases.extend([(seed,f'{arm} repair',p/arm/'repair/completed.json'),(seed,f'{arm} QA',p/arm/'qa/completed.json')])
 done=sum(p.exists() for _,_,p in phases)
 lines=[f'MemBench QA252 四臂 | 两个 seed',f'整体阶段完成 {bar(done/len(phases))} {done/len(phases):5.1%} ({done}/{len(phases)})', '说明：阶段等权，不代表耗时比例；规划和打包单列。']
 active=next(((s,n,p) for s,n,p in phases if not p.exists()),None)
 if active:
  seed,name,p=active;lines.append(f'当前：seed {seed} / {name}')
  base=root/f'seed_{seed}'
  try:log=(root/'run.log').read_text();segment=log.rsplit(f'seed={seed}:',1)[-1]
  except OSError:segment=''
  if name.endswith('QA'):
   arm=name.split()[0];d=base/('frozen' if arm=='Frozen' else arm+'/qa');w=read(d/'input_witness.json')
   if w:
    inherited=w.get('inherited',0);freshfile=d/'fresh_rows.jsonl'
    try:count=len({json.loads(l)['qid'] for l in freshfile.read_text().splitlines() if l.strip()})
    except (OSError,ValueError):count=0
    total=inherited+count;lines.append(f'QA 结果 {bar(total/252)} {total/252:5.1%} ({total}/252；继承 {inherited}，fresh {count})')
   else:
    tag='frozen' if arm=='Frozen' else arm+'/qa'
    matches=re.findall(re.escape(tag)+r': local_input_preview=(\d+)/252',segment)
    if matches:
     n=int(matches[-1]);lines.append(f'本地输入核验 {bar(n/252)} {n/252:5.1%} ({n}/252)')
    else:lines.append('本地索引构建/准备中：内部百分比不可观测（不是 0%）')
  else:
   arm=name.split()[0];matches=re.findall(re.escape(arm)+r': repair targets=(\d+)/(\d+).*calls=(\d+)/(\d+)',segment)
   if matches:
    a,b,c,d=map(int,matches[-1]);lines.append(f'修复预算使用 {bar(c/d)} {c/d:5.1%} ({c}/{d} 调用；目标 {a}/{b})')
   else:lines.append('修复准备中；等待首个任务记录')
 else:lines.append('四臂全部完成；'+('归档记录已生成' if (root/'package.log').exists() else '等待汇总/归档'))
 try:
  loglines=(root/'run.log').read_text().splitlines();hits=[l for l in loglines if 'input_token_cache_hit=' in l]
  if hits:lines.append('最近 QA 缓存：'+hits[-1])
  age=time.time()-(root/'run.log').stat().st_mtime;lines.append(f'日志距今 {age:.0f} 秒更新；本地索引期间可能长时间无日志')
 except OSError:pass
 status=read(root/'process_exit.json')
 if status:lines.append('进程状态：'+str(status))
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
