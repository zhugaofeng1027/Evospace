"""Read-only live monitor for the dual-dataset SG ablation."""
import argparse,json,re,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'exp/ablation/subset_sg_20260910_v3'
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
def bar(x):
 k=int(28*min(1,max(0,x)));return '['+'█'*k+'░'*(28-k)+']'
def snapshot(root):
 jobs=[(b,s,v,n) for b,n,vs in [('locomo',300,['full','no_T','no_L','no_E','no_I']),('membench',252,['full','no_T','no_L','no_E'])] for s in [20260910,20260911] for v in vs]
 finished=[j for j in jobs if (root/j[0]/f'seed_{j[1]}'/j[2]/'qa/completed.json').exists()]
 try:log=(root/'run.log').read_text()
 except OSError:log=''
 lines=['SG 组件消融 | LoCoMo QA300 + MemBench QA252 | 两个 seed',f'整体配置完成 {bar(len(finished)/len(jobs))} {len(finished)/len(jobs):.1%} ({len(finished)}/{len(jobs)})','配置等权；百分比不表示耗时比例。Frozen 为复用基线，不计新配置。']
 labels={'full':'完整 SG','no_T':'−T 缺词触发','no_L':'−L 词法定位','no_E':'−E 整会话抽取','no_I':'−I 全局注入'}
 for b in ['locomo','membench']:
  for s in [20260910,20260911]:
   group=[j for j in jobs if j[0]==b and j[1]==s];n=sum(j in finished for j in group);lines.append(f'  {b} / {s}: {bar(n/len(group))} {n}/{len(group)}')
 active=next((j for j in jobs if j not in finished),None)
 if active:
  b,s,v,n=active;p=root/b/f'seed_{s}'/v;segment=log.rsplit(f'{b} seed={s} variant={v}',1)[-1];lines.append(f'当前：{b} / seed {s} / {labels[v]}')
  rr=read(p/'repair/completed.json')
  if not rr:
   found=re.findall(re.escape(v)+r': repair targets=(\d+)/(\d+).*calls=(\d+)/(\d+)',segment)
   if found:
    a,total,c,cap=map(int,found[-1]);lines.append(f'修复预算 {bar(c/cap)} {c/cap:.1%} ({c}/{cap} 调用；目标 {a}/{total})')
   else:lines.append('准备/定位/抽取中，等待任务记录')
  else:
   lines.append(f'修复完成：新增 {len(rr.get("new",[]))} 条；原始修复调用 {rr.get("attempts",0)}'+('（复用已有抽取，本阶段未重新调用）' if rr.get('reused_from') else ''))
   w=read(p/'qa/input_witness.json')
   if w:
    ids=set()
    try:
     for line in (p/'qa/fresh_rows.jsonl').read_text().splitlines():
      try:ids.add(json.loads(line)['qid'])
      except (ValueError,KeyError):pass
    except OSError:pass
    inherited=w.get('inherited',0);done=inherited+len(ids);lines.append(f'QA 结果 {bar(done/n)} {done/n:.1%} ({done}/{n}；继承 {inherited}，fresh {len(ids)})')
   else:
    vals=re.findall(re.escape(v)+r'/qa: local_input_preview=(\d+)/(\d+)',segment)
    if vals:
     x,y=map(int,vals[-1]);lines.append(f'本地输入核验 {bar(x/y)} {x/y:.1%} ({x}/{y})')
    else:lines.append('本地索引构建中：内部百分比不可观测')
   caches=[l for l in segment.splitlines() if l.startswith('local_index_cache:')]
   if caches:lines.append(caches[-1])
  hits=[l for l in segment.splitlines() if 'input_token_cache_hit=' in l]
  if hits:lines.append('当前配置最近 QA：'+hits[-1])
 else:lines.append('全部配置评测完成；'+('归档完成' if (root/'package.json').exists() else '等待汇总/归档'))
 status=read(root/'process_exit.json')
 if status:lines.append('进程退出状态：'+str(status))
 try:lines.append(f'日志距今 {time.time()-(root/"run.log").stat().st_mtime:.0f} 秒更新')
 except OSError:pass
 return '\n'.join(lines)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=DEFAULT);p.add_argument('--once',action='store_true');p.add_argument('--interval',type=float,default=2);a=p.parse_args()
 try:
  while True:
   if not a.once and sys.stdout.isatty():print('\033[2J\033[H',end='')
   print(snapshot(a.run),flush=True)
   if a.once:break
   time.sleep(max(.5,a.interval))
 except KeyboardInterrupt:pass
