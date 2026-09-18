"""Read-only journal telemetry; no model calls or scientific state mutations."""
import json,os,sys,time,subprocess
from pathlib import Path
from collections import defaultdict
run=Path(sys.argv[1]);pid=int(sys.argv[2]);offsets={};stats=defaultdict(lambda:dict(start=0,finish=0,error=0,input=0,cached=0));seen={}
def emit(s):
 with (run/'run.log').open('a') as f:f.write(time.strftime('%Y-%m-%d %H:%M:%S')+' [progress] '+s+'\n')
def rows(path):
 try:
  with path.open() as f:
   f.seek(offsets.get(str(path),0))
   while True:
    pos=f.tell();line=f.readline()
    if not line:break
    try:yield json.loads(line)
    except ValueError:f.seek(pos);break
   offsets[str(path)]=f.tell()
 except FileNotFoundError:pass
emit('telemetry attached; interval=15s; no API calls; index subprogress unavailable in current worker')
while True:
 for path in run.rglob('provider_attempts.jsonl'):
  rel=path.relative_to(run);parts=rel.parts
  kind='planning' if parts[0]=='planning' else ('localization' if 'locator' in parts else 'extraction' if 'extraction' in parts else 'QA')
  group='/'.join(parts[:2])+' '+kind
  st=stats[group]
  for e in rows(path):
   if e.get('event')=='start':st['start']+=1
   elif e.get('event')=='finish':
    st['finish']+=1;st['error']+=not e.get('success',False)
    u=(e.get('response') or {}).get('usage') or {};st['input']+=u.get('prompt_tokens',0) or 0
    st['cached']+=(u.get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0
 total={k:sum(s[k] for s in stats.values()) for k in ['start','finish','error','input','cached']}
 cache=f"{100*total['cached']/total['input']:.2f}%" if total['input'] else 'N/A'
 cpu=subprocess.run(['ps','-p',str(pid),'-o','stat=,%cpu=,etime='],capture_output=True,text=True).stdout.strip()
 emit(f"worker={pid} state/cpu/elapsed={cpu or 'exited'} api_attempts={total['start']} completed={total['finish']} pending={total['start']-total['finish']} errors={total['error']} input_token_cache_hit={cache}")
 for phase in sorted(run.glob('*/round_*_stream')):
  q=phase/'query_results.jsonl';count=sum(1 for _ in q.open()) if q.exists() else 0
  label=f'{phase.parent.name} {phase.name}'
  if count<504:emit(f'{label}: '+(f'QA completed={count}/504 workers=256 unbatched' if count or (phase/'requests').exists() else 'index_initialization; per-sample index counter unavailable')+f' input_token_cache_hit={cache} (run cumulative)')
 for group,st in stats.items():
  if 'localization' in group or 'extraction' in group:
   if seen.get(group)!=st['finish']:
    emit(f"{group}: api_completed={st['finish']}/{st['start']} errors={st['error']} input_token_cache_hit={cache} (run cumulative)");seen[group]=st['finish']
 for pattern in ['**/routing.json','**/repair/completed.json','selector/*.json','scientific_units/**/decision.json']:
  for path in run.glob(pattern):
   stamp=path.stat().st_mtime_ns
   if seen.get(str(path))!=stamp:
    val=json.loads(path.read_text());summary={k:val[k] for k in ['accepted','reasons','gain','attempts','cap','policy'] if k in val}
    if 'new' in val:summary['new_memories']=len(val['new'])
    emit(f'checkpoint={path.relative_to(run)} {json.dumps(summary,ensure_ascii=False)}');seen[str(path)]=stamp
 if not cpu:emit('worker exited; see process_exit.json and package.log');break
 time.sleep(15)
