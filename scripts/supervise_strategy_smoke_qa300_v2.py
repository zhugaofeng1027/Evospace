"""One-shot supervisor for the authorized drain/terminate/resume experiment."""
from pathlib import Path
import subprocess,os,signal,time,json,hashlib,sys
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'exp/locomo/qwen3.6-flash/strategy_smoke_qa300_v2_20260907'
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def snapshot():
 p=OUT/'v_hand/round_1_candidate_part0'
 return {str(f.relative_to(OUT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in p.rglob('*') if f.is_file() and f.name in {'provider_attempts.jsonl','api_calls.jsonl','query_results.jsonl'}}
def main():
 resumed=None
 while True:
  p=OUT/'status.json'
  if not p.exists():time.sleep(3);continue
  status=read(p)
  if status['status']=='awaiting_external_kill':
   checkpoint=read(OUT/'drained_checkpoint.json');pid=checkpoint['pid']
   command=subprocess.check_output(['ps','-p',str(pid),'-o','command='],text=True)
   assert 'scripts/run_strategy_smoke_qa300_v2.py' in command
   phase=OUT/'v_hand/round_1_candidate_part0'
   rows=[json.loads(l) for l in (phase/'query_results.jsonl').read_text().splitlines()];assert len(rows)==len({r['qid'] for r in rows})==150
   es=[json.loads(l) for l in (phase/'provider_attempts.jsonl').read_text().splitlines()]
   assert {e['id'] for e in es if e['event']=='start'}=={e['id'] for e in es if e['event']=='finish'}
   before=snapshot();save(OUT/'resume_before.json',before)
   os.kill(pid,signal.SIGTERM)
   time.sleep(2)
   save(OUT/'resume_authorized.json',{'old_pid':pid,'time':time.time(),'drained':True,'provider_attempts_before':sum(e['event']=='start' for e in es)})
   with (OUT/'run.log').open('a') as log:
    resumed=subprocess.Popen([sys.executable,'-u','scripts/run_strategy_smoke_qa300_v2.py'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
   save(OUT/'resume_process.json',{'pid':resumed.pid});time.sleep(3)
  elif status['status'] in ['completed','incomplete']:
   if resumed is not None and resumed.poll() is None:time.sleep(3);continue
   if (OUT/'resume_before.json').exists():
    same=read(OUT/'resume_before.json')==snapshot();save(OUT/'resume_verification.json',{'first_half_raw_files_unchanged':same,'mode':'drain_then_external_SIGTERM_and_resume'});assert same
   subprocess.run([sys.executable,'scripts/report_strategy_smoke_qa300_v2.py'],cwd=ROOT,check=True)
   subprocess.run([sys.executable,'scripts/package_strategy_smoke_v2.py'],cwd=ROOT,check=True)
   return
  time.sleep(5)
if __name__=='__main__':main()
