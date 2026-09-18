import argparse,subprocess,json,time,signal,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);child=None;stopped=False

def stop(*args):
 global stopped
 stopped=True
 if child and child.poll() is None:child.terminate()
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
with (out/'run.log').open('a') as log:
 child=subprocess.Popen([sys.executable,'-u',str(root/'scripts/run_table4_membench252.py'),'--manifest',str(a.manifest.resolve()),'--output',str(out),'--live'],cwd=root,stdout=log,stderr=log)
 (out/'worker.pid').write_text(str(child.pid));rc=child.wait()
(out/'process_exit.json').write_text(json.dumps({'status':'stopped_by_user' if stopped else 'completed' if rc==0 else 'incomplete','returncode':rc,'time':time.time()}))
if (out/'freeze_manifest.json').exists():
 with (out/'package.log').open('a') as log:subprocess.run([sys.executable,str(root/'scripts/package_table4_membench252.py'),str(out)],cwd=root,stdout=log,stderr=log)
