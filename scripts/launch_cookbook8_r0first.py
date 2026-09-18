"""Foreground supervisor: explicit launch, logs, user stop, automatic archive."""
import argparse,json,subprocess,sys,time,signal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
a=argparse.ArgumentParser();a.add_argument('--manifest',type=Path,required=True);a.add_argument('--output',type=Path,required=True);args=a.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
child=None
stopped=False
def stop(*_):
 global stopped
 stopped=True
 if child is not None and child.poll() is None:child.terminate()
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
with (out/'run.log').open('a') as f:
 child=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/run_cookbook8_r0first.py'),'--manifest',str(args.manifest.resolve()),'--output',str(out),'--live'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
 (out/'worker.pid').write_text(str(child.pid));rc=child.wait()
(out/'process_exit.json').write_text(json.dumps(dict(status='stopped_by_user' if stopped else 'completed' if rc==0 else 'incomplete',returncode=rc,time=time.time())))
if (out/'freeze_manifest.json').exists():
 with (out/'package.log').open('a') as f:subprocess.run([sys.executable,str(ROOT/'scripts/package_cookbook8_r0first.py'),str(out)],cwd=ROOT,stdout=f,stderr=f)
