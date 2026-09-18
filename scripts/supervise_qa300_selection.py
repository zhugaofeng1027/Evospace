from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'exp/locomo/qwen3.6-flash/qa300_selection_20260908'
if __name__=='__main__':
 with (P/'run.log').open('a') as log:r=subprocess.run([sys.executable,'-u','scripts/run_qa300_selection.py'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
 with (P/'report.log').open('a') as log:subprocess.run([sys.executable,'scripts/report_qa300_selection.py'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
 sys.exit(r.returncode)
