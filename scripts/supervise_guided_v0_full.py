from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'exp/locomo/qwen3.6-flash/guided_v0_full_20260908'
if __name__=='__main__':
 with (OUT/'run.log').open('a') as log:
  result=subprocess.run([sys.executable,'-u','scripts/run_guided_v0_full.py'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
 with (OUT/'report.log').open('a') as log:
  subprocess.run([sys.executable,'scripts/report_guided_v0_full.py'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
 sys.exit(result.returncode)
