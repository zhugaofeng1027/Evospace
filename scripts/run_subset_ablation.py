import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import sys,json,hashlib,fcntl,argparse
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'scripts')]
from subset_ablation.runner import execute
p=argparse.ArgumentParser();p.add_argument('--live',action='store_true');a=p.parse_args();m=json.loads((R/'refine-logs/subset_ablation_20260910_v3/freeze_manifest.json').read_text())
for f,h in m['files'].items():assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h,f
print('Frozen source/input/code preflight PASS',flush=True)
if a.live:
 out=R/'exp/ablation/subset_sg_20260910_v3';out.mkdir(parents=True,exist_ok=True)
 with (out/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);(out/'freeze_manifest.json').write_text(json.dumps(m,indent=2));execute(m,out)
