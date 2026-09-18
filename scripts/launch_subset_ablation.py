import subprocess,sys,json,time,tarfile,hashlib,io
from pathlib import Path
r=Path(__file__).resolve().parents[1];o=r/'exp/ablation/subset_sg_20260910_v3';o.mkdir(parents=True,exist_ok=True)
with (o/'run.log').open('a') as log:
 p=subprocess.Popen([sys.executable,'-u',str(r/'scripts/run_subset_ablation.py'),'--live'],cwd=r,stdout=log,stderr=log);(o/'worker.pid').write_text(str(p.pid));rc=p.wait()
(o/'process_exit.json').write_text(json.dumps({'returncode':rc,'status':'completed' if rc==0 else 'incomplete','time':time.time()}))
if (o/'freeze_manifest.json').exists():
 m=json.loads((o/'freeze_manifest.json').read_text());files={r/f for f in m['files']}|{p for p in o.rglob('*') if p.is_file()};records={str(p.relative_to(r)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)};dest=r/'artifacts/experiment_bundles/subset_sg_ablation_20260910_v3_ALL_DATA.tar.xz'
 with tarfile.open(dest,'w:xz',preset=6) as t:
  for p in sorted(files):t.add(p,arcname=str(p.relative_to(r)),recursive=False)
  b=json.dumps(records).encode();i=tarfile.TarInfo('FILE_MANIFEST.json');i.size=len(b);t.addfile(i,io.BytesIO(b))
 with tarfile.open(dest,'r:xz') as t:
  for f,h in records.items():assert hashlib.sha256(t.extractfile(f).read()).hexdigest()==h
 report={'path':str(dest),'bytes':dest.stat().st_size,'verified_files':len(records),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'within_100MB':dest.stat().st_size<=100000000};(o/'package.json').write_text(json.dumps(report));assert report['within_100MB'],'Full archive exceeds100MB; nothing removed'
