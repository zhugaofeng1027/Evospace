import hashlib,io,json,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];run=Path(sys.argv[1]).resolve();manifest=json.loads((run/'freeze_manifest.json').read_text());prep=ROOT/'refine-logs/table4_membench252_20260910'
files={p for p in run.rglob('*') if p.is_file()}|{ROOT/r for r in manifest['files']}|{p for p in prep.iterdir() if p.is_file()}
records={str(p.relative_to(ROOT)):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(files)}
out=ROOT/'artifacts/experiment_bundles'/(run.name+'_ALL_DATA.tar.xz');out.parent.mkdir(parents=True,exist_ok=True)
with tarfile.open(out,'w:xz',preset=6) as t:
 for p in sorted(files):t.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
 data=json.dumps(records,indent=2).encode();i=tarfile.TarInfo('FILE_MANIFEST.json');i.size=len(data);t.addfile(i,io.BytesIO(data))
with tarfile.open(out,'r:xz') as t:
 for rel,r in records.items():
  if hashlib.sha256(t.extractfile(rel).read()).hexdigest()!=r['sha256']:raise RuntimeError('archive integrity failure')
report={'path':str(out),'bytes':out.stat().st_size,'within_100MB':out.stat().st_size<=100000000,'verified_files':len(files),'sha256':hashlib.sha256(out.read_bytes()).hexdigest()}
out.with_suffix('.verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
if not report['within_100MB']:raise RuntimeError('Complete data exceed100MB; nothing omitted')
