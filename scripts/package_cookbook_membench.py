"""Package all completed/incomplete run data without filtering raw evidence."""
import hashlib,json,tarfile,io,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];run=Path(sys.argv[1]);prep=root/'refine-logs/cookbook_membench_20260910'
files={p for p in run.rglob('*') if p.is_file()}|{p for p in prep.rglob('*') if p.is_file()}
m=json.loads((prep/'freeze_manifest.json').read_text());files|={root/p for p in m['files']};files.add(Path(__file__).resolve())
manifest={str(p.relative_to(root)):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(files)}
out=root/'artifacts/experiment_bundles/cookbook_membench504_20260910_ALL_DATA.tar.xz';out.parent.mkdir(parents=True,exist_ok=True)
with tarfile.open(out,'w:xz',preset=6) as t:
 for p in sorted(files):t.add(p,arcname=str(p.relative_to(root)),recursive=False)
 data=json.dumps(manifest,indent=2).encode();info=tarfile.TarInfo('FILE_MANIFEST.json');info.size=len(data);t.addfile(info,io.BytesIO(data))
with tarfile.open(out,'r:xz') as t:
 for rel,record in manifest.items():assert hashlib.sha256(t.extractfile(rel).read()).hexdigest()==record['sha256']
result={'path':str(out),'bytes':out.stat().st_size,'within_100MB':out.stat().st_size<=100000000,'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'verified_files':len(files)}
out.with_suffix('.verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if not result['within_100MB']:raise RuntimeError('Complete lossless archive exceeds100MB; no raw data discarded')
