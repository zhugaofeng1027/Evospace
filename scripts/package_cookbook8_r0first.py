"""Lossless complete archive; refuse size overflow rather than omit raw evidence."""
import hashlib,io,json,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def package(run):
 run=Path(run).resolve();freeze=json.loads((run/'freeze_manifest.json').read_text())
 files={p for p in run.rglob('*') if p.is_file()}|{ROOT/p for p in freeze['files']}|{Path(__file__).resolve()}
 files|={p for p in (ROOT/'refine-logs/cookbook8_r0first_20260910').glob('*') if p.is_file()}
 manifest={str(p.relative_to(ROOT)):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(files)}
 out=ROOT/'artifacts/experiment_bundles'/(run.name+'_ALL_DATA.tar.xz');out.parent.mkdir(parents=True,exist_ok=True)
 with tarfile.open(out,'w:xz',preset=6) as t:
  for p in sorted(files):t.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
  data=json.dumps(manifest,indent=2).encode();info=tarfile.TarInfo('FILE_MANIFEST.json');info.size=len(data);t.addfile(info,io.BytesIO(data))
 with tarfile.open(out,'r:xz') as t:
  for rel,r in manifest.items():
   if hashlib.sha256(t.extractfile(rel).read()).hexdigest()!=r['sha256']:raise RuntimeError('archive hash mismatch')
 result=dict(path=str(out),bytes=out.stat().st_size,within_100MB=out.stat().st_size<=100000000,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),verified_files=len(files))
 out.with_suffix('.verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
 if not result['within_100MB']:raise RuntimeError('Complete archive >100MB; no evidence removed')
 return result
if __name__=='__main__':package(sys.argv[1])
