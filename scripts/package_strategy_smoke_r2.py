from pathlib import Path
import json,hashlib,tarfile,io
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'exp/locomo/qwen3.6-flash/strategy_smoke_qa300_r2_20260907'
def main():
 files={p for p in OUT.rglob('*') if p.is_file()}
 files.update(p for p in OUT.with_name('strategy_smoke_qa300_v2_20260907').rglob('*') if p.is_file())
 files.update(p for p in OUT.with_name('strategy_smoke_qa300_20260907').rglob('*') if p.is_file())
 for rel,h in json.loads((OUT/'freeze_manifest.json').read_text()).items():
  p=ROOT/rel;assert hashlib.sha256(p.read_bytes()).hexdigest()==h;files.add(p)
 files.update((ROOT/'refine-logs/strategy_smoke_qa300_20260907').rglob('*.json'));files.update((ROOT/'refine-logs/strategy_smoke_qa300_20260907').rglob('*.jsonl'));files.update((ROOT/'refine-logs/strategy_smoke_qa300_20260907').rglob('*.md'))
 for rel in ['scripts/package_strategy_smoke_v2.py','scripts/report_strategy_smoke_qa300_v2.py','scripts/supervise_strategy_smoke_qa300_v2.py','scripts/audit_strategy_smoke_final.py','scripts/supervise_strategy_smoke_qa300.py','scripts/report_strategy_smoke_qa300.py','scripts/package_strategy_smoke_live.py','requirements.txt','pyproject.toml','uv.lock']:
  p=ROOT/rel
  if p.exists():files.add(p)
 entries=[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(files)]
 a=ROOT/'artifacts/experiment_bundles/strategy_smoke_qa300_r2_ALL_DATA.tar.xz'
 with tarfile.open(a,'w:xz',preset=6) as t:
  for p in sorted(files):t.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
  raw=json.dumps({'scope':'All current QA300 smoke raw data, inputs, sources, errors and audit. Prior preparation explicitly separate from actual smoke. No API credentials or installed model weights.','files':entries},ensure_ascii=False,indent=2).encode();info=tarfile.TarInfo('BUNDLE_MANIFEST.json');info.size=len(raw);t.addfile(info,io.BytesIO(raw))
 assert a.stat().st_size<=100000000,'Do not omit data to meet cap'
 with tarfile.open(a,'r:xz') as t:
  for e in entries:
   raw=t.extractfile(e['path']).read();assert len(raw)==e['bytes'] and hashlib.sha256(raw).hexdigest()==e['sha256']
 r={'archive':str(a),'bytes':a.stat().st_size,'files':len(entries),'sha256':hashlib.sha256(a.read_bytes()).hexdigest(),'verified':True}
 a.with_name(a.name+'.verification.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
if __name__=='__main__':main()
