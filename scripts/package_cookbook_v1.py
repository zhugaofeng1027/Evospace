"""Lossless review bundle; all file contents verified after writing."""
import hashlib,io,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'refine-logs/strategy_cookbook_v1_20260908'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 files=set(OUT.glob('*'))|set((ROOT/'scripts/cookbook_v1').glob('*.py'))
 files|={ROOT/'scripts/run_cookbook_qa300.py',ROOT/'scripts/package_cookbook_v1.py',ROOT/'tests/test_cookbook_v1.py'}
 # Source dependencies, no environments/config secrets or generated caches.
 files|=set((ROOT/'evolvemem').rglob('*.py'))|set((ROOT/'scripts').glob('*.py'))
 files|={ROOT/'run_benchmark.py'}
 files|=set((ROOT/'tests').glob('test_repair*.py'))|{ROOT/'tests/test_guided_safety.py',ROOT/'tests/test_frozen_intent_plan.py'}
 files|=set((ROOT/'refine-logs/strategy_smoke_qa300_20260907/inputs').glob('*'))
 files|={ROOT/'refine-logs/strategy_smoke_qa300_20260907/qa300_qids.json',ROOT/'refine-logs/strategy_cookbook_review_20260908/AUDIT.json',ROOT/'refine-logs/strategy_cookbook_review_20260908/USER_DRAFT.md'}
 files|={ROOT/'artifacts/experiment_bundles/qa300_selection_20260908_ALL_DATA.tar.xz'}
 files|={ROOT/rel for rel in json.loads((OUT/'freeze_manifest.json').read_text())['files']}
 files|={ROOT/'data/locomo10.json'}
 files={p for p in files if p.is_file() and p.name not in ('BUNDLE_VERIFICATION.json',)}
 manifest={str(p.relative_to(ROOT)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(files)}
 dest=ROOT/'artifacts/experiment_bundles/strategy_cookbook_v1_20260908_ALL_DATA.tar.xz'
 with tarfile.open(dest,'w:xz',preset=6) as tar:
  for p in sorted(files):tar.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
  data=json.dumps(manifest,indent=2).encode();info=tarfile.TarInfo('BUNDLE_FILE_MANIFEST.json');info.size=len(data);tar.addfile(info,io.BytesIO(data))
 assert dest.stat().st_size<=100000000
 with tarfile.open(dest,'r:xz') as tar:
  assert len(tar.getmembers())==len(files)+1
  for name,record in manifest.items():assert hashlib.sha256(tar.extractfile(name).read()).hexdigest()==record['sha256'],name
 result={'path':str(dest),'bytes':dest.stat().st_size,'sha256':sha(dest),'members':len(files)+1,'all_members_verified':True,'new_api_calls':0}
 (OUT/'BUNDLE_VERIFICATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
