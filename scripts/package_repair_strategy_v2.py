"""Lossless, hash-verified delivery for offline step 0 v2 only."""
from pathlib import Path
import hashlib
import io
import json
import tarfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'refine-logs/repair_strategy_step0_v2_20260907'
DEST=ROOT/'artifacts/experiment_bundles/repair_strategy_step0_v2_20260907_ALL_DATA.tar.gz'

def main():
    files=sorted([p for p in OUT.rglob('*') if p.is_file()]+[
        ROOT/'scripts/simulate_repair_strategy_step0.py',ROOT/'scripts/prepare_repair_strategy_v2.py',
        ROOT/'scripts/simulate_repair_strategy_v2.py',ROOT/'scripts/audit_repair_strategy_v2.py',
        ROOT/'scripts/package_repair_strategy_v2.py',ROOT/'tests/test_repair_strategy_v2.py'])
    entries=[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
    manifest={'scope':'All data and code of offline strategy step0, including complete synthetic traces and the historical evidence files actually used; no new API calls, no credentials, not a real strategy search. Prior paid experiment remains in its separate archive.','files':entries}
    DEST.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(DEST,'w:gz',compresslevel=9) as t:
        for p in files:t.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
        raw=json.dumps(manifest,ensure_ascii=False,indent=2).encode();info=tarfile.TarInfo('BUNDLE_MANIFEST.json');info.size=len(raw);t.addfile(info,io.BytesIO(raw))
    assert DEST.stat().st_size<=100000000, 'No data omitted; archive exceeds cap'
    with tarfile.open(DEST,'r:gz') as t:
        assert len(t.getmembers())==len(entries)+1
        for e in entries:
            raw=t.extractfile(e['path']).read()
            assert len(raw)==e['bytes'] and hashlib.sha256(raw).hexdigest()==e['sha256']
    result={'archive':str(DEST),'bytes':DEST.stat().st_size,'files':len(entries),'sha256':hashlib.sha256(DEST.read_bytes()).hexdigest(),'verification':'all members SHA256 verified; <=100000000 bytes'}
    DEST.with_name(DEST.name+'.verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':main()
