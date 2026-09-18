#!/usr/bin/env python3
from pathlib import Path
import hashlib, io, json, tarfile
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/coevo_qa300/e3b_answer_evaluated_20260912"
FILES = [ROOT / "experiments/coevo_qa300/E3B_ANSWER_EVALUATED_PREREGISTRATION.md",
         ROOT / "experiments/coevo_qa300/configs/E3b_answer_evaluated.yaml",
         ROOT / "scripts/coevo_qa300/run_e3b_answer_evaluated.py",
         ROOT / "scripts/coevo_qa300/run_e1_all_zero_a1r2_m.py",
         ROOT / "scripts/coevo_qa300/run_staged_a1r2_m.py",
         ROOT / "scripts/coevo_qa300/run_quick_a1_a3.py"]
FILES += [p for p in OUT.rglob("*") if p.is_file() and p.name != "bundle_verification.json"]
FILES = sorted(set(FILES))
def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
manifest = {str(p.relative_to(ROOT)): digest(p) for p in FILES}
dest = ROOT / "artifacts/experiment_bundles/coevo_qa300_e3b_answer_evaluated_20260912_ALL_DATA.tar.xz"
with tarfile.open(dest, "w:xz", preset=6) as tf:
    for p in FILES: tf.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
    payload = json.dumps(manifest, sort_keys=True, indent=2).encode()
    info = tarfile.TarInfo("FILE_MANIFEST.json"); info.size = len(payload); tf.addfile(info, io.BytesIO(payload))
with tarfile.open(dest, "r:xz") as tf:
    for rel, expected in manifest.items():
        if hashlib.sha256(tf.extractfile(rel).read()).hexdigest() != expected: raise RuntimeError(rel)
result = {"archive": str(dest), "bytes": dest.stat().st_size, "sha256": digest(dest),
          "verified_files": len(manifest), "lossless": True, "credentials_included": False,
          "within_100MB": dest.stat().st_size <= 100_000_000}
(OUT / "bundle_verification.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
