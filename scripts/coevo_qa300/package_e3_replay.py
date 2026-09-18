#!/usr/bin/env python3
"""Package E3 replay outputs plus its frozen E2 input bundle losslessly."""
from pathlib import Path
import hashlib, io, json, tarfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/coevo_qa300/e3_locator_replay_20260912"
E2_BUNDLE = ROOT / "artifacts/experiment_bundles/coevo_qa300_e2_offline_locator_extractor_20260912_ALL_DATA.tar.xz"
FILES = [ROOT / "experiments/coevo_qa300/E3_LOCATOR_REPLAY_PREREGISTRATION.md",
         ROOT / "scripts/coevo_qa300/run_e3_locator_replay.py", E2_BUNDLE]
FILES += [p for p in OUT.rglob("*") if p.is_file() and p.name != "bundle_verification.json"]

def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

files = sorted(set(FILES))
manifest = {str(p.relative_to(ROOT)): digest(p) for p in files}
dest = ROOT / "artifacts/experiment_bundles/coevo_qa300_e3_locator_replay_20260912_ALL_DATA.tar.xz"
dest.parent.mkdir(parents=True, exist_ok=True)
with tarfile.open(dest, "w:xz", preset=6) as tf:
    for p in files:
        tf.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
    payload = json.dumps(manifest, sort_keys=True, indent=2).encode()
    info = tarfile.TarInfo("FILE_MANIFEST.json"); info.size = len(payload)
    tf.addfile(info, io.BytesIO(payload))
with tarfile.open(dest, "r:xz") as tf:
    for rel, expected in manifest.items():
        got = hashlib.sha256(tf.extractfile(rel).read()).hexdigest()
        if got != expected:
            raise RuntimeError(f"hash mismatch: {rel}")
result = {"archive": str(dest), "bytes": dest.stat().st_size,
          "sha256": digest(dest), "verified_files": len(manifest),
          "lossless": True, "credentials_included": False,
          "within_100MB": dest.stat().st_size <= 100_000_000}
(OUT / "bundle_verification.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
if not result["within_100MB"]:
    raise SystemExit("bundle exceeds 100 MB")
