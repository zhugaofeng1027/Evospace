#!/usr/bin/env python3
"""Combine the already verified E1/E2/E3 lossless bundles."""
from pathlib import Path
import hashlib, io, json, tarfile

ROOT = Path(__file__).resolve().parents[1]
BUNDLES = [
    ROOT / "artifacts/experiment_bundles/coevo_qa300_e1_all_zero_a1r2_m_20260912_ALL_DATA.tar.xz",
    ROOT / "artifacts/experiment_bundles/coevo_qa300_e2_offline_locator_extractor_20260912_ALL_DATA.tar.xz",
    ROOT / "artifacts/experiment_bundles/coevo_qa300_e3_answer_evaluated_20260912_ALL_DATA.tar.xz",
]
DEST = ROOT / "artifacts/experiment_bundles/coevo_qa300_E1_E2_E3_ALL_DATA_20260912.tar.xz"

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

if any(not p.exists() for p in BUNDLES):
    raise SystemExit("missing source bundle")
manifest = {
    str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
    for p in BUNDLES
}
with tarfile.open(DEST, "w:xz", preset=6) as tf:
    for p in BUNDLES:
        tf.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
    payload = json.dumps({"type": "E1_E2_E3_combined_bundle", "bundles": manifest},
                         sort_keys=True, indent=2).encode()
    info = tarfile.TarInfo("COMBINED_FILE_MANIFEST.json")
    info.size = len(payload)
    tf.addfile(info, io.BytesIO(payload))

with tarfile.open(DEST, "r:xz") as tf:
    manifest_file = json.loads(tf.extractfile("COMBINED_FILE_MANIFEST.json").read())
    for rel, expected in manifest_file["bundles"].items():
        got = tf.extractfile(rel).read()
        if len(got) != expected["bytes"] or hashlib.sha256(got).hexdigest() != expected["sha256"]:
            raise RuntimeError(f"verification failed: {rel}")

result = {
    "archive": str(DEST),
    "bytes": DEST.stat().st_size,
    "sha256": sha256(DEST),
    "source_bundles": manifest,
    "lossless": True,
    "credentials_included": False,
    "within_100MB": DEST.stat().st_size <= 100_000_000,
}
print(json.dumps(result, indent=2))
if not result["within_100MB"]:
    raise SystemExit("combined bundle exceeds 100 MB")
