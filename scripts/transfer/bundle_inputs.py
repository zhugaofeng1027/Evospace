"""Refuse unsafe inputs before opening a reproduction archive."""
from pathlib import Path
import re
import hashlib
import json
from typing import Iterable


_CREDENTIAL = re.compile(
    rb"(?i)\b(?:sk-[a-z0-9_-]{12,}|bearer\s+[a-z0-9._~+/-]{12,}|"
    rb"(?:github_pat_|gh[pousr]_|hf_)[a-z0-9_]{15,})|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


def check_bundle_inputs(files: Iterable[Path], root: Path, secret: str) -> None:
    if not secret:
        raise ValueError("A configured key is required for the archive check")
    for path in files:
        name = path.name.lower()
        if (path.is_symlink() or not path.resolve().is_relative_to(root)
                or name.startswith('.env') or name == 'deepseek.yaml'
                or name.endswith(('.pem', '.key', '.p12', '.pfx'))
                or (name.endswith(('.yaml', '.yml', '.json')) and
                    any(tag in name for tag in ('key', 'token', 'secret', 'credential')))):
            raise ValueError(f"Unsafe archive input: {path}")
        with path.open('rb') as stream:
            carry = b''
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                chunk = carry + block
                if secret.encode() in chunk or _CREDENTIAL.search(chunk):
                    raise ValueError(f"Possible credential in archive input: {path}")
                carry = chunk[-max(256, len(secret.encode())):]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''): h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n')
    temp.replace(path)


def collect_round_settings(source, metric='source_qwen_accuracy'):
    settings = []
    for r in range(8):
        path = source / f'round_{r}.json'
        row = json.loads(path.read_text())
        assert row['round'] == r
        config = row['evaluated_config']
        assert isinstance(config, dict) and config
        assert config.get('answer_model') is None and not config.get('answer_model_ensemble')
        settings.append({'round': r, 'config': config,
                         'source_promotion': row['promotion_label'],
                         metric: row['f1'],
                         'source_sha256': digest(path)})
    return settings


def write_bundle(files: Iterable[Path], root: Path, out: Path, secret: str) -> Path:
    """Write only the reviewed input set, then check every member and the byte limit."""
    import io
    import tarfile

    inputs = sorted(set(files))
    check_bundle_inputs(inputs, root, secret)
    archive = root / 'artifacts/experiment_bundles' / (out.name + '_ALL_DATA.tar.xz')
    archive.parent.mkdir(parents=True, exist_ok=True)
    records = {}
    with tarfile.open(archive, 'w:xz', preset=6, dereference=True) as bundle:
        for path in inputs:
            name = str(path.relative_to(root))
            records[name] = {'bytes': path.stat().st_size, 'sha256': digest(path)}
            bundle.add(path, arcname=name, recursive=False)
        checksums = ''.join(f"{r['sha256']}  {n}\n" for n, r in records.items())
        for name, text in [('BUNDLE_MANIFEST.json', json.dumps(records, indent=2)),
                           ('SHA256SUMS.txt', checksums)]:
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    with tarfile.open(archive, 'r:xz') as bundle:
        for member in bundle:
            if member.name in records:
                with bundle.extractfile(member) as stream:
                    actual = hashlib.sha256(stream.read()).hexdigest()
                if actual != records[member.name]['sha256']:
                    raise ValueError(f'Archive checksum mismatch: {member.name}')
            elif member.name == 'BUNDLE_MANIFEST.json':
                if json.load(bundle.extractfile(member)) != records:
                    raise ValueError('Invalid archive manifest')
            elif member.name == 'SHA256SUMS.txt':
                if bundle.extractfile(member).read().decode() != checksums:
                    raise ValueError('Invalid checksum file')
        if set(bundle.getnames()) != set(records) | {'BUNDLE_MANIFEST.json', 'SHA256SUMS.txt'}:
            raise ValueError('Archive member list mismatch')
    if archive.stat().st_size > 100_000_000:
        raise ValueError('Complete bundle exceeds 100 MB; no files omitted.')
    dump(out / 'bundle_result.json', {'archive': str(archive), 'bytes': archive.stat().st_size,
                                     'sha256': digest(archive), 'integrity_verified': True})
    return archive
