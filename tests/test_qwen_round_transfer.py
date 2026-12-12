import json
from pathlib import Path
import tempfile
import unittest
from scripts.evaluate_qwen_rounds_with_gpt51 import collect_round_settings

class ConfigSelectionTest(unittest.TestCase):
    def test_uses_evaluated_config_even_for_rejected_rounds(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for i in range(8):
                (p/f'round_{i}.json').write_text(json.dumps({
                    'round':i,'evaluated_config':{'max_context':i+1},
                    'config':{'max_context':99},'incumbent_after':{'max_context':98},
                    'promotion_label':'REJECTED','f1':.5}))
            settings=collect_round_settings(p)
            self.assertEqual([x['config']['max_context'] for x in settings],list(range(1,9)))
            self.assertTrue(all(x['source_promotion']=='REJECTED' for x in settings))


def test_archive_rejects_credentials_before_writing(tmp_path):
    import pytest
    from scripts.transfer.bundle_inputs import write_bundle

    out = tmp_path / 'run'
    out.mkdir()
    secret = 'fixture-only-' + 'x' * 20
    log = out / 'attempts.jsonl'
    # Exercise a credential split across two read buffers.
    log.write_text(' ' * (1024 * 1024 - 5) + secret)
    with pytest.raises(ValueError, match='credential') as error:
        write_bundle([log], tmp_path, out, secret)
    assert secret not in str(error.value)
    for name in ('deepseek.yaml', 'gpt_key.yaml', 'openai_key.yaml', '.env.local'):
        config = out / name
        config.write_text('example')
        with pytest.raises(ValueError, match='Unsafe archive input'):
            write_bundle([config], tmp_path, out, secret)
    assert not list(tmp_path.rglob('*.tar.xz'))


def test_bundle_keeps_failed_attempts_and_verifiable_manifest(tmp_path):
    import hashlib
    import tarfile
    from scripts.transfer.bundle_inputs import write_bundle

    out = tmp_path / 'run'
    out.mkdir()
    log = out / 'attempts.jsonl'
    log.write_text('{"success":false}\n{"success":true}\n')
    archive = write_bundle([log], tmp_path, out, 'fixture-only')
    with tarfile.open(archive) as bundle:
        assert bundle.extractfile('run/attempts.jsonl').read() == log.read_bytes()
        manifest = json.load(bundle.extractfile('BUNDLE_MANIFEST.json'))
        expected = hashlib.sha256(log.read_bytes()).hexdigest()
        assert manifest['run/attempts.jsonl']['sha256'] == expected
        assert bundle.extractfile('SHA256SUMS.txt').read().decode() == f'{expected}  run/attempts.jsonl\n'
