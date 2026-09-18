import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


class P0AuditedRecoveryTest(unittest.TestCase):
    def test_routes_allowlisted_orphan_and_charges_prior_start(self):
        from scripts.p0_audited_recovery import RecoveryPolicy

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            phase = root / "adaptive/rounds/r5/repair/extraction/task"
            phase.mkdir(parents=True)
            log = phase / "provider_attempts.jsonl"
            event = {
                "event": "start", "id": 1, "request_hash": "request-sha",
                "request": {"model": "qwen3.6-flash"},
            }
            log.write_text(json.dumps(event) + "\n")
            original_hash = hashlib.sha256(log.read_bytes()).hexdigest()
            manifest = {
                "approved_recovery_phases": {
                    str(phase.relative_to(root)): {
                        "provider_log_sha256": original_hash,
                        "pending_ids": [1],
                        "request_hashes": ["request-sha"],
                    }
                }
            }
            policy = RecoveryPolicy(root, manifest)
            called = {}

            def original_api(_context, directory, cap, temperature):
                called.update(directory=Path(directory), cap=cap, temperature=temperature)
                return "client"

            result = policy.api(object(), original_api, phase, 3, 0.0)

            self.assertEqual(result, "client")
            self.assertEqual(called["directory"], phase.resolve() / "audited_recovery")
            self.assertEqual(called["cap"], 2)
            self.assertEqual(hashlib.sha256(log.read_bytes()).hexdigest(), original_hash)
            note = json.loads((phase / "recovery_note.json").read_text())
            self.assertEqual(note["prior_ids"], [1])
            self.assertEqual(note["new_attempt_limit"], 2)

    def test_install_wraps_context_api(self):
        from scripts.p0_audited_recovery import install_context_recovery

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            phase = root / "approved"
            phase.mkdir()
            log = phase / "provider_attempts.jsonl"
            log.write_text(json.dumps({
                "event": "start", "id": 1, "request_hash": "sha", "request": {}
            }) + "\n")
            manifest = {"approved_recovery_phases": {
                "approved": {
                    "provider_log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
                    "pending_ids": [1], "request_hashes": ["sha"],
                }
            }}

            class BaseContext:
                def api(self, directory, cap, temperature=0.0):
                    return Path(directory), cap, temperature

            module = SimpleNamespace(Context=BaseContext)
            install_context_recovery(module, root, manifest)

            directory, cap, temperature = module.Context().api(phase, 3, 0.0)
            self.assertEqual(directory, phase.resolve() / "audited_recovery")
            self.assertEqual(cap, 2)
            self.assertEqual(temperature, 0.0)

    def test_recovery_launcher_exposes_fair_strategy_cli(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, str(root / "scripts/run_p0_fair_strategy_recovery.py"), "--help"],
            cwd=root, text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("{prepare,run,report}", result.stdout)


if __name__ == "__main__":
    unittest.main()
