"""Independent resumable cookbook orchestration; backend supplies scientific units.

A checkpoint is committed only after a completed unit. Backend phases must be
idempotent by run_id and reject unresolved transport; this is not exactly-once
provider execution after a crash with an outstanding remote request.
"""
import copy
import json
import os
from pathlib import Path
from .core import Selector, digest


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


class Executor:
    def __init__(self, directory, backend, freeze_hash):
        self.directory = Path(directory)
        self.backend = backend
        self.freeze_hash = freeze_hash

    def unit(self, name, function):
        path = self.directory / (name + '.json')
        if path.exists():
            record = json.loads(path.read_text())
            if record['freeze_hash'] != self.freeze_hash:
                raise ValueError('freeze mismatch')
            return record['value']
        value = function()
        if value.get('incomplete'):
            raise RuntimeError('incomplete unit; scientific queue unchanged')
        save(path, {'freeze_hash': self.freeze_hash, 'value': value})
        return value

    def run(self, v0):
        import fcntl
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / 'executor.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('another executor owns this output') from exc
            try:
                return self._run(v0)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _run(self, v0):
        # A candidate always executes from M0, not incumbent memories.
        initial = self.unit('v0', lambda: self.backend.execute('v0', v0))
        checkpoint = self.directory / 'selector.json'
        if checkpoint.exists():
            state = json.loads(checkpoint.read_text())
            if state['freeze_hash'] != self.freeze_hash:
                raise ValueError('freeze mismatch')
            selector = Selector(v0, initial['diagnosis'], state['selector'])
            incumbent = state['incumbent']
        else:
            selector = Selector(v0, initial['diagnosis'])
            incumbent = initial
        while (policy := selector.next()) is not None:
            name = 'candidate_' + digest(policy)[:16]
            candidate = self.unit(name, lambda: self.backend.execute(name, policy))
            def compare():
                if candidate['signature'] == incumbent['signature']:
                    return {'accepted': False, 'identity': True, 'gain': 0.,
                            'reasons': ['identity', 'gain'], 'exposures': 0,
                            'meta_api_calls': 0}
                return self.backend.compare(name, incumbent, candidate)
            decision = self.unit(name + '_decision', compare)
            selector.observe(decision, candidate['diagnosis'] if decision['accepted'] else None)
            if decision['accepted']:
                incumbent = copy.deepcopy(candidate)
            save(checkpoint, {'freeze_hash': self.freeze_hash,
                              'selector': selector.state, 'incumbent': incumbent})
        result = {'incumbent': incumbent, 'selector': selector.state,
                  'freeze_hash': self.freeze_hash}
        save(self.directory / 'completed.json', result)
        return result
