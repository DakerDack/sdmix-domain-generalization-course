"""Synthetic filesystem checks for delivery tools; no training or real sensor inputs."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from prepare_replay_snapshot import ROOT, ALLOWED, COMPAT, inspect, inventory, materialize


class CompatibilityTests(unittest.TestCase):
    def fixture(self, root):
        names = [*sorted(ALLOWED), COMPAT, 'experiments/g3_replay_v2/plan.json',
                 'experiments/g3_replay_v2/plan.sha256.json']
        for name in names:
            path = root/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((ROOT/name).read_bytes())
        plan = json.loads((root/names[-2]).read_bytes())
        plan['code_sha256'] = {k: v for k, v in plan['code_sha256'].items() if k in ALLOWED}
        plan['input_config_sha256'] = {}
        (root/names[-2]).write_text(json.dumps(plan), encoding='utf-8')
        (root/names[-1]).write_text(json.dumps({'sha256': hashlib.sha256((root/names[-2]).read_bytes()).hexdigest()}), encoding='utf-8')
        (root/'SOURCE.sha256').write_text(''.join(f'{hashlib.sha256((root/n).read_bytes()).hexdigest()}  {n}\n' for n in names), encoding='utf-8')

    def test_real_snapshot_matches_allowlisted_compatibility(self):
        _, restore = inspect(ROOT)
        self.assertEqual(set(restore), ALLOWED)

    def test_restore_to_separate_copy_and_keep_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, target = Path(tmp)/'source', Path(tmp)/'restored'
            self.fixture(root)
            before = inventory(root)
            record = materialize(root, target)
            self.assertEqual(set(record['restored']), ALLOWED)
            self.assertEqual(inventory(root), before)
            self.assertEqual(inspect(target)[1], {})

    def test_tampering_rejected_before_output_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, target = Path(tmp)/'source', Path(tmp)/'restored'
            self.fixture(root)
            (root/sorted(ALLOWED)[0]).write_bytes(b'wrong source')
            with self.assertRaises(ValueError):
                materialize(root, target)
            self.assertFalse(target.exists())

    def test_existing_or_nested_output_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'source'
            self.fixture(root)
            for target in [root, root/'nested']:
                with self.assertRaises(FileExistsError):
                    materialize(root, target)

    def test_manifest_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'SOURCE.sha256').write_text('0'*64+'  ../escape.txt\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                inventory(root)


if __name__ == '__main__':
    unittest.main(verbosity=2)
