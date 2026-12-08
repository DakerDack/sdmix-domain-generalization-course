import hashlib
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

from src.performance_v2.data import CONFIG, config
from src.performance_v2.holdout import evaluate
from src.performance_v2.summarize import select_candidate


class FrozenDevelopmentEvidenceTests(unittest.TestCase):
    def test_complete_real_matrix_config_code_checkpoints_and_public_evidence_chain(self):
        root = Path('artifacts/performance_v2/dev')
        release = json.loads(Path('configs/performance_v2/final.candidate.json').read_text(encoding='utf-8'))
        summary = json.loads((root / 'summary_v1/summary.json').read_text(encoding='utf-8'))
        cfg = config()
        self.assertEqual(release['development_config'], cfg)
        self.assertEqual(release['development_config_sha256'], hashlib.sha256(CONFIG.read_bytes()).hexdigest())
        self.assertEqual(release['gate'], 'P2_REVIEW_PENDING')
        self.assertFalse(release['development_qualified'])
        self.assertIsNone(release['selected_candidate'])
        self.assertEqual(release['development_status'], 'DEVELOPMENT_FAILED')
        self.assertEqual(release['holdout_status'], 'HOLDOUT_NOT_OPENED')
        for item in [*release['code'], release['source_data_manifest'], release['source_development_summary']]:
            self.assertEqual(hashlib.sha256(Path(item['path']).read_bytes()).hexdigest(), item['sha256'], item['path'])
        manifest = {}
        for line in (root / 'evidence.sha256').read_text().splitlines():
            sha, name = line.split('  ', 1)
            manifest[name] = sha
            self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), sha, name)
        public_files = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p.name != 'evidence.sha256'}
        self.assertEqual(set(manifest), public_files)
        paths = list((root / 'formal_v1').glob('*/*/*/result.json'))
        self.assertEqual(len(paths), 81)
        rows = {}
        for p in paths:
            r = json.loads(p.read_text(encoding='utf-8'))
            self.assertEqual(r['config'], cfg)
            self.assertEqual(r['status'], 'PASS')
            self.assertFalse(r['independent_holdout_accessed'])
            self.assertFalse(r['provenance']['working_tree_dirty'])
            self.assertEqual(r['provenance']['commit'], release['scientific_commit'])
            self.assertEqual(len(r['history']), 20)
            n = sum(r['source_partitions'][d]['source_train']['windows'] for d in r['training_datasets'])
            self.assertEqual(r['optimizer_steps'], 20 * math.ceil(n / cfg['batch_size']))
            for item in r['provenance']['code_and_configs']:
                self.assertEqual(hashlib.sha256(Path(item['path']).read_bytes()).hexdigest(), item['sha256'], item['path'])
            rows[r['mode'], r['candidate']['id'], r['seed']] = r
        self.assertEqual(select_candidate(rows, cfg), release['selection_audit'])
        self.assertEqual(summary['selection'], release['selection_audit'])
        # Summary records original native Windows CRLF run fingerprints; public
        # files are canonical LF. Check both carriers without changing metrics.
        for item in summary['evidence']:
            relative = Path(item['path']).relative_to('.tools/performance-v2/runs/formal-v1')
            raw = (root / 'formal_v1' / relative).read_bytes()
            variants = (raw, raw.replace(b'\n', b'\r\n'))
            self.assertIn(item['sha256'], [hashlib.sha256(v).hexdigest() for v in variants])
        self.assertEqual(len(release['models']), 12)
        for item in release['models']:
            self.assertEqual(item['sha256'], rows['pooled', item['candidate'], item['seed']]['checkpoint']['sha256'])

    def test_actual_failed_p2_contract_cannot_open_any_target_or_checkpoint(self):
        with patch('src.performance_v2.holdout.np.load') as data, patch('src.performance_v2.holdout.torch.load') as weights:
            with self.assertRaisesRegex(PermissionError, 'P2 review pending'):
                evaluate(Path('configs/performance_v2/final.candidate.json'), Path('NOT_AUTHORIZED'),
                         Path('NOT_AUTHORIZED'), Path('NEVER_READ_TARGET'), Path('NEVER_READ_WEIGHTS'),
                         Path('NEVER_CREATED_OUTPUT'), 'G3_5_USC_HAD_ONCE')
            data.assert_not_called(); weights.assert_not_called()
            self.assertFalse(Path('NEVER_CREATED_OUTPUT').exists())


if __name__ == '__main__':
    unittest.main()
