import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from test_physics_data import fixture
from src.performance_v2.data import config
from src.performance_v2.train import train_one, validate_request


class TrainingTests(unittest.TestCase):
    def test_invalid_mode_seed_candidate_and_holdout_status_fail_before_output(self):
        cfg = config(); candidate = cfg['candidates'][0]
        for mode, seed, variant, status in (
                ('usc_had', 7, candidate, 'HOLDOUT_NOT_OPENED'),
                ('pooled', 9, candidate, 'HOLDOUT_NOT_OPENED'),
                ('pooled', 7, {**candidate, 'rotate_train': True}, 'HOLDOUT_NOT_OPENED'),
                ('pooled', 7, candidate, 'G3_5_APPROVED')):
            bad = copy.deepcopy(cfg); bad['holdout_status'] = status
            with self.assertRaises((ValueError, PermissionError)):
                validate_request(mode, variant, seed, bad)

    def test_all_candidates_train_synthetic_pipeline_without_mutating_validation(self):
        cfg = config(); cfg['epochs'] = 1; cfg['batch_size'] = 8; cfg['inference_repeats'] = 1
        data = {name: fixture(name) for name in cfg['datasets']}
        original = {k: w.X.copy() for k, w in data.items()}
        with TemporaryDirectory() as tmp:
            for candidate in cfg['candidates']:
                with self.subTest(candidate=candidate['id']):
                    output = Path(tmp) / candidate['id']
                    result = train_one('pooled', candidate, 7, cfg, output, data)
                    self.assertEqual(result['status'], 'PASS')
                    self.assertEqual(result['holdout_status'], 'HOLDOUT_NOT_OPENED')
                    self.assertEqual(set(result['validation']), set(cfg['datasets']))
                    self.assertEqual(result['optimizer_steps'], 3)
                    self.assertEqual(result['resource']['parameters'], 26485 if candidate['id'].startswith('r1') else 26053)
                    self.assertEqual(set(result['normalization']['fit_subjects']),
                                     {'uci_har:1', 'uci_har:2', 'pamap2:1', 'pamap2:2'})
                    self.assertTrue((output / 'best.pt').is_file())
                    self.assertEqual(len(result['history']), 1)
                    for dataset in cfg['datasets']:
                        self.assertEqual(result['validation'][dataset]['clean']['windows'], 10)
                        self.assertEqual(len(result['validation'][dataset]['stress']), 5)
                        np.testing.assert_array_equal(data[dataset].X, original[dataset])
                    with self.assertRaises(FileExistsError):
                        train_one('pooled', candidate, 7, cfg, output, data)

    def test_single_source_mode_never_fits_opposite_development_cohort(self):
        cfg = config(); cfg['epochs'] = 1; cfg['inference_repeats'] = 1
        data = {d: fixture(d) for d in cfg['datasets']}
        with TemporaryDirectory() as tmp:
            for mode, source in [('uci_only', 'uci_har'), ('pam_only', 'pamap2')]:
                row = train_one(mode, cfg['candidates'][0], 7, cfg, Path(tmp) / mode, data)
                self.assertEqual(row['training_datasets'], [source])
                self.assertTrue(all(u.startswith(source + ':') for u in row['normalization']['fit_subjects']))
                self.assertAlmostEqual(row['best']['selection_macro_f1'], row['validation'][source]['clean']['macro_f1'])


if __name__ == '__main__':
    unittest.main()
