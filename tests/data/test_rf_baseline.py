"""Stage A feature, metric, and model selection checks."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from src.baselines.rf import candidate_summaries, evaluate_inner, score, winner
from src.baselines.rf_audit import checked_normalizer, rf_config
from src.baselines.rf_features import extract_features, feature_names
from src.data.preprocess import VALID
from src.data.protocol import settings
from src.data.source import load_source
from test_source_pipeline import uci_fixture


EDGES = (0, 3, 8, 12.5)


class FeatureTests(unittest.TestCase):
    def test_constant_window_has_physical_time_statistics_and_zero_ac_features(self):
        x = np.broadcast_to(np.array([1, -2, 4])[None, :, None], (1, 3, 64))
        names = feature_names(EDGES)
        values = extract_features(x, hz=25, edges=EDGES)
        self.assertEqual(values.shape, (1, 36))
        self.assertEqual(len(set(names)), 36)
        self.assertEqual(values[0, names.index('y_mean')], -2)
        self.assertEqual(values[0, names.index('y_rms')], 2)
        self.assertEqual(values[0, names.index('z_std')], 0)
        self.assertEqual(values[0, names.index('z_peak_hz')], 0)
        self.assertEqual(values[0, names.index('z_spectral_entropy')], 0)
        self.assertEqual(values[0, names.index('z_power_fraction_8_12.5hz')], 0)

    def test_sinusoid_peak_and_band_energy_are_window_local(self):
        signal = np.sin(2 * np.pi * 12 * np.arange(64) / 64)
        window = np.broadcast_to(signal, (1, 3, 64))
        names = feature_names(EDGES)
        solo = extract_features(window, hz=25, edges=EDGES)[0]
        joined = extract_features(np.concatenate((window, 10 + 100 * window)), hz=25, edges=EDGES)
        np.testing.assert_array_equal(solo, joined[0])
        self.assertAlmostEqual(solo[names.index('x_peak_hz')], 12 * 25 / 64)
        self.assertGreater(solo[names.index('x_power_fraction_3_8hz')], 0.99)
        self.assertAlmostEqual(sum(solo[names.index(name)] for name in names if name.startswith('x_power_fraction')), 1)


class EvaluationTests(unittest.TestCase):
    def test_confusion_orientation_and_explicit_missing_class_policy(self):
        result = score(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), ['a', 'b', 'missing'])
        self.assertEqual(result['confusion'], [[1, 1, 0], [0, 2, 0], [0, 0, 0]])
        self.assertEqual(result['accuracy'], .75)
        self.assertEqual(result['balanced_accuracy'], .75)
        self.assertAlmostEqual(result['macro_f1'], (2 / 3 + 4 / 5) / 3)
        self.assertEqual(result['classes']['missing']['support'], 0)

    def test_candidate_selection_weights_subjects_equally_and_breaks_ties_by_order(self):
        def fold(value, windows):
            return {'validation_windows': windows,
                    'seeds': [{'metrics': dict(accuracy=value, macro_f1=value, balanced_accuracy=value)}]}
        summaries = candidate_summaries({'first': [fold(0.4, 1000), fold(0.8, 10)],
                                         'second': [fold(0.8, 1000), fold(0.4, 10)]})
        self.assertEqual(winner(summaries), 'first')
        self.assertAlmostEqual(summaries['first']['macro_f1']['mean'], .6)
        self.assertAlmostEqual(summaries['first']['macro_f1']['sample_variance'], .08)

    def test_inner_rf_fits_each_fold_and_audit_rejects_contaminated_statistics(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / 'UCI HAR Dataset'
            uci_fixture(root, second_train=True, validation_gain=1e6)
            data = load_source('uci_har_to_pamap2', source_root=root)
            fold = data.with_fold(next(data.loso()))
            true_fit = checked_normalizer(fold, outer_validation=data.split.validation)
            contaminated = replace(true_fit, mean=data.windows.X.mean(axis=(0, 2), dtype=np.float64))
            with patch.object(type(data), 'fit_normalizer', return_value=contaminated):
                with self.assertRaises(AssertionError):
                    checked_normalizer(fold, outer_validation=data.split.validation)
            cfg = rf_config()
            cfg['fixed_rf'] = {**cfg['fixed_rf'], 'n_estimators': 2, 'n_jobs': 1}
            cfg['seeds'] = [7]
            candidate = cfg['candidates_in_tie_order'][0]
            results = evaluate_inner(data, cfg, settings(), {candidate['id']: candidate})[candidate['id']]
            self.assertEqual(len(results), 2)
            self.assertEqual(len(data.partition(VALID).X), 1)
            for row in results:
                self.assertNotIn(row['validation_subject'], row['normalization']['subjects'])
                self.assertNotIn(data.split.validation[0], row['normalization']['subjects'])
                self.assertEqual(row['normalization']['windows'], 1)
            self.assertNotEqual(results[0]['normalization']['mean'], results[1]['normalization']['mean'])


if __name__ == '__main__':
    unittest.main()
