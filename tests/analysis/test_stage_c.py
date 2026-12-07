"""Synthetic-only Stage C tests: gates, direction mapping, integrity, statistics."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from analysis.export_target import TARGET_DIRECTION, export
from analysis.integrity import verify_manifest
from analysis.statistics import comparisons_for, paired_bootstrap


class DirectionMappingTests(unittest.TestCase):
    def test_target_is_the_source_of_the_selected_direction(self):
        self.assertEqual(TARGET_DIRECTION, {
            'pamap2': 'pamap2_to_uci_har',
            'uci_har': 'uci_har_to_pamap2',
        })


class ExportGateTests(unittest.TestCase):
    def test_pending_gate_refuses_before_any_source_load(self):
        with tempfile.TemporaryDirectory() as folder:
            release = Path(folder) / 'release.json'
            release.write_text(json.dumps({'status': 'FROZEN', 'gate': 'G2_REVIEW_PENDING'}),
                               encoding='utf-8')
            output = Path(folder) / 'target.npz'
            manifest = Path(folder) / 'manifest.json'
            with patch('analysis.export_target.load_source',
                       side_effect=AssertionError('source must not be loaded')):
                with self.assertRaises(PermissionError):
                    export('pamap2', release, output, manifest)
            self.assertFalse(output.exists())
            self.assertFalse(manifest.exists())

    def test_missing_status_or_gate_refused(self):
        for payload in ({'gate': 'G2_APPROVED'}, {'status': 'FROZEN'}):
            with tempfile.TemporaryDirectory() as folder:
                release = Path(folder) / 'release.json'
                release.write_text(json.dumps(payload), encoding='utf-8')
                with self.assertRaises((ValueError, PermissionError)):
                    export('uci_har', release, Path(folder) / 'x.npz', Path(folder) / 'x.json')


class IntegrityTests(unittest.TestCase):
    def base(self):
        return {
            'windows': 7199,
            'subjects': [f'pamap2:{i}' for i in range(101, 109)],
            'per_class': {str(i): 100 + i for i in range(6)},
            'normalizer_fitted_on_target': False,
            'output': {'sha256': 'a' * 64},
        }

    def test_matching_composition_passes(self):
        row = self.base()
        result = verify_manifest(row, row, 'pamap2')
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['windows'], 7199)
        self.assertEqual(result['subjects'], 8)

    def test_window_subject_class_or_normalization_mismatch_rejected(self):
        rows = []
        row = self.base(); row['windows'] = 7198; rows.append(row)
        row = self.base(); row['subjects'] = row['subjects'][:-1]; rows.append(row)
        row = self.base(); row['per_class']['0'] = 1; rows.append(row)
        row = self.base(); row['normalizer_fitted_on_target'] = True; rows.append(row)
        for row in rows:
            with self.subTest(row=row):
                with self.assertRaises(ValueError):
                    verify_manifest(row, self.base(), 'pamap2')


class StatisticsTests(unittest.TestCase):
    def test_paired_bootstrap_is_subject_level_and_reproducible(self):
        first = [0.5, 0.6, 0.7]
        second = [0.4, 0.5, 0.6]
        a = paired_bootstrap(first, second, n_bootstrap=500, seed=7)
        b = paired_bootstrap(first, second, n_bootstrap=500, seed=7)
        self.assertEqual(a, b)
        self.assertAlmostEqual(a['point_estimate'], 0.1)
        self.assertEqual(a['n_subjects'], 3)
        self.assertLessEqual(a['ci_low'], a['ci_high'])

    def test_comparison_names_estimand_and_reports_pooled_difference(self):
        directions = ('uci_har_to_pamap2',)
        records = {direction: {} for direction in directions}
        for method, offset in (('sdmix', 0.2), ('mixup', 0.1)):
            records['uci_har_to_pamap2'][method] = {
                'method': method,
                'seed_summary': {
                    'macro_f1': {'values': [offset, offset + 0.01, offset + 0.02]},
                    'balanced_accuracy': {'values': [offset, offset + 0.01, offset + 0.02]},
                },
                'subject_seed_average': {
                    'pamap2:101': {'macro_f1': offset, 'balanced_accuracy': offset},
                    'pamap2:102': {'macro_f1': offset + 0.02, 'balanced_accuracy': offset + 0.02},
                },
            }
        result = comparisons_for(records, 'uci_har_to_pamap2',
                                 {'uci_har_to_pamap2': 'sdmix_ab'},
                                 [('sdmix', 'mixup')], 200, 7)
        record = result['sdmix - mixup / macro_f1']
        self.assertEqual(record['estimand'], 'equal_weight_subject_mean_difference')
        self.assertAlmostEqual(record['point_estimate'], 0.1)
        self.assertAlmostEqual(record['pooled_window_seed_mean_difference'], 0.1)
        self.assertFalse(record['seed_variance_in_ci'])
        self.assertEqual(record['n_subjects'], 2)


if __name__ == '__main__':
    unittest.main()
