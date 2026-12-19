import json
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from src.course_sprint.mount_probe import CONFIG, HASH, correct, descriptor, metrics, reference, rotations, sha


class MountTests(unittest.TestCase):
    def test_archived_paired_results(self):
        root = Path('artifacts/course_sprint/mount_probe_v1')
        summary = json.loads((root/'summary.json').read_text(encoding='utf8'))
        self.assertEqual(summary['config_sha256'], sha(CONFIG))
        self.assertEqual(summary['config_sha256'], HASH)
        cfg = json.loads(CONFIG.read_text(encoding='utf8'))
        self.assertEqual(set(summary['sources']), set(cfg['sources']))
        for name, source in summary['sources'].items():
            rows = json.loads((root/(name+'.json')).read_text(encoding='utf8'))
            self.assertEqual(len(rows), 32)
            for condition, count in [('clean', 1), ('discrete', 23), ('continuous', 8)]:
                cases = [r for r in rows if r['condition'] == condition]
                self.assertEqual(len(cases), count)
                for method in cfg['methods']:
                    item = source['summary'][method][condition]
                    for arm in ['raw', 'corrected']:
                        cm = np.array([[[r[arm][f'{method}_{s}'][u] for u in source['validation']]
                                        for r in cases] for s in cfg['seeds']])
                        self.assertEqual(cm.shape, (3, count, 2, 6, 6))
                        tp = cm.diagonal(axis1=-2, axis2=-1)
                        fn, fp = cm.sum(-1)-tp, cm.sum(-2)-tp
                        scores = (tp/(tp+0.5*(fn+fp))).mean(axis=(1, 2, 3))
                        np.testing.assert_allclose(scores, item[arm]['seeds'], rtol=0, atol=1e-12)
                        self.assertAlmostEqual(scores.mean(), item[arm]['mean'])
                        self.assertAlmostEqual(scores.std(ddof=1), item[arm]['sd'])
                        np.testing.assert_allclose((tp/cm.sum(-1)).mean((0, 1, 2)), item[arm]['recall'])
        self.assertFalse(summary['gate'])

    def test_exact_inverse_and_batch_independence(self):
        group = rotations()
        self.assertEqual(len(np.unique(group, axis=0)), 24)
        np.testing.assert_array_equal(np.linalg.det(group), np.ones(24))
        x = np.random.default_rng(9).normal(size=(1, 3, 64)) + np.array([1, 3, 9])[None, :, None]
        tree = cKDTree(descriptor(x))
        corrected, ids = correct(group @ x, tree, 1e-6, group)
        np.testing.assert_allclose(corrected, np.repeat(x, 24, axis=0))
        single, _ = correct(group[6] @ x, tree, 1e-6, group)
        np.testing.assert_array_equal(single[0], corrected[6])
        self.assertEqual(ids[0], 0)

    def test_threshold_excludes_all_personal_duplicates_and_protects_identity(self):
        x = np.zeros((4, 3, 64))
        x[:2, 0] = 3
        x[2:, 1] = 4
        tree, threshold = reference(x, np.array([1, 1, 2, 2]), .95)
        self.assertAlmostEqual(threshold, 5)
        moved = x[:1, [1, 0, 2]]
        restored, _ = correct(moved, tree, threshold, rotations())
        np.testing.assert_array_equal(restored, moved)

    def test_subject_weighting(self):
        good = 50 * np.eye(6)
        bad = np.roll(np.eye(6), 1, axis=0)
        report = metrics([[[good, bad]]] * 3)
        self.assertAlmostEqual(report['mean'], .5)
        self.assertEqual(report['recall'], [.5] * 6)
