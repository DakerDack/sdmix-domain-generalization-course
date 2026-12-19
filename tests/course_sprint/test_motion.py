import json
from pathlib import Path
import unittest

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from src.course_sprint.motion import CONFIG, HASH, cnn_weight, features, sha, summarize


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(CONFIG.read_text(encoding='utf8'))

    def test_public_confusions_independently_reproduce_all_scores(self):
        root = Path('artifacts/course_sprint/motion_v1')
        report = json.loads((root/'summary.json').read_text(encoding='utf8'))
        evidence = json.loads((root/'models.json').read_text(encoding='utf8'))
        self.assertEqual(evidence['config_sha256'], HASH)
        self.assertEqual(sha(CONFIG), HASH)
        self.assertEqual(set(report), {'dsads_native', 'pamap2_native', 'pamap2_chest',
                                       'pamap2_wrist', 'pamap2_ankle'})
        support = None
        for name, record in report.items():
            view = json.loads((root/(name+'.json')).read_text(encoding='utf8'))
            if not name.endswith('_native'):
                if support is None:
                    support = (view['windows'], view['y_sha256'])
                self.assertEqual((view['windows'], view['y_sha256']), support)
            self.assertEqual(len(record['scores']), 13)
            for method, item in record['scores'].items():
                per_seed, recalls = [], []
                for seed in self.cfg['seeds']:
                    matrices = view['seeds'][str(seed)]['confusions'][method]
                    self.assertEqual(set(matrices), set(item['people']))
                    self.assertEqual(len(matrices), 2)
                    scores = []
                    for user, cm in matrices.items():
                        self.assertNotIn(user, evidence['models'][name.split('_')[0]]['train'])
                        actual, predicted = np.indices((6, 6)).reshape(2, -1)
                        _, r, f1, _ = precision_recall_fscore_support(
                            actual, predicted, sample_weight=np.ravel(cm), zero_division=0)
                        scores.append(f1.mean())
                        recalls.append(r)
                    per_seed.append(scores)
                np.testing.assert_allclose(np.mean(per_seed, axis=1), item['seeds'])
                np.testing.assert_allclose(np.mean(per_seed, axis=0), list(item['people'].values()))
                self.assertAlmostEqual(np.mean(per_seed), item['mean'])
                self.assertAlmostEqual(np.std(np.mean(per_seed, axis=1), ddof=1), item['sd'])
                np.testing.assert_allclose(np.mean(recalls, axis=0), item['recall'])
            self.assertEqual(record['gate'], name not in {'pamap2_wrist', 'pamap2_ankle'})

    def test_features_use_one_window_and_preserve_static_orientation(self):
        x = np.zeros((3, 3, 64))
        x[0, 1] = 9.8
        x[1, 2] = -9.8
        x[2, 0] = np.cos(np.arange(64)*np.pi/8)
        f = features(x, self.cfg['bands_hz'])
        self.assertTrue(np.isfinite(f).all())
        self.assertFalse(np.array_equal(f[0], f[1]))
        np.testing.assert_allclose(f[2:], features(x[2:], self.cfg['bands_hz']))
        self.assertGreater(f[2, 6], f[1, 6])

    def test_far_frame_reduces_local_axis_vote(self):
        weights = cnn_weight(np.array([0., 1., 5.]), 1.)
        self.assertEqual(weights[0], 0.5)
        self.assertTrue((np.diff(weights) < 0).all())
        self.assertGreater(weights[-1], 0)

    def test_overall_gain_cannot_hide_collapsed_class(self):
        raw = np.ones((6, 6), dtype=int)
        new = np.eye(6, dtype=int)*6
        new[5] = new[4]
        tables = {m: {u: cm.tolist() for u in ['a', 'b']} for m, cm in [
            ('forest', raw), ('sdmix', raw), ('sdmix_fixed', raw), ('sdmix_adaptive', new)]}
        runs = {str(s): {'confusions': tables} for s in self.cfg['seeds']}
        row = summarize({'pamap2_wrist': {'seeds': runs}}, self.cfg)['pamap2_wrist']
        self.assertTrue(row['both_users_positive'])
        self.assertGreater(row['delta'], 0.5)
        self.assertFalse(row['gate'])
