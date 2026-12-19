import json
import unittest

import numpy as np

from src.course_sprint.motion import CONFIG, cnn_weight, features, summarize


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(CONFIG.read_text(encoding='utf8'))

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
