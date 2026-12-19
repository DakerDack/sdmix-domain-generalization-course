import unittest

import numpy as np
from scipy.spatial import cKDTree

from src.course_sprint.mount_probe import correct, descriptor, metrics, reference, rotations


class MountTests(unittest.TestCase):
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
