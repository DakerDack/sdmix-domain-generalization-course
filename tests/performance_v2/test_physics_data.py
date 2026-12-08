import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch

from src.data.preprocess import META, TRAIN, VALID, Windows
from src.performance_v2.data import five_class, fit_normalizer, load_development, validate_development
from src.performance_v2.physics import representation, rotations, stress_matrices


def fixture(dataset='uci_har'):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(20, 3, 64)).astype(np.float32)
    y = np.tile(np.arange(5, dtype=np.int64), 4)
    users = np.repeat([f'{dataset}:{u}' for u in range(1, 5)], 5)
    meta = pd.DataFrame({
        'subject_id': users, 'domain_id': users, 'dataset_id': dataset,
        'record_id': ['unknown'] * 20 if dataset == 'uci_har' else users,
        'split': [TRAIN] * 10 + [VALID] * 10, 'source_partition': 'fixture',
        'source_file': users, 'raw_start': np.arange(20), 'raw_stop': np.arange(20) + 1,
        'filter_start': np.arange(20), 'filter_stop': np.arange(20) + 1})
    return Windows(x, y, meta[META])


class PhysicsDataTests(unittest.TestCase):
    def test_rotations_are_proper_orthogonal_reproducible_and_nontrivial(self):
        a = rotations(100, torch.Generator().manual_seed(17))
        b = rotations(100, torch.Generator().manual_seed(17))
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(a @ a.transpose(1, 2), torch.eye(3).expand(100, 3, 3), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(torch.linalg.det(a), torch.ones(100), atol=1e-6, rtol=1e-6)
        self.assertGreater(float(a.std()), .4)

    def test_representation_invariance_equivariance_and_rotation_norm(self):
        x = fixture().X
        for name, q in stress_matrices().items():
            with self.subTest(name=name):
                np.testing.assert_allclose(q @ q.T, np.eye(3), atol=1e-7)
                self.assertAlmostEqual(float(np.linalg.det(q)), 1.)
                rotated = q @ x
                np.testing.assert_allclose(representation(rotated, 'invariant'), representation(x, 'invariant'), atol=3e-6)
                gr = representation(rotated, 'gravity_motion')
                expected = np.concatenate([q @ part for part in np.split(representation(x, 'gravity_motion'), 2, axis=1)], 1)
                np.testing.assert_allclose(gr, expected, atol=2e-6)
                np.testing.assert_allclose(np.linalg.norm(rotated, axis=1), np.linalg.norm(x, axis=1), atol=2e-6)
        # The invariant representation also removes reflections; training uses SO(3) only.
        reflected = x * np.array([-1, 1, 1], np.float32)[None, :, None]
        np.testing.assert_allclose(representation(reflected, 'invariant'), representation(x, 'invariant'), atol=3e-6)

    def test_constant_gravity_and_zero_motion_expose_static_nonidentifiability(self):
        x = np.zeros((3, 3, 64), np.float32)
        x[0, 0], x[1, 1] = 9.80665, -9.80665
        r = representation(x, 'invariant')
        np.testing.assert_allclose(r[0], r[1], atol=1e-5)
        np.testing.assert_allclose(r[:2, 1:], 0, atol=1e-5)
        self.assertTrue(np.isfinite(r).all())
        gr = representation(x, 'gravity_motion')
        np.testing.assert_allclose(gr[:, :3] + gr[:, 3:], x, atol=1e-6)
        changed = x.copy(); changed[0] *= 2
        self.assertFalse(np.allclose(representation(changed, 'invariant'), r))

    def test_malformed_nonfinite_unknown_representation_rejected(self):
        for x in (np.zeros((2, 2, 64)), np.full((1, 3, 64), np.nan), np.zeros((2, 3, 0))):
            with self.assertRaises(ValueError):
                representation(x, 'raw')
        with self.assertRaises(ValueError):
            representation(fixture().X, 'unknown')

    def test_five_classes_preserve_locators_and_grouped_membership(self):
        w = fixture()
        w.y[0] = 5
        new = five_class(w)
        self.assertEqual(len(new.y), 19)
        self.assertEqual(w.y[0], 5)
        self.assertEqual(new.metadata.raw_start.tolist(), list(range(1, 20)))
        validate_development(new)
        with self.assertRaises(ValueError):
            bad = fixture(); bad.y[0] = 6; five_class(bad)
        with self.assertRaises(PermissionError):
            load_development('usc_had', source_root=Path('must_not_be_opened'))

    def test_subject_record_duplicate_and_foreign_dataset_leaks_rejected(self):
        for error in ('subject', 'record', 'duplicate', 'foreign', 'target_split'):
            w = fixture('pamap2')
            if error == 'subject':
                w.metadata.loc[10, ['subject_id', 'domain_id']] = 'pamap2:1'
            elif error == 'record':
                w.metadata.loc[10, 'record_id'] = w.metadata.loc[0, 'record_id']
            elif error == 'duplicate':
                w.X[10] = w.X[0]
            elif error == 'foreign':
                w.metadata['dataset_id'] = 'usc_had'
            else:
                w.metadata.loc[10, 'split'] = 'target_test'
            with self.subTest(error=error), self.assertRaises((ValueError, PermissionError)):
                validate_development(w)

    def test_validation_cannot_fit_normalizer_and_train_stats_ignore_validation(self):
        w = fixture()
        train = w.take(np.arange(10))
        for kind in ('axis_zscore', 'isotropic_rms'):
            a = fit_normalizer(representation(train.X, 'raw'), train.metadata, kind)
            modified = copy.deepcopy(w); modified.X[10:] *= 1e8
            b = fit_normalizer(modified.X[:10], modified.metadata.iloc[:10], kind)
            self.assertEqual(a, b)
            self.assertEqual(a['fit_subjects'], ['uci_har:1', 'uci_har:2'])
            with self.assertRaises(PermissionError):
                fit_normalizer(w.X, w.metadata, kind)
        scale = fit_normalizer(train.X, train.metadata, 'isotropic_rms')
        q = stress_matrices()['z90']
        np.testing.assert_allclose((q @ train.X) / np.asarray(scale['scale'])[None, :, None],
                                   q @ (train.X / np.asarray(scale['scale'])[None, :, None]), atol=1e-6)

    def test_source_loader_filters_only_lying_and_keeps_frozen_g1_unchanged(self):
        # Real G1 parser path on generated source-only text, without either other release.
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'UCI HAR Dataset'
            for split, users in (('train', [1, 2]), ('test', [9])):
                folder = root / split / 'Inertial Signals'; folder.mkdir(parents=True)
                y = np.tile(np.arange(1, 7), len(users))
                np.savetxt(folder.parent / f'y_{split}.txt', y, fmt='%d')
                np.savetxt(folder.parent / f'subject_{split}.txt', np.repeat(users, 6), fmt='%d')
                rng = np.random.default_rng(1 if split == 'train' else 2)
                for axis in 'xyz':
                    np.savetxt(folder / f'total_acc_{axis}_{split}.txt', rng.normal(size=(len(y), 128)))
            w, manifest = load_development('uci_har', source_root=root)
            self.assertEqual(w.X.shape, (15, 3, 64))
            self.assertEqual(manifest['excluded_lying_windows'], 3)
            self.assertEqual(set(w.y), set(range(5)))
            self.assertEqual(manifest['partitions'][TRAIN]['subjects'], ['uci_har:1', 'uci_har:2'])
            self.assertFalse(manifest['independent_holdout_accessed'])


if __name__ == '__main__':
    unittest.main()
