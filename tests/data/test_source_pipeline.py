from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.signal import freqz

from src.data.preprocess import TRAIN, VALID, Windows, lowpass, pam_windows
from src.data.protocol import SourceAccess, settings
from src.data.source import SubjectSplit, load_source, validate_windows


class PreprocessTests(unittest.TestCase):
    def test_antialias_response_at_both_input_rates(self):
        declaration = settings()['fir']
        for hz in (50, 100):
            with self.subTest(hz=hz):
                taps = lowpass(hz, declaration['cutoff_hz'], declaration['half_duration_s'], declaration['kaiser_beta'])
                _, response = freqz(taps, worN=[0, 9, 12.5, 19], fs=hz)
                self.assertAlmostEqual(abs(response[0]), 1.0, places=12)
                self.assertGreater(abs(response[1]), 0.98)
                self.assertLess(abs(response[2]), 0.01)
                self.assertLess(abs(response[3]), 0.001)

    def test_pam_overlap_windows_never_filter_across_a_cut(self):
        # Activity change at 400; missing row 800; timestamp break at 1201.
        # Cross the same three boundaries under different constant signals:
        # every emitted value must equal its own segment's constant.
        t = np.arange(1601) / 100
        t[1201:] += 0.1
        labels = np.r_[np.full(400, 4), np.full(1201, 1)]
        acc = np.repeat(np.repeat([1., 2., 3., 4.], [400, 401, 400, 400])[:, None], 3, axis=1)
        acc[800, 1] = np.nan
        windows, counts = pam_windows(t, labels, acc, settings(), subject='pamap2:101',
                                      record='Protocol/subject101.dat', split=TRAIN)
        self.assertEqual(windows.X.shape, (8, 3, 64))
        for j, start in enumerate((0, 400, 801, 1201)):
            rows = windows.metadata.iloc[2*j:2*j+2]
            self.assertEqual(rows.raw_start.tolist(), [start, start + 128])
            self.assertEqual(rows.raw_stop.tolist(), [start + 256, start + 384])
            self.assertEqual(rows.filter_start.tolist(), [start, start])
            self.assertEqual(rows.filter_stop.tolist(), [start + 400, start + 400])
            np.testing.assert_allclose(windows.X[2*j:2*j+2], float(j + 1), atol=1e-6)
        np.testing.assert_array_equal(windows.y, [0, 0, 5, 5, 5, 5, 5, 5])
        self.assertEqual(counts['unused_tail_rows'], 64)
        self.assertEqual(counts['nonfinite_common_rows'], 1)
        self.assertEqual(counts['time_breaks'], 1)

    def test_pam_excludes_incomplete_raw_support_and_rejects_unknown_labels(self):
        times = np.arange(255) / 100
        acc = np.ones((255, 3))
        args = {'subject': 'pamap2:101', 'record': 'Protocol/subject101.dat', 'split': VALID}
        windows, audit = pam_windows(times, np.full(255, 4), acc, settings(), **args)
        self.assertEqual(len(windows.X), 0)
        self.assertEqual(audit['rows_in_short_runs'], 255)
        with self.assertRaisesRegex(ValueError, 'label'):
            pam_windows(times, np.full(255, 99), acc, settings(), **args)


def uci_fixture(root, *, validation_subject=9, validation_label=6, validation_gain=10, second_train=False):
    for split, user, label, gain in [('train', 1, 1, 1), ('test', validation_subject, validation_label, validation_gain)]:
        folder = root / split / 'Inertial Signals'
        folder.mkdir(parents=True, exist_ok=True)
        two = split == 'train' and second_train
        np.savetxt(folder.parent / f'subject_{split}.txt', [user, 2] if two else [user], fmt='%d')
        np.savetxt(folder.parent / f'y_{split}.txt', [label, label] if two else [label], fmt='%d')
        for axis, row in zip('xyz', [np.full(128, 2.), np.linspace(0, 1, 128) * gain, np.full(128, gain)]):
            other = row + (0 if axis == 'x' else 1)
            np.savetxt(folder / f'total_acc_{axis}_{split}.txt', np.stack((row, other)) if two else row[None, :])


class SourceTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'UCI HAR Dataset'
        uci_fixture(self.path)
        self.direction = 'uci_har_to_pamap2'

    def test_uci_preserves_window_id_axis_units_and_official_split(self):
        source = load_source(self.direction, source_root=self.path)
        train = source.partition(TRAIN)
        self.assertEqual(train.X.shape, (1, 3, 64))
        self.assertEqual(train.y.tolist(), [0])
        self.assertEqual(train.metadata.record_id.tolist(), ['unknown'])
        self.assertEqual(train.metadata.raw_start.tolist(), [0])
        self.assertEqual(train.metadata.raw_stop.tolist(), [1])
        self.assertEqual(train.metadata.subject_id.tolist(), ['uci_har:1'])
        np.testing.assert_allclose(train.X[0, 0], 2 * 9.80665, atol=1e-5)
        self.assertEqual(source.partition(VALID).y.tolist(), [5])

    def test_validation_changes_cannot_affect_normalizer(self):
        uci_fixture(self.path, second_train=True)
        source = load_source(self.direction, source_root=self.path)
        stats = source.fit_normalizer()
        uci_fixture(self.path, validation_gain=1e6, second_train=True)
        modified = load_source(self.direction, source_root=self.path)
        again = modified.fit_normalizer()
        np.testing.assert_array_equal(stats.mean, again.mean)
        np.testing.assert_array_equal(stats.scale, again.scale)
        self.assertTrue(stats.constant_axes[0])
        self.assertTrue(np.isfinite(again.apply(modified.partition(VALID)).X).all())
        folds = list(modified.loso())
        self.assertEqual(len(folds), 2)
        for fold in folds:
            self.assertNotIn('uci_har:9', fold.subjects)
            folded = modified.with_fold(fold)
            self.assertEqual(folded.fit_normalizer().fit_subjects, fold.train)
            self.assertEqual(set(folded.partition(VALID).metadata.split), {VALID})
            with self.assertRaisesRegex(ValueError, 'roles do not match'):
                again.apply(folded.partition(VALID))
        foreign = modified.partition(VALID)
        foreign.metadata['dataset_id'] = 'pamap2'
        with self.assertRaises(PermissionError):
            again.apply(foreign)

    def test_default_loader_works_with_only_source_files_and_denies_target_routes(self):
        source = load_source(self.direction, source_root=self.path)
        self.assertFalse((self.path.parent / 'PAMAP2_Dataset').exists())
        with self.assertRaises(PermissionError):
            source.partition(VALID, dataset='pamap2')
        with self.assertRaises(PermissionError):
            source.partition('target_test')
        with self.assertRaises(PermissionError):
            source.access.path('pamap2', 'Protocol/subject101.dat')
        with self.assertRaises(PermissionError):
            source.access.path('uci_har', '../elsewhere')
        with self.assertRaises(PermissionError):
            SourceAccess.for_direction('pamap2_to_uci_har', self.path)
        pam = self.path.parent / 'PAMAP2_Dataset'
        pam.mkdir()
        reverse = SourceAccess.for_direction('pamap2_to_uci_har', pam)
        with self.assertRaises(PermissionError):
            reverse.path('uci_har', 'test/y_test.txt')

    def test_user_overlap_and_unknown_raw_uci_label_fail_closed(self):
        uci_fixture(self.path, validation_subject=1)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            load_source(self.direction, source_root=self.path)
        uci_fixture(self.path, validation_label=7)
        with self.assertRaisesRegex(ValueError, 'labels'):
            load_source(self.direction, source_root=self.path)
        for train, validation in [(('a', 'a'), ('b',)), (('a',), ('a',))]:
            with self.assertRaisesRegex(ValueError, 'Repeated subject'):
                SubjectSplit(train, validation)

    def test_validator_rejects_cross_subject_signal_duplicates_and_repeated_locators(self):
        source = load_source(self.direction, source_root=self.path)
        original = source.windows
        x = original.X.copy()
        x[1] = x[0]
        config = settings()
        with self.assertRaisesRegex(ValueError, 'Exact signal duplicate'):
            validate_windows(Windows(x, original.y, original.metadata), 'uci_har', config, source.split)
        meta = original.metadata.copy()
        meta.loc[1, 'source_file'] = meta.loc[0, 'source_file']
        with self.assertRaisesRegex(ValueError, 'Repeated source window'):
            validate_windows(Windows(original.X, original.y, meta), 'uci_har', config, source.split)

    def test_validator_rejects_nonfinite_values_labels_and_fake_uci_records(self):
        source = load_source(self.direction, source_root=self.path)
        original = source.windows
        bad_x = original.X.copy()
        bad_x[0, 0, 0] = np.inf
        bad_y = original.y.copy()
        bad_y[0] = 6
        meta = original.metadata.copy()
        meta.loc[0, 'record_id'] = 'invented'
        for broken, regex in [(Windows(bad_x, original.y, original.metadata), 'non-finite'),
                              (Windows(original.X, bad_y, original.metadata), 'unified label'),
                              (Windows(original.X, original.y, meta), 'unknown record ID')]:
            with self.assertRaisesRegex(ValueError, regex):
                validate_windows(broken, 'uci_har', settings(), source.split)


class PamSourceTests(unittest.TestCase):
    def test_pam_fixture_source_only_holdout_and_record_intervals(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / 'PAMAP2_Dataset'
            protocol = root / 'Protocol'
            protocol.mkdir(parents=True)
            for subject in range(101, 105):
                raw = np.zeros((400, 54))
                raw[:, 0] = np.arange(400) / 100
                raw[:, 1] = 4 if subject < 104 else 0
                raw[:, 21:24] = subject - 100
                np.savetxt(protocol / f'subject{subject}.dat', raw, fmt='%.2f')
            source = load_source('pamap2_to_uci_har', source_root=root)
            self.assertEqual(len(source.split.train), 1)
            self.assertEqual(len(source.split.validation), 2)
            self.assertNotIn('pamap2:104', source.split.subjects)
            self.assertEqual(source.exclusions['subjects_without_common_labels'], 1)
            self.assertEqual(source.windows.X.shape, (6, 3, 64))
            self.assertEqual(set(source.windows.metadata.raw_start), {0, 128})
            self.assertTrue(source.windows.metadata.filter_stop.eq(400).all())
            with self.assertRaises(PermissionError):
                source.partition(VALID, dataset='uci_har')


if __name__ == '__main__':
    unittest.main()
