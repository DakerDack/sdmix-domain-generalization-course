from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from src.data import acquire
from src.data.audit import PAM_FIELDS, audit_pam_file, candidate_rows
from src.data.rebuild_dsads import read_segments


class ArchiveTests(unittest.TestCase):
    def test_invalid_crc_is_rejected(self):
        with TemporaryDirectory() as work:
            path = Path(work) / 'test.zip'
            with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_STORED) as archive:
                archive.writestr('sample.txt', b'original content')
            path.write_bytes(path.read_bytes().replace(b'original content', b'modified content'))
            with self.assertRaises(zipfile.BadZipFile):
                acquire.check_archive(path)

    def test_valid_local_archive_reused_and_inner_archive_extracted(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            data = root / 'raw/uci_har'
            data.mkdir(parents=True)
            inner = root / 'inner.zip'
            with zipfile.ZipFile(inner, 'w') as archive:
                archive.writestr('sample.txt', 'expected')
            with zipfile.ZipFile(data / 'uci_har_240.zip', 'w') as archive:
                archive.write(inner, 'inner.zip')
            with patch.object(acquire, 'RAW', root / 'raw'), patch.object(acquire, 'OUTPUT', root / 'output'), \
                 patch.object(acquire.subprocess, 'run', side_effect=AssertionError('unexpected network download')), \
                 patch('builtins.print'):
                acquire.acquire('uci_har')
                self.assertEqual((data / 'extracted/sample.txt').read_text(), 'expected')
                (data / 'extracted/sample.txt').write_text('corrupt!')
                acquire.acquire('uci_har')
                self.assertEqual((data / 'extracted/sample.txt').read_text(), 'expected')


class AuditTests(unittest.TestCase):
    def test_window_coverage_does_not_bridge_gap_missing_or_transition(self):
        labels = np.r_[np.full(256, 4), 0, np.full(512, 4), np.full(256, 1)]
        regular = np.zeros(len(labels) - 1, bool)
        regular[384] = True
        valid = np.ones(len(labels), bool)
        valid[641] = False
        coverage = candidate_rows(labels, valid, regular, {4: 0, 1: 5, 2: 3})
        self.assertEqual(coverage[4]['finite_rows'], 767)
        self.assertEqual(coverage[4]['potential_nonoverlap_256_raw_windows'], 2)
        self.assertEqual(coverage[1]['potential_nonoverlap_256_raw_windows'], 1)
        self.assertEqual(coverage[2]['runs'], 0)

    def test_parser_distinguishes_chest_ranges_and_missing_classes(self):
        samples = np.zeros((4, len(PAM_FIELDS)))
        samples[:, 0] = [0, .01, .04, .05]
        samples[:, 1] = [4, 4, 0, 1]
        samples[1, 21] = np.nan
        samples[0, 24] = 65
        with TemporaryDirectory() as work:
            path = Path(work) / 'subject101.dat'
            np.savetxt(path, samples)
            result = audit_pam_file(path, {4: 0, 1: 5, 2: 3})
        self.assertEqual(result['timestamp_gt_15ms'], 1)
        self.assertEqual(result['raw_label_counts'], {0: 1, 1: 1, 4: 2})
        self.assertEqual(result['chest']['16g']['common_rows_any_nonfinite'], 1)
        self.assertEqual(result['chest']['6g']['common_rows_nominal_over_range'], 1)


class DsadsTests(unittest.TestCase):
    def test_sensor_blocks_follow_original_channel_order(self):
        block = np.arange(125 * 45).reshape(125, 45)
        with TemporaryDirectory() as work:
            root = Path(work)
            folder = root / 'a01/p1'
            folder.mkdir(parents=True)
            np.savetxt(folder / 's01.txt', block, delimiter=',')
            x, y = read_segments(root, activities=1, subjects=1, segments=1)
        self.assertEqual(x.shape, (5, 9, 125))
        np.testing.assert_array_equal(x.reshape(45, 125).T, block)
        np.testing.assert_array_equal(y[:, 2], np.arange(5))


if __name__ == '__main__':
    unittest.main()
