import io
import json
import unittest
import hashlib
import os
import tempfile
from unittest.mock import patch
from pathlib import Path

from src.performance_recovery.hhar_qualification_v1.metadata import summarize
from src.performance_recovery.hhar_temporal_v1.audit import inspect, paired_cells, run
from src.performance_recovery.hhar_qualification_v1.qualify import qualify

CFG = json.loads(Path('configs/performance_recovery/hhar_qualification_v1/access.json').read_text(encoding='utf8'))


def source(rows):
    header = b'Index,Arrival_Time,Creation_Time,x,y,z,User,Model,Device,gt\n'
    return summarize(io.BytesIO(header + b''.join(
        f'{i},{a},{c},NEVER,PARSE,SIGNALS,{u},nexus4,{d},{label}\n'.encode()
        for i, a, c, u, d, label in rows)), CFG)


class TemporalTests(unittest.TestCase):
    def test_same_saved_summary_cannot_prove_interior_index_uniqueness(self):
        a = [(i, 1000 + i * 10, i * 10000000, 'a', 'nexus4_1', 'sit') for i in range(5)]
        b = list(a)
        b[2] = (1, *b[2][1:])
        self.assertEqual(source(a), source(b))
        self.assertEqual(len({r[0] for r in a}), 5)
        self.assertEqual(len({r[0] for r in b}), 4)
        reordered = [(i, *row[1:]) for i, row in zip([0, 3, 2, 1, 4], a)]
        self.assertEqual(source(a), source(reordered))
        self.assertTrue(any(reordered[i][0] < reordered[i - 1][0] for i in range(1, 5)))

    def test_foreign_device_interleaving_does_not_create_same_key_reversal(self):
        a = [(0, 1000, 0, 'a', 'nexus4_1', 'sit'), (1, 1010, 10000000, 'a', 'nexus4_1', 'sit')]
        b = [(10, 1000, 0, 'a', 'nexus4_2', 'sit')]
        report = inspect(source([a[0], b[0], a[1]]), CFG)
        self.assertEqual(report['by_model']['nexus4']['blocks_with_foreign_rows_between_endpoints'], 1)
        self.assertEqual(report['by_model']['nexus4']['creation_negative_boundary'], 0)
        reversed_rows = [a[1], b[0], a[0]]
        self.assertEqual(inspect(source(reversed_rows), CFG)['by_model']['nexus4']['creation_negative_boundary'], 1)

    def test_endpoint_repeat_does_not_mean_duplicate_signal(self):
        rows = [(0, 1000, 10, 'a', 'nexus4_1', 'sit'), (0, 1001, 10, 'a', 'nexus4_1', 'sit')]
        report = inspect(source(rows), CFG)
        self.assertEqual(report['by_model']['nexus4']['creation_equal_boundary'], 1)
        self.assertEqual(report['endpoint_observations']['repeated_index_excess_same_key'], 1)
        self.assertEqual(report['signal_duplicates'], 'NOT_OBSERVABLE')

    def test_block_row_counts_and_old_rule_reconcile(self):
        data = source([(1, 1000, 0, 'a', 'nexus4_1', 'sit'), (2, 1100, 100000000, 'a', 'nexus4_1', 'sit')])
        report = inspect(data, CFG)
        cells = paired_cells(data, CFG)
        self.assertEqual(len(cells), 216)
        self.assertEqual(sum(c['rows'] for c in cells), 2)
        self.assertTrue(all(c['reconstructed_status'] == 'NOT_EVALUABLE' for c in cells))
        self.assertTrue(all(c['certified_window_capacity'] is None for c in cells))
        data['segments'][0]['rows'] = 3
        with self.assertRaises(ValueError):
            inspect(data, CFG)

    def test_new_same_key_independent_boundary_is_not_fabricated(self):
        rows = [(5, 1000, 100, 'a', 'nexus4_1', 'sit'), (0, 4000, 0, 'a', 'nexus4_1', 'stand')]
        report = inspect(source(rows), CFG)
        self.assertEqual(report['by_model']['nexus4']['index_drop_to_0_or_1_boundary'], 1)
        self.assertEqual(report['by_model']['nexus4']['label_change_boundary'], 1)
        self.assertEqual(report['independent_sessions'], 'NOT_IDENTIFIED')

    def test_cli_preserves_old_cells_and_records_wrong_input_hash(self):
        previous = Path.cwd()
        data = source([(1, 1000, 0, 'a', 'nexus4_1', 'sit'), (2, 1010, 10000000, 'a', 'nexus4_1', 'sit')])
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                old_cfg = Path('configs/performance_recovery/hhar_qualification_v1/access.json')
                old_cfg.parent.mkdir(parents=True)
                old_cfg.write_text(json.dumps(CFG), encoding='utf8')
                input_path = Path('existing/Phones_accelerometer.json')
                input_path.parent.mkdir()
                input_path.write_text(json.dumps(data), encoding='utf8')
                old_report = Path('artifacts/performance_recovery/hhar_qualification_v1/Phones_accelerometer_coverage.json')
                old_report.parent.mkdir(parents=True)
                old_report.write_text(json.dumps(qualify(data, CFG)), encoding='utf8')
                plan = Path('configs/performance_recovery/hhar_temporal_v1/plan.json')
                plan.parent.mkdir(parents=True)
                cfg = {'input_root': 'existing', 'inputs': {input_path.name: hashlib.sha256(input_path.read_bytes()).hexdigest()}}
                plan.write_text(json.dumps(cfg), encoding='utf8')
                with patch('subprocess.check_output', side_effect=[b'', 'f' * 40]), patch('subprocess.run'):
                    run('e' * 40, Path('new_results'))
                result = json.loads(Path('new_results/Phones_accelerometer.json').read_text(encoding='utf8'))
                self.assertEqual(len(result['cells']), 216)
                self.assertTrue(all(c['reconstructed_status'] == 'NOT_EVALUABLE' for c in result['cells']))
                input_path.write_text('{}', encoding='utf8')
                with patch('subprocess.check_output', side_effect=[b'', 'f' * 40]), patch('subprocess.run'):
                    with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                        run('e' * 40, Path('failed_results'))
                failure = json.loads(Path('failed_results/execution.json').read_text(encoding='utf8'))
                self.assertEqual(len(failure['failures']), 1)
            finally:
                os.chdir(previous)

    def test_archived_temporal_cells_preserve_h0_and_do_not_claim_reconstruction(self):
        root = Path('artifacts/performance_recovery/hhar_temporal_v1')
        old_root = Path('artifacts/performance_recovery/hhar_qualification_v1')
        for name in ['Phones_accelerometer', 'Phones_gyroscope']:
            report = json.loads((root / (name + '.json')).read_text(encoding='utf8'))
            old = json.loads((old_root / (name + '_coverage.json')).read_text(encoding='utf8'))
            self.assertEqual(len(report['cells']), 216)
            for actual, expected in zip(report['cells'], old['cells']):
                self.assertEqual({key: actual[key] for key in expected}, expected)
                self.assertEqual(actual['reconstructed_status'], 'NOT_EVALUABLE')
                self.assertIsNone(actual['reconstructed_pass'])
                self.assertIsNone(actual['certified_window_capacity'])
            self.assertEqual(report['missing_instance_cells'], old['missing_instance_cells'])
            for model, stats in report['by_model'].items():
                self.assertEqual(stats['creation_negative_and_index_nonpositive'] + stats['creation_negative_and_index_increasing'],
                                 stats['creation_negative_boundary'])
        cfg = json.loads(Path('configs/performance_recovery/hhar_temporal_v1/candidate_decision.json').read_text(encoding='utf8'))
        self.assertIsNone(cfg['candidate'])
        self.assertFalse(cfg['transform_applied'])
        for name, expected in cfg['investigation_result_sha256'].items():
            self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), expected)


if __name__ == '__main__':
    unittest.main()
