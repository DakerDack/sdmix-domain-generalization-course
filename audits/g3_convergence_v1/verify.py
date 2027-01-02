"""Independent checks of CSV/raw-log parity and preservation; no ML imports."""

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st
import subprocess
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from analyze import categorize


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(name):
    return list(csv.DictReader((HERE / name).open(encoding='utf-8-sig')))


class ClassificationChecks(unittest.TestCase):
    def test_stable(self):
        self.assertEqual(categorize([0.8] * 6, [0.3] * 6, 0.8), 'B')

    def test_improving(self):
        self.assertEqual(categorize([0.7, 0.71, 0.72, 0.73, 0.74, 0.75], [0.5] * 6, 0.75), 'A')

    def test_overfitting(self):
        self.assertEqual(categorize([0.8, 0.79, 0.78, 0.77, 0.76, 0.75],
                                   [0.5, 0.48, 0.46, 0.44, 0.42, 0.4], 0.85), 'C')

    def test_conflicting_evidence(self):
        self.assertEqual(categorize([0.8, 0.6, 0.8, 0.6, 0.8, 0.6], [0.3] * 6, 0.8), 'INCONCLUSIVE')

    def test_negative_margin_loss_is_supported(self):
        self.assertEqual(categorize([0.8, 0.79, 0.78, 0.77, 0.76, 0.75],
                                   [-0.5, -0.52, -0.54, -0.56, -0.58, -0.6], 0.85), 'C')


def verify():
    before = json.loads((HERE / 'protected_before.json').read_text(encoding='utf-8'))
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() == before['head']
    changed = [p for p, expected in before['files'].items() if not (ROOT / p).is_file() or sha(ROOT / p) != expected]
    assert not changed, changed
    assert sha(HERE / 'plan.json') == before['plan_sha256']
    metrics = read_csv('metrics.csv')
    assert len(metrics) == 1080
    runs = {}
    keyed = {}
    for row in metrics:
        key = (row['direction'], row['method'], int(row['seed']), int(row['epoch']))
        assert key not in keyed
        keyed[key] = row
        path = ROOT / row['source_result']
        if path not in runs:
            runs[path] = json.loads(path.read_text(encoding='utf-8'))
            assert sha(path) == row['source_result_sha256']
        epoch = runs[path]['history'][int(row['epoch']) - 1]
        assert float(row['training_loss']) == epoch['mean_loss']
        for output, source in [('validation_macro_f1', 'macro_f1'),
                               ('validation_accuracy', 'accuracy'),
                               ('validation_balanced_accuracy', 'balanced_accuracy')]:
            assert float(row[output]) == epoch['source_validation'][source]
        assert row['validation_loss'] == row['learning_rate_logged'] == ''
        assert float(row['learning_rate_code_verified']) == 0.001
    assert len(runs) == 54
    for row in read_csv('curve_statistics.csv'):
        key = row['direction'], row['method'], int(row['epoch'])
        if row['metric'] == 'validation_loss':
            assert row['n'] == '0' and all(row[k] == '' for k in ['mean', 'sample_sd', 'min', 'max'])
            continue
        values = [float(keyed[key[0], key[1], seed, key[2]][row['metric']]) for seed in [7, 17, 27]]
        for field, computed in [('mean', st.mean(values)), ('sample_sd', st.stdev(values)),
                                ('min', min(values)), ('max', max(values))]:
            assert math.isclose(float(row[field]), computed, rel_tol=0, abs_tol=1e-14)
    summaries = read_csv('summary.csv')
    assert len(summaries) == 54
    for row in summaries:
        run = json.loads((ROOT / row['source_result']).read_text(encoding='utf-8'))
        f1 = [h['source_validation']['macro_f1'] for h in run['history']]
        assert int(row['best_epoch']) == next(i + 1 for i, value in enumerate(f1) if value == max(f1))
        assert math.isclose(float(row['block18_20_minus15_17_f1_pp']),
                            100 * (st.mean(f1[17:20]) - st.mean(f1[14:17])), abs_tol=1e-12)
        # Independent closed form of the six-point least-squares slope.
        late = f1[14:20]
        independent_slope = sum((i + 15 - 17.5) * y for i, y in enumerate(late)) / 17.5
        assert math.isclose(float(row['late_f1_slope_pp_per_epoch']), 100 * independent_slope, abs_tol=1e-12)
    assert len(read_csv('rf_inventory.csv')) == 6
    plots = [p for p in (HERE / 'curves').glob('*.png') if p.name != 'contact_sheet.png']
    assert len(plots) == 11
    assert len(list((HERE / 'curves').glob('*.pdf'))) == 11
    assert len(list((HERE / 'curves').glob('*.svg'))) == 11
    report = {'status': 'PASS', 'protected_existing_files_unchanged': len(before['files']),
              'plan_unchanged': True, 'epoch_csv_raw_values_verified': 1080,
              'source_runs_verified': 54, 'summary_rows_verified': 54,
              'curve_stats_rows_verified': len(read_csv('curve_statistics.csv')),
              'rf_formal_records_covered': 6, 'chart_types_verified': 11,
              'training_started': False, 'inference_started': False,
              'read_sensor_data': False, 'git_head_unchanged': True}
    (HERE / 'verification.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ClassificationChecks))
    if not result.wasSuccessful():
        raise SystemExit(1)
    verify()
