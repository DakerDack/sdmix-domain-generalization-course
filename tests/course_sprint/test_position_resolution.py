import unittest
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from src.course_sprint.position_resolution import PUBLIC, contracts, training_ids, paired_rows, summary, read
from src.course_sprint.predict_covered import predict_window


class PositionTests(unittest.TestCase):
    def test_inference_refuses_batches_and_nonfinite_values(self):
        for x in (np.zeros((2, 3, 64)), np.full((3, 64), np.nan), np.zeros((64, 3))):
            with self.assertRaises(ValueError):
                predict_window(x)

    def test_archive_support_and_independent_recalculation(self):
        cfg, _ = contracts()
        records = read(PUBLIC/'models.json')
        self.assertEqual(len(records['cnn']), 48)
        self.assertEqual(sum(len(r['models']) for r in records['trees'].values()), 30)
        report = read(PUBLIC/'summary.json')
        rows = [read(f) for f in sorted(PUBLIC.glob('fold*.json'))]
        self.assertEqual(len(rows), 12)
        for k in range(4):
            group = [r for r in rows if r['fold'] == k]
            self.assertEqual({r['site'] for r in group}, set(cfg['positions']))
            self.assertEqual(len({r['rows_sha256'] for r in group}), 1)
            fold = records['folds'][k]
            self.assertFalse(set(fold['outer']) & set(fold['train']+fold['validation']))
            support = None
            for row in group:
                for arm in row['seeds'].values():
                    for matrices in arm.values():
                        self.assertEqual(sorted(map(int, matrices)), fold['outer'])
                        current = np.array(list(matrices.values())).sum(-1)
                        self.assertEqual(current.sum(), row['rows'])
                        if support is None:
                            support = current
                        np.testing.assert_array_equal(current, support)
        truth, pred = np.indices((6, 6)).reshape(2, -1)
        for pos, table in report['sites'].items():
            groups = [r for r in rows if r['site'] == pos]
            for method, stored in table.items():
                f1, recalls = [], []
                for seed in cfg['seeds']:
                    scores = []
                    for r in groups:
                        for cm in r['seeds'][str(seed)][method].values():
                            _, rc, fs, _ = precision_recall_fscore_support(
                                truth, pred, sample_weight=np.ravel(cm), zero_division=0)
                            scores.append(fs.mean())
                            recalls.append(rc)
                    f1.append(scores)
                np.testing.assert_allclose(np.mean(f1, axis=0), stored['people'])
                np.testing.assert_allclose(np.mean(f1, axis=1), stored['seeds'])
                np.testing.assert_allclose(np.mean(recalls, axis=0), stored['recall'])
                self.assertAlmostEqual(np.mean(f1), stored['macro_f1'])
        recomputed = summary(rows, cfg)
        self.assertEqual(recomputed['gates'], report['gates'])
        for site, table in recomputed['sites'].items():
            for method, entry in table.items():
                np.testing.assert_allclose(entry['ci'], report['sites'][site][method]['ci'], atol=1e-12)

    def test_strict_excludes_other_sensors_and_entire_held_out_people(self):
        data = dict(subject=np.repeat([1, 2, 3], 3), position=np.tile(['chest', 'wrist', 'ankle'], 3))
        fold = dict(train=[1], validation=[2], outer=[3])
        np.testing.assert_array_equal(training_ids(data, fold, ['chest']), [0])
        np.testing.assert_array_equal(training_ids(data, fold, ['chest', 'wrist', 'ankle']), [0, 1, 2])
        fold['outer'].append(1)
        with self.assertRaises(ValueError):
            training_ids(data, fold, ['chest'])

    def test_across_class_overlap_is_rejected(self):
        data = dict(subject=np.ones(12), start=np.arange(12), stop=np.arange(12)+2, y=np.tile(range(6),2))
        with self.assertRaisesRegex(ValueError, 'Overlapping'):
            paired_rows(data, [1])

    def test_mean_recall_can_mask_one_person(self):
        cfg, _ = contracts()
        rows = []
        for site in cfg['positions']:
            for f in range(4):
                users = [str(101+2*f), str(102+2*f)]
                cm = {u: np.eye(6, dtype=int).tolist() for u in users}
                if f == 0 and site == 'ankle':
                    cm['101'][4] = cm['101'][3]
                methods = {'sdmix': {u: np.ones((6, 6), dtype=int).tolist() for u in users},
                           'strict_adaptive': cm, 'covered': cm, 'bridge': cm}
                rows.append(dict(site=site, fold=f, seeds={str(s): methods for s in cfg['seeds']}))
        report = summary(rows, cfg)
        self.assertTrue(report['sites']['wrist']['covered']['passed'])
        self.assertEqual(report['sites']['ankle']['covered']['zero_user_class'], [[101, 4]])
        self.assertFalse(any(report['gates'].values()))
        rows[-1] = rows[-2]
        with self.assertRaisesRegex(ValueError, 'exactly once'):
            summary(rows, cfg)
