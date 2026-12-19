import unittest
import numpy as np

from src.course_sprint.position_resolution import contracts, training_ids, paired_rows, summary


class PositionTests(unittest.TestCase):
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
