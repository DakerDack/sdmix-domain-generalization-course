"""Synthetic FS1 tests. No activity recordings are opened."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from analysis.fewshot import (ActivityCNN, TRAIN, VALID, adapt, check_groups, evaluate,
                              frozen, metrics, support_indices)
from src.data.preprocess import Windows


def sample(users, role):
    users = np.repeat(users, 6)
    names = np.array(['a:' + str(u) for u in users])
    x = (np.arange(len(users)) + users * 100).astype('float32')[:, None, None]
    meta = pd.DataFrame(dict(subject_id=names, record_id=names, source_file=names, split=role,
                             raw_start=np.arange(len(users))))
    return Windows(x, np.arange(len(users)) % 6, meta)


class FewShotTests(unittest.TestCase):
    def setUp(self):
        self.pool = sample(range(6), TRAIN)
        self.holdout = sample([8, 9], VALID)
        self.users = ['a:8', 'a:9']

    def test_nested_shared_order(self):
        indices = support_indices(self.pool, self.users)
        subset = self.pool.take(indices)
        self.assertEqual(len(indices), 30)
        self.assertEqual(len(set(subset.metadata.subject_id)), 5)
        self.assertEqual(list(subset.y[:6]), list(range(6)))
        reverse = self.pool.take(np.arange(35, -1, -1))
        self.assertTrue(np.array_equal(subset.X, reverse.X[support_indices(reverse, self.users)]))

    def test_disjoint_query(self):
        check_groups(self.pool, self.holdout, self.users)
        with self.assertRaises(ValueError):
            support_indices(self.pool, ['a:1'])
        with self.assertRaises(ValueError):
            check_groups(self.pool, self.holdout, ['a:2'])
        self.holdout.X[0] = self.pool.X[2]
        with self.assertRaises(ValueError):
            check_groups(self.pool, self.holdout, self.users)

    def test_reject_record_and_class_shortage(self):
        self.holdout.metadata.loc[0, 'record_id'] = 'a:3'
        with self.assertRaises(ValueError):
            check_groups(self.pool, self.holdout, self.users)
        self.pool.y[self.pool.y == 1] = 5
        with self.assertRaises(ValueError):
            support_indices(self.pool, self.users)

    def test_only_head_changes(self):
        plan, _ = frozen()
        torch.manual_seed(7)
        m = ActivityCNN().eval()
        x = torch.randn(6,3,64)
        base = m(x).detach()
        tuned, history, _ = adapt(m, x, torch.arange(6), plan)
        self.assertEqual(len(history), 20)
        self.assertFalse(torch.equal(m.classifier.weight, tuned.classifier.weight))
        self.assertTrue(torch.equal(m(x), base))
        self.assertTrue(torch.allclose(tuned(x)[:1], tuned(x[:1]), atol=1e-6))
        for name, param in tuned.state_dict().items():
            if not name.startswith('classifier.'):
                self.assertTrue(torch.equal(m.state_dict()[name], param))

    def test_ece_boundaries(self):
        p = np.eye(6)
        p[0] = [.75,.25,0,0,0,0]
        m = metrics(p, np.arange(6), 15)
        self.assertAlmostEqual(m['ece'], 0.25/6)
        self.assertEqual(m['macro_f1'], 1.)
        self.assertEqual(m['bins'][-1][0],5)

    def test_score_requires_matching_seal(self):
        with patch('analysis.fewshot.sha256', return_value='a'), patch('analysis.fewshot.read') as reader:
            with self.assertRaises(ValueError):
                evaluate({}, {}, 'changed')
            reader.assert_not_called()
