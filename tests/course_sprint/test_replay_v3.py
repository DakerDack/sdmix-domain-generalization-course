import unittest

import numpy as np

from src.replay_v3 import jobs, position_indices, runs, shuffled, trials, windows


class Replay(unittest.TestCase):
    def test_splits_follow_the_published_rng(self):
        a,b=shuffled(6080)
        self.assertEqual((len(a),len(b)),(4864,1216))
        np.testing.assert_array_equal(np.r_[a,b],np.random.RandomState(0).permutation(6080))

    def test_grouped_preserves_training_classes(self):
        rows=np.array([[1,1]]*4+[[1,2]]*2+[[2,1]]*4)
        a,b=trials(rows)
        self.assertEqual(len(a),8)
        self.assertEqual(set(rows[a,0]),{1,2})
        self.assertFalse(set(map(tuple,rows[a])) & set(map(tuple,rows[b])))
        np.testing.assert_array_equal(np.sort(np.r_[a,b]),np.arange(len(rows)))

    def test_complete_coverage_without_simultaneous_records(self):
        targets=[]
        for block in range(3):
            a,b,d=position_indices(block)
            np.testing.assert_array_equal(np.sort(np.r_[a,b,d]),np.arange(9120))
            self.assertTrue(np.all(d%60//20==block))
            targets.extend(d)
        np.testing.assert_array_equal(np.sort(targets),np.arange(9120))

    def test_rewindow_never_bridges_gap_or_activity(self):
        ix=np.array([57,58,59,60,62,63])
        self.assertEqual([len(r) for r in runs(ix)],[3,1,2])
        x=np.broadcast_to(np.arange(64)[:,None,None],(64,9,125))
        data,y=windows(x,ix)
        self.assertEqual(len(y),5+1+3)
        self.assertEqual(set(data.flatten()),set(ix))
        for a,b in zip(data,y):
            self.assertTrue(np.all(a//60==b))

    def test_experiment_budget(self):
        tasks=list(jobs())
        self.assertEqual(len(set(tasks)),363)
        self.assertEqual(sum(t[1]=="grid" for t in tasks),240)
        self.assertEqual(sum(t[0]=="position" for t in tasks),75)
        self.assertEqual({t[-1] for t in tasks if t[1]!="grid"},{7,17,27})
