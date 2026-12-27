import io
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import target_coral as tc


class CoralTests(unittest.TestCase):
    def test_regularized_identity_and_center(self):
        x = np.random.default_rng(7).normal(size=(18,4))
        z, center, a, error = tc.coral(x, x, 1.)
        np.testing.assert_allclose(a, np.eye(4), atol=1e-11)
        np.testing.assert_allclose(z, x-center, atol=1e-11)
        self.assertLess(error, 1e-12)

    def test_rank_deficient_and_order(self):
        rng = np.random.default_rng(8)
        x, t = rng.normal(size=(17,64)), rng.normal(size=(8,64)) + 10
        z, mean, a, _ = tc.coral(x,t,1.)
        np.testing.assert_allclose(z.mean(0), 0, atol=1e-10)
        np.testing.assert_allclose(z,tc.coral(x,t[::-1],1.)[0],atol=1e-10)
        cs, ct = (np.cov(s.T)+np.eye(64) for s in (x,t))
        np.testing.assert_allclose(a.T@cs@a,ct,atol=1e-10)
        np.testing.assert_allclose(mean, t.mean(0))

    @patch.object(tc, 'sha256', return_value='ok')
    def test_refuse_label_and_query_member(self, _):
        pins = dict(x='ok', n=2, subjects=['a','b'])
        for extra, forbidden in [({'y':[1,2]}, []), ({}, ['b'])]:
            b = io.BytesIO()
            np.savez(b, X=np.ones((2,3,64)), users=['a','b'], **extra)
            b.seek(0)
            with self.assertRaises(ValueError):
                tc.pool_features(b,pins,forbidden)

    def test_inference_independent_of_batch(self):
        torch.manual_seed(7)
        m = tc.fs.ActivityCNN()
        x = np.ones((5,3,64),np.float32)
        x[1:] *= 12
        stats = {'mean':[0]*3, 'scale':[1]*3}
        with self.assertRaises(ValueError):
            tc.features(m,x,stats,5)
        np.testing.assert_allclose(tc.features(m.eval(),x,stats,5)[0],
                                   tc.features(m,x[:1],stats,1)[0], atol=1e-5)

    def test_cannot_score_missing_or_changed_seal(self):
        with self.assertRaisesRegex(ValueError,'weight seal'):
            tc.check_lock(tc.PLAN,None,{}, {})
        with self.assertRaisesRegex(ValueError,'weight seal'):
            tc.check_lock(tc.PLAN,'bad',{}, {})

    def test_reject_invalid_features(self):
        for t in [np.zeros((1,3)), np.full((4,3),np.nan)]:
            with self.assertRaises(ValueError):
                tc.coral(np.ones((4,3)),t,1.)


if __name__ == '__main__':
    unittest.main()
