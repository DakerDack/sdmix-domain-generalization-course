import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from src import bn_v5 as b, replay_v5 as t


class ReplayV5(unittest.TestCase):
    def test_public_evidence(self):
        from scripts.check_replay_v5 import verify
        verify()

    def test_split_and_seal(self):
        t.check_split()
        for site in t.c["reserved"]:
            with self.assertRaises(PermissionError):
                t.source(site,"train")
        with self.assertRaises(PermissionError):
            t.source(1,"test","final")
        with patch.dict(t.c["development"],select=[[1],31,40]):
            with self.assertRaises(AssertionError):
                t.check_split()
        with patch.dict(t.c["development"],select=[[4],30,40]):
            with self.assertRaises(AssertionError):
                t.check_split()

    def test_equal_site_weights_and_between_site_variance(self):
        a = torch.tensor([[0.,2.],[2.,4.]])
        z = torch.tensor([[5.,7.]]).repeat(5,1)
        net = nn.Sequential(nn.BatchNorm1d(2)).eval()
        fixed = b.calibrate(net,[a,z])
        torch.testing.assert_close(fixed[0].running_mean,torch.tensor([3.,5.]))
        torch.testing.assert_close(fixed[0].running_var,torch.full((2,),4.5))
        torch.testing.assert_close(net[0].running_mean,torch.zeros(2))
        with self.assertRaises(ValueError):
            b.predict([fixed.train()],a)

    def test_experts_independent_of_batch(self):
        torch.manual_seed(31)
        model = nn.Sequential(nn.BatchNorm1d(3),nn.Linear(3,19)).eval()
        x = torch.randn(380,3)
        for models in b.freeze_models(model,[x[:190],x[190:]+1]).values():
            self.assertTrue(torch.equal(b.predict(models,x),b.predict(models,x.flip(0),1).flip(0)))

    def test_tail_and_ratio(self):
        for size in t.c["probe_sizes"]:
            for ratio in t.c["ratios"]:
                batches = list(b.composition(380,size,0,ratio))
                np.testing.assert_array_equal(np.sort(np.concatenate(batches)),np.arange(760))
                self.assertEqual(int((batches[0]<380).sum()),size*ratio[0]//sum(ratio))
                self.assertGreater(min(map(len,batches)),1)

    def test_new_collapse_veto_and_tie(self):
        def matrix(n):
            eye = np.eye(19,dtype=int)
            return n*eye+(20-n)*np.roll(eye,1,axis=1)
        def samples():
            return [dict(job=j,fixed={k:dict(unseen=matrix(10 if k=="original" else 15))
                                      for k in t.c["methods"]}) for j in t.jobs]
        rows = samples()
        self.assertEqual(b.gate(rows)["winner"],"pooled")
        for row in rows:
            row["fixed"]["pooled"]["unseen"][0] = matrix(0)[0]
            row["fixed"]["experts"]["unseen"] = matrix(10)
        self.assertIsNone(b.gate(rows)["winner"])
        with self.assertRaises(AssertionError):
            b.gate(rows[:-1])
