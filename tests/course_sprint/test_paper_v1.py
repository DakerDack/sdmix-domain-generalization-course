import csv
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from src.paper_v1 import consistency, jobs, metric, pam_windows, pack, config, sha


class Paper(unittest.TestCase):
    def test_sync_loss(self):
        x=torch.randn(1,6,4).expand(4,-1,-1)
        self.assertAlmostEqual(consistency(x).item(),0,places=6)
        z=torch.randn(4,6,4,requires_grad=True)
        consistency(z).backward()
        self.assertGreater(z.grad.abs().sum().item(),0)

    def test_order(self):
        a=np.arange(8*19*60).reshape(8,19,60,1,1)
        groups=[pack(a[:,:,s]) for s in (slice(32),slice(32,40),slice(40,60))]
        self.assertEqual(len(set.union(*(set(x.flatten()) for x,y in groups))),9120)
        for x,y in groups:
            np.testing.assert_array_equal(x.flatten()//60%19,y)

    def test_continuity(self):
        d=np.ones((1000,54))
        d[:,0]=np.arange(1000)/100
        tr,va,te=pam_windows(d)
        self.assertEqual([len(tr),len(va),len(te)],[7,1,9])
        d[500:,0]+=1
        self.assertEqual(len(pam_windows(d)[2]),8)
        d[499,4]=np.nan
        self.assertEqual(len(pam_windows(d)[2]),7)
        self.assertEqual(metric(np.diag([1,0]))["f1"],.5)

    def test_export(self):
        total=0
        for mode in ("position","shar","pam","person","iid","scan","extension"):
            doc=json.loads(Path(f"artifacts/paper_v1/{mode}.json").read_text())
            self.assertEqual(doc["meta"]["config"],sha(config))
            for row,expected in zip(doc["records"],jobs(mode),strict=True):
                self.assertEqual(tuple(row[k] for k in ("target","method","seed","params")),expected)
                cm=np.asarray(row["confusion"])
                self.assertEqual(cm.sum(),row["support"][-1])
                for k,v in metric(cm).items():
                    np.testing.assert_allclose(v,row[k])
                total+=1
        self.assertEqual(total,576)
        with Path("docs/paper_reproduction/comparison.csv").open() as f:
            primary=[r for r in csv.DictReader(f) if r["target"]!="-"]
        self.assertEqual(len(primary),216)
        self.assertEqual(sum(r["v1_status"]=="APPROX" for r in primary),136)
