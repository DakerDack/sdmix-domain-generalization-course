"""Source-only evidence and synthetic mechanism checks for Replay V7."""
import csv
import unittest

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
import torch

from scripts import controls_replay_v7 as c
from scripts import check_replay_v7 as check
from scripts.indices_replay_v7 import audit
from src.replay_v7 import v, lines, out, records, key, floor


class TestV7(unittest.TestCase):
    def test_sources(self):
        self.assertEqual(v.read(out/"lock.json"),c.fingerprint())
        for i in [0,4]:
            with self.assertRaises(PermissionError):
                v.t.source(i,"validate")
        with self.assertRaises(PermissionError):
            v.t.source(1,"test")
        for row,r in zip(lines(out/"fixed.jsonl"),records(),strict=True):
            self.assertEqual(row["job"],key(r))
            self.assertEqual([(d["split"],d["site"]) for d in row["sites"]],
                [(q,i) for i in [1,2,3] for q in ["train","validate"] if q!="train" or i!=r["hold"]])
            for a in row["sites"]:
                for i in [1,2]:
                    self.assertEqual(a["layers"][f"post{i}"]["zero"],sum(a[f"dead{i}"]))
                if a.get("local"):
                    local = a["local"]
                    self.assertEqual(local["original"]["nonzero_grad"],0)
                    self.assertEqual(local["no_shift"]["nonzero_grad"],local["n"])
                for g in a["geometry"].values():
                    self.assertEqual(len(g["center_dist"]),171)
                    self.assertEqual(len(g["variance"]),19)

    def test_indices(self):
        data = audit()
        self.assertEqual(data,v.read(out/"indices.json"))
        self.assertEqual(data["62"]["shared_frames"],358025)
        self.assertEqual(data["125"]["shared_frames"],0)
        self.assertEqual(data["62"]["valid_ids_sha256"],data["62.5"]["valid_ids_sha256"])
        self.assertNotEqual(data["62"]["shared"],data["62.5"]["shared"])

    def test_clip_against_autograd(self):
        x = torch.tensor([[20.,0.],[1.,0.],[-1.,0.]],requires_grad=True)
        w = torch.eye(2)
        y = torch.ones(3,dtype=torch.long)
        logits = x@w.T
        p = logits.softmax(1)
        gap = p[:,1]-p[:,0]
        g = torch.autograd.grad(gap.sum(),x,retain_graph=True)[0]
        d = gap/(g.norm(dim=1)+1e-8)
        self.assertEqual(int((d < -30000).sum()),1)
        self.assertEqual(c.wrong_clip(logits,y,w),(2,1))
        self.assertEqual(c.wrong_clip(logits,logits.argmax(1),w),(0,0))
        ce = c.CE()(logits,y,[x])
        self.assertEqual(ce.shape,(3,))
        self.assertGreater(torch.autograd.grad(ce.sum(),x)[0][0].norm().item(),0)

    def test_temporal_coverage(self):
        expected = {key(r):r for r in records() if r["guards"]}
        for row in lines(out/"timeline.jsonl"):
            r = expected.pop(row["job"])
            self.assertEqual(row["original"],r["checkpoint"])
            self.assertEqual(row["trace"],82)
            self.assertEqual([a["step"] for a in row["intervals"]],list(range(0,8016,53)))
            events = [e for a in row["intervals"] for e in a["guards"]]
            self.assertEqual(len(events),r["guards"])
            for s,k,x,n in events:
                self.assertIn(s,r["sites"])
                self.assertIn(k,range(19))
                self.assertTrue(0<=x<floor and 0<=n<=90)
        self.assertFalse(expected)

    def test_new_collapse_veto(self):
        cm = np.tile(np.eye(19,dtype=int)*20,(9,1,1))
        base = cm.copy()
        base[:,:,1:] = 0
        base[:,:,0] = 20
        cm[:3,0,0] = 0
        cm[:3,0,1] = 20
        result = check.evaluate(base,cm)
        self.assertGreater(result["delta"][1],2)
        self.assertIn("classes",result["failed"])
        self.assertEqual(result["collapse"],[[1,"sitting"]])

    def test_paired_results(self):
        results,table = check.pairs()
        self.assertEqual(v.read(out/"summary.json"),results)
        self.assertEqual(table,(out/"pairs.csv").read_text())
        old = lines(v.out/"B_scores.jsonl")
        data = old+v.read(out/"probe.json")["rows"][9:]+lines(out/"ce_scores.jsonl")
        self.assertEqual(len(data),45)
        for row,r in zip(csv.DictReader(table.splitlines()),data,strict=True):
            cm = np.array(r["cm"])
            y,p = np.repeat(np.indices(cm.shape).reshape(2,-1),cm.ravel(),axis=1)
            expected = [accuracy_score(y,p),f1_score(y,p,average="macro"),
                        balanced_accuracy_score(y,p),*recall_score(y,p,average=None)]
            actual = [float(row[k]) for k in ["accuracy","f1","ba",*check.activities]]
            np.testing.assert_allclose(actual,np.array(expected)*100,rtol=0,atol=1e-6)
