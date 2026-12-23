"""Independent checks from published matrices and interrupted source logs."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score


root = Path("artifacts/replay_v6")


def logs(name):
    return [json.loads(x) for x in (root/name).read_text().splitlines()]


class ReplayEvidence(unittest.TestCase):
    def test_restarts(self):
        completed = {f"bn_{r['hold']}_{r['seed']}":r for r in logs("A_training.jsonl")}
        self.assertEqual(len(completed),15)
        interrupted = logs("A_interruptions.jsonl")
        self.assertEqual(len({r["job"] for r in interrupted}),5)
        for r in interrupted:
            self.assertEqual(r["matched_prefix"],241)
            self.assertEqual(r["trace"][-1][0],24000)
            self.assertEqual(r["trace"],completed[r["job"]]["trace"][:241])

    def test_metrics(self):
        for track,n in [("A",15),("B",27)]:
            pairs = list(csv.DictReader((root/f"{track}_pairs.csv").read_text().splitlines()))
            classes = list(csv.DictReader((root/f"{track}_classes.csv").read_text().splitlines()))
            self.assertEqual(len(pairs),n)
            self.assertEqual(len(classes),n*19)
            for i,(r,q) in enumerate(zip(logs(f"{track}_scores.jsonl"),pairs,strict=True)):
                with self.subTest(track=track,method=r["method"],hold=r["hold"],seed=r["seed"]):
                    for key in ("method","hold","seed"):
                        self.assertEqual(str(r[key]),q[key])
                    cm = np.array(r["cm"])
                    y,p = np.repeat(np.indices(cm.shape).reshape(2,-1),cm.ravel(),axis=1)
                    metrics = [accuracy_score(y,p),balanced_accuracy_score(y,p),
                               f1_score(y,p,average="macro")]
                    reported = [float(q[k]) for k in ("acc","ba","f1")]
                    np.testing.assert_allclose(np.array(metrics)*100,reported,rtol=0,atol=1e-6)
                    recalls = [float(c["recall"]) for c in classes[i*19:(i+1)*19]]
                    np.testing.assert_allclose(recall_score(y,p,average=None)*100,recalls,
                                               rtol=0,atol=1e-6)
