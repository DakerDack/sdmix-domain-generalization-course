import json
import unittest

import torch

from scripts.check_replay_v3 import out, verify
from src.replay_fast import distances


class Replayed(unittest.TestCase):
    def test_batch_max_and_mean_with_incomplete_tail(self):
        torch.manual_seed(13)
        x=torch.randn(153,256)
        y=torch.arange(153)%19
        centers=torch.randn(19,256)
        for style in ("avg","max"):
            ref=torch.zeros(19)
            for a,b in zip(x.split(64),y.split(64)):
                for k in range(19):
                    d=[torch.sqrt(((v-centers[k])**2).sum()) for v in a[b==k]]
                    value=sum(d)/len(d) if style=="avg" else max(d)
                    ref[k]=max(ref[k],value)
            torch.testing.assert_close(distances(x,y,centers,style),ref,rtol=0,atol=0)

    def test_archive(self):
        verify()

    def test_full_budget(self):
        jobs=[json.loads(x) for x in (out/"runs.jsonl").read_text().splitlines()]
        self.assertEqual(sum(r["updates"] for r in jobs),2300466)
        self.assertEqual(sum("confusion" not in r for r in jobs),240)
        for row in jobs:
            if row["meta"]["job"][0]=="position":
                self.assertEqual(sum(map(sum,row["confusion"])),3040)
