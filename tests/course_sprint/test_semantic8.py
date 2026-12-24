import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from scripts import semantic8_train as s


class SemanticTests(unittest.TestCase):
    def test_adjusted_ce_and_gradient(self):
        logits = torch.tensor([[1.,2.],[3.,0.],[0.,1.]],requires_grad=True)
        b = torch.tensor([[0],[1],[0]])
        partner = torch.tensor([1,2,0])
        rad = torch.tensor([[2.,5.],[6.,1.],[3.,1.]])
        loss = s.semantic(logits,b,partner,torch.full((3,1),.5),rad)
        targets = torch.tensor([[2/3,1/3],[.75,.25],[1.,0.]])
        torch.testing.assert_close(loss,F.cross_entropy(logits,targets))
        loss.backward()
        torch.testing.assert_close(logits.grad,(logits.detach().softmax(1)-targets)/3)

    def test_source_only(self):
        jobs = json.loads((s.out/"plan.json").read_bytes())["jobs"]
        self.assertEqual(len(jobs),24)
        for j in jobs:
            calls = []
            def load(key,k):
                calls.append((key,k))
                return torch.ones(3,6,1,50),torch.arange(3)
            with patch.object(s.u,"load",load):
                s.u.inputs(j)
                self.assertEqual(calls,[(key,k) for k in [0,1] for key in j["sources"]])
                with self.assertRaises(ValueError):
                    s.u.inputs(dict(j,sources=[f"t{j['table']}-{j['hold']}"]+j["sources"][1:]))
                self.assertEqual(len(calls),6)
