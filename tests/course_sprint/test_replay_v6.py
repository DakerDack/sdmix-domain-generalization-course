import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import replay_v6_inputs as audit, score_replay_v6 as score
from src import replay_v6 as v


class ReplayV6(unittest.TestCase):
    def test_overlap(self):
        a = audit.overlap()
        self.assertEqual((a["train"],a["select"],a["select_any"],a["select_full"]),(14470,3618,3610,2256))
        self.assertEqual(a["shared_frames"],358025)
        self.assertTrue(np.all(np.add(a["train_counts"],a["select_counts"])==952))

    def test_strict_split(self):
        v.t.check_split()
        with patch.object(v.t,"source",return_value=(torch.zeros(1),torch.zeros(1))) as fetch, \
             patch.object(v,"paper",side_effect=AssertionError):
            for h in v.sites:
                src,_,_ = v.training_data("B",h)
                self.assertEqual(src,[s for s in v.sites if s!=h])
                self.assertEqual([call.args for call in fetch.call_args_list],
                                 [(s,k) for k in ("train","select") for s in src])
                fetch.reset_mock()
            for h in (0,4):
                with self.assertRaises(PermissionError):
                    v.training_data("B",h)
            fetch.assert_not_called()

    def test_gate(self):
        base = np.eye(19,dtype=int)*10+np.roll(np.eye(19,dtype=int),1,1)*10
        rows = [dict(method=k,hold=h,seed=s,cm=base if k=="bn" else np.eye(19,dtype=int)*20)
                for k in v.groups for h in v.sites for s in v.seeds]
        self.assertEqual(score.gate(rows)["winner"],"all")
        for row in rows:
            if row["method"]=="all" and row["hold"]==3:
                row["cm"][0,:2] = [0,20]
            if row["method"]=="late" and row["seed"]!=7:
                row["cm"] = base
        result = score.gate(rows)
        self.assertIsNone(result["winner"])
        self.assertEqual(result["results"]["all"]["collapse"],[[3,0]])
        self.assertIn("seeds",result["results"]["late"]["failed"])
        with self.assertRaises(AssertionError):
            score.gate(rows[:-1])

    @unittest.skipUnless((v.t.v.old.cpu/"alg/algs/SDMix.py").exists(),"needs local upstream snapshot")
    def test_gn(self):
        torch.set_num_threads(1)
        for kind,expected in v.groups.items():
            model = v.model(kind,v.t.args_for(7)).network.eval()
            layers = [m for m in model.modules() if isinstance(m,(torch.nn.GroupNorm,torch.nn.BatchNorm1d,
                                                                 torch.nn.BatchNorm2d))]
            self.assertEqual([getattr(m,"num_groups",0) for m in layers],expected)
            x = torch.randn(5,9,1,125)
            torch.testing.assert_close(model(x)[:1],model(x[:1]),atol=1e-5,rtol=1e-5)
            model.train()
            model(x).square().mean().backward()
            for layer in layers:
                self.assertGreater(layer.weight.grad.abs().sum().item(),0)
