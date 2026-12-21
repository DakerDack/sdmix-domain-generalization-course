import unittest
from unittest.mock import patch

import torch

from src import full_v2 as experiment


class FullBudget(unittest.TestCase):
    def test_author_budget(self):
        self.assertEqual(experiment.schedule([1824]*3), (57, 8551))
        self.assertEqual(experiment.schedule([4864]*4), (152, 22801))
        self.assertEqual(experiment.schedule([186, 226, 390]), (5, 872))
        with self.assertRaises(ValueError):
            experiment.schedule([31, 900])

    def test_only_train_used_for_stats(self):
        def load(name, domain, part):
            self.assertNotEqual(domain, 1)
            self.assertIn(part, (0, 1))
            return torch.full((4, 1, 1, 2), float(domain+part*100)), torch.zeros(4)
        with patch.object(experiment, "load", load):
            stream, train, valid, mu, sd = experiment.port_sources("pam", 1)
            self.assertAlmostEqual(mu.item(), 5/3)
            self.assertEqual(len(train), 3)
            self.assertEqual(len(next(stream)), 3)
            self.assertGreater(valid[0][0].min().item(), 50)

    def test_radius_includes_tail_and_guards_singleton(self):
        net = torch.nn.Module()
        net.network = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Identity())
        a = torch.zeros(66, 1, 1, 1)
        a[64] = 65
        y = torch.zeros(66, dtype=torch.long)
        y[-1] = 1
        self.assertEqual(experiment.radius(net, [(a,y)], 3), 1)
        self.assertTrue(net.training)
        torch.testing.assert_close(net.class_r[0], torch.tensor([64., 1e-6, 0.]))
