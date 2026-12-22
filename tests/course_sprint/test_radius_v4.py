import unittest

import torch
from src.radius_v4 import fast, jobs, mean_radius


class TestRadius(unittest.TestCase):
    def test_unequal_batches(self):
        z = torch.zeros(66, 2)
        z[64] = torch.tensor([3., 4.])
        y = torch.zeros(66, dtype=torch.long)
        y[65] = 1
        centers = torch.stack([z[:65].mean(0), z[65]])
        expected = torch.tensor([640/845, 0.]) / 5
        for order in (torch.arange(66), torch.arange(66).flip(0)):
            a = mean_radius(z[order], y[order], centers, "avg")
            torch.testing.assert_close(a, expected)
        self.assertGreater(fast.distances(z, y, centers, "avg")[0], 4.)
        self.assertLess(fast.distances(z.flip(0), y.flip(0), centers, "avg")[0], 1.)

    def test_budget(self):
        self.assertEqual(len(set(jobs)), 15)
        self.assertEqual(sum(j[0] == "position" for j in jobs), 3)
