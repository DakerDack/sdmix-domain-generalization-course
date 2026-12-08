import unittest

import numpy as np
import torch

from src.performance_v2.physics import stress_matrices
from src.performance_v3.model import HybridCNN, build_model
from src.performance_v3.physics import physical_view, limited_rotation
from src.performance_v3.protocol import read_config


class ModelPhysicsTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read_config()
        rng = np.random.default_rng(7)
        self.x = rng.normal(0, .3, (12, 3, 64)).astype(np.float32)
        self.x[:, 0] += 9.80665
        torch.manual_seed(7); torch.set_num_threads(2)

    def test_static_posture_preserved_but_invariants_cannot_identify_its_orientation(self):
        x = np.zeros((3, 3, 64), np.float32)
        x[0, 0], x[1, 1] = 9.80665, 9.80665
        h = physical_view(x, 'hybrid', self.cfg)
        np.testing.assert_allclose(h[0, :3], h[1, :3], atol=1e-6)
        self.assertFalse(np.allclose(h[0, 3:9], h[1, 3:9]))
        np.testing.assert_allclose(h[:2, -1], 1.)
        np.testing.assert_allclose(h[2, 3:], 0.)
        m = HybridCNN(self.cfg); m.eval()
        t = torch.from_numpy(h)
        full = m.features(t)
        m.ablation = 'no_posture'
        invariant = m.features(t)
        torch.testing.assert_close(invariant[0], invariant[1])
        self.assertGreater(float((full[0]-full[1]).abs().max().detach()), 1e-5)
        m.ablation = 'no_motion'
        pose = m.features(t)
        self.assertTrue(torch.isfinite(pose).all())
        torch.testing.assert_close(full, invariant + pose)

    def test_motion_invariance_capacity_control_invariance_and_hybrid_direction_dependency(self):
        base = physical_view(self.x, 'hybrid', self.cfg)
        cap = physical_view(self.x, 'invariant_aux', self.cfg)
        for name, q in stress_matrices().items():
            with self.subTest(name=name):
                h = physical_view(q @ self.x, 'hybrid', self.cfg)
                a = physical_view(q @ self.x, 'invariant_aux', self.cfg)
                np.testing.assert_allclose(h[:, :3], base[:, :3], atol=4e-6)
                np.testing.assert_allclose(h[:, -1], base[:, -1], atol=4e-6)
                np.testing.assert_allclose(a, cap, atol=4e-6)
        rotated = physical_view(stress_matrices()['z90'] @ self.x, 'hybrid', self.cfg)
        self.assertFalse(np.allclose(rotated[:, 3:9], base[:, 3:9]))

    def test_gravity_axis_rotation_limited_proper_reproducible_and_zero_safe(self):
        a, q = limited_rotation(self.x, torch.Generator().manual_seed(17), self.cfg)
        b, qb = limited_rotation(self.x, torch.Generator().manual_seed(17), self.cfg)
        np.testing.assert_array_equal(a, b); np.testing.assert_array_equal(q, qb)
        np.testing.assert_allclose(q @ q.transpose(0, 2, 1), np.broadcast_to(np.eye(3), q.shape), atol=1e-6)
        np.testing.assert_allclose(np.linalg.det(q), 1., atol=1e-6)
        angle = np.arccos(np.clip((np.trace(q, axis1=1, axis2=2)-1)/2, -1, 1))
        self.assertLessEqual(float(angle.max()), np.pi/6 + 1e-5)
        np.testing.assert_allclose(a.mean(2), self.x.mean(2), atol=3e-6)
        np.testing.assert_allclose(np.linalg.norm(a, axis=1), np.linalg.norm(self.x, axis=1), atol=3e-6)
        self.assertFalse(np.allclose(a, self.x))
        tiny = np.ones((2, 3, 64), np.float32) * .001
        z, qz = limited_rotation(tiny, torch.Generator().manual_seed(7), self.cfg)
        np.testing.assert_array_equal(z, tiny)
        np.testing.assert_array_equal(qz, np.broadcast_to(np.eye(3), qz.shape))
        np.testing.assert_array_equal(physical_view(tiny, 'hybrid', self.cfg)[:, 3:], 0.)

    def test_model_capacity_residual_bound_regularizer_and_both_branch_gradients(self):
        t = torch.from_numpy(physical_view(self.x, 'hybrid', self.cfg))
        for c in self.cfg['candidates']:
            m = build_model(c, self.cfg)
            self.assertEqual(sum(p.numel() for p in m.parameters()), 26053 if c['model']=='single' else 27253)
        m = HybridCNN(self.cfg); m.eval()
        residual = m.pose_residual(t)
        self.assertLessEqual(float(residual.abs().max().detach()), 1.)
        self.assertGreaterEqual(float(m.regularizer(t).detach()), 0.)
        self.assertLessEqual(float(m.regularizer(t).detach()), .01)
        loss = torch.nn.functional.cross_entropy(m(t), torch.arange(len(t)) % 5) + m.regularizer(t)
        loss.backward()
        for p in (m.motion.encoder[0].weight, m.posture[0].weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.abs().sum()), 0.)

    def test_bad_shape_nonfinite_view_unknown_kind_rejected(self):
        for x, kind in [(self.x, 'unknown'), (self.x[:, :2], 'hybrid'),
                         (np.full_like(self.x, np.nan), 'hybrid')]:
            with self.assertRaises(ValueError):
                physical_view(x, kind, self.cfg)


if __name__ == '__main__':
    unittest.main()
