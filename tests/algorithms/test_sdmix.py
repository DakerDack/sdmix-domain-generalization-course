"""Stage B math, source isolation, and real training integration checks."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.algorithms.sdmix import (METHODS, class_radii, large_margin_loss,
                                  mixed_loss, pair_indices, semantic_weights)
from src.models.cnn import ActivityCNN
from src.training.run import read_config, train_source
from src.training.predict import evaluate_checkpoint


torch.set_num_threads(2)


class SemanticTests(unittest.TestCase):
    def test_paper_weight_endpoints_zero_radius_and_scale_invariance(self):
        a, b = torch.tensor([2., 0., 0., 1., 1.]), torch.tensor([1., 0., 4., 1., 1.])
        lam = torch.tensor([.25, .7, .3, 0., 1.])
        weights = semantic_weights(lam, a, b)
        torch.testing.assert_close(weights, torch.tensor([.4, .7, 0., 0., 1.]))
        torch.testing.assert_close(weights, semantic_weights(lam, a * 1e20, b * 1e20))
        torch.testing.assert_close(weights + (1 - weights), torch.ones_like(weights))
        with self.assertRaises(ValueError):
            semantic_weights(.5, torch.tensor([-1.]), torch.ones(1))
        with self.assertRaises(ValueError):
            semantic_weights(1.1, torch.ones(1), torch.ones(1))

    def test_radii_match_centroid_max_and_missing_classes_are_finite(self):
        z = torch.tensor([[0., 0.], [2., 0.], [6., 0.], [6., 0.]])
        y, d = torch.tensor([0, 0, 1, 1]), torch.tensor([0, 0, 1, 1])
        r = class_radii(z, y, d, domains=3, classes=3)
        self.assertEqual(r[0, 0].item(), 1.)
        self.assertEqual(r[1, 1].item(), 0.)
        self.assertEqual(r[2, 0].item(), 1.)
        self.assertTrue(torch.isfinite(r).all())
        self.assertTrue((r >= 0).all())

    def test_robust_quantile_shrinkage_and_ema_change_the_estimator(self):
        z = torch.cat((torch.zeros(19, 2), torch.tensor([[100., 0.]])))
        y = torch.zeros(20, dtype=torch.long)
        d = torch.cat((torch.zeros(10, dtype=torch.long), torch.ones(10, dtype=torch.long)))
        vanilla = class_radii(z, y, d, domains=2, classes=1)
        robust = class_radii(z, y, d, domains=2, classes=1, robust=True, quantile=.8, shrink=10)
        self.assertLess(robust[1, 0], vanilla[1, 0])
        old = torch.full_like(robust, 2)
        smooth = class_radii(z, y, d, domains=2, classes=1, robust=True,
                             quantile=.8, shrink=10, previous=old, momentum=.8)
        torch.testing.assert_close(smooth, .8 * old + .2 * robust)

    def test_domain_balanced_class_pairing_uses_other_source_domains(self):
        y = torch.tensor([0] * 10 + [1] * 10 + [0, 1] + [0, 1])
        d = torch.tensor([0] * 20 + [1] * 2 + [2] * 2)
        anchors = torch.zeros(2000, dtype=torch.long)
        j = pair_indices(y, d, anchors, balanced=True, same_class_probability=.5,
                         generator=torch.Generator().manual_seed(7))
        self.assertTrue((d[j] != d[anchors]).all())
        self.assertTrue(.4 < float((d[j] == 1).float().mean()) < .6)
        self.assertTrue(.4 < float((y[j] == 0).float().mean()) < .6)
        normal = pair_indices(y, d, torch.arange(len(y)), balanced=False,
                              generator=torch.Generator().manual_seed(7))
        self.assertTrue((d[normal] != d).all())
        with self.assertRaises(ValueError):
            pair_indices(y, torch.zeros_like(d), anchors, balanced=True)

    def test_pairing_missing_classes_and_single_observed_class(self):
        y = torch.tensor([0, 0, 1, 1])
        d = torch.tensor([0, 0, 1, 1])
        for same in (0., 1.):
            j = pair_indices(y, d, torch.arange(4), balanced=True, same_class_probability=same)
            self.assertTrue((d[j] != d).all())
        j = pair_indices(torch.zeros(4, dtype=torch.long), d, torch.arange(4), balanced=True)
        self.assertTrue((d[j] != d).all())


class LossTests(unittest.TestCase):
    def test_large_margin_matches_official_softmax_boundary_formula(self):
        torch.manual_seed(7)
        features = torch.randn(4, 5, requires_grad=True)
        classifier = torch.nn.Linear(5, 3)
        logits = classifier(features)
        y = torch.tensor([0, 1, 2, 0])
        actual = large_margin_loss(logits, y, features, gamma=1., top_k=2)
        p = logits.softmax(1)
        onehot = torch.nn.functional.one_hot(y, 3)
        gap = (p * onehot).sum(1, keepdim=True) - (p * (1 - onehot)).topk(2, dim=1).values
        norms = torch.stack([torch.autograd.grad(gap[:, k].sum(), features,
                             retain_graph=True)[0].norm(dim=1) for k in range(2)], 1).detach()
        distance = (gap / (norms + 1e-8)).mean(1)
        expected = (1. - distance.clamp_min(-3.)).relu() - 1.
        torch.testing.assert_close(actual, expected)
        actual.mean().backward()
        self.assertGreater(float(classifier.weight.grad.abs().sum()), 0)
        self.assertTrue(torch.isfinite(features.grad).all())

    def test_zero_classifier_and_topk_bounds_are_numerically_safe(self):
        z = torch.randn(3, 5, requires_grad=True)
        classifier = torch.nn.Linear(5, 3)
        torch.nn.init.zeros_(classifier.weight)
        loss = large_margin_loss(classifier(z), torch.tensor([0, 1, 2]), z, top_k=2)
        loss.mean().backward()
        self.assertTrue(torch.isfinite(loss).all())
        with self.assertRaises(ValueError):
            large_margin_loss(classifier(z), torch.tensor([0, 1, 2]), z, top_k=3)

    def test_every_ablation_changes_computation_and_equal_radii_recover_mixup(self):
        torch.manual_seed(17)
        model = ActivityCNN()
        x, y, d = torch.randn(8, 3, 64), torch.arange(8) % 6, torch.arange(8) % 2
        j = torch.arange(8).flip(0)
        radii = torch.arange(1, 13).float().reshape(2, 6)
        values = {}
        for method in METHODS:
            model.zero_grad()
            loss, info = mixed_loss(model, x, y, d, j, lam=.4, radii=radii,
                                    method=method, gamma=1., top_k=2)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None), 0)
            values[method] = float(loss.detach())
            if method != 'erm':
                self.assertTrue(info['mixed'])
        self.assertNotAlmostEqual(values['mixup'], values['semantic_mixup'])
        self.assertNotAlmostEqual(values['mixup'], values['margin_mixup'])
        self.assertNotAlmostEqual(values['semantic_mixup'], values['sdmix'])
        a, _ = mixed_loss(model, x, y, d, j, lam=.4, radii=torch.ones_like(radii), method='mixup')
        b, _ = mixed_loss(model, x, y, d, j, lam=.4, radii=torch.ones_like(radii), method='semantic_mixup')
        torch.testing.assert_close(a, b)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA hardware unavailable; CPU is the frozen reference')
    def test_cuda_cpu_loss_and_gradient_agree(self):
        torch.manual_seed(7)
        cpu = ActivityCNN().eval()
        gpu = copy.deepcopy(cpu).cuda()
        x, y, d, j = torch.randn(8, 3, 64), torch.arange(8) % 6, torch.arange(8) % 2, torch.arange(8).flip(0)
        kwargs = dict(lam=.4, method='sdmix', gamma=1., top_k=2)
        a, _ = mixed_loss(cpu, x, y, d, j, radii=torch.ones(2, 6), **kwargs)
        b, _ = mixed_loss(gpu, x.cuda(), y.cuda(), d.cuda(), j.cuda(), radii=torch.ones(2, 6).cuda(), **kwargs)
        a.backward(); b.backward()
        torch.testing.assert_close(a, b.cpu(), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(cpu.classifier.weight.grad, gpu.classifier.weight.grad.cpu(), atol=1e-3, rtol=1e-3)


class TrainingTests(unittest.TestCase):
    def test_final_release_pins_code_seeds_and_inference_contract(self):
        import hashlib
        path = Path('configs/experiments/stage_b_final.v2.json')
        release = json.loads(path.read_text())
        cfg = read_config(path)
        self.assertEqual(cfg['seeds'], [7, 17, 27])
        self.assertEqual(cfg['epochs'], 20)
        self.assertEqual(len(cfg['methods']), 9)
        self.assertEqual(release['target_contract']['stage_b_real_target_evaluations'], 0)
        for item in release['code']:
            self.assertEqual(hashlib.sha256(Path(item['path']).read_bytes()).hexdigest(), item['sha256'])

    def fixture(self, root):
        import sys
        sys.path.insert(0, str(Path('tests/data').resolve()))
        from test_source_pipeline import uci_fixture
        uci_fixture(root, second_train=True)
        # The existing fixture has two training users and one source validation user.
        return root

    def test_source_training_checkpoint_metrics_and_determinism(self):
        cfg = read_config(Path('configs/experiments/stage_b_pilot.v1.json'))
        cfg.update(epochs=1, batch_size=2, inference_repeats=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = self.fixture(Path(tmp) / 'UCI HAR Dataset')
            for method in ('erm', 'sdmix_ab'):
                out = Path(tmp) / method
                a = train_source('uci_har_to_pamap2', method, 7, cfg, out, source_root=root)
                b = train_source('uci_har_to_pamap2', method, 7, cfg, Path(tmp) / (method + '-repeat'), source_root=root)
                self.assertEqual(a['best']['metrics'], b['best']['metrics'])
                self.assertEqual(a['checkpoint_sha256'], b['checkpoint_sha256'])
                self.assertTrue(a['target_accessed'] is False)
                self.assertEqual(a['normalization']['fit_subjects'], ['uci_har:1', 'uci_har:2'])
                self.assertTrue((out / 'best.pt').is_file())
                self.assertTrue((out / 'result.json').is_file())
                self.assertGreater(a['resource']['parameters'], 0)
                # Synthetic target bundle tests inference only; no real target is opened.
                target = Path(tmp) / (method + '-target.npz')
                np.savez(target, X=np.zeros((3, 3, 64), dtype=np.float32),
                         y=np.array([0, 1, 5], dtype=np.int64),
                         subject_id=np.array(['pamap2:mock'] * 3), dataset_id=np.array('pamap2'))
                freeze = {'status': 'FROZEN', 'gate': 'G2_APPROVED', 'training_config': cfg, 'seeds': [7, 17, 27],
                          'directions': ['uci_har_to_pamap2', 'pamap2_to_uci_har']}
                metrics = evaluate_checkpoint(out / 'best.pt', target, freeze)
                self.assertEqual(metrics['overall']['windows'], 3)
                self.assertEqual(metrics['target_dataset'], 'pamap2')
                bad = copy.deepcopy(freeze)
                bad['training_config']['epochs'] = 2
                with self.assertRaises(ValueError):
                    evaluate_checkpoint(out / 'best.pt', target, bad)
                freeze['status'] = 'DRAFT'
                with self.assertRaises(ValueError):
                    evaluate_checkpoint(out / 'best.pt', target, freeze)

    def test_target_split_and_tampered_frozen_data_config_are_rejected(self):
        cfg = read_config(Path('configs/experiments/stage_b_pilot.v1.json'))
        cfg['selection_split'] = 'target_test'
        with tempfile.TemporaryDirectory() as tmp:
            with patch('src.training.run.load_source', side_effect=AssertionError('must reject before loading')):
                with self.assertRaises(ValueError):
                    train_source('uci_har_to_pamap2', 'erm', 7, cfg, Path(tmp))
        cfg = read_config(Path('configs/experiments/stage_b_pilot.v1.json'))
        cfg['data_config_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            train_source('uci_har_to_pamap2', 'erm', 7, cfg, Path('unused'))


if __name__ == '__main__':
    unittest.main()
