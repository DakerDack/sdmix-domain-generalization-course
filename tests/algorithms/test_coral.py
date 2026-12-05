"""Source-domain CORAL formula, edge cases, isolation and versioned contract."""

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from src.algorithms.coral import coral_loss, coral_penalty
from src.algorithms.sdmix import METHODS as ORIGINAL_METHODS
from src.data.preprocess import TRAIN
from src.data.source import load_source
from src.models.cnn import ActivityCNN
from src.training.predict import evaluate_checkpoint
from src.training.run import METHODS, read_config, train_source


PILOT = Path('configs/experiments/stage_b_coral_pilot.v1.json')
V1 = Path('configs/experiments/stage_b_final.v1.json')
V2 = Path('configs/experiments/stage_b_final.v2.json')
torch.set_num_threads(2)


class CoralMathTests(unittest.TestCase):
    def test_unbiased_covariance_normalization_and_all_pair_average(self):
        z = torch.tensor([[0.], [2.], [0.], [4.], [3.], [3.]], requires_grad=True)
        domains = torch.tensor([1, 1, 7, 7, 20, 20])
        self.assertAlmostEqual(float(coral_penalty(z[:4], domains[:4]).detach()), 9.)
        self.assertAlmostEqual(float(coral_penalty(z, domains).detach()), 104 / 12, places=5)

    def test_translation_and_domain_renaming_invariance(self):
        torch.manual_seed(7)
        z = torch.randn(12, 5, dtype=torch.float64)
        domains = torch.arange(3).repeat_interleave(4)
        shifted = z + torch.tensor([100., -20., 3.], dtype=torch.float64)[domains, None]
        torch.testing.assert_close(coral_penalty(z, domains), coral_penalty(shifted, domains + 100))

    def test_identical_or_singular_covariances_are_safe(self):
        a = torch.tensor([[0., 0.], [1., 1.], [2., 2.]])
        z = torch.cat((a, a + 10))
        domains = torch.tensor([0, 0, 0, 1, 1, 1])
        self.assertEqual(float(coral_penalty(z, domains)), 0.)
        self.assertGreater(float(coral_penalty(torch.cat((a, a * 2)), domains)), 0.)

    def test_penalty_gradient_is_finite_and_nonzero(self):
        z = torch.tensor([[0., 0.], [1., 2.], [0., 0.], [4., 1.]], requires_grad=True)
        coral_penalty(z, torch.tensor([0, 0, 1, 1])).backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(float(z.grad.abs().sum()), 0.)

    def test_empty_small_and_one_valid_domain_give_differentiable_zero(self):
        for z, domains in ((torch.empty(0, 3), torch.empty(0, dtype=torch.long)),
                           (torch.ones(3, 3), torch.tensor([0, 1, 2])),
                           (torch.ones(3, 3), torch.tensor([0, 0, 1]))):
            with self.subTest(shape=z.shape):
                z.requires_grad_()
                loss = coral_penalty(z, domains)
                self.assertEqual(float(loss.detach()), 0.)
                loss.backward()
                torch.testing.assert_close(z.grad, torch.zeros_like(z))
        base = torch.tensor([[0.], [2.], [0.], [4.]])
        domains = torch.tensor([0, 0, 1, 1])
        torch.testing.assert_close(coral_penalty(base, domains),
                                  coral_penalty(torch.cat((base, torch.tensor([[1000.]]))),
                                                torch.cat((domains, torch.tensor([2])))))

    def test_nonfinite_malformed_and_invalid_weight_rejected(self):
        for value in (float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                coral_penalty(torch.tensor([[value], [1.]]), torch.tensor([0, 1]))
        for z, domains in ((torch.ones(3), torch.zeros(3, dtype=torch.long)),
                           (torch.ones(3, 0), torch.zeros(3, dtype=torch.long)),
                           (torch.ones(3, 2), torch.zeros(2, dtype=torch.long)),
                           (torch.ones(3, 2), torch.zeros(3))):
            with self.assertRaises(ValueError):
                coral_penalty(z, domains)
        for weight in (-1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                coral_loss(ActivityCNN(), torch.randn(4, 3, 64), torch.arange(4), torch.tensor([0, 0, 1, 1]), weight)

    def test_zero_weight_recovers_erm_and_alignment_updates_encoder(self):
        torch.manual_seed(7)
        model = ActivityCNN().eval()
        x, y, domains = torch.randn(8, 3, 64), torch.arange(8) % 6, torch.tensor([0] * 4 + [1] * 4)
        x[4:] *= 5
        ce = F.cross_entropy(model(x), y)
        loss, info = coral_loss(model, x, y, domains, 0.)
        torch.testing.assert_close(loss, ce)
        self.assertGreater(info['coral_penalty'], 0.)
        ce.backward()
        original_gradient = model.encoder[0].weight.grad.clone()
        model.zero_grad()
        aligned, info = coral_loss(model, x, y, domains, 1.)
        self.assertGreater(float(aligned.detach()), float(ce.detach()))
        aligned.backward()
        self.assertTrue(torch.isfinite(model.encoder[0].weight.grad).all())
        self.assertFalse(torch.allclose(original_gradient, model.encoder[0].weight.grad))


class CoralIntegrationTests(unittest.TestCase):
    def test_frozen_v1_preserved_and_v2_only_adds_authorized_coral(self):
        self.assertEqual(hashlib.sha256(V1.read_bytes()).hexdigest(),
                         'c1edfc43a053a53f30e4ac590dc7e056e9f97e0d749998265fb18cb08a1aa1dc')
        old, new = json.loads(V1.read_text()), json.loads(V2.read_text())
        expected = copy.deepcopy(old)
        expected['version'] = 'g2-method-v2-coral'
        expected['training_config']['version'] = 'stage-b-final-training-v2-coral'
        expected['training_config']['methods'].append('coral')
        expected['training_config']['coral_weight'] = 1.
        expected['code'] = new['code']
        expected['incremental_review'] = new['incremental_review']
        self.assertEqual(new, expected)
        self.assertEqual(tuple(new['training_config']['methods']), tuple(ORIGINAL_METHODS) + ('coral',))
        self.assertEqual(tuple(METHODS), tuple(ORIGINAL_METHODS) + ('coral',))
        for item in new['code']:
            self.assertEqual(hashlib.sha256(Path(item['path']).read_bytes()).hexdigest(), item['sha256'])
        evidence = Path('artifacts/pilot/coral_v1')
        for line in (evidence / 'evidence.sha256').read_text().splitlines():
            expected_sha, name = line.split('  ', 1)
            self.assertEqual(hashlib.sha256((evidence / name).read_bytes()).hexdigest(), expected_sha, name)
        for release in (old, new):
            with patch('src.training.predict.torch.load') as checkpoint, patch('src.training.predict.np.load') as target:
                with self.assertRaises(PermissionError):
                    evaluate_checkpoint(Path('unread.pt'), Path('unread.npz'), release)
                checkpoint.assert_not_called(); target.assert_not_called()

    def test_source_only_training_uses_only_train_domains_and_same_budget(self):
        sys.path.insert(0, str(Path('tests/data').resolve()))
        from test_source_pipeline import uci_fixture
        cfg = read_config(PILOT)
        cfg.update(epochs=1, batch_size=16, inference_repeats=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'UCI HAR Dataset'
            uci_fixture(root, second_train=True)
            folder = root / 'train'
            np.savetxt(folder / 'subject_train.txt', [1] * 4 + [2] * 4, fmt='%d')
            np.savetxt(folder / 'y_train.txt', [1] * 8, fmt='%d')
            for path in (folder / 'Inertial Signals').glob('*.txt'):
                rows = np.loadtxt(path)
                signals = np.stack([rows[i // 4] + .1 * (i % 4) for i in range(8)])
                np.savetxt(path, signals)
            source = load_source('uci_har_to_pamap2', source_root=root)
            train = source.fit_normalizer().apply(source.partition(TRAIN))
            with patch('src.training.run.coral_loss', wraps=coral_loss) as called:
                result = train_source('uci_har_to_pamap2', 'coral', 7, cfg, Path(tmp) / 'coral', source_root=root)
                self.assertEqual(called.call_count, 1)
                passed = called.call_args.args
                self.assertEqual(sorted(hashlib.sha256(row.tobytes()).hexdigest()
                                        for row in passed[1].cpu().numpy()),
                                 sorted(hashlib.sha256(row.tobytes()).hexdigest() for row in train.X))
                self.assertEqual(set(passed[3].tolist()), {0, 1})
            erm = train_source('uci_har_to_pamap2', 'erm', 7, cfg, Path(tmp) / 'erm', source_root=root)
            self.assertEqual(result['resource']['parameters'], erm['resource']['parameters'])
            self.assertEqual(len(result['history']), len(erm['history']))
            self.assertGreater(result['history'][0]['mean_coral_penalty'], 0.)
            self.assertEqual(result['normalization']['fit_subjects'], ['uci_har:1', 'uci_har:2'])
            self.assertFalse(result['target_accessed'])
            self.assertNotIn('uci_har:9', result['normalization']['fit_subjects'])

    def test_missing_coral_weight_and_target_selection_rejected_before_loading(self):
        for change in ({'coral_weight': None}, {'selection_split': 'target_test'}):
            cfg = read_config(PILOT)
            cfg.update(change)
            with tempfile.TemporaryDirectory() as tmp, patch('src.training.run.load_source') as loader:
                with self.assertRaises(ValueError):
                    train_source('uci_har_to_pamap2', 'coral', 7, cfg, Path(tmp) / 'out')
                loader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
