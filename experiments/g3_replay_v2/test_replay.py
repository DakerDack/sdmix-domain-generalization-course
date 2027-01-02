"""Synthetic gate tests only; no real source/target loading or full training."""

import io
from pathlib import Path
import subprocess
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch
from src.algorithms.sdmix import class_radii, mixed_loss
from src.models.cnn import ActivityCNN


class ReplayTests(unittest.TestCase):
    def test_step_exact_epochs(self):
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.Adam([parameter], lr=0.001, weight_decay=0.0005)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=25, gamma=0.1)
        used = []
        for epoch in range(1, 51):
            used.append(optimizer.param_groups[0]['lr'])
            optimizer.zero_grad(); (parameter * 0).backward(); optimizer.step(); scheduler.step()
        self.assertEqual(used[:25], [0.001] * 25)
        self.assertTrue(all(abs(v - 0.0001) < 1e-15 for v in used[25:]))

    def test_earliest_tie_and_prefix_selector(self):
        scores = [0.7, 0.8, 0.8, 0.79]
        self.assertEqual(max(range(len(scores)), key=lambda i: scores[i]), 1)

    def test_loss_and_gradients_unmodified(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        x = torch.randn(12, 3, 64); y = torch.arange(12) % 6; domain = torch.arange(12) % 2
        anchors = torch.arange(6); partners = torch.arange(6, 12)
        for method in ['erm', 'sdmix']:
            model = ActivityCNN()
            self.assertEqual(sum(p.numel() for p in model.parameters()), 26118)
            model.eval()
            with torch.no_grad():
                radii = class_radii(model.features(x), y, domain, domains=2, classes=6)
            model.train()
            loss, _ = mixed_loss(model, x, y, domain, partners, anchors=anchors, lam=.4,
                                 radii=radii, method=method, gamma=1., top_k=2)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_guard_denies_target_and_opposite_source(self):
        probe = """import sys
from pathlib import Path
sys.path.insert(0, 'experiments/g3_replay_v2')
from replay import training_guard
training_guard('uci_har_to_pamap2')
for name in ['data/processed/final/pamap2.npz', 'data/raw/pamap2/no-file', 'experiments/g3_replay_v2/source_inputs/pamap2_to_uci_har/source.npz', 'experiments/g3_replay_v2/target_inputs/pamap2.npz']:
 try:
  open(name,'rb')
 except PermissionError:
  continue
 raise AssertionError(name)
print('guard passed')
"""
        result = subprocess.run([sys.executable, '-B', '-c', probe], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_checkpoint_safe_load(self):
        torch.manual_seed(7)
        model = ActivityCNN()
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        buffer = io.BytesIO()
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'rng': torch.get_rng_state(), 'python_state': (3, (1, 2), None)}, buffer)
        buffer.seek(0)
        saved = torch.load(buffer, weights_only=True)
        self.assertTrue(torch.equal(saved['rng'], torch.get_rng_state()))


if __name__ == '__main__':
    unittest.main(verbosity=2)
