"""G2 approval is separate from configuration freeze; no real target files."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.training.predict import evaluate_checkpoint


RELEASE = Path('configs/experiments/stage_b_final.v1.json')
BEFORE_FIX = Path('artifacts/pilot/g2_review_fix/release_before_fix.json')


class EvaluationGateTests(unittest.TestCase):
    def setUp(self):
        self.release = json.loads(RELEASE.read_text(encoding='utf-8'))

    def test_pending_missing_or_unknown_approval_denied_before_any_data_read(self):
        for state in ('G2_REVIEW_PENDING', 'G2_REJECTED', 'APPROVED', '', None, False):
            with self.subTest(gate=state):
                release = copy.deepcopy(self.release)
                release['gate'] = state
                with patch('src.training.predict.torch.load') as checkpoint, patch('src.training.predict.np.load') as target:
                    with self.assertRaisesRegex(PermissionError, 'G2_APPROVED'):
                        evaluate_checkpoint(Path('must-not-read.pt'), Path('must-not-read.npz'), release)
                    checkpoint.assert_not_called()
                    target.assert_not_called()
        self.release.pop('gate')
        with patch('src.training.predict.torch.load') as checkpoint, patch('src.training.predict.np.load') as target:
            with self.assertRaises(PermissionError):
                evaluate_checkpoint(Path('must-not-read.pt'), Path('must-not-read.npz'), self.release)
            checkpoint.assert_not_called()
            target.assert_not_called()

    def test_approved_state_passes_gate_and_reaches_checkpoint_checks(self):
        # Test-only in-memory state; the repository release is never approved here.
        self.release['gate'] = 'G2_APPROVED'
        with patch('src.training.predict.torch.load', side_effect=RuntimeError('checkpoint checks reached')) as checkpoint:
            with patch('src.training.predict.np.load') as target:
                with self.assertRaisesRegex(RuntimeError, 'checkpoint checks reached'):
                    evaluate_checkpoint(Path('synthetic.pt'), Path('synthetic.npz'), self.release)
                checkpoint.assert_called_once()
                target.assert_not_called()

    def test_approval_does_not_replace_configuration_freeze(self):
        for status in ('DRAFT', None):
            with self.subTest(status=status):
                self.release.update(gate='G2_APPROVED', status=status)
                with patch('src.training.predict.torch.load') as checkpoint, patch('src.training.predict.np.load') as target:
                    with self.assertRaises(ValueError):
                        evaluate_checkpoint(Path('must-not-read.pt'), Path('must-not-read.npz'), self.release)
                    checkpoint.assert_not_called()
                    target.assert_not_called()

    def test_approval_does_not_bypass_source_only_selection_contract(self):
        self.release['gate'] = 'G2_APPROVED'
        self.release['training_config']['selection_split'] = 'target_test'
        with patch('src.training.predict.torch.load') as checkpoint, patch('src.training.predict.np.load') as target:
            with self.assertRaises(ValueError):
                evaluate_checkpoint(Path('must-not-read.pt'), Path('must-not-read.npz'), self.release)
            checkpoint.assert_not_called()
            target.assert_not_called()

    def test_approved_state_still_checks_frozen_code_before_target_access(self):
        self.release['gate'] = 'G2_APPROVED'
        self.release['code'][0]['sha256'] = '0' * 64
        checkpoint = {'config': self.release['training_config'], 'seed': 7,
                      'direction': 'uci_har_to_pamap2'}
        with patch('src.training.predict.torch.load', return_value=checkpoint):
            with patch('src.training.predict.np.load') as target:
                with self.assertRaisesRegex(ValueError, 'Implementation differs'):
                    evaluate_checkpoint(Path('synthetic.pt'), Path('must-not-read.npz'), self.release)
                target.assert_not_called()

    def test_cli_rejects_current_pending_release_without_creating_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'forbidden-result.json'
            run = subprocess.run([sys.executable, '-m', 'src.training.predict',
                                  '--checkpoint', str(Path(tmp) / 'missing.pt'),
                                  '--target-bundle', str(Path(tmp) / 'missing.npz'),
                                  '--freeze', str(RELEASE), '--output', str(output)],
                                 capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn('G2_APPROVED', run.stderr)
            self.assertNotIn('FileNotFoundError', run.stderr)
            self.assertFalse(output.exists())

    def test_review_fix_changes_only_predict_code_binding_and_keeps_pending(self):
        original = BEFORE_FIX.read_bytes()
        self.assertEqual(hashlib.sha256(original).hexdigest(),
                         '22806c6bdfdb85c34eb97bcae3786b0cbe0a04a5b3814c495432ea0f127b23c5')
        expected = json.loads(original)
        for entry in expected['code']:
            if entry['path'] == 'src/training/predict.py':
                entry['sha256'] = hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest()
        self.assertEqual(self.release, expected)
        self.assertEqual(self.release['status'], 'FROZEN')
        self.assertEqual(self.release['gate'], 'G2_REVIEW_PENDING')


if __name__ == '__main__':
    unittest.main()
