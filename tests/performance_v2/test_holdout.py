import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.data.acquire import digest
from src.models.cnn import ActivityCNN
from src.performance_v2.data import config
from src.performance_v2.holdout import authorize, evaluate


class HoldoutTests(unittest.TestCase):
    def test_future_once_batch_and_failed_ledger_on_generated_synthetic_vectors(self):
        # This is generated Gaussian data and random model weights in a temporary
        # directory. No USC file, observation or actual approval is accessed.
        cfg = config(); release, approval = self.approved_fixture()
        ids = ['b0_erm', 'b0_mixup', 'b0_sdmix', 'b0_sdmix_ab', 'r2_sdmix']
        release.update(development_config=cfg, evaluation_candidates=ids, selected_candidate='r2_sdmix',
                       code=[digest(Path('src/performance_v2/physics.py'))], models=[])
        with TemporaryDirectory() as tmp:
            root = Path(tmp); model_root = root / 'models'; model_root.mkdir()
            for cid in ids:
                candidate = next(c for c in cfg['candidates'] if c['id'] == cid)
                for seed in cfg['seeds']:
                    path = model_root / f'{cid}_{seed}.pt'
                    torch.manual_seed(seed)
                    torch.save({'model': ActivityCNN(classes=5).state_dict(), 'config': cfg, 'mode': 'pooled',
                                'seed': seed, 'candidate': candidate,
                                'normalization': {'mean': [0., 0., 0.], 'scale': [1., 1., 1.]}}, path)
                    release['models'].append({'candidate': cid, 'seed': seed, 'path': path.name, 'sha256': digest(path)['sha256']})
            bundle = root / 'synthetic.npz'
            x = np.random.default_rng(7).normal(size=(70, 3, 64)).astype(np.float32)
            y = np.tile(np.arange(5, dtype=np.int64), 14)
            users = np.repeat([f'usc_had:{u}' for u in range(1, 15)], 5)
            np.savez(bundle, X=x, y=y, subject_id=users, dataset_id=np.array('usc_had'))
            custody = {'complete_trial_inventory_verified': True, 'mapping_and_exclusions_verified': True,
                       'normalizer_fitted_on_target': False, 'bundle_sha256': digest(bundle)['sha256'],
                       'windows': 70, 'subjects': sorted(set(users.tolist()))}
            release_path = root / 'release.json'; release_path.write_text(json.dumps(release))
            custody_path = root / 'custody.json'; custody_path.write_text(json.dumps(custody))
            approval.update(protocol_sha256=digest(release_path)['sha256'], custody_sha256=digest(custody_path)['sha256'])
            approval_path = root / 'approval.json'; approval_path.write_text(json.dumps(approval))
            args = [release_path, approval_path, custody_path, bundle, model_root]
            report = evaluate(*args, root / 'once', 'G3_5_USC_HAD_ONCE')
            self.assertEqual(len(report['results']), 15)
            self.assertEqual(report['comparison']['subjects'], 14)
            self.assertTrue((root / 'once/predictions.npz').exists())
            with self.assertRaises(FileExistsError):
                evaluate(*args, root / 'once', 'G3_5_USC_HAD_ONCE')
            # Invalid generated bundle consumes a FAILED ledger, never overwrites it.
            np.savez(bundle, X=x, y=np.zeros_like(y), subject_id=users, dataset_id=np.array('usc_had'))
            custody['bundle_sha256'] = digest(bundle)['sha256']; custody_path.write_text(json.dumps(custody))
            approval['custody_sha256'] = digest(custody_path)['sha256']; approval_path.write_text(json.dumps(approval))
            with self.assertRaises(ValueError):
                evaluate(*args, root / 'failed', 'G3_5_USC_HAD_ONCE')
            self.assertTrue((root / 'failed/failure.json').exists())

    def approved_fixture(self):
        release = {'status': 'FROZEN_APPROVED', 'gate': 'G3_5_APPROVED', 'target_license': 'ACCEPTED',
                   'development_qualified': True, 'holdout_dataset': 'usc_had'}
        approval = {'decision': 'APPROVED', 'approved_by': 'SYNTHETIC_TEST_OWNER',
                    'protocol_sha256': 'synthetic-protocol', 'custody_sha256': 'synthetic-custody',
                    'license_evidence': 'SYNTHETIC_TEST_ONLY', 'semantic_review': 'ACCEPTED'}
        return release, approval

    def test_pending_license_failed_development_or_no_flag_cannot_open_holdout(self):
        release, approval = self.approved_fixture()
        authorize(release, approval, 'G3_5_USC_HAD_ONCE', 'synthetic-protocol', 'synthetic-custody')
        for key, value in [('status', 'FROZEN_FOR_REVIEW'), ('gate', 'P2_REVIEW_PENDING'),
                           ('target_license', 'UNKNOWN'), ('development_qualified', False),
                           ('holdout_dataset', 'some_other_target')]:
            with self.subTest(key=key), self.assertRaises(PermissionError):
                bad = copy.deepcopy(release); bad[key] = value
                authorize(bad, approval, 'G3_5_USC_HAD_ONCE', 'synthetic-protocol', 'synthetic-custody')
        for key, value in [('decision', 'PENDING'), ('protocol_sha256', 'wrong'),
                           ('custody_sha256', 'wrong'), ('license_evidence', ''), ('semantic_review', 'PENDING')]:
            with self.subTest(key=key), self.assertRaises(PermissionError):
                bad = copy.deepcopy(approval); bad[key] = value
                authorize(release, bad, 'G3_5_USC_HAD_ONCE', 'synthetic-protocol', 'synthetic-custody')
        with self.assertRaises(PermissionError):
            authorize(release, approval, '', 'synthetic-protocol', 'synthetic-custody')

    def test_current_pending_release_refuses_before_approval_checkpoint_or_target_io(self):
        release, _ = self.approved_fixture(); release['gate'] = 'P2_REVIEW_PENDING'
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'release.json'; path.write_text(json.dumps(release))
            with patch('src.performance_v2.holdout.np.load') as loader, patch('src.performance_v2.holdout.torch.load') as weights:
                with self.assertRaises(PermissionError):
                    evaluate(path, Path('absent-approval'), Path('absent-custody'), Path('absent-target'),
                             Path('absent-models'), Path(tmp) / 'result', 'G3_5_USC_HAD_ONCE')
                loader.assert_not_called(); weights.assert_not_called()
                self.assertFalse((Path(tmp) / 'result').exists())


if __name__ == '__main__':
    unittest.main()
