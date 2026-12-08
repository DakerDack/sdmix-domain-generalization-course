import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.preprocess import META, TRAIN, VALID, Windows
from src.performance_v3.protocol import read_config, validate_request, deny_holdout
from src.performance_v3.train import prepare, train_one, view
from src.performance_v3.model import build_model
from src.training.run import predict


def fixture(dataset):
    rng = np.random.default_rng(1 if dataset=='uci_har' else 2)
    x = rng.normal(size=(20, 3, 64)).astype(np.float32); x[:, 0] += 9.
    users = np.repeat([f'{dataset}:{i}' for i in range(1, 5)], 5)
    m = pd.DataFrame({'subject_id': users, 'domain_id': users, 'dataset_id': dataset,
                      'record_id': 'unknown', 'split': [TRAIN]*10+[VALID]*10,
                      'source_partition': 'SYNTHETIC', 'source_file': users,
                      'raw_start': np.arange(20), 'raw_stop': np.arange(20)+1,
                      'filter_start': np.arange(20), 'filter_stop': np.arange(20)+1})
    return Windows(x, np.tile(np.arange(5, dtype=np.int64), 4), m[META])


class ProtocolTrainingTests(unittest.TestCase):
    def test_group_overlap_and_foreign_data_rejected_and_holdout_no_io(self):
        cfg=read_config(); c=cfg['candidates'][0]
        with patch('numpy.load') as loader, patch('torch.load') as weights:
            with self.assertRaises(PermissionError):deny_holdout('DO_NOT_READ',unlock=True)
            loader.assert_not_called();weights.assert_not_called()
        with TemporaryDirectory() as tmp:
            data={d:fixture(d) for d in cfg['datasets']}
            data['uci_har'].metadata.loc[10,['subject_id','domain_id']]='uci_har:1'
            with self.assertRaisesRegex(ValueError,'subject'):
                train_one('pooled',c,7,cfg,Path(tmp)/'overlap',data,smoke=True)
            with self.assertRaises(PermissionError):
                train_one('pooled',c,7,cfg,Path(tmp)/'foreign',{'usc_had':fixture('usc_had')},smoke=True)

    def test_eval_and_clean_train_views_match_and_evaluation_never_random_rotates(self):
        cfg=read_config();w=fixture('uci_har').take(np.arange(10))
        c=next(c for c in cfg['candidates'] if c['augment'])
        x,n=prepare(w,c,cfg);model=build_model(c,cfg);model.eval()
        with patch('src.performance_v3.train.limited_rotation') as rotate:
            np.testing.assert_array_equal(view(model,w,c,n,cfg),predict(model,x,cfg['batch_size']))
            rotate.assert_not_called()

    def test_whitelist_frozen_budget_seed_holdout_and_smoke_rejected_before_io(self):
        cfg=read_config(); c=cfg['candidates'][0]
        for key, value in [('epochs', 21), ('seeds', [8]), ('datasets', ['usc_had']),
                           ('holdout_status', 'OPENED'), ('model', {**cfg['model'], 'residual_scale': 1.})]:
            bad=copy.deepcopy(cfg); bad[key]=value
            with self.assertRaises((PermissionError, ValueError)):
                validate_request('pooled', c, 7, bad)
        for mode, cand, seed in [('usc_had', c, 7), ('pooled', {**c,'augment':True}, 7), ('pooled',c,9)]:
            with self.assertRaises((PermissionError, ValueError)):
                validate_request(mode, cand, seed, cfg)
        with patch('src.performance_v3.train.load_development') as loader:
            with TemporaryDirectory() as tmp:
                with self.assertRaises((PermissionError, ValueError)):
                    train_one('usc_had', c, 7, cfg, Path(tmp)/'never', None)
                loader.assert_not_called()
                self.assertFalse((Path(tmp)/'never').exists())

    def test_prepare_only_fits_train_motion_and_keeps_posture_and_gate_physical(self):
        cfg=read_config(); w=fixture('uci_har'); train=w.take(np.arange(10))
        c=next(c for c in cfg['candidates'] if c['id']=='hybrid_erm')
        x,n=prepare(train,c,cfg)
        self.assertEqual(x.shape,(10,10,64))
        self.assertEqual(n['fit_subjects'],['uci_har:1','uci_har:2'])
        self.assertEqual(n['mean'][3:],[0.]*7)
        self.assertEqual(n['scale'][3:],[1.]*7)
        bad=copy.deepcopy(w); bad.X[10:]*=1e5
        _,again=prepare(bad.take(np.arange(10)),c,cfg)
        self.assertEqual(n,again)
        with self.assertRaises(PermissionError):
            prepare(w,c,cfg)

    def test_all_eight_synthetic_smokes_same_five_class_budget_and_no_validation_mutation(self):
        cfg=read_config(); data={d:fixture(d) for d in cfg['datasets']}
        original={d:w.X.copy() for d,w in data.items()}
        with TemporaryDirectory() as tmp:
            for c in cfg['candidates']:
                with self.subTest(candidate=c['id']):
                    out=Path(tmp)/c['id']
                    r=train_one('pooled',c,7,cfg,out,data,smoke=True)
                    self.assertEqual(r['optimizer_steps'],1)
                    self.assertEqual(len(r['history']),1)
                    self.assertEqual(r['holdout_status'],'HOLDOUT_NOT_OPENED')
                    for d in cfg['datasets']:
                        self.assertEqual(r['validation'][d]['clean']['windows'],10)
                        self.assertEqual(len(r['validation'][d]['clean']['classes']),5)
                        np.testing.assert_array_equal(original[d],data[d].X)
                    if c['model']=='hybrid':
                        self.assertEqual(set(r['validation']['uci_har']['fusion_ablation']),{'no_posture','no_motion'})
                    with self.assertRaises(FileExistsError):
                        train_one('pooled',c,7,cfg,out,data,smoke=True)


if __name__ == '__main__':
    unittest.main()
