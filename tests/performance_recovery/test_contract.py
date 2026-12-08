import unittest
from pathlib import Path
import tempfile
import os
import io
import numpy as np
from unittest.mock import patch
from src.performance_recovery.common import config, deny_holdout
from src.performance_recovery.data import folds, load
from src.performance_recovery.grouped import split_indices
from src.performance_recovery.numeric import canonical


class ContractTests(unittest.TestCase):
    def test_acquisition_creates_root_and_rejects_incomplete_archive(self):
        from src.performance_recovery.author_data import main
        previous=Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                with patch('src.performance_recovery.author_data.snapshot'),patch('src.performance_recovery.author_data.urlopen',return_value=io.BytesIO(b'incomplete')):
                    with self.assertRaisesRegex(ValueError,'DSADS archive mismatch'):main()
                self.assertEqual(Path('.tools/recovery/dsads_256.zip.partial').read_bytes(),b'incomplete')
                self.assertFalse(Path('.tools/recovery/dsads_256.zip').exists())
            finally:os.chdir(previous)

    def test_canonical_layout_and_reduction_are_identical(self):
        x=np.random.default_rng(7).normal(size=(12,64,3)).astype(np.float32).transpose(0,2,1)
        self.assertFalse(x.flags.c_contiguous)
        a=canonical(x);b=canonical(np.ascontiguousarray(x))
        self.assertTrue(a.flags.c_contiguous)
        np.testing.assert_array_equal(a.mean(2),b.mean(2))

    def test_fixed_budget_and_fold_subject_isolation(self):
        p=config()
        self.assertEqual(p['A']['full_runs'],4*3*3)
        self.assertEqual(p['B']['full_runs'],(3+4)*7*3)
        for name,n in [('uci_har',30),('pamap2',8)]:
            fs=folds(name);outer=[]
            self.assertEqual(fs,p['data']['folds'][name])
            for f in fs:
                a,b,c=(set(f[k]) for k in ('train','validation','outer'))
                self.assertFalse(a&b or a&c or b&c)
                self.assertEqual(len(a|b|c),n)
                outer.extend(f['outer'])
            self.assertEqual(len(outer),len(set(outer)))
            self.assertEqual(len(outer),n)

    def test_holdout_rejected_before_io_even_with_approval_argument(self):
        with patch('pathlib.Path.open',side_effect=AssertionError('Unexpected I/O')):
            with self.assertRaises(PermissionError):deny_holdout('USC-HAD',approved=True)
            with self.assertRaises(PermissionError):load('usc_had')

    def test_shared_trial_all_positions_stays_with_subject(self):
        users=np.repeat(np.arange(1,7),18)
        y=np.tile(np.repeat(np.arange(6),3),6)
        pos=np.tile(['wrist','chest','ankle'],36)
        data={'subject':users,'y':y,'position':pos}
        fold={'train':[1,2],'validation':[3,4],'outer':[5,6]}
        indices=split_indices(data,fold,['wrist','chest'])
        for idx,key in zip(indices,('train','validation','outer')):
            self.assertEqual(set(users[idx]),set(fold[key]))
        with self.assertRaises(ValueError):split_indices(data,{**fold,'outer':[2,6]},['wrist'])
        with self.assertRaises(ValueError):split_indices({**data,'y':np.zeros_like(y)},fold,['wrist'])


if __name__=='__main__':unittest.main()
