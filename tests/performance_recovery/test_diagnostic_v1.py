import unittest
import numpy as np
from src.performance_recovery.diagnostic_v1.protocol import config
from src.performance_recovery.diagnostic_v1.data import select, partitions, joint_windows
from src.performance_recovery.diagnostic_v1.probes import features
from src.performance_recovery.diagnostic_v1.train import normalizer


class DiagnosticTests(unittest.TestCase):
    def test_feature_controls_distinguish_orientation_from_motion(self):
        x=np.zeros((2,3,64));x[0,0]=9.80665;x[1,1]=9.80665
        self.assertFalse(np.array_equal(features(x,'dc')[0],features(x,'dc')[1]))
        np.testing.assert_array_equal(features(x,'dynamic'),0)
        np.testing.assert_allclose(features(x,'magnitude_control')[0],features(x,'magnitude_control')[1])
        self.assertEqual(features(x,'joint').shape,(2,9))

    def test_support_selection_does_not_leak_or_overlap(self):
        data={'subject':np.repeat([1,2,3],48),'y':np.tile(np.repeat(range(6),8),3),
              'start':np.tile(np.arange(48)*128,3),'stop':np.tile(np.arange(48)*128+256,3)}
        fold={'train':[1],'validation':[2],'outer':[3]};parts=partitions(data,fold)
        self.assertEqual(len(parts['train']),24)
        for name,ids in parts.items():self.assertEqual(set(data['subject'][ids]),set(fold[name]))
        with self.assertRaises(ValueError):partitions(data,{**fold,'outer':[1]})

    def test_all_sensors_have_exact_time_support_despite_joint_nan(self):
        table=np.zeros((1100,11));table[:,0]=np.arange(1100)/100;table[:,1]=2
        table[:,2:]=np.arange(9)+1;table[530,3]=np.nan
        out=joint_windows(table,101)
        for w in out.values():
            self.assertTrue(np.isfinite(w.X).all())
            self.assertTrue(((w.metadata.raw_stop<=530)|(w.metadata.raw_start>530)).all())
            self.assertTrue(w.metadata.equals(out['chest'].metadata))

    def test_statistics_fit_only_paired_training_rows(self):
        x=np.arange(4*3*64,dtype=np.float32).reshape(4,3,64)
        a={'chest':x.copy(),'wrist':x.copy()+3};m,s=normalizer(a,[0,1])
        a['chest'][2:]=1e9;a['wrist'][2:]=-1e9
        mm,ss=normalizer(a,[0,1]);np.testing.assert_array_equal(m,mm);np.testing.assert_array_equal(s,ss)

    def test_fixed_small_budget_and_conditional_stop(self):
        cfg=config();self.assertEqual(cfg['D1']['full_runs'],48);self.assertEqual(cfg['D2']['PAM_fits']+cfg['D2']['UCI_fits'],72)
        self.assertEqual(cfg['D3']['max_candidates'],1)


if __name__=='__main__':unittest.main()
