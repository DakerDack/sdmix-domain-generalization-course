import unittest
import numpy as np
from src.performance_recovery.positions import sampler_weights, partition_positions, position_config


class PositionTests(unittest.TestCase):
    def test_balanced_mass_uses_real_position_then_subject(self):
        subject=np.array(['pam:101']*2+['pam:102']*6+['uci:1']*20)
        position=np.array(['wrist']*8+['waist']*20)
        w=sampler_weights(subject,position,True).numpy()
        self.assertAlmostEqual(w[:2].sum(),.25)
        self.assertAlmostEqual(w[2:8].sum(),.25)
        self.assertAlmostEqual(w[8:].sum(),.5)
        empirical=sampler_weights(subject,position,False).numpy()
        self.assertAlmostEqual(empirical[0],1/28)

    def test_outer_person_other_sensors_never_used(self):
        users=np.repeat(['pam:101','pam:102','pam:103'],3)
        pos=np.tile(['wrist','chest','ankle'],3)
        d={'subject':users,'position':pos}
        train,valid,outer=partition_positions(d,['pam:101'],['pam:102'],['pam:103'],['wrist','ankle'],'chest')
        np.testing.assert_array_equal(train,[0,2])
        np.testing.assert_array_equal(valid,[3,5])
        np.testing.assert_array_equal(outer,[7])
        with self.assertRaises(ValueError):partition_positions(d,['pam:103'],['pam:102'],['pam:103'],['wrist'],'chest')
        with self.assertRaises(ValueError):partition_positions(d,['pam:101'],['pam:102'],['pam:103'],['chest'],'chest')

    def test_frozen_budget_and_no_extra_model(self):
        p=position_config()
        self.assertEqual(p['budget']['full_runs'],3*4*4*3)
        self.assertEqual(p['budget']['smoke_runs'],4)
        self.assertEqual(len(p['strategies']),2)


if __name__=='__main__':unittest.main()
