import unittest
import json
import hashlib
import tempfile
from pathlib import Path
import numpy as np
from src.performance_recovery.diagnostic_v1.protocol import config
from src.performance_recovery.diagnostic_v1.data import select, partitions, joint_windows
from src.performance_recovery.diagnostic_v1.probes import features
from src.performance_recovery.diagnostic_v1.train import normalizer
from src.performance_recovery.diagnostic_v1.summarize import summarize, load_probes


class DiagnosticTests(unittest.TestCase):
    def assert_portable_summary(self,actual,expected):
        if isinstance(expected,dict):
            self.assertEqual(set(actual),set(expected))
            for k in expected:self.assert_portable_summary(actual[k],expected[k])
        elif isinstance(expected,list):
            self.assertEqual(len(actual),len(expected))
            for a,b in zip(actual,expected):self.assert_portable_summary(a,b)
        elif isinstance(expected,float):
            self.assertAlmostEqual(actual,expected,delta=1e-12)
        else:self.assertEqual(actual,expected)

    def test_summary_float_tolerance_keeps_gate_and_material_error_strict(self):
        self.assert_portable_summary({'score':.3+1e-16,'allowed':False},{'score':.3,'allowed':False})
        with self.assertRaises(AssertionError):self.assert_portable_summary({'score':.3+1e-8},{'score':.3})
        with self.assertRaises(AssertionError):self.assert_portable_summary({'allowed':True},{'allowed':False})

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

    def test_actual_diagnostic_pairing_budget_selection_and_manifest(self):
        root=Path('artifacts/performance_recovery/diagnostic_v1');norms={};budgets={};rows={}
        for line in (root/'evidence.sha256').read_text().splitlines():
            expected,name=line.split('  ',1);p=root/name
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),expected)
            self.assertLess(p.stat().st_size,1024*1024)
        files=list((root/'formal').rglob('result.json'));self.assertEqual(len(files),48)
        for p in files:
            r=json.loads(p.read_text());h=json.loads((p.parent/'history.json').read_text());self.assertEqual(len(h),20)
            self.assertEqual(r['best']['epoch'],max(h,key=lambda x:x['selection'])['epoch'])
            f=r['fold']['fold'];norm=json.dumps(r['normalization'],sort_keys=True)
            self.assertEqual(norms.setdefault(f,norm),norm)
            for k,v in r['rows'].items():self.assertEqual(rows.setdefault((f,k),v),v)
            self.assertEqual(budgets.setdefault(f,r['resource']['total_updates']),r['resource']['total_updates'])
            self.assertFalse(set(r['normalization']['people'])&set(r['fold']['outer']+r['fold']['validation']))

    def test_summary_and_inner_only_candidate_refusal_recompute(self):
        root=Path('artifacts/performance_recovery/diagnostic_v1')
        with tempfile.TemporaryDirectory() as directory:
            fresh=summarize(root/'formal',root/'probes.json',Path(directory)/'summary.json')
        old=json.loads((root/'summary.json').read_text())
        # OS directory traversal/reduction order can change the last float bit.
        # File SHA, metadata, counts and all gate booleans remain exact checks.
        self.assert_portable_summary(fresh,old)
        self.assertFalse(fresh['D3_allowed']);self.assertEqual(fresh['D3_candidate_runs'],0)
        probes=load_probes(root/'probes.json')
        self.assertEqual(len(probes['PAM'])+len(probes['UCI']),72)
        self.assertTrue(all(r['convergence']=='PASS' for r in probes['PAM']+probes['UCI']))
        for source,target in [('chest','wrist'),('wrist','chest')]:
            selected=[r for r in probes['PAM'] if r['features']=='joint' and r['source']==source]
            binary=[v for r in selected if r['binary_diagnostic'] for v in r['partitions']['validation'][target]['by_subject'].values()]
            ba=float(np.mean([v['balanced_accuracy'] for v in binary]))
            self.assertEqual(ba,probes['D3_inner_gate'][source+'_'+target]['binary_BA'])
            self.assertLess(ba,.65)


if __name__=='__main__':unittest.main()
