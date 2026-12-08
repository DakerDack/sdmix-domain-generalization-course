from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from src.performance_v3.protocol import read_config
from src.performance_v3.summarize import select_candidate, aggregate


def synthetic_rows(cfg):
    rows={}
    for mode in cfg['modes']:
        for c in cfg['candidates']:
            for seed in cfg['seeds']:
                v=.65 if c['id'] in cfg['selection']['eligible'] else .6
                rows[mode,c['id'],seed]={'status':'PASS','candidate':c,'config':cfg,'mode':mode,'seed':seed,
                    'smoke':False,'independent_holdout_accessed':False,'holdout_status':'HOLDOUT_NOT_OPENED',
                    'provenance':{'commit':'SYNTHETIC_ONLY','working_tree_dirty':False},
                    'resource':{'parameters':27253 if c['model']=='hybrid' else 26053,'training_seconds':1.},
                    'validation':{d:{'clean':{'macro_f1':v,'balanced_accuracy':v,'accuracy':v,
                    'classes':{label:{'recall':.5} for label in cfg['labels']}},'stress':{'identity':{'macro_f1':v}},
                    'batch_transform_inference_us_per_window':1.} for d in cfg['datasets']}}
    # Satisfy the actual frozen V2 pooled source floor without inventing baselines.
    for key,row in rows.items():
        if key[0]=='pooled':
            row['validation']['uci_har']['clean']['macro_f1']=.9
            row['validation']['pamap2']['clean']['macro_f1']=.75
    return rows


class SelectionTests(unittest.TestCase):
    def test_all_gates_required_and_ties_use_preregistered_order(self):
        cfg=read_config(); rows=synthetic_rows(cfg)
        self.assertEqual(select_candidate(rows,cfg)['selected'],'hybrid_erm')
        for cid in cfg['selection']['eligible']:
            for seed in cfg['seeds']:
                rows['uci_only',cid,seed]['validation']['pamap2']['clean']['classes']['standing']['recall']=.19
        r=select_candidate(rows,cfg)
        self.assertIsNone(r['selected']); self.assertEqual(r['development_status'],'DEVELOPMENT_FAILED')
        self.assertFalse(r['generate_holdout_candidate'])

    def test_mean_direction_seed_and_pooled_retention_each_block_selection(self):
        cfg=read_config()
        for failure in ('mean','direction','seeds','pooled'):
            rows=synthetic_rows(cfg)
            for cid in cfg['selection']['eligible']:
                for seed in cfg['seeds']:
                    if failure=='mean':
                        for mode,d in [('uci_only','pamap2'),('pam_only','uci_har')]:
                            rows[mode,cid,seed]['validation'][d]['clean']['macro_f1']=.61
                    elif failure=='direction':
                        rows['pam_only',cid,seed]['validation']['uci_har']['clean']['macro_f1']=.57
                    elif failure=='seeds':
                        rows['uci_only',cid,seed]['validation']['pamap2']['clean']['macro_f1']=1. if seed==7 else .57
                    else:
                        rows['pooled',cid,seed]['validation']['uci_har']['clean']['macro_f1']=.8
            with self.subTest(failure=failure):
                self.assertIsNone(select_candidate(rows,cfg)['selected'])
        del rows['uci_only','b0_erm',7]
        with self.assertRaises(ValueError):
            select_candidate(rows,cfg)

    def test_complete_synthetic_aggregation_rejects_dirty_mixed_and_overwrite(self):
        cfg=read_config(); rows=synthetic_rows(cfg)
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/'runs'
            for (mode,cid,seed),row in rows.items():
                p=root/mode/cid/str(seed)/'result.json';p.parent.mkdir(parents=True);p.write_text(json.dumps(row))
            out=Path(tmp)/'summary'; result=aggregate(root,out)
            self.assertEqual(result['selected'],'hybrid_erm')
            s=json.loads((out/'summary.json').read_text())
            self.assertEqual(s['run_count'],72); self.assertEqual(len(s['metrics']),48)
            with self.assertRaises(FileExistsError): aggregate(root,out)
            p=root/'uci_only/b0_erm/7/result.json'; row=json.loads(p.read_text())
            row['provenance']['working_tree_dirty']=True;p.write_text(json.dumps(row))
            with self.assertRaises(ValueError): aggregate(root,Path(tmp)/'dirty')
            row['provenance'].update(working_tree_dirty=False,commit='OTHER_SYNTHETIC');p.write_text(json.dumps(row))
            with self.assertRaises(ValueError): aggregate(root,Path(tmp)/'mixed')


if __name__=='__main__':unittest.main()
