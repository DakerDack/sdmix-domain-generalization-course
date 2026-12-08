import hashlib
import json
import math
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from src.performance_v3.protocol import CONFIG, CONFIG_SHA, PREREGISTRATION_COMMIT, deny_holdout, read_config
from src.performance_v3.summarize import select_candidate


class SealedEvidenceTests(unittest.TestCase):
    def test_preregistration_precedes_code_and_complete_real_matrix_matches_frozen_science(self):
        cfg=read_config();root=Path('artifacts/performance_v3/dev')
        original=subprocess.check_output(['git','show',PREREGISTRATION_COMMIT+':'+CONFIG.as_posix()])
        self.assertEqual(hashlib.sha256(original).hexdigest(),CONFIG_SHA)
        doc=Path('docs/performance_v3/preregistration.md')
        self.assertEqual(doc.read_bytes(),subprocess.check_output(['git','show',PREREGISTRATION_COMMIT+':'+doc.as_posix()]))
        self.assertEqual(subprocess.check_output(['git','ls-tree','-r',PREREGISTRATION_COMMIT,'--','src/performance_v3']).strip(),b'')
        summary=json.loads((root/'summary_v1/summary.json').read_text())
        subprocess.run(['git','merge-base','--is-ancestor',PREREGISTRATION_COMMIT,summary['scientific_commit']],check=True)
        paths=list((root/'formal_v1').glob('*/*/*/result.json'));self.assertEqual(len(paths),72)
        rows={}
        for p in paths:
            r=json.loads(p.read_text());key=(r['mode'],r['candidate']['id'],r['seed']);rows[key]=r
            self.assertEqual(r['config'],cfg);self.assertFalse(r['smoke']);self.assertEqual(r['status'],'PASS')
            self.assertFalse(r['independent_holdout_accessed']);self.assertEqual(r['holdout_status'],'HOLDOUT_NOT_OPENED')
            self.assertFalse(r['provenance']['working_tree_dirty'])
            self.assertEqual(r['provenance']['commit'],summary['scientific_commit'])
            self.assertEqual(r['provenance']['preregistration_commit'],PREREGISTRATION_COMMIT)
            self.assertEqual(len(r['history']),20)
            windows=sum(r['source_partitions'][d]['source_train']['windows'] for d in r['training_datasets'])
            self.assertEqual(r['optimizer_steps'],20*math.ceil(windows/128))
            self.assertEqual(r['resource']['parameters'],27253 if r['candidate']['model']=='hybrid' else 26053)
            for item in r['provenance']['code_and_configs']:
                self.assertEqual(hashlib.sha256(Path(item['path']).read_bytes()).hexdigest(),item['sha256'],item['path'])
            for d in cfg['datasets']:
                expected=json.loads((root/'p0/source_manifest.json').read_text())[d]['partitions']
                self.assertEqual(r['source_partitions'][d],expected)
            scores=[v['selection_macro_f1'] for v in r['history']]
            self.assertEqual(r['best']['epoch'],scores.index(max(scores))+1)
        self.assertEqual(select_candidate(rows,cfg),summary['selection'])
        self.assertEqual(summary['gate'],'P2_REVIEW_PENDING')
        if summary['selection']['selected'] is None:
            self.assertFalse(Path('configs/performance_v3/final.candidate.json').exists())
            self.assertFalse(Path('docs/performance_v3/holdout_protocol.md').exists())
        manifest={}
        for line in (root/'evidence.sha256').read_text().splitlines():
            sha,name=line.split('  ',1);manifest[name]=sha
            self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),sha,name)
        self.assertEqual(set(manifest),{p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p.name!='evidence.sha256'})
        for item in summary['evidence']:
            rel=Path(item['path']).relative_to('.tools/v3/runs/formal-v1')
            raw=(root/'formal_v1'/rel).read_bytes()
            self.assertIn(item['sha256'],[hashlib.sha256(v).hexdigest() for v in (raw,raw.replace(b'\n',b'\r\n'))])
        smokes=list((root/'smoke_v1').glob('*/*/result.json'));self.assertEqual(len(smokes),8)
        for p in smokes:
            r=json.loads(p.read_text());self.assertTrue(r['smoke']);self.assertEqual(len(r['history']),1)

    def test_pending_failed_p2_cannot_read_target_even_with_an_unlock_argument(self):
        with patch('numpy.load') as arrays,patch('torch.load') as weights:
            with self.assertRaisesRegex(PermissionError,'P2_REVIEW_PENDING'):
                deny_holdout('NEVER_OPEN_TARGET',unlock_holdout='G3_5_APPROVED')
            arrays.assert_not_called();weights.assert_not_called()


if __name__=='__main__':unittest.main()
