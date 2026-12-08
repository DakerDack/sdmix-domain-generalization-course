# Evidence tests draft; add after S2 finishes, no training-code edits.
import unittest,json,hashlib,subprocess
from pathlib import Path

class PublishedEvidenceTests(unittest.TestCase):
 def test_s2_complete_budget_and_earliest_source_checkpoint(self):
  root=Path('artifacts/performance_recovery/S2_formal_v1')
  files=list(root.rglob('result.json'));self.assertEqual(len(files),144)
  budgets={}
  for p in files:
   r=json.loads(p.read_text());history=json.loads((p.parent/'history.json').read_text())
   self.assertFalse(r['smoke']);self.assertEqual(len(history),20)
   self.assertEqual(r['resource']['parameters'],26118)
   self.assertNotIn(r['target_position'],r['normalization']['fit_positions'])
   self.assertFalse(set(r['normalization']['fit_subjects'])&{'pamap2:'+str(u) for u in r['fold']['outer']+r['fold']['validation']})
   budget=(r['budget']['steps_per_epoch'],r['budget']['draws_per_epoch'])
   self.assertEqual(budgets.setdefault(r['fold']['fold'],budget),budget)
   for selection,best in r['best'].items():
    self.assertEqual(best['epoch'],max(history,key=lambda h:h['selection_values'][selection])['epoch'])

 def test_all_indexed_files_are_real_small_text_and_exact(self):
  root=Path('artifacts/performance_recovery'); manifest=root/'evidence.sha256'
  for line in manifest.read_text().splitlines():
   digest,name=line.split('  ',1);p=root/name
   self.assertTrue(p.is_file(),name)
   self.assertLess(p.stat().st_size,1024*1024)
   self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),digest,name)
   self.assertIn(p.suffix,('.json','.txt','.md','.csv'))

 def test_s1_matrix_config_checkpoint_selection_and_s2_prereg_order(self):
  root=Path('artifacts/performance_recovery')
  b=list((root/'B_formal_v1').rglob('evaluation.json')); self.assertEqual(len(b),147)
  for p in b:
   r=json.loads(p.read_text());history=json.loads((p.parent/'history.json').read_text())
   self.assertEqual(len(history),20)
   self.assertEqual(r['best_epoch'],max(history,key=lambda h:h['source_validation']['macro_f1'])['epoch'])
   self.assertEqual(set(r['normalization']['fit_subjects']),{r['dataset']+':'+str(u) for u in r['fold']['train']})
  a=[json.loads(p.read_text()) for env in range(4) for p in (root/'A_formal_v1'/('env'+str(env))).rglob('result.json')]
  self.assertEqual(sum(not r['smoke'] for r in a),36)
  self.assertEqual(sum(r['smoke'] for r in a),3)
  for r in a:
   self.assertEqual(r['updates'],3 if r['smoke'] else 8551)
   self.assertEqual(r['best'],max(r['history'],key=lambda h:h['valid']))
  for pre,scientific in [('24e82817d2f3039da0dcd36c8d1479fdb995d235','3c0e48e6ba53de2b4b314a27a60d14e31eef746c'),('68070a2275a574f793550b1da02bfd20494cc3f3','151fbee583d2b03204c910779ffcaf4238032797')]:
   self.assertEqual(subprocess.run(['git','merge-base','--is-ancestor',pre,scientific],capture_output=True).returncode,0)
