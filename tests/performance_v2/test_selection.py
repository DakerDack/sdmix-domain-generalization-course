import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.performance_v2.data import config
from src.performance_v2.summarize import aggregate, select_candidate


def rows_for(cfg):
    rows = {}
    for mode in cfg['modes']:
        for candidate in cfg['candidates']:
            for seed in cfg['seeds']:
                rows[mode, candidate['id'], seed] = {
                    'validation': {d: {'clean': {'macro_f1': .7, 'classes': {
                        c: {'recall': .7} for c in cfg['labels']}}} for d in cfg['datasets']}}
    return rows


class SelectionTests(unittest.TestCase):
    def test_aggregate_requires_clean_complete_same_commit_evidence_and_preserves_output(self):
        cfg = config(); rows = rows_for(cfg)
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'runs'; output = Path(tmp) / 'summary'
            for (mode, candidate_id, seed), row in rows.items():
                candidate = next(c for c in cfg['candidates'] if c['id'] == candidate_id)
                row.update(status='PASS', independent_holdout_accessed=False, config=cfg,
                           candidate=candidate, mode=mode, seed=seed,
                           provenance={'working_tree_dirty': False, 'commit': 'SYNTHETIC_TEST_ONLY'},
                           resource={'training_seconds': 1., 'parameters': 26053})
                for v in row['validation'].values():
                    v['clean'].update(balanced_accuracy=.7, accuracy=.7)
                    v.update(stress={'identity': {'macro_f1': .7}}, batch_transform_inference_us_per_window=1.)
                path = root / mode / candidate_id / str(seed) / 'result.json'
                path.parent.mkdir(parents=True); path.write_text(json.dumps(row))
            result = aggregate(root, output)
            self.assertIsNone(result['selected'])
            summary = json.loads((output / 'summary.json').read_text())
            self.assertEqual(summary['run_count'], 81)
            self.assertEqual(len(summary['metrics']), 54)
            self.assertEqual(len((output / 'metrics.csv').read_text().splitlines()), 55)
            with self.assertRaises(FileExistsError):
                aggregate(root, output)
            first = root / 'uci_only/b0_erm/7/result.json'
            row = json.loads(first.read_text()); row['provenance']['working_tree_dirty'] = True
            first.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                aggregate(root, Path(tmp) / 'bad')
            row['provenance']['working_tree_dirty'] = False; row['provenance']['commit'] = 'OTHER_SYNTHETIC_COMMIT'
            first.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                aggregate(root, Path(tmp) / 'mixed_commits')

    def test_no_unstable_or_collapsed_candidate_can_release_holdout(self):
        cfg = config(); rows = rows_for(cfg)
        result = select_candidate(rows, cfg)
        self.assertIsNone(result['selected'])
        self.assertEqual(result['development_status'], 'DEVELOPMENT_FAILED')
        for mode in cfg['modes']:
            for seed in cfg['seeds']:
                for d in cfg['datasets']:
                    rows[mode, 'r2_sdmix', seed]['validation'][d]['clean']['macro_f1'] = .8
        result = select_candidate(rows, cfg)
        self.assertEqual(result['selected'], 'r2_sdmix')
        bad = copy.deepcopy(rows)
        for seed in cfg['seeds']:
            bad['uci_only', 'r2_sdmix', seed]['validation']['pamap2']['clean']['classes']['standing']['recall'] = 0
        self.assertIsNone(select_candidate(bad, cfg)['selected'])
        bad = copy.deepcopy(rows)
        for seed in cfg['seeds']:
            bad['pooled', 'r2_sdmix', seed]['validation']['pamap2']['clean']['macro_f1'] = .6
        self.assertIsNone(select_candidate(bad, cfg)['selected'])

    def test_direction_and_seed_stability_and_completeness_are_required(self):
        cfg = config(); rows = rows_for(cfg)
        # A single spectacular seed cannot overcome the preregistered 2/3 requirement.
        rows['uci_only', 'r3_sdmix', 7]['validation']['pamap2']['clean']['macro_f1'] = 1.
        rows['pam_only', 'r3_sdmix', 7]['validation']['uci_har']['clean']['macro_f1'] = 1.
        self.assertIsNone(select_candidate(rows, cfg)['selected'])
        del rows['pam_only', 'r1_sdmix', 17]
        with self.assertRaises(ValueError):
            select_candidate(rows, cfg)


if __name__ == '__main__':
    unittest.main()
