import tempfile
from pathlib import Path
import unittest
import numpy as np
from src.performance_recovery.summarize import from_cm, summarize_b, summarize_a
from src.performance_recovery.summarize_positions import summarize as summarize_positions


class SummaryTests(unittest.TestCase):
    def test_empty_classes_not_removed_from_macro_f1(self):
        cm=np.diag([10,10,0,0,0,0])
        self.assertAlmostEqual(from_cm(cm)['macro_f1'],1/3)
        self.assertAlmostEqual(from_cm(cm)['balanced_accuracy'],1/3)

    def test_incomplete_matrix_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            for function in (summarize_a,summarize_b,summarize_positions):
                with self.assertRaises(ValueError):function(Path(directory),Path(directory)/'summary.json')

    def test_actual_s2_summary_recomputes_and_rejects_class_collapse(self):
        import json
        root=Path('artifacts/performance_recovery')
        with tempfile.TemporaryDirectory() as directory:
            actual=summarize_positions(root/'S2_formal_v1',Path(directory)/'summary.json')
        saved=json.loads((root/'S2_summary.json').read_text())
        self.assertEqual(actual['methods'],saved['methods'])
        self.assertEqual(actual['comparisons'],saved['comparisons'])
        self.assertEqual(actual['eligible'],[])
        self.assertTrue(all(not c['gates']['each_position_all_classes_recall_ge_20percent'] for c in actual['comparisons'].values()))


if __name__=='__main__':unittest.main()
