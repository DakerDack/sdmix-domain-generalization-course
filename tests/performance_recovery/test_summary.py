import tempfile
from pathlib import Path
import unittest
import numpy as np
from src.performance_recovery.summarize import from_cm, summarize_b, summarize_a


class SummaryTests(unittest.TestCase):
    def test_empty_classes_not_removed_from_macro_f1(self):
        cm=np.diag([10,10,0,0,0,0])
        self.assertAlmostEqual(from_cm(cm)['macro_f1'],1/3)
        self.assertAlmostEqual(from_cm(cm)['balanced_accuracy'],1/3)

    def test_incomplete_matrix_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            for function in (summarize_a,summarize_b):
                with self.assertRaises(ValueError):function(Path(directory),Path(directory)/'summary.json')


if __name__=='__main__':unittest.main()
