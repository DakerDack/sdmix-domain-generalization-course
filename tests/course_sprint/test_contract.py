import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from src.course_sprint.run import require_complete_matrix, source_object, dsads_arrays


class SprintContractTests(unittest.TestCase):
    def test_target_evaluation_refused_before_all_source_checkpoints(self):
        with TemporaryDirectory() as root:
            with self.assertRaisesRegex(PermissionError, '24'):
                require_complete_matrix(Path(root))

    def test_source_roles_and_normalizer_exclude_validation(self):
        data={'X':np.concatenate([np.zeros((12,3,64),np.float32),np.full((6,3,64),99,np.float32)]),
              'y':np.tile(np.arange(6),3),'subject':np.repeat([1,2,7],6),
              'record':np.array([str(i) for i in range(18)])}
        source=source_object('dsads',data)
        self.assertEqual(set(source.fit_normalizer().fit_subjects),{'dsads:1','dsads:2'})
        np.testing.assert_array_equal(source.fit_normalizer().mean,[0,0,0])

    def test_dsads_mapping_uses_back_not_side_and_never_concatenates_segments(self):
        x=np.arange(8*9*125,dtype=np.float32).reshape(8,9,125)
        y=np.array([[a,0,0] for a in [8,4,5,0,1,2,3,9]])
        got=dsads_arrays(x,y)
        np.testing.assert_array_equal(got['y'],np.arange(6))
        np.testing.assert_array_equal(got['X'],x[:6,:3,:64])
        self.assertEqual(got['X'].shape,(6,3,64))


if __name__=='__main__':unittest.main()
