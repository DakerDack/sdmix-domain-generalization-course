import unittest
from unittest.mock import patch

import numpy as np

from src import course_fill as c


class CourseFill(unittest.TestCase):
    def test_budget(self):
        jobs = sum((c.jobs(m) for m in c.plan["allowed"]),[])
        self.assertEqual(len(set(j["id"] for j in jobs)),546)
        self.assertEqual(sum(j["updates"] for j in jobs if j["action"]=="fit"),5674530)
        self.assertEqual({j["seed"] for j in jobs},{7,17,27})
        for forbidden in ["usc","B","G3"]:
            with self.assertRaises(ValueError):
                c.jobs(forbidden)

    def test_train_reads_sources_only(self):
        with patch.object(c,"pair",wraps=c.pair) as reader:
            j = c.jobs("shar")[0]
            data = c.sources(j)
            self.assertIsNone(data[0][0])
            self.assertEqual([t.args for t in reader.call_args_list],
                             [("shar",i,k) for i in [1,2,3] for k in [0,1]])
            self.assertEqual(len(data[0][2][0]),1)

    def test_iid_whole_segments(self):
        x = np.arange(38*60)
        old = c.v1.iid([[None,None,(x,x)]]*4,5,7)
        def fake(name,i,k):
            self.assertNotEqual(k,2)
            z = x.reshape(38,60)[:, :48 if k==0 else 0].flatten()
            return z,z
        with patch.object(c,"pair",side_effect=fake):
            for new,ref in zip(c.sources(c.jobs("iid")[0]),old):
                for i in range(2):
                    np.testing.assert_array_equal(new[i][0],ref[i][0])
                    self.assertTrue(all(new[i][0]%60<48))

    def test_invalid_direction(self):
        with self.assertRaises(ValueError):
            c.sources(dict(c.jobs("person")[0],hold=-1))
