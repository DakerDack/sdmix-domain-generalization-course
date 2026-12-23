import unittest
from unittest.mock import patch

import torch

from scripts import score_course_fill as s
from src.course_gile import Unpool


class TestScoring(unittest.TestCase):
    def test_missing_lock_prevents_read(self):
        with patch.object(s.c.v,"load",side_effect=AssertionError),patch.object(s.c,"out",s.Path(".tools/course_fill/no_lock")):
            with self.assertRaises(FileNotFoundError):
                s.locked("person")

    def test_forbidden(self):
        with self.assertRaises(ValueError):
            s.locked("USC-HAD")

    def test_identical_nonoverlap_unpool(self):
        for length in (122,148,197):
            x = torch.randn(3,8,1,length)
            y,i = torch.nn.functional.max_pool2d(x,(1,2),stride=2,ceil_mode=True,return_indices=True)
            y.requires_grad_()
            a = Unpool(length)(y,i)
            b = torch.nn.functional.max_unpool2d(y,i,(1,2),stride=2,output_size=x.shape)
            self.assertTrue(torch.equal(a,b))
            self.assertTrue(torch.equal(torch.autograd.grad(a.sum(),y)[0],torch.autograd.grad(b.sum(),y)[0]))
