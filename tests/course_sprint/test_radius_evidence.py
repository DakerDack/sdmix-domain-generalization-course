import unittest

from scripts.check_radius_v4 import check_sources, describe, r, verify


class RadiusEvidence(unittest.TestCase):
    def test_archived_sources_and_pairing(self):
        refs = r.references()
        check_sources(refs)
        describe(refs, False)
        verify(refs, False)
