"""Course evidence integrity, with no raw data or private models."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import verify_course_final as final


class FinalTables(unittest.TestCase):
    def test_per_user_corruption(self):
        files = json.loads((final.base / "plan.json").read_bytes())["files"]
        score = json.loads((final.base / "scores/t5-1-SDMix-7.json").read_bytes())
        final.check_matrix(score, files)
        next(iter(score["per_user"].values()))[0][0] += 1
        with self.assertRaises(AssertionError):
            final.check_matrix(score, files)

    def test_main_tables(self):
        tables = final.tables(final.collect(None))
        self.assertEqual(len(tables["summary"]), 52)
        self.assertEqual(sum(r["action"]=="fit" for r in tables["runs"]), 774)
        self.assertEqual(sum(r["table"]=="5" for r in tables["matrix"]), 96)
        self.assertEqual({r["panel"] for r in tables["figures"] if not r["job_ids"]}, {"8d","8e"})
