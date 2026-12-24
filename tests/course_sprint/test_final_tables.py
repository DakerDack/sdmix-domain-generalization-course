"""Course evidence integrity, with no raw data or private models."""
import csv
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import verify_course_final as final


class FinalTables(unittest.TestCase):
    def test_frozen_figure_delta(self):
        with Path("artifacts/semantic8/before.csv").open(encoding="utf8") as f:
            old = list(csv.DictReader(f))
        with Path("artifacts/course_final/figures.csv").open(encoding="utf8") as f:
            current = list(csv.DictReader(f))
        self.assertEqual(len(current),378)
        changed = [(a,b) for a,b in zip(old,current,strict=True) if a!=b]
        self.assertEqual(len(changed),6)
        self.assertEqual({(r["panel"],r["setting"],r["seed"]) for _,r in changed},
                         {(p,"Semantic",s) for p in ["8d","8e"] for s in ["7","17","27"]})
        for a,b in changed:
            self.assertIn("NOT_RUN",a["gap"])
            self.assertEqual(a["approximate_pct"],b["approximate_pct"])
            self.assertEqual(len(b["scores"].split("|")),4)
        self.assertEqual(sum(bool(r["percent"]) for r in current),369)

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
        self.assertEqual(len(tables["semantic_pairs"]),24)
        self.assertEqual(len(tables["semantic_panels"]),8)
        self.assertFalse(any(not r["job_ids"] or "NOT_RUN" in r["gap"] for r in tables["figures"]))
        for row in tables["figures"]:
            if row["panel"] in ("8d","8e") and row["setting"]=="Semantic":
                self.assertEqual(len(set(row["job_ids"].split("|"))),4)
