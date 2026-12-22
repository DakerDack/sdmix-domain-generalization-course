import unittest

from scripts.check_full_v2 import out, read, verify


class FullEvidence(unittest.TestCase):
    def test_all_runs_and_derived_tables(self):
        verify()

    def test_raw_checks_and_missing_support(self):
        audit = read(out/"audit.json")
        self.assertEqual(audit["dsads"]["segments"], 9120)
        self.assertEqual(audit["dsads"]["matched_values"], 9120*45*125)
        for group in audit["shar"]:
            self.assertEqual(group["block"], group["events"])
            self.assertEqual(group["interleaved"], 0)
        for group in audit["pam"]:
            self.assertEqual(group["hop100"] - group["dropped"], group["kept"])
        labels = audit["pam"][1]["by_label"]
        self.assertEqual([labels[k]["frames"] for k in ("5", "24")], [1, 0])

    def test_budget_control_replays_five_early_checks(self):
        rows = [x for x in read(out/"runs.json") if x["meta"]["recipe"]=="budget_only"]
        self.assertEqual(len(rows), 12)
        for item in rows:
            self.assertEqual(item["result"]["prefix_max_diff"], 0)
            self.assertEqual(item["result"]["updates"], 8551)
