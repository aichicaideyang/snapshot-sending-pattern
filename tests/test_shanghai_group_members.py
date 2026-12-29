"""Check group mapping by AM counts and PM verification of all morning proposals."""

import csv
import importlib
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPTS = Path(__file__).resolve().parents[1] / "08_continuous_group_scan"
sys.path.insert(0, str(SCRIPTS))
try:
    scan = importlib.import_module("82_shanghai_group_members")
finally:
    sys.path.pop(0)


class MembershipTests(unittest.TestCase):
    def test_aliases_require_identical_membership(self):
        groups = np.array([1, 2, 2, 3, 0])
        options = pd.DataFrame(dict(original_90=[1, 2, 3], common_0ms=[1, 1, 2],
                                    common_1ms=[9, 9, 5]), index=[1, 2, 3])
        name, aliases, mapped = scan.select(options, groups, match=[2, 2])
        self.assertEqual(name, "common_0ms")
        self.assertEqual(aliases, ["common_0ms", "common_1ms"])
        self.assertEqual(mapped.tolist(), [1, 1, 1, 2, 0])
        options["common_10ms"] = [1, 2, 2]
        with self.assertRaisesRegex(ValueError, "Different partitions"):
            scan.select(options, groups, match=[2, 2])
        with self.assertRaisesRegex(ValueError, "No trial"):
            scan.select(options, groups, match=[2, 9])
        with self.assertRaisesRegex(ValueError, "group IDs"):
            scan.select(options.iloc[:2], groups, trial=name)

    def test_weak_pairs_and_failed_pm_proposals_are_counted(self):
        old = np.array([1, 1, 2, 2, 3, 0, 0, 0])
        core = np.array([1, 1, 1, 1, 2, 0, 0, 0])
        rows = [dict(stock_id=str(600000 + i)) for i in range(8)]
        grid = np.full((8, scan.N + scan.M), 5)
        grid[4] = 13
        grid[7] = -1
        grid[2, scan.N:] = 6  # missed by one ns vs both original group 1 members
        grid[6, scan.N:] = 13  # fails its AM proposal
        members, groups, pairs, weak, _ = scan.evaluate(rows, old, grid, core)
        self.assertEqual(weak.stock_b.tolist(), ["600002"] * 2)
        self.assertEqual(members.status.iloc[5:].tolist(), ["supported", "unconfirmed", "insufficient"])
        self.assertEqual(members.checked_id.count(), 6)
        self.assertEqual(members.am_id.count(), 7)
        self.assertEqual(groups["size"].tolist(), [5, 1])
        self.assertEqual(pairs.kind.value_counts().to_dict(),
                         dict(extension=9, merge=4, original=2))
        self.assertEqual((pairs.loc[pairs.kind == "merge", "exact"].sum()), 2 * scan.M)

    def test_only_saved_results_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root / "by_stock.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["stock_id", "group_id", "test_single", "test_multiple",
                            "test_missing", "train_events", "test_events"])
                for i, group in enumerate([1, 2, 3, ""], 1):
                    w.writerow([i, group, scan.M, 0, 0, scan.N, scan.M])
            with (root / "by_time.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["part", "time", "candidate_members", "raw_members"])
                for part, interval in [("train", scan.CHECK.AM), ("test", scan.CHECK.PM)]:
                    for start in range(*interval, scan.CHECK.P):
                        for offset, ids in [(0, "1|2"), (1, "3|4")]:
                            w.writerow([part, scan.CHECK.BASE.stamp(start + offset), ids, ids])
            mapping = root / "trial_groups.csv"
            mapping.write_text("group_id,original_90,common_0ms\n1,1,1\n2,2,1\n3,3,2\n")
            with redirect_stdout(io.StringIO()):
                members, groups, weak = scan.run(root, mapping, root / "out", match=[2, 1])
            self.assertEqual(members.checked_id.tolist(), [1, 1, 2, 2])
            self.assertEqual(groups.members.tolist(), ["1|2", "3|4"])
            self.assertTrue(weak.empty)
            summary = (root / "out/common_0ms/diagnosis.txt").read_text()
            self.assertIn("核心新增  下午精确同刻=234/234", summary)
            self.assertIn("下午支持=1", summary)


if __name__ == "__main__":
    unittest.main()
