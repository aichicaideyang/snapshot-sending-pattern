"""Hold the stock pool fixed and test only newly co-grouped pairs."""

import csv
import importlib
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "08_continuous_group_scan"
sys.path.insert(0, str(SCRIPTS))
try:
    scan = importlib.import_module("81_shanghai_group_sensitivity")
    original = importlib.import_module("78_shanghai_refresh_groups")
finally:
    sys.path.pop(0)


class SensitivityTests(unittest.TestCase):
    def test_complementary_missing_data_and_no_raw_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "3.csv"
            with path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["stock_id", "time"])
                for i, t in enumerate(range(*scan.CHECK.AM, scan.CHECK.P)):
                    if i >= 24:
                        w.writerow([1, scan.CHECK.BASE.stamp(t)])
                    if i < 216:
                        w.writerow([2, scan.CHECK.BASE.stamp(t)])
                for t in range(*scan.CHECK.PM, scan.CHECK.P):
                    for stock in [1, 2, 3]:
                        w.writerow([stock, scan.CHECK.BASE.stamp(t)])
            with redirect_stdout(io.StringIO()):
                original.run(path, root / "78")
                path.unlink()
                summary, assignments, pairs = scan.run(root / "78", root / "81")
            table = summary.set_index("trial")
            self.assertEqual(len(assignments), 2)  # no adding the afternoon-only stock
            self.assertEqual(table.loc["original_90", "groups"], 2)
            self.assertEqual(table.loc["original_85", "groups"], 1)
            self.assertEqual(table.loc["common_0ms", "groups"], 1)
            self.assertEqual(table.loc["common_0ms", "pm_exact"], 1)
            self.assertAlmostEqual(pairs.iloc[0].original_min, 192 / 216)
            self.assertEqual(pairs.iloc[0].am_min_0ms, 1)

    def test_no_chaining(self):
        # A and B, B and C agree. A and C disagree.
        labels = scan.combine(np.array([.99, .10, .94]), .9)
        self.assertEqual(labels[0], labels[1])
        self.assertNotEqual(labels[0], labels[2])

    def test_exact_bounds_and_invalid_cycles(self):
        grid = np.array([[0, 1, -1, -2, 0, 0], [0, 1_000_001, -1, 30, 200_000_000, scan.CHECK.P-1]])
        total, hits = scan.count_pairs(grid, np.array([0]), np.array([1]))
        self.assertEqual(total.item(), 4)
        self.assertEqual([hits[t].item() for t in scan.TOL_MS], [1, 2, 2, 2, 2, 3])

    def test_holding_out_afternoon_and_excluding_existing_pairs(self):
        ids, a, b, start = scan.cross_pairs(np.array([11, 3, 11, 3]))
        train = np.tile([0, 200000000, 0, 200000000], (240, 1)).T
        test = np.tile([0, 0, 0, 300000000], (234, 1)).T
        training = scan.count_pairs(train, a, b)
        def scores(grid):
            table, labels, _ = scan.compare(ids, start, np.zeros(len(a)), training,
                                             scan.count_pairs(grid, a, b))
            return table.set_index("trial"), labels
        held, first = scores(test)
        _, second = scores(np.zeros_like(test))
        self.assertTrue(first.equals(second))
        self.assertEqual(held.loc["common_100ms", "groups"], 2)
        row = held.loc["common_200ms"]
        self.assertEqual((row.groups, row.new_stock_pairs), (1, 4))
        self.assertEqual((row.pm_exact, row.pm_within, row.pm_pairs_ge90), (.5, .5, .5))

    def test_all_pairs_gate_does_not_hide_an_outlier(self):
        ids, a, b, start = scan.cross_pairs(np.array([1] * 10 + [2]))
        train = np.zeros((11, 240), dtype=int)
        train[0, :30] = 1
        scores = scan.count_pairs(train, a, b)
        table, _, _ = scan.compare(ids, start, np.zeros(len(a)), scores,
                                    scan.count_pairs(train[:, :234], a, b))
        results = table.set_index("trial")
        self.assertEqual(results.loc["common_0ms", "groups"], 2)
        self.assertEqual(results.loc["common_90pct_pairs", "groups"], 1)
        self.assertEqual(results.loc["common_90pct_pairs", "pm_pairs_ge90"], .9)


if __name__ == "__main__":
    unittest.main()
