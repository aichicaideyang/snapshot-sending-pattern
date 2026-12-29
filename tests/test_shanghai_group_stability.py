"""Checks for exact group overlap, ambiguous members and time-only forecasts."""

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
    scan = importlib.import_module("80_shanghai_group_stability")
finally:
    sys.path.pop(0)

S, P, N, M = scan.S, scan.P, scan.N, scan.M


class StabilityTests(unittest.TestCase):
    def test_strict_majority_and_missing_or_multiple(self):
        grid = np.array([[5, 0, 7, 3], [5, 1, -2, 3], [6, -1, -1, 4],
                         [5, 1, 8, -1], [5, 1, 9, -2]])
        ids, votes = scan.representatives(np.array([3, 3, 3, 8, 0]), grid)
        self.assertEqual(ids.tolist(), [3, 8])
        self.assertEqual(votes.tolist(), [[5, -1, -1, 3], [5, 1, 8, -1]])

    def analyze(self, a, b, extra):
        grid = np.vstack([a, b, extra])
        groups = np.array([5, 9, 0])
        rows = [dict(stock_id=i) for i in (1, 2, 3)]
        ids, refs = scan.representatives(groups, grid)
        rivals, pairs = scan.group_pairs(ids, refs)
        members = scan.proposals(rows, groups, grid, ids, refs, rivals)
        self.assertEqual(members.checked_id.iloc[:2].tolist(), [5, 9])
        return members.iloc[2], pairs.iloc[0]

    def test_identical_schedules_are_not_automatically_merged(self):
        a = np.full(N + M, 8 * S)
        stock, pair = self.analyze(a, a, a)
        self.assertTrue(pair.am_high and pair.pm_high)
        self.assertEqual(stock.status, "ambiguous")

    def test_competing_clocks_use_only_separating_rounds(self):
        a = np.full(N + M, 8 * S)
        b = a.copy()
        b[:20] += 1
        b[N:N+20] += 1
        stock, pair = self.analyze(a, b, a)
        self.assertTrue(pair.am_high and pair.pm_high)
        self.assertEqual((stock.proposal, stock.checked_id), (5, 5))
        self.assertEqual((stock.am_min_separate, stock.pm_min_separate), (20, 20))
        # The later stock switches to group 9 only on informative rounds.
        stock, _ = self.analyze(a, b, np.r_[a[:N], b[N:]])
        self.assertEqual(stock.proposal, 5)
        self.assertEqual(stock.status, "unconfirmed")
        b[0] -= 1
        stock, _ = self.analyze(a, b, a)
        self.assertEqual(stock.status, "ambiguous")

    def test_forecasts_cannot_see_current_round(self):
        ref = np.array([29*S, 1*S, 11*S])
        rows = [dict(phase_ns=str(value)) for value in ref]
        moves = np.r_[np.zeros(N, dtype=int), np.arange(M) * 15_000_000 + 3*S]
        grid = (ref[:, None] + moves) % P
        trace, lines = scan.drift(rows, grid)
        self.assertAlmostEqual(trace.center_s.iloc[-1], 3 + (M - 1) * .015)
        self.assertIn("+15.00ms/轮", lines[1])
        self.assertIn("/100.00%/100.00%", lines[-1])
        grid[:, -1] = (grid[:, -1] + 6*S) % P
        _, lines = scan.drift(rows, grid)
        self.assertIn("/99.55%/99.55%", lines[-1])

    def test_end_to_end_saved_tables_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            with (source / "by_stock.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["stock_id", "group_id", "train_events", "test_events",
                                 "test_single", "test_missing", "test_multiple", "phase_ns"])
                for i, group in enumerate([1, 1, "", 2], start=1):
                    writer.writerow([i, group, N, M, M, 0, 0, S if i < 4 else 9*S])
            with (source / "by_time.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["part", "time", "candidate_members", "raw_members"])
                for part, interval in [("train", scan.CHECK.AM), ("test", scan.CHECK.PM)]:
                    for start in range(*interval, P):
                        for offset, ids in [(S, "1|2|3"), (9*S, "4")]:
                            writer.writerow([part, scan.BASE.stamp(start+offset), ids, ids])
            out = source / "result"
            with redirect_stdout(io.StringIO()):
                stocks, pairs, trace = scan.run(source, out)
            self.assertEqual(stocks.checked_id.tolist(), [1, 1, 1, 2])
            self.assertEqual(len(pairs), 1)
            self.assertEqual(len(trace), N + M)
            self.assertGreater((out / "drift.png").stat().st_size, 1000)
            with self.assertRaises(ValueError):
                scan.run(source, source)


if __name__ == "__main__":
    unittest.main()
