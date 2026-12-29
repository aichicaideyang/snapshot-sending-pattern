"""Cross-check script 78 outputs without access to the original daily CSV."""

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
    scan = importlib.import_module("78_shanghai_refresh_groups")
    check = importlib.import_module("79_shanghai_refresh_check")
finally:
    sys.path.pop(0)

S, P, M = check.S, check.P, check.M


class RefreshCheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "78"

    def analyze(self, am, pm, change_at=None):
        path = self.root / "3.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["stock_id", "time"])
            for start, end in [check.AM, check.PM]:
                for j, t in enumerate(range(start, end, P)):
                    phases = am if start == check.AM[0] else pm
                    for i, phase in enumerate(phases):
                        if start == check.PM[0] and change_at is not None and j >= change_at:
                            phase = am[i]
                        writer.writerow([600000 + i, check.BASE.stamp(t + phase)])
        with redirect_stdout(io.StringIO()):
            scan.run(path, self.source)
            path.unlink()
            return check.run(self.source, self.root / "79")

    def test_lunch_shift_wrap_and_exact_validation(self):
        stocks, groups = self.analyze([27*S, 27*S, 5*S, 5*S], [5*S, 5*S, 13*S, 13*S])
        self.assertEqual(stocks.lunch_shift_s.tolist(), [8] * 4)
        self.assertTrue(stocks.am_within_2s.eq(0).all())
        self.assertTrue(stocks.common_within_2s.eq(M - check.K).all())
        self.assertTrue(groups.same.eq(M).all())
        self.assertIn("与78不符股票=0", (self.root / "79/diagnosis.txt").read_text())

    def test_shared_time_across_intact_groups(self):
        _, groups = self.analyze([2*S, 2*S, 9*S, 9*S], [12*S] * 4)
        self.assertEqual(groups.same.sum(), 0)
        self.assertEqual(groups.extra_group.sum(), 2 * M)
        self.assertEqual(groups.incomplete.sum(), 0)

    def test_changed_schedule_after_calibration_does_not_refit(self):
        stocks, groups = self.analyze([2*S, 2*S], [9*S, 9*S], change_at=check.K)
        self.assertTrue(stocks.am_within_2s.eq(M - check.K).all())
        self.assertTrue(stocks.stock_within_2s.eq(0).all())
        self.assertTrue(stocks.common_within_2s.eq(0).all())
        self.assertEqual(groups.same.sum(), M)
        with self.assertRaises(ValueError):
            check.run(self.source, self.source)

    def test_separated_members_and_one_nanosecond(self):
        _, groups = self.analyze([2*S, 2*S], [8*S, 8*S + 1])
        self.assertEqual(groups.incomplete.sum(), 2 * M)
        self.assertEqual(groups.same.sum(), 0)

    def test_extra_unassigned_stock_and_missing_candidate_label(self):
        self.analyze([2*S, 2*S, 9*S], [8*S, 8*S, 8*S])
        path = self.source / "by_stock.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        rows[2]["group_id"] = ""
        rows[1]["test_events"] = str(M - 1)
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        path = self.source / "by_time.csv"
        with path.open() as f:
            events = list(csv.DictReader(f))
        first = next(e for e in events if e["part"] == "test")
        first.update(candidate_members="600000|600002", candidates="2")
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(events[0]))
            writer.writeheader()
            writer.writerows(events)
        *_, reviews = check.read(self.source)
        self.assertEqual(reviews[0]["extra_unassigned"], M - 1)
        self.assertEqual(reviews[0]["raw_only"], 1)

    def test_ambiguous_and_missing_cycles_not_credited(self):
        grid = np.array([[0, 1, -1], [0, -2, 20], [1, 1, 10], [2, 1, 10], [0, 0, 0]])
        result = check.pair_counts(np.array([1, 1, 2, 2, 0]), grid)
        self.assertEqual((result["within"], result["possible"]), (3, 4))
        self.assertEqual((result["between"], result["other"]), (2, 8))

    def test_forecast_is_independent_and_includes_tolerance_boundaries(self):
        base = check.PM[0]
        events = np.array([base + t for t in (0, P+S, 2*P+3*S//2, 3*P+2*S, 4*P+2*S+1)])
        self.assertEqual(check.at_times(events, 0).tolist(), [1, 2, 3, 4])
        self.assertEqual(check.at_times([base + P - 1], 0, 1).tolist(), [0] * 4)
        rng = np.random.default_rng(79)
        for phase in [0, S, P-1, 12*S+5]:
            times = np.sort(rng.integers(*check.PM, size=500))
            old = scan.period_stats(np.array([phase]), times, base, M)
            self.assertEqual(check.at_times(times, phase).tolist(),
                             [old[f"fixed_{tol // 1000000}ms"] for tol in check.TOLS])


if __name__ == "__main__":
    unittest.main()
