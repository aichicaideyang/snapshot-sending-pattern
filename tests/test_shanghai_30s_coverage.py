"""Raw snapshot coverage is independent of visible changes and 3s grouping."""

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
    coverage = importlib.import_module("77_shanghai_30s_coverage")
    refresh = importlib.import_module("75_shanghai_30s_refresh")
finally:
    sys.path.pop(0)

BASE = coverage.BASE
SECOND = BASE.SECOND
PERIOD = coverage.PERIOD


class CoverageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "3.csv"

    def audit(self, rows, session="continuous"):
        with self.path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["stock_id", "time"])
            writer.writerows((stock, BASE.stamp(t)) for stock, t in rows)
        with redirect_stdout(io.StringIO()):
            stocks, blocks = coverage.run(self.path, self.root, session, chunk_size=71)
        return stocks.set_index("stock_id"), blocks

    def read(self, filename):
        with (self.root / filename).open() as f:
            return list(csv.DictReader(f))

    def test_exact_boundaries_unordered_duplicates_and_lunch(self):
        rows = [(1, t) for start, end in BASE.SESSIONS.values()
                for t in range(start, end, PERIOD)]
        rows += [rows[0], (1, BASE.parse_ns("11:30:00")), (2, BASE.parse_ns("14:57:00"))]
        stocks, blocks = self.audit(reversed(rows))
        self.assertEqual(stocks.index.tolist(), [1])
        self.assertEqual((stocks.loc[1, "rows"], len(blocks)), (475, 474))
        self.assertTrue(stocks.loc[1, "fixed_ok"] and stocks.loc[1, "rolling_ok"])
        self.assertEqual(stocks.loc[1, "max_gap_s"], 30)
        self.assertEqual(self.read("rolling_failures.csv"), [])
        self.assertEqual(self.read("missing_windows.csv"), [])

    def test_rolling_failure_can_pass_all_fixed_blocks(self):
        start, end = BASE.SESSIONS["am"]
        times = list(range(start + SECOND, end, PERIOD))
        times[1] += 1_710_000_000
        stocks, blocks = self.audit([(1, t) for t in times], "am")
        self.assertEqual(blocks.missing.sum(), 0)
        self.assertTrue(stocks.loc[1, "fixed_ok"])
        self.assertFalse(stocks.loc[1, "rolling_ok"])
        self.assertEqual(stocks.loc[1, "gaps_gt_30s"], 1)
        failure, = self.read("rolling_failures.csv")
        self.assertEqual((failure["gap_s"], failure["reason"]), ("31.71", "gap"))
        self.assertEqual(failure["empty_end"], failure["next_time"])
        self.assertFalse(any(BASE.parse_ns(failure["empty_start"]) <= t <
                             BASE.parse_ns(failure["empty_end"]) for t in times))

    def test_missing_block_and_cross_check_script_75(self):
        start, end = BASE.SESSIONS["pm"]
        rows = [(stock, t) for stock in (1, 2) for t in range(start, end, PERIOD)
                if stock == 1 or t != start + PERIOD]
        rows.append((1, start + PERIOD + 1))
        stocks, blocks = self.audit(rows, "pm")
        self.assertEqual(stocks.missing_blocks.tolist(), [0, 1])
        self.assertEqual(blocks.missing.sum(), 1)
        miss, = self.read("missing_windows.csv")
        self.assertEqual((miss["stock_id"], miss["block_start"]), ("2", "13:00:30.000000000"))
        self.assertEqual(miss["previous_time"], "13:00:00.000000000")
        self.assertEqual(miss["next_time"], "13:01:00.000000000")
        sessions = refresh.read_sessions(self.path, [], None, 50, "pm")
        old = refresh.analyze("pm", sessions["pm"])[2]
        self.assertEqual(old.observed.tolist(), blocks.observed.tolist())

    def test_missing_half_day_is_counted(self):
        start, end = BASE.SESSIONS["am"]
        stocks, blocks = self.audit([(1, t) for t in range(start, end, PERIOD)])
        self.assertEqual(stocks.loc[1, "missing_blocks"], 234)
        self.assertEqual(stocks.loc[1, "empty_sessions"], 1)
        self.assertEqual(stocks.loc[1, "gaps_gt_30s"], 0)
        self.assertEqual(blocks.missing.sum(), 234)
        failure, = self.read("rolling_failures.csv")
        self.assertEqual(failure["reason"], "empty_session")

    def test_open_close_and_one_nanosecond_late(self):
        times = np.array([PERIOD, 2 * PERIOD + 1, 3 * PERIOD - 1])
        failures = list(coverage.rolling_failures(times, 0, 4 * PERIOD))
        self.assertEqual([f[0] for f in failures], ["open", "gap", "close"])
        self.assertEqual(list(coverage.rolling_failures(np.array([PERIOD - 1, PERIOD]),
                                                        0, 2 * PERIOD)), [])


if __name__ == "__main__":
    unittest.main()
