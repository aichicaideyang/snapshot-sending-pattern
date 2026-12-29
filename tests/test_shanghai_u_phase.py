"""Regression tests for native U phases, strict ordering and held-out checks."""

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
    phase = importlib.import_module("76_shanghai_u_phase")
finally:
    sys.path.pop(0)


class UPhaseTests(unittest.TestCase):
    def test_circle_and_undefined_center(self):
        angles = np.array([[29.9, 0.1], [2, 17], [np.nan, np.nan], [3, np.nan]])
        ref = phase.centers(angles)
        self.assertAlmostEqual(phase.wrap(ref[0]), 0)
        self.assertAlmostEqual(phase.wrap(0.1 - 29.9), 0.2)
        self.assertTrue(np.isnan(ref[1:3]).all())
        self.assertAlmostEqual(ref[3], 3)

    def test_compare_double_capture_to_75_and_no_lookahead(self):
        # Training activity favors slot 1, training U events favor slot 2.
        rows = [(30 * i + 4, 1) for i in range(120)]
        rows.extend((30 * i + 7, 2) for i in range(100))
        rows.extend([(3606, 1), (3607, 2), (3609, 1), (3610, 2), (3611, 2)])
        ts, state = np.array(sorted(rows)).T
        stocks = {600000: (ts * phase.BASE.SECOND, state, None)}
        all_fit, only_u, totals = phase.double_capture(stocks, 120)
        self.assertEqual((all_fit[0][0], only_u[0][0]), (1, 2))
        self.assertEqual((all_fit[1][0], only_u[1][0], totals[0]), (0, 1, 1))
        old = phase.REFRESH.analyze("am", stocks)[3].set_index("model").loc["per_stock"]
        self.assertEqual(old.two, all_fit[1].sum())
        self.assertEqual(old.other_two + old.two, totals.sum())

    def test_precise_clock_ties_multi_and_lunch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "3.csv"
            path.write_text("""stock_id,time,clock,last_price
600000,09:30:00.500,9007199254740993,20
600001,09.30.00.500,9007199254740992,30
600001,09:30:00.000,3,30
600000,09:30:00.000,1,20
600000,09:30:01.000,9007199254740994,20
600000,09:30:30.500,9007199254740995,20
600000,13:00:00.000,9007199254740996,20
600000,13:00:01.000,9007199254740997,20
""")
            stocks, events = phase.extract(path, ["last_price"], "continuous", 2, True)
            self.assertEqual(len(events), 5)
            self.assertEqual(events.time_rank.tolist()[:3], [1, 1, 3])
            self.assertEqual(events.clock_rank.tolist()[:3], [2, 1, 3])
            self.assertEqual(events.phase_s.tolist(), [0.5, 0.5, 1.0, 0.5, 1.0])
            count, values, clocks = phase.matrices(
                list(stocks["am"]), events.iloc[:4], phase.BASE.SESSIONS["am"][0], 240)
            self.assertEqual(count[0, 0], 2)
            self.assertTrue(np.isnan(values[0, 0]))
            self.assertEqual(clocks[0, 1], 9007199254740995)
            self.assertEqual(count[1, 1], 0)

    def test_pair_steps_use_only_test_part_and_skip_gaps_and_ties(self):
        x = np.array([[0, 0, 0, 29.9, 0.2, np.nan, 1.2],
                      [1, 1, 1, 1.1, 1.4, 1.8, 2.4],
                      [2, 2, 2, 2.1, 2.3, 2.4, 2.6]])
        pairs = phase.pair_checks(np.arange(3), x, None, phase.centers(x[:, :3]), 3, 2)
        first = pairs.iloc[0]
        self.assertEqual((first.moves, first.together, first.common_test), (1, 1, 3))
        self.assertEqual((first.time_correct, first.time_tested), (2, 3))
        self.assertNotIn("clock_tested", pairs)
        x[1, :3] = x[0, :3]
        correct, tested = phase.order_test(x, np.isfinite(x[[0]]), [0], [1], 3, 1)
        self.assertEqual((correct[0], tested[0]), (0, 0))

    def test_cli_outputs_without_clock_or_usable_pm(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "3.csv"
            path.write_text("""stock_id,time,bid1q
600000,09:30:00,5
600000,09:30:01,5
600000,09:30:31,5
600000,10:30:01,5
600000,13:00:01,5
""")
            with redirect_stdout(io.StringIO()):
                phase.run(path, root, chunk_size=1)
            for key in ("phase_hist", "phase_heatmap", "stock_tracks"):
                self.assertGreater((root / "am" / f"{key}.png").stat().st_size, 1000)
            self.assertIn("PM  U=0", (root / "diagnosis.txt").read_text())
            self.assertNotIn("clock_rank", pd.read_csv(root / "am/u_events.csv"))
            self.assertEqual(pd.read_csv(root / "am/by_stock.csv").iloc[0].test_n, 1)
            with self.assertRaisesRegex(ValueError, "No U"):
                phase.run(path, root, session="pm")


if __name__ == "__main__":
    unittest.main()
