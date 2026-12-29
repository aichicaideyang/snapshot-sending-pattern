"""Distinguish simultaneous, staggered and inactivity-only refresh policies."""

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
    refresh = importlib.import_module("75_shanghai_30s_refresh")
finally:
    sys.path.pop(0)

SECOND = refresh.BASE.SECOND


def feed(phases, boundary=False, change_in_test=False, timeout=False):
    """One ordinary change every other slot, plus an optional independent repeat."""
    stocks = {}
    for stock, phase in enumerate(phases):
        rows = []
        for cycle in range(240):
            for slot in range(10):
                t = (cycle * 30 + slot * 3) * SECOND
                if (cycle + slot + stock) % 2 == 0:
                    rows.append((t + SECOND, 1))
                due = (phase + 4) % 10 if change_in_test and cycle >= 120 else phase
                if slot == due and not timeout:
                    delay = (2900 if cycle % 4 < 2 else 3100) if boundary else 2000
                    rows.append((t + delay * 1_000_000, 2))
        rows.sort()
        times, states = np.array(rows).T
        stocks[stock] = times, states, None
    return stocks


def held_out(stocks):
    return refresh.analyze("am", stocks)[3].set_index("model")


class RefreshTests(unittest.TestCase):
    def test_extra_snapshot_and_change(self):
        fixed = held_out(feed([4] * 8)).loc["fixed"]
        self.assertEqual(fixed.phase_s, 12)
        self.assertEqual((fixed.full_cycles, fixed.test_cycles), (120, 120))
        self.assertEqual((fixed.coverage, fixed.other_coverage), (1, 0.5))
        self.assertEqual((fixed.two_if_active, fixed.other_two_if_active), (1, 0))
        self.assertEqual((fixed.one_if_idle, fixed.share_of_twos, fixed.one_change_one_same), (1, 1, 1))

    def test_staggered_looks_different_from_market_wide(self):
        held = held_out(feed(range(10)))
        self.assertAlmostEqual(held.loc["fixed", "coverage"], 0.55)
        self.assertAlmostEqual(held.loc["fixed", "share_of_twos"], 0.1)
        self.assertEqual(held.loc["per_stock", "coverage"], 1)
        self.assertEqual(held.loc["per_stock", "share_of_twos"], 1)

    def test_no_lookahead(self):
        held = held_out(feed([1] * 6, change_in_test=True))
        self.assertEqual(held.loc["fixed", "phase_s"], 3)
        self.assertEqual(held.loc["fixed", "share_of_twos"], 0)
        self.assertEqual(held.loc["per_stock", "full_cycles"], 0)

    def test_straddling_a_grid_boundary(self):
        held = held_out(feed([2] * 4, boundary=True))
        self.assertEqual(held.loc["fixed", "coverage"], 0.75)
        self.assertEqual(held.loc["shifted", "test_cycles"], 119)
        self.assertEqual(held.loc["shifted", "two_if_active"], 1)
        self.assertEqual(held.loc["shifted", "share_of_twos"], 1)

    def test_inactivity_timeout_does_not_create_extra_pushes(self):
        stocks = feed([0] * 3, timeout=True)
        # One inactive security receives a quote every 30s, others change every 6s.
        stocks[3] = (np.arange(240) * refresh.PERIOD, np.full(240, 2), None)
        fixed = held_out(stocks).loc["fixed"]
        self.assertEqual(fixed.two_if_active, 0)
        self.assertEqual(fixed.full_cycles, 0)
        self.assertTrue(np.isnan(fixed.share_of_twos))

    def test_repeats_despite_intervening_changes_exclude_lunch(self):
        periods = {
            "am": {1: (np.array([1, 8, 31, 61]) * SECOND, np.array([2, 1, 2, 2]), None)},
            "pm": {1: (np.array([1, 4, 35]) * SECOND, np.array([2, 0, 2]), None)},
        }
        gaps, changes = refresh.unchanged_intervals(periods)
        self.assertEqual(gaps.tolist(), [30 * SECOND, 30 * SECOND, 34 * SECOND])
        self.assertEqual(changes.tolist(), [True, False, False])

    def test_no_state_does_not_create_idle_or_changed_observations(self):
        stocks = {1: (np.array([1, 2, 4]) * SECOND, np.zeros(3, dtype=np.int8), None)}
        totals = refresh.counts(refresh.make_grid(stocks, 0, 1))
        self.assertEqual((totals["active"], totals["idle"], totals["two_unknown"]), (0, 0, 1))
        self.assertTrue(np.isnan(refresh.metrics(totals)["one_change_one_same"]))

    def test_raw_csv_states_lunch_and_independent_updates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            quotes, updates = root / "3.csv", root / "events.csv"
            quotes.write_text("""stock_id,time,last_price,bid1q
600000,09:30:05,10,5
600000,09:30:01,10,4
600000,09.30.04.000,10,5
600000,09:30:06,10,5
600000,09:30:08,11,5
600000,11:30:00,11,5
600000,13:00:00,11,5
600000,13:00:02,11,5
""")
            updates.write_text("stock_id,time\n600000,09:30:04\n600000,09:30:09\n")
            with redirect_stdout(io.StringIO()):
                refresh.run(quotes, root, updates=updates, chunk_size=2)
            with (root / "by_window.csv").open() as f:
                windows = list(csv.DictReader(f))
            self.assertEqual(len(windows), 4740)
            self.assertEqual(windows[1]["changed_same"], "1")
            self.assertEqual(windows[2]["same_changed"], "1")
            self.assertEqual(windows[2]["active"], "0")
            self.assertEqual((windows[3]["active"], windows[3]["occupied"]), ("1", "0"))
            self.assertEqual(windows[2400]["two_unknown"], "1")
            self.assertEqual(sum(int(w["rows"]) for w in windows), 7)


if __name__ == "__main__":
    unittest.main()
