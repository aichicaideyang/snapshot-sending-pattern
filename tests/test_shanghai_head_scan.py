"""Head walk, native ordering, cadence evidence and held-out queue comparisons."""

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
    scan = importlib.import_module("83_shanghai_head_scan")
finally:
    sys.path.pop(0)

MS, SECOND, PERIOD = scan.MS, scan.SECOND, scan.PERIOD


def feed(rows, n):
    return scan.Feed(pd.DataFrame(rows, columns=["stock_id", "ns"]), (0, n * PERIOD), 2 * SECOND)


def stream(n=8, offset=0, mix=True, lag=0):
    """Stocks 10/11 have 3s prints that sometimes bookend a different full refresh."""
    rows = []
    for k in range(n):
        base = offset + k * PERIOD
        t = base + (720, 800, 900)[k % 3] * MS
        for j in range(10):
            regular = base + (320, 310, 330)[j % 3] * MS + j * scan.STEP
            rows.extend((s, regular) for s in (1, 2, 3))
            for stock in (10, 11):
                ordinary = base + 720 * MS + j * scan.STEP
                if not (mix and k % 3 == 0 and j == 0):
                    rows.append((stock, ordinary))
        if mix and k % 3 == 0:
            rows.append((10, t))
        rows.extend([(1, t), (2, t + lag), (3, t)])
        if mix and k % 3 == 0:
            rows.append((11, t))
        rows.extend((s, base + 13 * SECOND) for s in (10, 11))
    return sorted(rows, key=lambda r: r[1])


def replay(data, template=(1, 2, 3)):
    group = dict(group_id=1, seed=1, template=template, template_hits=1)
    return scan.replay(data, group, "test", 0, csv.writer(io.StringIO()), csv.writer(io.StringIO()))


class TimingTests(unittest.TestCase):
    def test_soft_milliseconds_and_staggered_ordinary_stock(self):
        data = feed(stream(), 8)
        self.assertEqual(data.tracks[1].tolist(),
                         [i * PERIOD + (720, 800, 900)[i % 3] * MS for i in range(8)])
        self.assertEqual(data.tracks[10].tolist(), [i * PERIOD + 13 * SECOND for i in range(8)])
        self.assertEqual(data.lists(720 * MS), ((10, 1, 2, 3, 11), (1, 2, 3)))
        groups, assigned, walk = scan.discover(data, 0, 3, .9)
        self.assertEqual([g["template"] for g in groups], [(1, 2, 3), (10, 11)])
        self.assertEqual((walk[0]["seed"], walk[0]["tail"], walk[0]["next_seed"]), (1, 3, 11))
        self.assertEqual(assigned, {1: 1, 2: 1, 3: 1, 10: 2, 11: 2})
        stats = replay(data)
        self.assertEqual(stats["test_raw_ends"], 2)
        self.assertEqual(stats["test_clean_order"], 7)
        self.assertEqual(stats["test_clean_perfect_order"], 1)
        self.assertEqual(stats["test_full_sync"], 1)
        self.assertEqual((stats["test_recovered"], stats["test_lost"]), (5, 0))
        self.assertEqual(stats["test_removed"], 6)

    def test_only_ordinary_no_forced_30s_group(self):
        rows = [(s, 320 * MS + i * scan.STEP) for i in range(80) for s in (1, 2, 3)]
        data = feed(rows, 8)
        self.assertFalse(data.full.any())
        self.assertEqual(scan.discover(data, 0, 3, .9)[0], [])

    def test_uncertain_extra_retained(self):
        data = feed(stream(mix=False) + [(99, 800 * MS + PERIOD)], 8)
        self.assertIn(99, data.lists(800 * MS + PERIOD)[1])
        self.assertFalse(len(data.tracks[99]))
        self.assertFalse(replay(data)["test_clean_perfect_members"])

    def test_non_repeating_isolated_print_is_not_a_new_round(self):
        rows = [(s, k * PERIOD + SECOND) for k in range(5) for s in (1, 2, 3)]
        rows.extend([(1, 145 * SECOND), (2, 145 * SECOND)])
        data = feed(rows, 5)
        self.assertEqual(len(data.tracks[1]), 5)
        self.assertEqual(data.lists(145 * SECOND)[0], (1, 2))

    def test_only_sixty_second_returns_do_not_form_a_group(self):
        rows = [(s, k * PERIOD + SECOND) for k in (0, 2, 4, 6) for s in (1, 2)]
        data = feed(rows, 7)
        groups, _, walk = scan.discover(data, 0, 3, .9)
        self.assertFalse(groups)
        self.assertEqual(walk[0]["status"], "no_30s_return")

    def test_unresolved_equal_doublet_and_inverted_milliseconds(self):
        # The ordinary series here ends in .800 while the extra ends in .320.
        rows = [(1, 800 * MS + i * scan.STEP) for i in range(60)]
        rows += [(1, 320 * MS + i * PERIOD) for i in range(6)]
        data = feed(rows, 6)
        self.assertEqual(data.tracks[1].tolist(), [320 * MS + i * PERIOD for i in range(6)])
        times = np.array([i * PERIOD + j * MS for i in range(6) for j in (310, 320)])
        events, _ = scan.choose_events(times, np.full(12, scan.WEAK), np.ones(12, dtype=int), 2 * SECOND)
        self.assertFalse(events.any())

    def test_agreement_does_not_reuse_the_same_neighbor(self):
        self.assertEqual(scan.agreement(np.array([0, PERIOD]), np.array([15 * SECOND]), 0), (0, 1))

    def test_sparse_drift_skips_fixed_window_boundary(self):
        times = [29_800, 60_200, 90_150, 119_900, 150_050]
        data = feed([(s, t * MS) for t in times for s in (1, 2, 3)], 6)
        self.assertEqual(data.tracks[1].tolist(), [t * MS for t in times])
        stats = replay(data)
        self.assertEqual(stats["test_pairs"], 4)
        self.assertEqual(stats["test_complete"], 0)

    def test_same_timestamp_multiplicity_preserved(self):
        data = feed([(s, k * PERIOD + SECOND) for k in range(5) for s in (1, 2, 1, 3)], 5)
        self.assertEqual(len(data.tracks[1]), 5)
        self.assertEqual(data.lists(SECOND)[1], (1, 2, 1, 3))
        self.assertEqual(replay(data)["test_clean_perfect_order"], 0)
        self.assertEqual(replay(data)["test_clean_perfect_members"], 1)

    def test_seed_band_not_transitive(self):
        rows = [(s, SECOND + k * PERIOD + (s - 1) * 15 * MS)
                for k in range(6) for s in (1, 2, 3)]
        data = feed(rows, 6)
        self.assertEqual(scan.discover(data, 0, 3, .9)[0], [])
        groups, assigned, _ = scan.discover(data, 20 * MS, 3, .9)
        self.assertEqual(groups[0]["template"], (1, 2))
        self.assertNotIn(3, assigned)

    def test_ends_members_and_order_are_different(self):
        self.assertEqual(scan.compare((1, 2, 3), (1, 4, 3)), (True, False, False))
        self.assertEqual(scan.compare((1, 2, 3), (2, 1, 3)), (False, True, False))
        rows = [(s, k * PERIOD + SECOND) for k in (0, 1, 3, 4) for s in (1, 2, 3)]
        stats = replay(feed(rows, 5))
        self.assertEqual(stats["test_clean_members"], 2)
        self.assertEqual(stats["test_bad_gaps"], 1)
        self.assertFalse(stats["test_clean_perfect_members"])

    def test_integer_clock_stable_ties_and_missing_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.csv"
            path.write_text("stock_id,time,clock\n"
                            "2,09:30:00.320,9007199254740993\n"
                            "1,09.30.00.320,9007199254740992\n"
                            "3,09.30.00.320,9007199254740993\n")
            data, mode = scan.read_feed(path, "am", "auto", 1)
            self.assertEqual((data.stock_id.tolist(), mode), ([1, 2, 3], "clock"))
            self.assertEqual(scan.read_feed(path, "am", "file", 1)[0].stock_id.tolist(), [2, 1, 3])
            path.write_text("stock_id,time\n2,09:30:00.320\n1,09.30.00.320\n")
            self.assertEqual(scan.read_feed(path, "am", "auto", 1)[1], "file")

    def test_end_to_end_two_independent_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "3.csv"
            with path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["stock_id", "time"])
                for name, (start, end) in scan.BASE.SESSIONS.items():
                    for stock, t in stream((end - start) // PERIOD, start, lag=10 * MS):
                        writer.writerow([stock, scan.stamp(t)])
            with redirect_stdout(io.StringIO()):
                scan.run(path, root / "out", chunk_size=500)
            exact = pd.read_csv(root / "out/0ms/groups.csv")
            loose = pd.read_csv(root / "out/20ms/groups.csv")
            self.assertEqual(exact["size"].tolist(), [2, 2])
            self.assertEqual(loose["size"].tolist(), [3, 2])
            self.assertEqual(loose["test_pairs"].tolist(), [233, 233])
            self.assertEqual(loose["test_clean_perfect_members"].tolist(), [1, 1])
            self.assertTrue((root / "out/diagnosis.txt").exists())
            removed = pd.read_csv(root / "out/20ms/removed.csv")
            self.assertEqual(set(removed.stock_id), {10, 11})
            rounds = pd.read_csv(root / "out/20ms/rounds.csv")
            self.assertEqual(rounds.gap_s.isna().sum(), 4)
            self.assertLess(rounds.gap_s.max(), 31)
            trace = pd.read_csv(root / "out/20ms/seed_trace.csv")
            self.assertEqual(trace.selected.sum(), 2 * (240 + 234))
            self.assertEqual(trace.csv_record.min(), 2)
            self.assertGreater(trace.csv_record.max(), 500)


if __name__ == "__main__":
    unittest.main()
