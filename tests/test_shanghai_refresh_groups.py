"""Exact Shanghai event sets, independent trigger checks and out-of-sample membership."""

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
    scan = importlib.import_module("78_shanghai_refresh_groups")
finally:
    sys.path.pop(0)

S, P = scan.SECOND, scan.PERIOD
MS = S // 1000
BASE = scan.BASE


def feed(stock, phase, fraction=1, ordinary=True, change_to=None):
    """Optional 1,4,7,... ordinary prints plus one repeat at a moving exact timestamp."""
    for part, (start, end) in enumerate(BASE.SESSIONS.values()):
        for i, t in enumerate(range(start, end, P)):
            current = (change_to if part and change_to is not None else phase) + (i % 2) * 100 * MS
            price = i * 10
            if ordinary:
                for k in range(10):
                    yield stock, t + (3 * k + 1) * S, price + k
            if i % fraction == 0:
                yield stock, t + current, price + max(0, (current // S - 1) // 3) if ordinary else 1


class GroupTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def analyze(self, rows, fields=True, **kwargs):
        path = self.root / "3.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["stock_id", "time", "last_price"] if fields else ["stock_id", "time"])
            for stock, t, value in reversed(rows):
                writer.writerow([stock, BASE.stamp(t)] + ([value] if fields else []))
        with redirect_stdout(io.StringIO()):
            stocks = scan.run(path, self.root, chunk_size=1000, **kwargs)
        return stocks.set_index("stock_id")

    def table(self, name):
        return pd.read_csv(self.root / f"{name}.csv")

    def test_exact_groups_move_together_but_nearby_times_stay_separate(self):
        rows = []
        for i, t in enumerate([7720, 7720, 7920, 7920]):
            rows.extend(feed(600000 + i, t * MS))
        stock = self.analyze(rows, top=1)
        self.assertEqual(stock.group_id.tolist(), [1, 1, 2, 2])
        self.assertEqual(stock.strict_id.tolist(), [1, 1, 2, 2])
        self.assertEqual(self.table("strict_groups").test_same_members.tolist(), [1, 1])
        self.assertTrue(self.table("by_cycle").exact_times.eq(2).all())
        self.assertEqual(stock.test_any.tolist(), [234] * 4)
        self.assertEqual(stock.test_exact.tolist(), [234] * 4)
        self.assertEqual(stock.gap_0ms.tolist(), [0] * 4)
        self.assertEqual(stock.gap_1000ms.tolist(), [233] * 4)
        groups = self.table("groups")
        self.assertEqual(groups.test_perfect_cycles.tolist(), [234, 234])
        self.assertEqual(groups.test_raw_equal.tolist(), [234, 234])
        self.assertEqual(self.table("exact_sets").shape[0], 2)
        detail = self.table("top_snapshots")
        self.assertEqual((len(detail), detail.candidate_time.sum()), (474 * 11, 474))
        self.assertEqual(len(self.table("by_time")), 474 * 2)

    def test_time_only_extra_duplicates_and_ordinary_grid(self):
        rows = list(feed(1, 8 * S)) + list(feed(2, 8 * S))
        start, end = BASE.SESSIONS["am"]
        for t in range(start, end, P):
            for stock in [3, 4]:
                rows.extend((stock, t + k * S, 0) for k in range(1, 30, 3))
            rows.append((3, t + 7 * S, 0))
        stock = self.analyze([r for r in rows if r[1] < end], fields=False)
        self.assertEqual(stock.loc[1, "group_id"], stock.loc[2, "group_id"])
        self.assertEqual(stock.loc[1, "test_events"], 120)
        self.assertEqual(stock.loc[3, "test_events"], 120)
        self.assertEqual(stock.loc[3, "test_rows"], 1320)
        self.assertTrue(pd.isna(stock.loc[4, "group_id"]))
        self.assertEqual(stock.loc[4, "test_events"], 0)
        self.assertEqual(stock.loc[4, "status"], "check_raw")
        self.assertEqual(stock.loc[4, "test_any"], 120)
        self.assertEqual(stock.loc[4, "control_hits"], stock.loc[4, "control_3s"])

    def test_sparse_and_ambiguous_raw_time_matches_are_not_core_members(self):
        a, b = 8 * S, 14 * S
        rows = list(feed(1, a)) + list(feed(2, b))
        rows += list(feed(3, a, fraction=3, ordinary=False))
        rows += list(feed(4, a, ordinary=False)) + list(feed(4, b, ordinary=False))
        stock = self.analyze(rows)
        self.assertEqual(stock.loc[3, "status"], "check_raw")
        self.assertEqual(stock.loc[3, "suggestion"], stock.loc[1, "group_id"])
        self.assertEqual(stock.loc[3, "test_raw_missing"], 156)
        self.assertEqual(stock.loc[4, "status"], "ambiguous")
        self.assertTrue(pd.isna(stock.loc[4, "suggestion"]))

    def test_changed_test_membership_is_not_used_to_refit(self):
        a, b = 8 * S, 14 * S
        rows = list(feed(1, a)) + list(feed(2, a, change_to=b)) + list(feed(3, b))
        stock = self.analyze(rows)
        self.assertEqual(stock.group_id.tolist(), [1, 1, 2])
        self.assertEqual(self.table("strict_groups").test_same_members.tolist(), [0, 0])
        self.assertEqual(stock.loc[2, "test_any"], 0)
        groups = self.table("groups")
        self.assertEqual(groups.train_same.tolist(), [240, 240])
        self.assertEqual(groups.test_same.tolist(), [0, 0])
        self.assertEqual(groups.test_times.tolist(), [468, 234])
        self.assertEqual(groups.test_perfect_cycles.tolist(), [0, 0])
        self.assertTrue(groups.first_difference.notna().all())

    def test_one_missed_candidate_splits_only_the_literal_sequences(self):
        rows = list(feed(1, 8 * S))
        missed = BASE.SESSIONS["am"][0] + 8 * S
        rows.extend(row for row in feed(2, 8 * S) if row[1] != missed)
        stock = self.analyze(rows)
        self.assertEqual(stock.strict_id.tolist(), [1, 2])
        self.assertEqual(stock.group_id.tolist(), [1, 1])
        self.assertEqual(stock.loc[2, "train_exact"], 239)
        self.assertEqual(self.table("groups").iloc[0].test_perfect_cycles, 234)

    def test_one_nanosecond_separation_and_no_transitive_chaining(self):
        a = np.arange(100, dtype=np.int64) * P
        raw = [a, a + 1, np.r_[a[:10], a[10:] + 1]]
        _, votes, _ = scan.incidence(raw, raw)
        self.assertEqual((votes.T @ votes).toarray()[0, 1], 0)
        shared = np.array([[100, 91, 82], [91, 100, 91], [82, 91, 100]])
        groups, _ = scan.fit_groups([dict(train_single=100)] * 3, shared, 100, .9, 20)
        self.assertFalse(any(0 in g and 2 in g for g in groups))

    def test_cutoffs_missing_and_phase_wrap(self):
        gaps = np.array([P, P + S, P - 1500 * MS, P + 2 * S, P - 2 * S - 1, 2 * P])
        stats = scan.period_stats(np.array([0]), np.r_[0, gaps.cumsum()], 0, 9)
        self.assertEqual([stats[f"gap_{ms}ms"] for ms in (0, 1000, 1500, 2000)], [1, 2, 3, 4])
        stats = scan.period_stats(np.array([P - MS]), np.array([MS, P + MS]), 0, 2)
        self.assertEqual(stats["fixed_1000ms"], 1)

    def test_direct_updates_no_state_or_candidates_and_end_censoring(self):
        start, end = BASE.SESSIONS["pm"]
        updates = self.root / "ticks.csv"
        updates.write_text("stock_id,time\n1,13:00:00\n1,13:00:04\n1,14:56:59\n2,13:00:00\n")
        rows = [(1, t, 0) for t in range(start + 3 * S, end, 3 * S) if t != start + 6 * S]
        stocks = self.analyze(rows, fields=False, updates=updates, session="pm")
        self.assertEqual(stocks.updates.sum(), 0)  # first half is training, tail incomplete
        updates.write_text("stock_id,time\n1,14:00:00\n1,14:00:04\n1,14:56:59\n2,14:00:00\n")
        rows = [(i, t, price) for i, t, price in rows if t != start + 3606 * S]
        stocks = self.analyze(rows, fields=False, updates=updates, session="pm")
        self.assertEqual(stocks.updates.sum(), 3)
        self.assertEqual(stocks.update_windows.sum(), 4)
        # 14:00:03 and 14:56:57 are in the same windows, before the updates.
        self.assertEqual(stocks.update_empty.sum(), 1)
        self.assertEqual(stocks.update_early.sum(), 2)
        self.assertEqual(stocks.within_3s.sum(), 1)
        self.assertEqual(stocks.within_3s_without_candidates.sum(), 1)
        self.assertTrue(self.table("groups").empty)
        self.assertTrue(self.table("by_time").empty)


if __name__ == "__main__":
    unittest.main()
