"""Both refresh clocks must agree before a Shanghai stock pair can stay together."""

import csv
import importlib
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


SCRIPTS = Path(__file__).resolve().parents[1] / "08_continuous_group_scan"
sys.path.insert(0, str(SCRIPTS))
try:
    reg = importlib.import_module("88_shanghai_regular_groups")
finally:
    sys.path.pop(0)

S, MS = reg.S, reg.MS


def make_feed(path, sparse=False, switch=False):
    """Common full refresh, two regular clocks, one occasional non-update."""
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stock_id", "time", "clock"])
        for part, (lo, _) in S.BASE.SESSIONS.items():
            for k in range(24):
                base = lo + k * S.PERIOD
                for j in range(10):
                    for stock in (1, 2, 3, 4):
                        if stock == 4 and j == 7:
                            continue
                        late = stock > 2
                        if switch and part == "pm":
                            late = stock % 2
                        jitter = (j % 3) * 10 + (stock % 2) * 10
                        t = base + j * S.STEP + (310 + jitter + 1000 * late) * MS
                        w.writerow([stock, S.stamp(t), t + stock])
                seq = [1, 2, 3, 4]
                if part == "pm":
                    seq = ([1, 2, 3, 4], [3, 4, 1, 2], [1, 3, 2, 4], [2, 1, 3, 4])[k % 4]
                t = base + 2200 * MS
                for i, stock in enumerate(seq + ([5] if sparse else [])):
                    w.writerow([stock, S.stamp(t), t + i])


class RegularGroupTests(unittest.TestCase):
    def test_missing_updates_half_period_and_boundary_jitter(self):
        a = np.array([2990, 5990, 8990, 11990]) * MS
        b = np.array([3010, 9010, 12010]) * MS
        errors = reg.paired_errors(a, b, S.STEP)
        self.assertEqual(errors.tolist(), [20 * MS] * 3)
        self.assertEqual(reg.paired_errors(a, b[:1], S.STEP).tolist(), [20 * MS])
        self.assertFalse(len(reg.paired_errors(a, S.EMPTY, S.STEP)))
        half = reg.paired_errors(a, a + S.STEP // 2, S.STEP)
        self.assertTrue(len(half) >= 3)
        self.assertTrue((half == S.STEP // 2).all())

    def test_group_guard_excludes_regular_near_a_full_refresh_even_if_not_selected(self):
        feed = SimpleNamespace(tracks={1: np.array([1000 * MS]), 2: np.array([1000 * MS]), 3: S.EMPTY},
                               time=np.array([300, 1700, 6000, 9000, 12000]) * MS,
                               hits=np.array([4, 4, 1, 4, 4]), signal=np.zeros(5, dtype=int),
                               full=np.array([False, False, False, True, False]))
        index = SimpleNamespace(feed=feed, raw={3: np.arange(5)})
        self.assertEqual(reg.regular_tracks(index, (1, 2, 3), 700 * MS)[3].tolist(), [12000 * MS])

    def test_no_chaining_and_no_held_out_assignment(self):
        rows = []
        for a, b in combinations(range(1, 6), 2):
            rows.append(dict(parent_id=1, stock_a=a, stock_b=b, train_common=3 if b == 5 else 20,
                             train_full_common=20, train_full_hits=0 if b == 4 else 20,
                             train_20ms=0 if (a, b) == (1, 3) else (3 if b == 5 else 20),
                             test_common=100, test_20ms=100))
        frame = pd.DataFrame(rows)
        parents = {1: ((5, 4, 3, 2, 1), 1, True)}
        child, assigned = reg.partition(parents, frame, 20, 20, .9)
        self.assertEqual(len(child), 1)
        self.assertEqual(len(assigned), 2)
        self.assertIn(2, assigned)
        self.assertNotIn(4, assigned)
        self.assertNotIn(5, assigned)
        frame["test_20ms"] = 0
        self.assertEqual(reg.partition(parents, frame.iloc[::-1], 20, 20, .9), (child, assigned))

    def run_one(self, root, sparse=False, switch=False, **kwargs):
        path = root / "3.csv"
        make_feed(path, sparse, switch)
        with redirect_stdout(io.StringIO()):
            S.run(path, root / "83", windows=[20])
            return reg.run(path, root / "83/20ms", root / "88", **kwargs)

    def test_same_full_time_splits_and_real_reordering_survives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self.run_one(root)
            groups = pd.read_csv(folder / "groups.csv")
            self.assertEqual(groups.template.tolist(), ["1|2", "3|4"])
            self.assertEqual(groups.template_hits.tolist(), [24, 24])
            pairs = pd.read_csv(folder / "pairs.csv")
            self.assertEqual(pairs.relation.value_counts().to_dict(), {"split": 4, "kept": 2})
            self.assertTrue((pairs.test_full_hits == 24).all())
            self.assertTrue((pairs.loc[pairs.relation == "split", "test_20ms"] == 0).all())
            self.assertEqual(pairs.loc[pairs.relation == "kept", "reversed"].sum(), 6)
            original = pd.read_csv(folder / "by_parent.csv").iloc[0]
            self.assertEqual((original.raw_bad, original.raw_fixed), (18, 12))
            self.assertEqual((original.phase_bad, original.phase_fixed), (18, 12))
            checks = pd.read_csv(folder / "span_700ms/by_group.csv")
            self.assertEqual(checks.loc[checks.part == "test", "mismatch"].sum(), 6)
            with redirect_stdout(io.StringIO()):
                view = reg.ORDER.run(folder / "span_700ms", folder, root / "87", 1)
            self.assertTrue((view / "orders.html").is_file())
            self.assertEqual(pd.read_csv(view / "orders.csv").shape[0], 48)
            trial = pd.read_csv(folder.parent / "sensitivity.csv").set_index("regular_ms")
            self.assertEqual((trial.loc[0, "groups"], trial.loc[20, "groups"]), (0, 2))

    def test_sparse_stock_stays_pending_and_cannot_inflate_the_order_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = self.run_one(Path(tmp), sparse=True)
            stocks = pd.read_csv(folder / "by_stock.csv").set_index("stock_id")
            self.assertEqual(stocks.loc[5, "status"], "few_regular")
            self.assertTrue(pd.isna(stocks.loc[5, "group_id"]))
            row = pd.read_csv(folder / "by_parent.csv").iloc[0]
            self.assertEqual((row.raw_bad, row.raw_partial, row.raw_fixed), (18, 18, 0))
            self.assertEqual((row.raw_subset_bad, row.raw_subset_fixed), (18, 12))

    def test_dropping_the_only_inverted_stock_does_not_count_as_fixed(self):
        stats = dict(raw_bad=0, raw_partial=0, raw_subset_bad=0, raw_subset_fixed=0)
        reg.check_split([5, 1, 2, 3, 4], {1: (1, 2), 2: (3, 4)}, {1: 1, 2: 1, 3: 2, 4: 2},
                        stats, "raw")
        self.assertEqual(stats, dict(raw_bad=1, raw_partial=1, raw_subset_bad=0, raw_subset_fixed=0))

    def test_validation_clocks_cannot_move_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = self.run_one(Path(tmp), switch=True)
            self.assertEqual(pd.read_csv(folder / "groups.csv").template.tolist(), ["1|2", "3|4"])
            pairs = pd.read_csv(folder / "pairs.csv")
            kept = pairs[pairs.relation == "kept"]
            self.assertTrue((kept.test_result == "different_regular").all())

    def test_no_supported_pairs_still_writes_all_stocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = self.run_one(Path(tmp), regular_ms=0)
            self.assertTrue(pd.read_csv(folder / "groups.csv").empty)
            self.assertEqual(len(pd.read_csv(folder / "by_stock.csv")), 4)
            self.assertFalse((folder / "span_700ms/by_group.csv").exists())


if __name__ == "__main__":
    unittest.main()
