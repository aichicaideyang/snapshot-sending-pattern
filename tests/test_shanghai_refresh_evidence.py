"""Blind half-group predictions, timing spreads and interleaving controls."""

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
    checks = importlib.import_module("86_shanghai_refresh_evidence")
finally:
    sys.path.pop(0)

MS, PERIOD = checks.MS, checks.PERIOD
START = checks.S.BASE.SESSIONS["pm"][0]


def market(cycles=8, omit=None, lag=200, interleave=True):
    """7 always prints normally at group one's first time and refreshes with group two."""
    rows = []
    for k in range(cycles):
        base = START + k * PERIOD
        for j in range(10):
            for s in range(1, 13):
                t = base + (3000 * j + (310 if s == 7 else 1250)) * MS
                if s == 7 and j == 0 and interleave:
                    continue
                rows.append((s, t))
        for s in range(1, 7):
            if s == 3 and interleave:
                rows.append((7, base + 310 * MS))
            if omit != (s, k):
                rows.append((s, base + (310 + (s % 2 == 0) * lag) * MS))
        for s in range(7, 13):
            rows.append((s, base + 13850 * MS))
    return rows


def run_sample(rows, root, **kwargs):
    source = root / "20ms"
    source.mkdir()
    (source / "groups.csv").write_text(
        "group_id,size,template,template_hits\n1,6,1|2|3|4|5|6,5\n2,6,7|8|9|10|11|12,5\n")
    path = root / "3.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["stock_id", "time", "clock"])
        for i, (s, t) in reversed(list(enumerate(rows))):
            writer.writerow([s, checks.stamp(t), 2 ** 53 + i])
    with redirect_stdout(io.StringIO()):
        return checks.run(path, source, root / "out", chunk_size=93, **kwargs)


class EvidenceTests(unittest.TestCase):
    def test_time_shift_and_ordinary_outsider(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counts = run_sample(market(), root)
            self.assertEqual(counts["paired"], 16)
            self.assertEqual(counts["local_150"], 8)
            self.assertEqual(counts["local_200"], 16)
            self.assertEqual(counts["arrival_regular"], 8)
            self.assertEqual(counts["time_regular"], 8)
            self.assertEqual(counts["shared_regular"], 8)
            self.assertEqual(counts["evaluated"], 96)
            self.assertEqual(counts["actual_n"] * 2, counts["control_n"])
            self.assertGreater(counts["actual_signal"], 0)
            self.assertEqual(counts["control_signal"], 0)
            labels = pd.read_csv(root / "out/labels.csv.gz")
            self.assertEqual(len(labels), len(market()))
            self.assertEqual(labels.loc[labels.stock_id == 7, "label"].value_counts()["full"], 8)
            self.assertEqual(labels.loc[labels.stock_id == 7, "label"].value_counts()["regular"], 80)
            rounds = pd.read_csv(root / "out/rounds.csv")
            self.assertTrue(rounds[rounds.group_id == 1].spread_ms.eq(200).all())

    def test_full_print_may_be_missing_but_never_predicts_itself(self):
        rows = market(omit=(2, 4))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            totals = run_sample(rows, root, labels=False)
            self.assertEqual(totals["missing"], 1)
            self.assertEqual(totals["local_200"], 15)
            miss = pd.read_csv(root / "out/review.csv")
            self.assertEqual(miss.loc[miss.reason == "missing", "stock_id"].tolist(), [2])
        def events_for_odd(data):
            frame = pd.DataFrame(data, columns=["stock_id", "ns"])
            d = checks.Data(frame, (START, START + 8 * PERIOD))
            ev, _ = checks.anchors(d, [1, 3, 5], 300 * MS, 2000 * MS)
            return [e.center for e in ev]
        self.assertEqual(events_for_odd(rows), events_for_odd([r for r in rows if r[0] % 2]))

    def test_timing_overlap_alone_is_not_arrival_interleaving(self):
        with tempfile.TemporaryDirectory() as tmp:
            counts = run_sample(market(interleave=False), Path(tmp), labels=False)
            self.assertEqual(counts["time_regular"], 8)
            self.assertEqual(counts["arrival_regular"], 0)
            self.assertEqual(counts["shared_regular"], 0)

    def test_without_another_full_print_an_outsider_stays_uncertain(self):
        rows = [(s, t) for s, t in market() if s != 7 or (t - START) % PERIOD != 13850 * MS]
        with tempfile.TemporaryDirectory() as tmp:
            counts = run_sample(rows, Path(tmp), labels=False)
            self.assertEqual(counts["time_regular"], 0)
            self.assertEqual(counts["arrival_unclear"], 8)
            self.assertEqual(counts["raw_300"], 8)

    def test_ordinary_and_full_print_inside_one_band(self):
        rows = market(lag=30, interleave=False)
        # Stock 1 ordinarily prints at .100 and also has a group print at .310.
        rows = [(s, t - 1150 * MS if s == 1 and (t - START) % checks.STEP == 1250 * MS else t)
                for s, t in rows]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counts = run_sample(rows, root)
            self.assertEqual(counts["dual"], 8)
            df = pd.read_csv(root / "out/labels.csv.gz")
            subset = df[df.stock_id == 1]
            self.assertEqual(set((subset.loc[subset.label == "full", "time_ns"] - START) % PERIOD), {310 * MS})
            regular = subset[(subset.time_ns - START) % PERIOD == 100 * MS]
            self.assertEqual((regular.label == "regular").sum(), 8)
            tail = subset[subset.time_ns - subset.peer_ns > PERIOD // 2]
            self.assertEqual(tail.label.tolist(), ["uncertain"] * 4)

    def test_same_time_duplicates_unknown_row_and_multiple_times(self):
        data = type("Sample", (), {})()
        data.time = np.array([10, 10, 20, 30, 40])
        data.signal = np.array([checks.S.DOUBLE, checks.S.DOUBLE, checks.S.EXTRA, 0, 0])
        self.assertEqual(checks.decide(data, np.array([0, 1]), None), ("double_time", 0))
        self.assertEqual(checks.decide(data, np.array([0, 1, 2]), None), ("ambiguous", None))
        self.assertEqual(checks.decide(data, np.array([3, 4]), (2, 4)), ("order_only", 3))
        self.assertEqual(checks.decide(data, np.array([3, 4]), None), ("ambiguous", None))
        self.assertEqual(checks.decide(data, np.array([3, 4]), (2, 5)), ("ambiguous", None))

    def test_uninformative_regular_grid_is_not_a_full_refresh(self):
        rows = [(s, START + j * checks.STEP) for s in range(1, 13) for j in range(80)]
        with tempfile.TemporaryDirectory() as tmp:
            c = run_sample(rows, Path(tmp), labels=False)
            self.assertEqual((c["paired"], c["evaluated"]), (0, 0))

    def test_minimum_raw_span_uses_distinct_stocks(self):
        self.assertEqual(checks.raw_span([0, 5, 12, 13, 15], [1, 2, 1, 3, 2], 3), 3)
        self.assertIsNone(checks.raw_span([10, 10, 10], [1, 1, 2], 3))
        self.assertIsNone(checks.raw_span([10, 10, 10, 11], [1, 1, 2, 2], 3))

    def test_disjoint_groups_and_minimum_two_voters(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            (source / "groups.csv").write_text(
                "group_id,size,template,template_hits\n1,4,1|2|3|4,5\n2,4,4|5|6|7,5\n")
            with self.assertRaisesRegex(ValueError, "unshared"):
                checks.rosters(source)


if __name__ == "__main__":
    unittest.main()
