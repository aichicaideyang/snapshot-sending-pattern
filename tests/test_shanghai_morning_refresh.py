"""Exercise rolling clocks, choice margins and original-row accounting in script 93."""

import csv
import importlib
import io
import itertools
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
    m = importlib.import_module("93_shanghai_morning_refresh")
finally:
    sys.path.pop(0)

OPEN, CLOSE, MS = m.OPEN, m.CLOSE, m.MS


def series(start_ms, step_ms):
    return list(range(OPEN + start_ms * MS, CLOSE, step_ms * MS))


def classify(times, settings=m.Settings()):
    t, n = np.unique(times, return_counts=True)
    t, n = t.tolist(), n.tolist()
    fit = m.infer(t, n, settings)
    return [x for x, chosen in zip(t, fit.full) if chosen], m.assess(t, n, fit, settings), fit


class MorningTests(unittest.TestCase):
    def test_active_earlier_or_later_and_slightly_short_regular_gap(self):
        regular = series(1310, 3000)
        regular[50] -= 10 * MS
        for ms in (7110, 7720):
            full = series(ms, 30000)
            chosen, reasons, _ = classify(regular + full)
            self.assertEqual(chosen, full)
            self.assertFalse(reasons)
        _, rows, out = self.run_feed([(1, x) for x in regular + full])
        pairs = pd.read_csv(out / "pairs.csv.gz")
        self.assertEqual(pairs[pairs.gap_ms == 2990].decision.tolist(), ["both_regular"])
        self.assertIn("left_full", pairs.decision.values)
        self.assertIn("right_full", pairs.decision.values)
        self.assertTrue((pairs.gap_ms < 3000).all())
        self.assertEqual(rows.loc[1, "close_pairs"], len(pairs))

    def test_rolling_clocks_can_drift_far_from_the_initial_phase(self):
        regular = series(1310, 3000)
        full = series(7720, 30500)
        self.assertEqual(len(full), 236)
        self.assertGreater(full[-1] - full[0] - 235 * m.PERIOD, 100 * m.SECOND)
        chosen, reasons, _ = classify(regular + full)
        self.assertEqual(chosen, full)
        self.assertFalse(reasons)
        # The fourth regular neighbor is 1.6s past a fixed grid. Each
        # individual step still has nonzero support.
        t = series(0, 3400)[:5]
        left, right = m.context(t, m.Settings())
        self.assertAlmostEqual(left[4], sum(.5 ** k for k in range(1, 5)) / 4)
        self.assertAlmostEqual(left[4], right[0])

    def test_sparse_and_full_only_need_no_regular_seed(self):
        full = series(7720, 30400)
        for extra in ([], series(22000, 300000)):
            chosen, reasons, _ = classify(full + extra)
            self.assertEqual(chosen, full)
            self.assertFalse(reasons)

    def test_near_ties_and_indistinguishable_thirty_second_tracks(self):
        _, reasons, _ = classify(series(1310, 3000) + series(7311, 30000))
        self.assertIn("alternative", reasons)
        _, reasons, fit = classify(series(7000, 30000) + series(14000, 30000), m.Settings(margin=0))
        self.assertIn("alternative", reasons)
        self.assertTrue(all(abs(g) < 1e-9 for g in fit.margins))

    def test_cannot_fill_missing_round_with_a_regular_print(self):
        full = series(7720, 30000)
        del full[51]
        _, reasons, _ = classify(full)
        self.assertIn("break", reasons)
        _, reasons, _ = classify(series(1310, 3000) + full)
        self.assertIn("regular_fit", reasons)
        _, reasons, _ = classify(series(1310, 3000))
        self.assertIn("regular_only", reasons)

    def test_weak_extra_opening_or_closing_print_stays_under_review(self):
        # Both extra isolated rows have one weak 30s link (27.518s / 27.717s).
        for t in ([OPEN + 213 * MS] + series(27731, 30000),
                  series(2106, 30000) + [CLOSE - 177 * MS]):
            _, reasons, fit = classify(t)
            self.assertIn("edge", reasons)
            _, _, relaxed = classify(t, m.Settings(edge_margin=0))
            self.assertEqual(fit.full, relaxed.full)

    def test_full_gap_limits_and_overfull_timestamp(self):
        for step in (27000, 33000):
            t = series(1000, step)
            _, _, fit = classify(t)
            self.assertFalse(fit.breaks)
        _, reasons, _ = classify(series(1000, 33001))
        self.assertIn("break", reasons)
        full = series(7000, 30000)
        _, reasons, _ = classify(full + [full[5], full[5]])
        self.assertIn("many", reasons)

    def test_path_and_all_change_margins_match_exhaustive_search(self):
        # Independent enumeration of every labeling on short overlapping runs.
        for offsets in ([1000, 3900, 4000, 7000, 10000, 31700, 34100, 37100],
                        [500, 3500, 6500, 27500, 30500, 33500, 36500, 58000, 61000],
                        [0, 3000, 6200, 29000, 32100, 35000, 59000, 62000]):
            t = [OPEN + x * MS for x in offsets]
            fit = m.infer(t, [1] * len(t))
            self.assertFalse(fit.breaks)
            candidates = []
            for bits in itertools.product((False, True), repeat=len(t)):
                f = [x for x, b in zip(offsets, bits) if b]
                r = [x for x, b in zip(offsets, bits) if not b]
                if not f or f[0] > 33000 or offsets[-1] - f[-1] > 33000:
                    continue
                if any(b - a < 2200 for a, b in zip(r, r[1:])):
                    continue
                if any(abs(b - a - 30000) > 3000 for a, b in zip(f, f[1:])):
                    continue
                score = sum(1 - abs(b - a - 30000) / 3000 for a, b in zip(f, f[1:]))
                score += .5 * sum(max(0, 1 - abs(b - a - 3000) / 800) for a, b in zip(r, r[1:]))
                score -= .5 * sum(fit.left[i] + fit.right[i] for i, bit in enumerate(bits) if bit)
                candidates.append((score, bits))
            best = max(score for score, bits in candidates)
            actual = next(score for score, bits in candidates if list(bits) == fit.full)
            self.assertAlmostEqual(actual, best)
            for i, selected in enumerate(fit.full):
                other = max((s for s, bits in candidates if bits[i] != selected), default=-float("inf"))
                self.assertAlmostEqual(fit.margins[i], best - other)

    def run_feed(self, rows, stock=None):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        path = root / "3.csv"
        source = rows[::-1]
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["stock_id", "time"])
            w.writerows([s, m.stamp(t).replace(":", ".")] for s, t in source)
        with redirect_stdout(io.StringIO()):
            out = m.run(path, root / "trial", stock=stock, chunk_size=87)
        labels = pd.read_csv(out / "labels.csv.gz")
        summary = pd.read_csv(out / "by_stock.csv").set_index("stock_id")
        expected = {i: (s, t) for i, (s, t) in enumerate(source, 2)
                    if OPEN <= t < CLOSE and (stock is None or stock == s)}
        self.assertEqual(sorted(labels.csv_record), list(expected))
        for row in labels.itertuples():
            self.assertEqual((row.stock_id, m.A.V.S.BASE.parse_ns(row.time)), expected[row.csv_record])
            self.assertEqual(row.session, "am")
        pending = pd.read_csv(out / "unresolved_stocks.csv")
        self.assertEqual(set(pending.stock_id), set(summary.index[summary.solved == 0]))
        return labels, summary, out

    def test_morning_only_preserves_duplicate_records_and_review_scope(self):
        rows = [(1, t) for t in series(1310, 3000) + series(7310, 30000)]
        rows += [(2, OPEN - 1), (2, CLOSE), (1, CLOSE + 1), (3, OPEN + 123)]
        rows += [(1, m.A.SESSIONS["pm"][0] + i * m.STEP) for i in range(30)]
        labels, summary, out = self.run_feed(rows)
        self.assertEqual(summary.solved.tolist(), [1, 0, 0])
        self.assertEqual(summary.record_solved.tolist(), [0, 0, 0])
        self.assertEqual(summary.loc[2, "reason"], "no_am")
        self.assertEqual(summary.loc[1, "clear_full"], 240)
        self.assertEqual((labels.proposal == "same_time").sum(), 480)
        self.assertEqual((labels.label == "uncertain").sum(), 481)
        self.assertIn("股票 2", (out / "unresolved.txt").read_text())
        self.assertIn("股票 3", (out / "unresolved.txt").read_text())
        full = pd.read_csv(out / "full_times.csv")
        self.assertEqual((full.stock_solved == 1).sum(), 240)
        one, _, _ = self.run_feed(rows, stock=3)
        self.assertEqual(one.csv_record.tolist(), labels[labels.stock_id == 3].csv_record.tolist())

    def test_earlier_labels_are_ignored_including_wrong_session_names(self):
        _, _, out = self.run_feed([(1, x) for x in series(7720, 30000) + series(1310, 3000)])
        cached = pd.read_csv(out / "labels.csv.gz")
        cached["label"] = "outside"
        cached["session"] = "pm"
        path = out.parent / "labels.csv.gz"
        cached.iloc[::-1].to_csv(path, index=False)
        with redirect_stdout(io.StringIO()):
            other = m.run(path, out.parent / "replayed", chunk_size=90)
        for filename in ("by_stock.csv", "full_times.csv", "review.csv", "diagnosis.txt"):
            self.assertEqual((out / filename).read_bytes(), (other / filename).read_bytes())

    def test_outside_only_and_bad_settings(self):
        labels, rows, _ = self.run_feed([(9, CLOSE)])
        self.assertTrue(labels.empty)
        self.assertEqual(rows.loc[9, "reason"], "no_am")
        for kwargs in ({"margin": -1}, {"regular_ms": 1500}, {"neighbors": 0}, {"full_ms": 0}):
            with self.assertRaises(ValueError):
                m.Settings(**kwargs)


if __name__ == "__main__":
    unittest.main()
