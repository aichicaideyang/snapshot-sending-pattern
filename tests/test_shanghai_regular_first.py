"""Check script 92 against raw row identities and exhaustive small timing examples."""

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
    audit = importlib.import_module("92_shanghai_regular_first")
    previous = importlib.import_module("90_shanghai_row_audit")
finally:
    sys.path.pop(0)

AM, PM = [start for start, _ in audit.SESSIONS.values()]
MS = audit.MS
TOL, GAP = 800 * MS, 6000 * MS


def stream(start=AM, rounds=3, regular=1000, full=8500, missing=()):
    t = [start + regular * MS + i * audit.STEP for i in range(10 * rounds) if i not in missing]
    t.extend(start + full * MS + i * audit.PERIOD for i in range(rounds))
    return sorted(t)


class RegularFirstTests(unittest.TestCase):
    def test_inclusive_window_and_jump_over_empty_slots(self):
        for offset in [-TOL, TOL]:
            self.assertEqual(audit.successor([0, audit.STEP + offset], 0, TOL), (1, audit.STEP, 1, 2))
        t = [0, audit.STEP - TOL - 1, audit.STEP + TOL + 1, 9 * audit.STEP + 1]
        self.assertEqual(audit.successor(t, 0, TOL), (3, 9 * audit.STEP, 3, 4))
        self.assertIsNone(audit.successor(t[:-1], 0, TOL))

    def test_choose_nearest_then_predict_from_observation_not_initial_phase(self):
        t = [0, 2400, 3500, 7100, 10100, 13100, 16100]
        path, _, _ = audit.walk([x * MS for x in t], TOL)
        self.assertEqual(path[1], (2, 3000 * MS, 1, 3))
        self.assertEqual(path[2], (3, 6500 * MS, 3, 4))

    def test_first_record_can_be_full_and_full_drift_does_not_change_walk(self):
        t = stream(regular=1800, full=300)
        t[t.index(AM + 30300 * MS)] += 3000 * MS
        t.sort()
        a = audit.classify(t, TOL, GAP)
        self.assertEqual(a.full, [0, 12, 22])
        self.assertEqual(a.bad_gaps, 0)
        strict = audit.classify(t, TOL, 100 * MS)
        self.assertEqual(strict.bad_gaps, 2)
        self.assertEqual(strict.path, a.path)

    def test_symmetric_wrong_choice_and_known_ambiguous_swap(self):
        t = stream(missing=(12,), full=7500)
        i = t.index(AM + 37500 * MS)
        a = audit.classify(t, TOL, GAP)
        self.assertIn(i, a.chosen & a.backward)
        self.assertIn("either", a.flags[i])
        self.assertEqual(a.bad_gaps, 1)
        # Even a complete regular stream can give the wrong nearest print.
        t = stream(regular=1320, full=7330)
        r = t.index(AM + 7320 * MS)
        t[r] -= 20 * MS
        a = audit.classify(t, TOL, GAP)
        self.assertIn(r + 1, a.chosen & a.backward)
        self.assertIn(r, a.full)
        self.assertEqual(a.swaps[r], [r + 1])
        self.assertEqual(a.swaps[r + 1], [r])
        self.assertEqual(a.options[r:r + 2], [audit.EITHER, audit.EITHER])
        self.assertEqual(a.bad_gaps, 0)

    def test_ties_and_conflicting_records_are_not_forced(self):
        a = audit.classify([x * MS for x in [1000, 4000, 6700, 7300, 10000, 13000, 16000]], TOL, GAP)
        for i in (2, 3):
            self.assertIn("tie", a.flags[i])
            self.assertIn("direction", a.flags[i])
        b = audit.classify([x * MS for x in [0, 3000, 6000, 6200, 6400, 9100, 12100]], TOL, GAP)
        self.assertEqual(b.breaks, [4])
        self.assertTrue(all("break" in b.flags[i] for i in (3, 4)))

    def test_timing_paths_match_exhaustive_two_label_assignments(self):
        # Independent small-case oracle, including skipped slots, boundaries and duplicates.
        rng = np.random.default_rng(92)
        for _ in range(80):
            t = sorted(int(x) * MS for x in rng.choice(
                [0, 100, 2200, 3000, 3800, 6000, 8100, 24000, 27000, 30000, 36000, 39000, 61000], 7))
            options, breaks = audit.timing_options(t, TOL, GAP)
            expected = [0] * len(t)
            for roles in itertools.product((audit.REGULAR, audit.FULL), repeat=len(t)):
                regular = [x for x, role in zip(t, roles) if role == audit.REGULAR]
                full = [x for x, role in zip(t, roles) if role == audit.FULL]
                if any(not any(abs(b - a - k * audit.STEP) <= TOL for k in range(1, 23))
                       for a, b in zip(regular, regular[1:])):
                    continue
                if any(abs(b - a - audit.PERIOD) > GAP for a, b in zip(full, full[1:])):
                    continue
                edges = [t[0], *full, t[-1]]
                if max(b - a for a, b in zip(edges, edges[1:])) > audit.PERIOD + GAP:
                    continue
                expected = [x | y for x, y in zip(expected, roles)]
            if any(expected):
                self.assertFalse(breaks)
                self.assertEqual(options, expected)
            else:
                self.assertTrue(breaks)

    def run_feed(self, rows, stock=None, compare_90=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        path = root / "3.csv"
        original = list(reversed(rows))
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["stock_id", "time"])
            writer.writerows([s, audit.stamp(t).replace(":", ".")] for s, t in original)
        with redirect_stdout(io.StringIO()):
            out = audit.run(path, root / "raw", stock=stock, chunk_size=31)
            if compare_90:
                prior = previous.run(path, root / "prior", chunk_size=19)
                cached = audit.run(prior / "labels.csv.gz", root / "cached", stock=stock, chunk_size=23)
                for f in out.iterdir():
                    if f.name != "labels.csv.gz":
                        self.assertEqual(f.read_bytes(), (cached / f.name).read_bytes())
                pd.testing.assert_frame_equal(pd.read_csv(out / "labels.csv.gz"),
                                              pd.read_csv(cached / "labels.csv.gz"))
        labels = pd.read_csv(out / "labels.csv.gz", keep_default_na=False)
        summary = pd.read_csv(out / "by_stock.csv")
        expected = {i: (s, t) for i, (s, t) in enumerate(original, 2) if stock is None or s == stock}
        self.assertEqual(sorted(labels.csv_record), list(expected))
        for r in labels.itertuples():
            self.assertEqual((r.stock_id, audit.V.S.BASE.parse_ns(r.time)), expected[r.csv_record])
        for part in ("am", "pm"):
            review = pd.read_csv(out / f"{part}_review.csv", keep_default_na=False)
            pending = labels[(labels.session == part) & (labels.label == "uncertain")]
            self.assertEqual(review.csv_record.tolist(), pending.csv_record.tolist())
            self.assertTrue(review.reason_cn.ne("").all())
        for s in summary.itertuples():
            self.assertEqual(s.rows, s.regular + s.full + s.no_seed_rows)
            self.assertEqual(s.rows, s.regular_unflagged + s.full_unflagged + s.review_rows)
        return labels, summary, out

    def test_full_sessions_reset_across_lunch_and_keep_outside_rows(self):
        rows = [(1, t) for t in stream(AM, 240) + stream(PM, 234, regular=2000, full=9500)]
        rows.extend([(1, AM - 1), (1, audit.SESSIONS["am"][1]), (2, audit.SESSIONS["pm"][1])])
        labels, summary, _ = self.run_feed(rows)
        self.assertEqual(summary.seed.tolist(), ["09:30:01.000", "13:00:02.000"])
        self.assertEqual(summary.full.tolist(), [240, 234])
        self.assertEqual(summary.passed.tolist(), [1, 1])
        self.assertEqual(labels.label.value_counts().to_dict(), {"regular": 4740, "full": 474, "outside": 3})

    def test_duplicates_no_seed_and_reusing_original_record_numbers_from_90(self):
        rows = [(5, t) for t in stream(full=7000)]
        rows.extend((6, AM + i * audit.PERIOD + 123) for i in range(3))
        labels, _, out = self.run_feed(rows, compare_90=True)
        duplicate = labels[labels.review.str.contains("same_time")]
        self.assertEqual(len(duplicate), 6)
        self.assertTrue(duplicate.label.eq("uncertain").all())
        sparse = labels[labels.stock_id == 6]
        self.assertTrue(sparse.proposal.eq("uncertain").all())
        self.assertTrue(sparse.review.str.contains("no_seed").all())
        self.assertEqual(set(pd.read_csv(out / "review_stocks.csv").stock_id), {5, 6})
        one, _, _ = self.run_feed(rows, stock=6)
        self.assertEqual(one.csv_record.tolist(), sparse.csv_record.tolist())

    def test_examples_and_row_details_explain_ambiguous_matches(self):
        t = stream(regular=1320, full=7330)
        t[t.index(AM + 7320 * MS)] -= 20 * MS
        labels, _, out = self.run_feed([(3, time) for time in t])
        by_time = labels.set_index("time")
        full = by_time.loc["09:30:07.330"]
        regular = by_time.loc["09:30:07.300"]
        self.assertEqual((full.proposal, full.reverse, full.label), ("regular", "regular", "uncertain"))
        self.assertEqual((full.target, float(full.error_ms)), ("09:30:07.320", 10.0))
        self.assertEqual(int(regular.chosen_record), full.csv_record)
        self.assertEqual(int(full.swap_records), regular.csv_record)
        example = (out / "examples.txt").read_text()
        for stamp in ("09:30:07.330", "09:30:07.300", "09:30:07.320"):
            self.assertIn(stamp, example)

    def test_outside_only_and_invalid_tolerance(self):
        labels, summary, out = self.run_feed([(7, AM - 1)])
        self.assertTrue(summary.empty)
        self.assertEqual(labels.label.tolist(), ["outside"])
        self.assertIn("无记录", (out / "diagnosis.txt").read_text())
        with self.assertRaises(ValueError):
            audit.run(Path("unused.csv"), tol_ms=1500)


if __name__ == "__main__":
    unittest.main()
