"""Exact full-event matches are independent of ordinary cadence and time rounding."""

import csv
import importlib
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPTS = Path(__file__).resolve().parents[1] / "08_continuous_group_scan"
sys.path.insert(0, str(SCRIPTS))
try:
    fg = importlib.import_module("91_shanghai_full_groups")
finally:
    sys.path.pop(0)

S = fg.S
AM, PM = [start for start, end in fg.SESSIONS.values()]


def prints(stock, start, regular=None, skip=(), shift=0):
    for k in range(6):
        base = start + k * S.PERIOD
        if regular is not None:
            for j in range(10):
                yield stock, base + j * S.STEP + regular * S.MS
        if k not in skip:
            yield stock, base + 8720 * S.MS + (shift if k == 3 else 0)


class FullGroupsTests(unittest.TestCase):
    def run_feed(self, rows, check_labels=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        path = root / "3.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["stock_id", "time"])
            writer.writerows((s, S.stamp(t)) for s, t in reversed(rows))
        with redirect_stdout(io.StringIO()):
            out = fg.run(path, root / "raw", chunk_size=31)
            if check_labels:
                source = fg.A.run(path, root / "90", chunk_size=41)
                other = fg.run(source / "labels.csv.gz", root / "cached", chunk_size=23)
                for file in out.rglob("*"):
                    if file.is_file():
                        self.assertEqual(file.read_bytes(), (other / file.relative_to(out)).read_bytes())
        return out

    def test_different_regular_shifts_and_full_only_names_can_share_one_group(self):
        rows = []
        for start in [AM, PM]:
            for stock, reg in [(1, 1310), (2, 2310), (3, None)]:
                rows.extend(prints(stock, start, reg))
        out = self.run_feed(rows, check_labels=True)
        for part, n in [("am", 6), ("pm", 6), ("day", 12)]:
            groups = pd.read_csv(out / part / "groups.csv")
            self.assertEqual(groups.stock_ids.tolist(), ["1|2|3"])
            self.assertEqual(groups.complete.tolist(), [0])
            self.assertEqual(pd.read_csv(out / part / "rounds.csv").shape[0], n)

    def test_nanosecond_shift_and_one_missing_round_both_split(self):
        rows = []
        for start in (AM, PM):
            rows.extend(prints(1, start))
            rows.extend(prints(2, start))
            rows.extend(prints(3, start, shift=1 if start == PM else 0))
            rows.extend(prints(4, start, skip=(2,) if start == PM else ()))
        out = self.run_feed(rows)
        self.assertEqual(pd.read_csv(out / "am/groups.csv").stock_ids.tolist(), ["1|2|3|4"])
        for part in ("pm", "day"):
            self.assertEqual(pd.read_csv(out / part / "groups.csv").stock_ids.tolist(), ["1|2"])
            review = pd.read_csv(out / part / "differences.csv").set_index("stock_id")
            self.assertEqual(review.loc[3, "peer_minus_stock_ms"], -.000001)
            self.assertEqual(review.loc[4, "first_difference"], "peer_only")
            self.assertEqual(review.loc[4, "peer_only"], 1)

    def test_absent_second_round_can_leave_a_first_round_without_support(self):
        rows = list(prints(1, PM)) + list(prints(4, PM, skip=(1,)))
        out = self.run_feed(rows, check_labels=True)
        diff = pd.read_csv(out / "pm/differences.csv").set_index("stock_id")
        self.assertEqual(diff.loc[4, "peer_only"], 2)
        self.assertEqual(diff.loc[4, "peer_only_stock_candidate"], 1)
        self.assertEqual(diff.loc[4, "peer_time"], "13:00:08.720")

    def test_two_equal_counts_with_different_omissions_do_not_match(self):
        rows = list(prints(1, AM, skip=(2,))) + list(prints(2, AM, skip=(3,)))
        out = self.run_feed(rows)
        self.assertTrue(pd.read_csv(out / "am/groups.csv").empty)
        diff = pd.read_csv(out / "am/differences.csv")
        self.assertEqual(diff.same_time.tolist(), [4, 4])
        self.assertTrue((diff.stock_only == 1).all() and (diff.peer_only == 1).all())

    def test_duplicate_uncertain_times_do_not_fill_a_missing_confirmed_event(self):
        rows = list(prints(1, AM)) + list(prints(2, AM))
        rows.append(rows[-2])
        out = self.run_feed(rows, check_labels=True)
        self.assertTrue(pd.read_csv(out / "am/groups.csv").empty)
        self.assertEqual(pd.read_csv(out / "am/candidate_groups.csv").stock_ids.tolist(), ["1|2"])
        review = pd.read_csv(out / "am/differences.csv").set_index("stock_id")
        self.assertEqual(review.loc[1, "stock_only_peer_candidate"], 1)

    def test_no_full_and_missing_afternoon_are_not_matching_empty_signatures(self):
        rows = [(1, AM - 1), (2, PM), *prints(3, AM), *prints(4, AM)]
        out = self.run_feed(rows, check_labels=True)
        self.assertEqual(pd.read_csv(out / "am/groups.csv").stock_ids.tolist(), ["3|4"])
        self.assertTrue(pd.read_csv(out / "day/groups.csv").empty)
        day = pd.read_csv(out / "day/by_stock.csv")
        self.assertEqual(day.status.tolist(), ["no_full", "no_full", "missing_session", "missing_session"])

    def test_common_gap_and_noon_break_have_different_coverage_meanings(self):
        t = np.concatenate([np.arange(start, end, S.PERIOD) + 123*S.MS
                            for start, end in fg.SESSIONS.values()])
        self.assertEqual(len(t), 474)
        self.assertTrue(fg.complete(t, ("am", "pm")))
        missing = np.delete(t, 42)
        _, groups, _ = fg.exact_groups({1: missing, 2: missing}, ("am", "pm"))
        self.assertEqual(groups[0][2:5], [473, 474, 0])
        t[101] += 2*S.SECOND
        self.assertFalse(fg.complete(t, ("am", "pm")))

    def test_jitter_counts_are_pairwise_and_cannot_chain(self):
        t = AM + np.arange(5) * S.PERIOD + S.SECOND
        tracks = {s: t + s*20*S.MS for s in (1, 2, 3)}
        tracks[4] = t + 700*S.MS
        tracks[5] = np.delete(t, 2)
        ids, groups, _ = fg.exact_groups(tracks, ("am",))
        self.assertFalse(groups)
        counts, _ = fg.pair_diagnostics(tracks, tracks, ids)
        for w in fg.WIDTHS:
            direct = sum(len(a) == len(b) and np.all(abs(a-b) <= w*S.MS)
                         for a, b in combinations(tracks.values(), 2))
            self.assertEqual(counts[w], direct)
        self.assertEqual(counts[20], 2)


if __name__ == "__main__":
    unittest.main()
