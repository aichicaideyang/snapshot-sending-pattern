"""Exercise frozen-list synchronization and the difference between time and arrival."""

import csv
import importlib
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "08_continuous_group_scan"
sys.path.insert(0, str(SCRIPTS))
try:
    sync = importlib.import_module("85_shanghai_group_sync")
finally:
    sys.path.pop(0)

MS, SECOND, PERIOD = sync.MS, sync.SECOND, sync.PERIOD


def check(rows, expected=1, span=0, members=(1, 2, 3), order_known=True):
    """Insert a known candidate mask to isolate the checker from script 83 scoring."""
    stock, t, full = (np.array(x) for x in zip(*rows))
    tracks = {s: np.sort(t[(stock == s) & full]) for s in np.unique(stock)}
    feed = SimpleNamespace(stock=stock, time=t, full=full, source=np.arange(len(t)) + 2,
                           by_time=np.argsort(t, kind="stable"), tracks=tracks, expected=expected,
                           start=0, end=expected * PERIOD, tol=2 * SECOND)
    buffers = {name: io.StringIO() for name in sync.HEADERS}
    writers = {name: csv.writer(buf) for name, buf in buffers.items()}
    result = sync.check_group(sync.Index(feed), 1, members, 1, "test", span, writers, order_known)
    files = {name: list(csv.DictReader(io.StringIO(buf.getvalue()), fieldnames=sync.HEADERS[name]))
             for name, buf in buffers.items()}
    return result, files


class GroupSyncTests(unittest.TestCase):
    def test_order_uses_raw_arrivals_not_candidate_or_exchange_time_order(self):
        # At 200ms the candidate rows arrive 1,3 and an ordinary row supplies 2.
        # The outsider and a time inversion do not invalidate 1,2,3.
        rows = [(1, SECOND + 200 * MS, True), (9, SECOND, True),
                (2, SECOND + 10 * MS, False), (3, SECOND, True)]
        counts, files = check(rows, span=200 * MS)
        self.assertEqual((counts["full"], counts["raw_all"], counts["raw_ordered"]), (0, 1, 1))
        r = files["rounds"][0]
        self.assertEqual((r["arrival_order"], r["raw_arrival_order"]), ("1|3", "1|2|3"))
        self.assertEqual((r["order_status"], r["all_raw_ordered"]), ("first_match", "1"))
        counts, files = check([rows[0], rows[1], rows[3], rows[2]], span=200 * MS)
        self.assertEqual((counts["complete_all_raw"], counts["complete_raw_ordered"]), (1, 0))
        self.assertEqual((counts["mismatch"], counts["raw_ordered"]), (1, 0))
        issue = files["order_issues"][0]
        self.assertEqual((issue["reference"], issue["raw_arrival_order"]), ("1|2|3", "1|3|2"))
        self.assertEqual(issue["csv_records"], "2|4|5")

    def test_earlier_duplicate_can_be_skipped_but_is_flagged(self):
        counts, files = check([(2, SECOND, False), (1, SECOND, True),
                               (2, SECOND, True), (3, SECOND, True)])
        self.assertEqual((counts["raw_all"], counts["raw_ordered"], counts["later_match"]), (1, 1, 1))
        self.assertEqual((counts["complete_raw_ordered"], counts["complete_first_ordered"]), (1, 0))
        self.assertEqual(files["order_issues"][0]["order_status"], "later_match")
        self.assertEqual(files["rounds"][0]["raw_arrival_order"], "2|1|2|3")

    def test_window_choice_does_not_optimize_order(self):
        # Both [800,1000] and [1000,1200] cover all three. The earlier interval
        # wins the coverage tie even though only the later one is in order.
        rows = [(2, 800 * MS, False), (1, SECOND, True),
                (2, 1200 * MS, False), (3, SECOND, True)]
        counts, files = check(rows, span=200 * MS)
        self.assertEqual((counts["raw_all"], counts["mismatch"]), (1, 1))
        self.assertEqual(files["rounds"][0]["raw_arrival_order"], "2|1|3")

    def test_no_reference_or_missing_is_not_a_reordering(self):
        rows = [(s, SECOND, True) for s in (2, 1, 3)]
        counts, files = check(rows, order_known=False)
        self.assertEqual((counts["raw_all"], counts["no_reference"], counts["mismatch"]), (1, 1, 0))
        self.assertEqual(files["rounds"][0]["all_raw_ordered"], "")
        self.assertFalse(files["order_issues"])
        counts, files = check(rows[:2])
        self.assertEqual((counts["raw_all"], counts["raw_ordered"], counts["mismatch"]), (0, 0, 0))
        self.assertEqual(files["rounds"][0]["order_status"], "missing")

    def test_no_round_is_hidden_by_missing_seed(self):
        data = [(1, SECOND, True), (2, SECOND, True), (3, SECOND, True),
                (2, SECOND + PERIOD, True), (3, SECOND + PERIOD, True)]
        c, files = check(data, 2)
        self.assertEqual((c["rounds"], c["full"], c["seed_missing"]), (2, 1, 1))
        self.assertEqual((c["observed_sync"], c["absent"]), (0, 1))
        self.assertEqual(files["exceptions"][0]["stock_id"], "1")
        self.assertEqual(files["exceptions"][0]["kind"], "absent")
        self.assertEqual(files["exceptions"][0]["candidate_delta_ms"], "-30000.0")

    def test_ordinary_snapshot_cannot_replace_a_missing_candidate(self):
        c, files = check([(1, SECOND, True), (2, SECOND, False), (3, SECOND, True)])
        self.assertEqual((c["observed_sync"], c["raw_all"], c["raw_only"]), (0, 1, 1))
        self.assertEqual((c["complete_all_full"], c["complete_all_raw"]), (0, 1))
        self.assertEqual(files["exceptions"][0]["kind"], "raw_only")
        self.assertEqual(files["exceptions"][0]["candidate_record"], "")

    def test_extra_round_outside_majority_and_even_split(self):
        c, files = check([(s, SECOND, True) for s in (1, 2, 3)] + [(3, 21 * SECOND, True)])
        self.assertEqual((c["full"], c["outside"], c["observed_sync"]), (1, 1, 0))
        self.assertEqual(c["complete_all_full"], 1)
        self.assertEqual(files["exceptions"][0]["kind"], "outside")
        c, _ = check([(s, SECOND, True) for s in (1, 2)] + [(s, 2 * SECOND, True) for s in (3, 4)],
                     members=(1, 2, 3, 4))
        self.assertEqual((c["rounds"], c["outside"], c["observed_sync"]), (0, 4, 0))
        self.assertFalse(sync.always_together([sync.EMPTY, sync.EMPTY], 20 * MS))

    def test_total_span_includes_exact_endpoint_but_does_not_chain(self):
        rows = [(1, SECOND, True), (2, SECOND - 10 * MS, True), (3, SECOND + 10 * MS, True)]
        self.assertEqual(check(rows)[0]["observed_sync"], 0)
        self.assertEqual(check(rows, span=20 * MS)[0]["observed_sync"], 1)
        rows[-1] = (3, SECOND + 10 * MS + 1, True)
        c, _ = check(rows, span=20 * MS)
        self.assertEqual((c["observed_sync"], c["outside"], c["missed"]), (0, 1, 1))

    def test_raw_fallback_requires_one_shared_band(self):
        rows = [(s, SECOND, True) for s in (1, 2, 3)]
        rows.extend([(4, SECOND - 15 * MS, False), (5, SECOND + 15 * MS, False)])
        c, _ = check(rows, span=20 * MS, members=(1, 2, 3, 4, 5))
        self.assertEqual((c["raw_all"], c["raw_only"], c["absent"]), (0, 1, 1))

    def test_shared_skipped_cycle_and_extra_records_in_arrival_stream(self):
        rows = [(s, k * PERIOD + SECOND, True) for k in (0, 2) for s in (1, 2, 3)]
        rows.insert(1, (9, SECOND + MS, False))
        rows.insert(6, (8, 2 * PERIOD + SECOND, True))
        c, files = check(rows, 3)
        self.assertEqual((c["observed_sync"], c["paced_sync"], c["bad_gaps"]), (1, 0, 1))
        self.assertEqual((c["raw_ordered"], c["complete_raw_ordered"]), (2, 0))
        self.assertEqual((c["raw_adjacent"], c["full_adjacent"], c["always_adjacent"]), (0, 1, 0))
        self.assertEqual(files["rounds"][0]["intervening_rows"], "1")
        self.assertEqual(files["rounds"][1]["gap_s"], "60.0")

    def test_raw_file_and_both_frozen_rosters_without_audit_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "3.csv"
            with path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["stock_id", "time"])
                for start, end in sync.SCAN.BASE.SESSIONS.values():
                    for base in range(start, end, PERIOD):
                        for s, delta in ((1, 0), (2, 0), (3, 10 * MS)):
                            writer.writerow([s, sync.stamp(base + SECOND + delta)])
            source, out = root / "83", root / "85"
            with redirect_stdout(io.StringIO()):
                sync.SCAN.run(path, source)
                for file in source.glob("*/rounds.csv"):
                    file.unlink()
                sync.run(path, source, out)
            for roster, span, size, passed in [("0ms", 0, 2, 1), ("20ms", 0, 3, 0), ("20ms", 20, 3, 1)]:
                table = out / roster / f"span_{span}ms" / "by_group.csv"
                with table.open(newline="") as f:
                    train, test = list(csv.DictReader(f))
                self.assertEqual(int(test["size"]), size)
                self.assertEqual(int(test["both_observed_sync"]), passed)
                self.assertEqual((int(train["expected"]), int(test["expected"])), (240, 234))
                self.assertEqual(int(test["both_paced_sync"]), passed)
                self.assertEqual(int(test["both_complete_raw_ordered"]), passed)
                self.assertEqual(int(test["raw_ordered"]), 234 * passed)
            with path.open("a") as f:
                f.write("7,13:00:00.000\n")
            with self.assertRaisesRegex(ValueError, "universe"):
                sync.run(path, source, out)


if __name__ == "__main__":
    unittest.main()
