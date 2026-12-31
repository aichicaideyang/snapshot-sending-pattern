"""Reconcile script 90 evidence and unresolved lists against the raw file."""

import csv
import importlib
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd


SCRIPTS = Path(__file__).resolve().parents[1] / "08_continuous_group_scan"
sys.path.insert(0, str(SCRIPTS))
try:
    audit = importlib.import_module("90_shanghai_row_audit")
finally:
    sys.path.pop(0)

S, MS = audit.S, audit.MS
AM, PM = [start for start, _ in audit.V.SESSIONS.values()]


def series(stock, full_ms, start=AM, skip=(), ordinary=True):
    out = []
    for i in range(6):
        base = start + i * S.PERIOD
        if ordinary:
            out.extend((stock, base + j * S.STEP + 1310 * MS) for j in range(10))
        if full_ms is not None and i not in skip:
            out.append((stock, base + full_ms * MS))
    return out


class RowAuditTests(unittest.TestCase):
    def run_feed(self, rows, stock=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "3.csv"
        original = list(reversed(rows))
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["stock_id", "time"])
            writer.writerows([s, S.stamp(t).replace(":", ".")] for s, t in original)
        with redirect_stdout(io.StringIO()):
            folder = audit.run(path, path.parent / "out", stock=stock, chunk_size=7)
        labels = pd.read_csv(folder / "labels.csv.gz", keep_default_na=False)
        summary = pd.read_csv(folder / "by_stock.csv").set_index("stock_id")
        expected = {i: (s, t) for i, (s, t) in enumerate(original, 2) if stock is None or s == stock}
        self.assertEqual(sorted(labels.csv_record), list(expected))
        for r in labels.itertuples():
            self.assertEqual((r.stock_id, S.BASE.parse_ns(r.time)), expected[r.csv_record])
        for part in ("am", "pm"):
            review = pd.read_csv(folder / f"{part}_uncertain.csv", keep_default_na=False)
            self.assertEqual(review.csv_record.tolist(),
                             labels.loc[(labels.session == part) & (labels.label == "uncertain"),
                                        "csv_record"].tolist())
            self.assertTrue(review.reason_cn.ne("").all())
        self.assertEqual(summary.uncertain.sum(), (labels.label == "uncertain").sum())
        self.assertEqual(sorted(pd.read_csv(folder / "uncertain_stocks.csv").stock_id),
                         sorted(summary.index[summary.uncertain > 0]))
        return folder, labels, summary

    def test_regular_can_be_before_or_after_the_full_print(self):
        rows = series(1, 7720) + series(1, 7110, PM)
        _, labels, summary = self.run_feed(rows)
        self.assertEqual((summary.loc[1, "regular"], summary.loc[1, "full"]), (120, 12))
        self.assertEqual((summary.loc[1, "all_labeled"], summary.loc[1, "both_seen"]), (1, 1))
        selected = labels.set_index("time").label
        self.assertEqual(selected["09:30:07.310"], "regular")
        self.assertEqual(selected["09:30:07.720"], "full")
        self.assertEqual(selected["13:00:07.110"], "full")
        self.assertEqual(selected["13:00:07.310"], "regular")

    def test_tied_doublets_and_duplicate_times_remain_separate_rows(self):
        folder, labels, summary = self.run_feed(series(2, 7320) + series(3, 7310))
        review = pd.read_csv(folder / "am_uncertain.csv")
        self.assertEqual(review.reason.value_counts().to_dict(), {"duplicate_time": 12, "close_tie": 12})
        self.assertEqual(summary.uncertain.tolist(), [12, 12])
        doubles = review[review.stock_id == 3]
        self.assertTrue(doubles.same_time_rows.eq(2).all())
        self.assertTrue(doubles.candidate_89.eq("full").all())
        self.assertEqual(doubles.csv_record.nunique(), 12)
        self.assertEqual(len(labels), 132)
        first = review[review.time == "09:30:07.320"].iloc[0]
        self.assertEqual((first.prev_time, first.gap_before_ms), ("09:30:07.310", 10))

    def test_regular_on_a_missing_full_round_has_conflicting_evidence(self):
        folder, _, summary = self.run_feed(series(1, 7720, skip=(3,)))
        row = pd.read_csv(folder / "am_uncertain.csv").iloc[0]
        self.assertEqual(summary.loc[1, "uncertain"], 1)
        self.assertEqual((row.reason, row.support_30s), ("conflict", 2))
        self.assertEqual((row.minus_30s_anchor, row.plus_30s_anchor),
                         ("09:31:07.720", "09:32:07.720"))

    def test_sparse_guess_and_an_isolated_peer_vote_are_not_sufficient(self):
        rows = series(3, 8720, ordinary=False) + [(3, AM + 1310 * MS + 123)]
        rows += [(s, PM + t * MS) for s in (1, 2) for t in (8200, 48200)]
        _, labels, _ = self.run_feed(rows)
        guessed = labels[labels.time == "09:30:01.310000123"].iloc[0]
        self.assertEqual((guessed.reason, guessed.candidate_89), ("sparse_guess", "sparse_regular"))
        _, one, _ = self.run_feed(rows, stock=1)
        self.assertTrue(one.reason.eq("no_return").all())
        self.assertTrue(one.candidate_89.eq("full").all())
        self.assertEqual(one.to_dict("records"), labels[labels.stock_id == 1].to_dict("records"))

    def test_one_kind_and_nontrading_rows_do_not_inflate_two_kind_coverage(self):
        rows = series(4, 8720, ordinary=False) + series(5, None, PM)
        rows += [(6, AM - 1), (6, audit.V.SESSIONS["am"][1]), (4, audit.V.SESSIONS["pm"][1])]
        _, labels, summary = self.run_feed(rows)
        self.assertEqual(summary.both_seen.sum(), 0)
        self.assertEqual(summary.all_labeled.tolist(), [1, 1, 0])
        self.assertEqual((labels.label == "outside").sum(), 3)
        self.assertEqual(summary.loc[6, "continuous_rows"], 0)
        self.assertEqual(summary.loc[5, "regular"], 60)
        self.assertEqual(summary.loc[4, "full"], 6)

    def test_auction_only_and_empty_session_outputs(self):
        folder, labels, summary = self.run_feed([(1, AM - MS)])
        self.assertEqual(labels.label.tolist(), ["outside"])
        self.assertEqual(summary.all_labeled.sum(), 0)
        self.assertIn("无记录", (folder / "diagnosis.txt").read_text())


if __name__ == "__main__":
    unittest.main()
