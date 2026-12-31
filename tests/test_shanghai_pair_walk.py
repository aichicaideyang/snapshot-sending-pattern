"""The local rule in 94 uses two shared references, then rolls from the last actual full."""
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
    m = importlib.import_module("94_shanghai_pair_walk")
finally:
    sys.path.pop(0)

MS, OPEN, CLOSE = m.MS, m.OPEN, m.CLOSE


def times(*ms):
    return [OPEN + x * MS for x in ms]


def series(start, step):
    return list(range(OPEN + start * MS, CLOSE, step * MS))


def chosen(trace, t):
    return sorted(t[s.chosen] for s in trace.steps if s.chosen is not None)


class PairTests(unittest.TestCase):
    def compare(self, *ms):
        return m.compare(times(*ms), 1, 20 * MS)

    def test_seconds_are_relative_to_both_neighbors_and_come_first(self):
        p = self.compare(4310, 7318, 8310, 10310)
        self.assertEqual((p.regular, p.full, p.reason), (1, 2, "seconds"))
        self.assertLess(p.right.error, p.left.error)
        self.assertTrue(p.tight)
        # Inactive stock with skipped regular prints and a minute rollover.
        p = self.compare(55310, 60210, 61320, 70310)
        self.assertEqual((p.regular, p.full, p.reason), (2, 1, "seconds"))
        self.assertEqual(self.compare(4310, 7310, 8310, 11310).reason, "no_phase")

    def test_shared_references_millis_and_equal_sum(self):
        p = self.compare(4310, 7312, 7450, 10320)
        self.assertEqual((p.regular, p.full, p.reason), (1, 2, "millis"))
        self.assertEqual((p.left.error, p.right.error), (10 * MS, 270 * MS))
        p = self.compare(12821, 15811, 15819, 18811)
        self.assertEqual((p.regular, p.full, p.reason), (None, None, "tie"))
        self.assertEqual(p.left.error, p.right.error)

    def test_rollover_within_twenty_ms_is_inclusive(self):
        p = self.compare(2990, 6010, 6900, 9010)
        self.assertTrue(p.left.carry)
        self.assertEqual(p.left.before, 20 * MS)
        self.assertEqual(p.regular, 1)
        self.assertEqual(self.compare(2990, 6011, 6900, 9010).reason, "no_phase")

    def test_edge_duplicate_and_natural_regular_gaps_do_not_seed(self):
        self.assertEqual(m.compare(times(0, 1, 2), 0, 20 * MS).reason, "edge")
        self.assertEqual(self.compare(4310, 7310, 7310, 10310).reason, "duplicate")
        self.assertEqual(self.compare(4310, 4310, 7310, 10310).reason, "duplicate")
        trace = m.walk(times(1310, 4310, 7300, 10310, 13310))
        self.assertEqual(list(trace.pairs), [1])
        self.assertIsNone(trace.seed)
        self.assertEqual(trace.issues, ["no_seed"])
        self.assertEqual(m.walk(times(1310, 4310, 7310)).issues, ["no_pair"])
        self.assertEqual(m.walk([]).issues, ["no_am"])

    def test_closest_wins_even_when_a_local_pair_favors_another_full(self):
        t = times(5310, 31310, 34310, 37310, 37427, 40310)
        step = m.advance(t, 0, 1, 3000 * MS, 20 * MS, {})
        self.assertEqual(step.candidates, (2, 3, 4))
        self.assertEqual((step.chosen, step.reason), (2, "nearest"))
        # Even an exact match that looks regular remains the next full.
        t = times(7310, 34310, 37310, 37427, 40310)
        step = m.advance(t, 0, 1, 500 * MS, 20 * MS, {})
        self.assertEqual((step.candidates, step.chosen), ((2, 3), 2))
        self.assertEqual(step.checked[0].regular, 2)
        self.assertEqual(m.caution(step, t, {0, 2}, 20 * MS), "nearest_regular")

    def test_conflicting_short_pairs_do_not_change_the_nearest_choice(self):
        t = times(26570, 47668, 53658, 56600, 56668, 86590)
        step = m.advance(t, 0, 1, 3000 * MS, 20 * MS, {})
        self.assertEqual((step.chosen, step.reason), (3, "nearest"))

    def test_local_millisecond_tie_has_a_unique_nearest_in_both_directions(self):
        t = times(15918, 42821, 45811, 45819, 48811, 75918)
        for source, direction in ((0, 1), (5, -1)):
            step = m.advance(t, source, direction, 3000 * MS, 20 * MS, {})
            self.assertEqual(step.checked[0].reason, "tie")
            self.assertEqual((step.chosen, step.reason), (3, "nearest"))
            self.assertEqual([abs(t[i]-step.target)//MS for i in step.candidates], [99, 107, 2893])

    def test_only_exact_ties_in_minimum_distance_block_the_walk(self):
        for right in (37310, 37330):
            t = times(7320, 34310, 37310, right, 40310)
            step = m.advance(t, 0, 1, 3000 * MS, 20 * MS, {})
            self.assertEqual((step.chosen, step.reason), (None, "distance_tie"))
        t[3] -= 1  # A nanosecond resolves the tie even when the other record looks better locally.
        step = m.advance(t, 0, 1, 3000 * MS, 20 * MS, {})
        self.assertEqual(step.chosen, 3)

    def test_single_hit_and_window_boundaries(self):
        t = times(2000, 35000, 62000)
        for direction, pos in ((-1, 0), (1, 2)):
            step = m.advance(t, 1, direction, 3000 * MS, 20 * MS, {})
            self.assertEqual((step.chosen, step.reason), (pos, "nearest"))
            narrow = m.advance(t, 1, direction, 2999 * MS, 20 * MS, {})
            self.assertEqual((narrow.chosen, narrow.reason), (None, "empty"))
        self.assertIsNone(m.advance(t, 0, -1, 3000 * MS, 20 * MS, {}))
        self.assertIsNone(m.advance([CLOSE - m.PERIOD], 0, 1, 3000 * MS, 20 * MS, {}))

    def test_each_actual_hit_moves_both_clocks_without_a_round_quota(self):
        full = series(7720, 30500)
        # Isolate cumulative drift from competition by the 3-second clock.
        t = sorted(full + [full[118] + delta * MS for delta in (-3410, -410, 2590)])
        trace = m.walk(t)
        self.assertFalse(trace.issues)
        self.assertEqual(len(full), 236)
        self.assertEqual(chosen(trace, t), full)
        self.assertEqual({s.direction for s in trace.steps}, {-1, 0, 1})
        for s in trace.steps:
            if s.direction:
                self.assertEqual(s.target, t[s.source] + s.direction * m.PERIOD)
                self.assertEqual(t[s.chosen] - s.target, s.direction * 500 * MS)

    def test_break_and_restart_never_use_unresolved_record(self):
        full = series(7720, 30000)
        missing = full.pop(75)
        t = sorted(full + series(1310, 3000))
        trace = m.walk(t, band=200 * MS)
        self.assertEqual(trace.issues, ["empty"])
        self.assertEqual([s.target for s in trace.steps if s.chosen is None], [missing])
        self.assertEqual(sum(not s.direction for s in trace.steps), 2)
        self.assertEqual(chosen(trace, t), full)
        t = sorted(full + [missing - 10 * MS, missing + 10 * MS] + series(1310, 3000))
        trace = m.walk(t, band=500 * MS)
        self.assertEqual(trace.issues, ["distance_tie"])
        self.assertEqual(chosen(trace, t), full)
        self.assertTrue(all(t[s.source] in full for s in trace.steps if s.direction))


class OutputTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def feed(self, rows, **kwargs):
        source = self.root / "3.csv"
        with source.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["stock_id", "time"])
            writer.writerows((s, m.stamp(t).replace(":", ".")) for s, t in rows[::-1])
        with redirect_stdout(io.StringIO()):
            return m.run(source, self.root / "trial", chunk_size=87, **kwargs)

    def test_stock_scope_and_original_record_evidence_in_text(self):
        rows = [(7, t) for t in times(12821, 15811, 15819, 18811)]
        rows += [(8, CLOSE), (7, OPEN - 1), (9, OPEN), (9, OPEN + m.PERIOD)]
        out = self.feed(rows)
        summary = pd.read_csv(out / "by_stock.csv").set_index("stock_id")
        self.assertEqual(summary.rows.tolist(), [4, 0, 2])
        self.assertEqual(summary.reasons.tolist(), ["no_seed", "no_am", "no_pair"])
        self.assertEqual(pd.read_csv(out / "unresolved_stocks.csv").stock_id.tolist(), [7, 8, 9])
        text = (out / "review.txt").read_text()
        for fragment in ("股票 7", "打平", "第9条 09:30:12.821", "第8条 09:30:15.811",
                         "第7条 09:30:15.819", "第6条 09:30:18.811", "10 / 0 ms", "2 / 8 ms",
                         "没有上午记录", "最短间隔 30000 ms"):
            self.assertIn(fragment, text)
        self.assertTrue(pd.read_csv(out / "full_times.csv").empty)
        self.assertEqual(set(pd.read_csv(out / "labels.csv.gz").label), {"uncertain"})
        out = self.feed(rows, stock=7)
        self.assertEqual(pd.read_csv(out / "labels.csv.gz").csv_record.tolist(), [9, 8, 7, 6])
        pairs = pd.read_csv(out / "pairs.csv.gz")
        self.assertEqual(pairs.gap_ms.tolist(), [2990, 8, 2992])
        self.assertEqual(pairs.seed_eligible.sum(), 0)
        pair = pairs[pairs.gap_ms == 8].iloc[0]
        self.assertEqual((pair.a_record, pair.b_record, pair.pair_decision), (8, 7, "tie"))

    def test_cautions_are_separate_and_labels_can_be_replayed(self):
        regular = series(1310, 3000)
        full = series(7720, 30000)
        regular[101:104] = [x + 400 * MS for x in regular[101:104]]
        out = self.feed([(1, t) for t in regular + full] + [(2, m.A.SESSIONS["pm"][0])])
        labels = pd.read_csv(out / "labels.csv.gz")
        self.assertEqual(len(labels), len(regular) + len(full))
        self.assertEqual(set(labels.session), {"am"})
        self.assertEqual((labels.label == "uncertain").sum(), 2)
        self.assertEqual((labels.proposal == "regular").sum(), len(regular))
        self.assertEqual((labels.proposal == "full").sum(), len(full))
        selected = pd.read_csv(out / "full_times.csv")
        self.assertEqual(selected.time.tolist(), [m.stamp(x) for x in full])
        self.assertEqual(selected.caution.dropna().tolist(), ["both_near"])
        self.assertIn("两条都很接近", (out / "caution.txt").read_text())
        self.assertNotIn("股票 1 ", (out / "review.txt").read_text())
        self.assertIn("双向推完 1 股，其中 0 股未触发提醒", (out / "diagnosis.txt").read_text())
        labels["label"], labels["session"] = "regular", "pm"
        source = self.root / "labels.csv.gz"
        labels.iloc[::-1].to_csv(source, index=False)
        with redirect_stdout(io.StringIO()):
            replay = m.run(source, self.root / "replay")
        self.assertEqual((out / "full_times.csv").read_bytes(), (replay / "full_times.csv").read_bytes())

    def test_empty_window_and_untouched_rows_are_explicit(self):
        out = self.feed([(1, t) for t in times(1310, 4310, 7310, 7720, 10310, 39000)], full_ms=500)
        text = (out / "review.txt").read_text()
        self.assertIn("预测 09:30:37.720", text)
        self.assertIn("附近 第3条 09:30:10.310，第2条 09:30:39.000", text)
        labels = pd.read_csv(out / "labels.csv.gz").set_index("csv_record")
        self.assertEqual(labels.loc[2, "label"], "uncertain")
        self.assertEqual(labels.loc[4, "label"], "full")
        self.assertEqual(labels.loc[5, "label"], "regular")
        self.assertEqual(labels.walk_complete.sum(), 0)
        self.assertEqual(pd.read_csv(out / "walk.csv.gz").decision.tolist(), ["millis", "empty"])

    def test_nearest_overrides_local_vote_in_outputs_and_drives_next_step(self):
        full = series(7720, 30000)
        full[10] -= 400 * MS
        out = self.feed([(1, t) for t in series(1310, 3000) + full])
        # Backward from .320, the .310 regular wins over the .720 full.
        hit = m.stamp(full[9] - 410 * MS)
        trace = pd.read_csv(out / "walk.csv.gz").set_index("source_time")
        step = trace.loc[m.stamp(full[10])]
        self.assertEqual((step.chosen_time, step.caution), (hit, "nearest_regular"))
        self.assertEqual(str(step.candidate_abs_ms).split("|")[:2], ["10.0", "400.0"])
        self.assertEqual(trace.loc[hit].target, m.stamp(full[8] - 410 * MS))
        labels = pd.read_csv(out / "labels.csv.gz").set_index("time")
        self.assertEqual(labels.loc[hit].proposal, "full")
        self.assertEqual(labels.loc[m.stamp(full[9])].proposal, "regular")
        self.assertIn(hit, pd.read_csv(out / "full_times.csv").time.values)
        self.assertNotIn("股票 1 ", (out / "review.txt").read_text())

    def test_tie_report_names_both_equally_near_records(self):
        full = series(7720, 30000)
        target = full.pop(10)
        rows = full + series(1310, 3000) + [target - 10 * MS, target + 10 * MS]
        out = self.feed([(1, t) for t in rows])
        report = (out / "review.txt").read_text()
        self.assertIn("绝对时间差并列最小", report)
        self.assertIn("第3条 09:35:07.710，距预测 10 ms", report)
        self.assertIn("第2条 09:35:07.730，距预测 10 ms", report)
        self.assertEqual(report.count("距预测 10 ms"), 2)
        self.assertEqual(pd.read_csv(out / "by_stock.csv").distance_ties.tolist(), [1])

    def test_only_candidate_that_looks_regular_is_audited(self):
        full = series(7720, 30000)
        missing = full.pop(75)
        out = self.feed([(1, t) for t in series(1310, 3000) + full], full_ms=500)
        labels = pd.read_csv(out / "labels.csv.gz").set_index("time")
        hit = labels.loc[m.stamp(missing - 410 * MS)]
        self.assertEqual((hit.proposal, hit.label, hit.flag), ("full", "uncertain", "single_regular"))
        self.assertIn("窗口内只有一条", (out / "caution.txt").read_text())

    def test_invalid_settings_and_overwrite_protection(self):
        for opts in ({"near_ms": -1}, {"near_ms": 1500}, {"full_ms": 15000}, {"chunk_size": 0}):
            with self.assertRaises(ValueError):
                m.run(self.root / "3.csv", **opts)
        with self.assertRaises(ValueError):
            m.run(self.root / "labels.csv.gz", self.root)
        with self.assertRaises(ValueError):
            self.feed([(1, OPEN)], stock=42)


if __name__ == "__main__":
    unittest.main()
