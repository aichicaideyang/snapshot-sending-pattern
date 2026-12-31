"""Individual refresh evidence, second-boundary jitter and strict full co-occurrence."""

import csv
import importlib
import io
import json
import re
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
    phases = importlib.import_module("89_shanghai_stock_phases")
finally:
    sys.path.pop(0)

S, MS = phases.S, phases.MS
OPEN = phases.SESSIONS["am"][0]


def prints(stock, regular=1310, full=8720, part="am", skip=(), cycles=6):
    rows = []
    for k in range(cycles):
        base = phases.SESSIONS[part][0] + k * S.PERIOD
        if regular is not None:
            for j in range(10):
                offset = regular[j % 2] if isinstance(regular, tuple) else regular
                rows.append((stock, base + j * S.STEP + offset * MS))
        if full is not None and k not in skip:
            rows.append((stock, base + full * MS))
    return rows


class StockPhaseTests(unittest.TestCase):
    def write_feed(self, rows):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "3.csv"
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time", "stock_id", "clock"])
            for s, t in reversed(rows):
                writer.writerow([S.stamp(t).replace(":", "."), s, "ignored"])
        return path

    def run_feed(self, rows, **kwargs):
        path = self.write_feed(rows)
        with redirect_stdout(io.StringIO()):
            out = phases.run(path, path.parent / "out", chunk_size=37, **kwargs)
        return out, pd.read_csv(out / "by_stock.csv", keep_default_na=False).set_index("stock_id")

    def read_page(self, path):
        html = path.read_text(encoding="utf-8")
        blobs = re.findall(r'<script type="application/json" id="s(\d+)">(.*?)</script>', html)
        return html, {int(stock): json.loads(data) for stock, data in blobs}

    def test_time_pages_list_each_distinct_time_even_for_mixed_and_unresolved_stocks(self):
        rows = prints(1) + prints(1, part="pm")
        for part, (start, _) in phases.SESSIONS.items():
            sample = prints(8, part=part)
            sample[-1] = (8, sample[-1][1] + 600 * MS)
            rows += sample + [sample[10], (8, start + 20550 * MS + 33)]
        path = self.write_feed(rows)
        with redirect_stdout(io.StringIO()):
            out = phases.run(path, path.parent / "view", times_only=True)
            single = phases.run(path, path.parent / "single", stock=8)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["am_times.html", "pm_times.html"])
        for part, (start, stop) in phases.SESSIONS.items():
            html, data = self.read_page(out / f"{part}_times.html")
            self.assertIn('show(ids.indexOf("8"))', html)
            self.assertEqual(data[1]["unit"], MS)
            self.assertEqual(data[8]["unit"], 1)
            self.assertEqual(data[8]["full_status"], "mixed")
            self.assertEqual(data[8]["other"], [start + 20550 * MS + 33])
            self.assertEqual(data[8]["repeats"], {str(start + 8720 * MS): 2})
            for stock, d in data.items():
                exported = [t * d["unit"] for k in ("regular", "full", "other") for t in d[k]]
                self.assertEqual(sorted(exported), sorted({t for s, t in rows if s == stock and start <= t < stop}))
            _, selected = self.read_page(single / f"{part}_times.html")
            self.assertEqual(selected, {8: data[8]})
        with self.assertRaisesRegex(ValueError, "Unknown stock_id"):
            phases.run(path, path.parent / "absent", stock=999)

    def test_single_stock_page_retains_sparse_evidence_and_empty_afternoon(self):
        path = self.write_feed(prints(0, None) + [(0, OPEN + 1310 * MS)])
        with redirect_stdout(io.StringIO()):
            out = phases.run(path, path.parent / "view", stock=0)
        _, am = self.read_page(out / "am_times.html")
        _, pm = self.read_page(out / "pm_times.html")
        self.assertTrue(am[0]["weak"])
        self.assertEqual(am[0]["regular_status"], "single")
        self.assertEqual(pm[0]["regular_status"], "missing")
        self.assertFalse(pm[0]["full"])

    def test_wrap_zero_and_boundary_width_is_total_not_radius(self):
        for period in [3, 30]:
            end = 1000 * period
            times = OPEN + np.array([end - 100, 2 * end + 100]) * MS
            good = phases.estimate(times, period, 200 * MS)
            self.assertEqual((good["slot"], good["center"], good["status"]), (0, 0, "boundary"))
            self.assertIsNone(phases.estimate(times, period, 199 * MS)["slot"])
            self.assertIsNone(phases.estimate(times, period, 0)["slot"])

    def test_boundary_across_ordinary_prints_keeps_original_counts(self):
        rows = prints(1, (1970, 2010)) + prints(2, 2010) + prints(3, 1970)
        out, stocks = self.run_feed(rows)
        r = stocks.loc[1]
        self.assertEqual((r.regular_0_n, r.regular_1_n, r.regular_2_n), (0, 30, 30))
        self.assertEqual((r.regular_1_share, r.regular_2_share, r.regular_one_slot), (.5, .5, 0))
        self.assertEqual((r.regular_status, r.regular_width_ms), ("boundary", 40))
        self.assertEqual((r.regular_time, r.regular_phase), ("09:30:01", "09:30:02"))
        self.assertEqual(pd.read_csv(out / "groups.csv").stock_ids.tolist(), ["1|2|3"])
        _, strict = self.run_feed(rows, boundary_ms=0)
        self.assertEqual(strict.loc[1, "regular_status"], "mixed")
        self.assertEqual(strict.loc[1, "group_id"], "")

    def test_end_of_sample_regular_cannot_claim_an_early_full_return(self):
        # Other sparse stocks vote for the last regular print. It is 28.59s
        # after the previous full push, too early to fit the same second.
        rows = prints(1, 2310, 720)
        rows += [(s, OPEN + d * MS) for s in range(2, 6) for d in (2310, 59310, 119310, 179310)]
        _, stocks = self.run_feed(rows)
        self.assertEqual((stocks.loc[1, "regular_n"], stocks.loc[1, "full_n"]), (60, 6))
        self.assertEqual(stocks.loc[1, "ready"], 1)

    def test_full_crossing_a_second_and_regular_at_the_same_second(self):
        rows = prints(1, 1310, 7970) + prints(1, 1310, 8010, "pm")
        _, stocks = self.run_feed(rows)
        r = stocks.loc[1]
        self.assertEqual((r.regular_n, r.full_n), (120, 12))
        self.assertEqual((r.full_phase, r.full_phase_plus_30), ("09:30:08", "09:30:38"))
        self.assertEqual((r.full_status, r.full_width_ms), ("boundary", 40))
        self.assertEqual(r.full_mixed_source, "")
        self.assertEqual(r.ready, 1)

    def test_sole_sparse_record_is_reported_two_independent_updates_can_join(self):
        rows = prints(90, 1310) + prints(2, None) + prints(3, None) + prints(4, 2310)
        rows += [(2, OPEN + d * MS) for d in (1380, 46130)] + [(3, OPEN + 1360 * MS)]
        out, stocks = self.run_feed(rows)
        self.assertEqual(stocks.loc[2, "regular_sparse_n"], 2)
        self.assertEqual(stocks.loc[2, "role"], "member")
        self.assertEqual(int(stocks.loc[2, "seed"]), 90)
        self.assertEqual(stocks.loc[3, "review"], "regular_single")
        self.assertEqual(stocks.loc[4, "role"], "singleton")
        self.assertEqual(pd.read_csv(out / "review.csv").stock_id.tolist(), [3])

    def test_duplicate_full_raw_prints_never_prove_a_regular_clock(self):
        rows = prints(1, None) * 2 + prints(2, 310, None) + [(3, OPEN - MS)]
        out, stocks = self.run_feed(rows)
        self.assertEqual(stocks.loc[1, "full_n"], 6)
        self.assertEqual(stocks.loc[1, "regular_n"], 0)
        self.assertEqual(stocks.loc[2, "full_status"], "missing")
        self.assertEqual(stocks.loc[2, "regular_phase"], "09:30:00")
        self.assertIn("outside_continuous", stocks.loc[3, "review"])
        self.assertEqual(stocks.ready.sum(), 0)
        self.assertTrue(pd.read_csv(out / "groups.csv").empty)

    def test_first_minute_and_actual_coincidence_are_separate(self):
        rows = prints(1) + prints(2, skip=(0,)) + prints(3, skip=(3,))
        out, stocks = self.run_feed(rows)
        self.assertEqual(stocks.loc[2, "full_time"], "09:30:38")
        self.assertEqual(stocks.loc[2, "full_phase"], "09:30:08")
        self.assertEqual(stocks.group_id.nunique(), 3)
        diff = pd.read_csv(out / "sync_review.csv").set_index("stock_id")
        self.assertEqual((diff.loc[2, "both"], diff.loc[2, "stock_absent"]), (5, 1))
        self.assertEqual(diff.loc[2, "first_problem"], "09:30:08.720000000")

    def test_late_first_observation_folds_without_rounding_away_milliseconds(self):
        rows = [(s, t + 240 * S.SECOND) for s, t in prints(1, 1990, 29990, skip=(0,))]
        _, stocks = self.run_feed(rows)
        self.assertEqual(stocks.loc[1, "regular_first"], "09:34:01")
        self.assertEqual(stocks.loc[1, "regular_time"], "09:30:01")
        self.assertEqual(stocks.loc[1, "full_time"], "09:30:59")
        self.assertEqual(stocks.loc[1, "full_phase"], "09:30:29")

    def test_whole_group_span_cannot_double_around_a_seed(self):
        rows = prints(1, full=8500) + prints(2, full=8150) + prints(3, full=8851)
        out, stocks = self.run_feed(rows)
        self.assertEqual(stocks.loc[1, "size"], 2)
        self.assertEqual(stocks.loc[3, "role"], "singleton")
        self.assertEqual(pd.read_csv(out / "sync_review.csv").reason.tolist(), ["group_span"])
        _, all_together = self.run_feed(rows, span_ms=701)
        self.assertEqual(all_together.loc[1, "size"], 3)

    def test_real_shift_is_held_back_even_when_one_side_dominates(self):
        rows = prints(1) + prints(1, 2310, part="pm", cycles=3)
        rows += prints(2) + prints(2, full=11720, part="pm", cycles=3)
        out, stocks = self.run_feed(rows, audit_only=True)
        self.assertEqual(stocks.loc[1, "regular_status"], "mixed")
        self.assertEqual(stocks.loc[2, "full_status"], "mixed")
        self.assertTrue(stocks.loc[1, "regular_example"].startswith("13:00:"))
        self.assertEqual(stocks.loc[2, "full_phase"], "")
        self.assertEqual(stocks.loc[1, "regular_mixed_source"], "combined")
        self.assertEqual(stocks.loc[2, "full_mixed_source"], "combined")
        self.assertEqual(stocks.ready.sum(), 0)
        self.assertFalse((out / "groups.csv").exists())
        self.assertNotIn("group_id", stocks.columns)
        self.assertTrue((out / "phase_counts.csv").exists())
        for part in ("am", "pm"):
            self.assertFalse((out / part / "groups.csv").exists())
            self.assertTrue(pd.read_csv(out / part / "review.csv").empty)
            self.assertEqual(pd.read_csv(out / part / "by_stock.csv").ready.sum(), 2)

    def test_session_groups_are_independent_even_if_every_day_clock_is_mixed(self):
        rows = []
        for stock in (1, 2, 3):
            rows += prints(stock)
            rows += prints(stock, 2310, 11720, "pm", skip=(0,) if stock == 3 else ())
        out, stocks = self.run_feed(rows)
        self.assertTrue(pd.read_csv(out / "groups.csv").empty)
        self.assertEqual(stocks.am_ready.sum(), 3)
        self.assertEqual(stocks.pm_ready.sum(), 3)
        self.assertEqual(stocks.am_group_id.nunique(), 1)
        self.assertEqual(stocks.pm_group_id.nunique(), 2)
        self.assertEqual(pd.read_csv(out / "am/groups.csv")["size"].tolist(), [3])
        self.assertEqual(pd.read_csv(out / "pm/groups.csv")["size"].tolist(), [2, 1])
        # The missing 11.720 full candidate has an ordinary print at 11.310.
        review = pd.read_csv(out / "pm/sync_review.csv")
        self.assertEqual(review.seed_only.tolist(), [1])
        self.assertEqual(review.stock_absent.tolist(), [0])
        self.assertIn("全天全量 mixed=3  两段各自明确合并才混=3", (out / "diagnosis.txt").read_text())

    def test_within_session_mixed_and_insufficient_evidence_are_distinct(self):
        rows = []
        for stock, changed in [(1, ("am",)), (2, ("pm",)), (3, ("am", "pm"))]:
            for part in ("am", "pm"):
                sample = prints(stock, part=part)
                if part in changed:
                    sample[-1] = (stock, sample[-1][1] + 600 * MS)
                rows.extend(sample)
        rows += prints(4) + prints(4, None, part="pm") + [(4, phases.SESSIONS["pm"][0] + 2310 * MS)]
        out, stocks = self.run_feed(rows, audit_only=True)
        self.assertEqual(stocks.full_mixed_source.tolist(), ["am", "pm", "both", ""])
        self.assertEqual(stocks.loc[4, "regular_mixed_source"], "insufficient")
        self.assertEqual(stocks.loc[4, "pm_regular_status"], "single")
        self.assertEqual(stocks.loc[4, "pm_regular_phase"], "")
        self.assertEqual(stocks.loc[1, "am_full_off_mode_n"], 1)
        self.assertEqual(stocks.loc[1, "pm_full_off_mode_n"], 0)
        self.assertIn("其中仅1条偏离众数=2", (out / "diagnosis.txt").read_text())

    def test_one_weak_unexplained_print_cannot_silently_disappear(self):
        rows = prints(1) + [(1, OPEN + 20550 * MS)]
        _, stocks = self.run_feed(rows)
        self.assertEqual(stocks.loc[1, "review"], "unexplained")
        self.assertEqual(stocks.loc[1, "unexplained_example"], "09:30:20.550000000")
        self.assertEqual(stocks.loc[1, "group_id"], "")

    def test_all_auction_and_no_continuous_rows(self):
        out, stocks = self.run_feed([(1, OPEN - MS), (2, phases.SESSIONS["pm"][1])])
        self.assertEqual(len(stocks), 2)
        self.assertEqual(stocks.ready.sum(), 0)
        self.assertIn("共2股", (out / "diagnosis.txt").read_text())

    def test_simultaneous_full_only_not_proven_by_a_raw_regular_print(self):
        anchor = np.array([7720, 37720, 67720]) * MS
        stock = anchor[1:]
        group = dict(members=[dict(stock_id=1)], lo=anchor, hi=anchor)
        detail = phases.review_split(dict(stock_id=2), [group], {1: anchor, 2: stock},
                                     {1: anchor, 2: np.r_[7310 * MS, stock]}, 700 * MS)
        self.assertEqual(detail[2:8], ["unmatched_full", 2, 1, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
