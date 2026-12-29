"""Small end-to-end fixtures for the single-day Shanghai trigger diagnostics."""

import csv
import io
import runpy
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "08_continuous_group_scan" / "73_shanghai_snapshot_trigger.py"
run = runpy.run_path(str(SCRIPT))["run"]


class TriggerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def check(self, quotes, ticks=None, **kwargs):
        path = self.root / "3.csv"
        path.write_text(quotes, encoding="utf-8")
        if ticks is not None:
            updates = self.root / "updates.csv"
            updates.write_text(ticks, encoding="utf-8")
            kwargs["updates"] = updates
        with redirect_stdout(io.StringIO()):
            return run(path, self.root, chunk_size=2, **kwargs)

    def read(self, filename):
        with (self.root / filename).open(newline="") as file:
            return list(csv.DictReader(file))

    def test_native_gaps_book_changes_and_break(self):
        s = self.check("""stock_id,time,clock,cum_volume,bid1q
600000,09.30.37.050,3,99,21
600000,09:30:01.050,1,45,20
600002,13:00:02,6,0,1
600000,09:30:04.050,2,45,21
600000,09:30:07.050,4,99,21
600000,09:31:37.050,5,99,21
600000,11:30:00,6,102,21
600000,13:00:00,7,102,21
600000,14:57:00,8,104,21
""")
        self.assertEqual((s["rows"], s["pairs"], s["max_gap_s"]), (7, 4, 60))
        self.assertEqual((s["changed_near_3s"], s["unchanged"]), (2, 2))
        self.assertEqual((s["unchanged_near_30s"], s["unchanged_near_60s"]), (1, 1))
        self.assertEqual((s["over_30s"], s["over_60s"]), (1, 0))
        self.assertEqual(self.read("exceptions.csv")[0]["gap_s"], "60.0")
        self.assertEqual(self.read("summary.csv")[2]["pairs"], "0")

    def test_no_state_duplicate_and_tolerance(self):
        quotes = """time,stock_id
09:30:01,600000
09:30:31.2,600000
09:30:01,600000
09:31:01.400000001,600000
"""
        s = self.check(quotes, tolerance_ms=200)
        self.assertEqual((s["duplicate_rows"], s["multi_windows"]), (1, 1))
        self.assertEqual((s["pairs"], s["unknown"], s["unchanged"]), (2, 2, 0))
        self.assertEqual((s["exact_30s"], s["near_30s"], s["over_30s"]), (0, 1, 1))
        self.assertEqual(self.check(quotes, tolerance_ms=0)["over_30s"], 2)

    def test_incomplete_or_ambiguous_state(self):
        s = self.check("""stock_id,time,last_price,bid1q
600000,09:30:01,10,
600000,09:30:04,10,
600000,09:30:07,12,5
600000,09:30:10,12,5
600000,09:30:10,12,6
600000,09:30:13,12,6
""")
        self.assertEqual((s["changed"], s["unchanged"], s["unknown"]), (1, 0, 3))

    def test_updates_missing_multiple_early_and_censored(self):
        s = self.check("""stock_id,time
600000,09:30:02
600000,09:30:06
600000,09:30:07
600000,09:30:10
600000,09:30:40
""", """stock_id,time
600000,09:30:00
600000,09:30:02
600000,09:30:03
600000,09:30:06
600000,09:30:11
600001,09:30:11
600000,11:29:59
""")
        self.assertEqual((s["update_windows"], s["update_one"], s["update_missing"],
                          s["update_multi"], s["one_before_last_update"]), (6, 2, 3, 1, 1))
        self.assertEqual((s["tested_updates"], s["no_snapshot_within_3s"]), (6, 2))
        self.assertEqual((s["idle_pairs"], s["idle_near_30s"]), (2, 0))

    def test_rolling_30_vs_60(self):
        for sec in (30, 60):
            quotes = "stock_id,time,price\n600000,09:30:02,10\n600000,09:30:05,11\n"
            quotes += f"600000,09:{30 + sec // 60}:{5 + sec % 60:02},11\n"
            s = self.check(quotes, "stock_id,time\n600000,09:30:04\n", state_cols=["price"])
            self.assertEqual(s["update_one"], 1)
            self.assertEqual((s["idle_pairs"], s[f"idle_near_{sec}s"]), (1, 1))
            self.assertEqual(s["over_30s"], int(sec == 60))

    def test_periodic_refresh_and_offset(self):
        quotes = "time,stock_id,last_price\n" + "".join(
            f"09:{m:02}:{s:02},600000,10\n" for m in (30, 31, 32) for s in (1, 31)
        )
        s = self.check(quotes, offset_ms=1000)
        phase = self.read("phase_60s.csv")
        self.assertEqual(s["unchanged_near_30s"], 5)
        self.assertEqual([float(r["start_second"]) for r in phase if int(r["unchanged_single"])],
                         [1.0, 31.0])


if __name__ == "__main__":
    unittest.main()
