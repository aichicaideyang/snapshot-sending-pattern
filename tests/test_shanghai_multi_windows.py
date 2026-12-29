"""Check script 74 against the window definitions in script 73 and raw source lines."""

import csv
import importlib
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "08_continuous_group_scan"
sys.path.insert(0, str(SCRIPTS))
try:
    locate = importlib.import_module("74_shanghai_multi_windows")
finally:
    sys.path.pop(0)


class MultiWindowTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "3.csv"
        self.out = self.root / "result"

    def check(self, data, **kwargs):
        self.path.write_bytes(data.encode("utf-8"))
        with redirect_stdout(io.StringIO()) as log:
            locate.run(self.path, self.out, **kwargs)
        self.assertIn((self.out / "diagnosis.txt").read_text(), log.getvalue())

    def read(self, filename):
        with (self.out / filename).open(newline="") as f:
            return list(csv.DictReader(f))

    def test_all_occurrences_file_positions_and_exact_values(self):
        self.check('\ufeff"stock_id",time,clock,note\r\n'
                   '600000,09.30.02.999999999,9007199254740995,"a,b"\r\n'
                   '600001,09:30:01,8,"multi\r\nline"\r\n'
                   '\r\n'
                   '600000,09:30:03,9007199254740996,next\r\n'
                   '600000,09:30:00,9007199254740993,"start\r\nhere"\r\n'
                   '600000,09:30:02,9007199254740997,end')
        windows = self.read("multi_windows.csv")
        self.assertEqual(len(windows), 1)
        w = windows[0]
        self.assertEqual((w["source_lines"], w["next_line"], w["prev_line"]), ("7|9|2", "6", ""))
        self.assertEqual(float(w["next_gap_ms"]), 0.000001)
        rows = self.read("multi_rows.csv")
        self.assertEqual([r["source_line"] for r in rows], ["7", "9", "2"])
        self.assertEqual([r["row_in_window"] for r in rows], ["1", "2", "3"])
        self.assertEqual([r["clock_gap"] for r in rows], ["", "4", "-2"])
        self.assertEqual([r["note"] for r in rows], ["start\r\nhere", "end", "a,b"])
        self.assertEqual(rows[-1]["time"], "09.30.02.999999999")
        self.assertEqual(rows[-1]["clock"], "9007199254740995")

    def test_session_edges_and_no_bridge_across_lunch(self):
        self.check("""time,stock_id
09:29:59,600000
11:29:57,600000
11:29:59,600000
11:30:00,600000
13:00:00,600000
13:00:02,600000
14:57:00,600000
""")
        am, pm = self.read("multi_windows.csv")
        self.assertEqual((am["source_lines"], am["next_line"]), ("3|4", ""))
        self.assertEqual((pm["source_lines"], pm["prev_line"], pm["next_line"]), ("6|7", "", ""))
        self.assertTrue(all(not r["clock_gap"] for r in self.read("multi_rows.csv")))

    def test_filtered_window_retains_neighbors(self):
        self.check("""time,stock_id
09:30:01,600001
09:30:01,600000
09:30:03,600000
09:30:04,600001
09:30:04,600000
09:30:05,600001
09:30:06,600000
""", stock_id=600000, window=locate.parse_ns("09:30:03"))
        w, = self.read("multi_windows.csv")
        self.assertEqual((w["prev_line"], w["source_lines"], w["next_line"]), ("3", "4|6", "8"))
        self.assertEqual((float(w["prev_gap_ms"]), float(w["next_gap_ms"])), (2000, 2000))
        with self.assertRaisesRegex(ValueError, "window"):
            locate.run(self.path, self.out, window=locate.parse_ns("09:30:04"))

    def test_empty_and_exact_time_repeats(self):
        data = "stock_id,time\n600000,09:30:00\n600001,09:30:00\n"
        self.check(data)
        self.assertEqual(self.read("multi_rows.csv"), [])
        self.assertEqual(self.read("multi_windows.csv"), [])
        self.check(data + "600000,09.30.00.000\n")
        self.assertEqual(self.read("multi_windows.csv")[0]["source_lines"], "2|4")

    def test_agrees_with_73_for_multiple_offsets(self):
        base = locate.BASE
        rng = np.random.default_rng(473)
        rows, groups = [], []
        for stock in [600000, 600001, 600002]:
            for start, end in base.SESSIONS.values():
                ts = rng.integers(start, end, size=800)
                ts = np.r_[ts, ts[:5], start, start + 1, end - 2, end - 1]
                groups.append((start, end, *np.unique(ts, return_counts=True)))
                rows.extend(f"{stock},{base.stamp(t)}\n" for t in ts)
        rng.shuffle(rows)
        for offset in (0, 500, 2999):
            self.check("stock_id,time\n" + "".join(rows), offset_ms=offset)
            occupied = multi = 0
            for start, end, ts, counts in groups:
                s = base.check_windows(ts, counts, np.zeros(len(ts)), None, start, end,
                                       offset * 1_000_000, np.zeros((20, 3), dtype=np.int64))
                occupied += s["occupied_windows"]
                multi += s["multi_windows"]
            self.assertEqual(len(self.read("multi_windows.csv")), multi)
            self.assertIn(base.ratio(multi, occupied), (self.out / "diagnosis.txt").read_text())


if __name__ == "__main__":
    unittest.main()
