"""Read the original arrival order, including repeated prints, independently of stock IDs."""

import csv
import importlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / "08_continuous_group_scan"
sys.path.insert(0, str(SCRIPTS))
try:
    sync = importlib.import_module("85_shanghai_group_sync")
    order = importlib.import_module("87_shanghai_group_order")
finally:
    sys.path.pop(0)

CODES = ["90", "7", "14"]


def observation(time, raw, status, full=None, part="test"):
    return dict(part=part, time=time, size=3, raw_arrival_order=raw,
                arrival_order=raw if full is None else full, order_status=status)


class GroupOrderTests(unittest.TestCase):
    def test_selection_uses_validation_only_and_honors_requested_group(self):
        ok = observation("13:00:01", "90|7|14", "first_match")
        bad = observation("13:00:31", "90|14|7", "mismatch")
        groups = {5: [ok, bad], 1: [ok, dict(bad, part="train")], 4: [ok, bad]}
        self.assertEqual(order.choose_group(groups), 4)
        self.assertEqual(order.choose_group(groups, 1), 1)
        self.assertEqual(order.choose_group({5: [bad], 1: [ok]}), 1)
        with self.assertRaisesRegex(ValueError, "no observed rounds"):
            order.choose_group(groups, 2)

    def test_repetitions_missing_and_reordered_stocks(self):
        rows = [
            observation("13:01:01", "90|14", "missing"),
            observation("13:00:31", "7|90|7|14", "later_match", "90|7|14"),
            observation("09:30:01", "90|7|14", "first_match", "90|14", "train"),
            observation("13:00:01", "90|14|7", "mismatch"),
            observation("13:01:31", "14|7|90", "mismatch"),
        ]
        events = order.decode(rows, CODES, True)
        self.assertEqual([e["time"] for e in events], sorted(r["time"] for r in rows))
        self.assertEqual(events[0]["full"], [1, 3])
        self.assertEqual(events[1]["raw"], [1, 3, 2])
        self.assertEqual(events[2]["raw"], [2, 1, 2, 3])
        self.assertEqual(events[2]["repeats"], 1)
        self.assertEqual(events[3]["missing"], [2])
        self.assertEqual([e["edits"] for e in events], [0, 1, 0, 0, 2])
        preview, text = order.describe(1, CODES, 1, events)
        self.assertIn("=1/1/0 轮", preview)
        self.assertIn("02 01 02 03", preview)
        self.assertIn("01=90", text)
        self.assertIn("09:30:01", text)
        self.assertNotIn("09:30:01", preview)

    def test_no_complete_training_order_and_mixed_inputs(self):
        row = observation("13:00:01", "14|7|90", "no_reference")
        self.assertIsNone(order.decode([row], CODES, False)[0]["edits"])
        with self.assertRaisesRegex(ValueError, "status"):
            order.decode([row], CODES, True)
        with self.assertRaisesRegex(ValueError, "outside 83"):
            order.decode([row], ["24", "7", "90"], False)
        with self.assertRaisesRegex(ValueError, "Candidate sequence"):
            order.decode([dict(row, arrival_order="90|14")], CODES, False)
        with self.assertRaisesRegex(ValueError, "Duplicate round"):
            order.decode([row, row], CODES, False)

    def test_83_and_85_to_offline_report_in_arrival_order(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            path = root / "3.csv"
            with path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["stock_id", "time", "clock"])
                for part, (start, end) in sync.SCAN.BASE.SESSIONS.items():
                    for k, base in enumerate(range(start, end, sync.PERIOD)):
                        ids = CODES
                        if part == "pm" and k == 1:
                            ids = ["90", "14", "7"]
                        elif part == "pm" and k == 2:
                            ids = ["90", "14"]
                        # File order and exchange times disagree with clock order.
                        for j, code in reversed(list(enumerate(ids))):
                            t = base + sync.SECOND + (2 - j) * sync.MS
                            writer.writerow([code, sync.stamp(t), base + j])
            sync.SCAN.run(path, root / "83", windows=[20])
            roster = root / "83/20ms"
            sync.run(path, roster, root / "85", spans=[700])
            path.unlink()
            folder = order.run(root / "85/20ms/span_700ms", roster, root / "87")
            self.assertEqual(folder, root / "87/20ms/span_700ms/group_01")
            with (folder / "orders.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 240 + 234)
            self.assertEqual(rows[241]["raw_stock_ids"], "90|14|7")
            self.assertEqual(rows[241]["candidate_ranks"], "1|3|2")
            self.assertEqual(rows[241]["arrival_2"], "3")
            self.assertEqual(rows[242]["missing_ranks"], "2")
            self.assertEqual(rows[242]["arrival_3"], "")
            self.assertIn("01 03 02  乱序", (folder / "orders.txt").read_text())
            with (folder / "reference.csv").open(newline="") as f:
                self.assertEqual([r["stock_id"] for r in csv.DictReader(f)], CODES)
            page = (folder / "orders.html").read_text()
            self.assertNotIn("__DATA__", page)
            data = json.loads(page.split('id="data">')[1].split("</script>")[0])
            self.assertEqual(data["codes"], CODES)
            self.assertEqual(len(data["events"]), len(rows))
            self.assertEqual(data["events"][241]["raw"], [1, 3, 2])


if __name__ == "__main__":
    unittest.main()
