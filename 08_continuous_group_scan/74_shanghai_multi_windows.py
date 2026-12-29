"""Locate every original CSV row in the multi-snapshot stock/windows of script 73."""

import argparse
import codecs
import csv
import importlib
import mmap
from array import array
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np


BASE = importlib.import_module("73_shanghai_snapshot_trigger")
parse_ns = lru_cache(maxsize=65536)(BASE.parse_ns)
MS = 1_000_000


def index_rows(data, stock_id):
    """Keep only time, physical line number and byte range, even for unordered input."""
    if data[:3] == codecs.BOM_UTF8:
        data.seek(3)
    reader = csv.reader(line.decode("utf-8") for line in iter(data.readline, b""))
    header = next(reader, [])
    if not {"stock_id", "time"}.issubset(header):
        raise ValueError("Expected stock_id and time in the first row")
    sid, time = header.index("stock_id"), header.index("time")
    index = defaultdict(lambda: array("q"))
    # csv.reader.line_num includes blank lines and physical lines inside quoted fields.
    pos, line_no = data.tell(), reader.line_num + 1
    for row in reader:
        end = data.tell()
        if row:
            if len(row) != len(header):
                raise ValueError(f"Line {line_no}: expected {len(header)} columns, got {len(row)}")
            try:
                stock = int(row[sid])
                if stock_id is None or stock == stock_id:
                    index[stock].extend((parse_ns(row[time]), line_no, pos, end))
            except ValueError as exc:
                raise ValueError(f"Line {line_no}: {exc}") from exc
        pos, line_no = end, reader.line_num + 1
    return header, index


def read_row(data, record):
    return next(csv.reader([data[record[2]:record[3]].decode("utf-8")]))


def export_case(data, records, lo, hi, start, columns, summary, detail):
    """All rows in [lo, hi) plus pointers to adjacent quotes in this half-day."""
    stock_col, time_col, clock_col = columns
    case = records[lo:hi]
    raw = [read_row(data, record) for record in case]
    window = BASE.stamp(start)[:12]
    stock = raw[0][stock_col]
    lines = "|".join(str(r[1]) for r in case)
    times = "|".join(r[time_col] for r in raw)
    clocks = [r[clock_col] for r in raw] if clock_col is not None else []
    for i, (record, row) in enumerate(zip(case, raw)):
        gap = (record[0] - case[i - 1, 0]) / MS if i else ""
        clock_gap = ""
        if i and clocks and clocks[i] and clocks[i - 1]:
            clock_gap = int(clocks[i]) - int(clocks[i - 1])
        detail.writerow([window, record[1], i + 1, len(raw), gap, clock_gap, *row])

    def neighbor(pos, edge):
        if not 0 <= pos < len(records):
            return ["", "", ""]
        ns, line = records[pos, :2]
        return [line, BASE.stamp(ns), abs(ns - edge) / MS]

    span = (case[-1, 0] - case[0, 0]) / MS
    summary.writerow([stock, window, len(raw), lines, times, "|".join(clocks), span,
                      *neighbor(lo - 1, case[0, 0]), *neighbor(hi, case[-1, 0])])
    return f"{stock}  {window}  lines={lines}  time={times}  span_ms={span}"


def run(path, out, session="continuous", offset_ms=0, stock_id=None, window=None):
    offset = offset_ms * MS
    periods = []
    for name, (start, end) in BASE.SESSIONS.items():
        if session in ("continuous", name):
            first = start + offset
            stop = first + (end - first) // BASE.STEP * BASE.STEP
            periods.append((start, end, first, stop))
    if window is not None and not any(first <= window < stop and (window - first) % BASE.STEP == 0
                                      for _, _, first, stop in periods):
        raise ValueError("--window must be a complete 3s window's start for this session and offset")

    out.mkdir(parents=True, exist_ok=True)
    sizes, examples = Counter(), []
    with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
        header, index = index_rows(data, stock_id)
        columns = (header.index("stock_id"), header.index("time"),
                   header.index("clock") if "clock" in header else None)
        with (out / "multi_windows.csv").open("w", encoding="utf-8", newline="") as summary_file, \
             (out / "multi_rows.csv").open("w", encoding="utf-8", newline="") as detail_file:
            summary, detail = csv.writer(summary_file), csv.writer(detail_file)
            summary.writerow(["stock_id", "window_start", "n_rows", "source_lines", "times",
                              "clocks", "span_ms", "prev_line", "prev_time", "prev_gap_ms",
                              "next_line", "next_time", "next_gap_ms"])
            detail.writerow(["window_start", "source_line", "row_in_window", "n_rows",
                             "time_gap_ms", "clock_gap", *header])
            for stock in sorted(index):
                rows = np.frombuffer(index[stock], dtype=np.int64).reshape(-1, 4)
                rows = rows[np.argsort(rows[:, 0], kind="stable")]
                for start, end, first, stop in periods:
                    left, right = np.searchsorted(rows[:, 0], [start, end])
                    records = rows[left:right]
                    # Keep neighbors outside the selected window, never across lunch.
                    a, b = np.searchsorted(records[:, 0], [first, stop] if window is None
                                           else [window, window + BASE.STEP])
                    if a == b:
                        continue
                    buckets = (records[a:b, 0] - first) // BASE.STEP
                    ids, starts, counts = np.unique(buckets, return_index=True, return_counts=True)
                    sizes.update(counts.tolist())
                    for i in np.flatnonzero(counts > 1):
                        lo = a + starts[i]
                        example = export_case(data, records, lo, lo + counts[i],
                                              first + ids[i] * BASE.STEP, columns, summary, detail)
                        if len(examples) < 5:
                            examples.append(example)
    occupied = sum(sizes.values())
    multi = occupied - sizes[1]
    exported = sum(n * k for n, k in sizes.items() if n > 1)
    report = [
        f"{session}  offset_ms={offset_ms}  multiple snapshots / occupied={BASE.ratio(multi, occupied)}",
        f"2 rows={sizes[2]}  3+ rows={multi - sizes[2]}  max rows={max(sizes, default=0)}  "
        f"exported rows={exported}",
        "Original CSV line numbers (header = 1), in native time order:",
        *examples,
    ]
    text = "\n".join(report) + "\n"
    (out / "diagnosis.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"Saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/3.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--offset-ms", type=int, default=0, help="Same window offset as script 73")
    parser.add_argument("--stock-id", type=int, help="Show only this stock")
    parser.add_argument("--window", type=parse_ns, help="Exact window start, e.g. 09:30:00.000")
    parser.add_argument("--out", type=Path, help="Override the result directory")
    args = parser.parse_args()
    if not 0 <= args.offset_ms < 3000:
        parser.error("Require 0 <= offset-ms < 3000")
    out = Path("results/74_shanghai_multi_windows") / args.csv.stem / args.session
    if args.offset_ms:
        out /= f"offset_{args.offset_ms}ms"
    if args.stock_id is not None:
        out /= str(args.stock_id)
    if args.window is not None:
        out /= BASE.stamp(args.window)[:12].replace(":", "")
    try:
        run(args.csv, args.out or out, args.session, args.offset_ms, args.stock_id, args.window)
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
