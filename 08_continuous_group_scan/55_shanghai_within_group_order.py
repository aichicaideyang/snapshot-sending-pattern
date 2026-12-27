"""Check whether the same two Shanghai stocks swap order across 3-second windows."""

import argparse
import csv
import hashlib
import importlib
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np


TIME = importlib.import_module("49_shanghai_time_clock_group_diagnostics")
NS_PER_SECOND = 10**9
STARTS = tuple(
    second
    for start, end in TIME.SESSION_WINDOWS_NS.values()
    for second in range(start // NS_PER_SECOND, end // NS_PER_SECOND, 3)
)
WINDOW = {start: i for i, start in enumerate(STARTS)}
MISSING = int(np.iinfo(np.int64).min)
DUPLICATE = MISSING + 1
# SHA-256 of sorted "stock_id,group_id\n" lines from the 2019-02-01 reference.
REFERENCE = "a2e2a54e7d7c8a929065d8369be9b681238395b55789f42aac7affb70937c751"


@lru_cache(maxsize=32768)
def parse_event(text):
    ns = TIME.parse_time_ns(text)
    sec = ns // NS_PER_SECOND
    return ns, WINDOW.get(sec - sec % 3)


def read_measurements(path, field):
    # Stock-major files and late arrivals are both valid. Store one integer
    # per stock/window, never a list of all pair observations.
    series = {}
    votes = Counter()
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.reader(src)
        header = next(reader, [])
        missing = {"stock_id", "time", field}.difference(header)
        if missing:
            raise ValueError(f"Missing CSV columns: {sorted(missing)}")
        stock_col, time_col, value_col = map(header.index, ("stock_id", "time", field))
        for row in reader:
            if not row:
                continue
            ns, window = parse_event(row[time_col])
            if window is None:
                continue
            stock = int(row[stock_col])
            value = ns if field == "time" else int(row[value_col])
            if value <= DUPLICATE:
                raise ValueError(f"Invalid {field} on line {reader.line_num}")
            if stock not in series:
                series[stock] = np.full(len(STARTS), MISSING, dtype=np.int64)
            values = series[stock]
            values[window] = value if values[window] == MISSING else DUPLICATE
            # The first batch at 09:30:03 is at offset 0 instead of 1.
            sec = ns // NS_PER_SECOND
            phase = 1 if sec == 34203 else sec % 3
            if phase:
                votes[stock] += 1 if phase == 1 else -1
    if not series:
        raise ValueError("No continuous-auction records")
    return series, votes


def membership(path, votes):
    groups = {}
    if path is not None:
        with path.open(encoding="utf-8-sig", newline="") as src:
            for row in csv.DictReader(src):
                stock = int(row["stock_id"])
                if stock in groups:
                    raise ValueError(f"Duplicate stock in group file: {stock}")
                groups[stock] = int(row["group_id"])
    else:
        groups = {s: 1 if vote > 0 else 2 for s, vote in votes.items() if vote}
    lines = "".join(f"{s},{groups[s]}\n" for s in sorted(groups))
    matches = hashlib.sha256(lines.encode("ascii")).hexdigest() == REFERENCE
    if path is None and not matches:
        raise ValueError("Time offsets did not reproduce the 20190201 groups. "
                         "Supply --groups with the two-column reference CSV.")
    print(f"20190201 reference membership match: {matches}")
    return groups


def check_group(group, stocks, series, field):
    present = [s for s in stocks if s in series]
    n = len(present)
    data = np.empty((len(STARTS), n), dtype=np.int64)
    for i, stock in enumerate(present):
        data[:, i] = series[stock]
    # Up to 4,740 observations per pair. Ties have no direction.
    before = np.zeros((n, n), dtype=np.uint16)
    ordered_windows = 0
    for row in data:
        valid = row > DUPLICATE
        values = row[valid]
        if values.size < 2 or values.min() == values.max():
            continue
        ordered_windows += 1
        before += (row[:, None] < row) & valid[:, None] & valid

    counts = before + before.T
    both = np.minimum(before, before.T)
    tested = np.count_nonzero(np.triu(counts >= 2, 1))
    reversed_pairs = np.count_nonzero(np.triu(both > 0, 1))
    verdict = "no_reversal_observed" if tested else "insufficient_data"
    if reversed_pairs:
        verdict = "reversal"
    summary = dict(group_id=group, field=field, reference_stocks=len(stocks),
                   observed_stocks=n, duplicate_stock_windows=int((data == DUPLICATE).sum()),
                   windows_with_strict_order=ordered_windows, tested_pairs=tested,
                   reversed_pairs=reversed_pairs, verdict=verdict)

    examples = []
    # Prefer examples with many observations in both directions.
    for _ in range(min(5, reversed_pairs)):
        i, j = np.unravel_index(both.argmax(), both.shape)
        both[i, j] = both[j, i] = 0
        a, b = data[:, i], data[:, j]
        joint = (a > DUPLICATE) & (b > DUPLICATE)
        ab = np.flatnonzero(joint & (a < b))[0]
        ba = np.flatnonzero(joint & (b < a))[0]
        examples.append(dict(
            group_id=group, field=field, stock_a=present[i], stock_b=present[j],
            a_first_count=before[i, j], b_first_count=before[j, i],
            a_first_window=TIME.format_time_ns(STARTS[ab] * NS_PER_SECOND),
            a_first_value_a=a[ab], a_first_value_b=b[ab],
            b_first_window=TIME.format_time_ns(STARTS[ba] * NS_PER_SECOND),
            b_first_value_a=a[ba], b_first_value_b=b[ba],
        ))
    return summary, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("../data/3.csv"))
    parser.add_argument("--groups", type=Path, help="CSV with group_id,stock_id")
    parser.add_argument("--field", choices=["clock", "time"], default="clock")
    parser.add_argument("--out", type=Path, default=Path("results/shanghai_within_group_order"))
    args = parser.parse_args()
    series, votes = read_measurements(args.csv, args.field)
    default_groups = args.csv.parent / "20190201" / "上海A股_连续竞价分组.csv"
    if args.groups is None and default_groups.is_file():
        args.groups = default_groups
    print("Groups:", args.groups or "inferred from time offsets and checked against reference")
    labels = membership(args.groups, votes)
    if not labels.keys() & series.keys():
        raise ValueError("No reference stocks observed in the continuous sessions")
    print(f"Ungrouped stocks skipped: {len(series.keys() - labels.keys())}")
    summaries, examples = [], []
    for group in sorted(set(labels.values())):
        stocks = sorted(s for s in labels if labels[s] == group)
        row, witnesses = check_group(group, stocks, series, args.field)
        summaries.append(row)
        examples.extend(witnesses)
        print(f"Group {group}: {row['verdict']}, reversed_pairs={row['reversed_pairs']}, "
              f"tested_pairs={row['tested_pairs']}, stocks={row['observed_stocks']}/{len(stocks)}")
    args.out.mkdir(parents=True, exist_ok=True)
    example_fields = (
        "group_id", "field", "stock_a", "stock_b", "a_first_count", "b_first_count",
        "a_first_window", "a_first_value_a", "a_first_value_b",
        "b_first_window", "b_first_value_a", "b_first_value_b",
    )
    for name, rows, fields in [("summary", summaries, list(summaries[0])),
                               ("examples", examples, example_fields)]:
        with (args.out / f"{args.field}_{name}.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
