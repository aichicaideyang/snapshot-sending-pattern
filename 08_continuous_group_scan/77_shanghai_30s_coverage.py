"""Check fixed and rolling 30-second coverage using only stock_id and raw time."""

import argparse
import csv
import importlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


BASE = importlib.import_module("73_shanghai_snapshot_trigger")
PERIOD = 30 * BASE.SECOND


def rolling_failures(ts, start, end):
    """One empty [t, t+30s) witness per uncovered span of a sorted session."""
    if not len(ts):
        yield "empty_session", None, None, start
        return
    if ts[0] >= start + PERIOD:
        yield "open", None, ts[0], start
    for i in np.flatnonzero(np.diff(ts) > PERIOD):
        # The right endpoint is excluded, so the next snapshot is outside the window.
        yield "gap", ts[i], ts[i + 1], ts[i + 1] - PERIOD
    if ts[-1] < end - PERIOD:
        yield "close", ts[-1], None, end - PERIOD


def audit_stock(stock, times, edges, observed, missing, failures):
    """Audit every selected half-day, including any half with no rows for this stock."""
    stats = dict(stock_id=stock, rows=0, blocks=0, missing_blocks=0, gaps_gt_30s=0,
                 edge_failures=0, empty_sessions=0, max_gap_s=None)
    for name, grid in edges.items():
        start, end = grid[0], grid[-1]
        left, right = np.searchsorted(times, [start, end])
        ts = times[left:right]
        bounds = np.searchsorted(ts, grid)
        present = np.diff(bounds) > 0
        observed[name] += present
        stats["rows"] += len(ts)
        stats["blocks"] += len(present)
        stats["missing_blocks"] += int((~present).sum())
        for j in np.flatnonzero(~present):
            i = bounds[j]
            missing.writerow([stock, name, BASE.stamp(grid[j]), BASE.stamp(grid[j + 1]),
                              BASE.stamp(ts[i - 1]) if i else "",
                              BASE.stamp(ts[i]) if i < len(ts) else ""])
        if len(ts) > 1:
            largest = int(np.diff(ts).max()) / BASE.SECOND
            stats["max_gap_s"] = max(stats["max_gap_s"] or 0, largest)
        for kind, prev, nxt, t in rolling_failures(ts, start, end):
            stats["gaps_gt_30s"] += int(kind == "gap")
            stats["empty_sessions"] += int(kind == "empty_session")
            stats["edge_failures"] += int(kind in ("open", "close"))
            failures.writerow([stock, name, kind,
                               BASE.stamp(prev) if prev is not None else "",
                               BASE.stamp(nxt) if nxt is not None else "",
                               (nxt - prev) / BASE.SECOND if kind == "gap" else "",
                               BASE.stamp(t), BASE.stamp(t + PERIOD)])
    stats["fixed_ok"] = stats["missing_blocks"] == 0
    stats["rolling_ok"] = not (stats["gaps_gt_30s"] or stats["edge_failures"]
                               or stats["empty_sessions"])
    return stats


def diagnosis(stocks, blocks):
    max_gap = stocks.max_gap_s.max()
    return "\n".join([
        f"Raw time | stocks={len(stocks)} rows={stocks.rows.sum()} blocks={len(blocks)} "
        "period=30s tolerance=0",
        f"Fixed | fully covered stocks={BASE.ratio(stocks.fixed_ok.sum(), len(stocks))} "
        f"full blocks={BASE.ratio((blocks.missing == 0).sum(), len(blocks))} "
        f"missing stock-blocks={stocks.missing_blocks.sum()}/{stocks.blocks.sum()}",
        f"Rolling | fully covered stocks={BASE.ratio(stocks.rolling_ok.sum(), len(stocks))} "
        f"gaps >30s={stocks.gaps_gt_30s.sum()} ({(stocks.gaps_gt_30s > 0).sum()} stocks) "
        f"max_gap_s={max_gap if pd.notna(max_gap) else 'n/a'} "
        f"edge failures={stocks.edge_failures.sum()} empty stock-sessions={stocks.empty_sessions.sum()}",
    ]) + "\n"


def run(path, out, session="continuous", chunk_size=100_000):
    edges = {name: np.arange(start, end + 1, PERIOD, dtype=np.int64)
             for name, (start, end) in BASE.SESSIONS.items() if session in ("continuous", name)}
    observed = {name: np.zeros(len(grid) - 1, dtype=np.int64) for name, grid in edges.items()}
    out.mkdir(parents=True, exist_ok=True)
    records = []
    with tempfile.TemporaryFile() as file, (out / "missing_windows.csv").open(
            "w", newline="") as missing_file, (out / "rolling_failures.csv").open(
            "w", newline="") as failure_file:
        index = BASE.spool(file, path, [], chunk_size)
        missing, failures = csv.writer(missing_file), csv.writer(failure_file)
        missing.writerow(["stock_id", "session", "block_start", "block_end",
                          "previous_time", "next_time"])
        failures.writerow(["stock_id", "session", "reason", "previous_time", "next_time",
                           "gap_s", "empty_start", "empty_end"])
        for stock in sorted(index):
            times = BASE.load_stock(file, index[stock], 1)[:, 0].astype(np.int64)
            if any(np.any((times >= grid[0]) & (times < grid[-1])) for grid in edges.values()):
                records.append(audit_stock(stock, times, edges, observed, missing, failures))
    if not records:
        raise ValueError(f"No snapshots for {session} in {path}")
    stocks = pd.DataFrame(records)
    blocks = pd.DataFrame([
        dict(session=name, block_start=BASE.stamp(t)[:12], stocks=len(stocks),
             observed=count, missing=len(stocks) - count)
        for name, grid in edges.items() for t, count in zip(grid[:-1], observed[name])
    ])
    stocks.to_csv(out / "by_stock.csv", index=False)
    blocks.to_csv(out / "by_30s.csv", index=False)
    report = diagnosis(stocks, blocks)
    (out / "diagnosis.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Saved to {out}")
    return stocks, blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("../data/3.csv"))
    parser.add_argument("--session", choices=["continuous", "am", "pm"], default="continuous")
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    out = args.out or Path("results/77_shanghai_30s_coverage") / args.csv.stem / args.session
    try:
        run(args.csv, out, args.session, args.chunk_size)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
