"""Inspect snapshots where group 3 starts before group 1 has finished."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


SESSION_WINDOWS = {
    "am": ("09:30:00.000", "11:30:00.000"),
    "pm": ("13:00:00.000", "14:57:00.000"),
}


def keep_time(value, session):
    if session == "continuous":
        return any(start <= value < end for start, end in SESSION_WINDOWS.values())
    start, end = SESSION_WINDOWS[session]
    return start <= value < end


def read_data(path, session):
    data = pd.read_csv(
        path,
        usecols=["clock", "time", "stock_id"],
        dtype={"clock": "int64", "time": "string", "stock_id": "int64"},
    )
    if data["time"].isna().any() or data["stock_id"].isna().any():
        raise ValueError("clock, time, and stock_id must not contain missing values")
    data = data.loc[data["time"].map(lambda value: keep_time(str(value), session))].copy()
    if data.empty:
        raise ValueError(f"No snapshots found for session {session}")
    data = data.sort_values("clock", kind="stable")
    return data.drop_duplicates(["time", "stock_id"], keep="first")


def assign_groups(stock_ids, threshold, group3_min):
    return np.select(
        [stock_ids < threshold, stock_ids > group3_min],
        [1, 3],
        default=2,
    ).astype(np.int8)


def inspect(data, threshold, group3_min, top, context):
    summaries = []
    detail_source = {}
    for time, frame in data.groupby("time", sort=False, observed=True):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        clocks = frame["clock"].to_numpy(dtype=np.int64)
        labels = assign_groups(stocks, threshold, group3_min)
        g1 = np.flatnonzero(labels == 1)
        g2 = np.flatnonzero(labels == 2)
        g3 = np.flatnonzero(labels == 3)
        if not len(g1) or not len(g2) or not len(g3):
            continue

        first_g3 = int(g3[0])
        last_g1 = int(g1[-1])
        crossing_gap = int(clocks[first_g3] - clocks[last_g1])
        if crossing_gap >= 0:
            continue

        window_start = max(0, min(first_g3, last_g1) - context)
        window_end = min(len(stocks), max(first_g3, last_g1) + context + 1)
        window_stocks = stocks[window_start:window_end]
        window_labels = labels[window_start:window_end]
        violation_id = len(summaries) + 1
        summaries.append({
            "violation_id": violation_id,
            "threshold": threshold,
            "time": str(time),
            "stock_count": len(stocks),
            "group1_count": len(g1),
            "group2_count": len(g2),
            "group3_count": len(g3),
            "group3_start_rank": first_g3 + 1,
            "group1_end_rank": last_g1 + 1,
            "group3_start_clock": int(clocks[first_g3]),
            "group1_end_clock": int(clocks[last_g1]),
            "group3_start_elapsed_us": int(clocks[first_g3] - clocks[0]),
            "group1_end_elapsed_us": int(clocks[last_g1] - clocks[0]),
            "group3_start_minus_group1_end_us": crossing_gap,
            "group1_after_group3_count": int(np.count_nonzero(g1 > first_g3)),
            "group1_after_group3_stock_ids": ",".join(map(str, stocks[g1[g1 > first_g3]])),
            "local_start_rank": window_start + 1,
            "local_end_rank": window_end,
            "local_stock_ids": ",".join(map(str, window_stocks)),
            "local_groups": ">".join(map(str, window_labels)),
        })
        detail_source[violation_id] = (
            str(time), stocks, clocks, labels, first_g3, window_start, window_end,
        )

    summary = pd.DataFrame(summaries)
    if summary.empty:
        return summary, pd.DataFrame()
    summary = summary.sort_values(
        ["group3_start_minus_group1_end_us", "time"], ascending=[True, True]
    ).reset_index(drop=True)
    selected_ids = set(summary.head(top)["violation_id"])

    details = []
    for violation_id in selected_ids:
        time, stocks, clocks, labels, first_g3, start, end = detail_source[violation_id]
        for position in range(start, end):
            details.append({
                "violation_id": violation_id,
                "time": time,
                "rank": position + 1,
                "stock_id": int(stocks[position]),
                "group": int(labels[position]),
                "clock": int(clocks[position]),
                "elapsed_from_snapshot_first_us": int(clocks[position] - clocks[0]),
                "is_first_group3": position == first_g3,
                "is_group1_after_first_group3": bool(labels[position] == 1 and position > first_g3),
            })
    return summary, pd.DataFrame(details).sort_values(["violation_id", "rank"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV containing clock, time, and integer stock_id")
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--threshold", type=int, default=1000)
    parser.add_argument("--group3-min", type=int, default=300000)
    parser.add_argument("--top", type=int, default=30, help="Number of worst cases to detail")
    parser.add_argument("--context", type=int, default=10, help="Neighbor rows around the crossing")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.threshold <= 0 or args.threshold >= args.group3_min:
        parser.error("--threshold must be positive and smaller than --group3-min")
    if args.top <= 0 or args.context < 0:
        parser.error("--top must be positive and --context cannot be negative")

    try:
        data = read_data(args.csv, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    summary, details = inspect(data, args.threshold, args.group3_min, args.top, args.context)
    out = args.out / args.csv.stem / "19_inspect_three_group_crossings" / args.session / str(args.threshold)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "crossing_case_summary.csv", index=False)
    details.to_csv(out / "crossing_case_details.csv", index=False)

    print(
        f"Session: {args.session} | threshold: {args.threshold} | "
        f"crossing cases: {len(summary):,}"
    )
    if not summary.empty:
        print(summary.head(args.top).to_string(index=False))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
