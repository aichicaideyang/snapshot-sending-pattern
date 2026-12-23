"""Report each strictly increasing stock-id segment in continuous trading.

The grouping rule is intentionally simple here. Within one snapshot, a new
segment starts whenever the next stock_id is smaller than the previous one.
No board or 300-prefix split is applied. ``clock`` is assumed to be expressed
in microseconds, as in the other scripts in this repository.
"""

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

    # Arrival order is the order of clock. If a stock appears twice in a
    # snapshot, retain its first arrival because this is a stock snapshot.
    data = data.sort_values(["clock"], kind="stable")
    data = data.drop_duplicates(["time", "stock_id"], keep="first")
    return data


def build_reports(data):
    segment_rows = []
    round_rows = []

    for time, frame in data.groupby("time", sort=False, observed=True):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        clocks = frame["clock"].to_numpy(dtype=np.int64)

        # A descent starts the next segment. Equal IDs are also treated as a
        # break for completeness, although they should disappear after dedup.
        starts = np.r_[0, np.flatnonzero(stocks[1:] <= stocks[:-1]) + 1]
        stops = np.r_[starts[1:], len(frame)]
        round_first_clock = int(clocks[0])

        for segment_id, (start, stop) in enumerate(zip(starts, stops), start=1):
            segment_stocks = stocks[start:stop]
            segment_clocks = clocks[start:stop]
            segment_rows.append({
                "time": str(time),
                "segment_id": segment_id,
                "leading_stock": int(segment_stocks[0]),
                "tail_stock": int(segment_stocks[-1]),
                "stock_count": int(stop - start),
                "start_rank": int(start + 1),
                "end_rank": int(stop),
                "leading_clock": int(segment_clocks[0]),
                "round_first_clock": round_first_clock,
                "elapsed_from_round_first_us": int(segment_clocks[0] - round_first_clock),
                "segment_duration_us": int(segment_clocks[-1] - segment_clocks[0]),
                "previous_stock": int(stocks[start - 1]) if start else pd.NA,
                "next_stock": int(stocks[stop]) if stop < len(stocks) else pd.NA,
                "gap_from_previous_record_us": (
                    int(clocks[start] - clocks[start - 1]) if start else pd.NA
                ),
                "gap_to_next_record_us": (
                    int(clocks[stop] - clocks[stop - 1]) if stop < len(clocks) else pd.NA
                ),
            })

        round_rows.append({
            "time": str(time),
            "stock_count": int(len(frame)),
            "segment_count": int(len(starts)),
            "first_clock": round_first_clock,
            "last_clock": int(clocks[-1]),
            "round_duration_us": int(clocks[-1] - round_first_clock),
            "min_segment_size": int(np.diff(np.r_[starts, len(frame)]).min()),
            "max_segment_size": int(np.diff(np.r_[starts, len(frame)]).max()),
            "singleton_segment_count": int((np.diff(np.r_[starts, len(frame)]) == 1).sum()),
        })

    segments = pd.DataFrame(segment_rows)
    rounds = pd.DataFrame(round_rows)
    leading_frequency = (
        segments.groupby("leading_stock", as_index=False)
        .agg(
            leading_segment_count=("leading_stock", "size"),
            first_time=("time", "min"),
            median_elapsed_from_round_first_us=("elapsed_from_round_first_us", "median"),
            p90_elapsed_from_round_first_us=("elapsed_from_round_first_us", lambda values: values.quantile(0.9)),
            median_stock_count=("stock_count", "median"),
        )
        .sort_values(["leading_segment_count", "leading_stock"], ascending=[False, True])
    )
    return segments, rounds, leading_frequency


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV containing clock, time, and integer stock_id")
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--time", help="Only report one exact snapshot time")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    try:
        data = read_data(args.csv, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    if args.time is not None:
        data = data.loc[data["time"].eq(args.time)].copy()
        if data.empty:
            parser.error(f"Snapshot time {args.time} was not found in session {args.session}")

    segments, rounds, leading_frequency = build_reports(data)
    out = args.out / args.csv.stem / "15_continuous_leading_stock_delay" / args.session
    if args.time is not None:
        out = out / args.time.replace(":", "")
    out.mkdir(parents=True, exist_ok=True)
    segments.to_csv(out / "segment_leading_stock_delay.csv", index=False)
    rounds.to_csv(out / "round_segment_summary.csv", index=False)
    leading_frequency.to_csv(out / "leading_stock_frequency.csv", index=False)

    print(
        f"Session: {args.session} | snapshots: {len(rounds):,} | "
        f"segments: {len(segments):,} | no 300-prefix split"
    )
    print(f"Saved to {out}")
    print("First rows:")
    print(segments.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
