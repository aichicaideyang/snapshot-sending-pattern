"""Report increasing stock-id segments while splitting 300-prefix stocks.

Within one snapshot, a new segment starts when either the stock_id decreases
or the stream changes between ordinary stocks and codes beginning with 300.
The stock_id column is read as an integer. ``clock`` is assumed to be in
microseconds.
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


def is_300(stock_id):
    return str(int(stock_id)).zfill(6).startswith("300")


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
    data = data.drop_duplicates(["time", "stock_id"], keep="first")
    return data


def build_reports(data):
    segment_rows = []
    round_rows = []

    for time, frame in data.groupby("time", sort=False, observed=True):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        clocks = frame["clock"].to_numpy(dtype=np.int64)
        streams = np.array(["300" if is_300(stock) else "ordinary" for stock in stocks])

        starts = np.r_[
            0,
            np.flatnonzero(
                (stocks[1:] <= stocks[:-1]) | (streams[1:] != streams[:-1])
            ) + 1,
        ]
        stops = np.r_[starts[1:], len(frame)]
        round_first_clock = int(clocks[0])

        for segment_id, (start, stop) in enumerate(zip(starts, stops), start=1):
            segment_stocks = stocks[start:stop]
            segment_clocks = clocks[start:stop]
            segment_stream = streams[start]
            segment_rows.append({
                "time": str(time),
                "segment_id": segment_id,
                "stream": segment_stream,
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
                "previous_stream": streams[start - 1] if start else pd.NA,
                "next_stream": streams[stop] if stop < len(stocks) else pd.NA,
                "gap_from_previous_record_us": (
                    int(clocks[start] - clocks[start - 1]) if start else pd.NA
                ),
                "gap_to_next_record_us": (
                    int(clocks[stop] - clocks[stop - 1]) if stop < len(clocks) else pd.NA
                ),
            })

        sizes = np.diff(np.r_[starts, len(frame)])
        round_rows.append({
            "time": str(time),
            "stock_count": int(len(frame)),
            "segment_count": int(len(starts)),
            "ordinary_segment_count": int((streams[starts] == "ordinary").sum()),
            "300_segment_count": int((streams[starts] == "300").sum()),
            "first_clock": round_first_clock,
            "last_clock": int(clocks[-1]),
            "round_duration_us": int(clocks[-1] - round_first_clock),
            "min_segment_size": int(sizes.min()),
            "max_segment_size": int(sizes.max()),
            "singleton_segment_count": int((sizes == 1).sum()),
        })

    segments = pd.DataFrame(segment_rows)
    rounds = pd.DataFrame(round_rows)
    leading_frequency = (
        segments.groupby(["stream", "leading_stock"], as_index=False)
        .agg(
            leading_segment_count=("leading_stock", "size"),
            first_time=("time", "min"),
            median_elapsed_from_round_first_us=("elapsed_from_round_first_us", "median"),
            p90_elapsed_from_round_first_us=("elapsed_from_round_first_us", lambda values: values.quantile(0.9)),
            median_stock_count=("stock_count", "median"),
        )
        .sort_values(["leading_segment_count", "stream", "leading_stock"], ascending=[False, True, True])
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
    out = args.out / args.csv.stem / "16_continuous_leading_stock_delay_split300" / args.session
    if args.time is not None:
        out = out / args.time.replace(":", "")
    out.mkdir(parents=True, exist_ok=True)
    segments.to_csv(out / "segment_leading_stock_delay_split300.csv", index=False)
    rounds.to_csv(out / "round_segment_summary_split300.csv", index=False)
    leading_frequency.to_csv(out / "leading_stock_frequency_split300.csv", index=False)

    print(
        f"Session: {args.session} | snapshots: {len(rounds):,} | "
        f"segments: {len(segments):,} | 300 and ordinary stocks split"
    )
    print(f"Saved to {out}")
    print("First rows:")
    print(segments.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
