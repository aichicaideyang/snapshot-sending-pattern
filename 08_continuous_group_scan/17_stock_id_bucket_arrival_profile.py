"""Summarize arrival time by numeric stock-id interval during continuous trading.

Intervals use half-open boundaries. With the default width, ``0-1000`` means
stock_id >= 0 and stock_id < 1000, while ``1000-2000`` means stock_id >= 1000
and stock_id < 2000.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    data = data.drop_duplicates(["time", "stock_id"], keep="first")
    return data


def add_elapsed_and_bucket(data, bin_width):
    frames = []
    for time, frame in data.groupby("time", sort=False, observed=True):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True).copy()
        first_clock = int(frame["clock"].iloc[0])
        frame["round_first_clock"] = first_clock
        frame["elapsed_us"] = frame["clock"] - first_clock
        frame["bucket_start"] = (frame["stock_id"] // bin_width) * bin_width
        frame["bucket_end"] = frame["bucket_start"] + bin_width
        frame["interval"] = (
            frame["bucket_start"].astype(str) + "-" + frame["bucket_end"].astype(str)
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def make_reports(data):
    per_round = (
        data.groupby(["time", "bucket_start", "bucket_end", "interval"], observed=True)
        .agg(
            stock_count=("stock_id", "size"),
            mean_elapsed_us=("elapsed_us", "mean"),
            median_elapsed_us=("elapsed_us", "median"),
            first_elapsed_us=("elapsed_us", "min"),
            last_elapsed_us=("elapsed_us", "max"),
        )
        .reset_index()
    )

    profile = (
        data.groupby(["bucket_start", "bucket_end", "interval"], observed=True)
        .agg(
            distinct_stock_count=("stock_id", "nunique"),
            observation_count=("stock_id", "size"),
            snapshot_count=("time", "nunique"),
            mean_stocks_per_snapshot=("stock_id", lambda values: len(values) / data["time"].nunique()),
            mean_elapsed_us=("elapsed_us", "mean"),
            median_elapsed_us=("elapsed_us", "median"),
            p90_elapsed_us=("elapsed_us", lambda values: values.quantile(0.90)),
            min_elapsed_us=("elapsed_us", "min"),
            max_elapsed_us=("elapsed_us", "max"),
        )
        .reset_index()
        .sort_values("bucket_start")
    )
    return per_round, profile


def plot_profile(profile, out, bin_width):
    if profile.empty:
        return

    labels = profile["interval"].to_numpy()
    x = np.arange(len(profile))
    fig, axes = plt.subplots(2, 1, figsize=(max(12, len(profile) * 0.16), 8), sharex=True)

    axes[0].bar(x, profile["distinct_stock_count"], color="#4c78a8", width=0.85)
    axes[0].set_ylabel("distinct stocks")
    axes[0].set_title(f"Stock count by stock_id interval, width={bin_width}")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].plot(x, profile["mean_elapsed_us"], marker="o", markersize=3,
                 linewidth=1.3, color="#e45756", label="mean elapsed")
    axes[1].fill_between(
        x,
        profile["median_elapsed_us"].to_numpy(dtype=float),
        profile["p90_elapsed_us"].to_numpy(dtype=float),
        color="#f2cfce", alpha=0.6, label="median to p90",
    )
    axes[1].set_ylabel("elapsed from round first (µs)")
    axes[1].set_xlabel("stock_id interval, left-inclusive and right-exclusive")
    axes[1].set_title("Average arrival time by stock_id interval")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=75, ha="right", fontsize=7)

    fig.tight_layout()
    fig.savefig(out / "stock_id_bucket_arrival_profile.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV containing clock, time, and integer stock_id")
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--bin-width", type=int, default=1000,
                        help="Numeric stock-id interval width, default 1000")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.bin_width <= 0:
        parser.error("--bin-width must be positive")

    try:
        data = read_data(args.csv, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    data = add_elapsed_and_bucket(data, args.bin_width)
    per_round, profile = make_reports(data)
    out = args.out / args.csv.stem / "17_stock_id_bucket_arrival_profile" / args.session
    out.mkdir(parents=True, exist_ok=True)
    data.to_csv(out / "stock_arrivals_with_elapsed.csv", index=False)
    per_round.to_csv(out / "stock_id_bucket_by_round.csv", index=False)
    profile.to_csv(out / "stock_id_bucket_profile.csv", index=False)
    plot_profile(profile, out, args.bin_width)

    print(
        f"Session: {args.session} | snapshots: {data['time'].nunique():,} | "
        f"observations: {len(data):,} | intervals: {len(profile):,}"
    )
    print(f"Saved to {out}")
    print(profile.to_string(index=False))


if __name__ == "__main__":
    main()
