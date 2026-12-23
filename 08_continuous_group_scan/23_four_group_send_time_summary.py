"""Summarize start and end arrival times for the four stock-id groups."""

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
    return data.drop_duplicates(["time", "stock_id"], keep="first")


def assign_groups(stock_ids, group1_max, group2_max, group4_min):
    return np.select(
        [stock_ids < group1_max, stock_ids < group2_max, stock_ids < group4_min],
        [1, 2, 3],
        default=4,
    ).astype(np.int8)


def build_round_report(data, group1_max, group2_max, group4_min):
    rows = []
    for snapshot_index, (time, frame) in enumerate(
        data.groupby("time", sort=False, observed=True)
    ):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        clocks = frame["clock"].to_numpy(dtype=np.int64)
        labels = assign_groups(stocks, group1_max, group2_max, group4_min)
        first_clock = int(clocks[0])
        row = {
            "snapshot_index": snapshot_index,
            "snapshot_number": snapshot_index + 1,
            "time": str(time),
            "stock_count": len(stocks),
            "first_clock": first_clock,
        }
        for group in (1, 2, 3, 4):
            positions = np.flatnonzero(labels == group)
            if len(positions):
                first, last = int(positions[0]), int(positions[-1])
                row.update({
                    f"group{group}_present": True,
                    f"group{group}_count": len(positions),
                    f"group{group}_start_rank": first + 1,
                    f"group{group}_end_rank": last + 1,
                    f"group{group}_start_clock": int(clocks[first]),
                    f"group{group}_end_clock": int(clocks[last]),
                    f"group{group}_start_elapsed_us": int(clocks[first] - first_clock),
                    f"group{group}_end_elapsed_us": int(clocks[last] - first_clock),
                })
            else:
                row.update({
                    f"group{group}_present": False,
                    f"group{group}_count": 0,
                    f"group{group}_start_rank": np.nan,
                    f"group{group}_end_rank": np.nan,
                    f"group{group}_start_clock": np.nan,
                    f"group{group}_end_clock": np.nan,
                    f"group{group}_start_elapsed_us": np.nan,
                    f"group{group}_end_elapsed_us": np.nan,
                })
        rows.append(row)
    return pd.DataFrame(rows)


def build_summary(rounds):
    rows = []
    for group in (1, 2, 3, 4):
        present = rounds[rounds[f"group{group}_present"]]
        starts = present[f"group{group}_start_elapsed_us"].dropna()
        ends = present[f"group{group}_end_elapsed_us"].dropna()
        rows.append({
            "group": group,
            "present_snapshots": len(present),
            "present_rate": len(present) / len(rounds) if len(rounds) else np.nan,
            "min_start_elapsed_us": starts.min() if len(starts) else np.nan,
            "mean_start_elapsed_us": starts.mean() if len(starts) else np.nan,
            "median_start_elapsed_us": starts.median() if len(starts) else np.nan,
            "p90_start_elapsed_us": starts.quantile(0.90) if len(starts) else np.nan,
            "max_end_elapsed_us": ends.max() if len(ends) else np.nan,
            "mean_end_elapsed_us": ends.mean() if len(ends) else np.nan,
            "median_end_elapsed_us": ends.median() if len(ends) else np.nan,
            "min_end_elapsed_us": ends.min() if len(ends) else np.nan,
            "mean_stock_count": present[f"group{group}_count"].mean() if len(present) else np.nan,
            "max_stock_count": present[f"group{group}_count"].max() if len(present) else np.nan,
        })
    return pd.DataFrame(rows)


def plot_summary(summary, out):
    x = np.arange(len(summary))
    labels = [f"group {group}" for group in summary["group"]]
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    width = 0.24
    axes[0].bar(x - width, summary["min_start_elapsed_us"], width, label="minimum start")
    axes[0].bar(x, summary["mean_start_elapsed_us"], width, label="mean start")
    axes[0].bar(x + width, summary["max_end_elapsed_us"], width, label="latest end")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("elapsed from snapshot first (µs)")
    axes[0].set_title("Start and end arrival times of the four groups")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, summary["mean_stock_count"], color="#4c78a8")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("mean stocks per snapshot")
    axes[1].set_title("Mean number of stocks observed in each group")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "four_group_send_time_summary.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV containing clock, time, and integer stock_id")
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--group1-max", type=int, default=1000)
    parser.add_argument("--group2-max", type=int, default=2000)
    parser.add_argument("--group4-min", type=int, default=300000)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not (0 < args.group1_max < args.group2_max < args.group4_min):
        parser.error("Require 0 < group1-max < group2-max < group4-min")

    try:
        data = read_data(args.csv, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    rounds = build_round_report(data, args.group1_max, args.group2_max, args.group4_min)
    summary = build_summary(rounds)
    out = args.out / args.csv.stem / "23_four_group_send_time_summary" / args.session
    out.mkdir(parents=True, exist_ok=True)
    rounds.to_csv(out / "group_send_time_by_round.csv", index=False)
    summary.to_csv(out / "group_send_time_summary.csv", index=False)
    plot_summary(summary, out)

    print(f"Session: {args.session} | snapshots: {len(rounds):,}")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
