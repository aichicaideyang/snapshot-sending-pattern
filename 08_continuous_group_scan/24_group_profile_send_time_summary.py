"""Summarize send times for exact four-group and merged three-group profiles.

With the default ``--group4-min 300000`` the four groups are:

1. 1 <= stock_id <= 999
2. 1000 <= stock_id <= 2000
3. 2001 <= stock_id <= 2999
4. stock_id >= 300000

The merged three-group profile combines groups 1 and 2. Any stock_id falling
between 3000 and group4-min - 1 is reported as unassigned, so coverage is
explicitly checked instead of silently dropping those stocks.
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
    return data.drop_duplicates(["time", "stock_id"], keep="first")


def assign_groups(stock_ids, profile, group4_min):
    if profile == "four_groups":
        conditions = [
            (stock_ids >= 1) & (stock_ids <= 999),
            (stock_ids >= 1000) & (stock_ids <= 2000),
            (stock_ids >= 2001) & (stock_ids <= 2999),
            stock_ids >= group4_min,
        ]
    elif profile == "three_groups":
        conditions = [
            (stock_ids >= 1) & (stock_ids <= 2000),
            (stock_ids >= 2001) & (stock_ids <= 2999),
            stock_ids >= group4_min,
        ]
    else:
        raise ValueError(f"Unknown profile {profile}")
    choices = np.arange(1, len(conditions) + 1, dtype=np.int8)
    return np.select(conditions, choices, default=0).astype(np.int8)


def build_round_report(data, profile, group4_min):
    group_count = 4 if profile == "four_groups" else 3
    rows = []
    for snapshot_index, (time, frame) in enumerate(
        data.groupby("time", sort=False, observed=True)
    ):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        clocks = frame["clock"].to_numpy(dtype=np.int64)
        labels = assign_groups(stocks, profile, group4_min)
        first_clock = int(clocks[0])
        row = {
            "snapshot_index": snapshot_index,
            "snapshot_number": snapshot_index + 1,
            "time": str(time),
            "stock_count": len(stocks),
            "unassigned_stock_count": int(np.count_nonzero(labels == 0)),
            "first_clock": first_clock,
        }
        for group in range(1, group_count + 1):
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


def build_summary(rounds, group_count):
    rows = []
    for group in range(1, group_count + 1):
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


def build_coverage(data, group4_min, profiles):
    universe = np.sort(data["stock_id"].unique())
    rows = []
    for profile in profiles:
        labels = assign_groups(universe, profile, group4_min)
        assigned = labels > 0
        unassigned = universe[~assigned]
        rows.append({
            "profile": profile,
            "universe_unique_stocks": len(universe),
            "assigned_unique_stocks": int(assigned.sum()),
            "unassigned_unique_stocks": int((~assigned).sum()),
            "coverage_complete": bool(assigned.all()),
            "assigned_stock_fraction": assigned.mean() if len(universe) else np.nan,
            "unassigned_stock_ids": ",".join(map(str, unassigned)),
        })
    return pd.DataFrame(rows)


def plot_summary(summary_by_profile, out):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    for profile, summary in summary_by_profile.items():
        x = summary["group"].to_numpy()
        axes[0].plot(x, summary["mean_start_elapsed_us"], marker="o", label=profile)
        axes[1].plot(x, summary["max_end_elapsed_us"], marker="o", label=profile)
    axes[0].set_ylabel("mean group-start elapsed (µs)")
    axes[0].set_title("Mean start time by group profile")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].set_xlabel("group number")
    axes[1].set_ylabel("latest group-end elapsed (µs)")
    axes[1].set_title("Latest end time by group profile")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "group_profile_send_time_summary.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV containing clock, time, and integer stock_id")
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--group4-min", type=int, default=300000,
                        help="First stock_id in the last group, default 300000")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.group4_min <= 2999:
        parser.error("--group4-min must be greater than 2999")

    try:
        data = read_data(args.csv, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    profiles = ("four_groups", "three_groups")
    coverage = build_coverage(data, args.group4_min, profiles)
    out = args.out / args.csv.stem / "24_group_profile_send_time_summary" / args.session
    out.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(out / "coverage_summary.csv", index=False)

    summaries = {}
    for profile in profiles:
        profile_out = out / profile
        profile_out.mkdir(parents=True, exist_ok=True)
        rounds = build_round_report(data, profile, args.group4_min)
        summary = build_summary(rounds, 4 if profile == "four_groups" else 3)
        rounds.to_csv(profile_out / "group_send_time_by_round.csv", index=False)
        summary.to_csv(profile_out / "group_send_time_summary.csv", index=False)
        summaries[profile] = summary

    plot_summary(summaries, out)
    print(f"Session: {args.session} | snapshots: {data['time'].nunique():,}")
    print(coverage.to_string(index=False))
    for profile, summary in summaries.items():
        print(f"\n{profile}")
        print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
