"""Diagnose whether stock_id >= 300000 starts after a stable time threshold."""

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


def assign_groups(stock_ids, group4_min):
    return np.select(
        [
            (stock_ids >= 1) & (stock_ids <= 999),
            (stock_ids >= 1000) & (stock_ids <= 2000),
            (stock_ids >= 2001) & (stock_ids <= 2999),
            stock_ids >= group4_min,
        ],
        [1, 2, 3, 4],
        default=0,
    ).astype(np.int8)


def build_round_report(data, group4_min):
    rows = []
    for snapshot_index, (time, frame) in enumerate(
        data.groupby("time", sort=False, observed=True)
    ):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        clocks = frame["clock"].to_numpy(dtype=np.int64)
        labels = assign_groups(stocks, group4_min)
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
            if not len(positions):
                row.update({
                    f"group{group}_present": False,
                    f"group{group}_count": 0,
                    f"group{group}_start_rank": np.nan,
                    f"group{group}_start_stock_id": np.nan,
                    f"group{group}_start_clock": np.nan,
                    f"group{group}_start_elapsed_us": np.nan,
                    f"group{group}_end_elapsed_us": np.nan,
                })
                continue
            first, last = int(positions[0]), int(positions[-1])
            row.update({
                f"group{group}_present": True,
                f"group{group}_count": len(positions),
                f"group{group}_start_rank": first + 1,
                f"group{group}_start_stock_id": int(stocks[first]),
                f"group{group}_start_clock": int(clocks[first]),
                f"group{group}_start_elapsed_us": int(clocks[first] - first_clock),
                f"group{group}_end_elapsed_us": int(clocks[last] - first_clock),
            })
        row["group4_start_minus_group1_end_us"] = (
            row["group4_start_elapsed_us"] - row["group1_end_elapsed_us"]
            if row["group4_present"] and row["group1_present"] else np.nan
        )
        rows.append(row)
    return pd.DataFrame(rows)


def build_summary(rounds):
    present = rounds[rounds["group4_present"]]
    starts = present["group4_start_elapsed_us"].dropna()
    rows = [{
        "snapshots": len(rounds),
        "group4_present_snapshots": len(present),
        "group4_absent_snapshots": int((~rounds["group4_present"]).sum()),
        "group4_min_start_elapsed_us": starts.min() if len(starts) else np.nan,
        "group4_mean_start_elapsed_us": starts.mean() if len(starts) else np.nan,
        "group4_median_start_elapsed_us": starts.median() if len(starts) else np.nan,
        "group4_p10_start_elapsed_us": starts.quantile(0.10) if len(starts) else np.nan,
        "group4_p90_start_elapsed_us": starts.quantile(0.90) if len(starts) else np.nan,
        "group4_max_start_elapsed_us": starts.max() if len(starts) else np.nan,
        "group4_start_after_group1_end_rate": (
            (present["group4_start_minus_group1_end_us"] >= 0).mean()
            if len(present) else np.nan
        ),
        "earliest_group4_stock_id": (
            int(present.loc[present["group4_start_elapsed_us"].idxmin(), "group4_start_stock_id"])
            if len(present) else np.nan
        ),
    }]
    return pd.DataFrame(rows)


def build_threshold_scan(rounds, grid):
    starts = rounds.loc[rounds["group4_present"], "group4_start_elapsed_us"].dropna()
    rows = []
    for threshold in grid:
        rows.append({
            "threshold_elapsed_us": threshold,
            "group4_present_snapshots": len(starts),
            "group4_start_at_or_after_threshold": int((starts >= threshold).sum()),
            "fraction_at_or_after_threshold": (starts >= threshold).mean() if len(starts) else np.nan,
            "fraction_before_threshold": (starts < threshold).mean() if len(starts) else np.nan,
        })
    return pd.DataFrame(rows)


def make_grid(starts, step):
    if not len(starts):
        return np.array([0], dtype=np.int64)
    maximum = int(np.ceil(starts.max() / step) * step)
    return np.arange(0, maximum + step, step, dtype=np.int64)


def plot_diagnostics(rounds, threshold_scan, out):
    present = rounds[rounds["group4_present"]]
    fig, axes = plt.subplots(3, 1, figsize=(13, 11))

    x = present["snapshot_number"]
    for group, color in zip((1, 2, 3, 4), ("#4c78a8", "#bab0ab", "#54a24b", "#e45756")):
        axes[0].scatter(
            x, present.loc[:, f"group{group}_start_elapsed_us"],
            s=8, alpha=0.55, label=f"group {group}", color=color,
        )
    axes[0].set_ylabel("group start elapsed (µs)")
    axes[0].set_title("Group start time by continuous snapshot")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    if len(present):
        axes[1].hist(present["group4_start_elapsed_us"], bins=40, color="#e45756", alpha=0.8)
    axes[1].set_xlabel("group 4 first-arrival elapsed (µs)")
    axes[1].set_ylabel("snapshot count")
    axes[1].set_title("Distribution of the first group-4 arrival")
    axes[1].grid(alpha=0.25)

    axes[2].plot(
        threshold_scan["threshold_elapsed_us"],
        threshold_scan["fraction_before_threshold"],
        marker="o", color="#4c78a8",
    )
    axes[2].set_ylim(-0.02, 1.02)
    axes[2].set_xlabel("candidate threshold elapsed (µs)")
    axes[2].set_ylabel("fraction of group-4 snapshots before threshold")
    axes[2].set_title("Candidate delayed-start thresholds")
    axes[2].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "group4_start_threshold_diagnostics.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV containing clock, time, and integer stock_id")
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--group4-min", type=int, default=300000)
    parser.add_argument("--threshold-step-us", type=int, default=100,
                        help="Grid step for candidate elapsed-time thresholds")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.group4_min <= 2999 or args.threshold_step_us <= 0:
        parser.error("Require group4-min > 2999 and a positive threshold step")

    try:
        data = read_data(args.csv, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    rounds = build_round_report(data, args.group4_min)
    summary = build_summary(rounds)
    starts = rounds.loc[rounds["group4_present"], "group4_start_elapsed_us"].dropna()
    threshold_scan = build_threshold_scan(rounds, make_grid(starts, args.threshold_step_us))
    out = args.out / args.csv.stem / "25_group4_start_threshold_diagnostics" / args.session
    out.mkdir(parents=True, exist_ok=True)
    rounds.to_csv(out / "group4_start_by_round.csv", index=False)
    summary.to_csv(out / "group4_start_summary.csv", index=False)
    threshold_scan.to_csv(out / "group4_threshold_scan.csv", index=False)
    plot_diagnostics(rounds, threshold_scan, out)

    print(f"Session: {args.session} | snapshots: {len(rounds):,}")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
