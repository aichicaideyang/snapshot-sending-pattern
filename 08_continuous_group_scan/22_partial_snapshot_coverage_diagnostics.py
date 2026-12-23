"""Check whether group-order violations are concentrated in partial snapshots."""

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


def analyze(data, expected_stock_count, group1_max, group2_max, group4_min, bin_width):
    universe = np.sort(data["stock_id"].unique())
    universe_groups = assign_groups(universe, group1_max, group2_max, group4_min)
    expected_group_counts = {
        group: int(np.count_nonzero(universe_groups == group)) for group in (1, 2, 3, 4)
    }
    denominator = expected_stock_count or len(universe)
    rows = []
    for snapshot_index, (time, frame) in enumerate(
        data.groupby("time", sort=False, observed=True)
    ):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        clocks = frame["clock"].to_numpy(dtype=np.int64)
        labels = assign_groups(stocks, group1_max, group2_max, group4_min)
        first_clock = int(clocks[0])
        group_counts = {group: int(np.count_nonzero(labels == group)) for group in (1, 2, 3, 4)}
        g1 = np.flatnonzero(labels == 1)
        g4 = np.flatnonzero(labels == 4)
        both = bool(len(g1) and len(g4))
        violation = bool(both and g4[0] < g1[-1])
        row = {
            "snapshot_index": snapshot_index,
            "snapshot_number": snapshot_index + 1,
            "time": str(time),
            "stock_count": len(stocks),
            "expected_stock_count": denominator,
            "coverage": len(stocks) / denominator if denominator else np.nan,
            "stock_count_bin_start": (len(stocks) // bin_width) * bin_width,
            "stock_count_bin_end": ((len(stocks) // bin_width) + 1) * bin_width,
            "first_clock": first_clock,
            "group1_group4_both_present": both,
            "group4_started_before_group1_finished": violation,
            "group4_start_minus_group1_end_us": (
                int(clocks[g4[0]] - clocks[g1[-1]]) if both else np.nan
            ),
            "group1_after_group4_count": (
                int(np.count_nonzero(g1 > g4[0])) if both else np.nan
            ),
        }
        row.update({f"group{group}_count": group_counts[group] for group in (1, 2, 3, 4)})
        row.update({
            f"group{group}_expected_count": expected_group_counts[group]
            for group in (1, 2, 3, 4)
        })
        row.update({
            f"group{group}_coverage": (
                group_counts[group] / expected_group_counts[group]
                if expected_group_counts[group] else np.nan
            )
            for group in (1, 2, 3, 4)
        })
        rows.append(row)

    rounds = pd.DataFrame(rows)
    bins = (
        rounds.groupby(["stock_count_bin_start", "stock_count_bin_end"], as_index=False)
        .agg(
            snapshots=("time", "size"),
            mean_stock_count=("stock_count", "mean"),
            mean_coverage=("coverage", "mean"),
            group1_group4_both_present=("group1_group4_both_present", "sum"),
            violations=("group4_started_before_group1_finished", "sum"),
            mean_group1_count=("group1_count", "mean"),
            mean_group4_count=("group4_count", "mean"),
        )
    )
    bins["violation_rate_given_both"] = bins["violations"] / bins["group1_group4_both_present"].replace(0, np.nan)
    expected = pd.DataFrame([{
        "universe_stock_count": len(universe),
        "coverage_denominator": denominator,
        "group1_universe_count": expected_group_counts[1],
        "group2_universe_count": expected_group_counts[2],
        "group3_universe_count": expected_group_counts[3],
        "group4_universe_count": expected_group_counts[4],
        "snapshots": len(rounds),
        "partial_snapshots_below_75pct": int((rounds["coverage"] < 0.75).sum()),
        "violation_snapshots": int(rounds["group4_started_before_group1_finished"].sum()),
    }])
    return rounds, bins, expected


def plot_diagnostics(rounds, bins, out):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    x = rounds["snapshot_number"]
    axes[0].plot(x, rounds["stock_count"], linewidth=0.8, color="#4c78a8")
    violations = rounds["group4_started_before_group1_finished"]
    axes[0].scatter(x[violations], rounds.loc[violations, "stock_count"], color="#e45756", s=18, label="group4 before group1 finished")
    axes[0].set_ylabel("stocks in snapshot")
    axes[0].set_title("Snapshot coverage and group-order violations")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        bins["stock_count_bin_start"], bins["violation_rate_given_both"],
        marker="o", color="#e45756",
    )
    axes[1].set_xlabel("snapshot stock-count bin start")
    axes[1].set_ylabel("violation rate given groups 1 and 4 present")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "partial_snapshot_coverage_diagnostics.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV containing clock, time, and integer stock_id")
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--expected-stock-count", type=int,
                        help="Coverage denominator, for example 2000. Default uses unique stocks in the file")
    parser.add_argument("--bin-width", type=int, default=100,
                        help="Stock-count bin width, default 100")
    parser.add_argument("--group1-max", type=int, default=1000)
    parser.add_argument("--group2-max", type=int, default=2000)
    parser.add_argument("--group4-min", type=int, default=300000)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.expected_stock_count is not None and args.expected_stock_count <= 0:
        parser.error("--expected-stock-count must be positive")
    if args.bin_width <= 0:
        parser.error("--bin-width must be positive")
    if not (0 < args.group1_max < args.group2_max < args.group4_min):
        parser.error("Require 0 < group1-max < group2-max < group4-min")

    try:
        data = read_data(args.csv, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    rounds, bins, expected = analyze(
        data, args.expected_stock_count, args.group1_max,
        args.group2_max, args.group4_min, args.bin_width,
    )
    out = args.out / args.csv.stem / "22_partial_snapshot_coverage_diagnostics" / args.session
    out.mkdir(parents=True, exist_ok=True)
    rounds.to_csv(out / "round_coverage.csv", index=False)
    bins.to_csv(out / "coverage_bin_summary.csv", index=False)
    expected.to_csv(out / "coverage_summary.csv", index=False)
    rounds.loc[rounds["group4_started_before_group1_finished"]].to_csv(
        out / "violation_coverage_cases.csv", index=False
    )
    plot_diagnostics(rounds, bins, out)

    print(f"Session: {args.session} | snapshots: {len(rounds):,}")
    print(expected.to_string(index=False))
    print(bins.to_string(index=False))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
