"""Validate four numeric stock-id groups and test whether group 1 ends before 3.

Default groups are:

* group 1: stock_id < 1000
* group 2: 1000 <= stock_id < 2000
* group 3: 2000 <= stock_id < 300000
* group 4: stock_id >= 300000

Group 2 is retained in the full sequence and is also removed in a second
sequence so that group-1 versus group-3 ordering can be tested directly.
"""

import argparse
from collections import Counter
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
        [
            stock_ids < group1_max,
            stock_ids < group2_max,
            stock_ids < group4_min,
        ],
        [1, 2, 3],
        default=4,
    ).astype(np.int8)


def compact_sequence(labels):
    result = []
    for label in labels:
        label = int(label)
        if not result or result[-1] != label:
            result.append(label)
    return result


def range_values(stocks, clocks, labels, group, first_clock):
    positions = np.flatnonzero(labels == group)
    if not len(positions):
        return {
            f"group{group}_count": 0,
            f"group{group}_start_rank": np.nan,
            f"group{group}_end_rank": np.nan,
            f"group{group}_start_elapsed_us": np.nan,
            f"group{group}_end_elapsed_us": np.nan,
            f"group{group}_start_clock": np.nan,
            f"group{group}_end_clock": np.nan,
        }
    start, end = positions[0], positions[-1]
    return {
        f"group{group}_count": int(len(positions)),
        f"group{group}_start_rank": int(start + 1),
        f"group{group}_end_rank": int(end + 1),
        f"group{group}_start_elapsed_us": int(clocks[start] - first_clock),
        f"group{group}_end_elapsed_us": int(clocks[end] - first_clock),
        f"group{group}_start_clock": int(clocks[start]),
        f"group{group}_end_clock": int(clocks[end]),
    }


def analyze(data, group1_max, group2_max, group4_min):
    rows = []
    transitions = Counter()
    for snapshot_index, (time, frame) in enumerate(
        data.groupby("time", sort=False, observed=True)
    ):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        clocks = frame["clock"].to_numpy(dtype=np.int64)
        labels = assign_groups(stocks, group1_max, group2_max, group4_min)
        first_clock = int(clocks[0])
        full_compact = compact_sequence(labels)
        filtered = labels[labels != 2]
        filtered_compact = compact_sequence(filtered)
        present = set(int(label) for label in labels)
        all_three_relevant = {1, 3}.issubset(present)
        all_four = present == {1, 2, 3, 4}

        row = {
            "snapshot_index": snapshot_index,
            "snapshot_number": snapshot_index + 1,
            "time": str(time),
            "stock_count": len(stocks),
            "first_clock": first_clock,
            "full_group_sequence": ">".join(map(str, labels)),
            "full_compact_group_sequence": ">".join(map(str, full_compact)),
            "without_group2_sequence": ">".join(map(str, filtered)),
            "without_group2_compact_sequence": ">".join(map(str, filtered_compact)),
            "present_groups": ">".join(map(str, sorted(present))),
            "all_four_present": all_four,
            "group1_group3_both_present": all_three_relevant,
            "without_group2_monotone": bool(np.all(filtered[1:] >= filtered[:-1])),
            "group1_end_before_group3_start": np.nan,
            "group1_after_group3_count": np.nan,
            "group3_start_minus_group1_end_us": np.nan,
            "group1_end_before_group4_start": np.nan,
            "group4_started_before_group1_finished": np.nan,
            "group4_start_minus_group1_end_us": np.nan,
            "within_group_order_ok": True,
        }
        for group in (1, 2, 3, 4):
            row.update(range_values(stocks, clocks, labels, group, first_clock))

        for left, right in zip(full_compact, full_compact[1:]):
            transitions[f"{left}>{right}"] += 1

        for group in (1, 2, 3, 4):
            group_stocks = stocks[labels == group]
            if len(group_stocks) > 1:
                row["within_group_order_ok"] &= bool(np.all(group_stocks[1:] >= group_stocks[:-1]))

        if all_three_relevant:
            g1_positions = np.flatnonzero(labels == 1)
            g3_positions = np.flatnonzero(labels == 3)
            g1_end = row["group1_end_clock"]
            g3_start = row["group3_start_clock"]
            row["group1_end_before_group3_start"] = bool(g1_end <= g3_start)
            row["group1_after_group3_count"] = int(np.count_nonzero(g1_positions > g3_positions[0]))
            row["group3_start_minus_group1_end_us"] = int(g3_start - g1_end)

        if {1, 4}.issubset(present):
            g1_end = row["group1_end_clock"]
            g4_start = row["group4_start_clock"]
            row["group1_end_before_group4_start"] = bool(g1_end <= g4_start)
            row["group4_started_before_group1_finished"] = bool(g4_start < g1_end)
            row["group4_start_minus_group1_end_us"] = int(g4_start - g1_end)

        rows.append(row)

    transitions = pd.DataFrame(
        [(transition, count) for transition, count in transitions.items()],
        columns=["transition", "count"],
    ).sort_values("count", ascending=False)
    return pd.DataFrame(rows), transitions


def summarize(report):
    relevant = report[report["group1_group3_both_present"]]
    group1_group4 = report[report["group1_end_before_group4_start"].notna()]
    return pd.DataFrame([{
        "snapshots": len(report),
        "group1_group3_both_present": len(relevant),
        "group1_group3_both_present_rate": len(relevant) / len(report) if len(report) else np.nan,
        "group1_end_before_group3_count": int(relevant["group1_end_before_group3_start"].sum()),
        "group1_end_before_group3_rate": relevant["group1_end_before_group3_start"].mean(),
        "group1_after_group3_violations": int((~relevant["group1_end_before_group3_start"]).sum()),
        "median_group3_start_minus_group1_end_us": relevant["group3_start_minus_group1_end_us"].median(),
        "group1_group4_both_present": len(group1_group4),
        "group1_end_before_group4_rate": group1_group4["group1_end_before_group4_start"].mean(),
        "group4_started_before_group1_finished_count": int(group1_group4["group4_started_before_group1_finished"].sum()),
        "group4_started_before_group1_finished_rate": group1_group4["group4_started_before_group1_finished"].mean(),
        "without_group2_monotone_rate": report["without_group2_monotone"].mean(),
        "within_group_order_rate": report["within_group_order_ok"].mean(),
        "snapshots_with_all_four": int(report["all_four_present"].sum()),
        "snapshots_with_group2": int(report["group2_count"].gt(0).sum()),
    }])


def plot_report(report, summary, out):
    rates = [
        summary.loc[0, "group1_end_before_group3_rate"],
        summary.loc[0, "group1_end_before_group4_rate"],
        summary.loc[0, "without_group2_monotone_rate"],
    ]
    labels = ["1 ends before 3 starts", "1 ends before 4 starts", "order monotone after removing 2"]

    fig, axes = plt.subplots(2, 1, figsize=(11, 8))
    axes[0].bar(np.arange(3), rates, color=["#4c78a8", "#f58518", "#54a24b"])
    axes[0].set_ylim(0, 1)
    axes[0].set_xticks(np.arange(3), labels, rotation=15, ha="right")
    axes[0].set_ylabel("rate")
    axes[0].set_title("Four-group sending hypothesis")
    axes[0].grid(axis="y", alpha=0.25)

    starts = [report[f"group{group}_start_elapsed_us"].mean() for group in (1, 2, 3, 4)]
    axes[1].plot([1, 2, 3, 4], starts, marker="o", color="#4c78a8")
    axes[1].set_xticks([1, 2, 3, 4], ["group 1", "group 2", "group 3", "group 4"])
    axes[1].set_ylabel("mean first-arrival elapsed (µs)")
    axes[1].set_title("Mean first-arrival time of the four groups")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "four_group_phase_validation.png", dpi=180)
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

    report, transitions = analyze(data, args.group1_max, args.group2_max, args.group4_min)
    summary = summarize(report)
    out = args.out / args.csv.stem / "20_four_group_phase_validation" / args.session
    out.mkdir(parents=True, exist_ok=True)
    report.to_csv(out / "round_validation.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    transitions.to_csv(out / "group_transition_counts.csv", index=False)
    report.loc[
        report["group1_group3_both_present"] & report["group1_end_before_group3_start"].eq(False)
    ].to_csv(out / "group1_group3_violations.csv", index=False)
    report.loc[
        report["group1_end_before_group4_start"].notna()
        & report["group4_started_before_group1_finished"].eq(True)
    ].to_csv(out / "group1_group4_violations.csv", index=False)
    plot_report(report, summary, out)

    print(f"Session: {args.session} | snapshots: {data['time'].nunique():,}")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
