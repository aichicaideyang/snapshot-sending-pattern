"""Validate a three-group sending hypothesis for continuous-trading snapshots.

For each threshold, stocks are assigned as follows:

* group 1: stock_id < threshold
* group 3: stock_id > 300000
* group 2: everything between the two boundaries

The main phase hypothesis is that group 2 starts before group 1 finishes and
group 3 starts only after group 1 finishes. This script also checks whether
the observed group labels move monotonically as 1 -> 2 -> 3.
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


def group_ids(stock_ids, threshold, group3_min):
    return np.select(
        [stock_ids < threshold, stock_ids > group3_min],
        [1, 3],
        default=2,
    ).astype(np.int8)


def compact_sequence(labels):
    result = []
    for label in labels:
        label = int(label)
        if not result or result[-1] != label:
            result.append(label)
    return result


def group_range(stocks, clocks, labels, group, first_clock):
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


def analyze_threshold(data, threshold, group3_min):
    rows = []
    transitions = Counter()
    for time, frame in data.groupby("time", sort=False, observed=True):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        clocks = frame["clock"].to_numpy(dtype=np.int64)
        labels = group_ids(stocks, threshold, group3_min)
        first_clock = int(clocks[0])
        compact = compact_sequence(labels)
        first_seen = list(dict.fromkeys(int(label) for label in labels))
        present = set(first_seen)
        all_present = present == {1, 2, 3}

        row = {
            "threshold": threshold,
            "time": str(time),
            "stock_count": int(len(stocks)),
            "first_clock": first_clock,
            "group_sequence": ">".join(map(str, labels)),
            "compact_group_sequence": ">".join(map(str, compact)),
            "first_seen_order": ">".join(map(str, first_seen)),
            "present_groups": ">".join(map(str, sorted(present))),
            "present_all_three": all_present,
            "first_seen_123": first_seen == [1, 2, 3],
            "compact_123": compact == [1, 2, 3],
            "monotone_group_order": bool(np.all(labels[1:] >= labels[:-1])),
            "group1_end_before_group3_start": np.nan,
            "group2_started_before_group1_finished": np.nan,
            "two_phase_window_ok": np.nan,
            "group1_group2_overlap": np.nan,
            "group2_group3_overlap": np.nan,
            "group1_end_to_group3_start_us": np.nan,
            "within_group_order_ok": True,
        }
        for group in (1, 2, 3):
            row.update(group_range(stocks, clocks, labels, group, first_clock))

        for left, right in zip(compact, compact[1:]):
            transitions[f"{left}>{right}"] += 1

        for group in (1, 2, 3):
            group_stocks = stocks[labels == group]
            if len(group_stocks) > 1:
                row["within_group_order_ok"] &= bool(np.all(group_stocks[1:] >= group_stocks[:-1]))

        if all_present:
            g1_start = row["group1_start_clock"]
            g1_end = row["group1_end_clock"]
            g2_start = row["group2_start_clock"]
            g2_end = row["group2_end_clock"]
            g3_start = row["group3_start_clock"]
            g3_end = row["group3_end_clock"]
            row["group1_end_before_group3_start"] = bool(g1_end <= g3_start)
            row["group2_started_before_group1_finished"] = bool(g2_start <= g1_end)
            row["two_phase_window_ok"] = bool(g2_start <= g1_end <= g3_start)
            row["group1_group2_overlap"] = bool(g2_start <= g1_end and g1_start <= g2_end)
            row["group2_group3_overlap"] = bool(g3_start <= g2_end and g2_start <= g3_end)
            row["group1_end_to_group3_start_us"] = int(g3_start - g1_end)

        rows.append(row)

    report = pd.DataFrame(rows)
    transition_report = pd.DataFrame(
        [(threshold, transition, count) for transition, count in transitions.items()],
        columns=["threshold", "transition", "count"],
    ).sort_values("count", ascending=False)
    return report, transition_report


def rate(values):
    values = pd.Series(values).dropna()
    return values.mean() if len(values) else np.nan


def summarize(report):
    rows = []
    for threshold, frame in report.groupby("threshold", sort=True):
        all_three = frame[frame["present_all_three"]]
        rows.append({
            "threshold": threshold,
            "snapshots": len(frame),
            "all_three_snapshots": len(all_three),
            "all_three_rate": len(all_three) / len(frame) if len(frame) else np.nan,
            "first_seen_123_rate_all": rate(frame["first_seen_123"]),
            "first_seen_123_rate_all_three": rate(all_three["first_seen_123"]),
            "compact_123_rate_all_three": rate(all_three["compact_123"]),
            "monotone_group_order_rate_all": rate(frame["monotone_group_order"]),
            "monotone_group_order_rate_all_three": rate(all_three["monotone_group_order"]),
            "group2_started_before_group1_finished_rate": rate(all_three["group2_started_before_group1_finished"]),
            "group1_end_before_group3_start_rate": rate(all_three["group1_end_before_group3_start"]),
            "two_phase_window_rate": rate(all_three["two_phase_window_ok"]),
            "group1_group2_overlap_rate": rate(all_three["group1_group2_overlap"]),
            "group2_group3_overlap_rate": rate(all_three["group2_group3_overlap"]),
            "within_group_order_rate": rate(frame["within_group_order_ok"]),
            "mean_group1_end_to_group3_start_us": all_three["group1_end_to_group3_start_us"].mean(),
            "median_group1_end_to_group3_start_us": all_three["group1_end_to_group3_start_us"].median(),
        })
    return pd.DataFrame(rows)


def plot_summary(summary, report, out):
    thresholds = summary["threshold"].astype(str).to_numpy()
    x = np.arange(len(summary))
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    rate_columns = [
        ("first_seen_123_rate_all_three", "first seen 1>2>3"),
        ("monotone_group_order_rate_all_three", "monotone group order"),
        ("two_phase_window_rate", "two-phase window"),
    ]
    width = 0.22
    for offset, (column, label) in enumerate(rate_columns):
        axes[0].bar(x + (offset - 1) * width, summary[column], width=width, label=label)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("rate")
    axes[0].set_title("Three-group hypothesis validation")
    axes[0].set_xticks(x, thresholds)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    for threshold, frame in report.groupby("threshold", sort=True):
        starts = [frame[f"group{group}_start_elapsed_us"].mean() for group in (1, 2, 3)]
        axes[1].plot([1, 2, 3], starts, marker="o", label=f"threshold={threshold}")
    axes[1].set_xticks([1, 2, 3], ["group 1", "group 2", "group 3"])
    axes[1].set_ylabel("mean group-start elapsed (µs)")
    axes[1].set_title("Mean first-arrival time of each group")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out / "three_group_phase_validation.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV containing clock, time, and integer stock_id")
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--thresholds", nargs="+", type=int, default=[1000, 2000],
                        help="Candidate group-1 upper bounds, default 1000 2000")
    parser.add_argument("--group3-min", type=int, default=300000,
                        help="Minimum stock_id for group 3, default 300000")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not args.thresholds or any(threshold <= 0 for threshold in args.thresholds):
        parser.error("--thresholds must contain positive integers")
    if any(threshold >= args.group3_min for threshold in args.thresholds):
        parser.error("Every threshold must be smaller than --group3-min")

    try:
        data = read_data(args.csv, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    reports = []
    transitions = []
    for threshold in args.thresholds:
        report, transition_report = analyze_threshold(data, threshold, args.group3_min)
        reports.append(report)
        transitions.append(transition_report)
    report = pd.concat(reports, ignore_index=True)
    transition_report = pd.concat(transitions, ignore_index=True)
    summary = summarize(report)

    out = args.out / args.csv.stem / "18_three_group_phase_validation" / args.session
    out.mkdir(parents=True, exist_ok=True)
    report.to_csv(out / "round_validation.csv", index=False)
    summary.to_csv(out / "threshold_summary.csv", index=False)
    transition_report.to_csv(out / "group_transition_counts.csv", index=False)
    report.loc[
        report["present_all_three"] & report["two_phase_window_ok"].eq(False)
    ].to_csv(out / "two_phase_violations.csv", index=False)
    plot_summary(summary, report, out)

    print(f"Session: {args.session} | snapshots: {data['time'].nunique():,}")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
