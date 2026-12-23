"""Count the relative sending order of group 2 and group 4.

The default four groups are the same as script 20. This script focuses on
group 2, stock_id in [1000, 2000), and group 4, stock_id >= 300000. Groups 1
and 3 are removed from the sequence before counting patterns such as 2>4,
4>2, and 2>4>2.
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
        [stock_ids < group1_max, stock_ids < group2_max, stock_ids < group4_min],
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


def analyze(data, group1_max, group2_max, group4_min):
    rows = []
    sequence_counts = Counter()
    for time, frame in data.groupby("time", sort=False, observed=True):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        clocks = frame["clock"].to_numpy(dtype=np.int64)
        labels = assign_groups(stocks, group1_max, group2_max, group4_min)
        first_clock = int(clocks[0])
        relevant_positions = np.flatnonzero((labels == 2) | (labels == 4))
        relevant_labels = labels[relevant_positions]
        compact = compact_sequence(relevant_labels)
        sequence = ">".join(map(str, compact)) if len(compact) else "none"
        sequence_counts[sequence] += 1

        group2 = np.flatnonzero(labels == 2)
        group4 = np.flatnonzero(labels == 4)
        both = bool(len(group2) and len(group4))
        row = {
            "time": str(time),
            "stock_count": len(stocks),
            "first_clock": first_clock,
            "group2_count": len(group2),
            "group4_count": len(group4),
            "group2_group4_sequence": sequence,
            "both_present": both,
            "group2_first_rank": np.nan,
            "group2_last_rank": np.nan,
            "group4_first_rank": np.nan,
            "group4_last_rank": np.nan,
            "group2_first_elapsed_us": np.nan,
            "group2_last_elapsed_us": np.nan,
            "group4_first_elapsed_us": np.nan,
            "group4_last_elapsed_us": np.nan,
            "group2_first_before_group4_first": np.nan,
            "group2_all_before_group4": np.nan,
            "group2_after_group4_count": np.nan,
            "group4_before_group2_count": np.nan,
            "group4_first_minus_group2_last_us": np.nan,
            "full_group_sequence": ">".join(map(str, labels)),
        }
        if len(group2):
            row.update({
                "group2_first_rank": int(group2[0] + 1),
                "group2_last_rank": int(group2[-1] + 1),
                "group2_first_elapsed_us": int(clocks[group2[0]] - first_clock),
                "group2_last_elapsed_us": int(clocks[group2[-1]] - first_clock),
            })
        if len(group4):
            row.update({
                "group4_first_rank": int(group4[0] + 1),
                "group4_last_rank": int(group4[-1] + 1),
                "group4_first_elapsed_us": int(clocks[group4[0]] - first_clock),
                "group4_last_elapsed_us": int(clocks[group4[-1]] - first_clock),
            })
        if both:
            row["group2_first_before_group4_first"] = bool(group2[0] < group4[0])
            row["group2_all_before_group4"] = bool(group2[-1] < group4[0])
            row["group2_after_group4_count"] = int(np.count_nonzero(group2 > group4[0]))
            row["group4_before_group2_count"] = int(np.count_nonzero(group4 < group2[-1]))
            row["group4_first_minus_group2_last_us"] = int(clocks[group4[0]] - clocks[group2[-1]])
        rows.append(row)

    sequence_report = pd.DataFrame(
        [(sequence, count) for sequence, count in sequence_counts.items()],
        columns=["group2_group4_sequence", "snapshot_count"],
    ).sort_values("snapshot_count", ascending=False)
    return pd.DataFrame(rows), sequence_report


def summarize(report):
    both = report[report["both_present"]]
    return pd.DataFrame([{
        "snapshots": len(report),
        "both_group2_group4_present": len(both),
        "both_present_rate": len(both) / len(report) if len(report) else np.nan,
        "group2_first_before_group4_first_rate": both["group2_first_before_group4_first"].mean(),
        "group2_all_before_group4_rate": both["group2_all_before_group4"].mean(),
        "group2_all_before_group4_count": int(both["group2_all_before_group4"].sum()),
        "group2_after_group4_violation_count": int((~both["group2_all_before_group4"]).sum()),
        "median_group4_first_minus_group2_last_us": both["group4_first_minus_group2_last_us"].median(),
        "mean_group4_first_minus_group2_last_us": both["group4_first_minus_group2_last_us"].mean(),
    }])


def plot_sequences(sequence_report, out):
    if sequence_report.empty:
        return
    report = sequence_report.head(20).copy()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(report["group2_group4_sequence"], report["snapshot_count"], color="#4c78a8")
    ax.set_xlabel("compressed order of group 2 and group 4")
    ax.set_ylabel("snapshot count")
    ax.set_title("Relative order of stock-id groups 2 and 4")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "group2_group4_sequence_counts.png", dpi=180)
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

    report, sequence_report = analyze(data, args.group1_max, args.group2_max, args.group4_min)
    summary = summarize(report)
    out = args.out / args.csv.stem / "21_group2_group4_order_validation" / args.session
    out.mkdir(parents=True, exist_ok=True)
    report.to_csv(out / "round_validation.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    sequence_report.to_csv(out / "sequence_counts.csv", index=False)
    report.loc[
        report["both_present"] & report["group2_all_before_group4"].eq(False)
    ].to_csv(out / "group2_before_group4_violations.csv", index=False)
    plot_sequences(sequence_report, out)

    print(f"Session: {args.session} | snapshots: {data['time'].nunique():,}")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(sequence_report.to_string(index=False))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
