"""Shared implementation for the two stock-1 follower analyses."""

from itertools import combinations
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

SUMMARY_COLUMNS = [
    "stock_a",
    "stock_b",
    "joint_rounds",
    "satisfied_rounds",
    "violation_rounds",
    "satisfied_rate",
    "always_satisfies",
    "same_segment_rounds",
    "after_rounds",
    "first_violation_time",
]

EVENT_COLUMNS = [
    "time",
    "stock_a",
    "stock_b",
    "position_a",
    "position_b",
    "segment_a",
    "segment_b",
    "same_segment",
    "higher_stock_after_lower_stock",
    "violation_type",
]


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
    # One stock should occur once per snapshot. Keep the first record if the file
    # contains a duplicate copy of the same stock at the same time.
    return data.drop_duplicates(["time", "stock_id"], keep="first")


def segment_labels(stocks, split_group4, group4_min):
    starts = stocks[1:] <= stocks[:-1]
    if split_group4:
        board4 = stocks >= group4_min
        starts |= board4[1:] != board4[:-1]
    return 1 + np.r_[0, np.cumsum(starts)]


def find_pair_results(csv, session, explicit):
    if explicit is not None:
        return explicit
    return Path("results") / csv.stem / "26_pairwise_group_clique_scan" / session


def load_target_group(pair_results, target_stock, direction):
    path = pair_results / "greedy_group_members.csv"
    if not path.exists():
        raise ValueError(f"Cannot find {path}. Run script 26 first.")
    members = pd.read_csv(path)
    members = members.loc[members["direction"].eq(direction)]
    target_rows = members.loc[members["stock_id"].eq(target_stock)]
    if target_rows.empty:
        raise ValueError(f"Stock {target_stock} is not present in {path}")
    group_id = int(target_rows.iloc[0]["group_id"])
    group = sorted(
        members.loc[members["group_id"].eq(group_id), "stock_id"].astype(int).tolist()
    )
    return group_id, group


def relation_value(mode, left_position, right_position, labels):
    if mode == "same_segment":
        return bool(labels[left_position] == labels[right_position])
    if mode == "after":
        return bool(right_position > left_position)
    raise ValueError(f"Unknown mode: {mode}")


def analyze_target(data, target_stock, candidates, mode, split_group4, group4_min):
    stats = {
        int(stock): {
            "stock_a": target_stock,
            "stock_b": int(stock),
            "joint_rounds": 0,
            "satisfied_rounds": 0,
            "violation_rounds": 0,
            "same_segment_rounds": 0,
            "after_rounds": 0,
            "first_violation_time": "",
        }
        for stock in candidates
    }
    events = []
    target_rounds = 0

    for time, frame in data.groupby("time", sort=False, observed=True):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        positions = {int(stock): position for position, stock in enumerate(stocks)}
        if target_stock not in positions:
            continue
        target_rounds += 1
        labels = segment_labels(stocks, split_group4, group4_min)
        target_position = positions[target_stock]

        for candidate in candidates:
            candidate = int(candidate)
            if candidate not in positions:
                continue
            candidate_position = positions[candidate]
            same_segment = bool(labels[target_position] == labels[candidate_position])
            candidate_after = bool(candidate_position > target_position)
            satisfied = (
                same_segment if mode == "same_segment" else candidate_after
            )
            row = stats[candidate]
            row["joint_rounds"] += 1
            row["same_segment_rounds"] += int(same_segment)
            row["after_rounds"] += int(candidate_after)
            if satisfied:
                row["satisfied_rounds"] += 1
                continue
            row["violation_rounds"] += 1
            if not row["first_violation_time"]:
                row["first_violation_time"] = str(time)
            events.append(
                {
                    "time": str(time),
                    "stock_a": target_stock,
                    "stock_b": candidate,
                    "position_a": target_position + 1,
                    "position_b": candidate_position + 1,
                    "segment_a": int(labels[target_position]),
                    "segment_b": int(labels[candidate_position]),
                    "same_segment": same_segment,
                    "higher_stock_after_lower_stock": candidate_after,
                    "violation_type": mode,
                }
            )

    rows = []
    for candidate in candidates:
        row = stats[int(candidate)]
        joint = row["joint_rounds"]
        rows.append(
            {
                **row,
                "satisfied_rate": row["satisfied_rounds"] / joint if joint else np.nan,
                "always_satisfies": bool(joint > 0 and row["violation_rounds"] == 0),
            }
        )
    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    return summary, pd.DataFrame(events, columns=EVENT_COLUMNS), target_rounds


def analyze_group_pairs(data, group_members, mode, split_group4, group4_min):
    pair_set = list(combinations(sorted(group_members), 2))
    stats = {
        pair: {
            "stock_a": pair[0],
            "stock_b": pair[1],
            "joint_rounds": 0,
            "satisfied_rounds": 0,
            "violation_rounds": 0,
            "same_segment_rounds": 0,
            "after_rounds": 0,
            "first_violation_time": "",
        }
        for pair in pair_set
    }
    events = []

    for time, frame in data.groupby("time", sort=False, observed=True):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        positions = {int(stock): position for position, stock in enumerate(stocks)}
        labels = segment_labels(stocks, split_group4, group4_min)
        for left, right in pair_set:
            if left not in positions or right not in positions:
                continue
            left_position, right_position = positions[left], positions[right]
            same_segment = bool(labels[left_position] == labels[right_position])
            higher_after = bool(right_position > left_position)
            satisfied = relation_value(mode, left_position, right_position, labels)
            row = stats[(left, right)]
            row["joint_rounds"] += 1
            row["same_segment_rounds"] += int(same_segment)
            row["after_rounds"] += int(higher_after)
            if satisfied:
                row["satisfied_rounds"] += 1
                continue
            row["violation_rounds"] += 1
            if not row["first_violation_time"]:
                row["first_violation_time"] = str(time)
            events.append(
                {
                    "time": str(time),
                    "stock_a": left,
                    "stock_b": right,
                    "position_a": left_position + 1,
                    "position_b": right_position + 1,
                    "segment_a": int(labels[left_position]),
                    "segment_b": int(labels[right_position]),
                    "same_segment": same_segment,
                    "higher_stock_after_lower_stock": higher_after,
                    "violation_type": mode,
                }
            )

    rows = []
    for pair in pair_set:
        row = stats[pair]
        joint = row["joint_rounds"]
        rows.append(
            {
                **row,
                "satisfied_rate": row["satisfied_rounds"] / joint if joint else np.nan,
                "always_satisfies": bool(joint > 0 and row["violation_rounds"] == 0),
            }
        )
    return (
        pd.DataFrame(rows, columns=SUMMARY_COLUMNS),
        pd.DataFrame(events, columns=EVENT_COLUMNS),
    )


def plot_summary(summary, out, title, target_stock):
    if summary.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(
        summary["stock_b"],
        summary["satisfied_rate"],
        c=np.where(summary["always_satisfies"], "#54a24b", "#e45756"),
        s=18,
    )
    axes[0].set_xlabel(f"candidate stock_id relative to {target_stock}")
    axes[0].set_ylabel("property satisfaction rate")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].grid(alpha=0.25)
    axes[0].set_title(title)

    always_count = int(summary["always_satisfies"].sum())
    violating_count = int((~summary["always_satisfies"]).sum())
    axes[1].bar(
        ["always satisfies", "has violation"],
        [always_count, violating_count],
        color=["#54a24b", "#e45756"],
    )
    axes[1].set_ylabel("stock count")
    axes[1].set_title("Candidate counts")
    fig.tight_layout()
    fig.savefig(out / "stock1_follower_analysis.png", dpi=180)
    plt.close(fig)


def run_analysis(args, mode, output_name, relation_label):
    try:
        data = read_data(args.csv, args.session)
        pair_results = find_pair_results(args.csv, args.session, args.pair_results)
        group_id, group_members = load_target_group(
            pair_results, args.target_stock, args.direction
        )
        all_stocks = sorted(data["stock_id"].astype(int).unique().tolist())
        candidates = [stock for stock in all_stocks if stock != args.target_stock]
        target_summary, target_events, target_rounds = analyze_target(
            data,
            args.target_stock,
            candidates,
            mode,
            not args.no_split_300,
            args.group4_min,
        )
        group_summary, group_events = analyze_group_pairs(
            data,
            group_members,
            mode,
            not args.no_split_300,
            args.group4_min,
        )
    except (OSError, ValueError, KeyError) as error:
        args.parser.error(str(error))

    out = args.out / args.csv.stem / output_name / args.session
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"stock_id": group_members}).to_csv(
        out / "target_group_members.csv", index=False
    )
    target_summary.to_csv(out / f"stock1_{mode}_summary.csv", index=False)
    target_summary.loc[target_summary["always_satisfies"]].to_csv(
        out / f"stock1_{mode}_followers.csv", index=False
    )
    target_events.to_csv(out / f"stock1_{mode}_violation_events.csv", index=False)
    group_summary.to_csv(out / "target_group_pair_summary.csv", index=False)
    group_summary.loc[~group_summary["always_satisfies"]].to_csv(
        out / "target_group_pair_violations.csv", index=False
    )
    group_events.to_csv(out / "target_group_pair_violation_events.csv", index=False)
    plot_summary(
        target_summary,
        out,
        f"Stock 1 follower analysis: {relation_label}",
        args.target_stock,
    )

    print(
        f"Property: {relation_label} | target stock: {args.target_stock} | "
        f"target rounds: {target_rounds:,}"
    )
    print(
        f"Observed stocks checked: {len(candidates):,} | "
        f"always satisfying: {int(target_summary['always_satisfies'].sum()):,}"
    )
    print(
        f"Target group: {group_id} | group size: {len(group_members):,} | "
        f"group pairs: {len(group_summary):,} | "
        f"violating pairs: {int((~group_summary['always_satisfies']).sum()):,}"
    )
    print(f"Saved to {out}")


def add_common_arguments(parser):
    parser.add_argument(
        "csv",
        nargs="?",
        type=Path,
        default=Path("../data/1.csv"),
        help="CSV containing clock, time, and integer stock_id, default ../data/1.csv",
    )
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--target-stock", type=int, default=1)
    parser.add_argument(
        "--pair-results",
        type=Path,
        help="Directory produced by 26_pairwise_group_clique_scan",
    )
    parser.add_argument(
        "--direction",
        choices=("ascending_stock_id", "descending_stock_id"),
        default="ascending_stock_id",
    )
    parser.add_argument("--group4-min", type=int, default=300000)
    parser.add_argument(
        "--no-split-300",
        action="store_true",
        help="Do not split a run when it changes between ordinary and group-4 stock IDs",
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
