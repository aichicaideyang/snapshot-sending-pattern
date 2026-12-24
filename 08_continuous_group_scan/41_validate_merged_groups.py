"""Replay split-board merged groups and verify their order at every snapshot."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _stock1_follower_common import read_data


def find_merged_members(csv, session, explicit, output_root):
    if explicit is not None:
        return explicit
    return (
        output_root
        / csv.stem
        / "40_split_board_merge_analysis"
        / session
        / "merged_group_members.csv"
    )


def load_groups(path):
    if not path.exists():
        raise ValueError(f"Cannot find {path}. Run script 40 first or pass --merged-members.")
    members = pd.read_csv(path)
    required = {"merged_group_id", "stock_id"}
    missing = required - set(members.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {', '.join(sorted(missing))}")
    members["stock_id"] = members["stock_id"].astype(int)
    if "direction" not in members.columns:
        members["direction"] = "provided"
    groups = {
        str(group_id): sorted(frame["stock_id"].astype(int).tolist())
        for group_id, frame in members.groupby("merged_group_id", sort=False)
    }
    if not groups:
        raise ValueError(f"No merged groups found in {path}")
    return members, groups


def clean_final_groups(members, summary, direction):
    valid_ids = set(
        summary.loc[
            summary["all_tested_times_ordered"].eq(True), "merged_group_id"
        ].astype(str)
    )
    selected = members.loc[
        members["direction"].eq(direction)
        & members["merged_group_id"].astype(str).isin(valid_ids)
    ]
    groups = []
    for _, frame in selected.groupby("merged_group_id", sort=False):
        stocks = sorted(frame["stock_id"].astype(int).unique())
        if stocks:
            groups.append(stocks)
    groups.sort(key=lambda stocks: (stocks[0], stocks))
    rows = []
    for group_id, stocks in enumerate(groups, start=1):
        rows.extend({"group_id": group_id, "stock_id": stock} for stock in stocks)
    return pd.DataFrame(rows, columns=["group_id", "stock_id"])


def validate_groups(data, groups):
    stats = {
        group_id: {
            "merged_group_id": group_id,
            "group_size": len(stocks),
            "tested_time_count": 0,
            "order_ok_time_count": 0,
            "order_violation_time_count": 0,
            "one_or_zero_present_time_count": 0,
            "partial_member_time_count": 0,
            "full_member_time_count": 0,
            "total_present_member_count": 0,
            "max_present_member_count": 0,
            "first_violation_time": "",
        }
        for group_id, stocks in groups.items()
    }
    violation_events = []

    for time, frame in data.groupby("time", sort=False, observed=True):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        positions = {
            int(stock): position
            for position, stock in enumerate(frame["stock_id"].astype(int))
        }
        for group_id, stocks in groups.items():
            present = [stock for stock in stocks if stock in positions]
            row = stats[group_id]
            row["total_present_member_count"] += len(present)
            row["max_present_member_count"] = max(row["max_present_member_count"], len(present))
            if len(present) < 2:
                row["one_or_zero_present_time_count"] += 1
                continue
            row["tested_time_count"] += 1
            if len(present) == len(stocks):
                row["full_member_time_count"] += 1
            else:
                row["partial_member_time_count"] += 1
            expected = present
            actual = sorted(present, key=positions.get)
            if actual == expected:
                row["order_ok_time_count"] += 1
                continue
            row["order_violation_time_count"] += 1
            if not row["first_violation_time"]:
                row["first_violation_time"] = str(time)
            violation_events.append(
                {
                    "time": str(time),
                    "merged_group_id": group_id,
                    "present_member_count": len(present),
                    "expected_stock_order": ",".join(map(str, expected)),
                    "actual_stock_order": ",".join(map(str, actual)),
                    "first_order_mismatch_rank": next(
                        index + 1
                        for index, (expected_stock, actual_stock) in enumerate(zip(expected, actual))
                        if expected_stock != actual_stock
                    ),
                }
            )

    summary = pd.DataFrame(stats.values())
    summary["order_ok_rate"] = np.divide(
        summary["order_ok_time_count"],
        summary["tested_time_count"],
        out=np.full(len(summary), np.nan, dtype=float),
        where=summary["tested_time_count"].to_numpy() > 0,
    )
    summary["all_tested_times_ordered"] = summary["order_violation_time_count"].eq(0)
    summary["fully_validated_without_missing_members"] = (
        summary["order_violation_time_count"].eq(0)
        & summary["partial_member_time_count"].eq(0)
    )
    events = pd.DataFrame(
        violation_events,
        columns=[
            "time",
            "merged_group_id",
            "present_member_count",
            "expected_stock_order",
            "actual_stock_order",
            "first_order_mismatch_rank",
        ],
    )
    return summary, events


def plot_validation(summary, out):
    if summary.empty:
        return
    frame = summary.sort_values("merged_group_id").reset_index(drop=True)
    x = np.arange(len(frame))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(x, frame["tested_time_count"], label="tested times", color="#4c78a8")
    axes[0].bar(
        x,
        frame["order_violation_time_count"],
        label="order violations",
        color="#e45756",
    )
    axes[0].set_xticks(x, frame["merged_group_id"], rotation=90)
    axes[0].set_ylabel("snapshot count")
    axes[0].set_title("Merged-group order validation")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, frame["order_ok_rate"], color="#59a14f")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xticks(x, frame["merged_group_id"], rotation=90)
    axes[1].set_ylabel("order-ok rate")
    axes[1].set_title("Order success rate among times with at least two members")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "merged_group_order_validation.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/1.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--merged-members", type=Path)
    parser.add_argument(
        "--final-direction",
        choices=("ascending_stock_id", "descending_stock_id"),
        default="ascending_stock_id",
        help="Direction used for the clean final_groups.csv file.",
    )
    parser.add_argument("--out", type=Path, default=Path("results_split_board_merge"))
    args = parser.parse_args()

    merged_members_path = find_merged_members(
        args.csv, args.session, args.merged_members, args.out
    )
    try:
        data = read_data(args.csv, args.session)
        members, groups = load_groups(merged_members_path)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    summary, events = validate_groups(data, groups)
    out = args.out / args.csv.stem / "41_validate_merged_groups" / args.session
    out.mkdir(parents=True, exist_ok=True)
    members.to_csv(out / "merged_group_members_validated.csv", index=False)
    summary.to_csv(out / "merged_group_validation.csv", index=False)
    events.to_csv(out / "merged_group_order_violation_events.csv", index=False)
    directions = list(members["direction"].drop_duplicates())
    final_outputs = {}
    for direction in directions:
        clean = clean_final_groups(members, summary, direction)
        final_outputs[direction] = clean
        clean.to_csv(out / f"final_groups_{direction}.csv", index=False)
    final_groups = final_outputs.get(
        args.final_direction,
        clean_final_groups(members, summary, args.final_direction),
    )
    final_groups.to_csv(out / "final_groups.csv", index=False)
    plot_validation(summary, out)

    pd.DataFrame(
        [
            {
                "csv": str(args.csv),
                "session": args.session,
                "merged_members_file": str(merged_members_path),
                "merged_group_count": len(groups),
                "all_tested_times_ordered": bool(summary["all_tested_times_ordered"].all()),
                "fully_validated_group_count": int(
                    summary["fully_validated_without_missing_members"].sum()
                ),
                "groups_with_order_violation": int(
                    (~summary["all_tested_times_ordered"]).sum()
                ),
                "total_order_violation_times": int(
                    summary["order_violation_time_count"].sum()
                ),
                "final_direction": args.final_direction,
                "final_group_count": int(final_groups["group_id"].nunique()),
                "final_stock_count": int(final_groups["stock_id"].nunique()),
            }
        ]
    ).to_csv(out / "run_summary.csv", index=False)

    print(f"Merged groups checked: {len(groups):,}")
    print(
        f"All tested times ordered: {bool(summary['all_tested_times_ordered'].all())} | "
        f"groups with violations: {int((~summary['all_tested_times_ordered']).sum()):,}"
    )
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
