"""Validate reference-day groups on a new trading day."""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _stock1_follower_common import read_data


def find_reference_results(reference_csv, session, explicit, output_root):
    if explicit is not None:
        return explicit
    candidates = [
        output_root / reference_csv.stem / "34_custom_band_after_group_scan" / session,
        output_root / reference_csv.stem / "30_pairwise_after_group_scan" / session,
        Path("results_custom_band_full")
        / reference_csv.stem
        / "34_custom_band_after_group_scan"
        / session,
        Path("results") / reference_csv.stem / "30_pairwise_after_group_scan" / session,
    ]
    for candidate in candidates:
        if (candidate / "greedy_group_members.csv").exists():
            return candidate
    return candidates[0]


def load_reference_groups(path, direction, max_stock_id):
    members_path = path / "greedy_group_members.csv"
    if not members_path.exists():
        raise ValueError(f"Cannot find {members_path}. Run the reference-day grouping first.")
    members = pd.read_csv(members_path)
    selected = members.loc[members["direction"].eq(direction)].copy()
    if selected.empty:
        raise ValueError(f"No reference groups found for {direction} in {members_path}")
    groups = {
        int(group_id): sorted(
            stock
            for stock in frame["stock_id"].astype(int).tolist()
            if stock <= max_stock_id
        )
        for group_id, frame in selected.groupby("group_id", sort=True)
    }
    groups = {group_id: stocks for group_id, stocks in groups.items() if stocks}
    return groups


def validate_groups_on_day(data, groups, max_stock_id):
    current_stocks = set(
        data.loc[data["stock_id"].le(max_stock_id), "stock_id"].astype(int).unique()
    )
    pair_stats = {}
    for group_id, stocks in groups.items():
        for stock_a, stock_b in combinations(stocks, 2):
            pair_stats[(group_id, stock_a, stock_b)] = {
                "group_id": group_id,
                "stock_a": stock_a,
                "stock_b": stock_b,
                "joint_rounds": 0,
                "order_ok_rounds": 0,
                "order_violation_rounds": 0,
                "first_violation_time": "",
            }
    violation_events = []

    for time, frame in data.groupby("time", sort=False, observed=True):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        positions = {
            int(stock): position
            for position, stock in enumerate(frame["stock_id"].astype(int))
            if stock <= max_stock_id
        }
        for group_id, stocks in groups.items():
            present = sorted(stock for stock in stocks if stock in positions)
            for stock_a, stock_b in combinations(present, 2):
                stats = pair_stats[(group_id, stock_a, stock_b)]
                stats["joint_rounds"] += 1
                if positions[stock_b] > positions[stock_a]:
                    stats["order_ok_rounds"] += 1
                else:
                    stats["order_violation_rounds"] += 1
                    if not stats["first_violation_time"]:
                        stats["first_violation_time"] = str(time)
                    violation_events.append(
                        {
                            "time": str(time),
                            "group_id": group_id,
                            "stock_a": stock_a,
                            "stock_b": stock_b,
                            "position_a": positions[stock_a] + 1,
                            "position_b": positions[stock_b] + 1,
                            "violation_type": "higher_stock_arrived_first",
                        }
                    )

    pair_rows = []
    group_rows = []
    for group_id, stocks in groups.items():
        reference_present = [stock for stock in stocks if stock in current_stocks]
        missing = [stock for stock in stocks if stock not in current_stocks]
        group_pairs = [
            row for key, row in pair_stats.items() if key[0] == group_id
        ]
        tested_pairs = [row for row in group_pairs if row["joint_rounds"] > 0]
        never_joint_pairs = [row for row in group_pairs if row["joint_rounds"] == 0]
        violation_pair_count = sum(
            row["order_violation_rounds"] > 0 for row in tested_pairs
        )
        joint_rounds = sum(row["joint_rounds"] for row in tested_pairs)
        order_violations = sum(row["order_violation_rounds"] for row in tested_pairs)
        group_rows.append(
            {
                "group_id": group_id,
                "reference_group_size": len(stocks),
                "current_present_members": len(reference_present),
                "missing_reference_members": len(missing),
                "missing_stock_ids": ",".join(map(str, missing)),
                "within_pairs": len(group_pairs),
                "tested_pairs": len(tested_pairs),
                "never_joint_pairs": len(never_joint_pairs),
                "pairs_with_order_violation": violation_pair_count,
                "joint_rounds": joint_rounds,
                "order_violation_rounds": order_violations,
                "validated_without_violation": bool(
                    violation_pair_count == 0
                    and len(never_joint_pairs) == 0
                ),
                "validated_observed_pairs_without_violation": bool(
                    violation_pair_count == 0
                ),
            }
        )
        pair_rows.extend(group_pairs)

    pair_report = pd.DataFrame(pair_rows)
    if not pair_report.empty:
        pair_report["tested_on_current_day"] = pair_report["joint_rounds"] > 0
        pair_report["stable_on_current_day"] = (
            pair_report["tested_on_current_day"]
            & pair_report["order_violation_rounds"].eq(0)
        )
    return (
        pd.DataFrame(group_rows),
        pair_report,
        pd.DataFrame(violation_events),
        current_stocks,
    )


def plot_validation(group_summary, pair_summary, out, direction):
    if group_summary.empty:
        return
    frame = group_summary.sort_values("group_id")
    x = np.arange(len(frame))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(x, frame["current_present_members"], label="present", color="#4c78a8")
    axes[0].bar(
        x,
        frame["missing_reference_members"],
        bottom=frame["current_present_members"],
        label="missing",
        color="#e45756",
    )
    axes[0].set_xticks(x, frame["group_id"].astype(str))
    axes[0].set_xlabel("reference group ID")
    axes[0].set_ylabel("stock count")
    axes[0].set_title("Reference-group coverage on current day")
    axes[0].legend()

    violation_counts = frame["pairs_with_order_violation"].to_numpy()
    never_joint = frame["never_joint_pairs"].to_numpy()
    axes[1].bar(x, violation_counts, label="order violations", color="#e45756")
    axes[1].bar(x, never_joint, bottom=violation_counts, label="never jointly observed", color="#f2cf5b")
    axes[1].set_xticks(x, frame["group_id"].astype(str))
    axes[1].set_xlabel("reference group ID")
    axes[1].set_ylabel("pair count")
    axes[1].set_title("Pair validation status")
    axes[1].legend()
    fig.suptitle(f"Reference groups on current day: {direction}")
    fig.tight_layout()
    fig.savefig(out / f"reference_group_validation_{direction}.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_csv", nargs="?", type=Path, default=Path("../data/1.csv"))
    parser.add_argument("current_csv", nargs="?", type=Path, default=Path("../data/2.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--reference-group-results", type=Path)
    parser.add_argument("--max-stock-id", type=int, default=999)
    parser.add_argument("--direction", choices=("ascending_stock_id", "descending_stock_id", "both"), default="both")
    parser.add_argument("--out", type=Path, default=Path("results_reference_validation"))
    args = parser.parse_args()
    if args.max_stock_id < 0:
        parser.error("--max-stock-id must be nonnegative")

    try:
        reference_results = find_reference_results(
            args.reference_csv, args.session, args.reference_group_results, args.out
        )
        current_data = read_data(args.current_csv, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    directions = (
        ["ascending_stock_id", "descending_stock_id"]
        if args.direction == "both"
        else [args.direction]
    )
    out = args.out / args.reference_csv.stem / f"validate_on_{args.current_csv.stem}" / args.session
    out.mkdir(parents=True, exist_ok=True)
    all_group_summaries = []
    all_pair_reports = []
    all_events = []
    for direction in directions:
        groups = load_reference_groups(reference_results, direction, args.max_stock_id)
        group_summary, pair_report, events, current_stocks = validate_groups_on_day(
            current_data, groups, args.max_stock_id
        )
        group_summary.insert(0, "direction", direction)
        if not pair_report.empty:
            pair_report.insert(0, "direction", direction)
        if not events.empty:
            events.insert(0, "direction", direction)
        group_summary.to_csv(out / f"reference_group_validation_{direction}.csv", index=False)
        pair_report.to_csv(out / f"reference_pair_validation_{direction}.csv", index=False)
        events.to_csv(out / f"reference_order_violation_events_{direction}.csv", index=False)
        plot_validation(group_summary, pair_report, out, direction)
        all_group_summaries.append(group_summary)
        all_pair_reports.append(pair_report)
        all_events.append(events)

    pd.concat(all_group_summaries, ignore_index=True).to_csv(
        out / "reference_group_validation.csv", index=False
    )
    pd.concat(all_pair_reports, ignore_index=True).to_csv(
        out / "reference_pair_validation.csv", index=False
    )
    pd.concat(all_events, ignore_index=True).to_csv(
        out / "reference_order_violation_events.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "reference_csv": str(args.reference_csv),
                "current_csv": str(args.current_csv),
                "session": args.session,
                "max_stock_id": args.max_stock_id,
                "current_stock_count_in_scope": len(
                    current_data.loc[current_data["stock_id"].le(args.max_stock_id), "stock_id"].unique()
                ),
                "directions_analyzed": ",".join(directions),
                "reference_group_results": str(reference_results),
            }
        ]
    ).to_csv(out / "run_summary.csv", index=False)

    print(f"Reference groups: {reference_results}")
    print(f"Current stocks in scope: {current_data.loc[current_data['stock_id'].le(args.max_stock_id), 'stock_id'].nunique():,}")
    for frame in all_group_summaries:
        print(
            f"{frame['direction'].iloc[0]}: groups={len(frame):,} | "
            f"groups with observed order violations="
            f"{int((frame['pairs_with_order_violation'] > 0).sum()):,} | "
            f"groups with untested pairs={int((frame['never_joint_pairs'] > 0).sum()):,}"
        )
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
