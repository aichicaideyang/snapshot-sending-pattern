"""Validate final groups learned on one day against every snapshot of another day."""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _stock1_follower_common import read_data

CORE = __import__("30_pairwise_after_group_scan")


def find_groups(reference_csv, explicit, output_root):
    if explicit is not None:
        return explicit
    candidates = [
        output_root
        / reference_csv.stem
        / "44_seeded_constraint_grouping"
        / "continuous"
        / "final_groups.csv",
        Path("results_seeded_constraint_grouping")
        / reference_csv.stem
        / "44_seeded_constraint_grouping"
        / "continuous"
        / "final_groups.csv",
        Path("results_split_board_merge")
        / reference_csv.stem
        / "41_validate_merged_groups"
        / "continuous"
        / "final_groups.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def load_groups(path):
    if not path.exists():
        raise ValueError(f"Cannot find {path}. Run the grouping script first or pass --groups.")
    members = pd.read_csv(path, usecols=["group_id", "stock_id"])
    members["stock_id"] = members["stock_id"].astype(int)
    groups = {
        str(group_id): sorted(frame["stock_id"].astype(int).unique())
        for group_id, frame in members.groupby("group_id", sort=False)
    }
    if not groups:
        raise ValueError(f"No groups found in {path}")
    return members, groups


def build_pair_matrices(data):
    codes = np.sort(data["stock_id"].unique()).astype(np.int64)
    joint_masks, violation_masks, _, _ = CORE.build_pairwise_after_graph(data, codes)
    index = {int(stock): position for position, stock in enumerate(codes)}
    joint = np.zeros((len(codes), len(codes)), dtype=bool)
    violation = np.zeros((len(codes), len(codes)), dtype=bool)
    for high in range(len(codes)):
        observed_mask = joint_masks[high] & ((1 << high) - 1)
        violation_mask = violation_masks[high] & observed_mask
        remaining = observed_mask
        while remaining:
            low_bit = remaining & -remaining
            low = low_bit.bit_length() - 1
            joint[low, high] = joint[high, low] = True
            violation[low, high] = violation[high, low] = bool(violation_mask & low_bit)
            remaining ^= low_bit
    return codes, index, joint, violation


def validate_groups(data, groups, current_index, joint, violation):
    stats = {
        group_id: {
            "group_id": group_id,
            "reference_group_size": len(stocks),
            "current_present_members": 0,
            "missing_reference_members": 0,
            "missing_stock_ids": "",
            "tested_times": 0,
            "order_ok_times": 0,
            "order_violation_times": 0,
            "partial_member_times": 0,
            "full_member_times": 0,
            "pair_count_current_members": 0,
            "pairs_never_joint": 0,
            "pairs_order_violation": 0,
        }
        for group_id, stocks in groups.items()
    }
    events = []
    pair_rows = []
    current_stocks = set(current_index)

    for group_id, stocks in groups.items():
        present_reference = [stock for stock in stocks if stock in current_stocks]
        missing = [stock for stock in stocks if stock not in current_stocks]
        row = stats[group_id]
        row["current_present_members"] = len(present_reference)
        row["missing_reference_members"] = len(missing)
        row["missing_stock_ids"] = ",".join(map(str, missing))
        ids = [current_index[stock] for stock in present_reference]
        if len(ids) >= 2:
            sub_joint = joint[np.ix_(ids, ids)]
            sub_violation = violation[np.ix_(ids, ids)]
            upper = np.triu(np.ones_like(sub_joint, dtype=bool), k=1)
            row["pair_count_current_members"] = int(upper.sum())
            row["pairs_never_joint"] = int((upper & ~sub_joint).sum())
            row["pairs_order_violation"] = int((upper & sub_violation).sum())
            for left, right in combinations(present_reference, 2):
                left_index, right_index = current_index[left], current_index[right]
                pair_rows.append(
                    {
                        "group_id": group_id,
                        "stock_a": left,
                        "stock_b": right,
                        "joint_observed": bool(joint[left_index, right_index]),
                        "order_violation": bool(violation[left_index, right_index]),
                        "observed_order_ok": bool(
                            joint[left_index, right_index]
                            and not violation[left_index, right_index]
                        ),
                    }
                )

    for time, frame in data.groupby("time", sort=False, observed=True):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        positions = {
            int(stock): position
            for position, stock in enumerate(frame["stock_id"].astype(int))
        }
        for group_id, stocks in groups.items():
            row = stats[group_id]
            present = [stock for stock in stocks if stock in positions]
            if len(present) < 2:
                continue
            row["tested_times"] += 1
            if len(present) == len(stocks):
                row["full_member_times"] += 1
            else:
                row["partial_member_times"] += 1
            actual = sorted(present, key=positions.get)
            if actual == present:
                row["order_ok_times"] += 1
                continue
            row["order_violation_times"] += 1
            events.append(
                {
                    "time": str(time),
                    "group_id": group_id,
                    "present_member_count": len(present),
                    "expected_stock_order": ",".join(map(str, present)),
                    "actual_stock_order": ",".join(map(str, actual)),
                }
            )

    summary = pd.DataFrame(stats.values())
    summary["order_ok_rate"] = np.divide(
        summary["order_ok_times"],
        summary["tested_times"],
        out=np.full(len(summary), np.nan, dtype=float),
        where=summary["tested_times"].to_numpy() > 0,
    )
    summary["all_tested_times_ordered"] = summary["order_violation_times"].eq(0)
    summary["validated_observed_pairs_without_violation"] = (
        summary["pairs_order_violation"].eq(0)
    )
    summary["fully_validated_on_current_day"] = (
        summary["missing_reference_members"].eq(0)
        & summary["pairs_never_joint"].eq(0)
        & summary["pairs_order_violation"].eq(0)
        & summary["order_violation_times"].eq(0)
    )
    return (
        summary,
        pd.DataFrame(
            events,
            columns=[
                "time",
                "group_id",
                "present_member_count",
                "expected_stock_order",
                "actual_stock_order",
            ],
        ),
        pd.DataFrame(
            pair_rows,
            columns=[
                "group_id",
                "stock_a",
                "stock_b",
                "joint_observed",
                "order_violation",
                "observed_order_ok",
            ],
        ),
    )


def plot_validation(summary, out):
    frame = summary.sort_values("group_id").reset_index(drop=True)
    x = np.arange(len(frame))
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(x, frame["current_present_members"], label="present", color="#4c78a8")
    axes[0].bar(
        x,
        frame["missing_reference_members"],
        bottom=frame["current_present_members"],
        label="missing",
        color="#e45756",
    )
    axes[0].set_xticks(x, frame["group_id"], rotation=90)
    axes[0].set_ylabel("stock count")
    axes[0].set_title("Reference-group coverage on the new day")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, frame["order_violation_times"], color="#e45756", label="order violations")
    axes[1].set_xticks(x, frame["group_id"], rotation=90)
    axes[1].set_ylabel("snapshot count")
    axes[1].set_title("Group order violations on the new day")
    axes[1].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(out / "reference_groups_on_new_day.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_csv", nargs="?", type=Path, default=Path("../data/1.csv"))
    parser.add_argument("current_csv", nargs="?", type=Path, default=Path("../data/2.csv"))
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--out", type=Path, default=Path("results_cross_day_final_groups"))
    args = parser.parse_args()

    groups_path = find_groups(args.reference_csv, args.groups, args.out)
    try:
        members, groups = load_groups(groups_path)
        current_data = read_data(args.current_csv, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    codes, current_index, joint, violation = build_pair_matrices(current_data)
    summary, events, pair_report = validate_groups(
        current_data, groups, current_index, joint, violation
    )

    out = args.out / args.reference_csv.stem / f"validate_on_{args.current_csv.stem}" / args.session
    out.mkdir(parents=True, exist_ok=True)
    members.to_csv(out / "reference_final_groups.csv", index=False)
    summary.to_csv(out / "reference_group_validation.csv", index=False)
    events.to_csv(out / "reference_group_order_violation_events.csv", index=False)
    pair_report.to_csv(out / "reference_pair_validation.csv", index=False)
    plot_validation(summary, out)

    all_ordered = bool(summary["all_tested_times_ordered"].all())
    observed_pairs_ok = bool(summary["validated_observed_pairs_without_violation"].all())
    fully_validated = bool(summary["fully_validated_on_current_day"].all())
    pd.DataFrame(
        [
            {
                "reference_csv": str(args.reference_csv),
                "current_csv": str(args.current_csv),
                "groups_file": str(groups_path),
                "session": args.session,
                "reference_group_count": len(groups),
                "current_stock_count": len(codes),
                "all_tested_times_ordered": all_ordered,
                "all_observed_pairs_without_violation": observed_pairs_ok,
                "fully_validated_on_current_day": fully_validated,
                "groups_with_order_violation": int((~summary["all_tested_times_ordered"]).sum()),
                "groups_with_missing_members": int((summary["missing_reference_members"] > 0).sum()),
                "groups_with_never_joint_pairs": int((summary["pairs_never_joint"] > 0).sum()),
            }
        ]
    ).to_csv(out / "run_summary.csv", index=False)

    print(f"Reference groups: {len(groups):,} | current stocks: {len(codes):,}")
    print(
        f"All tested times ordered: {all_ordered} | "
        f"all observed pairs valid: {observed_pairs_ok} | "
        f"fully validated: {fully_validated}"
    )
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
