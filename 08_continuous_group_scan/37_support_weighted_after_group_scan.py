"""Greedy grouping by maximum joint-observation support among valid groups."""

import argparse
import importlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

from _stock1_follower_common import read_data


CORE = importlib.import_module("30_pairwise_after_group_scan")
CUSTOM = importlib.import_module("34_custom_band_after_group_scan")


def build_joint_counts(data, codes):
    code_to_index = {int(code): index for index, code in enumerate(codes)}
    rows, cols = [], []
    round_count = 0
    for round_index, (_, frame) in enumerate(data.groupby("time", sort=False, observed=True)):
        round_count = round_index + 1
        for stock in frame["stock_id"].astype(int):
            rows.append(round_index)
            cols.append(code_to_index[int(stock)])
    presence = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(round_count, len(codes)),
    )
    return (presence.T @ presence).toarray().astype(np.int64)


def support_values(candidate, members, joint_counts):
    values = [int(joint_counts[candidate, member]) for member in members]
    if not values:
        return 0.0, 0.0, 0.0, 0
    return float(sum(values)), float(np.mean(values)), float(min(values)), len(values)


def assign_groups(stable_masks, joint_counts, codes, breaks, reverse, score):
    order = range(len(codes) - 1, -1, -1) if reverse else range(len(codes))
    groups = []
    group_masks = []
    decisions = []
    for candidate in order:
        candidate_band = CUSTOM.band_name(codes[candidate], breaks)
        eligible = []
        for group_id, (members, member_mask) in enumerate(
            zip(groups, group_masks), start=1
        ):
            same_band = all(
                CUSTOM.band_name(codes[member], breaks) == candidate_band
                for member in members
            )
            relation_ok = bool(stable_masks[candidate] & member_mask == member_mask)
            if not same_band or not relation_ok:
                continue
            sum_support, mean_support, min_support, member_count = support_values(
                candidate, members, joint_counts
            )
            selected_value = {
                "sum": sum_support,
                "mean": mean_support,
                "min": min_support,
            }[score]
            eligible.append(
                {
                    "group_id": group_id,
                    "sum_support": sum_support,
                    "mean_support": mean_support,
                    "min_support": min_support,
                    "member_count": member_count,
                    "selected_value": selected_value,
                    "head_stock_id": int(codes[members[0]]),
                }
            )

        if eligible:
            chosen = max(
                eligible,
                key=lambda row: (
                    row["selected_value"],
                    row["min_support"],
                    row["mean_support"],
                    -row["head_stock_id"],
                ),
            )
            group_id = chosen["group_id"]
            groups[group_id - 1].append(candidate)
            group_masks[group_id - 1] |= 1 << candidate
            decision = "joined_existing_group"
        else:
            groups.append([candidate])
            group_masks.append(1 << candidate)
            group_id = len(groups)
            decision = "created_new_group"

        for row in eligible:
            decisions.append(
                {
                    "traversal": "descending_stock_id" if reverse else "ascending_stock_id",
                    "candidate_stock_id": int(codes[candidate]),
                    "candidate_group_id_selected": group_id,
                    "candidate_decision": decision,
                    "candidate_group_id": row["group_id"],
                    "group_head_stock_id": row["head_stock_id"],
                    "sum_joint_support": row["sum_support"],
                    "mean_joint_support": row["mean_support"],
                    "min_joint_support": row["min_support"],
                    "group_member_count_before_join": row["member_count"],
                    "score_method": score,
                    "selected_group": row["group_id"] == group_id,
                }
            )
    return groups, decisions


def add_custom_pair_columns(pair_report, breaks):
    if pair_report.empty:
        return pd.DataFrame(
            columns=[
                "stock_a", "stock_b", "joint_observed", "has_order_violation",
                "stable_after_pair", "same_custom_band", "eligible_for_same_group",
            ]
        )
    pair_report = pair_report.copy()
    pair_report["same_custom_band"] = pair_report.apply(
        lambda row: CUSTOM.band_name(row.stock_a, breaks)
        == CUSTOM.band_name(row.stock_b, breaks),
        axis=1,
    )
    pair_report["eligible_for_same_group"] = (
        pair_report["stable_after_pair"] & pair_report["same_custom_band"]
    )
    return pair_report


def save_partition(groups, codes, direction, pair_report, breaks):
    summary, members = CUSTOM.group_reports_with_direction(groups, codes, direction, breaks)
    validation = CUSTOM.validate_groups(groups, codes, direction, pair_report, breaks)
    assignment = pd.DataFrame(
        [CUSTOM.validate_assignment(groups, codes, direction, validation)]
    )
    return summary, members, validation, assignment


def plot_group_sizes(asc_summary, desc_summary, out):
    fig, ax = plt.subplots(figsize=(12, 5))
    count = max(len(asc_summary), len(desc_summary))
    x = np.arange(count)
    asc_sizes = np.pad(asc_summary["group_size"].to_numpy(), (0, count - len(asc_summary)))
    desc_sizes = np.pad(desc_summary["group_size"].to_numpy(), (0, count - len(desc_summary)))
    ax.bar(x - 0.18, asc_sizes, width=0.36, label="ascending")
    ax.bar(x + 0.18, desc_sizes, width=0.36, label="descending")
    ax.set_xlabel("group rank")
    ax.set_ylabel("group size")
    ax.set_title("Support-weighted greedy group sizes")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "support_weighted_group_sizes.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/1.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--band-breaks", nargs="+", type=int, default=[2000, 3000, 300000])
    parser.add_argument("--score", choices=("sum", "mean", "min"), default="sum")
    parser.add_argument("--out", type=Path, default=Path("results_support_weighted"))
    args = parser.parse_args()
    if sorted(set(args.band_breaks)) != args.band_breaks or not args.band_breaks:
        parser.error("--band-breaks must be strictly increasing")

    try:
        data = read_data(args.csv, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    codes = np.sort(data["stock_id"].unique()).astype(np.int64)
    joint_counts = build_joint_counts(data, codes)
    joint_masks, violation_masks, stable_masks, _ = CORE.build_pairwise_after_graph(
        data, codes
    )
    stable_masks = CUSTOM.force_band_separation(stable_masks, codes, args.band_breaks)
    ascending, ascending_decisions = assign_groups(
        stable_masks, joint_counts, codes, args.band_breaks, False, args.score
    )
    descending, descending_decisions = assign_groups(
        stable_masks, joint_counts, codes, args.band_breaks, True, args.score
    )
    raw_pair_report = CORE.pair_rows(
        codes, joint_masks, violation_masks, group4_min=300000, separate_300=False
    )
    pair_report = add_custom_pair_columns(raw_pair_report, args.band_breaks)
    asc_summary, asc_members, asc_validation, asc_assignment = save_partition(
        ascending, codes, "ascending_stock_id", pair_report, args.band_breaks
    )
    desc_summary, desc_members, desc_validation, desc_assignment = save_partition(
        descending, codes, "descending_stock_id", pair_report, args.band_breaks
    )
    all_summary = pd.concat([asc_summary, desc_summary], ignore_index=True)
    all_members = pd.concat([asc_members, desc_members], ignore_index=True)
    all_validation = pd.concat([asc_validation, desc_validation], ignore_index=True)
    all_assignment = pd.concat([asc_assignment, desc_assignment], ignore_index=True)
    decisions = pd.DataFrame(ascending_decisions + descending_decisions)

    out = args.out / args.csv.stem / "37_support_weighted_after_group_scan" / args.session
    out.mkdir(parents=True, exist_ok=True)
    all_summary.to_csv(out / "greedy_group_summary.csv", index=False)
    all_members.to_csv(out / "greedy_group_members.csv", index=False)
    all_validation.to_csv(out / "group_validation.csv", index=False)
    all_assignment.to_csv(out / "assignment_validation.csv", index=False)
    pair_report.to_csv(out / "pairwise_after_summary.csv", index=False)
    decisions.to_csv(out / "candidate_group_support_scores.csv", index=False)
    plot_group_sizes(asc_summary, desc_summary, out)
    pd.DataFrame(
        [
            {
                "session": args.session,
                "score_method": args.score,
                "band_breaks": ",".join(map(str, args.band_breaks)),
                "stock_count": len(codes),
                "ascending_group_count": len(ascending),
                "descending_group_count": len(descending),
                "ascending_all_groups_valid": bool(asc_assignment.iloc[0]["all_groups_valid"]),
                "descending_all_groups_valid": bool(desc_assignment.iloc[0]["all_groups_valid"]),
            }
        ]
    ).to_csv(out / "run_summary.csv", index=False)

    print(f"Score method: {args.score}")
    print(f"Stocks scanned: {len(codes):,}")
    print(f"Ascending groups: {len(ascending):,} | valid={bool(asc_assignment.iloc[0]['all_groups_valid'])}")
    print(f"Descending groups: {len(descending):,} | valid={bool(desc_assignment.iloc[0]['all_groups_valid'])}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
