"""Assign every stock to seeded groups by propagating pairwise order constraints."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _stock1_follower_common import read_data

CORE = __import__("30_pairwise_after_group_scan")
VALIDATOR = __import__("41_validate_merged_groups")


def build_pair_matrices(codes, joint_masks, violation_masks):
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
    return index, joint, violation


def candidate_report_for_stock(stock, groups, index, joint, violation):
    stock_index = index[stock]
    rows = []
    for group_id, members in groups.items():
        member_indices = [index[member] for member in members]
        pair_observations = int(joint[stock_index, member_indices].sum()) if member_indices else 0
        order_violations = int(violation[stock_index, member_indices].sum()) if member_indices else 0
        rows.append(
            {
                "stock_id": stock,
                "candidate_group_id": group_id,
                "group_member_count": len(members),
                "pair_observations": pair_observations,
                "order_violations": order_violations,
                "order_ok_rate": (
                    1 - order_violations / pair_observations if pair_observations else np.nan
                ),
                "strictly_compatible": order_violations == 0,
                "has_observed_evidence": pair_observations > 0,
                "candidate_status": (
                    "strict_compatible"
                    if pair_observations > 0 and order_violations == 0
                    else "no_observed_overlap"
                    if pair_observations == 0
                    else "order_conflict"
                ),
            }
        )
    return rows


def propagate_assignments(codes, heads, groups, index, joint, violation, assign_no_overlap):
    unassigned = set(int(stock) for stock in codes if int(stock) not in heads)
    assignment_rows = []
    candidate_rows = []
    unresolved_reasons = {}
    iteration = 0

    while unassigned:
        iteration += 1
        stock_options = {}
        for stock in sorted(unassigned):
            rows = candidate_report_for_stock(stock, groups, index, joint, violation)
            candidate_rows.extend(rows)
            observed_compatible = [
                row["candidate_group_id"]
                for row in rows
                if row["has_observed_evidence"] and row["strictly_compatible"]
            ]
            no_overlap_compatible = [
                row["candidate_group_id"]
                for row in rows
                if not row["has_observed_evidence"] and row["strictly_compatible"]
            ]
            stock_options[stock] = {
                "rows": rows,
                "observed_compatible": observed_compatible,
                "no_overlap_compatible": no_overlap_compatible,
                "conflict_group_count": len(groups) - len(observed_compatible),
            }

        forced = [
            (stock, options)
            for stock, options in stock_options.items()
            if len(options["observed_compatible"]) == 1
        ]
        if forced:
            stock, options = max(
                forced,
                key=lambda item: (
                    item[1]["conflict_group_count"],
                    sum(row["pair_observations"] for row in item[1]["rows"]),
                    -item[0],
                ),
            )
            candidate_group_id = options["observed_compatible"][0]
            reason = "forced_single_compatible_group"
        else:
            assignable = [
                (stock, options)
                for stock, options in stock_options.items()
                if options["observed_compatible"]
                or (assign_no_overlap and options["no_overlap_compatible"])
            ]
            if not assignable:
                for stock, options in stock_options.items():
                    unresolved_reasons[stock] = (
                        "conflicts_with_all_groups"
                        if not options["no_overlap_compatible"]
                        else "no_observed_overlap_to_any_group"
                    )
                break
            stock, options = max(
                assignable,
                key=lambda item: (
                    item[1]["conflict_group_count"],
                    sum(row["pair_observations"] for row in item[1]["rows"]),
                    -item[0],
                ),
            )
            candidates = options["observed_compatible"] or options["no_overlap_compatible"]
            candidate_scores = {
                row["candidate_group_id"]: row["pair_observations"]
                for row in options["rows"]
            }
            candidate_group_id = max(candidates, key=lambda group_id: (-candidate_scores[group_id], -group_id))
            reason = (
                "support_tiebreak_among_compatible_groups"
                if len(candidates) > 1
                else "single_compatible_group_after_propagation"
            )

        chosen = next(
            row for row in stock_options[stock]["rows"] if row["candidate_group_id"] == candidate_group_id
        )
        groups[candidate_group_id].append(stock)
        groups[candidate_group_id].sort()
        unassigned.remove(stock)
        assignment_rows.append(
            {
                "iteration": iteration,
                "stock_id": stock,
                "assigned_group_id": candidate_group_id,
                "assignment_reason": reason,
                "candidate_group_count_with_evidence": len(stock_options[stock]["observed_compatible"]),
                "conflict_group_count": stock_options[stock]["conflict_group_count"],
                "pair_observations_to_assigned_group": chosen["pair_observations"],
                "order_violations_to_assigned_group": chosen["order_violations"],
            }
        )

    unresolved_rows = [
        {"stock_id": stock, "unresolved_reason": reason}
        for stock, reason in sorted(unresolved_reasons.items())
    ]
    return groups, pd.DataFrame(assignment_rows), pd.DataFrame(candidate_rows), pd.DataFrame(unresolved_rows)


def save_members(groups, path):
    rows = [
        {"group_id": group_id, "stock_id": stock}
        for group_id, members in groups.items()
        for stock in sorted(members)
    ]
    result = pd.DataFrame(rows, columns=["group_id", "stock_id"])
    result.to_csv(path, index=False)
    return result


def plot_assignment(groups, assignment, unresolved, out):
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    group_ids = sorted(groups)
    axes[0].bar(group_ids, [len(groups[group_id]) for group_id in group_ids], color="#4c78a8")
    axes[0].set_xlabel("seeded group")
    axes[0].set_ylabel("stock count")
    axes[0].set_title("Seeded constraint-group sizes")
    axes[0].grid(axis="y", alpha=0.25)

    if assignment.empty:
        reasons = pd.Series(dtype=int)
    else:
        reasons = assignment["assignment_reason"].value_counts()
    if not unresolved.empty:
        reasons["unresolved"] = len(unresolved)
    axes[1].bar(reasons.index.astype(str), reasons.values, color="#f28e2b")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].set_ylabel("stock count")
    axes[1].set_title("Constraint-propagation outcomes")
    axes[1].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(out / "seeded_constraint_grouping.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/1.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--heads", nargs="+", type=int, default=[1, 2, 3, 7])
    parser.add_argument("--assign-no-overlap", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results_seeded_constraint_grouping"))
    args = parser.parse_args()
    if len(set(args.heads)) != len(args.heads):
        parser.error("--heads must be unique")

    try:
        data = read_data(args.csv, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    codes = np.sort(data["stock_id"].unique()).astype(np.int64)
    missing_heads = sorted(set(args.heads) - set(codes.tolist()))
    if missing_heads:
        parser.error(f"Seed stocks are absent from the input: {missing_heads}")
    joint_masks, violation_masks, _, _ = CORE.build_pairwise_after_graph(data, codes)
    index, joint, violation = build_pair_matrices(codes, joint_masks, violation_masks)
    groups = {group_id: [head] for group_id, head in enumerate(args.heads, start=1)}
    groups, assignment, candidate_report, unresolved = propagate_assignments(
        codes,
        set(args.heads),
        groups,
        index,
        joint,
        violation,
        args.assign_no_overlap,
    )
    validation, violation_events = VALIDATOR.validate_groups(data, groups)
    all_ordered = bool(validation["all_tested_times_ordered"].all())
    fully_assigned = len(unresolved) == 0 and sum(len(members) for members in groups.values()) == len(codes)

    out = args.out / args.csv.stem / "44_seeded_constraint_grouping" / args.session
    out.mkdir(parents=True, exist_ok=True)
    candidate_report.to_csv(out / "candidate_group_compatibility.csv", index=False)
    assignment.to_csv(out / "assignment_trace.csv", index=False)
    unresolved.to_csv(out / "unresolved_stocks.csv", index=False)
    members = save_members(groups, out / "candidate_groups.csv")
    validation.to_csv(out / "group_validation.csv", index=False)
    violation_events.to_csv(out / "group_order_violation_events.csv", index=False)
    plot_assignment(groups, assignment, unresolved, out)
    final_written = False
    if fully_assigned and all_ordered:
        members.to_csv(out / "final_groups.csv", index=False)
        final_written = True
    pd.DataFrame(
        [
            {
                "csv": str(args.csv),
                "session": args.session,
                "heads": ",".join(map(str, args.heads)),
                "stock_count": len(codes),
                "group_count": len(groups),
                "assigned_stock_count": len(codes) - len(unresolved),
                "unresolved_stock_count": len(unresolved),
                "fully_assigned": fully_assigned,
                "all_tested_times_ordered": all_ordered,
                "groups_with_order_violation": int((~validation["all_tested_times_ordered"]).sum()),
                "final_groups_written": final_written,
            }
        ]
    ).to_csv(out / "run_summary.csv", index=False)

    print(f"Stocks scanned: {len(codes):,} | seeded groups: {len(groups):,}")
    print(f"Assigned: {len(codes) - len(unresolved):,} | unresolved: {len(unresolved):,}")
    print(f"All tested times ordered: {all_ordered} | final groups written: {final_written}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
