"""Build groups from pairwise arrival order, without using increasing segments.

For a pair ``a < b``, the pair is stable when it is jointly observed at least
once and ``b`` never arrives before ``a``.  This is stricter than merely
requiring every stock to arrive after stock 1.  The latter is reported as an
anchor-relative follower set, while the greedy groups require the property for
every pair inside a group.
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from _stock1_follower_common import add_common_arguments, read_data


def build_pairwise_after_graph(data, codes):
    """Return a symmetric bit-mask graph of pairs with stable arrival order.

    A Python integer is used as a bit set.  For each higher stock in a round,
    the lower stock IDs appearing later are recorded as violations.  This
    avoids constructing every pair for every round while still checking all
    observed snapshots.
    """

    code_to_index = {int(code): index for index, code in enumerate(codes)}
    joint_masks = [0] * len(codes)
    violation_masks = [0] * len(codes)

    for _, frame in data.groupby("time", sort=False, observed=True):
        frame = frame.sort_values("clock", kind="stable")
        indices = [code_to_index[int(stock)] for stock in frame["stock_id"]]
        present_mask = 0
        for index in indices:
            present_mask |= 1 << index

        suffix_mask = 0
        for index in reversed(indices):
            own_bit = 1 << index
            joint_masks[index] |= present_mask ^ own_bit
            lower_ids_after = suffix_mask & (own_bit - 1)
            violation_masks[index] |= lower_ids_after
            suffix_mask |= own_bit

    stable_masks = [0] * len(codes)
    stable_edge_count = 0
    for high in range(len(codes)):
        lower_observed = joint_masks[high] & ((1 << high) - 1)
        lower_stable = lower_observed & ~violation_masks[high]
        stable_edge_count += bin(lower_stable).count("1")
        remaining = lower_stable
        while remaining:
            low_bit = remaining & -remaining
            low = low_bit.bit_length() - 1
            stable_masks[high] |= low_bit
            stable_masks[low] |= 1 << high
            remaining ^= low_bit

    return joint_masks, violation_masks, stable_masks, stable_edge_count


def greedy_groups(stable_masks, reverse=False):
    order = range(len(stable_masks) - 1, -1, -1) if reverse else range(len(stable_masks))
    used = 0
    groups = []
    for head in order:
        head_bit = 1 << head
        if used & head_bit:
            continue
        members = [head]
        member_mask = head_bit
        used |= head_bit
        for candidate in order:
            candidate_bit = 1 << candidate
            if used & candidate_bit:
                continue
            if stable_masks[candidate] & member_mask == member_mask:
                members.append(candidate)
                member_mask |= candidate_bit
                used |= candidate_bit
        groups.append(members)
    return groups


def force_board_separation(stable_masks, codes, group4_min):
    """Remove every stable edge between the ordinary and 300 boards."""

    ordinary_mask = 0
    for index, code in enumerate(codes):
        if int(code) < group4_min:
            ordinary_mask |= 1 << index
    for index, code in enumerate(codes):
        if int(code) >= group4_min:
            stable_masks[index] &= ~ordinary_mask
        else:
            stable_masks[index] &= ordinary_mask
    return stable_masks


def group_reports(groups, codes, direction, group4_min):
    summary_rows = []
    member_rows = []
    for group_id, members in enumerate(groups, start=1):
        boards = {
            "300" if int(codes[member]) >= group4_min else "non300"
            for member in members
        }
        summary_rows.append(
            {
                "direction": direction,
                "group_id": group_id,
                "head_stock_id": int(codes[members[0]]),
                "group_size": len(members),
                "board": next(iter(boards)) if len(boards) == 1 else "mixed",
            }
        )
        for member_rank, member in enumerate(members, start=1):
            member_rows.append(
                {
                    "direction": direction,
                    "group_id": group_id,
                    "head_stock_id": int(codes[members[0]]),
                    "member_rank": member_rank,
                    "stock_id": int(codes[member]),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(member_rows)


def pair_rows(codes, joint_masks, violation_masks, group4_min, separate_300):
    rows = []
    for high in range(len(codes)):
        lower_observed = joint_masks[high] & ((1 << high) - 1)
        lower_violation = violation_masks[high] & lower_observed
        for low in range(high):
            observed = bool(lower_observed & (1 << low))
            if not observed:
                continue
            violated = bool(lower_violation & (1 << low))
            same_board = (int(codes[low]) >= group4_min) == (
                int(codes[high]) >= group4_min
            )
            order_ok = not violated
            rows.append(
                {
                    "stock_a": int(codes[low]),
                    "stock_b": int(codes[high]),
                    "joint_observed": True,
                    "has_order_violation": violated,
                    "stable_after_pair": order_ok,
                    "same_300_board": same_board,
                    "eligible_for_same_group": bool(
                        order_ok and (same_board or not separate_300)
                    ),
                }
            )
    return pd.DataFrame(rows)


def validate_groups(groups, codes, direction, pair_report, separate_300):
    pair_lookup = {
        (int(row.stock_a), int(row.stock_b)): row
        for row in pair_report.itertuples(index=False)
    }
    rows = []
    for group_id, members in enumerate(groups, start=1):
        stocks = sorted(int(codes[index]) for index in members)
        missing_pairs = 0
        order_violations = 0
        cross_board_pairs = 0
        for stock_a, stock_b in combinations(stocks, 2):
            row = pair_lookup.get((stock_a, stock_b))
            if row is None:
                missing_pairs += 1
                continue
            order_violations += int(row.has_order_violation)
            cross_board_pairs += int(not row.same_300_board)
        pair_count = len(stocks) * (len(stocks) - 1) // 2
        rows.append(
            {
                "direction": direction,
                "group_id": group_id,
                "group_size": len(stocks),
                "pair_count": pair_count,
                "missing_pairs": missing_pairs,
                "order_violations": order_violations,
                "cross_board_pairs": cross_board_pairs,
                "board_separation_enforced": separate_300,
                "all_pairs_satisfy": bool(
                    missing_pairs == 0
                    and order_violations == 0
                    and (not separate_300 or cross_board_pairs == 0)
                ),
            }
        )
    return pd.DataFrame(rows)


def validate_assignment(groups, codes, direction, group_validation):
    assigned = [index for group in groups for index in group]
    counts = pd.Series(assigned).value_counts() if assigned else pd.Series(dtype=int)
    duplicate_count = int((counts > 1).sum())
    assigned_set = set(assigned)
    missing_count = len(set(range(len(codes))) - assigned_set)
    return {
        "direction": direction,
        "stock_count": len(codes),
        "assigned_stock_count": len(assigned_set),
        "missing_stock_count": missing_count,
        "duplicate_assignment_count": duplicate_count,
        "group_count": len(groups),
        "invalid_group_count": int((~group_validation["all_pairs_satisfy"]).sum()),
        "all_stocks_partitioned": bool(
            len(assigned) == len(codes)
            and missing_count == 0
            and duplicate_count == 0
        ),
        "all_groups_valid": bool(group_validation["all_pairs_satisfy"].all()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument(
        "--no-separate-300",
        action="store_true",
        help="Allow groups to mix stock_id < group4-min and stock_id >= group4-min",
    )
    args = parser.parse_args()

    try:
        data = read_data(args.csv, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    codes = np.sort(data["stock_id"].unique()).astype(np.int64)
    joint_masks, violation_masks, stable_masks, stable_edge_count = build_pairwise_after_graph(
        data, codes
    )
    if not args.no_separate_300:
        stable_masks = force_board_separation(stable_masks, codes, args.group4_min)
        stable_edge_count = sum(bin(mask).count("1") for mask in stable_masks) // 2
    separate_300 = not args.no_separate_300
    ascending = greedy_groups(stable_masks, reverse=False)
    descending = greedy_groups(stable_masks, reverse=True)
    ascending_summary, ascending_members = group_reports(
        ascending, codes, "ascending_stock_id", args.group4_min
    )
    descending_summary, descending_members = group_reports(
        descending, codes, "descending_stock_id", args.group4_min
    )
    group_summary = pd.concat([ascending_summary, descending_summary], ignore_index=True)
    group_members = pd.concat([ascending_members, descending_members], ignore_index=True)
    pair_report = pair_rows(
        codes, joint_masks, violation_masks, args.group4_min, separate_300
    )
    ascending_validation = validate_groups(
        ascending, codes, "ascending_stock_id", pair_report, separate_300
    )
    descending_validation = validate_groups(
        descending, codes, "descending_stock_id", pair_report, separate_300
    )
    group_validation = pd.concat(
        [ascending_validation, descending_validation], ignore_index=True
    )
    assignment_validation = pd.DataFrame(
        [
            validate_assignment(
                ascending, codes, "ascending_stock_id", ascending_validation
            ),
            validate_assignment(
                descending, codes, "descending_stock_id", descending_validation
            ),
        ]
    )

    target_index = {int(stock): index for index, stock in enumerate(codes)}.get(
        args.target_stock
    )
    if target_index is None:
        parser.error(f"Stock {args.target_stock} is not present in the input")
    target_bit = 1 << target_index
    anchor_rows = []
    for high, stock in enumerate(codes):
        if high == target_index:
            continue
        if high <= target_index:
            continue
        observed = bool(joint_masks[high] & target_bit)
        violated = bool(violation_masks[high] & target_bit)
        if observed:
            anchor_rows.append(
                {
                    "target_stock": args.target_stock,
                    "stock_id": int(stock),
                    "joint_observed": True,
                    "order_violation_count_positive": violated,
                    "always_after_target": not violated,
                    "same_300_board_as_target": (
                        int(stock) >= args.group4_min
                    ) == (args.target_stock >= args.group4_min),
                    "eligible_for_target_board": bool(
                        (not violated)
                        and (
                            (int(stock) >= args.group4_min)
                            == (args.target_stock >= args.group4_min)
                        )
                    ),
                }
            )
    anchor_followers = pd.DataFrame(anchor_rows)

    out = args.out / args.csv.stem / "30_pairwise_after_group_scan" / args.session
    out.mkdir(parents=True, exist_ok=True)
    group_summary.to_csv(out / "greedy_group_summary.csv", index=False)
    group_members.to_csv(out / "greedy_group_members.csv", index=False)
    group_validation.to_csv(out / "group_validation.csv", index=False)
    assignment_validation.to_csv(out / "assignment_validation.csv", index=False)
    pair_report.to_csv(out / "pairwise_after_summary.csv", index=False)
    anchor_followers.to_csv(out / "stock1_anchor_after_followers.csv", index=False)
    pd.DataFrame(
        [
            {
                "session": args.session,
                "board_separation_enforced": separate_300,
                "stock_count": len(codes),
                "observed_pair_count": len(pair_report),
                "stable_after_pair_count": int(pair_report["stable_after_pair"].sum()),
                "same_board_stable_after_pair_count": int(
                    pair_report["eligible_for_same_group"].sum()
                ),
                "pairwise_order_violation_count": int(
                    pair_report["has_order_violation"].sum()
                ),
                "ascending_group_count": len(ascending),
                "descending_group_count": len(descending),
                "ascending_singleton_count": int(sum(len(group) == 1 for group in ascending)),
                "descending_singleton_count": int(
                    sum(len(group) == 1 for group in descending)
                ),
                "stable_edge_count": stable_edge_count,
                "ascending_all_stocks_partitioned": bool(
                    assignment_validation.loc[
                        assignment_validation["direction"].eq("ascending_stock_id"),
                        "all_stocks_partitioned",
                    ].iloc[0]
                ),
                "ascending_all_groups_valid": bool(
                    assignment_validation.loc[
                        assignment_validation["direction"].eq("ascending_stock_id"),
                        "all_groups_valid",
                    ].iloc[0]
                ),
                "descending_all_stocks_partitioned": bool(
                    assignment_validation.loc[
                        assignment_validation["direction"].eq("descending_stock_id"),
                        "all_stocks_partitioned",
                    ].iloc[0]
                ),
                "descending_all_groups_valid": bool(
                    assignment_validation.loc[
                        assignment_validation["direction"].eq("descending_stock_id"),
                        "all_groups_valid",
                    ].iloc[0]
                ),
            }
        ]
    ).to_csv(out / "run_summary.csv", index=False)

    print(f"Stocks scanned: {len(codes):,}")
    print(f"Observed stock pairs: {len(pair_report):,}")
    print(f"Stable pairwise-after edges: {stable_edge_count:,}")
    for row in assignment_validation.itertuples(index=False):
        print(
            f"{row.direction}: all stocks partitioned={row.all_stocks_partitioned} | "
            f"all groups valid={row.all_groups_valid} | "
            f"invalid groups={row.invalid_group_count:,}"
        )
    print(
        f"Stock {args.target_stock} always-after anchor followers: "
        f"{int(anchor_followers['always_after_target'].sum()):,}"
    )
    print(f"Ascending groups: {len(ascending):,}")
    print(f"Descending groups: {len(descending):,}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
