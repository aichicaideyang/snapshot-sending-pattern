"""Build board-specific order groups and test whether cross-board groups merge."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _stock1_follower_common import read_data

CORE = __import__("30_pairwise_after_group_scan")

CROSS_MERGE_COLUMNS = [
    "direction",
    "non300_group_id",
    "group300_id",
    "non300_group_size",
    "group300_size",
    "cross_pairs",
    "cross_pairs_observed",
    "cross_pairs_never_joint",
    "cross_pairs_order_violation",
    "cross_pairs_observed_without_violation",
    "cross_observation_count",
    "observed_order_ok_rate",
    "status",
]


def board_name(stock_id, group4_min):
    return "300" if int(stock_id) >= group4_min else "non300"


def build_board_groups(data, group4_min, direction):
    codes = np.sort(data["stock_id"].unique()).astype(np.int64)
    joint_masks, violation_masks, stable_masks, stable_edge_count = CORE.build_pairwise_after_graph(
        data, codes
    )
    boards = np.array([board_name(stock, group4_min) for stock in codes])
    stable_masks = [mask for mask in stable_masks]
    ordinary_mask = 0
    for index, board in enumerate(boards):
        if board == "non300":
            ordinary_mask |= 1 << index
    for index, board in enumerate(boards):
        if board == "300":
            stable_masks[index] &= ~ordinary_mask
        else:
            stable_masks[index] &= ordinary_mask

    groups = CORE.greedy_groups(stable_masks, reverse=direction == "descending_stock_id")
    board_groups = {"non300": [], "300": []}
    for global_group_id, members in enumerate(groups, start=1):
        board = board_name(codes[members[0]], group4_min)
        board_groups[board].append((global_group_id, members))

    summary_rows = []
    member_rows = []
    groups_by_board = {
        board: {}
        for board in ("non300", "300")
    }
    for board in ("non300", "300"):
        for local_group_id, (global_group_id, members) in enumerate(board_groups[board], start=1):
            stocks = sorted(int(codes[index]) for index in members)
            groups_by_board[board][local_group_id] = stocks
            summary_rows.append(
                {
                    "direction": direction,
                    "board": board,
                    "group_id": local_group_id,
                    "global_group_id": global_group_id,
                    "group_size": len(stocks),
                    "min_stock_id": min(stocks),
                    "max_stock_id": max(stocks),
                }
            )
            for member_rank, stock in enumerate(stocks, start=1):
                member_rows.append(
                    {
                        "direction": direction,
                        "board": board,
                        "group_id": local_group_id,
                        "global_group_id": global_group_id,
                        "member_rank": member_rank,
                        "stock_id": stock,
                    }
                )
    return (
        codes,
        joint_masks,
        violation_masks,
        groups_by_board,
        pd.DataFrame(summary_rows),
        pd.DataFrame(member_rows),
        stable_edge_count,
    )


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


def summarize_internal(groups, index, joint, violation, direction, board):
    rows = []
    for group_id, stocks in groups.items():
        ids = [index[stock] for stock in stocks]
        if len(ids) < 2:
            rows.append(
                {
                    "direction": direction,
                    "board": board,
                    "group_id": group_id,
                    "group_size": len(ids),
                    "within_pairs": 0,
                    "within_pairs_never_joint": 0,
                    "within_pairs_order_violation": 0,
                    "within_pairs_observed_without_violation": 0,
                    "within_strictly_valid": True,
                }
            )
            continue
        sub_joint = joint[np.ix_(ids, ids)]
        sub_violation = violation[np.ix_(ids, ids)]
        upper = np.triu(np.ones_like(sub_joint, dtype=bool), k=1)
        observed = upper & sub_joint
        violations = upper & sub_violation
        rows.append(
            {
                "direction": direction,
                "board": board,
                "group_id": group_id,
                "group_size": len(ids),
                "within_pairs": int(upper.sum()),
                "within_pairs_never_joint": int((upper & ~sub_joint).sum()),
                "within_pairs_order_violation": int(violations.sum()),
                "within_pairs_observed_without_violation": int((observed & ~sub_violation).sum()),
                "within_strictly_valid": bool(not violations.any()),
            }
        )
    return pd.DataFrame(rows)


def summarize_cross_board_merges(groups_non300, groups_300, index, joint, violation, direction):
    rows = []
    for non300_id, non300_stocks in groups_non300.items():
        left = [index[stock] for stock in non300_stocks]
        for group300_id, stocks300 in groups_300.items():
            right = [index[stock] for stock in stocks300]
            sub_joint = joint[np.ix_(left, right)]
            sub_violation = violation[np.ix_(left, right)]
            observed = sub_joint
            observed_violations = observed & sub_violation
            observed_without_violation = observed & ~sub_violation
            cross_pairs = int(sub_joint.size)
            observed_count = int(observed.sum())
            missing_count = cross_pairs - observed_count
            violation_count = int(observed_violations.sum())
            if violation_count:
                status = "cannot_merge"
            elif missing_count:
                status = "possible_missing_overlap"
            else:
                status = "mergeable_strict"
            rows.append(
                {
                    "direction": direction,
                    "non300_group_id": non300_id,
                    "group300_id": group300_id,
                    "non300_group_size": len(left),
                    "group300_size": len(right),
                    "cross_pairs": cross_pairs,
                    "cross_pairs_observed": observed_count,
                    "cross_pairs_never_joint": missing_count,
                    "cross_pairs_order_violation": violation_count,
                    "cross_pairs_observed_without_violation": int(observed_without_violation.sum()),
                    "cross_observation_count": int(sub_joint.sum()),
                    "observed_order_ok_rate": (
                        float(observed_without_violation.sum() / observed_count)
                        if observed_count
                        else np.nan
                    ),
                    "status": status,
                }
            )
    return pd.DataFrame(rows, columns=CROSS_MERGE_COLUMNS)


def maximum_matching(merge_report, direction, allowed_statuses):
    eligible = merge_report.loc[
        merge_report["direction"].eq(direction)
        & merge_report["status"].isin(allowed_statuses)
    ]
    left_nodes = sorted(merge_report["non300_group_id"].unique())
    right_nodes = sorted(merge_report["group300_id"].unique())
    edges = {
        left: eligible.loc[eligible["non300_group_id"].eq(left), "group300_id"].astype(int).tolist()
        for left in left_nodes
    }
    matched_right = {}

    def visit(left, seen):
        for right in edges.get(left, []):
            if right in seen:
                continue
            seen.add(right)
            if right not in matched_right or visit(matched_right[right], seen):
                matched_right[right] = left
                return True
        return False

    for left in left_nodes:
        visit(left, set())
    pairs = [
        {"non300_group_id": left, "group300_id": right}
        for right, left in sorted(matched_right.items())
    ]
    return pd.DataFrame(pairs, columns=["non300_group_id", "group300_id"])


def build_matching_report(merge_report, direction):
    strict = maximum_matching(merge_report, direction, {"mergeable_strict"})
    nonconflicting = maximum_matching(
        merge_report,
        direction,
        {"mergeable_strict", "possible_missing_overlap"},
    )
    left_count = int(merge_report.loc[merge_report["direction"].eq(direction), "non300_group_id"].nunique())
    right_count = int(merge_report.loc[merge_report["direction"].eq(direction), "group300_id"].nunique())
    strict_perfect = bool(left_count > 0 and right_count > 0 and len(strict) == left_count == right_count)
    nonconflicting_perfect = bool(
        left_count > 0 and right_count > 0 and len(nonconflicting) == left_count == right_count
    )
    if strict_perfect:
        selected = strict.copy()
        matching_type = "strict"
        status = "perfect_strict_matching"
    elif nonconflicting_perfect:
        selected = nonconflicting.copy()
        matching_type = "possible_missing_overlap"
        status = "perfect_matching_but_missing_cross_pairs"
    else:
        selected = strict if len(strict) >= len(nonconflicting) else nonconflicting
        matching_type = "partial"
        status = "no_perfect_matching"
    if not selected.empty:
        selected.insert(0, "direction", direction)
        selected["matching_type"] = matching_type
    summary = pd.DataFrame(
        [
            {
                "direction": direction,
                "non300_group_count": left_count,
                "group300_count": right_count,
                "strict_max_matching_size": len(strict),
                "nonconflicting_max_matching_size": len(nonconflicting),
                "strict_perfect_matching": strict_perfect,
                "nonconflicting_perfect_matching": nonconflicting_perfect,
                "selected_matching_type": matching_type,
                "status": status,
            }
        ]
    )
    return summary, selected


def plot_group_sizes(group_summary, out):
    if group_summary.empty:
        return
    frame = group_summary.copy()
    frame["label"] = frame["board"] + "-" + frame["group_id"].astype(str)
    frame["x"] = np.arange(len(frame))
    fig, ax = plt.subplots(figsize=(13, 5))
    colors = frame["board"].map({"non300": "#4c78a8", "300": "#f28e2b"})
    ax.bar(frame["x"], frame["group_size"], color=colors)
    ax.set_xticks(frame["x"], frame["label"], rotation=90)
    ax.set_ylabel("stock count")
    ax.set_title("Board-specific greedy group sizes")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "board_specific_group_sizes.png", dpi=180)
    plt.close(fig)


def plot_merge_matrix(merge_report, out, direction):
    frame = merge_report.loc[merge_report["direction"].eq(direction)].copy()
    if frame.empty:
        return
    left = sorted(frame["non300_group_id"].unique())
    right = sorted(frame["group300_id"].unique())
    status_values = {
        "cannot_merge": 0,
        "possible_missing_overlap": 1,
        "mergeable_strict": 2,
    }
    matrix = np.full((len(left), len(right)), np.nan)
    for row in frame.itertuples(index=False):
        matrix[left.index(row.non300_group_id), right.index(row.group300_id)] = status_values[row.status]
    fig, ax = plt.subplots(figsize=(max(6, len(right) * 0.8), max(5, len(left) * 0.6)))
    image = ax.imshow(matrix, vmin=0, vmax=2, cmap="RdYlGn", interpolation="nearest")
    ax.set_xticks(range(len(right)), [f"300-{value}" for value in right])
    ax.set_yticks(range(len(left)), [f"non300-{value}" for value in left])
    ax.set_xlabel("300-board group")
    ax.set_ylabel("non300 group")
    ax.set_title(f"Cross-board mergeability: {direction}")
    for i in range(len(left)):
        for j in range(len(right)):
            if not np.isnan(matrix[i, j]):
                ax.text(j, i, str(int(matrix[i, j])), ha="center", va="center", fontsize=9)
    colorbar = fig.colorbar(image, ax=ax, ticks=[0, 1, 2])
    colorbar.ax.set_yticklabels(["conflict", "missing overlap", "strict merge"])
    fig.tight_layout()
    fig.savefig(out / f"cross_board_mergeability_{direction}.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/1.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--group4-min", type=int, default=300000)
    parser.add_argument(
        "--direction",
        choices=("ascending_stock_id", "descending_stock_id", "both"),
        default="both",
    )
    parser.add_argument("--out", type=Path, default=Path("results_split_board_merge"))
    args = parser.parse_args()
    if args.group4_min <= 0:
        parser.error("--group4-min must be positive")

    try:
        data = read_data(args.csv, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    directions = (
        ["ascending_stock_id", "descending_stock_id"]
        if args.direction == "both"
        else [args.direction]
    )
    codes, joint_masks, violation_masks, _, _, _, stable_edge_count = build_board_groups(
        data, args.group4_min, directions[0]
    )
    index, joint, violation = build_pair_matrices(codes, joint_masks, violation_masks)

    all_group_summary = []
    all_group_members = []
    all_internal = []
    all_merge = []
    all_matching_summary = []
    all_matching = []
    merged_members = []

    for direction in directions:
        (
            _,
            _,
            _,
            groups_by_board,
            group_summary,
            group_members,
            _,
        ) = build_board_groups(data, args.group4_min, direction)
        group_summary = group_summary.copy()
        group_members = group_members.copy()
        all_group_summary.append(group_summary)
        all_group_members.append(group_members)
        internal = pd.concat(
            [
                summarize_internal(groups_by_board[board], index, joint, violation, direction, board)
                for board in ("non300", "300")
            ],
            ignore_index=True,
        )
        all_internal.append(internal)
        merge = summarize_cross_board_merges(
            groups_by_board["non300"], groups_by_board["300"], index, joint, violation, direction
        )
        all_merge.append(merge)
        matching_summary, matching = build_matching_report(merge, direction)
        all_matching_summary.append(matching_summary)
        all_matching.append(matching)
        for row in matching.itertuples(index=False):
            non300_stocks = groups_by_board["non300"][row.non300_group_id]
            stocks300 = groups_by_board["300"][row.group300_id]
            merged_group_id = f"{direction}:{row.non300_group_id}+{row.group300_id}"
            for member_rank, stock in enumerate(non300_stocks + stocks300, start=1):
                merged_members.append(
                    {
                        "direction": direction,
                        "merged_group_id": merged_group_id,
                        "non300_group_id": row.non300_group_id,
                        "group300_id": row.group300_id,
                        "matching_type": row.matching_type,
                        "member_rank": member_rank,
                        "board": board_name(stock, args.group4_min),
                        "stock_id": stock,
                    }
                )

    group_summary = pd.concat(all_group_summary, ignore_index=True)
    group_members = pd.concat(all_group_members, ignore_index=True)
    internal = pd.concat(all_internal, ignore_index=True)
    merge = pd.concat(all_merge, ignore_index=True)
    matching_summary = pd.concat(all_matching_summary, ignore_index=True)
    matching = pd.concat(all_matching, ignore_index=True) if all_matching else pd.DataFrame()
    merged_members = pd.DataFrame(merged_members)

    out = args.out / args.csv.stem / "40_split_board_merge_analysis" / args.session
    out.mkdir(parents=True, exist_ok=True)
    group_summary.to_csv(out / "board_group_summary.csv", index=False)
    group_members.to_csv(out / "board_group_members.csv", index=False)
    internal.to_csv(out / "board_internal_validation.csv", index=False)
    merge.to_csv(out / "cross_board_group_mergeability.csv", index=False)
    matching_summary.to_csv(out / "cross_board_matching_summary.csv", index=False)
    matching.to_csv(out / "cross_board_matching.csv", index=False)
    merged_members.to_csv(out / "merged_group_members.csv", index=False)
    plot_group_sizes(group_summary, out)
    for direction in directions:
        plot_merge_matrix(merge, out, direction)

    run_rows = []
    for row in matching_summary.itertuples(index=False):
        run_rows.append(
            {
                "csv": str(args.csv),
                "session": args.session,
                "group4_min": args.group4_min,
                "direction": row.direction,
                "stock_count": len(codes),
                "non300_stock_count": int((codes < args.group4_min).sum()),
                "300_stock_count": int((codes >= args.group4_min).sum()),
                "stable_edge_count_before_board_separation": stable_edge_count,
                **row._asdict(),
            }
        )
    pd.DataFrame(run_rows).to_csv(out / "run_summary.csv", index=False)

    print(f"Stocks scanned: {len(codes):,}")
    print(
        f"Board counts: non300={(codes < args.group4_min).sum():,} | "
        f"300={(codes >= args.group4_min).sum():,}"
    )
    for direction in directions:
        groups = group_summary.loc[group_summary["direction"].eq(direction)]
        print(
            f"{direction}: non300 groups={int(groups.loc[groups['board'].eq('non300'), 'group_id'].nunique()):,} | "
            f"300 groups={int(groups.loc[groups['board'].eq('300'), 'group_id'].nunique()):,}"
        )
        selected = matching_summary.loc[matching_summary["direction"].eq(direction)].iloc[0]
        print(
            f"  matching={selected['status']} | strict max={int(selected['strict_max_matching_size'])} | "
            f"nonconflicting max={int(selected['nonconflicting_max_matching_size'])}"
        )
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
