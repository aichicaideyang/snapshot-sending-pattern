"""Absorb greedy leftovers into a fixed number of validated core groups."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _stock1_follower_common import read_data

VALIDATOR = __import__("41_validate_merged_groups")


def find_board_members(csv, session, explicit, output_root):
    if explicit is not None:
        return explicit
    return (
        output_root
        / csv.stem
        / "40_split_board_merge_analysis"
        / session
        / "board_group_members.csv"
    )


def load_source_groups(path, direction):
    if not path.exists():
        raise ValueError(f"Cannot find {path}. Run script 40 first or pass --board-members.")
    members = pd.read_csv(path)
    required = {"direction", "board", "group_id", "stock_id"}
    missing = required - set(members.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {', '.join(sorted(missing))}")
    selected = members.loc[members["direction"].eq(direction)].copy()
    if selected.empty:
        raise ValueError(f"No groups for {direction} in {path}")
    selected["stock_id"] = selected["stock_id"].astype(int)
    groups = []
    for (board, source_group_id), frame in selected.groupby(
        ["board", "group_id"], sort=False
    ):
        groups.append(
            {
                "board": str(board),
                "source_group_id": int(source_group_id),
                "stocks": sorted(frame["stock_id"].astype(int).unique()),
            }
        )
    return selected, groups


def choose_core_groups(source_groups, core_group_count):
    ordered = sorted(
        source_groups,
        key=lambda group: (-len(group["stocks"]), group["stocks"][0]),
    )
    if len(ordered) < core_group_count:
        raise ValueError(
            f"Only {len(ordered)} source groups are available, cannot choose {core_group_count} core groups"
        )
    core = []
    for core_group_id, source in enumerate(ordered[:core_group_count], start=1):
        core.append(
            {
                "group_id": core_group_id,
                "source_board": source["board"],
                "source_group_id": source["source_group_id"],
                "stocks": list(source["stocks"]),
            }
        )
    core_stocks = {stock for group in core for stock in group["stocks"]}
    leftovers = sorted(
        stock
        for source in ordered[core_group_count:]
        for stock in source["stocks"]
        if stock not in core_stocks
    )
    return core, leftovers


def score_residuals(data, core_groups, leftovers):
    scores = {
        (stock, group["group_id"]): {
            "stock_id": stock,
            "candidate_group_id": group["group_id"],
            "pair_observations": 0,
            "order_ok_observations": 0,
            "order_violation_observations": 0,
            "tested_time_count": 0,
        }
        for stock in leftovers
        for group in core_groups
    }
    leftover_set = set(leftovers)
    for _, frame in data.groupby("time", sort=False, observed=True):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        positions = {
            int(stock): position
            for position, stock in enumerate(frame["stock_id"].astype(int))
        }
        current_leftovers = [stock for stock in leftovers if stock in positions]
        if not current_leftovers:
            continue
        for group in core_groups:
            present_members = [stock for stock in group["stocks"] if stock in positions]
            if not present_members:
                continue
            member_ids = np.asarray(present_members, dtype=np.int64)
            member_positions = np.asarray([positions[stock] for stock in present_members])
            for stock in current_leftovers:
                key = (stock, group["group_id"])
                row = scores[key]
                row["tested_time_count"] += 1
                stock_position = positions[stock]
                lower = member_ids < stock
                higher = ~lower
                violations = int(
                    (member_positions[lower] > stock_position).sum()
                    + (member_positions[higher] < stock_position).sum()
                )
                pair_count = len(present_members)
                row["pair_observations"] += pair_count
                row["order_violation_observations"] += violations
                row["order_ok_observations"] += pair_count - violations
    rows = []
    for row in scores.values():
        row["strictly_compatible"] = bool(
            row["pair_observations"] > 0 and row["order_violation_observations"] == 0
        )
        row["order_ok_rate"] = (
            row["order_ok_observations"] / row["pair_observations"]
            if row["pair_observations"]
            else np.nan
        )
        rows.append(row)
    return pd.DataFrame(rows)


def choose_assignments(score_report):
    assignments = []
    for stock_id, frame in score_report.groupby("stock_id", sort=True):
        strict = frame.loc[frame["strictly_compatible"]].sort_values(
            ["pair_observations", "tested_time_count", "candidate_group_id"],
            ascending=[False, False, True],
        )
        if strict.empty:
            selected_group = pd.NA
            selection_status = "unresolved_no_strict_candidate"
        else:
            selected_group = int(strict.iloc[0]["candidate_group_id"])
            selection_status = (
                "selected_unique_strict_candidate"
                if len(strict) == 1
                else "selected_best_of_multiple_strict_candidates"
            )
        for _, row in frame.iterrows():
            assignments.append(
                {
                    **row.to_dict(),
                    "selected_group_id": selected_group,
                    "selection_status": selection_status,
                    "selected": (
                        pd.notna(selected_group)
                        and int(row["candidate_group_id"]) == int(selected_group)
                    ),
                }
            )
    return pd.DataFrame(assignments)


def build_candidate_groups(core_groups, assignments):
    groups = {group["group_id"]: list(group["stocks"]) for group in core_groups}
    if assignments.empty or "selected" not in assignments.columns:
        return {group_id: sorted(set(stocks)) for group_id, stocks in groups.items()}
    selected = assignments.loc[assignments["selected"].eq(True)]
    for row in selected.itertuples(index=False):
        groups[int(row.selected_group_id)].append(int(row.stock_id))
    return {group_id: sorted(set(stocks)) for group_id, stocks in groups.items()}


def save_group_members(groups, out):
    rows = []
    for group_id, stocks in groups.items():
        for stock in stocks:
            rows.append({"group_id": group_id, "stock_id": stock})
    result = pd.DataFrame(rows, columns=["group_id", "stock_id"])
    result.to_csv(out / "candidate_groups.csv", index=False)
    return result


def plot_repair(score_report, core_groups, assignments, out):
    sizes = {group["group_id"]: len(group["stocks"]) for group in core_groups}
    selected = (
        assignments.loc[assignments["selected"].eq(True)]
        if not assignments.empty and "selected" in assignments.columns
        else pd.DataFrame()
    )
    for row in selected.itertuples(index=False):
        sizes[int(row.selected_group_id)] += 1
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    group_ids = sorted(sizes)
    axes[0].bar(group_ids, [sizes[group_id] for group_id in group_ids], color="#4c78a8")
    axes[0].set_xlabel("core group")
    axes[0].set_ylabel("stock count after candidate absorption")
    axes[0].set_title("Fixed-count repair result")
    axes[0].grid(axis="y", alpha=0.25)

    candidate_counts = (
        score_report.groupby("stock_id")["strictly_compatible"].sum()
        if not score_report.empty
        else pd.Series(dtype=float)
    )
    axes[1].hist(candidate_counts.to_numpy(), bins=np.arange(-0.5, 5.5, 1), color="#f28e2b")
    axes[1].set_xlabel("number of strict candidate groups")
    axes[1].set_ylabel("leftover stocks")
    axes[1].set_title("Strict placement candidates for leftovers")
    axes[1].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(out / "fixed_group_repair.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/1.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--direction", choices=("ascending_stock_id", "descending_stock_id"), default="ascending_stock_id")
    parser.add_argument("--core-group-count", type=int, default=4)
    parser.add_argument("--board-members", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results_fixed_group_repair"))
    args = parser.parse_args()
    if args.core_group_count <= 0:
        parser.error("--core-group-count must be positive")

    board_members_path = find_board_members(args.csv, args.session, args.board_members, Path("results_split_board_merge"))
    try:
        data = read_data(args.csv, args.session)
        source_members, source_groups = load_source_groups(board_members_path, args.direction)
        core_groups, leftovers = choose_core_groups(source_groups, args.core_group_count)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    score_report = score_residuals(data, core_groups, leftovers)
    assignments = choose_assignments(score_report) if not score_report.empty else pd.DataFrame()
    candidate_groups = build_candidate_groups(core_groups, assignments)
    validation_summary, violation_events = VALIDATOR.validate_groups(data, candidate_groups)

    out = args.out / args.csv.stem / "43_repair_to_fixed_group_count" / args.session
    out.mkdir(parents=True, exist_ok=True)
    source_members.to_csv(out / "source_board_group_members.csv", index=False)
    score_report.to_csv(out / "leftover_candidate_scores.csv", index=False)
    assignments.to_csv(out / "leftover_assignments.csv", index=False)
    candidate_members = save_group_members(candidate_groups, out)
    validation_summary.to_csv(out / "repaired_group_validation.csv", index=False)
    violation_events.to_csv(out / "repaired_group_order_violation_events.csv", index=False)
    plot_repair(score_report, core_groups, assignments, out)

    unresolved = (
        assignments.loc[assignments["selection_status"].eq("unresolved_no_strict_candidate"), "stock_id"].nunique()
        if not assignments.empty
        else 0
    )
    all_ordered = bool(validation_summary["all_tested_times_ordered"].all())
    final_written = False
    if unresolved == 0 and all_ordered:
        candidate_members.to_csv(out / "final_groups.csv", index=False)
        final_written = True
    pd.DataFrame(
        [
            {
                "csv": str(args.csv),
                "session": args.session,
                "direction": args.direction,
                "core_group_count": args.core_group_count,
                "source_group_count": len(source_groups),
                "core_stock_count": sum(len(group["stocks"]) for group in core_groups),
                "leftover_stock_count": len(leftovers),
                "unresolved_leftover_count": unresolved,
                "all_repaired_groups_ordered": all_ordered,
                "groups_with_order_violation": int((~validation_summary["all_tested_times_ordered"]).sum()),
                "final_groups_written": final_written,
            }
        ]
    ).to_csv(out / "run_summary.csv", index=False)

    print(f"Source groups: {len(source_groups):,} | core groups: {len(core_groups):,}")
    print(f"Leftover stocks: {len(leftovers):,} | unresolved: {unresolved:,}")
    print(f"All repaired groups ordered: {all_ordered}")
    print(f"Final groups written: {final_written}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
