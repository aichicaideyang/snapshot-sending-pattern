"""Run greedy-head discovery and seeded grouping on converted Shanghai snapshots.

This is the Shanghai-specific wrapper for the existing Shenzhen-style
workflow.  It expects the output of
``47_shanghai_3s_bucket_conversion.py`` or another snapshot-shaped CSV with
``clock``, ``time`` and ``stock_id`` columns.

The pipeline has two stages for both greedy directions:

1. Build the stable pairwise order graph and run the existing greedy partition.
   The first member of every greedy group is exported as a candidate head.
2. Use those candidate heads as fixed seeds and run the existing constraint
   propagation grouping.  The resulting groups are replayed against every
   snapshot and checked for within-group order violations.

The original input is never modified.  All outputs are placed under a new
``48_shanghai_grouping_pipeline`` directory.
"""

import argparse
import importlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _stock1_follower_common import read_data


PAIRWISE = importlib.import_module("30_pairwise_after_group_scan")
SEEDED = importlib.import_module("44_seeded_constraint_grouping")
VALIDATOR = importlib.import_module("41_validate_merged_groups")
CONVERTER = importlib.import_module("47_shanghai_3s_bucket_conversion")

DIRECTIONS = {
    "ascending_stock_id": False,
    "descending_stock_id": True,
}


def greedy_reports(data, codes):
    joint_masks, violation_masks, stable_masks, stable_edge_count = (
        PAIRWISE.build_pairwise_after_graph(data, codes)
    )
    reports = {}
    for direction, reverse in DIRECTIONS.items():
        groups = PAIRWISE.greedy_groups(stable_masks, reverse=reverse)
        summary_rows = []
        member_rows = []
        for group_id, members in enumerate(groups, start=1):
            stocks = [int(codes[index]) for index in members]
            head = stocks[0]
            summary_rows.append(
                {
                    "direction": direction,
                    "group_id": group_id,
                    "head_stock_id": head,
                    "group_size": len(stocks),
                    "min_stock_id": min(stocks),
                    "max_stock_id": max(stocks),
                }
            )
            for member_rank, stock_id in enumerate(stocks, start=1):
                member_rows.append(
                    {
                        "direction": direction,
                        "group_id": group_id,
                        "head_stock_id": head,
                        "member_rank": member_rank,
                        "stock_id": stock_id,
                    }
                )
        reports[direction] = {
            "groups": groups,
            "heads": [int(codes[members[0]]) for members in groups],
            "summary": pd.DataFrame(summary_rows),
            "members": pd.DataFrame(member_rows),
        }
    return reports, joint_masks, violation_masks, stable_edge_count


def save_greedy_outputs(reports, out):
    summaries = []
    members = []
    heads = []
    for direction, report in reports.items():
        summaries.append(report["summary"])
        members.append(report["members"])
        for seed_rank, head in enumerate(report["heads"], start=1):
            heads.append(
                {
                    "direction": direction,
                    "seed_rank": seed_rank,
                    "head_stock_id": head,
                }
            )
    pd.concat(summaries, ignore_index=True).to_csv(
        out / "greedy_group_summary.csv", index=False
    )
    pd.concat(members, ignore_index=True).to_csv(
        out / "greedy_group_members.csv", index=False
    )
    pd.DataFrame(heads).to_csv(out / "greedy_group_heads.csv", index=False)


def build_seeded_result(data, codes, heads, direction, out, assign_no_overlap):
    joint_masks, violation_masks, _, _ = PAIRWISE.build_pairwise_after_graph(data, codes)
    index, joint, violation = SEEDED.build_pair_matrices(
        codes, joint_masks, violation_masks
    )
    groups = {group_id: [head] for group_id, head in enumerate(heads, start=1)}
    groups, assignment, candidate_report, unresolved = SEEDED.propagate_assignments(
        codes,
        set(heads),
        groups,
        index,
        joint,
        violation,
        assign_no_overlap,
    )
    validation, violation_events = VALIDATOR.validate_groups(data, groups)
    all_ordered = bool(validation["all_tested_times_ordered"].all())
    fully_assigned = (
        len(unresolved) == 0
        and sum(len(members) for members in groups.values()) == len(codes)
    )

    direction_out = out / f"seeded_{direction}"
    direction_out.mkdir(parents=True, exist_ok=True)
    candidate_report.to_csv(
        direction_out / "candidate_group_compatibility.csv", index=False
    )
    assignment.to_csv(direction_out / "assignment_trace.csv", index=False)
    unresolved.to_csv(direction_out / "unresolved_stocks.csv", index=False)
    members = SEEDED.save_members(groups, direction_out / "candidate_groups.csv")
    validation.to_csv(direction_out / "group_validation.csv", index=False)
    violation_events.to_csv(
        direction_out / "group_order_violation_events.csv", index=False
    )
    SEEDED.plot_assignment(groups, assignment, unresolved, direction_out)
    if fully_assigned and all_ordered:
        members.to_csv(direction_out / "final_groups.csv", index=False)

    summary = {
        "seed_direction": direction,
        "seed_heads": ",".join(map(str, heads)),
        "stock_count": len(codes),
        "group_count": len(groups),
        "assigned_stock_count": len(codes) - len(unresolved),
        "unresolved_stock_count": len(unresolved),
        "fully_assigned": fully_assigned,
        "all_tested_times_ordered": all_ordered,
        "groups_with_order_violation": int(
            (~validation["all_tested_times_ordered"]).sum()
        ),
        "final_groups_written": fully_assigned and all_ordered,
    }
    pd.DataFrame([summary]).to_csv(direction_out / "run_summary.csv", index=False)
    return summary


def plot_greedy_sizes(reports, out):
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    for axis, (direction, report) in zip(axes, reports.items()):
        sizes = report["summary"]["group_size"]
        axis.bar(np.arange(len(sizes)), sizes, color="#4c78a8")
        axis.set_title(f"Greedy group sizes: {direction}")
        axis.set_xlabel("greedy group rank")
        axis.set_ylabel("stock count")
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(out / "greedy_group_sizes.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/3.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--bucket-seconds", type=float, default=3.0)
    parser.add_argument("--bucket-anchor", default="00:00:00.000")
    parser.add_argument("--deduplicate", choices=("first", "last"), default="first")
    parser.add_argument(
        "--seed-direction",
        choices=("ascending_stock_id", "descending_stock_id", "both"),
        default="both",
    )
    parser.add_argument("--assign-no-overlap", action="store_true")
    parser.add_argument(
        "--out", type=Path, default=Path("results_shanghai_grouping")
    )
    args = parser.parse_args()

    out = args.out / args.csv.stem / "48_shanghai_grouping_pipeline" / args.session
    out.mkdir(parents=True, exist_ok=True)

    conversion_out = out / "conversion"
    conversion_out.mkdir(parents=True, exist_ok=True)
    try:
        anchor_ns = CONVERTER.parse_anchor_ns(args.bucket_anchor)
        converted, before, _ = CONVERTER.read_and_bucket(
            args.csv,
            args.session,
            args.bucket_seconds,
            anchor_ns,
            args.deduplicate,
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    output_columns = [
        column for column in converted.columns if column not in ("event_time_ns", "bucket_ns")
    ]
    converted_path = conversion_out / "converted_3s.csv"
    converted[output_columns].to_csv(converted_path, index=False)
    bucket_summary = CONVERTER.build_bucket_summary(before, converted)
    order_summary = CONVERTER.build_order_summary(converted)
    bucket_summary.to_csv(conversion_out / "bucket_summary.csv", index=False)
    order_summary.to_csv(conversion_out / "bucket_order_summary.csv", index=False)
    CONVERTER.write_plots(bucket_summary, order_summary, conversion_out)

    try:
        data = read_data(converted_path, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if data.empty:
        parser.error("No rows remain after session filtering")

    codes = np.sort(data["stock_id"].unique()).astype(np.int64)
    reports, joint_masks, violation_masks, stable_edge_count = greedy_reports(data, codes)
    save_greedy_outputs(reports, out)
    plot_greedy_sizes(reports, out)

    selected = (
        list(DIRECTIONS)
        if args.seed_direction == "both"
        else [args.seed_direction]
    )
    seeded_summaries = []
    for direction in selected:
        seeded_summaries.append(
            build_seeded_result(
                data,
                codes,
                reports[direction]["heads"],
                direction,
                out,
                args.assign_no_overlap,
            )
        )

    pd.DataFrame(
        [
            {
                "csv": str(args.csv),
                "converted_csv": str(converted_path),
                "session": args.session,
                "bucket_seconds": args.bucket_seconds,
                "bucket_anchor": args.bucket_anchor,
                "deduplicate": args.deduplicate,
                "raw_row_count": len(before),
                "converted_row_count": len(converted),
                "row_count": len(data),
                "unique_stock_count": len(codes),
                "stable_edge_count": stable_edge_count,
                "ascending_greedy_group_count": len(reports["ascending_stock_id"]["groups"]),
                "descending_greedy_group_count": len(reports["descending_stock_id"]["groups"]),
                "ascending_greedy_heads": ",".join(map(str, reports["ascending_stock_id"]["heads"])),
                "descending_greedy_heads": ",".join(map(str, reports["descending_stock_id"]["heads"])),
                "seed_directions_run": ",".join(selected),
            }
        ]
    ).to_csv(out / "run_summary.csv", index=False)
    pd.DataFrame(seeded_summaries).to_csv(out / "seeded_run_summary.csv", index=False)

    print(f"Rows scanned: {len(data):,} | unique stocks: {len(codes):,}")
    for direction, report in reports.items():
        print(
            f"{direction}: greedy groups={len(report['groups']):,} | "
            f"heads={','.join(map(str, report['heads']))}"
        )
    for summary in seeded_summaries:
        print(
            f"seeded {summary['seed_direction']}: assigned="
            f"{summary['assigned_stock_count']:,}/{summary['stock_count']:,} | "
            f"unresolved={summary['unresolved_stock_count']:,} | "
            f"all tested times ordered={summary['all_tested_times_ordered']} | "
            f"final written={summary['final_groups_written']}"
        )
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
