"""Analyze SZE2 using only its own time, clock, and current grouping result.

This script does not read 1.csv and does not import any grouping labels from a
different trading day.  It has two independent parts:

* native-time and clock-gap diagnostics, reused from script 49
* optional replay of the current day's own greedy groups, reused from script
  31, to measure whether those many groups have a clock pattern

The default current data path is ``../data/2.csv``.  If a script-30 result is
found below the standard results directories, the current greedy groups are
analyzed automatically.  Pass ``--skip-current-groups`` to run only the raw
clock analysis.
"""

import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd


CLOCK = importlib.import_module("49_shanghai_time_clock_group_diagnostics")
GROUP = importlib.import_module("31_after_group_order_analysis")


def find_current_group_results(current_csv, explicit, out):
    if explicit is not None:
        return explicit.parent if explicit.is_file() else explicit
    stem = current_csv.stem
    candidates = [
        out / stem / "30_pairwise_after_group_scan",
        Path("results") / stem / "30_pairwise_after_group_scan",
        Path("results_pairwise_after") / stem / "30_pairwise_after_group_scan",
        Path("results_seeded_constraint_grouping") / stem / "30_pairwise_after_group_scan",
        Path("results_shanghai_grouping") / stem / "48_shanghai_grouping_pipeline",
    ]
    for root in candidates:
        if (root / "continuous" / "greedy_group_members.csv").exists():
            return root / "continuous"
        if root.exists():
            matches = sorted(root.rglob("greedy_group_members.csv"))
            if matches:
                return matches[0].parent
    for root in (Path("results"), Path("results_shanghai_grouping")):
        if not root.exists():
            continue
        matches = sorted(
            path
            for path in root.rglob("greedy_group_members.csv")
            if stem in path.parts
        )
        if matches:
            return matches[0].parent
    return None


def run_current_group_analysis(data, group_results, directions, out, top_groups):
    data_for_groups = data[["clock", "native_time", "stock_id"]].rename(
        columns={"native_time": "time"}
    )
    all_overall = []
    all_group_summary = []
    all_pair_summary = []
    all_arrival_summary = []
    all_start_pairs = []

    for direction in directions:
        groups, stock_to_group = GROUP.load_groups(group_results, direction)
        group_summary, pair_summary, violations = GROUP.analyze_rounds(
            data_for_groups, groups, stock_to_group
        )
        arrival_rounds, arrival_summary, member_events, member_summary, start_pair = (
            GROUP.analyze_arrival_timing(data_for_groups, groups, stock_to_group)
        )
        direction_out = out / f"current_groups_{direction}"
        direction_out.mkdir(parents=True, exist_ok=True)
        group_summary.to_csv(direction_out / "group_round_order_summary.csv", index=False)
        pair_summary.to_csv(direction_out / "group_pair_order_summary.csv", index=False)
        violations.to_csv(direction_out / "group_order_violation_rounds.csv", index=False)
        arrival_rounds.to_csv(direction_out / "group_arrival_by_round.csv", index=False)
        arrival_summary.to_csv(direction_out / "group_arrival_summary.csv", index=False)
        member_events.to_csv(direction_out / "group_member_arrivals.csv", index=False)
        member_summary.to_csv(direction_out / "group_member_arrival_summary.csv", index=False)
        start_pair.to_csv(direction_out / "group_start_order_summary.csv", index=False)
        GROUP.make_group_order_plots(
            group_summary, pair_summary, direction_out, direction, top_groups
        )
        GROUP.make_arrival_timing_plots(
            arrival_rounds,
            arrival_summary,
            member_summary,
            start_pair,
            direction_out,
            direction,
            top_groups,
        )
        tested = int(group_summary["rounds_tested"].sum())
        correct = int(group_summary["rounds_order_ok"].sum())
        all_overall.append(
            {
                "direction": direction,
                "group_count": len(groups),
                "stock_count": len(stock_to_group),
                "groups_with_round_violations": int(
                    (group_summary["rounds_order_violation"] > 0).sum()
                ),
                "group_round_order_ok_rate": correct / tested if tested else np.nan,
                "between_group_pairs_with_mixing": int(
                    (pair_summary["mixed_rounds"] > 0).sum()
                ),
                "stable_block_pairs": int(pair_summary["stable_block_order"].sum()),
            }
        )
        group_summary.insert(0, "direction", direction)
        pair_summary.insert(0, "direction", direction)
        arrival_summary.insert(0, "direction", direction)
        start_pair.insert(0, "direction", direction)
        all_group_summary.append(group_summary)
        all_pair_summary.append(pair_summary)
        all_arrival_summary.append(arrival_summary)
        all_start_pairs.append(start_pair)

    pd.DataFrame(all_overall).to_csv(out / "current_group_overall_summary.csv", index=False)
    pd.concat(all_group_summary, ignore_index=True).to_csv(
        out / "current_group_round_order_summary.csv", index=False
    )
    pd.concat(all_pair_summary, ignore_index=True).to_csv(
        out / "current_group_pair_order_summary.csv", index=False
    )
    pd.concat(all_arrival_summary, ignore_index=True).to_csv(
        out / "current_group_arrival_summary.csv", index=False
    )
    pd.concat(all_start_pairs, ignore_index=True).to_csv(
        out / "current_group_start_order_summary.csv", index=False
    )
    return pd.DataFrame(all_overall)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current_csv", nargs="?", type=Path, default=Path("../data/2.csv"))
    parser.add_argument("--group-results", type=Path)
    parser.add_argument(
        "--group-direction",
        choices=("ascending_stock_id", "descending_stock_id", "both"),
        default="both",
    )
    parser.add_argument("--skip-current-groups", action="store_true")
    parser.add_argument("--session", choices=("all", "continuous", "am", "pm"), default="continuous")
    parser.add_argument("--clock-units-per-second", type=float, default=1_000_000.0)
    parser.add_argument(
        "--thresholds-seconds",
        type=float,
        nargs="+",
        default=list(CLOCK.DEFAULT_THRESHOLDS_SECONDS),
    )
    parser.add_argument(
        "--detail-thresholds-seconds",
        type=float,
        nargs="+",
        default=list(CLOCK.DEFAULT_DETAIL_THRESHOLDS_SECONDS),
    )
    parser.add_argument("--top-groups", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("results_sze2_clock_pattern"))
    args = parser.parse_args()
    if args.clock_units_per_second <= 0:
        parser.error("clock-units-per-second must be positive")
    if args.top_groups <= 0:
        parser.error("top-groups must be positive")

    try:
        data = CLOCK.read_data(
            args.current_csv, args.session, args.clock_units_per_second
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    out = args.out / args.current_csv.stem / "51_sze2_current_clock_pattern" / args.session
    out.mkdir(parents=True, exist_ok=True)

    # Raw current-day clock analysis, independent of any group labels.
    native_summary, native_assignments = CLOCK.native_time_groups(data)
    native_summary.to_csv(out / "native_time_group_summary.csv", index=False)
    native_assignments.to_csv(out / "native_time_group_assignments.csv", index=False)
    pd.DataFrame(
        {
            "clock": data["clock"],
            "clock_gap": data["clock_gap"],
            "clock_gap_seconds": data["clock_gap_seconds"],
            "native_time": data["native_time"],
            "stock_id": data["stock_id"],
        }
    ).to_csv(out / "arrival_clock_gap_events.csv", index=False)
    scan = CLOCK.threshold_scan(data, args.thresholds_seconds, args.clock_units_per_second)
    scan.to_csv(out / "clock_gap_threshold_scan.csv", index=False)
    CLOCK.write_detail_assignments(
        data, args.detail_thresholds_seconds, args.clock_units_per_second, out
    )
    CLOCK.write_plots(data, native_summary, scan, out)

    group_results = None
    group_overall = pd.DataFrame()
    if not args.skip_current_groups:
        group_results = find_current_group_results(
            args.current_csv, args.group_results, args.out
        )
        if group_results is not None:
            directions = (
                ["ascending_stock_id", "descending_stock_id"]
                if args.group_direction == "both"
                else [args.group_direction]
            )
            group_overall = run_current_group_analysis(
                data, group_results, directions, out, args.top_groups
            )

    summary = {
        "current_csv": str(args.current_csv),
        "session": args.session,
        "group_results": str(group_results) if group_results is not None else "",
        "row_count": len(data),
        "unique_stock_count": int(data["stock_id"].nunique()),
        "native_time_count": int(data["event_time_ns"].nunique()),
        "median_stocks_per_native_time": native_summary["unique_stock_count"].median(),
        "p90_stocks_per_native_time": native_summary["unique_stock_count"].quantile(0.90),
        "clock_gap_median_seconds": data["clock_gap_seconds"].dropna().median(),
        "current_group_analysis_run": bool(group_results is not None),
    }
    if not group_overall.empty:
        summary["current_group_directions"] = ",".join(group_overall["direction"])
        summary["current_group_count_min"] = group_overall["group_count"].min()
        summary["current_group_count_max"] = group_overall["group_count"].max()
    pd.DataFrame([summary]).to_csv(out / "run_summary.csv", index=False)

    print(
        f"Rows scanned: {len(data):,} | stocks: {data['stock_id'].nunique():,} | "
        f"native times: {data['event_time_ns'].nunique():,}"
    )
    print(
        f"Native-time median stocks: {native_summary['unique_stock_count'].median():g} | "
        f"clock-gap median: {data['clock_gap_seconds'].dropna().median():g} s"
    )
    if group_results is None and not args.skip_current_groups:
        print("No current-day group result found. Raw clock analysis was still completed.")
    elif not group_overall.empty:
        print(group_overall.to_string(index=False))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
