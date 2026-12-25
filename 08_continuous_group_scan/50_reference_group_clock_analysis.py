"""Analyze ``clock`` patterns in a new day using fixed groups from a reference day.

The reference groups are treated as known labels.  This script does not rerun
greedy grouping on the current day.  For every native ``time`` value in the
current CSV it records group arrival intervals, group-start order, interleaving,
and gaps between adjacent records.  It separates adjacent records from the
same reference group and adjacent records crossing two reference groups.

Defaults match the earlier SZE workflow: reference ``../data/1.csv`` and
current ``../data/2.csv``.  A group-members file can be supplied explicitly or
found below the usual ``results`` directories.
"""

import argparse
import itertools
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SESSION_WINDOWS_NS = {
    "am": (
        (9 * 3600 + 30 * 60) * 1_000_000_000,
        (11 * 3600 + 30 * 60) * 1_000_000_000,
    ),
    "pm": (
        13 * 3600 * 1_000_000_000,
        (14 * 3600 + 57 * 60) * 1_000_000_000,
    ),
}


def parse_time_ns(value):
    import re

    text = str(value).strip()
    match = re.match(
        r"^\s*(?P<hour>\d{1,2})[.:](?P<minute>\d{2})[.:](?P<second>\d{2})"
        r"(?:[.:](?P<fraction>\d+))?\s*$",
        text,
    )
    if match is None:
        raise ValueError(
            f"Cannot parse time value {text!r}. Expected HH:MM:SS[.fraction] "
            "or HH.MM.SS[.fraction]."
        )
    fraction = match.group("fraction") or ""
    fraction_ns = int((fraction + "000000000")[:9]) if fraction else 0
    return (
        int(match.group("hour")) * 3600 * 1_000_000_000
        + int(match.group("minute")) * 60 * 1_000_000_000
        + int(match.group("second")) * 1_000_000_000
        + fraction_ns
    )


def format_time_ns(value):
    total_seconds, nanoseconds = divmod(int(value), 1_000_000_000)
    hour, remainder = divmod(total_seconds, 3600)
    minute, second = divmod(remainder, 60)
    milliseconds = nanoseconds // 1_000_000
    return f"{hour:02d}:{minute:02d}:{second:02d}.{milliseconds:03d}"


def keep_session(time_ns, session):
    if session == "all":
        return True
    if session == "continuous":
        return any(start <= time_ns < end for start, end in SESSION_WINDOWS_NS.values())
    start, end = SESSION_WINDOWS_NS[session]
    return start <= time_ns < end


def read_data(path, session):
    header = pd.read_csv(path, nrows=0)
    required = ["clock", "time", "stock_id"]
    missing = [column for column in required if column not in header.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    data = pd.read_csv(
        path,
        usecols=required,
        dtype={"clock": "int64", "time": "string", "stock_id": "int64"},
    )
    if data[required].isna().any().any():
        raise ValueError("clock, time, and stock_id must not contain missing values")
    data["event_time_ns"] = data["time"].map(parse_time_ns).astype("int64")
    data = data.loc[data["event_time_ns"].map(lambda value: keep_session(value, session))].copy()
    if data.empty:
        raise ValueError(f"No rows found for session {session}")
    data = data.sort_values("clock", kind="stable")
    data = data.drop_duplicates(["event_time_ns", "stock_id"], keep="first")
    data["native_time"] = data["event_time_ns"].map(format_time_ns)
    return data.reset_index(drop=True)


def find_group_file(reference_csv, explicit):
    if explicit is not None:
        return explicit
    stem = reference_csv.stem
    candidates = [
        Path("results_seeded_constraint_grouping") / stem,
        Path("results_cross_day_final_groups") / stem,
        Path("results_split_board_merge") / stem,
        Path("results") / stem,
    ]
    for root in candidates:
        if not root.exists():
            continue
        matches = sorted(root.rglob("final_groups*.csv"))
        if matches:
            return matches[0]
        matches = sorted(root.rglob("greedy_group_members.csv"))
        if matches:
            return matches[0]
    raise ValueError(
        "Cannot find a reference group file. Pass --groups with final_groups.csv "
        "or greedy_group_members.csv from the 1.csv analysis."
    )


def load_groups(path, direction):
    members = pd.read_csv(path)
    required = {"group_id", "stock_id"}
    missing = required - set(members.columns)
    if missing:
        raise ValueError(f"Reference group file is missing columns: {', '.join(sorted(missing))}")
    if "direction" in members.columns:
        selected = members.loc[members["direction"].eq(direction)].copy()
        if selected.empty:
            raise ValueError(f"No rows for direction {direction} in {path}")
    else:
        selected = members.copy()
    selected["group_id"] = selected["group_id"].astype(int)
    selected["stock_id"] = selected["stock_id"].astype(int)
    groups = {
        int(group_id): sorted(frame["stock_id"].unique().tolist())
        for group_id, frame in selected.groupby("group_id", sort=True)
    }
    if not groups:
        raise ValueError(f"No groups found in {path}")
    stock_to_group = {}
    duplicate_memberships = []
    for group_id, stocks in groups.items():
        for stock_id in stocks:
            if stock_id in stock_to_group:
                duplicate_memberships.append(stock_id)
            stock_to_group[stock_id] = group_id
    if duplicate_memberships:
        raise ValueError(
            "Reference group file assigns stocks to multiple groups: "
            + ",".join(map(str, sorted(set(duplicate_memberships))[:20]))
        )
    return groups, stock_to_group


def group_sequence(labels):
    compact = []
    for label in labels:
        label = str(label)
        if not compact or compact[-1] != label:
            compact.append(label)
    return ">".join(compact)


def round_reports(data, groups, stock_to_group, clock_units_per_second):
    group_ids = sorted(groups)
    round_rows = []
    arrival_rows = []
    boundary_rows = []
    order_counter = Counter()

    for snapshot_index, (time_ns, frame) in enumerate(
        data.groupby("event_time_ns", sort=True, observed=True)
    ):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        frame["group_id"] = frame["stock_id"].map(stock_to_group).fillna(0).astype(int)
        clocks = frame["clock"].to_numpy(dtype=np.int64)
        labels = frame["group_id"].to_numpy(dtype=np.int64)
        first_clock = int(clocks[0])
        last_clock = int(clocks[-1])
        label_strings = ["unknown" if label == 0 else str(label) for label in labels]
        compact = group_sequence(label_strings)
        order_counter[compact] += 1
        known_count = int(np.count_nonzero(labels))
        unknown_count = len(labels) - known_count
        transitions = int(np.count_nonzero(labels[1:] != labels[:-1])) if len(labels) > 1 else 0
        row = {
            "snapshot_index": snapshot_index,
            "native_time": format_time_ns(time_ns),
            "event_time_ns": int(time_ns),
            "record_count": len(frame),
            "known_reference_stock_count": known_count,
            "unknown_stock_count": unknown_count,
            "first_clock": first_clock,
            "last_clock": last_clock,
            "clock_span": last_clock - first_clock,
            "group_transition_count": transitions,
            "group_sequence": ">".join(label_strings),
            "compact_group_sequence": compact,
            "all_known_stocks": unknown_count == 0,
        }

        starts = {}
        ends = {}
        for group_id in group_ids:
            positions = np.flatnonzero(labels == group_id)
            if len(positions):
                first, last = int(positions[0]), int(positions[-1])
                member_clocks = clocks[positions]
                internal_gaps = np.diff(member_clocks)
                present_stocks = frame.loc[positions, "stock_id"].astype(int).tolist()
                expected = groups[group_id]
                expected_present = [stock for stock in expected if stock in set(present_stocks)]
                row.update(
                    {
                        f"group{group_id}_present": True,
                        f"group{group_id}_count": len(positions),
                        f"group{group_id}_first_clock": int(member_clocks[0]),
                        f"group{group_id}_last_clock": int(member_clocks[-1]),
                        f"group{group_id}_start_offset": int(member_clocks[0] - first_clock),
                        f"group{group_id}_end_offset": int(member_clocks[-1] - first_clock),
                        f"group{group_id}_span_clock": int(member_clocks[-1] - member_clocks[0]),
                        f"group{group_id}_span_seconds": (member_clocks[-1] - member_clocks[0])
                        / clock_units_per_second,
                        f"group{group_id}_internal_gap_median": np.median(internal_gaps)
                        if len(internal_gaps)
                        else np.nan,
                        f"group{group_id}_internal_gap_p90": np.quantile(internal_gaps, 0.90)
                        if len(internal_gaps)
                        else np.nan,
                        f"group{group_id}_internal_order_ok": present_stocks == expected_present,
                        f"group{group_id}_contiguous": bool(
                            np.all(labels[first : last + 1] == group_id)
                        ),
                    }
                )
                starts[group_id] = int(member_clocks[0])
                ends[group_id] = int(member_clocks[-1])
                start_rank = first + 1
                end_rank = last + 1
            else:
                row.update(
                    {
                        f"group{group_id}_present": False,
                        f"group{group_id}_count": 0,
                        f"group{group_id}_first_clock": np.nan,
                        f"group{group_id}_last_clock": np.nan,
                        f"group{group_id}_start_offset": np.nan,
                        f"group{group_id}_end_offset": np.nan,
                        f"group{group_id}_span_clock": np.nan,
                        f"group{group_id}_span_seconds": np.nan,
                        f"group{group_id}_internal_gap_median": np.nan,
                        f"group{group_id}_internal_gap_p90": np.nan,
                        f"group{group_id}_internal_order_ok": pd.NA,
                        f"group{group_id}_contiguous": pd.NA,
                    }
                )
                start_rank = end_rank = None

            arrival_rows.append(
                {
                    "snapshot_index": snapshot_index,
                    "native_time": format_time_ns(time_ns),
                    "group_id": group_id,
                    "present": bool(len(positions)),
                    "member_count": len(positions),
                    "start_rank": start_rank,
                    "end_rank": end_rank,
                    "start_clock": starts.get(group_id, np.nan),
                    "end_clock": ends.get(group_id, np.nan),
                    "start_offset": starts.get(group_id, np.nan) - first_clock
                    if group_id in starts
                    else np.nan,
                    "end_offset": ends.get(group_id, np.nan) - first_clock
                    if group_id in ends
                    else np.nan,
                }
            )

        for left, right in zip(frame.iloc[:-1].itertuples(), frame.iloc[1:].itertuples()):
            left_group = int(left.group_id)
            right_group = int(right.group_id)
            boundary_rows.append(
                {
                    "snapshot_index": snapshot_index,
                    "native_time": format_time_ns(time_ns),
                    "clock_before": int(left.clock),
                    "clock_after": int(right.clock),
                    "gap_clock": int(right.clock - left.clock),
                    "gap_seconds": (right.clock - left.clock) / clock_units_per_second,
                    "group_before": left_group,
                    "group_after": right_group,
                    "transition_type": "same_group"
                    if left_group == right_group
                    else "cross_group",
                    "group_pair": f"{left_group}>{right_group}",
                    "stock_before": int(left.stock_id),
                    "stock_after": int(right.stock_id),
                }
            )

        present_order = sorted(starts, key=starts.get)
        row["group_start_order"] = ">".join(map(str, present_order))
        row["group_start_order_count"] = len(present_order)
        round_rows.append(row)

    return (
        pd.DataFrame(round_rows),
        pd.DataFrame(arrival_rows),
        pd.DataFrame(boundary_rows),
        order_counter,
    )


def summarize_rounds(rounds, arrivals, boundaries, groups, clock_units_per_second):
    rows = []
    for group_id in sorted(groups):
        present = rounds.loc[rounds[f"group{group_id}_present"].eq(True)]
        contiguous = present[f"group{group_id}_contiguous"].dropna().astype(bool)
        internal_order = present[f"group{group_id}_internal_order_ok"].dropna().astype(bool)
        start = present[f"group{group_id}_start_offset"].dropna()
        end = present[f"group{group_id}_end_offset"].dropna()
        span = present[f"group{group_id}_span_clock"].dropna()
        rows.append(
            {
                "group_id": group_id,
                "reference_group_size": len(groups[group_id]),
                "present_snapshots": len(present),
                "present_rate": len(present) / len(rounds) if len(rounds) else np.nan,
                "mean_member_count": present[f"group{group_id}_count"].mean(),
                "mean_start_offset_clock": start.mean(),
                "median_start_offset_clock": start.median(),
                "p90_start_offset_clock": start.quantile(0.90),
                "mean_end_offset_clock": end.mean(),
                "median_end_offset_clock": end.median(),
                "p90_end_offset_clock": end.quantile(0.90),
                "median_group_span_clock": span.median(),
                "median_group_span_seconds": span.median() / clock_units_per_second,
                "contiguous_rate": contiguous.mean() if len(contiguous) else np.nan,
                "internal_order_ok_rate": internal_order.mean() if len(internal_order) else np.nan,
            }
        )

    transition = boundaries.loc[boundaries["transition_type"].eq("cross_group")].copy()
    transition_summary = (
        transition.groupby(["group_before", "group_after"], sort=True, observed=True)
        .agg(
            transition_count=("gap_clock", "size"),
            median_gap_clock=("gap_clock", "median"),
            p90_gap_clock=("gap_clock", lambda values: values.quantile(0.90)),
            min_gap_clock=("gap_clock", "min"),
            max_gap_clock=("gap_clock", "max"),
        )
        .reset_index()
    )
    if not transition_summary.empty:
        transition_summary["median_gap_seconds"] = (
            transition_summary["median_gap_clock"] / clock_units_per_second
        )
    return pd.DataFrame(rows), transition_summary


def plot_outputs(rounds, boundaries, group_summary, out, clock_units_per_second):
    group_ids = list(group_summary["group_id"].astype(int)) if not group_summary.empty else []
    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    for group_id in group_ids:
        values = rounds.loc[rounds[f"group{group_id}_present"].eq(True), f"group{group_id}_start_offset"]
        axes[0, 0].plot(values.to_numpy(), ".", alpha=0.35, label=f"group {group_id}")
    axes[0, 0].set_title("Reference-group first arrival offset")
    axes[0, 0].set_xlabel("snapshot rank")
    axes[0, 0].set_ylabel("clock units from snapshot first")
    if group_ids:
        axes[0, 0].legend()

    for group_id in group_ids:
        values = rounds.loc[rounds[f"group{group_id}_present"].eq(True), f"group{group_id}_span_seconds"]
        axes[0, 1].plot(values.to_numpy(), ".", alpha=0.35, label=f"group {group_id}")
    axes[0, 1].set_title("Reference-group arrival span")
    axes[0, 1].set_xlabel("snapshot rank")
    axes[0, 1].set_ylabel("seconds")

    if not boundaries.empty:
        same = boundaries.loc[boundaries["transition_type"].eq("same_group"), "gap_seconds"]
        cross = boundaries.loc[boundaries["transition_type"].eq("cross_group"), "gap_seconds"]
        values = [same.dropna(), cross.dropna()]
        axes[1, 0].boxplot(
            values,
            tick_labels=["same group", "cross group"],
            showfliers=False,
        )
        axes[1, 0].set_title("Clock gaps by group transition")
        axes[1, 0].set_ylabel("seconds")

    if not rounds.empty:
        counts = rounds["compact_group_sequence"].value_counts().head(15)
        axes[1, 1].bar(counts.index.astype(str), counts.values, color="#f28e2b")
        axes[1, 1].set_title("Most common compact group sequences")
        axes[1, 1].set_xlabel("sequence")
        axes[1, 1].set_ylabel("snapshot count")
        axes[1, 1].tick_params(axis="x", rotation=65)
    for axis in axes.flat:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(out / "reference_group_clock_analysis.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_csv", nargs="?", type=Path, default=Path("../data/1.csv"))
    parser.add_argument("current_csv", nargs="?", type=Path, default=Path("../data/2.csv"))
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--session", choices=("all", "continuous", "am", "pm"), default="continuous")
    parser.add_argument("--direction", choices=("ascending_stock_id", "descending_stock_id"), default="ascending_stock_id")
    parser.add_argument("--clock-units-per-second", type=float, default=1_000_000.0)
    parser.add_argument("--out", type=Path, default=Path("results_reference_group_clock"))
    args = parser.parse_args()
    if args.clock_units_per_second <= 0:
        parser.error("clock-units-per-second must be positive")

    try:
        group_file = find_group_file(args.reference_csv, args.groups)
        groups, stock_to_group = load_groups(group_file, args.direction)
        data = read_data(args.current_csv, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    out = args.out / args.reference_csv.stem / f"clock_on_{args.current_csv.stem}" / args.session
    out.mkdir(parents=True, exist_ok=True)
    rounds, arrivals, boundaries, order_counter = round_reports(
        data, groups, stock_to_group, args.clock_units_per_second
    )
    group_summary, transition_summary = summarize_rounds(
        rounds, arrivals, boundaries, groups, args.clock_units_per_second
    )

    rounds.to_csv(out / "reference_group_clock_by_round.csv", index=False)
    arrivals.to_csv(out / "reference_group_arrival_summary.csv", index=False)
    boundaries.to_csv(out / "reference_group_adjacent_clock_gaps.csv", index=False)
    group_summary.to_csv(out / "reference_group_clock_summary.csv", index=False)
    transition_summary.to_csv(out / "cross_group_clock_gap_summary.csv", index=False)
    pd.DataFrame(
        [
            {"compact_group_sequence": sequence, "snapshot_count": count}
            for sequence, count in order_counter.most_common()
        ]
    ).to_csv(out / "group_sequence_frequency.csv", index=False)

    known = data["stock_id"].isin(stock_to_group)
    summary = {
        "reference_csv": str(args.reference_csv),
        "current_csv": str(args.current_csv),
        "reference_group_file": str(group_file),
        "direction": args.direction,
        "session": args.session,
        "group_count": len(groups),
        "current_native_time_count": data["event_time_ns"].nunique(),
        "current_record_count": len(data),
        "current_unique_stock_count": data["stock_id"].nunique(),
        "current_stocks_in_reference_groups": data.loc[known, "stock_id"].nunique(),
        "current_rows_in_reference_groups": int(known.sum()),
        "reference_coverage_rate_by_stock": data.loc[known, "stock_id"].nunique()
        / data["stock_id"].nunique(),
        "all_known_row_rate": known.mean(),
        "rounds_with_all_groups_present": int(
            rounds[[f"group{group_id}_present" for group_id in groups]].all(axis=1).sum()
        ),
        "rounds_with_all_known_stocks": int(rounds["all_known_stocks"].sum()),
        "rounds_with_noncontiguous_reference_groups": int(
            sum(
                (~rounds[f"group{group_id}_contiguous"].fillna(True)).sum()
                for group_id in groups
            )
        ),
        "distinct_compact_group_sequences": len(order_counter),
    }
    pd.DataFrame([summary]).to_csv(out / "run_summary.csv", index=False)
    plot_outputs(rounds, boundaries, group_summary, out, args.clock_units_per_second)

    print(f"Reference groups: {group_file} | group count: {len(groups)}")
    print(
        f"Current rows: {len(data):,} | native times: {data['event_time_ns'].nunique():,} | "
        f"reference coverage: {known.mean():.3f}"
    )
    print(group_summary.to_string(index=False))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
