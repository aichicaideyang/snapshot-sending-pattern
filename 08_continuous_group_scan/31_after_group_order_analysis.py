"""Validate within-group order and visualize between-group ordering."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _stock1_follower_common import add_common_arguments, read_data


def load_groups(group_results, direction):
    path = group_results / "greedy_group_members.csv"
    if not path.exists():
        raise ValueError(f"Cannot find {path}. Run script 30 first.")
    members = pd.read_csv(path)
    members = members.loc[members["direction"].eq(direction)].copy()
    if members.empty:
        raise ValueError(f"No groups found for direction {direction} in {path}")
    groups = {
        int(group_id): sorted(frame["stock_id"].astype(int).tolist())
        for group_id, frame in members.groupby("group_id", sort=True)
    }
    stock_to_group = {
        stock: group_id for group_id, stocks in groups.items() for stock in stocks
    }
    if len(stock_to_group) != sum(len(stocks) for stocks in groups.values()):
        raise ValueError(f"Duplicate stock assignment found in {path} for {direction}")
    return groups, stock_to_group


def analyze_rounds(data, groups, stock_to_group):
    group_ids = sorted(groups)
    group_stats = {
        group_id: {
            "group_id": group_id,
            "group_size": len(groups[group_id]),
            "rounds_present": 0,
            "rounds_tested": 0,
            "rounds_order_ok": 0,
            "rounds_order_violation": 0,
            "full_group_rounds": 0,
            "full_group_order_ok_rounds": 0,
            "present_member_sum": 0,
            "max_present_members": 0,
            "first_violation_time": "",
        }
        for group_id in group_ids
    }
    pair_stats = {
        (group_a, group_b): {
            "group_a": group_a,
            "group_b": group_b,
            "group_a_size": len(groups[group_a]),
            "group_b_size": len(groups[group_b]),
            "overlap_rounds": 0,
            "a_before_b_rounds": 0,
            "b_before_a_rounds": 0,
            "mixed_rounds": 0,
            "a_first_rounds": 0,
            "b_first_rounds": 0,
        }
        for group_a, group_b in combinations(group_ids, 2)
    }
    violation_rows = []

    for time, frame in data.groupby("time", sort=False, observed=True):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        group_sequences = defaultdict(list)
        for stock in frame["stock_id"].astype(int):
            group_id = stock_to_group.get(stock)
            if group_id is not None:
                group_sequences[group_id].append(stock)

        for group_id, sequence in group_sequences.items():
            stats = group_stats[group_id]
            stats["rounds_present"] += 1
            stats["present_member_sum"] += len(sequence)
            stats["max_present_members"] = max(stats["max_present_members"], len(sequence))
            full_group = len(sequence) == stats["group_size"]
            if full_group:
                stats["full_group_rounds"] += 1
            if len(sequence) < 2:
                continue
            stats["rounds_tested"] += 1
            expected = sorted(sequence)
            order_ok = sequence == expected
            if order_ok:
                stats["rounds_order_ok"] += 1
                if full_group:
                    stats["full_group_order_ok_rounds"] += 1
            else:
                stats["rounds_order_violation"] += 1
                if not stats["first_violation_time"]:
                    stats["first_violation_time"] = str(time)
                violation_rows.append(
                    {
                        "time": str(time),
                        "group_id": group_id,
                        "actual_sequence": ">".join(map(str, sequence)),
                        "expected_sequence": ">".join(map(str, expected)),
                        "present_member_count": len(sequence),
                        "full_group_present": full_group,
                    }
                )

        for group_a, group_b in combinations(sorted(group_sequences), 2):
            stats = pair_stats[(group_a, group_b)]
            sequence_a = group_sequences[group_a]
            sequence_b = group_sequences[group_b]
            stats["overlap_rounds"] += 1
            positions_a = [
                position
                for position, stock in enumerate(frame["stock_id"].astype(int))
                if stock_to_group.get(stock) == group_a
            ]
            positions_b = [
                position
                for position, stock in enumerate(frame["stock_id"].astype(int))
                if stock_to_group.get(stock) == group_b
            ]
            a_before_b = max(positions_a) < min(positions_b)
            b_before_a = max(positions_b) < min(positions_a)
            if a_before_b:
                stats["a_before_b_rounds"] += 1
            elif b_before_a:
                stats["b_before_a_rounds"] += 1
            else:
                stats["mixed_rounds"] += 1
            if positions_a[0] < positions_b[0]:
                stats["a_first_rounds"] += 1
            else:
                stats["b_first_rounds"] += 1

    group_rows = []
    for group_id in group_ids:
        row = group_stats[group_id]
        tested = row["rounds_tested"]
        full_rounds = row["full_group_rounds"]
        group_rows.append(
            {
                **row,
                "mean_present_members": (
                    row["present_member_sum"] / row["rounds_present"]
                    if row["rounds_present"]
                    else np.nan
                ),
                "order_ok_rate": (
                    row["rounds_order_ok"] / tested if tested else np.nan
                ),
                "full_group_order_ok_rate": (
                    row["full_group_order_ok_rounds"] / full_rounds
                    if full_rounds
                    else np.nan
                ),
            }
        )

    pair_rows = []
    for pair in combinations(group_ids, 2):
        row = pair_stats[pair]
        overlap = row["overlap_rounds"]
        stable_block_order = bool(
            overlap > 0
            and row["mixed_rounds"] == 0
            and (
                row["a_before_b_rounds"] == overlap
                or row["b_before_a_rounds"] == overlap
            )
        )
        pair_rows.append(
            {
                **row,
                "mixed_rate": row["mixed_rounds"] / overlap if overlap else np.nan,
                "a_before_b_rate": (
                    row["a_before_b_rounds"] / overlap if overlap else np.nan
                ),
                "b_before_a_rate": (
                    row["b_before_a_rounds"] / overlap if overlap else np.nan
                ),
                "order_preference": (
                    (row["a_before_b_rounds"] - row["b_before_a_rounds"]) / overlap
                    if overlap
                    else np.nan
                ),
                "stable_block_order": stable_block_order,
            }
        )
    return pd.DataFrame(group_rows), pd.DataFrame(pair_rows), pd.DataFrame(violation_rows)


def analyze_arrival_timing(data, groups, stock_to_group):
    """Measure when each group and each member arrives within a snapshot."""

    group_ids = sorted(groups)
    expected_ranks = {
        stock: rank
        for group_id in group_ids
        for rank, stock in enumerate(groups[group_id], start=1)
    }
    group_round_rows = []
    member_rows = []
    start_pair_counts = {
        (group_a, group_b): {
            "group_a": group_a,
            "group_b": group_b,
            "overlap_rounds": 0,
            "a_starts_before_b_rounds": 0,
            "b_starts_before_a_rounds": 0,
        }
        for group_a, group_b in combinations(group_ids, 2)
    }

    for round_index, (time, frame) in enumerate(
        data.groupby("time", sort=False, observed=True)
    ):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        stocks = frame["stock_id"].astype(int).tolist()
        clocks = frame["clock"].astype(np.int64).to_numpy()
        round_start = int(clocks.min())
        round_end = int(clocks.max())
        round_span = round_end - round_start
        group_items = defaultdict(list)

        for position, (stock, clock) in enumerate(zip(stocks, clocks)):
            group_id = stock_to_group.get(stock)
            if group_id is None:
                continue
            offset = int(clock) - round_start
            normalized = offset / round_span if round_span else 0.0
            group_items[group_id].append((position, stock, int(clock)))
            member_rows.append(
                {
                    "round_index": round_index,
                    "time": str(time),
                    "group_id": group_id,
                    "stock_id": stock,
                    "expected_rank": expected_ranks[stock],
                    "arrival_position": position + 1,
                    "clock": int(clock),
                    "offset_from_round_start": offset,
                    "normalized_round_arrival": normalized,
                }
            )

        for group_id, items in group_items.items():
            first_position, first_stock, first_clock = items[0]
            last_position, last_stock, last_clock = items[-1]
            group_round_rows.append(
                {
                    "round_index": round_index,
                    "time": str(time),
                    "group_id": group_id,
                    "group_size": len(groups[group_id]),
                    "present_member_count": len(items),
                    "full_group_present": len(items) == len(groups[group_id]),
                    "first_stock_id": first_stock,
                    "last_stock_id": last_stock,
                    "first_arrival_position": first_position + 1,
                    "last_arrival_position": last_position + 1,
                    "first_offset_from_round_start": first_clock - round_start,
                    "last_offset_from_round_start": last_clock - round_start,
                    "group_span_clock": last_clock - first_clock,
                    "first_normalized_round_arrival": (
                        (first_clock - round_start) / round_span if round_span else 0.0
                    ),
                    "last_normalized_round_arrival": (
                        (last_clock - round_start) / round_span if round_span else 0.0
                    ),
                    "span_fraction_of_round": (
                        (last_clock - first_clock) / round_span if round_span else 0.0
                    ),
                }
            )

        for group_a, group_b in combinations(sorted(group_items), 2):
            stats = start_pair_counts[(group_a, group_b)]
            stats["overlap_rounds"] += 1
            if group_items[group_a][0][0] < group_items[group_b][0][0]:
                stats["a_starts_before_b_rounds"] += 1
            else:
                stats["b_starts_before_a_rounds"] += 1

    group_round = pd.DataFrame(group_round_rows)
    member_events = pd.DataFrame(member_rows)
    start_pair = pd.DataFrame(
        [
            {
                **row,
                "a_starts_before_b_rate": (
                    row["a_starts_before_b_rounds"] / row["overlap_rounds"]
                    if row["overlap_rounds"]
                    else np.nan
                ),
                "b_starts_before_a_rate": (
                    row["b_starts_before_a_rounds"] / row["overlap_rounds"]
                    if row["overlap_rounds"]
                    else np.nan
                ),
                "stable_start_order": bool(
                    row["overlap_rounds"] > 0
                    and (
                        row["a_starts_before_b_rounds"] == row["overlap_rounds"]
                        or row["b_starts_before_a_rounds"] == row["overlap_rounds"]
                    )
                ),
            }
            for row in start_pair_counts.values()
        ]
    )

    group_summary_rows = []
    for group_id in group_ids:
        subset = group_round.loc[group_round["group_id"].eq(group_id)]
        group_summary_rows.append(
            {
                "group_id": group_id,
                "group_size": len(groups[group_id]),
                "rounds_present": len(subset),
                "full_group_rounds": int(subset["full_group_present"].sum()),
                "mean_first_offset": subset["first_offset_from_round_start"].mean(),
                "median_first_offset": subset["first_offset_from_round_start"].median(),
                "p90_first_offset": subset["first_offset_from_round_start"].quantile(0.90),
                "mean_last_offset": subset["last_offset_from_round_start"].mean(),
                "median_last_offset": subset["last_offset_from_round_start"].median(),
                "p90_last_offset": subset["last_offset_from_round_start"].quantile(0.90),
                "mean_group_span_clock": subset["group_span_clock"].mean(),
                "median_group_span_clock": subset["group_span_clock"].median(),
                "mean_span_fraction": subset["span_fraction_of_round"].mean(),
                "mean_first_normalized_arrival": subset[
                    "first_normalized_round_arrival"
                ].mean(),
                "mean_last_normalized_arrival": subset[
                    "last_normalized_round_arrival"
                ].mean(),
            }
        )
    group_summary = pd.DataFrame(group_summary_rows)

    if member_events.empty:
        member_summary = pd.DataFrame()
    else:
        member_summary = (
            member_events.groupby(["group_id", "stock_id", "expected_rank"], as_index=False)
            .agg(
                appearances=("time", "size"),
                mean_arrival_position=("arrival_position", "mean"),
                median_arrival_position=("arrival_position", "median"),
                mean_offset=("offset_from_round_start", "mean"),
                median_offset=("offset_from_round_start", "median"),
                mean_normalized_arrival=("normalized_round_arrival", "mean"),
                median_normalized_arrival=("normalized_round_arrival", "median"),
            )
            .sort_values(["group_id", "expected_rank"])
        )
    return group_round, group_summary, member_events, member_summary, start_pair


def make_arrival_timing_plots(
    group_round,
    group_summary,
    member_summary,
    start_pair,
    out,
    direction,
    top_groups,
):
    selected = (
        group_summary.sort_values("group_size", ascending=False)
        .head(top_groups)["group_id"]
        .astype(int)
        .tolist()
    )
    selected = sorted(selected)
    labels = [str(group_id) for group_id in selected]
    selected_rounds = group_round.loc[group_round["group_id"].isin(selected)]

    def draw_boxplot(axis, values):
        try:
            axis.boxplot(values, tick_labels=labels, showfliers=False)
        except TypeError:
            axis.boxplot(values, labels=labels, showfliers=False)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    first_values = [
        selected_rounds.loc[
            selected_rounds["group_id"].eq(group_id), "first_offset_from_round_start"
        ].dropna()
        for group_id in selected
    ]
    span_values = [
        selected_rounds.loc[
            selected_rounds["group_id"].eq(group_id), "group_span_clock"
        ].dropna()
        for group_id in selected
    ]
    if selected:
        draw_boxplot(axes[0, 0], first_values)
        draw_boxplot(axes[0, 1], span_values)
    axes[0, 0].set_title("Group first-arrival offset")
    axes[0, 0].set_xlabel("group ID")
    axes[0, 0].set_ylabel("clock units from round start")
    axes[0, 1].set_title("Group arrival span")
    axes[0, 1].set_xlabel("group ID")
    axes[0, 1].set_ylabel("clock units")

    max_rank = 0
    if not member_summary.empty:
        max_rank = int(member_summary.loc[
            member_summary["group_id"].isin(selected), "expected_rank"
        ].max())
    timing_matrix = np.full((len(selected), max_rank), np.nan)
    if not member_summary.empty:
        for row in member_summary.itertuples(index=False):
            if row.group_id in selected:
                timing_matrix[selected.index(row.group_id), row.expected_rank - 1] = (
                    row.mean_normalized_arrival
                )
    image = axes[1, 0].imshow(
        timing_matrix, vmin=0, vmax=1, cmap="viridis", interpolation="nearest", aspect="auto"
    )
    axes[1, 0].set_xticks(range(max_rank), [str(rank) for rank in range(1, max_rank + 1)])
    axes[1, 0].set_yticks(range(len(labels)), labels)
    axes[1, 0].set_title("Mean normalized arrival by group rank")
    axes[1, 0].set_xlabel("rank inside group by stock_id")
    axes[1, 0].set_ylabel("group ID")
    fig.colorbar(image, ax=axes[1, 0], label="arrival / round span")

    start_matrix = np.full((len(selected), len(selected)), np.nan)
    if not start_pair.empty:
        positions = {group_id: index for index, group_id in enumerate(selected)}
        for row in start_pair.itertuples(index=False):
            if row.group_a in positions and row.group_b in positions:
                a, b = positions[row.group_a], positions[row.group_b]
                value = row.a_starts_before_b_rate - row.b_starts_before_a_rate
                start_matrix[a, b] = value
                start_matrix[b, a] = -value
    image = axes[1, 1].imshow(
        start_matrix, vmin=-1, vmax=1, cmap="coolwarm", interpolation="nearest"
    )
    axes[1, 1].set_xticks(range(len(labels)), labels)
    axes[1, 1].set_yticks(range(len(labels)), labels)
    axes[1, 1].set_title("Group first-arrival order preference")
    axes[1, 1].set_xlabel("group B")
    axes[1, 1].set_ylabel("group A")
    fig.colorbar(image, ax=axes[1, 1], label="A starts first minus B starts first")
    fig.suptitle(f"Arrival timing analysis: {direction}")
    fig.tight_layout()
    fig.savefig(out / f"group_arrival_timing_{direction}.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 6))
    for group_id in selected:
        subset = selected_rounds.loc[selected_rounds["group_id"].eq(group_id)]
        ax.plot(
            subset["round_index"],
            subset["first_normalized_round_arrival"],
            ".-",
            alpha=0.6,
            label=f"G{group_id} first",
        )
        ax.plot(
            subset["round_index"],
            subset["last_normalized_round_arrival"],
            "--",
            alpha=0.5,
            label=f"G{group_id} last",
        )
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("snapshot index")
    ax.set_ylabel("normalized arrival time within snapshot")
    ax.set_title(f"Group arrival timing across snapshots: {direction}")
    if selected:
        ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / f"group_arrival_timeline_{direction}.png", dpi=180)
    plt.close(fig)


def make_group_order_plots(group_summary, pair_summary, out, direction, top_groups):
    selected = (
        group_summary.sort_values("group_size", ascending=False)
        .head(top_groups)["group_id"]
        .astype(int)
        .tolist()
    )
    selected = sorted(selected)
    selected_pairs = pair_summary.loc[
        pair_summary["group_a"].isin(selected) & pair_summary["group_b"].isin(selected)
    ]
    labels = [str(group_id) for group_id in selected]
    positions = {group_id: index for index, group_id in enumerate(selected)}
    preference = np.full((len(selected), len(selected)), np.nan)
    mixed_rate = np.full((len(selected), len(selected)), np.nan)
    for row in selected_pairs.itertuples(index=False):
        a, b = positions[row.group_a], positions[row.group_b]
        preference[a, b] = row.order_preference
        preference[b, a] = -row.order_preference
        mixed_rate[a, b] = row.mixed_rate
        mixed_rate[b, a] = row.mixed_rate

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    plot_summary = group_summary.set_index("group_id").loc[selected].reset_index()
    axes[0, 0].bar(plot_summary["group_id"].astype(str), plot_summary["group_size"])
    axes[0, 0].set_title("Group sizes")
    axes[0, 0].set_xlabel("group ID")
    axes[0, 0].set_ylabel("stocks")

    axes[0, 1].bar(
        plot_summary["group_id"].astype(str),
        plot_summary["order_ok_rate"].fillna(1.0),
    )
    axes[0, 1].set_ylim(-0.02, 1.02)
    axes[0, 1].set_title("Within-group order correctness")
    axes[0, 1].set_xlabel("group ID")
    axes[0, 1].set_ylabel("correct-round rate")

    image = axes[1, 0].imshow(
        preference, vmin=-1, vmax=1, cmap="coolwarm", interpolation="nearest"
    )
    axes[1, 0].set_xticks(range(len(labels)), labels)
    axes[1, 0].set_yticks(range(len(labels)), labels)
    axes[1, 0].set_title("Between-group block-order preference")
    axes[1, 0].set_xlabel("group B")
    axes[1, 0].set_ylabel("group A")
    fig.colorbar(image, ax=axes[1, 0], label="A before B minus B before A")

    image = axes[1, 1].imshow(
        mixed_rate, vmin=0, vmax=1, cmap="magma", interpolation="nearest"
    )
    axes[1, 1].set_xticks(range(len(labels)), labels)
    axes[1, 1].set_yticks(range(len(labels)), labels)
    axes[1, 1].set_title("Between-group mixed/interleaved rate")
    axes[1, 1].set_xlabel("group B")
    axes[1, 1].set_ylabel("group A")
    fig.colorbar(image, ax=axes[1, 1], label="mixed-round rate")

    fig.suptitle(f"After-only group order analysis: {direction}")
    fig.tight_layout()
    fig.savefig(out / f"group_order_analysis_{direction}.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument(
        "--group-results",
        type=Path,
        help="Directory produced by script 30, default is its standard results path",
    )
    parser.add_argument(
        "--group-direction",
        dest="analysis_direction",
        choices=("ascending_stock_id", "descending_stock_id", "both"),
        default="both",
    )
    parser.add_argument("--top-groups", type=int, default=50)
    args = parser.parse_args()
    if args.top_groups <= 0:
        parser.error("--top-groups must be positive")

    try:
        data = read_data(args.csv, args.session)
        group_results = args.group_results or (
            args.out / args.csv.stem / "30_pairwise_after_group_scan" / args.session
        )
        directions = (
            ["ascending_stock_id", "descending_stock_id"]
            if args.analysis_direction == "both"
            else [args.analysis_direction]
        )
        all_group_summaries = []
        all_pair_summaries = []
        all_violations = []
        all_arrival_rounds = []
        all_arrival_summaries = []
        all_arrival_members = []
        all_start_pairs = []
        overall_rows = []
        out = args.out / args.csv.stem / "31_after_group_order_analysis" / args.session
        out.mkdir(parents=True, exist_ok=True)
        for direction in directions:
            groups, stock_to_group = load_groups(group_results, direction)
            group_summary, pair_summary, violations = analyze_rounds(
                data, groups, stock_to_group
            )
            arrival_rounds, arrival_summary, arrival_members, member_summary, start_pair = (
                analyze_arrival_timing(data, groups, stock_to_group)
            )
            group_summary.insert(0, "direction", direction)
            pair_summary.insert(0, "direction", direction)
            if not violations.empty:
                violations.insert(0, "direction", direction)
            arrival_rounds.insert(0, "direction", direction)
            arrival_summary.insert(0, "direction", direction)
            arrival_members.insert(0, "direction", direction)
            start_pair.insert(0, "direction", direction)
            group_summary.to_csv(out / f"group_round_order_summary_{direction}.csv", index=False)
            pair_summary.to_csv(out / f"group_pair_order_summary_{direction}.csv", index=False)
            violations.to_csv(out / f"group_order_violation_rounds_{direction}.csv", index=False)
            arrival_rounds.to_csv(out / f"group_arrival_by_round_{direction}.csv", index=False)
            arrival_summary.to_csv(out / f"group_arrival_summary_{direction}.csv", index=False)
            arrival_members.to_csv(out / f"group_member_arrivals_{direction}.csv", index=False)
            member_summary.to_csv(out / f"group_member_arrival_summary_{direction}.csv", index=False)
            start_pair.to_csv(out / f"group_start_order_summary_{direction}.csv", index=False)
            make_group_order_plots(
                group_summary,
                pair_summary,
                out,
                direction,
                args.top_groups,
            )
            make_arrival_timing_plots(
                arrival_rounds,
                arrival_summary,
                member_summary,
                start_pair,
                out,
                direction,
                args.top_groups,
            )
            tested = int(group_summary["rounds_tested"].sum())
            correct = int(group_summary["rounds_order_ok"].sum())
            overall_rows.append(
                {
                    "direction": direction,
                    "group_count": len(groups),
                    "stock_count": len(stock_to_group),
                    "groups_with_round_violations": int(
                        (group_summary["rounds_order_violation"] > 0).sum()
                    ),
                    "tested_group_rounds": tested,
                    "correct_group_rounds": correct,
                    "group_round_order_ok_rate": correct / tested if tested else np.nan,
                    "all_tested_group_rounds_ordered": bool(
                        group_summary["rounds_order_violation"].sum() == 0
                    ),
                    "between_group_pairs_with_mixing": int(
                        (pair_summary["mixed_rounds"] > 0).sum()
                    ),
                }
            )
            all_group_summaries.append(group_summary)
            all_pair_summaries.append(pair_summary)
            all_violations.append(violations)
            all_arrival_rounds.append(arrival_rounds)
            all_arrival_summaries.append(arrival_summary)
            all_arrival_members.append(arrival_members)
            all_start_pairs.append(start_pair)

        pd.DataFrame(overall_rows).to_csv(out / "overall_validation.csv", index=False)
        pd.concat(all_group_summaries, ignore_index=True).to_csv(
            out / "group_round_order_summary.csv", index=False
        )
        pd.concat(all_pair_summaries, ignore_index=True).to_csv(
            out / "group_pair_order_summary.csv", index=False
        )
        pd.concat(all_violations, ignore_index=True).to_csv(
            out / "group_order_violation_rounds.csv", index=False
        )
        pd.concat(all_arrival_rounds, ignore_index=True).to_csv(
            out / "group_arrival_by_round.csv", index=False
        )
        pd.concat(all_arrival_summaries, ignore_index=True).to_csv(
            out / "group_arrival_summary.csv", index=False
        )
        pd.concat(all_arrival_members, ignore_index=True).to_csv(
            out / "group_member_arrivals.csv", index=False
        )
        pd.concat(all_start_pairs, ignore_index=True).to_csv(
            out / "group_start_order_summary.csv", index=False
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    print(f"Directions analyzed: {', '.join(directions)}")
    for row in overall_rows:
        print(
            f"{row['direction']}: groups={row['group_count']:,} | "
            f"group-round order rate={row['group_round_order_ok_rate']:.6f} | "
            f"groups with violations={row['groups_with_round_violations']:,} | "
            f"mixed group pairs={row['between_group_pairs_with_mixing']:,}"
        )
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
