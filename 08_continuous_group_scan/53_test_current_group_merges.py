"""Test whether the four groups learned on SZE2 can be merged pairwise.

Only the current CSV and its current four-group result are used.  For every
pair of groups, the script filters each native-time arrival sequence to the
union of the two groups and checks whether that merged sequence is still
strictly increasing by ``stock_id``.  It also records whether the two groups
arrive as contiguous blocks or interleave.

The pairwise results are sufficient for a merge graph.  Connected components
of observed, order-compatible pairs are reported as candidate merged groups.
"""

import argparse
import importlib
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CLOCK = importlib.import_module("49_shanghai_time_clock_group_diagnostics")


def find_group_file(current_csv, explicit):
    if explicit is not None:
        return explicit
    stem = current_csv.stem
    roots = [
        Path("results") / stem,
        Path("results_split_board_merge") / stem,
        Path("results_seeded_constraint_grouping") / stem,
        Path("results_sze2_clock_pattern") / stem,
    ]
    preferred_names = ("final_groups.csv", "candidate_groups.csv", "greedy_group_members.csv")
    for root in roots:
        if not root.exists():
            continue
        for name in preferred_names:
            matches = sorted(root.rglob(name))
            if matches:
                return matches[0]
    raise ValueError(
        "Cannot find the current four-group result. Pass --groups with the "
        "four-group final_groups.csv or greedy_group_members.csv."
    )


def load_groups(path, direction):
    if path.is_dir():
        candidates = [
            path / "final_groups.csv",
            path / "candidate_groups.csv",
            path / "greedy_group_members.csv",
        ]
        path = next((candidate for candidate in candidates if candidate.exists()), None)
        if path is None:
            raise ValueError(f"Cannot find a group CSV under {path}")
    members = pd.read_csv(path)
    required = {"group_id", "stock_id"}
    missing = required - set(members.columns)
    if missing:
        raise ValueError(f"Group file is missing columns: {', '.join(sorted(missing))}")
    if "direction" in members.columns:
        members = members.loc[members["direction"].eq(direction)].copy()
    if members.empty:
        raise ValueError(f"No group rows for direction {direction} in {path}")
    members["group_id"] = members["group_id"].astype(int)
    members["stock_id"] = members["stock_id"].astype(int)
    groups = {
        int(group_id): sorted(frame["stock_id"].unique().tolist())
        for group_id, frame in members.groupby("group_id", sort=True)
    }
    stock_to_group = {}
    for group_id, stocks in groups.items():
        for stock_id in stocks:
            if stock_id in stock_to_group:
                raise ValueError(f"Stock {stock_id} occurs in multiple groups")
            stock_to_group[stock_id] = group_id
    return path, groups, stock_to_group


class DisjointSet:
    def __init__(self, values):
        self.parent = {value: value for value in values}

    def find(self, value):
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left, right):
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def count_inversions(values):
    """Count descending pairs in a sequence of distinct integer stock IDs."""

    if len(values) < 2:
        return 0
    ranks = {value: rank for rank, value in enumerate(sorted(values))}
    bit = [0] * (len(ranks) + 1)

    def add(index):
        index += 1
        while index < len(bit):
            bit[index] += 1
            index += index & -index

    def prefix(index):
        total = 0
        while index:
            total += bit[index]
            index -= index & -index
        return total

    inversions = 0
    seen = 0
    for value in values:
        rank = ranks[value]
        not_greater = prefix(rank + 1)
        inversions += seen - not_greater
        add(rank)
        seen += 1
    return inversions


def analyze_pair(data, group_a, stocks_a, group_b, stocks_b, clock_units_per_second):
    stock_set = set(stocks_a) | set(stocks_b)
    rows = {
        "group_a": group_a,
        "group_b": group_b,
        "group_a_size": len(stocks_a),
        "group_b_size": len(stocks_b),
        "rounds_both_present": 0,
        "merged_tested_rounds": 0,
        "merged_order_violation_rounds": 0,
        "cross_pair_observation_count": 0,
        "cross_pair_order_violation_observations": 0,
        "a_block_before_b_rounds": 0,
        "b_block_before_a_rounds": 0,
        "mixed_rounds": 0,
        "a_starts_first_rounds": 0,
        "b_starts_first_rounds": 0,
        "first_violation_time": "",
        "first_mixed_time": "",
    }
    events = []
    observed_pairs = np.zeros((len(stocks_a), len(stocks_b)), dtype=bool)
    index_a = {stock: index for index, stock in enumerate(stocks_a)}
    index_b = {stock: index for index, stock in enumerate(stocks_b)}

    for time_ns, frame in data.groupby("event_time_ns", sort=True, observed=True):
        frame = frame.sort_values("clock", kind="stable")
        sequence = [
            int(stock)
            for stock in frame["stock_id"]
            if int(stock) in stock_set
        ]
        present_a = [stock for stock in sequence if stock in index_a]
        present_b = [stock for stock in sequence if stock in index_b]
        if not present_a or not present_b:
            continue
        rows["rounds_both_present"] += 1
        rows["cross_pair_observation_count"] += len(present_a) * len(present_b)
        observed_pairs[np.ix_([index_a[stock] for stock in present_a], [index_b[stock] for stock in present_b])] = True
        rows["merged_tested_rounds"] += 1
        inversions = count_inversions(sequence)
        rows["cross_pair_order_violation_observations"] += inversions
        merged_ok = inversions == 0
        if not merged_ok:
            rows["merged_order_violation_rounds"] += 1
            if not rows["first_violation_time"]:
                rows["first_violation_time"] = CLOCK.format_time_ns(time_ns)
        positions_a = [index for index, stock in enumerate(sequence) if stock in index_a]
        positions_b = [index for index, stock in enumerate(sequence) if stock in index_b]
        a_before_b = max(positions_a) < min(positions_b)
        b_before_a = max(positions_b) < min(positions_a)
        if a_before_b:
            rows["a_block_before_b_rounds"] += 1
        elif b_before_a:
            rows["b_block_before_a_rounds"] += 1
        else:
            rows["mixed_rounds"] += 1
            if not rows["first_mixed_time"]:
                rows["first_mixed_time"] = CLOCK.format_time_ns(time_ns)
        if positions_a[0] < positions_b[0]:
            rows["a_starts_first_rounds"] += 1
        else:
            rows["b_starts_first_rounds"] += 1
        if not merged_ok or not a_before_b and not b_before_a:
            events.append(
                {
                    "time": CLOCK.format_time_ns(time_ns),
                    "group_a": group_a,
                    "group_b": group_b,
                    "merged_order_ok": merged_ok,
                    "inversions": inversions,
                    "block_relation": "a_before_b"
                    if a_before_b
                    else "b_before_a"
                    if b_before_a
                    else "mixed",
                    "merged_sequence": ">".join(map(str, sequence)),
                }
            )

    possible_pairs = len(stocks_a) * len(stocks_b)
    observed_pair_count = int(observed_pairs.sum())
    overlap = rows["rounds_both_present"]
    rows.update(
        {
            "cross_pairs_possible": possible_pairs,
            "cross_pairs_observed": observed_pair_count,
            "cross_pair_coverage": observed_pair_count / possible_pairs
            if possible_pairs
            else np.nan,
            "merged_order_ok_rate": (
                1 - rows["merged_order_violation_rounds"] / rows["merged_tested_rounds"]
                if rows["merged_tested_rounds"]
                else np.nan
            ),
            "mixed_rate": rows["mixed_rounds"] / overlap if overlap else np.nan,
            "a_block_before_b_rate": rows["a_block_before_b_rounds"] / overlap
            if overlap
            else np.nan,
            "b_block_before_a_rate": rows["b_block_before_a_rounds"] / overlap
            if overlap
            else np.nan,
            "order_compatible_merge": bool(
                overlap > 0 and rows["merged_order_violation_rounds"] == 0
            ),
            "fully_observed_cross_pairs": observed_pair_count == possible_pairs,
            "stable_block_order": bool(
                overlap > 0
                and rows["mixed_rounds"] == 0
                and (
                    rows["a_block_before_b_rounds"] == overlap
                    or rows["b_block_before_a_rounds"] == overlap
                )
            ),
        }
    )
    if rows["merged_order_violation_rounds"] > 0:
        rows["merge_decision"] = "cannot_merge_order_conflict"
    elif overlap == 0:
        rows["merge_decision"] = "no_joint_evidence"
    elif observed_pair_count == possible_pairs:
        rows["merge_decision"] = "merge_supported_full_cross_pair_coverage"
    else:
        rows["merge_decision"] = "merge_supported_partial_cross_pair_coverage"
    return rows, pd.DataFrame(events)


def build_components(pair_summary, group_ids, require_observation):
    dsu = DisjointSet(group_ids)
    for row in pair_summary.itertuples(index=False):
        if not row.order_compatible_merge:
            continue
        if require_observation and row.rounds_both_present <= 0:
            continue
        dsu.union(row.group_a, row.group_b)
    components = {}
    for group_id in group_ids:
        components.setdefault(dsu.find(group_id), []).append(group_id)
    rows = []
    for component_id, members in enumerate(components.values(), start=1):
        rows.append(
            {
                "component_id": component_id,
                "group_ids": ",".join(map(str, sorted(members))),
                "group_count": len(members),
            }
        )
    return pd.DataFrame(rows)


def plot_pair_summary(pair_summary, group_ids, out):
    labels = [str(group_id) for group_id in group_ids]
    positions = {group_id: index for index, group_id in enumerate(group_ids)}
    matrix = np.full((len(group_ids), len(group_ids)), np.nan)
    mixed = np.full_like(matrix, np.nan)
    for row in pair_summary.itertuples(index=False):
        a, b = positions[row.group_a], positions[row.group_b]
        matrix[a, b] = matrix[b, a] = row.merged_order_ok_rate
        mixed[a, b] = mixed[b, a] = row.mixed_rate
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    image = axes[0].imshow(matrix, vmin=0, vmax=1, cmap="viridis")
    axes[0].set_title("Pairwise merge order-compatibility")
    axes[0].set_xticks(range(len(labels)), labels)
    axes[0].set_yticks(range(len(labels)), labels)
    figure.colorbar(image, ax=axes[0], label="merged order-ok rate")
    image = axes[1].imshow(mixed, vmin=0, vmax=1, cmap="magma")
    axes[1].set_title("Pairwise block interleaving rate")
    axes[1].set_xticks(range(len(labels)), labels)
    axes[1].set_yticks(range(len(labels)), labels)
    figure.colorbar(image, ax=axes[1], label="mixed-round rate")
    figure.tight_layout()
    figure.savefig(out / "group_merge_pair_heatmaps.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current_csv", nargs="?", type=Path, default=Path("../data/2.csv"))
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--direction", choices=("ascending_stock_id", "descending_stock_id"), default="ascending_stock_id")
    parser.add_argument("--expected-group-count", type=int, default=4)
    parser.add_argument(
        "--allow-unobserved-components",
        action="store_true",
        help="Allow pairs with no shared native time into merge components",
    )
    parser.add_argument("--session", choices=("all", "continuous", "am", "pm"), default="continuous")
    parser.add_argument("--clock-units-per-second", type=float, default=1_000_000.0)
    parser.add_argument("--out", type=Path, default=Path("results_current_group_merges"))
    args = parser.parse_args()
    if args.expected_group_count <= 0:
        parser.error("expected-group-count must be positive")

    try:
        group_file = find_group_file(args.current_csv, args.groups)
        group_file, groups, _ = load_groups(group_file, args.direction)
        data = CLOCK.read_data(args.current_csv, args.session, args.clock_units_per_second)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if len(groups) != args.expected_group_count:
        parser.error(
            f"Expected {args.expected_group_count} groups, found {len(groups)} in {group_file}"
        )

    group_ids = sorted(groups)
    pair_rows = []
    event_frames = []
    for group_a, group_b in combinations(group_ids, 2):
        row, events = analyze_pair(
            data,
            group_a,
            groups[group_a],
            group_b,
            groups[group_b],
            args.clock_units_per_second,
        )
        pair_rows.append(row)
        if not events.empty:
            event_frames.append(events)
    pair_summary = pd.DataFrame(pair_rows)
    events = pd.concat(event_frames, ignore_index=True) if event_frames else pd.DataFrame()
    out = args.out / args.current_csv.stem / "53_test_current_group_merges" / args.session
    out.mkdir(parents=True, exist_ok=True)
    pair_summary.to_csv(out / "group_merge_pair_summary.csv", index=False)
    events.to_csv(out / "group_merge_events.csv", index=False)
    components = build_components(
        pair_summary, group_ids, not args.allow_unobserved_components
    )
    components.to_csv(out / "group_merge_components.csv", index=False)
    plot_pair_summary(pair_summary, group_ids, out)
    pd.DataFrame(
        [
            {
                "current_csv": str(args.current_csv),
                "group_file": str(group_file),
                "direction": args.direction,
                "session": args.session,
                "group_count": len(groups),
                "native_time_count": data["event_time_ns"].nunique(),
                "pair_count": len(pair_summary),
                "order_compatible_pair_count": int(pair_summary["order_compatible_merge"].sum()),
                "stable_block_pair_count": int(pair_summary["stable_block_order"].sum()),
                "component_count": len(components),
            }
        ]
    ).to_csv(out / "run_summary.csv", index=False)
    print(f"Group file: {group_file} | groups: {len(groups)}")
    print(pair_summary.to_string(index=False))
    print("\nCandidate merge components:")
    print(components.to_string(index=False))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
