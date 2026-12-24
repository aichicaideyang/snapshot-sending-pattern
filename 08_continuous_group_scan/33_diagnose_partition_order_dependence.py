"""Diagnose why ascending and descending greedy partitions differ."""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def load_inputs(group_results):
    members_path = group_results / "greedy_group_members.csv"
    pairs_path = group_results / "pairwise_after_summary.csv"
    if not members_path.exists():
        raise ValueError(f"Cannot find {members_path}. Run script 30 first.")
    if not pairs_path.exists():
        raise ValueError(f"Cannot find {pairs_path}. Run script 30 first.")
    return pd.read_csv(members_path), pd.read_csv(pairs_path)


def board_filter(value, group4_min):
    if value == "all":
        return lambda stock: True
    if value == "300":
        return lambda stock: stock >= group4_min
    return lambda stock: stock < group4_min


def load_partition(members, direction, board, group4_min):
    keep = board_filter(board, group4_min)
    selected = members.loc[members["direction"].eq(direction)].copy()
    groups = {}
    for group_id, frame in selected.groupby("group_id", sort=True):
        stocks = frozenset(
            stock for stock in frame["stock_id"].astype(int) if keep(stock)
        )
        if stocks:
            groups[int(group_id)] = stocks
    stock_to_group = {
        stock: group_id for group_id, stocks in groups.items() for stock in stocks
    }
    return groups, stock_to_group


def combinations_count(size):
    return size * (size - 1) // 2


def adjusted_rand_index(labels_a, labels_b):
    stocks = sorted(set(labels_a) & set(labels_b))
    if len(stocks) < 2:
        return np.nan
    cells = {}
    rows = {}
    cols = {}
    for stock in stocks:
        key = (labels_a[stock], labels_b[stock])
        cells[key] = cells.get(key, 0) + 1
        rows[labels_a[stock]] = rows.get(labels_a[stock], 0) + 1
        cols[labels_b[stock]] = cols.get(labels_b[stock], 0) + 1
    total_pairs = combinations_count(len(stocks))
    cell_pairs = sum(combinations_count(value) for value in cells.values())
    row_pairs = sum(combinations_count(value) for value in rows.values())
    col_pairs = sum(combinations_count(value) for value in cols.values())
    expected = row_pairs * col_pairs / total_pairs
    maximum = 0.5 * (row_pairs + col_pairs)
    denominator = maximum - expected
    return (cell_pairs - expected) / denominator if denominator else 1.0


def compare_partitions(groups_a, groups_b, labels_a, labels_b):
    stocks = sorted(set(labels_a) & set(labels_b))
    total_pairs = combinations_count(len(stocks))
    agreement = 0
    disagreements = []
    for stock_a, stock_b in combinations(stocks, 2):
        same_a = labels_a[stock_a] == labels_a[stock_b]
        same_b = labels_b[stock_a] == labels_b[stock_b]
        agreement += int(same_a == same_b)
        if same_a != same_b:
            disagreements.append(
                {
                    "stock_a": stock_a,
                    "stock_b": stock_b,
                    "ascending_same_group": same_a,
                    "descending_same_group": same_b,
                    "ascending_group_a": labels_a[stock_a],
                    "ascending_group_b": labels_a[stock_b],
                    "descending_group_a": labels_b[stock_a],
                    "descending_group_b": labels_b[stock_b],
                }
            )

    ids_a = sorted(groups_a)
    ids_b = sorted(groups_b)
    overlap = np.zeros((len(ids_a), len(ids_b)), dtype=float)
    for i, group_a in enumerate(ids_a):
        for j, group_b in enumerate(ids_b):
            intersection = len(groups_a[group_a] & groups_b[group_b])
            union = len(groups_a[group_a] | groups_b[group_b])
            overlap[i, j] = intersection / union if union else 0.0
    matches = 0
    exact_matches = 0
    if overlap.size:
        matched_a, matched_b = linear_sum_assignment(-overlap)
        matches = len(matched_a)
        exact_matches = sum(
            groups_a[ids_a[i]] == groups_b[ids_b[j]]
            for i, j in zip(matched_a, matched_b)
        )
    exact_partition = {
        frozenset(value) for value in groups_a.values()
    } == {frozenset(value) for value in groups_b.values()}
    summary = {
        "ascending_group_count": len(groups_a),
        "descending_group_count": len(groups_b),
        "stock_count": len(stocks),
        "exact_partition_equal": exact_partition,
        "exact_matched_group_count": exact_matches,
        "matched_group_count": matches,
        "adjusted_rand_index": adjusted_rand_index(labels_a, labels_b),
        "pairwise_partition_agreement": agreement / total_pairs if total_pairs else np.nan,
        "pairwise_partition_disagreement_count": len(disagreements),
    }
    return summary, pd.DataFrame(disagreements), overlap


def diagnose_transitivity(pair_report, board, group4_min, example_limit=1000):
    keep = board_filter(board, group4_min)
    edge_column = (
        "eligible_for_same_group"
        if "eligible_for_same_group" in pair_report.columns
        else "stable_after_pair"
    )
    selected = pair_report.loc[
        pair_report.apply(
            lambda row: keep(int(row["stock_a"])) and keep(int(row["stock_b"])), axis=1
        )
    ]
    stable = selected.loc[selected[edge_column]]
    adjacency = {}
    pair_lookup = {}
    for row in selected.itertuples(index=False):
        key = (int(row.stock_a), int(row.stock_b))
        pair_lookup[key] = row
    for row in stable.itertuples(index=False):
        a, b = int(row.stock_a), int(row.stock_b)
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)

    examples = []
    open_wedges = 0
    for center in sorted(adjacency):
        neighbors = sorted(adjacency[center])
        for stock_a, stock_b in combinations(neighbors, 2):
            low, high = sorted((stock_a, stock_b))
            pair = pair_lookup.get((low, high))
            if pair is not None and bool(getattr(pair, edge_column)):
                continue
            open_wedges += 1
            if len(examples) < example_limit:
                examples.append(
                    {
                        "center_stock": center,
                        "stock_a": low,
                        "stock_b": high,
                        "pair_observed": pair is not None,
                        "pair_has_order_violation": (
                            bool(pair.has_order_violation) if pair is not None else np.nan
                        ),
                        "pair_stable_after": (
                            bool(getattr(pair, edge_column)) if pair is not None else False
                        ),
                    }
                )
    return {
        "board": board,
        "stock_count": len({stock for pair in pair_lookup for stock in pair}),
        "observed_pair_count": len(selected),
        "stable_pair_count": len(stable),
        "open_wedge_count": open_wedges,
        "stable_graph_transitive": open_wedges == 0,
    }, pd.DataFrame(examples)


def make_plot(summary, out):
    plot = summary.copy()
    labels = plot["board"].tolist()
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].bar(x, plot["pairwise_partition_agreement"], color="#4c78a8")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Partition agreement")
    axes[0].set_ylabel("agreement")

    axes[1].bar(x, plot["adjusted_rand_index"], color="#54a24b")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Adjusted Rand index")
    axes[1].set_ylabel("ARI")

    axes[2].bar(x, plot["open_wedge_count"], color="#e45756")
    axes[2].set_title("Non-transitive stable wedges")
    axes[2].set_ylabel("count")
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "partition_order_dependence_by_board.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/1.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--group-results", type=Path)
    parser.add_argument("--group4-min", type=int, default=300000)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    group_results = args.group_results or (
        args.out / args.csv.stem / "30_pairwise_after_group_scan" / args.session
    )
    try:
        members, pair_report = load_inputs(group_results)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    out = args.out / args.csv.stem / "33_partition_order_dependence" / args.session
    out.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    all_disagreements = []
    transitivity_rows = []
    boards = ("all", "non300", "300")
    for board in boards:
        groups_a, labels_a = load_partition(
            members, "ascending_stock_id", board, args.group4_min
        )
        groups_b, labels_b = load_partition(
            members, "descending_stock_id", board, args.group4_min
        )
        summary, disagreements, _ = compare_partitions(
            groups_a, groups_b, labels_a, labels_b
        )
        summary["board"] = board
        summary_rows.append(summary)
        if not disagreements.empty:
            disagreements.insert(0, "board", board)
            all_disagreements.append(disagreements)
        transitivity, examples = diagnose_transitivity(
            pair_report, board, args.group4_min
        )
        transitivity_rows.append(transitivity)
        examples.to_csv(out / f"non_transitive_wedges_{board}.csv", index=False)

        ambiguous_rows = []
        common_stocks = sorted(set(labels_a) & set(labels_b))
        for stock in common_stocks:
            members_a = groups_a[labels_a[stock]]
            members_b = groups_b[labels_b[stock]]
            if members_a != members_b:
                ambiguous_rows.append(
                    {
                        "board": board,
                        "stock_id": stock,
                        "ascending_group": labels_a[stock],
                        "descending_group": labels_b[stock],
                        "ascending_group_size": len(members_a),
                        "descending_group_size": len(members_b),
                        "shared_members": ",".join(map(str, sorted(members_a & members_b))),
                        "ascending_only_members": ",".join(
                            map(str, sorted(members_a - members_b))
                        ),
                        "descending_only_members": ",".join(
                            map(str, sorted(members_b - members_a))
                        ),
                    }
                )
        pd.DataFrame(ambiguous_rows).to_csv(
            out / f"ambiguous_stocks_{board}.csv", index=False
        )

    summary = pd.DataFrame(summary_rows)
    transitivity = pd.DataFrame(transitivity_rows)
    summary.to_csv(out / "board_partition_summary.csv", index=False)
    transitivity.to_csv(out / "board_transitivity_summary.csv", index=False)
    pd.concat(all_disagreements, ignore_index=True).to_csv(
        out / "board_pairwise_disagreements.csv", index=False
    ) if all_disagreements else pd.DataFrame().to_csv(
        out / "board_pairwise_disagreements.csv", index=False
    )
    make_plot(summary.merge(transitivity, on="board"), out)

    print(f"Saved to {out}")
    for row in summary.itertuples(index=False):
        wedge = transitivity.loc[transitivity["board"].eq(row.board), "open_wedge_count"].iloc[0]
        print(
            f"{row.board}: groups {row.ascending_group_count}/{row.descending_group_count} | "
            f"agreement={row.pairwise_partition_agreement:.6f} | "
            f"ARI={row.adjusted_rand_index:.6f} | wedges={int(wedge):,}"
        )


if __name__ == "__main__":
    main()
