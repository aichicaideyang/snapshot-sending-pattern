"""Compare the ascending and descending after-only group partitions."""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def load_groups(path, direction):
    members_path = path / "greedy_group_members.csv"
    if not members_path.exists():
        raise ValueError(f"Cannot find {members_path}. Run script 30 first.")
    members = pd.read_csv(members_path)
    members = members.loc[members["direction"].eq(direction)]
    if members.empty:
        raise ValueError(f"No {direction} groups found in {members_path}")
    groups = {
        int(group_id): frozenset(frame["stock_id"].astype(int).tolist())
        for group_id, frame in members.groupby("group_id", sort=True)
    }
    stock_to_group = {
        stock: group_id for group_id, stocks in groups.items() for stock in stocks
    }
    if len(stock_to_group) != sum(len(stocks) for stocks in groups.values()):
        raise ValueError(f"Duplicate stock assignment found for {direction}")
    return groups, stock_to_group


def combinations_count(size):
    return size * (size - 1) // 2


def adjusted_rand_index(labels_a, labels_b):
    stocks = sorted(set(labels_a) & set(labels_b))
    if len(stocks) < 2:
        return np.nan
    contingency = {}
    row_counts = {}
    col_counts = {}
    for stock in stocks:
        row = labels_a[stock]
        col = labels_b[stock]
        contingency[(row, col)] = contingency.get((row, col), 0) + 1
        row_counts[row] = row_counts.get(row, 0) + 1
        col_counts[col] = col_counts.get(col, 0) + 1
    total_pairs = combinations_count(len(stocks))
    sum_cells = sum(combinations_count(count) for count in contingency.values())
    sum_rows = sum(combinations_count(count) for count in row_counts.values())
    sum_cols = sum(combinations_count(count) for count in col_counts.values())
    expected = sum_rows * sum_cols / total_pairs
    maximum = 0.5 * (sum_rows + sum_cols)
    denominator = maximum - expected
    return (sum_cells - expected) / denominator if denominator else 1.0


def overlap_reports(groups_a, groups_b):
    ids_a = sorted(groups_a)
    ids_b = sorted(groups_b)
    overlap = np.zeros((len(ids_a), len(ids_b)), dtype=np.int64)
    jaccard = np.zeros((len(ids_a), len(ids_b)), dtype=float)
    rows = []
    for i, group_a in enumerate(ids_a):
        for j, group_b in enumerate(ids_b):
            intersection = len(groups_a[group_a] & groups_b[group_b])
            union = len(groups_a[group_a] | groups_b[group_b])
            overlap[i, j] = intersection
            jaccard[i, j] = intersection / union if union else 0.0
            rows.append(
                {
                    "ascending_group": group_a,
                    "descending_group": group_b,
                    "ascending_size": len(groups_a[group_a]),
                    "descending_size": len(groups_b[group_b]),
                    "intersection_size": intersection,
                    "union_size": union,
                    "jaccard": jaccard[i, j],
                    "ascending_coverage": (
                        intersection / len(groups_a[group_a]) if groups_a[group_a] else np.nan
                    ),
                    "descending_coverage": (
                        intersection / len(groups_b[group_b]) if groups_b[group_b] else np.nan
                    ),
                }
            )

    matches = []
    if overlap.size:
        matched_a, matched_b = linear_sum_assignment(-jaccard)
        for i, j in zip(matched_a, matched_b):
            group_a, group_b = ids_a[i], ids_b[j]
            matches.append(
                {
                    "ascending_group": group_a,
                    "descending_group": group_b,
                    "ascending_size": len(groups_a[group_a]),
                    "descending_size": len(groups_b[group_b]),
                    "intersection_size": int(overlap[i, j]),
                    "jaccard": float(jaccard[i, j]),
                    "ascending_coverage": float(
                        overlap[i, j] / len(groups_a[group_a])
                    ),
                    "descending_coverage": float(
                        overlap[i, j] / len(groups_b[group_b])
                    ),
                    "exact_same_members": bool(
                        groups_a[group_a] == groups_b[group_b]
                    ),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(matches), overlap, jaccard


def pairwise_disagreements(stock_to_group_a, stock_to_group_b):
    stocks = sorted(set(stock_to_group_a) & set(stock_to_group_b))
    rows = []
    same_a_count = 0
    same_b_count = 0
    agreement_count = 0
    for stock_a, stock_b in combinations(stocks, 2):
        same_a = stock_to_group_a[stock_a] == stock_to_group_a[stock_b]
        same_b = stock_to_group_b[stock_a] == stock_to_group_b[stock_b]
        same_a_count += int(same_a)
        same_b_count += int(same_b)
        agreement_count += int(same_a == same_b)
        if same_a != same_b:
            rows.append(
                {
                    "stock_a": stock_a,
                    "stock_b": stock_b,
                    "ascending_same_group": same_a,
                    "descending_same_group": same_b,
                    "ascending_group_a": stock_to_group_a[stock_a],
                    "ascending_group_b": stock_to_group_a[stock_b],
                    "descending_group_a": stock_to_group_b[stock_a],
                    "descending_group_b": stock_to_group_b[stock_b],
                }
            )
    total_pairs = combinations_count(len(stocks))
    summary = {
        "stock_count": len(stocks),
        "total_stock_pairs": total_pairs,
        "ascending_same_group_pairs": same_a_count,
        "descending_same_group_pairs": same_b_count,
        "pairwise_partition_agreement": agreement_count / total_pairs if total_pairs else np.nan,
        "pairwise_partition_disagreement_count": len(rows),
    }
    return pd.DataFrame(rows), summary


def make_plots(groups_a, groups_b, overlap, jaccard, matches, out):
    labels_a = [str(group_id) for group_id in sorted(groups_a)]
    labels_b = [str(group_id) for group_id in sorted(groups_b)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    image = axes[0].imshow(overlap, cmap="viridis", interpolation="nearest")
    axes[0].set_xticks(range(len(labels_b)), labels_b, rotation=90)
    axes[0].set_yticks(range(len(labels_a)), labels_a)
    axes[0].set_xlabel("descending group")
    axes[0].set_ylabel("ascending group")
    axes[0].set_title("Group member intersection")
    fig.colorbar(image, ax=axes[0], label="shared stocks")

    image = axes[1].imshow(jaccard, vmin=0, vmax=1, cmap="magma", interpolation="nearest")
    axes[1].set_xticks(range(len(labels_b)), labels_b, rotation=90)
    axes[1].set_yticks(range(len(labels_a)), labels_a)
    axes[1].set_xlabel("descending group")
    axes[1].set_ylabel("ascending group")
    axes[1].set_title("Group Jaccard overlap")
    fig.colorbar(image, ax=axes[1], label="Jaccard")
    fig.tight_layout()
    fig.savefig(out / "ascending_descending_group_overlap.png", dpi=180)
    plt.close(fig)

    if not matches.empty:
        matches = matches.sort_values("ascending_group")
        x = np.arange(len(matches))
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].scatter(matches["ascending_size"], matches["descending_size"], s=35)
        maximum = max(matches["ascending_size"].max(), matches["descending_size"].max())
        axes[0].plot([0, maximum], [0, maximum], "k--", alpha=0.5)
        axes[0].set_xlabel("ascending matched-group size")
        axes[0].set_ylabel("descending matched-group size")
        axes[0].set_title("Matched group sizes")
        axes[0].grid(alpha=0.25)

        axes[1].bar(x, matches["jaccard"], color="#4c78a8")
        axes[1].set_xticks(x, [f"{a}/{b}" for a, b in zip(
            matches["ascending_group"], matches["descending_group"]
        )], rotation=60)
        axes[1].set_ylim(0, 1.05)
        axes[1].set_xlabel("ascending/descending matched IDs")
        axes[1].set_ylabel("Jaccard overlap")
        axes[1].set_title("Matched membership overlap")
        axes[1].grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / "ascending_descending_group_matching.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/1.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument(
        "--group-results",
        type=Path,
        help="Directory produced by script 30, default is its standard results path",
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    group_results = args.group_results or (
        args.out / args.csv.stem / "30_pairwise_after_group_scan" / args.session
    )
    try:
        groups_a, stock_to_group_a = load_groups(group_results, "ascending_stock_id")
        groups_b, stock_to_group_b = load_groups(group_results, "descending_stock_id")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    overlap_report, matches, overlap, jaccard = overlap_reports(groups_a, groups_b)
    disagreements, pair_summary = pairwise_disagreements(
        stock_to_group_a, stock_to_group_b
    )
    labels_a = {stock: group for group, stocks in groups_a.items() for stock in stocks}
    labels_b = {stock: group for group, stocks in groups_b.items() for stock in stocks}
    ari = adjusted_rand_index(labels_a, labels_b)
    exact_partition = {
        frozenset(stocks) for stocks in groups_a.values()
    } == {frozenset(stocks) for stocks in groups_b.values()}

    out = args.out / args.csv.stem / "32_compare_after_group_partitions" / args.session
    out.mkdir(parents=True, exist_ok=True)
    overlap_report.to_csv(out / "ascending_descending_group_overlap.csv", index=False)
    matches.to_csv(out / "ascending_descending_group_matching.csv", index=False)
    disagreements.to_csv(out / "ascending_descending_pairwise_disagreements.csv", index=False)
    pd.DataFrame(
        [
            {
                "ascending_group_count": len(groups_a),
                "descending_group_count": len(groups_b),
                "ascending_stock_count": len(stock_to_group_a),
                "descending_stock_count": len(stock_to_group_b),
                "exact_partition_equal": exact_partition,
                "exact_matched_group_count": int(matches["exact_same_members"].sum())
                if not matches.empty
                else 0,
                "mean_matched_jaccard": matches["jaccard"].mean()
                if not matches.empty
                else np.nan,
                "min_matched_jaccard": matches["jaccard"].min()
                if not matches.empty
                else np.nan,
                "adjusted_rand_index": ari,
                **pair_summary,
            }
        ]
    ).to_csv(out / "comparison_summary.csv", index=False)
    make_plots(groups_a, groups_b, overlap, jaccard, matches, out)

    print(f"Ascending groups: {len(groups_a):,}")
    print(f"Descending groups: {len(groups_b):,}")
    print(f"Exact partition equal: {exact_partition}")
    print(f"Adjusted Rand index: {ari:.6f}")
    print(f"Pairwise partition agreement: {pair_summary['pairwise_partition_agreement']:.6f}")
    print(f"Pairwise partition disagreements: {pair_summary['pairwise_partition_disagreement_count']:,}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
