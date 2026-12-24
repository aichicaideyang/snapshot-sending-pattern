"""Build an order-consensus partition from ascending and descending groups."""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_groups(path, direction):
    members_path = path / "greedy_group_members.csv"
    if not members_path.exists():
        raise ValueError(f"Cannot find {members_path}. Run script 30 or 34 first.")
    members = pd.read_csv(members_path)
    selected = members.loc[members["direction"].eq(direction)]
    if selected.empty:
        raise ValueError(f"No groups found for {direction} in {members_path}")
    groups = {
        int(group_id): frozenset(frame["stock_id"].astype(int).tolist())
        for group_id, frame in selected.groupby("group_id", sort=True)
    }
    return groups


def build_consensus_groups(ascending, descending):
    rows = []
    group_id = 1
    for ascending_id in sorted(ascending):
        for descending_id in sorted(descending):
            intersection = ascending[ascending_id] & descending[descending_id]
            if not intersection:
                continue
            rows.append(
                {
                    "consensus_group_id": group_id,
                    "ascending_group": ascending_id,
                    "descending_group": descending_id,
                    "stock_ids": intersection,
                    "group_size": len(intersection),
                    "head_stock_id": min(intersection),
                }
            )
            group_id += 1
    return rows


def validate_consensus(consensus_rows, pair_report):
    pair_lookup = {
        (int(row.stock_a), int(row.stock_b)): row
        for row in pair_report.itertuples(index=False)
    }
    rows = []
    for group in consensus_rows:
        stocks = sorted(group["stock_ids"])
        missing_pairs = 0
        order_violations = 0
        invalid_edges = 0
        for stock_a, stock_b in combinations(stocks, 2):
            row = pair_lookup.get((stock_a, stock_b))
            if row is None:
                missing_pairs += 1
                continue
            order_violations += int(row.has_order_violation)
            edge_ok = getattr(row, "eligible_for_same_group", row.stable_after_pair)
            invalid_edges += int(not edge_ok)
        rows.append(
            {
                "consensus_group_id": group["consensus_group_id"],
                "group_size": len(stocks),
                "pair_count": len(stocks) * (len(stocks) - 1) // 2,
                "missing_pairs": missing_pairs,
                "order_violations": order_violations,
                "invalid_edges": invalid_edges,
                "all_pairs_satisfy": bool(
                    missing_pairs == 0 and order_violations == 0 and invalid_edges == 0
                ),
            }
        )
    return pd.DataFrame(rows)


def plot_consensus(ascending, descending, consensus_rows, out):
    values = {
        "ascending": [len(stocks) for stocks in ascending.values()],
        "descending": [len(stocks) for stocks in descending.values()],
        "consensus": [row["group_size"] for row in consensus_rows],
    }
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(
        [values["ascending"], values["descending"], values["consensus"]],
        tick_labels=["ascending", "descending", "consensus"],
        showfliers=False,
    )
    ax.set_ylabel("group size")
    ax.set_title("Greedy partitions versus order-consensus partition")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "consensus_group_size_comparison.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/1.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--group-results", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    group_results = args.group_results or (
        args.out / args.csv.stem / "30_pairwise_after_group_scan" / args.session
    )
    members_path = group_results / "greedy_group_members.csv"
    pair_path = group_results / "pairwise_after_summary.csv"
    try:
        ascending = load_groups(group_results, "ascending_stock_id")
        descending = load_groups(group_results, "descending_stock_id")
        pair_report = pd.read_csv(pair_path)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    consensus_rows = build_consensus_groups(ascending, descending)
    consensus_validation = validate_consensus(consensus_rows, pair_report)
    consensus_members = []
    stock_rows = []
    ascending_by_stock = {
        stock: group_id for group_id, stocks in ascending.items() for stock in stocks
    }
    descending_by_stock = {
        stock: group_id for group_id, stocks in descending.items() for stock in stocks
    }
    consensus_by_stock = {}
    for group in consensus_rows:
        for rank, stock in enumerate(sorted(group["stock_ids"]), start=1):
            consensus_by_stock[stock] = group["consensus_group_id"]
            consensus_members.append(
                {
                    "consensus_group_id": group["consensus_group_id"],
                    "ascending_group": group["ascending_group"],
                    "descending_group": group["descending_group"],
                    "member_rank": rank,
                    "stock_id": stock,
                }
            )

    all_stocks = sorted(set(ascending_by_stock) | set(descending_by_stock))
    ambiguous_count = 0
    for stock in all_stocks:
        ascending_group = ascending_by_stock.get(stock)
        descending_group = descending_by_stock.get(stock)
        ascending_members = ascending.get(ascending_group, frozenset())
        descending_members = descending.get(descending_group, frozenset())
        ambiguous = ascending_members != descending_members
        ambiguous_count += int(ambiguous)
        stock_rows.append(
            {
                "stock_id": stock,
                "ascending_group": ascending_group,
                "descending_group": descending_group,
                "consensus_group_id": consensus_by_stock.get(stock),
                "ascending_group_size": len(ascending_members),
                "descending_group_size": len(descending_members),
                "ambiguous_assignment": ambiguous,
                "shared_members": ",".join(
                    map(str, sorted(ascending_members & descending_members))
                ),
                "ascending_only_members": ",".join(
                    map(str, sorted(ascending_members - descending_members))
                ),
                "descending_only_members": ",".join(
                    map(str, sorted(descending_members - ascending_members))
                ),
            }
        )

    consensus_summary = pd.DataFrame(
        [
            {
                "consensus_group_id": group["consensus_group_id"],
                "ascending_group": group["ascending_group"],
                "descending_group": group["descending_group"],
                "head_stock_id": group["head_stock_id"],
                "group_size": group["group_size"],
            }
            for group in consensus_rows
        ]
    )
    out = args.out / args.csv.stem / "36_order_consensus_group_partition" / args.session
    out.mkdir(parents=True, exist_ok=True)
    consensus_summary.to_csv(out / "consensus_group_summary.csv", index=False)
    pd.DataFrame(consensus_members).to_csv(out / "consensus_group_members.csv", index=False)
    pd.DataFrame(stock_rows).to_csv(out / "stock_assignment_consensus.csv", index=False)
    pd.DataFrame(stock_rows).loc[
        lambda frame: frame["ambiguous_assignment"]
    ].to_csv(out / "ambiguous_stock_assignments.csv", index=False)
    consensus_validation.to_csv(out / "consensus_group_validation.csv", index=False)
    pd.DataFrame(
        [
            {
                "ascending_group_count": len(ascending),
                "descending_group_count": len(descending),
                "consensus_group_count": len(consensus_rows),
                "stock_count": len(all_stocks),
                "ambiguous_stock_count": ambiguous_count,
                "ambiguous_stock_rate": ambiguous_count / len(all_stocks)
                if all_stocks
                else 0.0,
                "all_consensus_groups_valid": bool(
                    consensus_validation["all_pairs_satisfy"].all()
                ),
            }
        ]
    ).to_csv(out / "consensus_run_summary.csv", index=False)
    plot_consensus(ascending, descending, consensus_rows, out)

    print(f"Ascending groups: {len(ascending):,}")
    print(f"Descending groups: {len(descending):,}")
    print(f"Consensus groups: {len(consensus_rows):,}")
    print(f"Ambiguous stocks: {ambiguous_count:,}/{len(all_stocks):,}")
    print(
        f"All consensus groups valid: "
        f"{bool(consensus_validation['all_pairs_satisfy'].all())}"
    )
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
