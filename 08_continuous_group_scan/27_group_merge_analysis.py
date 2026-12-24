"""Check internal guarantees and merge candidates for greedy stock groups."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def find_pair_results(csv, session, explicit):
    if explicit is not None:
        return explicit
    return Path("results") / csv.stem / "26_pairwise_group_clique_scan" / session


class DisjointSet:
    def __init__(self, size):
        self.parent = np.arange(size, dtype=np.intp)

    def find(self, value):
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return int(value)

    def union(self, left, right):
        left, right = self.find(left), self.find(right)
        if left != right:
            self.parent[right] = left


def load_groups(pair_results, direction):
    members = pd.read_csv(pair_results / "greedy_group_members.csv")
    members = members.loc[members["direction"].eq(direction)].copy()
    if members.empty:
        raise ValueError(f"No groups found for direction {direction}")
    groups = {
        int(group_id): sorted(frame["stock_id"].astype(int).tolist())
        for group_id, frame in members.groupby("group_id", sort=True)
    }
    return groups


def summarize_internal(groups, index, joint, same, split):
    rows = []
    for group_id, members in groups.items():
        ids = [index[stock] for stock in members]
        if len(ids) < 2:
            rows.append({
                "group_id": group_id,
                "group_size": len(ids),
                "within_pairs": 0,
                "within_pairs_observed": 0,
                "within_pairs_never_joint": 0,
                "within_pairs_split": 0,
                "within_guarantee": True,
            })
            continue
        sub_joint = joint[np.ix_(ids, ids)]
        sub_same = same[np.ix_(ids, ids)]
        sub_split = split[np.ix_(ids, ids)]
        upper = np.triu(np.ones_like(sub_joint, dtype=bool), k=1)
        observed = upper & (sub_joint > 0)
        never_joint = upper & (sub_joint == 0)
        split_pairs = upper & (sub_split > 0)
        rows.append({
            "group_id": group_id,
            "group_size": len(ids),
            "within_pairs": int(upper.sum()),
            "within_pairs_observed": int(observed.sum()),
            "within_pairs_never_joint": int(never_joint.sum()),
            "within_pairs_split": int(split_pairs.sum()),
            "within_guarantee": bool(not split_pairs.any()),
        })
    return pd.DataFrame(rows)


def summarize_merges(groups, index, joint, same, split):
    rows = []
    group_ids = sorted(groups)
    for offset, group_a in enumerate(group_ids):
        ids_a = [index[stock] for stock in groups[group_a]]
        for group_b in group_ids[offset + 1:]:
            ids_b = [index[stock] for stock in groups[group_b]]
            sub_joint = joint[np.ix_(ids_a, ids_b)]
            sub_same = same[np.ix_(ids_a, ids_b)]
            sub_split = split[np.ix_(ids_a, ids_b)]
            total = sub_joint.size
            observed = sub_joint > 0
            never_joint = ~observed
            split_pairs = sub_split > 0
            same_rates = np.divide(
                sub_same, sub_joint,
                out=np.full(sub_same.shape, np.nan, dtype=float),
                where=observed,
            )
            observed_count = int(observed.sum())
            never_count = int(never_joint.sum())
            split_count = int(split_pairs.sum())
            if split_count == 0 and never_count == 0:
                status = "mergeable_strict"
            elif split_count == 0:
                status = "possible_missing_overlap"
            else:
                status = "cannot_merge"
            rows.append({
                "group_a": group_a,
                "group_b": group_b,
                "group_a_size": len(ids_a),
                "group_b_size": len(ids_b),
                "cross_pairs": total,
                "cross_pairs_observed": observed_count,
                "cross_pairs_never_joint": never_count,
                "cross_pairs_split": split_count,
                "cross_observation_count": int(sub_joint.sum()),
                "cross_same_observation_count": int(sub_same.sum()),
                "cross_split_observation_count": int(sub_split.sum()),
                "mean_cross_same_rate": np.nanmean(same_rates) if observed_count else np.nan,
                "status": status,
            })
    return pd.DataFrame(rows)


def plot_mergeability(merge_report, internal, out, top_groups):
    selected = internal.sort_values("group_size", ascending=False).head(top_groups)["group_id"].tolist()
    subset = merge_report.loc[
        merge_report["group_a"].isin(selected) & merge_report["group_b"].isin(selected)
    ]
    matrix = np.full((len(selected), len(selected)), np.nan)
    positions = {group: i for i, group in enumerate(selected)}
    for row in subset.itertuples(index=False):
        a, b = positions[row.group_a], positions[row.group_b]
        value = row.mean_cross_same_rate
        matrix[a, b] = matrix[b, a] = value
    np.fill_diagonal(matrix, 1.0)
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
    labels = [str(group) for group in selected]
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_xlabel("group ID")
    ax.set_ylabel("group ID")
    ax.set_title("Cross-group same-segment rate for the largest groups")
    fig.colorbar(image, ax=ax, label="mean cross-pair same-segment rate")
    fig.tight_layout()
    fig.savefig(out / "group_mergeability.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/1.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--pair-results", type=Path,
                        help="Directory produced by 26_pairwise_group_clique_scan")
    parser.add_argument("--direction", choices=("ascending_stock_id", "descending_stock_id"),
                        default="ascending_stock_id")
    parser.add_argument("--top-groups", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.top_groups <= 0:
        parser.error("--top-groups must be positive")

    pair_results = find_pair_results(args.csv, args.session, args.pair_results)
    matrix_path = pair_results / "pair_matrices.npz"
    if not matrix_path.exists():
        parser.error(f"Cannot find {matrix_path}. Run script 26 first.")
    matrices = np.load(matrix_path)
    codes = matrices["stock_id"].astype(np.int64)
    joint = matrices["joint_count"]
    same = matrices["same_count"]
    split = matrices["split_count"]
    index = {int(stock): position for position, stock in enumerate(codes)}
    groups = load_groups(pair_results, args.direction)
    missing = sorted({stock for members in groups.values() for stock in members if stock not in index})
    if missing:
        parser.error(f"Group members missing from pair matrix, first IDs: {missing[:10]}")

    internal = summarize_internal(groups, index, joint, same, split)
    merge_report = summarize_merges(groups, index, joint, same, split)
    strict = merge_report.loc[merge_report["status"].eq("mergeable_strict")]
    possible = merge_report.loc[merge_report["status"].eq("possible_missing_overlap")]

    group_ids = sorted(groups)
    components = DisjointSet(len(group_ids))
    group_position = {group: position for position, group in enumerate(group_ids)}
    for row in strict.itertuples(index=False):
        components.union(group_position[row.group_a], group_position[row.group_b])
    component_rows = []
    for group in group_ids:
        component_rows.append({
            "group_id": group,
            "strict_merge_component": components.find(group_position[group]),
        })
    components_report = pd.DataFrame(component_rows)

    out = args.out / args.csv.stem / "27_group_merge_analysis" / args.session / args.direction
    out.mkdir(parents=True, exist_ok=True)
    internal.to_csv(out / "group_internal_validation.csv", index=False)
    merge_report.to_csv(out / "group_pair_mergeability.csv", index=False)
    components_report.to_csv(out / "strict_merge_components.csv", index=False)
    plot_mergeability(merge_report, internal, out, args.top_groups)

    print(f"Groups checked: {len(groups):,} | direction: {args.direction}")
    print(f"Strict mergeable group pairs: {len(strict):,}")
    print(f"Possible merge pairs with missing overlap: {len(possible):,}")
    print(f"Group pairs with observed split: {int(merge_report['status'].eq('cannot_merge').sum()):,}")
    print(f"Groups with an internal split pair: {int((internal['within_pairs_split'] > 0).sum()):,}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
