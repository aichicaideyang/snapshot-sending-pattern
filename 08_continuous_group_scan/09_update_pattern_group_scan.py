"""Cluster stocks by repeated cross-snapshot update patterns."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


STATE_COLUMNS = [
    "cum_volume",
    "cum_amount",
    "last_price",
    "bid1p",
    "bid2p",
    "bid3p",
    "bid4p",
    "bid5p",
    "bid1q",
    "bid2q",
    "bid3q",
    "bid4q",
    "bid5q",
    "ask1p",
    "ask2p",
    "ask3p",
    "ask4p",
    "ask5p",
    "ask1q",
    "ask2q",
    "ask3q",
    "ask4q",
    "ask5q",
]

SIGNAL_COLUMNS = {
    "all": STATE_COLUMNS,
    "trade": ["cum_volume", "cum_amount", "last_price"],
    "book_price": [
        "bid1p", "bid2p", "bid3p", "bid4p", "bid5p",
        "ask1p", "ask2p", "ask3p", "ask4p", "ask5p",
    ],
    "book_quantity": [
        "bid1q", "bid2q", "bid3q", "bid4q", "bid5q",
        "ask1q", "ask2q", "ask3q", "ask4q", "ask5q",
    ],
    "book": [
        "bid1p", "bid2p", "bid3p", "bid4p", "bid5p",
        "bid1q", "bid2q", "bid3q", "bid4q", "bid5q",
        "ask1p", "ask2p", "ask3p", "ask4p", "ask5p",
        "ask1q", "ask2q", "ask3q", "ask4q", "ask5q",
    ],
}


class UnionFind:
    def __init__(self, size):
        self.parent = np.arange(size)
        self.size = np.ones(size, dtype=np.int32)

    def find(self, value):
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, first, second):
        first = self.find(first)
        second = self.find(second)
        if first == second:
            return
        if self.size[first] < self.size[second]:
            first, second = second, first
        self.parent[second] = first
        self.size[first] += self.size[second]


def update_matrices(data, time_count, stock_count, signal):
    present = np.zeros((time_count, stock_count), dtype=bool)
    active = np.zeros((time_count, stock_count), dtype=bool)
    changed_fields = np.zeros((time_count, stock_count), dtype=np.int8)
    present[data["time_code"], data["stock_code"]] = True
    active[data["time_code"], data["stock_code"]] = data[
        f"updated_{signal}"
    ].to_numpy()
    changed_fields[data["time_code"], data["stock_code"]] = data[
        f"changed_field_count_{signal}"
    ].to_numpy()
    return present, active, changed_fields


def pair_metrics(present, active):
    common = present.T.astype(np.int32) @ present.astype(np.int32)
    both_active = active.T.astype(np.int32) @ active.astype(np.int32)
    active_left = active.T.astype(np.int32) @ present.astype(np.int32)
    active_right = present.T.astype(np.int32) @ active.astype(np.int32)
    active_union = active_left + active_right - both_active
    inactive_both = common - active_left - active_right + both_active
    agreement = np.divide(
        both_active + inactive_both,
        common,
        out=np.full(common.shape, np.nan, dtype=float),
        where=common > 0,
    )
    jaccard = np.divide(
        both_active,
        active_union,
        out=np.full(common.shape, np.nan, dtype=float),
        where=active_union > 0,
    )
    diagonal = np.eye(len(common), dtype=bool)
    common[diagonal] = 0
    active_union[diagonal] = 0
    jaccard[diagonal] = np.nan
    agreement[diagonal] = np.nan
    return common, active_union, jaccard, agreement


def graph_components(adjacency, nodes):
    remaining = set(nodes)
    components = []
    while remaining:
        seed = remaining.pop()
        component = [seed]
        pending = [seed]
        while pending:
            current = pending.pop()
            neighbors = np.flatnonzero(adjacency[current])
            for neighbor in neighbors:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    pending.append(neighbor)
                    component.append(neighbor)
        components.append(component)
    return components


def dense_groups(adjacency, score, min_neighbor_rate):
    unassigned = set(range(len(adjacency)))
    degree = adjacency.sum(axis=1)
    groups = []
    while unassigned:
        seed = max(unassigned, key=lambda node: degree[node])
        group = [seed]
        unassigned.remove(seed)
        while True:
            candidates = set()
            for member in group:
                candidates.update(np.flatnonzero(adjacency[member]))
            candidates.intersection_update(unassigned)
            best = None
            best_key = None
            for candidate in candidates:
                proposed = group + [candidate]
                proposed_adjacency = adjacency[np.ix_(proposed, proposed)]
                rates = proposed_adjacency.sum(axis=1) / (len(proposed) - 1)
                if rates.min() < min_neighbor_rate:
                    continue
                candidate_score = score[candidate, group].mean()
                common_neighbors = adjacency[candidate, group].sum()
                key = (rates.min(), candidate_score, common_neighbors)
                if best_key is None or key > best_key:
                    best = candidate
                    best_key = key
            if best is None:
                break
            group.append(best)
            unassigned.remove(best)
        groups.append(group)
    return groups


def build_groups(
    score,
    common,
    active_union,
    threshold,
    min_common,
    min_union,
    cluster_mode,
    min_neighbor_rate,
):
    stock_count = len(score)
    valid = (
        np.triu(score >= threshold, k=1)
        & (common >= min_common)
        & (np.triu(np.ones(score.shape, dtype=bool), k=1))
    )
    valid &= active_union >= min_union
    # A pair with no active union has no evidence of a shared update pattern.
    valid &= np.isfinite(score)

    adjacency = valid | valid.T
    left, right = np.nonzero(valid)
    graph_groups = graph_components(adjacency, range(stock_count))
    if cluster_mode == "components":
        groups = graph_groups
    else:
        groups = dense_groups(adjacency, score, min_neighbor_rate)

    labels = np.zeros(stock_count, dtype=np.int32)
    sizes = []
    for group_id, group in enumerate(groups, start=1):
        labels[group] = group_id
        sizes.append(len(group))
    return labels, np.asarray(sizes), len(left), len(graph_groups)


def upper_values(matrix, mask):
    upper = np.triu(mask, k=1)
    return matrix[upper]


def mean_masked(matrix, mask):
    values = upper_values(matrix, mask)
    return values.mean() if len(values) else np.nan


def stock_group_rows(
    thresholds,
    labels_by_threshold,
    sizes_by_threshold,
    stock_ids,
    train_present,
    train_active,
    test_present,
    test_active,
):
    rows = []
    for threshold in thresholds:
        labels = labels_by_threshold[threshold]
        sizes = sizes_by_threshold[threshold]
        for stock, stock_id in enumerate(stock_ids):
            group_id = int(labels[stock])
            rows.append(
                {
                    "threshold": threshold,
                    "stock_id": stock_id,
                    "group_id": group_id,
                    "group_size": int(sizes[group_id - 1]),
                    "non_singleton": sizes[group_id - 1] > 1,
                    "train_present_rounds": int(train_present[:, stock].sum()),
                    "train_active_rounds": int(train_active[:, stock].sum()),
                    "test_present_rounds": int(test_present[:, stock].sum()),
                    "test_active_rounds": int(test_active[:, stock].sum()),
                }
            )
    return pd.DataFrame(rows)


def pair_report(
    thresholds,
    labels_by_threshold,
    score_train,
    score_test,
    common_train,
    common_test,
    active_union_train,
    active_union_test,
    stock_ids,
    min_common,
    report_pairs,
):
    rows = []
    left, right = np.triu_indices(len(stock_ids), k=1)
    eligible = (
        (common_train[left, right] >= min_common)
        & np.isfinite(score_train[left, right])
    )
    candidates = np.flatnonzero(eligible)
    order = candidates[
        np.argsort(score_train[left[candidates], right[candidates]])[::-1]
    ][:report_pairs]
    for threshold in thresholds:
        labels = labels_by_threshold[threshold]
        for index in order:
            first, second = left[index], right[index]
            rows.append(
                {
                    "threshold": threshold,
                    "stock_a": stock_ids[first],
                    "stock_b": stock_ids[second],
                    "train_common_rounds": int(common_train[first, second]),
                    "train_active_union_rounds": int(active_union_train[first, second]),
                    "train_activity_jaccard": score_train[first, second],
                    "test_common_rounds": int(common_test[first, second]),
                    "test_active_union_rounds": int(active_union_test[first, second]),
                    "test_activity_jaccard": score_test[first, second],
                    "same_train_group": labels[first] == labels[second],
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Raw CSV for one trading day")
    parser.add_argument(
        "--session",
        choices=["continuous", "am", "pm", "all"],
        default="continuous",
        help="Snapshot session used for the analysis",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        help="Activity-Jaccard thresholds used to build candidate groups",
    )
    parser.add_argument(
        "--signal",
        choices=list(SIGNAL_COLUMNS),
        default="all",
        help="Update signal used for pair scores and grouping",
    )
    parser.add_argument(
        "--cluster-mode",
        choices=["dense", "components"],
        default="dense",
        help="Dense groups prevent bridge-based merging; components keeps the old method",
    )
    parser.add_argument(
        "--min-neighbor-rate",
        type=float,
        default=0.8,
        help="Minimum fraction of within-group neighbors for dense grouping",
    )
    parser.add_argument(
        "--min-common",
        type=int,
        default=30,
        help="Minimum common snapshots for a stock pair",
    )
    parser.add_argument(
        "--min-active-union",
        type=int,
        default=5,
        help="Minimum snapshots with at least one update in a stock pair",
    )
    parser.add_argument(
        "--report-pairs",
        type=int,
        default=50000,
        help="Number of high-scoring pairs written for each threshold",
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if min(args.min_common, args.min_active_union, args.report_pairs) < 1:
        parser.error("Minimum counts and report size must be positive")
    if not all(0 <= threshold <= 1 for threshold in args.thresholds):
        parser.error("Activity thresholds must be in [0, 1]")
    if not 0 < args.min_neighbor_rate <= 1:
        parser.error("Minimum neighbor rate must be in (0, 1]")

    usecols = ["time", "stock_id", *STATE_COLUMNS]
    df = pd.read_csv(args.csv, usecols=usecols, dtype={"time": str, "stock_id": str})
    if args.session == "continuous":
        mask = (
            df["time"].between("09:30:00.000", "11:30:00.000", inclusive="left")
            | df["time"].between("13:00:00.000", "14:57:00.000", inclusive="left")
        )
    elif args.session == "am":
        mask = df["time"].between("09:30:00.000", "11:30:00.000", inclusive="left")
    elif args.session == "pm":
        mask = df["time"].between("13:00:00.000", "14:57:00.000", inclusive="left")
    else:
        mask = pd.Series(True, index=df.index)
    data = df.loc[mask].drop_duplicates(["time", "stock_id"]).copy()

    time_ids, time_labels = pd.factorize(data["time"], sort=True)
    stock_ids = pd.Index(data["stock_id"].unique())
    stock_codes = pd.Series(np.arange(len(stock_ids)), index=stock_ids)
    data["time_code"] = time_ids
    data["stock_code"] = data["stock_id"].map(stock_codes).to_numpy()
    data = data.sort_values(["stock_code", "time_code"])

    previous = data.groupby("stock_code", sort=False)[STATE_COLUMNS].shift()
    has_previous = previous.notna().any(axis=1)
    changed = data[STATE_COLUMNS].ne(previous)
    for signal, columns in SIGNAL_COLUMNS.items():
        count_column = f"changed_field_count_{signal}"
        data[count_column] = changed[columns].sum(axis=1).where(
            has_previous, 0
        ).astype(np.int16)
        data[f"updated_{signal}"] = data[count_column] > 0
    data = data.sort_values(["time_code", "stock_code"])

    present, active, changed_fields = update_matrices(
        data, len(time_labels), len(stock_ids), args.signal
    )
    split = len(time_labels) // 2
    if split < 1 or split == len(time_labels):
        parser.error("At least two snapshot times are required")
    train_present, test_present = present[:split], present[split:]
    train_active, test_active = active[:split], active[split:]
    train_fields, test_fields = changed_fields[:split], changed_fields[split:]

    common_train, union_train, score_train, agreement_train = pair_metrics(
        train_present, train_active
    )
    common_test, union_test, score_test, agreement_test = pair_metrics(
        test_present, test_active
    )

    round_activity = pd.DataFrame(
        {
            "time": time_labels,
            "split": np.where(np.arange(len(time_labels)) < split, "train", "test"),
            "stocks_present": present.sum(axis=1),
            "active_stocks": active.sum(axis=1),
            "active_fraction": active.sum(axis=1) / present.sum(axis=1),
            "mean_changed_fields": np.divide(
                changed_fields.sum(axis=1),
                present.sum(axis=1),
                out=np.zeros(len(time_labels), dtype=float),
                where=present.sum(axis=1) > 0,
            ),
        }
    )
    stock_summary = pd.DataFrame(
        {
            "stock_id": stock_ids,
            "train_present_rounds": train_present.sum(axis=0),
            "train_active_rounds": train_active.sum(axis=0),
            "train_active_rate": train_active.sum(axis=0)
            / np.maximum(train_present.sum(axis=0), 1),
            "test_present_rounds": test_present.sum(axis=0),
            "test_active_rounds": test_active.sum(axis=0),
            "test_active_rate": test_active.sum(axis=0)
            / np.maximum(test_present.sum(axis=0), 1),
        }
    )

    thresholds = sorted(set(args.thresholds))
    labels_by_threshold = {}
    sizes_by_threshold = {}
    summary_rows = []
    for threshold in thresholds:
        labels, sizes, candidate_pairs, graph_components_count = build_groups(
            score_train,
            common_train,
            union_train,
            threshold,
            args.min_common,
            args.min_active_union,
            args.cluster_mode,
            args.min_neighbor_rate,
        )
        labels_by_threshold[threshold] = labels
        sizes_by_threshold[threshold] = sizes
        same_group = labels[:, None] == labels[None, :]
        non_singleton = sizes[labels - 1] > 1
        same_group &= non_singleton[:, None] & non_singleton[None, :]
        train_valid = (
            common_train >= args.min_common
        ) & np.isfinite(score_train)
        test_valid = (
            common_test >= args.min_common
        ) & np.isfinite(score_test)
        within_train = same_group & train_valid
        within_test = same_group & test_valid
        between_test = (~same_group) & test_valid
        summary_rows.append(
            {
                "threshold": threshold,
                "candidate_pairs": candidate_pairs,
                "graph_components": graph_components_count,
                "all_components": len(sizes),
                "non_singleton_groups": int((sizes > 1).sum()),
                "assigned_stocks": int(non_singleton.sum()),
                "singleton_stocks": int((sizes == 1).sum()),
                "largest_group_size": int(sizes.max()),
                "within_train_pairs": int(np.triu(within_train, 1).sum()),
                "within_test_pairs": int(np.triu(within_test, 1).sum()),
                "mean_within_train_jaccard": mean_masked(
                    score_train, within_train
                ),
                "mean_within_test_jaccard": mean_masked(score_test, within_test),
                "mean_within_test_agreement": mean_masked(
                    agreement_test, within_test
                ),
                "mean_between_test_jaccard": mean_masked(score_test, between_test),
                "test_within_between_margin": mean_masked(
                    score_test, within_test
                )
                - mean_masked(score_test, between_test),
            }
        )

    summary = pd.DataFrame(summary_rows)
    groups = stock_group_rows(
        thresholds,
        labels_by_threshold,
        sizes_by_threshold,
        stock_ids,
        train_present,
        train_active,
        test_present,
        test_active,
    )
    pairs = pair_report(
        thresholds,
        labels_by_threshold,
        score_train,
        score_test,
        common_train,
        common_test,
        union_train,
        union_test,
        stock_ids,
        args.min_common,
        args.report_pairs,
    )

    out = (
        args.out / args.csv.stem / "09_update_pattern_group_scan" / args.session
        / args.signal / args.cluster_mode
    )
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "threshold_summary.csv", index=False)
    groups.to_csv(out / "stock_groups.csv", index=False)
    pairs.to_csv(out / "pair_scores.csv", index=False)
    stock_summary.to_csv(out / "stock_summary.csv", index=False)
    round_activity.to_csv(out / "round_activity.csv", index=False)
    np.savez_compressed(
        out / "activity_matrices.npz",
        train_present=train_present,
        train_active=train_active,
        test_present=test_present,
        test_active=test_active,
        train_changed_fields=train_fields,
        test_changed_fields=test_fields,
    )

    figure, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    axes[0].plot(summary["threshold"], summary["non_singleton_groups"], "o-")
    axes[0].set_xlabel("Activity-Jaccard threshold")
    axes[0].set_ylabel("Non-singleton groups")
    axes[0].set_title("Candidate group count")
    axes[0].grid(alpha=0.2)
    axes[1].plot(
        summary["threshold"],
        summary["mean_within_test_jaccard"],
        "o-",
        label="Within group",
    )
    axes[1].plot(
        summary["threshold"],
        summary["mean_between_test_jaccard"],
        "o-",
        label="Between groups",
    )
    axes[1].set_xlabel("Activity-Jaccard threshold")
    axes[1].set_ylabel("Test activity Jaccard")
    axes[1].set_title("Held-out update-pattern separation")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.2)
    figure.savefig(out / "threshold_summary.png", dpi=180)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
