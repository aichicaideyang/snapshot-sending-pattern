"""Build pairwise same-segment matrices and greedily pack stable groups.

For each pair of stocks this script records how often the pair is jointly
observed and how often it belongs to one strictly increasing segment. A pair
is eligible for the strict grouping rule when it has enough joint observations
and never splits in the selected rounds.
"""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse


SESSION_WINDOWS = {
    "am": ("09:30:00.000", "11:30:00.000"),
    "pm": ("13:00:00.000", "14:57:00.000"),
}


def keep_time(value, session):
    if session == "continuous":
        return any(start <= value < end for start, end in SESSION_WINDOWS.values())
    start, end = SESSION_WINDOWS[session]
    return start <= value < end


def read_data(path, session):
    data = pd.read_csv(
        path,
        usecols=["clock", "time", "stock_id"],
        dtype={"clock": "int64", "time": "string", "stock_id": "int64"},
    )
    if data["time"].isna().any() or data["stock_id"].isna().any():
        raise ValueError("clock, time, and stock_id must not contain missing values")
    data = data.loc[data["time"].map(lambda value: keep_time(str(value), session))].copy()
    if data.empty:
        raise ValueError(f"No snapshots found for session {session}")
    data = data.sort_values("clock", kind="stable")
    return data.drop_duplicates(["time", "stock_id"], keep="first")


def segment_labels(stocks, split_group4, group4_min):
    starts = stocks[1:] <= stocks[:-1]
    if split_group4:
        board4 = stocks >= group4_min
        starts |= board4[1:] != board4[:-1]
    return 1 + np.r_[0, np.cumsum(starts)]


def select_rounds(data, expected_stock_count, min_round_coverage):
    denominator = expected_stock_count or int(data["stock_id"].nunique())
    rounds = []
    for time, frame in data.groupby("time", sort=False, observed=True):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        stock_count = len(frame)
        coverage = stock_count / denominator if denominator else np.nan
        rounds.append({
            "time": str(time),
            "frame": frame,
            "stock_count": stock_count,
            "coverage": coverage,
            "selected": bool(coverage >= min_round_coverage),
        })
    return rounds, denominator


def build_matrices(rounds, codes, split_group4, group4_min):
    code_to_index = {int(code): index for index, code in enumerate(codes)}
    presence_rows, presence_cols = [], []
    segment_rows, segment_cols = [], []
    selected_times = []
    selected_coverages = []
    segment_index = 0
    for round_index, row in enumerate(rounds):
        if not row["selected"]:
            continue
        frame = row["frame"]
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        columns = np.array([code_to_index[int(stock)] for stock in stocks], dtype=np.int32)
        presence_rows.extend([len(selected_times)] * len(columns))
        presence_cols.extend(columns.tolist())
        labels = segment_labels(stocks, split_group4, group4_min)
        for label in np.unique(labels):
            members = columns[labels == label]
            segment_rows.extend([segment_index] * len(members))
            segment_cols.extend(members.tolist())
            segment_index += 1
        selected_times.append(row["time"])
        selected_coverages.append(row["coverage"])

    n_stocks = len(codes)
    n_rounds = len(selected_times)
    if not n_rounds:
        raise ValueError("No snapshots remain after the coverage filter")
    presence = sparse.csr_matrix(
        (np.ones(len(presence_rows), dtype=np.int8), (presence_rows, presence_cols)),
        shape=(n_rounds, n_stocks),
    )
    segments = sparse.csr_matrix(
        (np.ones(len(segment_rows), dtype=np.int8), (segment_rows, segment_cols)),
        shape=(segment_index, n_stocks),
    )
    joint = (presence.T @ presence).toarray().astype(np.int32)
    same = (segments.T @ segments).toarray().astype(np.int32)
    split = joint - same
    return joint, same, split, selected_times, np.asarray(selected_coverages)


def build_stable_edges(joint, same, split, min_joint, max_split, min_same_rate):
    with np.errstate(divide="ignore", invalid="ignore"):
        same_rate = np.divide(same, joint, out=np.full_like(same, np.nan, dtype=float), where=joint > 0)
    stable = (
        (joint >= min_joint)
        & (split <= max_split)
        & (same_rate >= min_same_rate)
    )
    np.fill_diagonal(stable, True)
    return same_rate, stable


def greedy_groups(stable, codes, reverse=False):
    order = np.arange(len(codes))[::-1] if reverse else np.arange(len(codes))
    used = np.zeros(len(codes), dtype=bool)
    groups = []
    for head in order:
        if used[head]:
            continue
        members = [int(head)]
        used[head] = True
        for candidate in order:
            if used[candidate]:
                continue
            if bool(np.all(stable[np.asarray(members), candidate])):
                members.append(int(candidate))
                used[candidate] = True
        groups.append(members)
    return groups


def group_reports(groups, codes, joint, same, split, same_rate, direction):
    member_rows = []
    summary_rows = []
    for group_id, members in enumerate(groups, start=1):
        members = sorted(members)
        pair_indices = [(a, b) for offset, a in enumerate(members) for b in members[offset + 1:]]
        pair_rates = [same_rate[a, b] for a, b in pair_indices]
        pair_joint = [joint[a, b] for a, b in pair_indices]
        pair_split = [split[a, b] for a, b in pair_indices]
        summary_rows.append({
            "direction": direction,
            "group_id": group_id,
            "head_stock_id": int(codes[members[0]]),
            "group_size": len(members),
            "min_same_rate": min(pair_rates) if pair_rates else 1.0,
            "min_joint_count": min(pair_joint) if pair_joint else 0,
            "max_split_count": max(pair_split) if pair_split else 0,
            "mean_same_rate": np.mean(pair_rates) if pair_rates else 1.0,
        })
        for member_rank, member in enumerate(members, start=1):
            member_rows.append({
                "direction": direction,
                "group_id": group_id,
                "head_stock_id": int(codes[members[0]]),
                "member_rank": member_rank,
                "stock_id": int(codes[member]),
            })
    return pd.DataFrame(summary_rows), pd.DataFrame(member_rows)


def conflict_report(joint, same, split, same_rate, codes, min_joint, top):
    mask = np.triu((joint >= min_joint) & (split > 0), k=1)
    pairs = np.argwhere(mask)
    rows = [{
        "stock_a": int(codes[a]),
        "stock_b": int(codes[b]),
        "joint_count": int(joint[a, b]),
        "same_count": int(same[a, b]),
        "split_count": int(split[a, b]),
        "same_rate": same_rate[a, b],
    } for a, b in pairs]
    report = pd.DataFrame(rows)
    if report.empty:
        return report
    return report.sort_values(
        ["split_count", "joint_count", "same_rate", "stock_a", "stock_b"],
        ascending=[False, False, True, True, True],
    ).head(top)


def transitivity_report(stable, codes, top):
    adjacency = sparse.csr_matrix(stable.astype(np.int8))
    common_neighbors = adjacency @ adjacency
    open_wedges = common_neighbors.multiply(sparse.csr_matrix((~stable).astype(np.int8)))
    open_wedges.setdiag(0)
    open_wedges.eliminate_zeros()
    coo = sparse.triu(open_wedges, k=1).tocoo()
    rows = pd.DataFrame({
        "stock_a": codes[coo.row].astype(np.int64),
        "stock_b": codes[coo.col].astype(np.int64),
        "common_stable_neighbors": coo.data.astype(np.int64),
    }).sort_values("common_stable_neighbors", ascending=False)
    return rows.head(top), int(coo.data.sum())


def plot_reports(group_summary, same_rate, codes, out, heatmap_stocks):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for direction, frame in group_summary.groupby("direction"):
        axes[0].hist(frame["group_size"], bins=30, alpha=0.6, label=direction)
    axes[0].set_xlabel("group size")
    axes[0].set_ylabel("group count")
    axes[0].set_title("Greedy group-size distribution")
    axes[0].legend()

    count = min(heatmap_stocks, len(codes))
    matrix = same_rate[:count, :count]
    image = axes[1].imshow(matrix, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
    labels = [str(code) for code in codes[:count]]
    tick_step = max(1, count // 20)
    ticks = np.arange(0, count, tick_step)
    axes[1].set_xticks(ticks, [labels[i] for i in ticks], rotation=90, fontsize=6)
    axes[1].set_yticks(ticks, [labels[i] for i in ticks], fontsize=6)
    axes[1].set_title("Pairwise same-segment rate, low stock IDs")
    fig.colorbar(image, ax=axes[1], label="same-segment rate")
    fig.tight_layout()
    fig.savefig(out / "pairwise_group_clique_scan.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv", nargs="?", type=Path, default=Path("../data/1.csv"),
        help="CSV containing clock, time, and integer stock_id, default ../data/1.csv",
    )
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--expected-stock-count", type=int,
                        help="Optional coverage denominator. By default all observed stock IDs are scanned")
    parser.add_argument("--min-round-coverage", type=float, default=0.0,
                        help="Discard snapshots below this coverage. Default 0 keeps every snapshot")
    parser.add_argument("--min-joint", type=int, default=1,
                        help="Minimum jointly observed snapshots for a stable pair, default 1")
    parser.add_argument("--max-split", type=int, default=0,
                        help="Maximum split observations allowed for a stable pair")
    parser.add_argument("--min-same-rate", type=float, default=1.0,
                        help="Minimum same-segment rate for a stable pair")
    parser.add_argument("--group4-min", type=int, default=300000)
    parser.add_argument("--no-split-300", action="store_true",
                        help="Do not split a run when it changes between ordinary and group-4 stock IDs")
    parser.add_argument("--top-conflicts", type=int, default=10000)
    parser.add_argument("--top-transitivity", type=int, default=10000)
    parser.add_argument("--heatmap-stocks", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.min_round_coverage < 0 or args.min_round_coverage > 1:
        parser.error("--min-round-coverage must be in [0, 1]")
    if args.min_joint <= 0 or args.max_split < 0:
        parser.error("Require min-joint > 0 and max-split >= 0")
    if args.min_same_rate < 0 or args.min_same_rate > 1:
        parser.error("--min-same-rate must be in [0, 1]")

    try:
        data = read_data(args.csv, args.session)
        rounds, denominator = select_rounds(
            data, args.expected_stock_count, args.min_round_coverage,
        )
        codes = np.sort(data["stock_id"].unique()).astype(np.int64)
        joint, same, split, selected_times, selected_coverages = build_matrices(
            rounds, codes, not args.no_split_300, args.group4_min,
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    same_rate, stable = build_stable_edges(
        joint, same, split, args.min_joint, args.max_split, args.min_same_rate,
    )
    forward = greedy_groups(stable, codes, reverse=False)
    backward = greedy_groups(stable, codes, reverse=True)
    forward_summary, forward_members = group_reports(
        forward, codes, joint, same, split, same_rate, "ascending_stock_id",
    )
    backward_summary, backward_members = group_reports(
        backward, codes, joint, same, split, same_rate, "descending_stock_id",
    )
    group_summary = pd.concat([forward_summary, backward_summary], ignore_index=True)
    group_members = pd.concat([forward_members, backward_members], ignore_index=True)
    conflicts = conflict_report(joint, same, split, same_rate, codes, args.min_joint, args.top_conflicts)
    transitivity, open_wedge_count = transitivity_report(stable, codes, args.top_transitivity)

    assignments = []
    for direction, groups in (("ascending_stock_id", forward), ("descending_stock_id", backward)):
        for group_id, members in enumerate(groups, start=1):
            for member in members:
                assignments.append({
                    "direction": direction,
                    "group_id": group_id,
                    "head_stock_id": int(codes[members[0]]),
                    "stock_id": int(codes[member]),
                })
    assignments = pd.DataFrame(assignments)

    out = args.out / args.csv.stem / "26_pairwise_group_clique_scan" / args.session
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "pair_matrices.npz",
        stock_id=codes,
        joint_count=joint,
        same_count=same,
        split_count=split,
        same_rate=same_rate,
        stable_edge=stable,
    )
    pd.DataFrame([{
        "all_snapshots": len(rounds),
        "selected_snapshots": len(selected_times),
        "coverage_denominator": denominator,
        "min_round_coverage": args.min_round_coverage,
        "mean_selected_coverage": np.mean(selected_coverages),
        "stock_count": len(codes),
        "stable_edge_count": int(np.triu(stable, k=1).sum()),
        "ascending_group_count": len(forward),
        "descending_group_count": len(backward),
        "ascending_singleton_count": int(sum(len(group) == 1 for group in forward)),
        "descending_singleton_count": int(sum(len(group) == 1 for group in backward)),
        "transitivity_open_wedge_count": open_wedge_count,
    }]).to_csv(out / "run_summary.csv", index=False)
    group_summary.to_csv(out / "greedy_group_summary.csv", index=False)
    group_members.to_csv(out / "greedy_group_members.csv", index=False)
    assignments.to_csv(out / "stock_assignments.csv", index=False)
    stock_universe = (
        data.groupby("stock_id", as_index=False)
        .agg(
            snapshot_count=("time", "nunique"),
            first_time=("time", "min"),
            last_time=("time", "max"),
        )
        .sort_values("stock_id")
    )
    stock_universe.to_csv(out / "stock_universe.csv", index=False)
    conflicts.to_csv(out / "top_pair_conflicts.csv", index=False)
    transitivity.to_csv(out / "top_transitivity_violations.csv", index=False)
    plot_reports(group_summary, same_rate, codes, out, args.heatmap_stocks)

    print(f"Selected snapshots: {len(selected_times):,}/{len(rounds):,} | stocks: {len(codes):,}")
    print(f"Ascending groups: {len(forward):,} | descending groups: {len(backward):,}")
    print(f"Stable pair edges: {int(np.triu(stable, k=1).sum()):,}")
    print(f"Transitivity open wedges: {open_wedge_count:,}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
