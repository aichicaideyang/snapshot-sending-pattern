"""Build the global inversion graph for a fixed monotone-group hypothesis.

If stocks within each fixed group must arrive in strictly increasing stock-ID
order, a pair that ever appears as a higher ID before a lower ID cannot belong
to the same group. This script records those pairwise conflicts across the
whole day and colors the resulting graph with a DSATUR greedy coloring.

The graph is a diagnostic. A coloring using four colors is a concrete
four-group candidate. A greedy coloring using more than four colors is
evidence against four groups, but it is not an exact proof of non-four-
colorability. A clique or a per-time decreasing sequence of size greater than
four is a proof that four monotone groups cannot explain the observations.
"""

import argparse
import csv
import importlib
from collections import Counter
from pathlib import Path

import numpy as np


SOURCE = importlib.import_module("62_continuous_run_counts")


def popcount(value):
    """Python 3.9-compatible population count."""
    return value.bit_count() if hasattr(int, "bit_count") else bin(value).count("1")


def minimum_increasing_lane_count(clocks, stocks):
    """Return the minimum number of strictly increasing subsequences."""
    # Equal clocks do not establish an order. Arrange each tie in ascending
    # stock-ID order before computing the lower bound.
    order = np.lexsort((stocks, clocks))
    stocks = stocks[order]
    tails = []
    for value in stocks.tolist():
        best = -1
        best_tail = -1
        for index, tail in enumerate(tails):
            if tail < value and tail > best_tail:
                best = index
                best_tail = tail
        if best < 0:
            tails.append(value)
        else:
            tails[best] = value
        tails.sort()
    return len(tails)


def collect_stock_ids(read):
    stocks = set()
    times = 0
    for _, raw in read():
        _, current, _, _ = SOURCE.prepare_runs(raw)
        stocks.update(map(int, current))
        times += 1
    if not stocks:
        raise ValueError("No continuous-trading snapshots found")
    return np.asarray(sorted(stocks), dtype=np.int64), times


def build_conflicts(read, stock_ids, out):
    """Return one bitset per stock for all higher IDs seen before it."""
    n = len(stock_ids)
    conflict_masks = [0] * n
    rows = []
    lane_counts = Counter()
    total_inversions = 0
    times = 0
    max_lanes = 0
    max_lanes_time = ""
    for ns, raw in read():
        clocks, stocks, _, _ = SOURCE.prepare_runs(raw)
        ranks = np.searchsorted(stock_ids, stocks)
        seen = 0
        inversions = 0
        start = 0
        while start < len(ranks):
            stop = start + 1
            while stop < len(ranks) and clocks[stop] == clocks[start]:
                stop += 1
            for rank in ranks[start:stop].tolist():
                greater = seen & ~((1 << (rank + 1)) - 1)
                if greater:
                    conflict_masks[rank] |= greater
                    inversions += popcount(greater)
            for rank in ranks[start:stop].tolist():
                seen |= 1 << rank
            start = stop
        lanes = minimum_increasing_lane_count(clocks, stocks)
        lane_counts[lanes] += 1
        times += 1
        total_inversions += inversions
        if lanes > max_lanes:
            max_lanes = lanes
            max_lanes_time = SOURCE.format_time(ns)
        rows.append(
            {
                "time": SOURCE.format_time(ns),
                "stocks": len(stocks),
                "minimum_increasing_lanes": lanes,
                "inversion_pairs": inversions,
            }
        )
    if not rows:
        raise ValueError("No continuous-trading snapshots found")
    write_csv(
        out / "by_time.csv",
        ["time", "stocks", "minimum_increasing_lanes", "inversion_pairs"],
        rows,
    )
    return conflict_masks, lane_counts, total_inversions, max_lanes, max_lanes_time


def make_symmetric_adjacency(conflict_masks):
    adjacency = conflict_masks.copy()
    for lower, mask in enumerate(conflict_masks):
        while mask:
            bit = mask & -mask
            higher = bit.bit_length() - 1
            adjacency[higher] |= 1 << lower
            mask ^= bit
    return adjacency


def dsatur_greedy(adjacency):
    """Color a bitset graph using saturation degree with deterministic ties."""
    n = len(adjacency)
    colors = [-1] * n
    saturation = [0] * n
    remaining = (1 << n) - 1
    for _ in range(n):
        mask = remaining
        chosen = -1
        chosen_key = None
        while mask:
            bit = mask & -mask
            vertex = bit.bit_length() - 1
            key = (popcount(saturation[vertex]), popcount(adjacency[vertex]), -vertex)
            if chosen_key is None or key > chosen_key:
                chosen = vertex
                chosen_key = key
            mask ^= bit
        used = saturation[chosen]
        color = 0
        while used & (1 << color):
            color += 1
        colors[chosen] = color
        remaining ^= 1 << chosen
        neighbors = adjacency[chosen] & remaining
        color_bit = 1 << color
        while neighbors:
            bit = neighbors & -neighbors
            vertex = bit.bit_length() - 1
            saturation[vertex] |= color_bit
            neighbors ^= bit
    return np.asarray(colors, dtype=np.int32), int(max(colors) + 1)


def count_edges(adjacency):
    return sum(popcount(mask) for mask in adjacency) // 2


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_graph(out, stock_ids, adjacency, colors, write_edges):
    write_csv(
        out / "stock_conflict_graph.csv",
        ["stock_id", "conflict_degree", "greedy_group_id"],
        (
            {
                "stock_id": int(stock),
                "conflict_degree": popcount(adjacency[index]),
                "greedy_group_id": int(colors[index]) + 1,
            }
            for index, stock in enumerate(stock_ids)
        ),
    )
    groups = (
        {"group_id": int(colors[index]) + 1, "stock_id": int(stock)}
        for index, stock in enumerate(stock_ids)
    )
    write_csv(out / "candidate_groups.csv", ["group_id", "stock_id"], groups)
    if not write_edges:
        return
    with (out / "conflict_edges.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stock_a", "stock_b"])
        for lower, mask in enumerate(adjacency):
            mask &= ~((1 << (lower + 1)) - 1)
            while mask:
                bit = mask & -mask
                higher = bit.bit_length() - 1
                writer.writerow([int(stock_ids[lower]), int(stock_ids[higher])])
                mask ^= bit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/2.csv"))
    parser.add_argument(
        "--session", choices=("continuous", "am", "pm", "all"), default="continuous"
    )
    parser.add_argument("--chunk-size", type=int, default=50_000)
    parser.add_argument("--write-edges", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    if not args.csv.is_file():
        parser.error(f"Input file not found: {args.csv}")
    out = args.out or Path("results/71_sze_global_conflict_graph") / args.csv.stem / args.session
    out.mkdir(parents=True, exist_ok=True)
    try:
        with SOURCE.snapshot_reader(args.csv, args.chunk_size, args.session) as read:
            stock_ids, times = collect_stock_ids(read)
            conflicts, lane_counts, total_inversions, max_lanes, max_time = build_conflicts(
                read, stock_ids, out
            )
            adjacency = make_symmetric_adjacency(conflicts)
        colors, color_count = dsatur_greedy(adjacency)
        save_graph(out, stock_ids, adjacency, colors, args.write_edges)
        edge_count = count_edges(adjacency)
        median_lanes = float(np.median(np.repeat(list(lane_counts), list(lane_counts.values()))))
        lines = [
            f"Times={times} stocks={len(stock_ids)}",
            f"Minimum increasing lanes median={median_lanes:g} max={max_lanes} "
            f"times_at_max={lane_counts[max_lanes]} first_max_time={max_time}",
            f"Observed inversion pairs={total_inversions} unique conflict edges={edge_count}",
            f"DSATUR greedy colors={color_count}",
            f"Candidate groups: {out / 'candidate_groups.csv'}",
            "A conflict edge means the two stocks appeared in descending stock-ID order at least once.",
            "Four groups are compatible with this necessary condition when the greedy color count is <= 4.",
            "A greedy color count above four is evidence against four groups, not an exact proof.",
        ]
        (out / "diagnosis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        print(f"Saved to {out}")
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
