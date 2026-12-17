"""Scan gap thresholds for a fixed stock grouping consistent with every observed round."""
import argparse
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd


DEFAULT_THRESHOLDS = [1000, 750, 500, 300, 200, 100, 75, 50, 35, 25, 15, 10, 5, 2, 1, 0]
CONFLICT_COLUMNS = [
    "threshold_us", "time", "conflict_type", "stock_a", "stock_b", "batch_a", "batch_b",
    "prior_separation_time", "prior_stock_a", "prior_stock_b", "first_connected_time",
]
GROUP_COLUMNS = ["threshold_us", "group_id", "stock_id", "group_size"]


class UnionFind:
    def __init__(self, stock_count):
        self.parent = list(range(stock_count))
        self.size = [1] * stock_count
        self.stock_bits = [1 << stock for stock in range(stock_count)]
        self.members = self.stock_bits.copy()
        # Each root stores the stocks previously observed apart from any of its members.
        self.separated = [0] * stock_count

    def find(self, stock):
        while self.parent[stock] != stock:
            self.parent[stock] = self.parent[self.parent[stock]]
            stock = self.parent[stock]
        return stock

    def union(self, first, second):
        if self.size[first] < self.size[second]:
            first, second = second, first
        self.parent[second] = first
        self.size[first] += self.size[second]
        self.members[first] |= self.members[second]
        self.separated[first] |= self.separated[second]
        return first


def batch_edges(gaps, threshold, stock_count):
    cuts = (np.flatnonzero(gaps > threshold) + 1).tolist()
    return [0, *cuts, stock_count]


def prior_separation(rounds, threshold, first_stock, other_members, stock_bits):
    for time, stocks, gaps in rounds:
        if first_stock not in stocks:
            continue
        first_position = stocks.index(first_stock)
        edges = batch_edges(gaps, threshold, len(stocks))
        for start, end in zip(edges, edges[1:]):
            if start <= first_position < end:
                continue
            for stock in stocks[start:end]:
                if other_members & stock_bits[stock]:
                    return time, stock
    raise RuntimeError("A recorded separation had no source round")


def scan_threshold(rounds, stock_ids, threshold, merge_history=None):
    groups = UnionFind(len(stock_ids))
    rounds_passed = 0
    rounds_rechecking_pairs = 0
    rechecked_pair_observations = 0
    conflict = None

    for time, stocks, gaps in rounds:
        edges = batch_edges(gaps, threshold, len(stocks))
        seen_roots = {}
        batches = []
        present = 0
        rechecked = 0
        for batch, (start, end) in enumerate(zip(edges, edges[1:]), start=1):
            roots = []
            batch_members = 0
            for position in range(start, end):
                stock = stocks[position]
                root = groups.find(stock)
                batch_members |= groups.stock_bits[stock]
                first = seen_roots.get(root)
                if first is None:
                    seen_roots[root] = (batch, stock, 1)
                    roots.append((root, position))
                elif first[0] != batch:
                    conflict = {
                        "time": time, "conflict_type": "split_existing_group",
                        "stock_a": stock_ids[first[1]], "stock_b": stock_ids[stock],
                        "batch_a": first[0], "batch_b": batch,
                    }
                    break
                else:
                    rechecked += first[2]
                    seen_roots[root] = (batch, first[1], first[2] + 1)
            if conflict:
                break
            batches.append((batch, roots, batch_members))
            present |= batch_members
        if conflict:
            break

        joined = []
        round_merges = []
        for batch, roots, batch_members in batches:
            root, first_position = roots[0]
            for other_root, other_position in roots[1:]:
                previously_separate = groups.members[root] & groups.separated[other_root]
                if previously_separate:
                    first_bit = previously_separate & -previously_separate
                    prior_stock = first_bit.bit_length() - 1
                    old_time, old_stock = prior_separation(
                        rounds[:rounds_passed], threshold, prior_stock,
                        groups.members[other_root], groups.stock_bits,
                    )
                    conflict = {
                        "time": time, "conflict_type": "merge_conflicts_with_prior_split",
                        "stock_a": stock_ids[stocks[first_position]],
                        "stock_b": stock_ids[stocks[other_position]],
                        "batch_a": batch, "batch_b": batch,
                        "prior_separation_time": old_time,
                        "prior_stock_a": stock_ids[prior_stock], "prior_stock_b": stock_ids[old_stock],
                    }
                    break
                root = groups.union(root, other_root)
                if merge_history is not None:
                    round_merges.append((rounds_passed, first_position, other_position))
            if conflict:
                break
            joined.append((root, batch_members))
        if conflict:
            break

        for root, batch_members in joined:
            groups.separated[root] |= present ^ batch_members
        if merge_history is not None:
            merge_history.extend(round_merges)
        rounds_passed += 1
        rounds_rechecking_pairs += bool(rechecked)
        rechecked_pair_observations += rechecked

    memberships = []
    summary = {
        "threshold_us": threshold,
        "status": "conflict" if conflict else "consistent",
        "total_rounds": len(rounds),
        "rounds_passed": rounds_passed,
        "first_conflict_time": conflict["time"] if conflict else None,
        "uncut_adjacent_gaps": sum(np.count_nonzero(gaps <= threshold) for _, _, gaps in rounds),
        "rounds_rechecking_pairs": rounds_rechecking_pairs,
        "rechecked_pair_observations": rechecked_pair_observations,
        "groups": None,
        "non_singleton_groups": None,
        "stocks_in_non_singleton_groups": None,
        "largest_group_size": None,
    }
    if conflict:
        conflict["threshold_us"] = threshold
    else:
        members_by_root = {}
        for stock, stock_id in enumerate(stock_ids):
            members_by_root.setdefault(groups.find(stock), []).append(stock_id)
        sizes = [len(members) for members in members_by_root.values()]
        summary.update(
            groups=len(sizes),
            non_singleton_groups=sum(size > 1 for size in sizes),
            stocks_in_non_singleton_groups=sum(size for size in sizes if size > 1),
            largest_group_size=max(sizes),
        )
        for group_id, members in enumerate(members_by_root.values(), start=1):
            memberships.extend((threshold, group_id, stock, len(members)) for stock in members)
    return summary, conflict, memberships


def merge_path(rounds, merge_history, first_stock, second_stock):
    # Each accepted union adds one edge between previously disconnected components.
    links = {}
    for round_index, first, second in merge_history:
        _, stocks, _ = rounds[round_index]
        links.setdefault(stocks[first], []).append((stocks[second], round_index, first, second))
        links.setdefault(stocks[second], []).append((stocks[first], round_index, second, first))

    previous = {first_stock: None}
    pending = [first_stock]
    while pending and second_stock not in previous:
        stock = pending.pop()
        for other, round_index, first, second in links.get(stock, ()):
            if other not in previous:
                previous[other] = (stock, round_index, first, second)
                pending.append(other)

    path = []
    if second_stock in previous:
        while second_stock != first_stock:
            second_stock, round_index, first, second = previous[second_stock]
            path.append((round_index, first, second))
    return path[::-1]


def first_connection_time(rounds, path):
    if path:
        last_merge = max(round_index for round_index, _, _ in path)
        return rounds[last_merge][0]
    return None


def write_pair_trace(rounds, stock_ids, threshold, pair, trace_times, out):
    history = []
    summary, conflict, _ = scan_threshold(rounds, stock_ids, threshold, history)
    first_stock, second_stock = pair
    first_id, second_id = stock_ids[first_stock], stock_ids[second_stock]
    path = merge_path(rounds, history, *pair)

    path_rows = []
    for link, (round_index, first, second) in enumerate(path, start=1):
        time, stocks, gaps = rounds[round_index]
        direction = 1 if first < second else -1
        for step, a in enumerate(range(first, second, direction), start=1):
            b = a + direction
            path_rows.append({
                "link": link, "step": step, "time": time,
                "link_stock_a": stock_ids[stocks[first]], "link_stock_b": stock_ids[stocks[second]],
                "stock_a": stock_ids[stocks[a]], "stock_b": stock_ids[stocks[b]],
                "gap_us": int(gaps[min(a, b)]),
            })

    pair_rows = []
    for round_index, (time, stocks, gaps) in enumerate(rounds):
        if first_stock not in stocks or second_stock not in stocks:
            continue
        first, second = stocks.index(first_stock), stocks.index(second_stock)
        span = gaps[min(first, second):max(first, second)]
        batch_a = int(np.count_nonzero(gaps[:first] > threshold)) + 1
        batch_b = int(np.count_nonzero(gaps[:second] > threshold)) + 1
        pair_rows.append({
            "time": time, "stock_a": first_id, "stock_b": second_id,
            "clock_diff_us": int(span.sum()), "max_adjacent_gap_us": int(span.max()),
            "intervening_stocks": len(span) - 1,
            "batch_a": batch_a, "batch_b": batch_b, "same_batch": batch_a == batch_b,
            "scan_accepted": round_index < summary["rounds_passed"],
        })

    out = out / "trace" / f"{threshold}us" / f"{quote(first_id, safe='')}_and_{quote(second_id, safe='')}"
    out.mkdir(parents=True, exist_ok=True)
    pair_columns = [
        "time", "stock_a", "stock_b", "clock_diff_us", "max_adjacent_gap_us",
        "intervening_stocks", "batch_a", "batch_b", "same_batch", "scan_accepted",
    ]
    pd.DataFrame(pair_rows, columns=pair_columns).to_csv(out / "pair_rounds.csv", index=False)
    path_columns = ["link", "step", "time", "link_stock_a", "link_stock_b", "stock_a", "stock_b", "gap_us"]
    pd.DataFrame(path_rows, columns=path_columns).to_csv(out / "merge_path.csv", index=False)

    connected_time = first_connection_time(rounds, path) or "none"
    first_same = next((row["time"] for row in pair_rows if row["same_batch"]), "none")
    print(f"First connected before any scan conflict: {connected_time}")
    print(f"First observed in the same batch: {first_same}")
    if conflict:
        print(f"First scan conflict: {conflict['time']} | {conflict['conflict_type']} | "
              f"stocks {conflict['stock_a']} and {conflict['stock_b']}")
    by_time = {row["time"]: row for row in pair_rows}
    for time in trace_times:
        row = by_time.get(time)
        if row is None:
            print(f"{time} | no joint observation in the selected session")
            continue
        print(f"{time} | clock difference {row['clock_diff_us']} us | "
              f"largest adjacent gap {row['max_adjacent_gap_us']} us | "
              f"batches {row['batch_a']} and {row['batch_b']}")
    print(f"Saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Raw CSV for one trading day, sorted by clock")
    parser.add_argument("--session", choices=["continuous", "am", "pm"], default="continuous")
    parser.add_argument("--thresholds", type=int, nargs="+", default=DEFAULT_THRESHOLDS,
                        help="Gap thresholds in microseconds, scanned from high to low")
    parser.add_argument("--trace-stocks", nargs=2, metavar=("STOCK_A", "STOCK_B"),
                        help="Trace when two stocks were first joined by the scan at one threshold")
    parser.add_argument("--trace-times", nargs="+", default=[], metavar="TIME",
                        help="Print raw pair and batch diagnostics for selected HH:MM:SS.mmm labels")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if min(args.thresholds) < 0:
        parser.error("Gap thresholds must be nonnegative")
    thresholds = sorted(set(args.thresholds), reverse=True)
    if args.trace_stocks and (len(thresholds) != 1 or args.trace_stocks[0] == args.trace_stocks[1]):
        parser.error("--trace-stocks requires two distinct stock IDs and one threshold")
    if args.trace_times and not args.trace_stocks:
        parser.error("--trace-times requires --trace-stocks")

    df = pd.read_csv(
        args.csv, usecols=["clock", "time", "stock_id"],
        dtype={"clock": "int64", "time": "category", "stock_id": "category"},
    )
    times = df["time"].cat.categories
    am = (times >= "09:30:00.000") & (times < "11:30:00.000")
    pm = (times >= "13:00:00.000") & (times < "14:57:00.000")
    selected_times = times[{"continuous": am | pm, "am": am, "pm": pm}[args.session]]
    data = df.loc[df["time"].isin(selected_times)].drop_duplicates(["time", "stock_id"])
    del df
    data["stock_id"] = data["stock_id"].cat.remove_unused_categories()
    stock_ids = data["stock_id"].cat.categories.tolist()
    rounds = []
    for time, frame in data.groupby("time", observed=True, sort=False):
        stocks = frame["stock_id"].cat.codes.tolist()
        gaps = np.diff(frame["clock"].to_numpy())
        rounds.append((time, stocks, gaps))
    del data
    rounds.sort(key=lambda record: record[0])
    if not rounds:
        parser.error("No rounds found in the selected session")

    out = args.out / args.csv.stem / "08_union_find_threshold_scan" / args.session
    stock_codes = {stock_id: code for code, stock_id in enumerate(stock_ids)}
    if args.trace_stocks:
        if any(stock not in stock_codes for stock in args.trace_stocks):
            parser.error("Both trace stock IDs must occur in the selected session")
        pair = [stock_codes[stock] for stock in args.trace_stocks]
        write_pair_trace(rounds, stock_ids, thresholds[0], pair, args.trace_times, out)
        return

    summaries = []
    conflicts = []
    memberships = []
    for threshold in thresholds:
        history = []
        summary, conflict, groups = scan_threshold(rounds, stock_ids, threshold, history)
        summaries.append(summary)
        memberships.extend(groups)
        uncut = summary["uncut_adjacent_gaps"]
        if conflict:
            conflicts.append(conflict)
            connection = ""
            if conflict["conflict_type"] == "split_existing_group":
                pair = [stock_codes[conflict[key]] for key in ("stock_a", "stock_b")]
                path = merge_path(rounds, history, *pair)
                connected_time = first_connection_time(rounds, path)
                conflict["first_connected_time"] = connected_time
                connection = f" | first connected {connected_time}"
            print(f"{threshold} us | {conflict['time']} | {conflict['conflict_type']} | "
                  f"stocks {conflict['stock_a']} and {conflict['stock_b']} | "
                  f"{uncut} uncut adjacent gaps{connection}", flush=True)
        else:
            print(f"{threshold} us | consistent across {summary['rounds_passed']} rounds | "
                  f"{summary['non_singleton_groups']} non-singleton groups | "
                  f"{summary['rounds_rechecking_pairs']} rounds rechecked pairs | "
                  f"{uncut} uncut adjacent gaps", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    summary_report = pd.DataFrame(summaries)
    for column in ("groups", "non_singleton_groups", "stocks_in_non_singleton_groups", "largest_group_size"):
        summary_report[column] = summary_report[column].astype("Int64")
    summary_report.to_csv(out / "threshold_summary.csv", index=False)
    pd.DataFrame(conflicts, columns=CONFLICT_COLUMNS).to_csv(out / "first_conflicts.csv", index=False)
    pd.DataFrame(memberships, columns=GROUP_COLUMNS).to_csv(out / "stock_groups.csv", index=False)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
