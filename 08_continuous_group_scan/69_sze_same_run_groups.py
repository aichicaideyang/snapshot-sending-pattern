"""Join stocks observed in the same increasing run, then replay all times for conflicts."""

import argparse
import csv
import importlib
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np


SOURCE = importlib.import_module("62_continuous_run_counts")
CHECKS = ("tested", "multi_run", "order_conflict", "tied_drop")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


class Partition:
    """Each successful union is an actual adjacent edge, forming a witness forest."""

    def __init__(self, session):
        self.session = session
        self.owner = {}
        self.members = {}
        self.born = {}
        self.appeared = defaultdict(int)
        self.edges = []
        self.history = {}
        self.examples = {}

    def add(self, ns, stocks, clocks, starts, lengths, selected):
        ids = stocks.tolist()
        # One bit per time. Joint coverage can be checked once the partition is final.
        now = 1 << len(self.history)
        for x in ids:
            self.appeared[x] |= now
        for x in set(ids).difference(self.owner):
            self.owner[x] = x
            self.members[x] = {x}
            self.born[x] = ns
        before = len(self.edges)
        bridges = 0
        for run in selected:
            if len(self.members) == 1:
                break
            start, length = int(starts[run]), int(lengths[run])
            for i in range(start, start + length - 1):
                a, b = ids[i], ids[i + 1]
                u, v = self.owner[a], self.owner[b]
                if u == v:
                    continue
                # Both components contain at least one stock from an earlier time.
                bridge = self.born[u] < ns and self.born[v] < ns
                bridges += int(bridge)
                self.edges.append(
                    dict(
                        time=SOURCE.format_time(ns),
                        segment_id=int(run) + 1,
                        length=length,
                        left=a,
                        right=b,
                        left_size=len(self.members[u]),
                        right_size=len(self.members[v]),
                        gap_clock=int(clocks[i + 1]) - int(clocks[i]),
                        bridge=bridge,
                    )
                )
                # Relabel only the smaller component. No conflict may suppress a required union.
                if len(self.members[u]) < len(self.members[v]):
                    u, v = v, u
                absorbed = self.members.pop(v)
                for x in absorbed:
                    self.owner[x] = u
                self.members[u].update(absorbed)
                self.born[u] = min(self.born[u], self.born.pop(v))
        self.history[ns] = dict(
            time=SOURCE.format_time(ns),
            stock_count=len(ids),
            segments=len(lengths),
            linking_runs=len(selected),
            merges=len(self.edges) - before,
            bridges=bridges,
            seen_stocks=len(self.owner),
            groups_so_far=len(self.members),
        )

    def freeze(self):
        self.groups = sorted(sorted(group) for group in self.members.values())
        lookup = {s: g for g, members in enumerate(self.groups) for s in members}
        self.codes = np.array(sorted(lookup), dtype=np.int64)
        self.labels = np.array([lookup[s] for s in self.codes], dtype=np.int64)
        self.stats = {name: np.zeros(len(self.groups), dtype=np.int64) for name in CHECKS}

    def replay(self, ns, stocks, clocks, segment):
        labels = self.labels[np.searchsorted(self.codes, stocks)]
        row = self.history[ns]

        def record(name, left, right):
            affected = np.unique(labels[left])
            self.stats[name][affected] += 1
            row[name + "_groups"] = len(affected)
            if name != "tested" and len(affected) and name not in self.examples:
                a, b = left[0], right[0]
                self.examples[name] = dict(
                    check=name,
                    time=row["time"],
                    group_id=int(labels[a]) + 1,
                    stock_a=int(stocks[a]),
                    stock_b=int(stocks[b]),
                    clock_a=int(clocks[a]),
                    clock_b=int(clocks[b]),
                    segment_a=int(segment[a]),
                    segment_b=int(segment[b]),
                )

        # Preserve arrival order inside each group to detect visits to distinct runs and ties.
        order = np.argsort(labels, kind="stable")
        same = labels[order[1:]] == labels[order[:-1]]
        left, right = order[:-1][same], order[1:][same]
        record("tested", left, right)
        split = segment[left] != segment[right]
        record("multi_run", left[split], right[split])
        tied = (clocks[left] == clocks[right]) & (stocks[left] > stocks[right])
        record("tied_drop", left[tied], right[tied])

        # In code order, a decreasing clock proves a strict inversion. This also
        # catches an inversion hidden by a clock tie in the original file order.
        by_code = np.lexsort((stocks, labels))
        # Both sorts have identical group boundaries.
        low, high = by_code[:-1][same], by_code[1:][same]
        inversion = clocks[high] < clocks[low]
        record("order_conflict", high[inversion], low[inversion])

    def evidence(self):
        # Trace how the two witnesses became connected, even if the union came later.
        graph = defaultdict(list)
        for i, edge in enumerate(self.edges):
            a, b = edge["left"], edge["right"]
            graph[a].append((b, i))
            graph[b].append((a, i))
        for name, event in self.examples.items():
            a, b = event["stock_a"], event["stock_b"]
            parent, stack = {a: None}, [a]
            while b not in parent:
                x = stack.pop()
                for y, index in graph[x]:
                    if y not in parent:
                        parent[y] = (x, index)
                        stack.append(y)
            path = []
            while b != a:
                previous, index = parent[b]
                path.append((previous, b, index))
                b = previous
            event["connected_at"] = self.edges[max(i for _, _, i in path)]["time"]
            for step, (x, y, index) in enumerate(reversed(path), 1):
                edge = self.edges[index]
                yield dict(
                    check=name,
                    step=step,
                    from_stock=x,
                    to_stock=y,
                    merge_time=edge["time"],
                    segment_id=edge["segment_id"],
                    length=edge["length"],
                    gap_clock=edge["gap_clock"],
                )

    def save(self, out):
        out.mkdir(parents=True, exist_ok=True)
        groups = [
            dict(
                group_id=i + 1,
                size=len(group),
                pairs=len(group) * (len(group) - 1) // 2,
                never_joint=sum(
                    not (a & b) for a, b in combinations((self.appeared[x] for x in group), 2)
                ),
                **{k + "_times": int(v[i]) for k, v in self.stats.items()},
            )
            for i, group in enumerate(self.groups)
        ]
        write_csv(
            out / "candidate_groups.csv",
            ["group_id", "stock_id"],
            (dict(group_id=i, stock_id=x) for i, group in enumerate(self.groups, 1) for x in group),
        )
        write_csv(out / "group_summary.csv", list(groups[0]), groups)
        write_csv(
            out / "by_time.csv", list(next(iter(self.history.values()))), self.history.values()
        )
        write_csv(
            out / "merges.csv",
            [
                "time",
                "segment_id",
                "length",
                "left",
                "right",
                "left_size",
                "right_size",
                "gap_clock",
                "bridge",
            ],
            self.edges,
        )
        write_csv(
            out / "evidence_path.csv",
            [
                "check",
                "step",
                "from_stock",
                "to_stock",
                "merge_time",
                "segment_id",
                "length",
                "gap_clock",
            ],
            self.evidence(),
        )
        write_csv(
            out / "first_examples.csv",
            [
                "check",
                "time",
                "group_id",
                "stock_a",
                "stock_b",
                "clock_a",
                "clock_b",
                "segment_a",
                "segment_b",
                "connected_at",
            ],
            self.examples.values(),
        )
        summary = dict(
            session=self.session,
            times=len(self.history),
            stocks=len(self.owner),
            segments=sum(r["segments"] for r in self.history.values()),
            linking_runs=sum(r["linking_runs"] for r in self.history.values()),
            groups=len(groups),
            singletons=sum(g["size"] == 1 for g in groups),
            largest=max(g["size"] for g in groups),
            bridges=sum(e["bridge"] for e in self.edges),
            pairs=sum(g["pairs"] for g in groups),
            never_joint=sum(g["never_joint"] for g in groups),
        )
        for name in CHECKS:
            summary[name + "_times"] = sum(r[name + "_groups"] > 0 for r in self.history.values())
            summary[name + "_groups"] = int(np.count_nonzero(self.stats[name]))
        return summary


def analyze(path, out, chunk_size, session, include_lengths):
    sessions = ("all", "continuous") if session == "both" else (session,)
    partitions = [Partition(s) for s in sessions]
    # The original CSV is read only once. Both passes use the same temporary spool.
    with SOURCE.snapshot_reader(path, chunk_size, sessions[0]) as read:
        for ns, pairs in read():
            clocks, stocks, descent, _ = SOURCE.prepare_runs(pairs)
            edges = np.r_[0, np.flatnonzero(descent) + 1, len(stocks)]
            lengths = np.diff(edges)
            keep = lengths > 1
            if include_lengths:
                keep &= np.isin(lengths, include_lengths)
            selected = np.flatnonzero(keep).tolist()
            for p in partitions:
                if SOURCE.TIME.keep_session(ns, p.session):
                    p.add(ns, stocks, clocks, edges[:-1], lengths, selected)
        partitions = [p for p in partitions if p.history]
        if not partitions:
            raise ValueError("No records in the selected session")
        for p in partitions:
            p.freeze()
        for ns, pairs in read():
            clocks, stocks, descent, _ = SOURCE.prepare_runs(pairs)
            segment = np.r_[1, np.cumsum(descent) + 1]
            for p in partitions:
                if ns in p.history:
                    p.replay(ns, stocks, clocks, segment)
    summaries = [p.save(out / p.session) for p in partitions]
    write_csv(out / "summary.csv", list(summaries[0]), summaries)
    lines = [f"Link using run lengths: {include_lengths or 'all'}"]
    for s in summaries:
        lines.extend(
            [
                f"{s['session']}  times={s['times']}  stocks={s['stocks']}  segments={s['segments']}",
                f"  groups={s['groups']}  singletons={s['singletons']}  largest={s['largest']}  bridges={s['bridges']}",
                f"  never_joint/pairs={s['never_joint']}/{s['pairs']}  order_conflict_groups={s['order_conflict_groups']}",
                f"  tested_times={s['tested_times']}  order_conflict_times={s['order_conflict_times']}  "
                f"multi_run_times={s['multi_run_times']}  tied_drop_times={s['tied_drop_times']}",
            ]
        )
    text = "\n".join(lines) + "\n"
    (out / "diagnosis.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"Saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("../data/2.csv"))
    parser.add_argument("--session", choices=("both", "all", "continuous"), default="both")
    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        help="Only link on these lengths. Replay always uses all runs.",
    )
    parser.add_argument("--chunk-size", type=int, default=50000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.chunk_size < 1 or (args.lengths and min(args.lengths) < 2):
        parser.error("Use a positive chunk size and run lengths of at least two")
    lengths = sorted(set(args.lengths or []))
    name = "all_lengths" if not lengths else "lengths_" + "_".join(map(str, lengths))
    out = args.out or Path("results/69_sze_same_run_groups") / args.csv.stem / name
    if not hasattr(SOURCE, "snapshot_reader"):
        parser.error("Update 62_continuous_run_counts.py with script 69 for full-session replay")
    try:
        analyze(args.csv, out, args.chunk_size, args.session, lengths)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
