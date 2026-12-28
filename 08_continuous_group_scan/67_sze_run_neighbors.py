"""Use raw SZE arrivals to find order constraints and recurring neighbors without group labels."""

import argparse
import csv
import importlib
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SOURCE = importlib.import_module("62_continuous_run_counts")
RUNS = (
    SOURCE
    if hasattr(SOURCE, "prepare_runs")
    else importlib.import_module("63_continuous_run_lengths")
)
PROFILE_LENGTHS = (12, 13, 24, 25, 26)


def decreasing_witness(clocks, stocks):
    """Longest strict stock-ID descent at strictly increasing clocks, allowing intervening IDs."""
    # Ascending IDs within each clock tie prevent a descent from using two tied records.
    order = np.lexsort((stocks, clocks))
    tails, ends = [], []
    parent = [-1] * len(stocks)
    for i, stock in enumerate(stocks[order].tolist()):
        k = bisect_left(tails, -stock)
        if k:
            parent[i] = ends[k - 1]
        if k == len(tails):
            tails.append(-stock)
            ends.append(i)
        else:
            tails[k], ends[k] = -stock, i
    chosen = []
    i = ends[-1]
    while i >= 0:
        chosen.append(order[i])
        i = parent[i]
    return chosen[::-1]


def collect_gaps(profile, starts, lengths, gaps, large):
    """Position 0 is just before the run, and L is after it. Never cross a time boundary."""
    for length in PROFILE_LENGTHS:
        rows = starts[lengths == length]
        if not len(rows):
            continue
        pos = rows[:, None] + np.arange(length + 1) - 1
        valid = (pos >= 0) & (pos < len(gaps))
        pos = pos.clip(0, len(gaps) - 1)
        totals = profile.setdefault(length, np.zeros((3, length + 1), dtype=np.int64))
        totals[0] += valid.sum(axis=0)
        totals[1] += (valid & (gaps[pos] > 0)).sum(axis=0)
        totals[2] += (valid & large[pos]).sum(axis=0)


def save_profiles(out, profiles):
    with (out / "clock_positions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["session", "run_length", "after_position", "n", "clock_change_rate", "large_gap_rate"]
        )
        fig, axes = plt.subplots(2, 1, figsize=(15, 6.4), constrained_layout=True)
        fig.suptitle("Large clock gaps by position in increasing stock-ID runs (%)", fontsize=14)
        for ax, (session, profile) in zip(axes, profiles.items()):
            table = np.full((len(PROFILE_LENGTHS), max(PROFILE_LENGTHS) + 1), np.nan)
            labels = []
            for row, length in enumerate(PROFILE_LENGTHS):
                count = profile[length][0, 1] if length in profile else 0
                labels.append(f"L={length}   n={count:,}")
                if not count:
                    continue
                counts = profile[length]
                for i, (n, changed, large) in enumerate(counts.T):
                    writer.writerow(
                        [session, length, i, n, changed / n if n else "", large / n if n else ""]
                    )
                    if n:
                        table[row, i] = large / n
            ax.imshow(table, cmap="YlGnBu", aspect="auto", vmin=0, vmax=1, interpolation="nearest")
            for i, j in zip(*np.where(np.isfinite(table))):
                rate = table[i, j]
                ax.text(
                    j,
                    i,
                    f"{100 * rate:.1f}",
                    fontsize=8,
                    ha="center",
                    va="center",
                    color="white" if rate > 0.53 else "#122634",
                )
            ax.set_title(session.upper(), loc="left", fontweight="bold")
            ax.set_yticks(range(len(labels)), labels)
            ax.set_xticks(range(table.shape[1]))
            ax.set_xlabel(
                "Position (0 = before run, L = after run)     /     Blank = no observations"
            )
            ax.tick_params(length=0, pad=5)
            for spine in ax.spines.values():
                spine.set_visible(False)
        fig.savefig(out / "clock_positions.png", dpi=160)
        plt.close(fig)


def gap_summary(profiles):
    """Pool counts for a compact text report. The CSV keeps AM and PM separate."""
    for length in PROFILE_LENGTHS:
        counts = [p[length] for p in profiles.values() if length in p]
        if not counts:
            continue
        n, _, large = np.sum(counts, axis=0)
        positions = sorted({0, 1, 6, 12, min(13, length), length})
        other = np.delete(np.arange(length + 1), positions)
        rates = [f"before={large[0]/n[0]:.1%}"] if n[0] else []
        rates.extend(f"after{i}={large[i]/n[i]:.1%}" for i in positions if i and n[i])
        if n[other].sum():
            rates.append(f"rest={large[other].sum()/n[other].sum():.1%}")
        yield f"Large gap L={length} n={n[1]}  " + "  ".join(rates)


def train_links(votes, support, share):
    # Votes come only from internal edges of rising runs of length 12 or 13.
    outgoing, incoming = Counter(), Counter()
    for (a, b), n in votes.items():
        outgoing[a] += n
        incoming[b] += n
    links = {}
    for (a, b), n in votes.items():
        if n >= support and n >= share * max(outgoing[a], incoming[b]):
            links[a] = (b, n, n / outgoing[a], n / incoming[b])
    return links


class Replay:
    """Freeze morning links before inspecting any afternoon arrivals."""

    def __init__(self, links):
        # Both shares exceed 1/2 and IDs increase, so paths cannot branch or form cycles.
        self.links = links
        heads = sorted(links.keys() - {x[0] for x in links.values()})
        stocks, chain = [], []
        for i, stock in enumerate(heads):
            while True:
                stocks.append(stock)
                chain.append(i)
                if stock not in links:
                    break
                stock = links[stock][0]
        self.stocks = np.asarray(stocks, dtype=np.int64)
        self.chain = np.asarray(chain, dtype=np.int64)
        self.left = np.flatnonzero(self.chain[1:] == self.chain[:-1])
        self.edges = np.zeros((5, len(links)), dtype=np.int64)
        self.tested = np.zeros(len(heads), dtype=np.int64)
        self.violated = np.zeros(len(heads), dtype=np.int64)

    def observe(self, clocks, stocks, large):
        if not len(self.stocks):
            return
        order = np.argsort(stocks)
        idx = np.searchsorted(stocks[order], self.stocks).clip(max=len(stocks) - 1)
        pos = order[idx]
        present = stocks[pos] == self.stocks
        # Test each path on all present members, including nonneighbors separated by missing IDs.
        chain, times = self.chain[present], clocks[pos[present]]
        same = chain[1:] == chain[:-1]
        self.tested[np.unique(chain[1:][same])] += 1
        self.violated[np.unique(chain[1:][same & (times[1:] < times[:-1])])] += 1
        # The edge denominator includes all joint PM observations, regardless of run length.
        edge = np.flatnonzero(present[self.left] & present[self.left + 1])
        left = self.left[edge]
        a, b = pos[left], pos[left + 1]
        adjacent = b == a + 1
        self.edges[0, edge] += 1
        self.edges[1, edge] += adjacent
        self.edges[2, edge] += clocks[a] == clocks[b]
        self.edges[3, edge] += clocks[a] > clocks[b]
        self.edges[4, edge[adjacent]] += large[a[adjacent]]

    def save(self, out):
        with (out / "neighbor_pairs.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "chain_id",
                    "left",
                    "right",
                    "am_hits",
                    "am_next_share",
                    "am_prev_share",
                    "pm_joint",
                    "pm_next",
                    "pm_tied",
                    "pm_reverse",
                    "pm_next_large_gap",
                    "pm_next_rate",
                ]
            )
            for i, values in zip(self.left, self.edges.T):
                a = self.stocks[i]
                joint, adjacent = values[:2]
                writer.writerow(
                    [
                        self.chain[i] + 1,
                        a,
                        *self.links[a],
                        *values,
                        adjacent / joint if joint else "",
                    ]
                )
        with (out / "candidate_chains.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["chain_id", "size", "stock_ids", "pm_tested_times", "pm_reversal_times"]
            )
            offset = 0
            for i, size in enumerate(np.bincount(self.chain)):
                ids = self.stocks[offset : offset + size]
                writer.writerow(
                    [i + 1, size, "|".join(map(str, ids)), self.tested[i], self.violated[i]]
                )
                offset += size


def analyze(path, out, chunk_size, support, share):
    profiles = {"am": {}, "pm": {}}
    votes, run_counts, times = Counter(), Counter(), Counter()
    stocks_seen = set()
    replay = None
    bounds = Counter()
    best, best_time = 0, ""
    with (out / "order_bound_by_time.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "min_increasing_chains", "decreasing_ids", "strict_clocks"])
        for ns, pairs in SOURCE.iter_snapshots(path, chunk_size):
            session = "am" if SOURCE.TIME.keep_session(ns, "am") else "pm"
            times[session] += 1
            clocks, stocks, descent, _ = RUNS.prepare_runs(pairs)
            stocks_seen.update(stocks.tolist())
            witness = decreasing_witness(clocks, stocks)
            bounds[len(witness)] += 1
            time = RUNS.format_time(ns)
            if len(witness) > best:
                best, best_time = len(witness), time
            writer.writerow(
                [
                    time,
                    len(witness),
                    "|".join(map(str, stocks[witness])),
                    "|".join(map(str, clocks[witness])),
                ]
            )
            boundaries = np.r_[0, np.flatnonzero(descent) + 1, len(stocks)]
            lengths = np.diff(boundaries)
            run_counts.update(lengths.tolist())
            gaps = np.diff(clocks)
            large = np.zeros(len(gaps), dtype=bool)
            if len(gaps):
                median, p90 = np.quantile(gaps, [0.5, 0.9])
                large = (gaps > median) & (gaps >= p90)
                collect_gaps(profiles[session], boundaries[:-1], lengths, gaps, large)
            if session == "am":
                mask = np.repeat((lengths == 12) | (lengths == 13), lengths)[:-1] & ~descent
                votes.update(zip(stocks[:-1][mask].tolist(), stocks[1:][mask].tolist()))
            else:
                if replay is None:
                    replay = Replay(train_links(votes, support, share))
                    votes.clear()
                replay.observe(clocks, stocks, large)
    if not best:
        raise ValueError("No continuous-trading records")
    if replay is None:
        replay = Replay(train_links(votes, support, share))
    replay.save(out)
    save_profiles(out, profiles)
    joint, adjacent, tied, reverse, _ = replay.edges.sum(axis=1)
    sizes = np.bincount(replay.chain)
    lines = [
        f"Times AM={times['am']} PM={times['pm']}  ID runs={sum(run_counts.values())}  "
        f"length12={run_counts[12]}  length13={run_counts[13]}",
        f"Lower bound if stock IDs must increase: {best}  times at bound={bounds[best]}  first={best_time}",
        f"AM hits>={support} both shares>={share:.1%}  links={len(replay.left)}  "
        f"stocks linked={len(replay.stocks)}/{len(stocks_seen)}  candidate paths={len(replay.tested)}",
        f"Path sizes: 12={sum(sizes == 12)}  13={sum(sizes == 13)}  longer={sum(sizes > 13)}  max={sizes.max(initial=0)}",
        f"PM adjacent/joint={adjacent}/{joint}  tied={tied}  strictly reversed={reverse}",
        f"PM paths with reversals/tested={np.count_nonzero(replay.violated)}/{np.count_nonzero(replay.tested)}",
    ]
    if not joint:
        lines.append("No joint PM evidence for the candidate links.")
    lines.extend(gap_summary(profiles))
    text = "\n".join(lines) + "\n"
    (out / "diagnosis.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"Saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("../data/2.csv"))
    parser.add_argument("--min-am", type=int, default=20)
    parser.add_argument("--min-share", type=float, default=0.8)
    parser.add_argument("--chunk-size", type=int, default=50000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.chunk_size < 1 or args.min_am < 1 or not 0.5 < args.min_share <= 1:
        parser.error("Use positive chunk-size and min-am, with 0.5 < min-share <= 1")
    if not args.csv.is_file():
        parser.error(f"Input file not found: {args.csv}")
    out = args.out or Path("results/67_sze_run_neighbors") / args.csv.stem
    try:
        out.mkdir(parents=True, exist_ok=True)
        analyze(args.csv, out, args.chunk_size, args.min_am, args.min_share)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
