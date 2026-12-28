"""Replay script 67's morning neighbors in the afternoon and inspect intervening stocks."""

import argparse
import csv
import importlib
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


BASE = importlib.import_module("67_sze_run_neighbors")
REPLAY = ("pm_joint", "pm_next", "pm_tied", "pm_reverse")
BANDS = ((12, 13), (24, 26), (36, 39))


def load_pairs(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = ("left", "right", *REPLAY)
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError(f"Expected script 67 neighbor_pairs.csv, got {path}")
        rows = np.array([[int(r[k]) for k in fields] for r in reader], dtype=np.int64)
    if not len(rows):
        raise ValueError("No candidate pairs in script 67 output")
    pairs = rows[:, :2]
    if np.any(pairs[:, 0] >= pairs[:, 1]) or len(np.unique(pairs, axis=0)) != len(pairs):
        raise ValueError("Expected distinct increasing pairs")
    return pairs, rows[:, 2:]


def percentage(n, d):
    return f"{n / d:.2%}" if d else "n/a"


def band_count(hist, lo, hi, field="n"):
    return sum(counts[field] for k, counts in hist.items() if lo <= k <= hi)


class Interruptions:
    def __init__(self, pairs):
        self.pairs = pairs
        self.replay = np.zeros((len(pairs), len(REPLAY)), dtype=np.int64)
        self.direct = np.zeros(len(pairs), dtype=np.int64)
        self.separated = np.zeros(len(pairs), dtype=np.int64)
        self.in_bands = np.zeros(len(pairs), dtype=np.int64)
        self.direct_large = 0
        self.hist = defaultdict(Counter)

    def observe(self, clocks, stocks, descent):
        order = np.argsort(stocks)
        pos = order[np.searchsorted(stocks[order], self.pairs).clip(max=len(order) - 1)]
        joint = np.flatnonzero((stocks[pos] == self.pairs).all(axis=1))
        if not len(joint):
            return
        left, right = pos[joint].T
        forward = clocks[left] < clocks[right]
        adjacent = right == left + 1
        self.replay[joint] += np.column_stack(
            (
                np.ones(len(joint), dtype=bool),
                adjacent,
                clocks[left] == clocks[right],
                clocks[left] > clocks[right],
            )
        )
        gaps = np.diff(clocks)
        median, p90 = np.quantile(gaps, [0.5, 0.9])
        large = (gaps > median) & (gaps >= p90)
        direct = forward & adjacent
        self.direct[joint[direct]] += 1
        self.direct_large += int(large[left[direct]].sum())

        mask = forward & ~adjacent
        if not mask.any():
            return
        a, b, edges = left[mask], right[mask], joint[mask]
        k = b - a - 1
        self.separated[edges] += 1
        self.in_bands[edges] += np.logical_or.reduce([(k >= lo) & (k <= hi) for lo, hi in BANDS])
        # If both endpoint clocks are unique, permuting any ties cannot change k.
        unique = np.r_[True, gaps > 0] & np.r_[gaps > 0, True]
        starts = np.r_[0, np.flatnonzero(descent) + 1]
        lengths = np.diff(np.r_[starts, len(stocks)])
        run = np.r_[0, np.cumsum(descent)]
        target = (lengths == 12) | (lengths == 13)
        flags = {
            "unique_clocks": unique[a] & unique[b],
            "same_run": run[a] == run[b],
            "a_ends_run": descent[a],
            "b_starts_run": descent[b - 1],
            "both_id_cuts": descent[a] & descent[b - 1],
            "both_12_or_13": descent[a] & descent[b - 1] & target[run[a]] & target[run[b]],
            "large_after_a": large[a],
            "large_before_b": large[b - 1],
            "large_both": large[a] & large[b - 1],
        }
        # Inserted stock 1 has index a+1. Its following gap has the same index.
        for offset in (12, 13):
            internal = k > offset
            flag = np.zeros(len(k), dtype=bool)
            flag[internal] = large[a[internal] + offset]
            flags[f"large_after_inserted_{offset}"] = flag
        values, index, counts = np.unique(k, return_inverse=True, return_counts=True)
        for v, count in zip(values, counts):
            self.hist[int(v)]["n"] += int(count)
        for name, flag in flags.items():
            for v, count in zip(values, np.bincount(index[flag], minlength=len(values))):
                self.hist[int(v)][name] += int(count)

    def save(self, out):
        with (out / "by_pair.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["left", "right", *REPLAY, "direct_strict", "separated_strict", "in_bands"]
            )
            writer.writerows(
                np.column_stack(
                    (self.pairs, self.replay, self.direct, self.separated, self.in_bands)
                )
            )
        total = sum(self.hist.values(), Counter())
        with (out / "by_inserted_count.csv").open("w", encoding="utf-8", newline="") as f:
            fields = [
                "k",
                "share",
                "n",
                "unique_clocks",
                "same_run",
                "a_ends_run",
                "b_starts_run",
                "both_id_cuts",
                "both_12_or_13",
                "large_after_a",
                "large_before_b",
                "large_both",
                "large_after_inserted_12",
                "large_after_inserted_13",
            ]
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            for k, counts in sorted(self.hist.items()):
                row = dict(counts, k=k, share=counts["n"] / total["n"])
                for offset in (12, 13):
                    if k <= offset:
                        row[f"large_after_inserted_{offset}"] = ""
                writer.writerow(row)

        joint, adjacent, tied, reverse = self.replay.sum(axis=0)
        mixed = np.count_nonzero((self.direct > 0) & (self.separated > 0))
        n = total["n"]
        lines = [
            f"67 matched: joint={joint} next={adjacent} tied={tied} reverse={reverse}",
            f"Strict separated={n}  pairs both direct and separated={mixed}/{len(self.pairs)}",
        ]
        if n:
            lines.append(
                f"Pairs with interruptions={np.count_nonzero(self.separated)}  "
                f"top 10 pairs' share={percentage(np.sort(self.separated)[-10:].sum(), n)}"
            )
            for field in ("n", "unique_clocks"):
                parts = [
                    f"{lo}-{hi}={percentage(band_count(self.hist,lo,hi,field),total[field])}"
                    for lo, hi in BANDS
                ]
                lines.append(f"k ({field}={total[field]}): " + "  ".join(parts))
            top = sorted(self.hist, key=lambda k: (-self.hist[k]["n"], k))[:8]
            lines.append("Top k (counts): " + "  ".join(f"{k}({self.hist[k]['n']})" for k in top))
            lines.append(
                f"Large gap direct={percentage(self.direct_large,self.direct.sum())}  "
                f"after A={percentage(total['large_after_a'],n)}  "
                f"before B={percentage(total['large_before_b'],n)}  "
                f"both={percentage(total['large_both'],n)}"
            )
            lines.append(
                f"Both ID cuts={percentage(total['both_id_cuts'],n)}  "
                f"both length 12/13={percentage(total['both_12_or_13'],n)}  "
                f"same run={percentage(total['same_run'],n)}"
            )
            for k in (24, 25, 26):
                if k in self.hist:
                    c = self.hist[k]
                    lines.append(
                        f"k={k} n={c['n']}  after12={percentage(c['large_after_inserted_12'],c['n'])}  "
                        f"after13={percentage(c['large_after_inserted_13'],c['n'])}"
                    )
        else:
            lines.append("No strictly ordered interruptions to test.")
        plot_counts(out, self.hist, n)
        text = "\n".join(lines) + "\n"
        (out / "diagnosis.txt").write_text(text, encoding="utf-8")
        print(text, end="")


def plot_counts(out, hist, n):
    fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
    ks = np.arange(1, 61)
    rates = [hist.get(k, {}).get("n", 0) / n if n else 0 for k in ks]
    ax.bar(ks, rates, color="#205381", width=0.82)
    for lo, hi in BANDS:
        ax.axvspan(lo - 0.5, hi + 0.5, color="#ffcb65", alpha=0.4, zorder=0)
        if n:
            ax.text(
                (lo + hi) / 2,
                0.96,
                f"{lo}–{hi}\n{percentage(band_count(hist, lo, hi), n)}",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                color="#604308",
                fontsize=9,
            )
    if not n:
        ax.text(0.5, 0.5, "No strictly ordered interruptions", transform=ax.transAxes, ha="center")
    ax.set_ylim(0, max(max(rates) * 1.25, 0.01))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xticks([1, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60])
    ax.set_xticks(ks, minor=True)
    ax.set(xlim=(0, 61), xlabel="Stocks between A and B (k)", ylabel="Share of interruptions")
    overflow = sum(c["n"] for k, c in hist.items() if k > 60)
    ax.set_title(
        f"Afternoon interruptions     n={n:,}     k > 60 outside plot: {overflow:,}", loc="left"
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(out / "inserted_counts.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("../data/2.csv"))
    parser.add_argument("--pairs", type=Path, help="neighbor_pairs.csv from script 67")
    parser.add_argument("--chunk-size", type=int, default=50000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    path = args.pairs or Path("results/67_sze_run_neighbors") / args.csv.stem / "neighbor_pairs.csv"
    out = args.out or Path("results/68_sze_neighbor_interruptions") / args.csv.stem
    try:
        pairs, expected = load_pairs(path)
        check = Interruptions(pairs)
        for ns, records in BASE.SOURCE.iter_snapshots(args.csv, args.chunk_size):
            if BASE.SOURCE.TIME.keep_session(ns, "pm"):
                clocks, stocks, descent, _ = BASE.RUNS.prepare_runs(records)
                check.observe(clocks, stocks, descent)
        mismatches = np.count_nonzero(np.any(check.replay != expected, axis=1))
        if mismatches:
            raise ValueError(
                f"PM counts differ for {mismatches} pairs. Check the input day and --pairs."
            )
        out.mkdir(parents=True, exist_ok=True)
        check.save(out)
        print(f"Saved to {out}")
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
