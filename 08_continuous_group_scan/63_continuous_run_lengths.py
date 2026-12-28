"""Measure the stock count of every continuous-trading run from script 62."""

import argparse
import csv
import importlib
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


RUNS = importlib.import_module("62_continuous_run_counts")
SEGMENT_COLUMNS = (
    "time",
    "segment_id",
    "segment_length",
    "first_stock_id",
    "last_stock_id",
    "start_rank",
    "end_rank",
    "first_clock",
    "last_clock",
)


def _legacy_format_time(ns):
    time = RUNS.TIME.format_time_ns(ns)
    if ns % 1_000_000:
        time += f"{ns % 1_000_000:06d}".rstrip("0")
    return time


def _legacy_prepare_runs(pairs):
    ordered = pairs[np.argsort(pairs[:, 0], kind="stable")]
    _, first = np.unique(ordered[:, 1], return_index=True)
    clocks, stocks = ordered[np.sort(first)].T
    descent = stocks[1:] < stocks[:-1]
    is_300 = (stocks >= 300_000) & (stocks < 301_000)
    switch = is_300[1:] != is_300[:-1]
    return clocks, stocks, descent, descent | switch


# The first release of 62 inlined both operations. Support updating 63 alone.
format_time = getattr(RUNS, "format_time", _legacy_format_time)
prepare_runs = getattr(RUNS, "prepare_runs", _legacy_prepare_runs)


def write_segments(writer, time, stocks, clocks, breaks):
    """Write runs in arrival order. Ranks are one-based and inclusive."""
    edges = np.r_[0, np.flatnonzero(breaks) + 1, len(stocks)]
    lengths = np.diff(edges).tolist()
    for i, (start, stop) in enumerate(zip(edges[:-1], edges[1:]), start=1):
        writer.writerow(
            (
                time,
                i,
                stop - start,
                stocks[start],
                stocks[stop - 1],
                start + 1,
                stop,
                clocks[start],
                clocks[stop - 1],
            )
        )
    return lengths


def analyze_file(path, label, out, chunk_size):
    frequencies = {"id_only": Counter(), "split300": Counter()}
    with (
        (out / f"{label}_segments.csv").open("w", newline="", encoding="utf-8") as raw,
        (out / f"{label}_segments_split300.csv").open(
            "w", newline="", encoding="utf-8"
        ) as split,
        (out / f"{label}_by_time.csv").open("w", newline="", encoding="utf-8") as times,
    ):
        primary, alternate, summary = map(csv.writer, (raw, split, times))
        primary.writerow(SEGMENT_COLUMNS)
        alternate.writerow(SEGMENT_COLUMNS)
        summary.writerow(
            (
                "time",
                "stock_count",
                "segment_count",
                "segment_lengths",
                "segment_count_split300",
                "segment_lengths_split300",
            )
        )
        for ns, pairs in RUNS.iter_snapshots(path, chunk_size):
            time = format_time(ns)
            clocks, stocks, descent, split300 = prepare_runs(pairs)
            lengths = write_segments(primary, time, stocks, clocks, descent)
            split_lengths = write_segments(alternate, time, stocks, clocks, split300)
            frequencies["id_only"].update(lengths)
            frequencies["split300"].update(split_lengths)
            summary.writerow(
                (
                    time,
                    len(stocks),
                    len(lengths),
                    "|".join(map(str, lengths)),
                    len(split_lengths),
                    "|".join(map(str, split_lengths)),
                )
            )
    if not frequencies["id_only"]:
        raise ValueError(f"{path}: no continuous-trading records")
    return frequencies


def report_distributions(results, out):
    fig, axes = plt.subplots(
        2, 1, figsize=(11, 6), sharex=True, constrained_layout=True
    )
    with (out / "length_distribution.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "source",
                "mode",
                "segment_length",
                "segment_count",
                "segment_fraction",
                "at_least_fraction",
            )
        )
        for ax, mode, title in (
            (axes[0], "id_only", "Stock ID descents"),
            (axes[1], "split300", "Stock ID descents and 300xxx switches"),
        ):
            for (path, frequencies), color in zip(results, ("#176a86", "#c45625")):
                counts = frequencies[mode]
                total = sum(counts.values())
                remaining = total
                x, y = [1], [1.0]
                for length, count in sorted(counts.items()):
                    writer.writerow(
                        (
                            path.name,
                            mode,
                            length,
                            count,
                            count / total,
                            remaining / total,
                        )
                    )
                    remaining -= count
                    x.append(length + 1)
                    y.append(remaining / total)
                ax.step(x, y, where="post", label=path.name, color=color)
                print(
                    f"{path.name}  {mode}  segments={total:,}  "
                    f"min={min(counts)}  max={max(counts)}"
                )
            ax.set_title(title, loc="left")
            ax.set_ylabel("Runs at least this long")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(-0.02, 1.02)
            ax.grid(axis="y", alpha=0.25)
            ax.legend()
    axes[-1].set_xlim(left=1)
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[-1].set_xlabel("Run length (stocks)")
    fig.savefig(out / "length_distribution.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv01", type=Path, nargs="?", default=Path("../data/01.csv"))
    parser.add_argument("csv02", type=Path, nargs="?", default=Path("../data/02.csv"))
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument(
        "--out", type=Path, default=Path("results/63_continuous_run_lengths")
    )
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    paths = (args.csv01, args.csv02)
    for path in paths:
        if not path.is_file():
            parser.error(f"Input file not found: {path}")

    try:
        args.out.mkdir(parents=True, exist_ok=True)
        results = [
            (path, analyze_file(path, label, args.out, args.chunk_size))
            for label, path in zip(("01", "02"), paths)
        ]
        report_distributions(results, args.out)
        print(f"Saved to {args.out}")
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
