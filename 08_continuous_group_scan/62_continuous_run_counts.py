"""Compare ascending stock-ID run counts at every continuous-trading time."""

import argparse
import importlib
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


TIME = importlib.import_module("49_shanghai_time_clock_group_diagnostics")


@contextmanager
def snapshot_reader(path, chunk_size, session="continuous"):
    """Spool once and provide a repeatable reader for chronological replay."""
    types = {"time": "string", "clock": "int64", "stock_id": "int64"}
    blocks = defaultdict(list)
    # Only (clock, stock_id) pairs are spooled, one file at a time.
    with (
        tempfile.TemporaryFile() as spool,
        pd.read_csv(
            path, usecols=list(types), dtype=types, chunksize=chunk_size
        ) as reader,
    ):
        for chunk in reader:
            if chunk.isna().any().any():
                raise ValueError(f"{path}: missing time, clock or stock_id")
            times = {text: TIME.parse_time_ns(text) for text in chunk["time"].unique()}
            for ns, frame in chunk.groupby(chunk["time"].map(times), sort=False):
                if not TIME.keep_session(ns, session):
                    continue
                pairs = frame[["clock", "stock_id"]].to_numpy(dtype=np.int64)
                blocks[ns].append((spool.tell(), pairs.nbytes))
                spool.write(pairs.tobytes())

        def read():
            for ns in sorted(blocks):
                parts = []
                for offset, length in blocks[ns]:
                    spool.seek(offset)
                    parts.append(spool.read(length))
                yield ns, np.frombuffer(b"".join(parts), dtype=np.int64).reshape(-1, 2)

        yield read


def iter_snapshots(path, chunk_size):
    """Keep file order within a time even if it recurs in nonadjacent chunks."""
    with snapshot_reader(path, chunk_size) as read:
        yield from read()


def prepare_runs(pairs):
    """Return first arrivals and the break masks for the two segmentation rules."""
    # Match scripts 15 and 16. A clock tie retains the CSV row order.
    ordered = pairs[np.argsort(pairs[:, 0], kind="stable")]
    _, first = np.unique(ordered[:, 1], return_index=True)
    clocks, stocks = ordered[np.sort(first)].T
    descent = stocks[1:] < stocks[:-1]
    is_300 = (stocks >= 300_000) & (stocks < 301_000)
    switch = is_300[1:] != is_300[:-1]
    return clocks, stocks, descent, descent | switch


def count_runs(pairs):
    clocks, stocks, descent, split300 = prepare_runs(pairs)
    return {
        "segment_count": 1 + np.count_nonzero(descent),
        "segment_count_split300": 1 + np.count_nonzero(split300),
        "stock_count": len(stocks),
        "duplicate_rows": len(pairs) - len(stocks),
        "tied_clock_descents": np.count_nonzero(descent & (clocks[1:] == clocks[:-1])),
    }


def format_time(ns):
    time = TIME.format_time_ns(ns)
    if ns % 1_000_000:
        time += f"{ns % 1_000_000:06d}".rstrip("0")
    return time


def read_counts(path, chunk_size):
    rows = {}
    for ns, pairs in iter_snapshots(path, chunk_size):
        rows[format_time(ns)] = count_runs(pairs)
    if not rows:
        raise ValueError(f"{path}: no continuous-trading records")
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("time")


def compare(left, right):
    counts = (
        pd.concat(
            [
                left["segment_count"].rename("segment_count_01"),
                right["segment_count"].rename("segment_count_02"),
            ],
            axis=1,
            join="outer",
        )
        .sort_index()
        .astype("Int64")
    )
    counts["delta_02_minus_01"] = (
        counts["segment_count_02"] - counts["segment_count_01"]
    )
    return counts


def plot_counts(counts, paths, target):
    fig, axes = plt.subplots(
        2, 1, figsize=(13, 6), sharex=True, sharey=True, constrained_layout=True
    )
    x = np.arange(len(counts))
    peak = max(counts["segment_count_01"].max(), counts["segment_count_02"].max())
    axes[0].set_ylim(0, peak + max(1, peak * 0.05))
    for ax, column, path, color in zip(
        axes, ("segment_count_01", "segment_count_02"), paths, ("#176a86", "#c45625")
    ):
        values = counts[column].to_numpy(dtype=float, na_value=np.nan)
        ax.scatter(x, values, s=8, color=color, alpha=0.75)
        ax.set_title(path.name, loc="left")
        ax.set_title(
            f"Median {np.nanmedian(values):g}   ·   Max {np.nanmax(values):g}",
            loc="right",
            fontsize=10,
        )
        ax.set_ylabel("Increasing runs")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.25)
    ticks = np.unique(np.linspace(0, len(counts) - 1, 7, dtype=int))
    axes[-1].set_xticks(ticks, counts.index[ticks])
    axes[-1].set_xlabel("Native time in chronological order")
    fig.savefig(target, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv01", type=Path, nargs="?", default=Path("../data/01.csv"))
    parser.add_argument("csv02", type=Path, nargs="?", default=Path("../data/02.csv"))
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument(
        "--out", type=Path, default=Path("results/62_continuous_run_counts")
    )
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    paths = (args.csv01, args.csv02)
    for path in paths:
        if not path.is_file():
            parser.error(f"Input file not found: {path}")

    try:
        left, right = (read_counts(path, args.chunk_size) for path in paths)
        counts = compare(left, right)
        args.out.mkdir(parents=True, exist_ok=True)
        for label, path, table in zip(("01", "02"), paths, (left, right)):
            table.to_csv(args.out / f"{label}_by_time.csv")
            runs = table["segment_count"]
            print(
                f"{label} {path}  times={len(runs)}  min={runs.min()}  "
                f"median={runs.median():g}  mean={runs.mean():.2f}  max={runs.max()}"
            )
        counts.to_csv(args.out / "comparison_by_time.csv")
        plot_counts(counts, paths, args.out / "segment_counts.png")
        print(
            f"Shared times={counts['delta_02_minus_01'].count()}  Saved to {args.out}"
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
