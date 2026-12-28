"""Validate numeric stock-id bucket sizes in SZE2 arrival streams.

For every native time value, rows are ordered by clock and assigned to numeric
stock-id buckets. The script compares candidate widths such as 700 and 1000.
It measures whether each bucket appears as one contiguous block, whether the
bucket sequence repeats or interleaves, and whether clock gaps at candidate
bucket boundaries are larger than gaps inside a bucket.

Bucket boundaries use the same convention as the earlier 1000-width analysis:
with origin 0, width 700 means [0,700), [700,1400), [1400,2100), and so on.
"""

import argparse
import csv
import importlib
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CLOCK = importlib.import_module("54_sze2_clock_gap_offsets")


def add_csv_rows(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def numeric_bucket(stock_id, bucket_size, origin):
    return ((int(stock_id) - origin) // bucket_size) * bucket_size + origin


def reservoir_extend(sample, seen_count, values, limit, rng):
    """Add values to a fixed-size sample and return the updated seen count."""
    for value in values:
        if not np.isfinite(value):
            continue
        seen_count += 1
        if len(sample) < limit:
            sample.append(float(value))
        else:
            replacement = int(rng.integers(seen_count))
            if replacement < limit:
                sample[replacement] = float(value)
    return seen_count


def analyze_frame(
    frame,
    bucket_size,
    origin,
    native_time,
    event_time_ns,
    unit,
    bucket_values=None,
):
    if bucket_values is None:
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        clocks = frame["clock"].to_numpy(dtype=np.int64)
        buckets = np.array(
            [numeric_bucket(stock, bucket_size, origin) for stock in stocks],
            dtype=np.int64,
        )
    else:
        provided_buckets = np.asarray(bucket_values, dtype=np.int64)
        if len(provided_buckets) != len(frame):
            raise ValueError("bucket_values must have one value per frame row")
        frame = frame.copy()
        frame["_provided_bucket"] = provided_buckets
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        clocks = frame["clock"].to_numpy(dtype=np.int64)
        buckets = frame["_provided_bucket"].to_numpy(dtype=np.int64)
    gaps = np.diff(clocks)
    changed = buckets[1:] != buckets[:-1]
    boundary_indices = np.flatnonzero(changed)
    interior_indices = np.flatnonzero(~changed)

    run_starts = np.r_[0, boundary_indices + 1]
    run_ends = np.r_[boundary_indices + 1, len(frame)]
    run_buckets = buckets[run_starts]
    sequence = ">".join(str(int(value)) for value in run_buckets)
    unique_buckets = list(dict.fromkeys(int(value) for value in run_buckets))
    full_block = len(run_buckets) == len(unique_buckets)
    bucket_rows = []
    for bucket in sorted(set(int(value) for value in buckets)):
        positions = np.flatnonzero(buckets == bucket)
        run_count = int(np.count_nonzero(run_buckets == bucket))
        bucket_clock = clocks[positions]
        bucket_stocks = stocks[positions]
        descents = int(np.count_nonzero(bucket_stocks[1:] <= bucket_stocks[:-1]))
        bucket_rows.append(
            {
                "bucket_size": bucket_size,
                "native_time": native_time,
                "event_time_ns": event_time_ns,
                "bucket_start": bucket,
                "bucket_end": bucket + bucket_size,
                "record_count": len(positions),
                "first_arrival_rank": int(positions.min() + 1),
                "last_arrival_rank": int(positions.max() + 1),
                "first_clock": int(bucket_clock.min()),
                "last_clock": int(bucket_clock.max()),
                "clock_span": int(bucket_clock.max() - bucket_clock.min()),
                "run_count": run_count,
                "single_contiguous_run": run_count == 1,
                "stock_id_min_observed": int(bucket_stocks.min()),
                "stock_id_max_observed": int(bucket_stocks.max()),
                "stock_id_order_descents": descents,
                "stock_ids_strictly_increasing": bool(
                    np.all(bucket_stocks[1:] > bucket_stocks[:-1])
                )
                if len(bucket_stocks) > 1
                else True,
            }
        )

    boundary_rows = []
    for index in boundary_indices:
        boundary_rows.append(
            {
                "bucket_size": bucket_size,
                "native_time": native_time,
                "event_time_ns": event_time_ns,
                "from_bucket": int(buckets[index]),
                "to_bucket": int(buckets[index + 1]),
                "from_stock_id": int(stocks[index]),
                "to_stock_id": int(stocks[index + 1]),
                "from_rank": int(index + 1),
                "to_rank": int(index + 2),
                "from_clock": int(clocks[index]),
                "to_clock": int(clocks[index + 1]),
                "clock_gap": int(gaps[index]),
                "clock_gap_seconds": float(gaps[index] / unit),
            }
        )

    time_row = {
        "bucket_size": bucket_size,
        "native_time": native_time,
        "event_time_ns": event_time_ns,
        "record_count": len(frame),
        "observed_bucket_count": len(unique_buckets),
        "run_count": len(run_buckets),
        "sequence": sequence,
        "full_block_order": full_block,
        "interleaved_bucket_count": len(run_buckets) - len(unique_buckets),
        "boundary_count": len(boundary_indices),
        "boundary_gap_median": (
            float(np.median(gaps[boundary_indices])) if len(boundary_indices) else np.nan
        ),
        "interior_gap_median": (
            float(np.median(gaps[interior_indices])) if len(interior_indices) else np.nan
        ),
        "boundary_gap_seconds_median": (
            float(np.median(gaps[boundary_indices]) / unit)
            if len(boundary_indices)
            else np.nan
        ),
        "interior_gap_seconds_median": (
            float(np.median(gaps[interior_indices]) / unit)
            if len(interior_indices)
            else np.nan
        ),
    }
    return time_row, bucket_rows, boundary_rows, gaps[boundary_indices], gaps[interior_indices]


def summarize_candidate(
    bucket_size,
    time_rows,
    bucket_rows,
    boundary_rows,
    boundary_sample,
    interior_sample,
    boundary_count,
    interior_count,
):
    times = pd.DataFrame(time_rows)
    buckets = pd.DataFrame(bucket_rows)
    boundaries = pd.DataFrame(boundary_rows)
    boundary_values = np.asarray(boundary_sample, dtype=float)
    interior_values = np.asarray(interior_sample, dtype=float)
    if boundary_values.size:
        boundary_median = float(np.median(boundary_values))
        boundary_p90 = float(np.quantile(boundary_values, 0.90))
    else:
        boundary_median = boundary_p90 = np.nan
    if interior_values.size:
        interior_median = float(np.median(interior_values))
        interior_p90 = float(np.quantile(interior_values, 0.90))
    else:
        interior_median = interior_p90 = np.nan

    sequence_counts = Counter(times["sequence"]) if not times.empty else Counter()
    sequence_rows = [
        {
            "bucket_size": bucket_size,
            "sequence": sequence,
            "time_count": count,
            "time_fraction": count / len(times) if len(times) else np.nan,
        }
        for sequence, count in sequence_counts.most_common()
    ]
    summary = {
        "bucket_size": bucket_size,
        "time_count": len(times),
        "total_record_count": int(times["record_count"].sum()) if not times.empty else 0,
        "bucket_time_count": len(buckets),
        "observed_bucket_count_median": (
            float(times["observed_bucket_count"].median()) if not times.empty else np.nan
        ),
        "mean_runs_per_time": (
            float(times["run_count"].mean()) if not times.empty else np.nan
        ),
        "median_runs_per_time": (
            float(times["run_count"].median()) if not times.empty else np.nan
        ),
        "full_block_order_rate": (
            float(times["full_block_order"].mean()) if not times.empty else np.nan
        ),
        "interleaved_time_rate": (
            float((~times["full_block_order"]).mean()) if not times.empty else np.nan
        ),
        "bucket_time_single_run_rate": (
            float(buckets["single_contiguous_run"].mean())
            if not buckets.empty
            else np.nan
        ),
        "mean_bucket_run_count": (
            float(buckets["run_count"].mean()) if not buckets.empty else np.nan
        ),
        "boundary_count": boundary_count,
        "interior_gap_count": interior_count,
        "boundary_gap_median_clock_units": boundary_median,
        "boundary_gap_p90_clock_units": boundary_p90,
        "interior_gap_median_clock_units": interior_median,
        "interior_gap_p90_clock_units": interior_p90,
        "boundary_to_interior_median_ratio": (
            boundary_median / interior_median
            if np.isfinite(boundary_median)
            and np.isfinite(interior_median)
            and interior_median > 0
            else np.nan
        ),
        "boundary_gap_p90_to_interior_p90_ratio": (
            boundary_p90 / interior_p90
            if np.isfinite(boundary_p90)
            and np.isfinite(interior_p90)
            and interior_p90 > 0
            else np.nan
        ),
        "distinct_boundary_transitions": (
            len(
                set(
                    zip(
                        boundaries["from_bucket"],
                        boundaries["to_bucket"],
                    )
                )
            )
            if not boundaries.empty
            else 0
        ),
    }
    return summary, sequence_rows


def plot_comparison(summary, out, clock_units_per_second):
    frame = pd.DataFrame(summary)
    if frame.empty:
        return
    labels = frame["bucket_size"].astype(str).tolist()
    x = np.arange(len(frame))
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    axes[0].bar(
        x - 0.15,
        frame["full_block_order_rate"],
        width=0.3,
        label="full block order rate",
        color="#4472C4",
    )
    axes[0].bar(
        x + 0.15,
        frame["bucket_time_single_run_rate"],
        width=0.3,
        label="bucket single-run rate",
        color="#70AD47",
    )
    axes[0].set_ylim(0, 1.05)
    axes[0].set(
        title="Contiguity by candidate bucket size",
        ylabel="rate",
        xticks=x,
        xticklabels=labels,
    )
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    boundary_seconds = (
        frame["boundary_gap_median_clock_units"] / clock_units_per_second
    )
    interior_seconds = (
        frame["interior_gap_median_clock_units"] / clock_units_per_second
    )
    axes[1].bar(
        x - 0.15,
        boundary_seconds,
        width=0.3,
        label="boundary median gap",
        color="#E15759",
    )
    axes[1].bar(
        x + 0.15,
        interior_seconds,
        width=0.3,
        label="interior median gap",
        color="#F28E2B",
    )
    axes[1].set(
        title="Clock gaps at bucket boundaries and inside buckets",
        ylabel="seconds",
        xticks=x,
        xticklabels=labels,
    )
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    figure.savefig(out / "sze_bucket_size_comparison.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/2.csv"))
    parser.add_argument(
        "--bucket-sizes",
        type=int,
        nargs="+",
        default=[700, 1000],
        help="Candidate numeric stock-id bucket widths, default 700 1000",
    )
    parser.add_argument("--bucket-origin", type=int, default=0)
    parser.add_argument(
        "--session", choices=("continuous", "am", "pm", "all"), default="continuous"
    )
    parser.add_argument("--clock-units-per-second", type=float, default=1_000_000)
    parser.add_argument("--chunk-size", type=int, default=250_000)
    parser.add_argument(
        "--out", type=Path, default=Path("results_sze_bucket_size_validation")
    )
    args = parser.parse_args()
    if any(size <= 0 for size in args.bucket_sizes):
        parser.error("bucket sizes must be positive")
    if args.chunk_size <= 0:
        parser.error("chunk-size must be positive")
    if args.clock_units_per_second <= 0:
        parser.error("clock-units-per-second must be positive")
    args.bucket_sizes = list(dict.fromkeys(args.bucket_sizes))
    args.out.mkdir(parents=True, exist_ok=True)

    time_rows_by_size = defaultdict(list)
    bucket_rows_by_size = defaultdict(list)
    boundary_rows_by_size = defaultdict(list)
    boundary_samples = {size: [] for size in args.bucket_sizes}
    interior_samples = {size: [] for size in args.bucket_sizes}
    boundary_seen = Counter()
    interior_seen = Counter()
    boundary_rng = {
        size: np.random.default_rng(size) for size in args.bucket_sizes
    }
    interior_rng = {
        size: np.random.default_rng(size + 100_000) for size in args.bucket_sizes
    }
    sequence_rows_by_size = defaultdict(list)
    snapshot_count = 0

    for event_time_ns, frame in CLOCK.iter_round_frames(
        args.csv, args.session, args.chunk_size
    ):
        snapshot_count += 1
        native_time = CLOCK.CLOCK.format_time_ns(event_time_ns)
        for bucket_size in args.bucket_sizes:
            (
                time_row,
                bucket_rows,
                boundary_rows,
                boundary_gaps,
                interior_gaps,
            ) = analyze_frame(
                frame,
                bucket_size,
                args.bucket_origin,
                native_time,
                event_time_ns,
                args.clock_units_per_second,
            )
            time_rows_by_size[bucket_size].append(time_row)
            bucket_rows_by_size[bucket_size].extend(bucket_rows)
            boundary_rows_by_size[bucket_size].extend(boundary_rows)
            boundary_seen[bucket_size] = reservoir_extend(
                boundary_samples[bucket_size],
                boundary_seen[bucket_size],
                boundary_gaps,
                100_000,
                boundary_rng[bucket_size],
            )
            interior_seen[bucket_size] = reservoir_extend(
                interior_samples[bucket_size],
                interior_seen[bucket_size],
                interior_gaps,
                100_000,
                interior_rng[bucket_size],
            )

    if snapshot_count == 0:
        raise ValueError(f"No rows found for session {args.session}")

    summaries = []
    for bucket_size in args.bucket_sizes:
        summary, sequence_rows = summarize_candidate(
            bucket_size,
            time_rows_by_size[bucket_size],
            bucket_rows_by_size[bucket_size],
            boundary_rows_by_size[bucket_size],
            boundary_samples[bucket_size],
            interior_samples[bucket_size],
            boundary_seen[bucket_size],
            interior_seen[bucket_size],
        )
        summary["boundary_gap_median_seconds"] = (
            summary["boundary_gap_median_clock_units"]
            / args.clock_units_per_second
        )
        summary["boundary_gap_p90_seconds"] = (
            summary["boundary_gap_p90_clock_units"]
            / args.clock_units_per_second
        )
        summary["interior_gap_median_seconds"] = (
            summary["interior_gap_median_clock_units"]
            / args.clock_units_per_second
        )
        summary["interior_gap_p90_seconds"] = (
            summary["interior_gap_p90_clock_units"]
            / args.clock_units_per_second
        )
        summaries.append(summary)
        sequence_rows_by_size[bucket_size] = sequence_rows

    comparison = pd.DataFrame(summaries).sort_values("bucket_size")
    comparison.to_csv(args.out / "bucket_size_comparison.csv", index=False)
    all_time_rows = pd.concat(
        [pd.DataFrame(time_rows_by_size[size]) for size in args.bucket_sizes],
        ignore_index=True,
    )
    all_bucket_rows = pd.concat(
        [pd.DataFrame(bucket_rows_by_size[size]) for size in args.bucket_sizes],
        ignore_index=True,
    )
    all_boundary_rows = pd.concat(
        [pd.DataFrame(boundary_rows_by_size[size]) for size in args.bucket_sizes],
        ignore_index=True,
    )
    all_time_rows.to_csv(args.out / "bucket_time_summary.csv", index=False)
    all_bucket_rows.to_csv(args.out / "bucket_membership_summary.csv", index=False)
    all_boundary_rows.to_csv(args.out / "bucket_boundary_events.csv", index=False)
    pd.DataFrame(
        [
            row
            for size in args.bucket_sizes
            for row in sequence_rows_by_size[size]
        ]
    ).to_csv(args.out / "bucket_sequence_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "input": str(args.csv),
                "session": args.session,
                "bucket_sizes": ",".join(map(str, args.bucket_sizes)),
                "bucket_origin": args.bucket_origin,
                "clock_units_per_second": args.clock_units_per_second,
                "snapshot_count": snapshot_count,
            }
        ]
    ).to_csv(args.out / "run_summary.csv", index=False)
    plot_comparison(comparison.to_dict("records"), args.out, args.clock_units_per_second)

    print(comparison.to_string(index=False))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
