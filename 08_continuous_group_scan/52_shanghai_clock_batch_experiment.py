"""Plot and group Shanghai arrivals directly by within-time ``clock`` gaps.

This experiment keeps the native event-time values from ``../data/3.csv``.
Within each native time value, adjacent rows are cut into arrival batches when
their ``clock`` gap exceeds a threshold.  The existing union-find consistency
scan is reused to turn repeated same-batch observations into stock groups.

Outputs include plots because the main question is whether a useful gap scale
is visible.  The raw per-round batches are reported separately from the fixed
stock groups accepted by the consistency scan.
"""

import argparse
import importlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CLOCK = importlib.import_module("49_shanghai_time_clock_group_diagnostics")
UNION = importlib.import_module("08_union_find_threshold_scan")

DEFAULT_THRESHOLDS_US = [1000, 500, 200, 100, 50, 25, 10, 5, 2, 1, 0]
DEFAULT_PLOT_THRESHOLDS_US = [500, 200, 100, 50, 25, 10]


def build_rounds(data):
    stock_ids = sorted(data["stock_id"].astype(int).unique().tolist())
    stock_to_index = {stock_id: index for index, stock_id in enumerate(stock_ids)}
    rounds = []
    for time_ns, frame in data.groupby("event_time_ns", sort=True, observed=True):
        frame = frame.sort_values("clock", kind="stable")
        stocks = [stock_to_index[int(stock)] for stock in frame["stock_id"]]
        clocks = frame["clock"].to_numpy(dtype=np.int64)
        rounds.append((CLOCK.format_time_ns(time_ns), stocks, np.diff(clocks)))
    return rounds, stock_ids


def batch_rows(rounds, stock_ids, threshold_us, clock_units_per_second):
    rows = []
    membership_rows = []
    threshold_units = threshold_us * clock_units_per_second / 1_000_000
    for round_index, (time, stocks, gaps) in enumerate(rounds):
        edges = UNION.batch_edges(gaps, threshold_units, len(stocks))
        # Reconstruct the row clock from the first clock and adjacent gaps for
        # plotting/output. The first row's absolute clock is added by caller.
        for batch_id, (start, end) in enumerate(zip(edges, edges[1:]), start=1):
            batch_stocks = [stock_ids[index] for index in stocks[start:end]]
            rows.append(
                {
                    "threshold_us": threshold_us,
                    "round_index": round_index,
                    "time": time,
                    "batch_id": batch_id,
                    "batch_size": end - start,
                    "first_stock_id": batch_stocks[0],
                    "last_stock_id": batch_stocks[-1],
                    "batch_stock_ids": ",".join(map(str, batch_stocks)),
                }
            )
            for rank, stock_id in enumerate(batch_stocks, start=1):
                membership_rows.append(
                    {
                        "threshold_us": threshold_us,
                        "round_index": round_index,
                        "time": time,
                        "batch_id": batch_id,
                        "rank_in_batch": rank,
                        "stock_id": stock_id,
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(membership_rows)


def batch_statistics(rounds, stock_ids, threshold_us, clock_units_per_second):
    batch_summary, _ = batch_rows(
        rounds, stock_ids, threshold_us, clock_units_per_second
    )
    if batch_summary.empty:
        return {
            "threshold_us": threshold_us,
            "round_count": len(rounds),
            "batch_count": 0,
            "median_batches_per_round": np.nan,
            "median_batch_size": np.nan,
            "p90_batch_size": np.nan,
            "non_singleton_batch_count": 0,
            "stocks_in_non_singleton_batches": 0,
            "largest_batch_size": 0,
        }
    per_round = batch_summary.groupby("round_index").size()
    sizes = batch_summary["batch_size"]
    return {
        "threshold_us": threshold_us,
        "round_count": len(rounds),
        "batch_count": len(batch_summary),
        "median_batches_per_round": per_round.median(),
        "median_batch_size": sizes.median(),
        "p90_batch_size": sizes.quantile(0.90),
        "non_singleton_batch_count": int(sizes.gt(1).sum()),
        "stocks_in_non_singleton_batches": int(sizes[sizes.gt(1)].sum()),
        "largest_batch_size": int(sizes.max()),
    }


def plot_gap_distribution(data, thresholds, out):
    gaps = data["clock_gap_seconds"].dropna()
    figure, axes = plt.subplots(1, 2, figsize=(15, 5))
    positive = gaps[gaps > 0]
    if not positive.empty:
        axes[0].hist(np.log10(positive), bins=100, color="#4c78a8")
        axes[0].set_xlabel("log10(clock gap in seconds)")
        axes[0].set_ylabel("adjacent row transitions")
    axes[0].set_title("Shanghai clock-gap distribution")
    if not positive.empty:
        sorted_values = np.sort(positive.to_numpy())
        cdf = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
        axes[1].plot(sorted_values, cdf, color="#59a14f")
        axes[1].set_xscale("log")
        axes[1].set_xlabel("clock gap in seconds")
        axes[1].set_ylabel("empirical CDF")
    for threshold in thresholds:
        axes[1].axvline(threshold / 1_000_000, color="#e15759", alpha=0.25)
    axes[1].set_title("Gap CDF with tested thresholds")
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(out / "clock_gap_distribution.png", dpi=180)
    plt.close(figure)


def plot_threshold_scan(summary, out):
    frame = summary.sort_values("threshold_us")
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))
    x = frame["threshold_us"].replace(0, np.nan)
    axes[0, 0].plot(x, frame["batch_count"], ".-")
    axes[0, 0].set_title("Raw clock batches")
    axes[0, 0].set_ylabel("batch count")
    axes[0, 1].plot(x, frame["median_batch_size"], ".-", label="median")
    axes[0, 1].plot(x, frame["p90_batch_size"], ".-", label="p90")
    axes[0, 1].set_title("Batch size by threshold")
    axes[0, 1].set_ylabel("stocks per batch")
    axes[0, 1].legend()
    axes[1, 0].plot(x, frame["largest_batch_size"], ".-")
    axes[1, 0].set_title("Largest raw batch")
    axes[1, 0].set_ylabel("stocks")
    axes[1, 1].plot(x, frame["median_batches_per_round"], ".-")
    axes[1, 1].set_title("Median batches per native time")
    axes[1, 1].set_ylabel("batches")
    for axis in axes.flat:
        axis.set_xscale("symlog", linthresh=1)
        axis.set_xlabel("threshold in microseconds")
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(out / "clock_threshold_scan.png", dpi=180)
    plt.close(figure)


def plot_batch_timeline(batch_summary, threshold_us, out):
    frame = batch_summary.loc[batch_summary["threshold_us"].eq(threshold_us)].copy()
    if frame.empty:
        return
    figure, axes = plt.subplots(1, 2, figsize=(15, 5))
    scatter = axes[0].scatter(
        frame["round_index"],
        frame["batch_id"],
        c=frame["batch_size"],
        s=10,
        cmap="viridis",
    )
    axes[0].set_title(f"Clock batches by native time, threshold={threshold_us} µs")
    axes[0].set_xlabel("native time rank")
    axes[0].set_ylabel("batch number within native time")
    figure.colorbar(scatter, ax=axes[0], label="batch size")

    sizes = frame["batch_size"]
    axes[1].hist(sizes, bins=min(60, max(1, sizes.nunique())), color="#f28e2b")
    axes[1].set_title(f"Batch-size distribution, threshold={threshold_us} µs")
    axes[1].set_xlabel("stocks per batch")
    axes[1].set_ylabel("batch count")
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(out / f"clock_batches_{threshold_us}us.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/3.csv"))
    parser.add_argument("--session", choices=("all", "continuous", "am", "pm"), default="continuous")
    parser.add_argument("--clock-units-per-second", type=float, default=1_000_000.0)
    parser.add_argument("--thresholds-us", type=int, nargs="+", default=DEFAULT_THRESHOLDS_US)
    parser.add_argument("--plot-thresholds-us", type=int, nargs="+", default=DEFAULT_PLOT_THRESHOLDS_US)
    parser.add_argument("--out", type=Path, default=Path("results_shanghai_clock_batches"))
    args = parser.parse_args()
    if min(args.thresholds_us) < 0 or min(args.plot_thresholds_us) < 0:
        parser.error("clock thresholds must be nonnegative")
    thresholds = sorted(set(args.thresholds_us), reverse=True)
    plot_thresholds = sorted(set(args.plot_thresholds_us) & set(thresholds))

    try:
        data = CLOCK.read_data(args.csv, args.session, args.clock_units_per_second)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    rounds, stock_ids = build_rounds(data)
    out = args.out / args.csv.stem / "52_shanghai_clock_batch_experiment" / args.session
    out.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    batch_summaries = []
    batch_memberships = []
    union_summaries = []
    union_conflicts = []
    union_memberships = []
    for threshold in thresholds:
        summary_rows.append(
            batch_statistics(rounds, stock_ids, threshold, args.clock_units_per_second)
        )
        batch_summary, membership = batch_rows(
            rounds, stock_ids, threshold, args.clock_units_per_second
        )
        batch_summaries.append(batch_summary)
        if threshold in plot_thresholds:
            plot_batch_timeline(batch_summary, threshold, out)
        batch_memberships.append(membership)

        threshold_units = threshold * args.clock_units_per_second / 1_000_000
        union_summary, conflict, memberships = UNION.scan_threshold(
            rounds, stock_ids, threshold_units
        )
        union_summary["threshold_us"] = threshold
        union_summaries.append(union_summary)
        if conflict:
            conflict["threshold_us"] = threshold
            union_conflicts.append(conflict)
        union_memberships.extend(memberships)

    summary = pd.DataFrame(summary_rows)
    union_summary = pd.DataFrame(union_summaries)
    summary.to_csv(out / "clock_batch_threshold_summary.csv", index=False)
    union_summary.to_csv(out / "clock_union_find_threshold_summary.csv", index=False)
    pd.concat(batch_summaries, ignore_index=True).to_csv(
        out / "clock_batch_summary.csv", index=False
    )
    pd.concat(batch_memberships, ignore_index=True).to_csv(
        out / "clock_batch_memberships.csv", index=False
    )
    pd.DataFrame(union_conflicts).to_csv(out / "clock_union_find_conflicts.csv", index=False)
    pd.DataFrame(
        union_memberships,
        columns=["threshold_us", "group_id", "stock_id", "group_size"],
    ).to_csv(out / "clock_union_find_stock_groups.csv", index=False)
    pd.DataFrame(
        {
            "clock": data["clock"],
            "clock_gap": data["clock_gap"],
            "clock_gap_seconds": data["clock_gap_seconds"],
            "native_time": data["native_time"],
            "stock_id": data["stock_id"],
        }
    ).to_csv(out / "clock_gap_events.csv", index=False)
    plot_gap_distribution(data, thresholds, out)
    plot_threshold_scan(summary, out)

    run_summary = {
        "csv": str(args.csv),
        "session": args.session,
        "row_count": len(data),
        "native_time_count": len(rounds),
        "unique_stock_count": len(stock_ids),
        "clock_units_per_second": args.clock_units_per_second,
        "threshold_count": len(thresholds),
        "plot_thresholds_us": ",".join(map(str, plot_thresholds)),
        "clock_gap_median_seconds": data["clock_gap_seconds"].dropna().median(),
    }
    pd.DataFrame([run_summary]).to_csv(out / "run_summary.csv", index=False)
    print(
        f"Rows: {len(data):,} | native times: {len(rounds):,} | stocks: {len(stock_ids):,}"
    )
    print(summary.to_string(index=False))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
