"""Group SZE2 by clock gaps and export per-time arrival offsets.

The default input is ``../data/2.csv``.  Within every native ``time`` value,
rows are ordered by ``clock``.  The script exports the offset of every stock
from that time's first arrival, scans clock-gap thresholds, and reuses the
union-find consistency scan to produce fixed stock groups.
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


def build_round_frames(data, clock_units_per_second):
    frames = []
    for time_ns, frame in data.groupby("event_time_ns", sort=True, observed=True):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        first_clock = int(frame["clock"].iloc[0])
        frame["native_time"] = CLOCK.format_time_ns(time_ns)
        frame["event_time_ns"] = int(time_ns)
        frame["snapshot_index"] = len(frames)
        frame["arrival_rank"] = np.arange(1, len(frame) + 1, dtype=np.int64)
        frame["clock_offset"] = frame["clock"] - first_clock
        frame["clock_offset_us"] = (
            frame["clock_offset"] / clock_units_per_second * 1_000_000.0
        )
        frame["clock_gap"] = frame["clock"].diff()
        frame["clock_gap_us"] = (
            frame["clock_gap"] / clock_units_per_second * 1_000_000.0
        )
        frames.append(frame)
    return frames


def build_round_tuples(frames):
    stock_ids = sorted(
        int(stock_id)
        for stock_id in pd.concat([frame["stock_id"] for frame in frames]).unique()
    )
    stock_to_index = {stock_id: index for index, stock_id in enumerate(stock_ids)}
    rounds = []
    for frame in frames:
        stocks = [stock_to_index[int(stock)] for stock in frame["stock_id"]]
        clocks = frame["clock"].to_numpy(dtype=np.int64)
        rounds.append((str(frame["native_time"].iloc[0]), stocks, np.diff(clocks)))
    return rounds, stock_ids


def write_time_offsets(frames, clock_units_per_second, out):
    columns = [
        "snapshot_index",
        "native_time",
        "event_time_ns",
        "arrival_rank",
        "stock_id",
        "clock",
        "clock_offset",
        "clock_offset_us",
        "clock_gap",
        "clock_gap_us",
    ]
    offsets = pd.concat(frames, ignore_index=True)[columns]
    offsets.to_csv(out / "time_stock_clock_offsets.csv", index=False)

    rows = []
    for frame in frames:
        gaps = frame["clock_gap_us"].dropna()
        rows.append(
            {
                "snapshot_index": int(frame["snapshot_index"].iloc[0]),
                "native_time": str(frame["native_time"].iloc[0]),
                "event_time_ns": int(frame["event_time_ns"].iloc[0]),
                "record_count": len(frame),
                "first_clock": int(frame["clock"].iloc[0]),
                "last_clock": int(frame["clock"].iloc[-1]),
                "clock_span": int(frame["clock"].iloc[-1] - frame["clock"].iloc[0]),
                "clock_span_us": (
                    (frame["clock"].iloc[-1] - frame["clock"].iloc[0])
                    / clock_units_per_second
                    * 1_000_000
                ),
                "median_adjacent_gap_us": gaps.median(),
                "p90_adjacent_gap_us": gaps.quantile(0.90),
                "max_adjacent_gap_us": gaps.max(),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "time_clock_gap_summary.csv", index=False)
    return offsets, summary


def write_batches(frames, thresholds_us, clock_units_per_second, out):
    rows = []
    membership_rows = []
    for threshold_us in thresholds_us:
        threshold_units = threshold_us * clock_units_per_second / 1_000_000.0
        for frame in frames:
            stocks = frame["stock_id"].astype(int).tolist()
            gaps = frame["clock"].diff().fillna(0).to_numpy(dtype=np.int64)[1:]
            edges = UNION.batch_edges(gaps, threshold_units, len(stocks))
            for batch_id, (start, end) in enumerate(zip(edges, edges[1:]), start=1):
                batch = frame.iloc[start:end]
                rows.append(
                    {
                        "threshold_us": threshold_us,
                        "snapshot_index": int(frame["snapshot_index"].iloc[0]),
                        "native_time": str(frame["native_time"].iloc[0]),
                        "batch_id": batch_id,
                        "batch_size": len(batch),
                        "first_stock_id": int(batch["stock_id"].iloc[0]),
                        "last_stock_id": int(batch["stock_id"].iloc[-1]),
                        "first_offset_us": float(batch["clock_offset_us"].iloc[0]),
                        "last_offset_us": float(batch["clock_offset_us"].iloc[-1]),
                    }
                )
                for rank, record in enumerate(batch.itertuples(index=False), start=1):
                    membership_rows.append(
                        {
                            "threshold_us": threshold_us,
                            "snapshot_index": int(frame["snapshot_index"].iloc[0]),
                            "native_time": str(frame["native_time"].iloc[0]),
                            "batch_id": batch_id,
                            "rank_in_batch": rank,
                            "stock_id": int(record.stock_id),
                            "clock": int(record.clock),
                            "clock_offset_us": float(record.clock_offset_us),
                        }
                    )
    pd.DataFrame(rows).to_csv(out / "clock_gap_batch_summary.csv", index=False)
    pd.DataFrame(membership_rows).to_csv(out / "clock_gap_batch_memberships.csv", index=False)


def plot_outputs(offsets, time_summary, thresholds, batch_summary, out):
    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    positive_offsets = offsets.loc[offsets["clock_offset_us"] > 0, "clock_offset_us"]
    if not positive_offsets.empty:
        axes[0, 0].hist(np.log10(positive_offsets), bins=100, color="#4c78a8")
        axes[0, 0].set_xlabel("log10(offset from first arrival, microseconds)")
    axes[0, 0].set_title("Per-stock offset from native-time first arrival")
    axes[0, 0].set_ylabel("records")

    rank_summary = (
        offsets.groupby("arrival_rank", sort=True)["clock_offset_us"]
        .agg(median="median", p90=lambda values: values.quantile(0.90), max="max")
        .reset_index()
    )
    axes[0, 1].plot(rank_summary["arrival_rank"], rank_summary["median"], label="median")
    axes[0, 1].plot(rank_summary["arrival_rank"], rank_summary["p90"], label="p90")
    axes[0, 1].set_title("Offset by arrival rank")
    axes[0, 1].set_xlabel("arrival rank within time")
    axes[0, 1].set_ylabel("offset in microseconds")
    axes[0, 1].legend()

    sample = time_summary.head(300)
    axes[1, 0].plot(sample["snapshot_index"], sample["clock_span_us"], ".", alpha=0.5)
    axes[1, 0].set_title("Native-time arrival span")
    axes[1, 0].set_xlabel("native time rank")
    axes[1, 0].set_ylabel("microseconds")

    threshold_summary = (
        batch_summary.groupby("threshold_us", sort=True)
        .agg(
            batch_count=("batch_id", "size"),
            median_batch_size=("batch_size", "median"),
            p90_batch_size=("batch_size", lambda values: values.quantile(0.90)),
        )
        .reset_index()
    )
    axes[1, 1].plot(threshold_summary["threshold_us"], threshold_summary["median_batch_size"], ".-", label="median batch size")
    axes[1, 1].plot(threshold_summary["threshold_us"], threshold_summary["p90_batch_size"], ".-", label="p90 batch size")
    axes[1, 1].set_xscale("symlog", linthresh=1)
    axes[1, 1].set_title("Clock-gap batch size")
    axes[1, 1].set_xlabel("threshold in microseconds")
    axes[1, 1].set_ylabel("stocks per batch")
    axes[1, 1].legend()
    for axis in axes.flat:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(out / "sze2_clock_gap_offsets.png", dpi=180)
    plt.close(figure)


def print_offsets(offsets, max_times):
    selected = offsets["native_time"].drop_duplicates().head(max_times).tolist()
    for native_time in selected:
        frame = offsets.loc[offsets["native_time"].eq(native_time)]
        entries = ", ".join(
            f"{int(row.stock_id)}:{row.clock_offset_us:g}us"
            for row in frame.itertuples(index=False)
        )
        print(f"{native_time} | {entries}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current_csv", nargs="?", type=Path, default=Path("../data/2.csv"))
    parser.add_argument("--session", choices=("all", "continuous", "am", "pm"), default="continuous")
    parser.add_argument("--clock-units-per-second", type=float, default=1_000_000.0)
    parser.add_argument("--thresholds-us", type=int, nargs="+", default=DEFAULT_THRESHOLDS_US)
    parser.add_argument("--print-offsets", action="store_true")
    parser.add_argument("--max-print-times", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("results_sze2_clock_gap_offsets"))
    args = parser.parse_args()
    if min(args.thresholds_us) < 0 or args.max_print_times <= 0:
        parser.error("thresholds must be nonnegative and max-print-times must be positive")
    thresholds = sorted(set(args.thresholds_us), reverse=True)

    try:
        data = CLOCK.read_data(args.current_csv, args.session, args.clock_units_per_second)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    frames = build_round_frames(data, args.clock_units_per_second)
    rounds, stock_ids = build_round_tuples(frames)
    out = args.out / args.current_csv.stem / "54_sze2_clock_gap_offsets" / args.session
    out.mkdir(parents=True, exist_ok=True)
    offsets, time_summary = write_time_offsets(
        frames, args.clock_units_per_second, out
    )
    write_batches(frames, thresholds, args.clock_units_per_second, out)

    union_summaries = []
    conflicts = []
    memberships = []
    for threshold in thresholds:
        threshold_units = threshold * args.clock_units_per_second / 1_000_000.0
        summary, conflict, group_rows = UNION.scan_threshold(
            rounds, stock_ids, threshold_units
        )
        summary["threshold_us"] = threshold
        union_summaries.append(summary)
        memberships.extend(group_rows)
        if conflict:
            conflict["threshold_us"] = threshold
            conflicts.append(conflict)
    pd.DataFrame(union_summaries).to_csv(out / "clock_gap_union_find_summary.csv", index=False)
    pd.DataFrame(conflicts).to_csv(out / "clock_gap_union_find_conflicts.csv", index=False)
    pd.DataFrame(
        memberships,
        columns=["threshold_us", "group_id", "stock_id", "group_size"],
    ).to_csv(out / "clock_gap_union_find_stock_groups.csv", index=False)
    batch_summary = pd.read_csv(out / "clock_gap_batch_summary.csv")
    plot_outputs(offsets, time_summary, thresholds, batch_summary, out)

    if args.print_offsets:
        print_offsets(offsets, args.max_print_times)
    pd.DataFrame(
        [
            {
                "current_csv": str(args.current_csv),
                "session": args.session,
                "row_count": len(data),
                "native_time_count": len(frames),
                "unique_stock_count": len(stock_ids),
                "clock_units_per_second": args.clock_units_per_second,
                "thresholds_us": ",".join(map(str, thresholds)),
                "median_time_clock_span_us": time_summary["clock_span_us"].median(),
                "p90_time_clock_span_us": time_summary["clock_span_us"].quantile(0.90),
            }
        ]
    ).to_csv(out / "run_summary.csv", index=False)
    print(
        f"Rows: {len(data):,} | native times: {len(frames):,} | stocks: {len(stock_ids):,}"
    )
    print(f"Median clock span per time: {time_summary['clock_span_us'].median():g} us")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
