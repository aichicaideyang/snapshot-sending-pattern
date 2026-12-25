"""Group SZE2 by clock gaps and export per-time arrival offsets.

The default input is ``../data/2.csv``.  Within every native ``time`` value,
rows are ordered by ``clock``.  The script exports the offset of every stock
from that time's first arrival, scans clock-gap thresholds, and reuses the
union-find consistency scan to produce fixed stock groups.
"""

import argparse
import importlib
from array import array
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CLOCK = importlib.import_module("49_shanghai_time_clock_group_diagnostics")
UNION = importlib.import_module("08_union_find_threshold_scan")

DEFAULT_THRESHOLDS_US = [1000, 500, 200, 100, 50, 25, 10, 5, 2, 1, 0]


def iter_round_frames(path, session, chunk_size):
    """Yield one native-time frame at a time without loading the CSV fully."""

    header = pd.read_csv(path, nrows=0)
    required = ["clock", "time", "stock_id"]
    missing = [column for column in required if column not in header.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    reader = pd.read_csv(
        path,
        usecols=required,
        dtype={"clock": "int64", "time": "string", "stock_id": "int64"},
        chunksize=chunk_size,
    )
    pending = None
    previous_time_ns = None
    for chunk in reader:
        if chunk[required].isna().any().any():
            raise ValueError("clock, time, and stock_id must not contain missing values")
        chunk["event_time_ns"] = chunk["time"].map(CLOCK.parse_time_ns).astype("int64")
        chunk = chunk.loc[
            chunk["event_time_ns"].map(
                lambda value: CLOCK.keep_session(value, session)
            )
        ].copy()
        if chunk.empty:
            continue
        chunk = chunk.sort_values(["event_time_ns", "clock"], kind="stable")
        if previous_time_ns is not None and chunk["event_time_ns"].iloc[0] < previous_time_ns:
            raise ValueError(
                "Input time values must be nondecreasing for streaming mode"
            )
        previous_time_ns = int(chunk["event_time_ns"].iloc[-1])
        combined = chunk if pending is None else pd.concat([pending, chunk], ignore_index=True)
        last_time_ns = int(combined["event_time_ns"].iloc[-1])
        complete = combined.loc[combined["event_time_ns"].ne(last_time_ns)]
        pending = combined.loc[combined["event_time_ns"].eq(last_time_ns)].copy()
        for time_ns, frame in complete.groupby("event_time_ns", sort=True, observed=True):
            frame = frame.sort_values("clock", kind="stable")
            frame = frame.drop_duplicates(["event_time_ns", "stock_id"], keep="first")
            yield int(time_ns), frame.reset_index(drop=True)
    if pending is not None and not pending.empty:
        pending = pending.sort_values("clock", kind="stable")
        pending = pending.drop_duplicates(["event_time_ns", "stock_id"], keep="first")
        yield int(pending["event_time_ns"].iloc[0]), pending.reset_index(drop=True)


def run_streaming_analysis(
    path,
    session,
    clock_units_per_second,
    thresholds_us,
    print_offsets_enabled,
    max_print_times,
    chunk_size,
    out,
):
    """Run the analysis while keeping only one time frame in memory."""

    out.mkdir(parents=True, exist_ok=True)
    offset_path = out / "time_stock_clock_offsets.csv"
    detail_thresholds = set(thresholds_us[:4])
    detail_paths = {
        threshold: out / f"clock_gap_batch_memberships_{threshold}us.csv"
        for threshold in detail_thresholds
    }
    for file_path in [offset_path, *detail_paths.values()]:
        if file_path.exists():
            file_path.unlink()

    offset_columns = [
        "snapshot_index", "native_time", "event_time_ns", "arrival_rank",
        "stock_id", "clock", "clock_offset", "clock_offset_us", "clock_gap",
        "clock_gap_us",
    ]
    time_rows = []
    rounds = []
    stock_ids_seen = set()
    plot_offset_samples = []
    plot_rank_samples = []
    batch_summary_path = out / "clock_gap_batch_summary.csv"
    if batch_summary_path.exists():
        batch_summary_path.unlink()
    batch_summary_header_written = False
    batch_counts = {threshold: 0 for threshold in thresholds_us}
    batch_size_samples = {threshold: [] for threshold in thresholds_us}
    batch_sample_limit = 20_000
    batch_sample_rng = np.random.default_rng(0)
    printed_times = 0
    raw_row_count = 0

    for snapshot_index, (time_ns, frame) in enumerate(
        iter_round_frames(path, session, chunk_size)
    ):
        native_time = CLOCK.format_time_ns(time_ns)
        clocks = frame["clock"].to_numpy(dtype=np.int64)
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        first_clock = int(clocks[0])
        offsets = clocks - first_clock
        offsets_us = offsets / clock_units_per_second * 1_000_000.0
        gaps = np.diff(clocks)
        gaps_us = gaps / clock_units_per_second * 1_000_000.0
        frame["native_time"] = native_time
        frame["snapshot_index"] = snapshot_index
        frame["arrival_rank"] = np.arange(1, len(frame) + 1, dtype=np.int64)
        frame["clock_offset"] = offsets
        frame["clock_offset_us"] = offsets_us
        frame["clock_gap"] = frame["clock"].diff()
        frame["clock_gap_us"] = frame["clock_gap"] / clock_units_per_second * 1_000_000.0
        frame["event_time_ns"] = time_ns
        frame[offset_columns].to_csv(
            offset_path,
            mode="a",
            header=not offset_path.exists(),
            index=False,
        )
        raw_row_count += len(frame)
        stock_ids_seen.update(stocks.tolist())
        rounds.append(
            (native_time, array("q", (int(stock) for stock in stocks)), gaps)
        )

        if len(plot_offset_samples) < 250_000:
            take = min(len(offsets_us), 250_000 - len(plot_offset_samples))
            plot_offset_samples.extend(offsets_us[:take].tolist())
            plot_rank_samples.extend(np.arange(1, len(offsets_us) + 1)[:take].tolist())

        gap_series = pd.Series(gaps_us)
        time_rows.append(
            {
                "snapshot_index": snapshot_index,
                "native_time": native_time,
                "event_time_ns": time_ns,
                "record_count": len(frame),
                "first_clock": first_clock,
                "last_clock": int(clocks[-1]),
                "clock_span": int(clocks[-1] - first_clock),
                "clock_span_us": float(offsets_us[-1]),
                "median_adjacent_gap_us": gap_series.median(),
                "p90_adjacent_gap_us": gap_series.quantile(0.90),
                "max_adjacent_gap_us": gap_series.max(),
            }
        )
        if print_offsets_enabled and printed_times < max_print_times:
            entries = ", ".join(
                f"{int(stock)}:{offset:g}us"
                for stock, offset in zip(stocks, offsets_us)
            )
            print(f"{native_time} | {entries}")
            printed_times += 1

        batch_frame_rows = []
        for threshold_us in thresholds_us:
            threshold_units = threshold_us * clock_units_per_second / 1_000_000.0
            edges = UNION.batch_edges(gaps, threshold_units, len(stocks))
            for batch_id, (start, end) in enumerate(zip(edges, edges[1:]), start=1):
                batch_size = end - start
                batch_frame_rows.append(
                    {
                        "threshold_us": threshold_us,
                        "snapshot_index": snapshot_index,
                        "native_time": native_time,
                        "batch_id": batch_id,
                        "batch_size": batch_size,
                        "first_stock_id": int(stocks[start]),
                        "last_stock_id": int(stocks[end - 1]),
                        "first_offset_us": float(offsets_us[start]),
                        "last_offset_us": float(offsets_us[end - 1]),
                    }
                )
                batch_counts[threshold_us] += 1
                sample = batch_size_samples[threshold_us]
                if len(sample) < batch_sample_limit:
                    sample.append(batch_size)
                else:
                    replacement = int(
                        batch_sample_rng.integers(batch_counts[threshold_us])
                    )
                    if replacement < batch_sample_limit:
                        sample[replacement] = batch_size
                if threshold_us in detail_thresholds:
                    detail = pd.DataFrame(
                        {
                            "threshold_us": threshold_us,
                            "snapshot_index": snapshot_index,
                            "native_time": native_time,
                            "batch_id": batch_id,
                            "rank_in_batch": np.arange(1, end - start + 1),
                            "stock_id": stocks[start:end],
                            "clock": clocks[start:end],
                            "clock_offset_us": offsets_us[start:end],
                        }
                    )
                    detail.to_csv(
                        detail_paths[threshold_us],
                        mode="a",
                        header=not detail_paths[threshold_us].exists(),
                        index=False,
                    )
        pd.DataFrame(batch_frame_rows).to_csv(
            batch_summary_path,
            mode="a",
            header=not batch_summary_header_written,
            index=False,
        )
        batch_summary_header_written = True

    if not rounds:
        raise ValueError(f"No rows found for session {session}")
    stock_ids = sorted(stock_ids_seen)
    stock_to_index = {stock_id: index for index, stock_id in enumerate(stock_ids)}
    compact_rounds = [
        (
            time,
            array("I", (stock_to_index[stock] for stock in stocks)),
            gaps,
        )
        for time, stocks, gaps in rounds
    ]
    union_summaries = []
    conflicts = []
    memberships = []
    for threshold_us in thresholds_us:
        threshold_units = threshold_us * clock_units_per_second / 1_000_000.0
        summary, conflict, group_rows = UNION.scan_threshold(
            compact_rounds, stock_ids, threshold_units
        )
        summary["threshold_us"] = threshold_us
        union_summaries.append(summary)
        memberships.extend(group_rows)
        if conflict:
            conflict["threshold_us"] = threshold_us
            conflicts.append(conflict)

    offsets = pd.DataFrame(
        {
            "arrival_rank": plot_rank_samples,
            "clock_offset_us": plot_offset_samples,
        }
    )
    time_summary = pd.DataFrame(time_rows)
    time_summary.to_csv(out / "time_clock_gap_summary.csv", index=False)
    pd.DataFrame(union_summaries).to_csv(out / "clock_gap_union_find_summary.csv", index=False)
    pd.DataFrame(conflicts).to_csv(out / "clock_gap_union_find_conflicts.csv", index=False)
    pd.DataFrame(
        memberships,
        columns=["threshold_us", "group_id", "stock_id", "group_size"],
    ).to_csv(out / "clock_gap_union_find_stock_groups.csv", index=False)
    batch_plot_summary = pd.DataFrame(
        [
            {
                "threshold_us": threshold,
                "batch_count": batch_counts[threshold],
                "median_batch_size": (
                    float(np.median(batch_size_samples[threshold]))
                    if batch_size_samples[threshold]
                    else np.nan
                ),
                "p90_batch_size": (
                    float(np.quantile(batch_size_samples[threshold], 0.90))
                    if batch_size_samples[threshold]
                    else np.nan
                ),
            }
            for threshold in thresholds_us
        ]
    )
    round_count = len(rounds)
    stock_count = len(stock_ids)
    del rounds, compact_rounds
    plot_outputs(offsets, time_summary, thresholds_us, batch_plot_summary, out)
    return raw_row_count, round_count, stock_count, time_summary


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

    threshold_summary = batch_summary.sort_values("threshold_us")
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
    parser.add_argument("--chunk-size", type=int, default=250_000)
    parser.add_argument("--out", type=Path, default=Path("results_sze2_clock_gap_offsets"))
    args = parser.parse_args()
    if min(args.thresholds_us) < 0 or args.max_print_times <= 0 or args.chunk_size <= 0:
        parser.error(
            "thresholds must be nonnegative, max-print-times and chunk-size must be positive"
        )
    thresholds = sorted(set(args.thresholds_us), reverse=True)
    out = args.out / args.current_csv.stem / "54_sze2_clock_gap_offsets" / args.session
    try:
        row_count, time_count, stock_count, time_summary = run_streaming_analysis(
            args.current_csv,
            args.session,
            args.clock_units_per_second,
            thresholds,
            args.print_offsets,
            args.max_print_times,
            args.chunk_size,
            out,
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    pd.DataFrame(
        [
            {
                "current_csv": str(args.current_csv),
                "session": args.session,
                "row_count": row_count,
                "native_time_count": time_count,
                "unique_stock_count": stock_count,
                "clock_units_per_second": args.clock_units_per_second,
                "thresholds_us": ",".join(map(str, thresholds)),
                "median_time_clock_span_us": time_summary["clock_span_us"].median(),
                "p90_time_clock_span_us": time_summary["clock_span_us"].quantile(0.90),
            }
        ]
    ).to_csv(out / "run_summary.csv", index=False)
    print(
        f"Rows: {row_count:,} | native times: {time_count:,} | stocks: {stock_count:,}"
    )
    print(f"Median clock span per time: {time_summary['clock_span_us'].median():g} us")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
