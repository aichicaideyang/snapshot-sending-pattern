"""Diagnose Shanghai grouping by native event time and arrival-clock gaps.

The earlier three-second conversion is useful as a controlled experiment, but
it can merge several native event times.  This script keeps the original
``time`` values and also cuts the global arrival stream at several ``clock``
gap thresholds.  It reports the resulting group sizes before attempting any
stock-to-group assignment.

The input defaults to ``../data/3.csv``.  ``time`` is parsed only to normalize
colon-separated and dot-separated spellings.  ``clock`` defines the observed
arrival order.  The unit of ``clock`` is configurable and defaults to one
million units per second, matching the earlier diagnostics.
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TIME_PATTERN = re.compile(
    r"^\s*(?P<hour>\d{1,2})[.:](?P<minute>\d{2})[.:](?P<second>\d{2})"
    r"(?:[.:](?P<fraction>\d+))?\s*$"
)
SESSION_WINDOWS_NS = {
    "am": (
        (9 * 3600 + 30 * 60) * 1_000_000_000,
        (11 * 3600 + 30 * 60) * 1_000_000_000,
    ),
    "pm": (
        13 * 3600 * 1_000_000_000,
        (14 * 3600 + 57 * 60) * 1_000_000_000,
    ),
}
DEFAULT_THRESHOLDS_SECONDS = (
    0.00001,
    0.00005,
    0.0001,
    0.0005,
    0.001,
    0.005,
    0.01,
    0.05,
    0.1,
    0.5,
    1.0,
)
DEFAULT_DETAIL_THRESHOLDS_SECONDS = (0.001, 0.005, 0.01, 0.05, 0.1)


def parse_time_ns(value):
    text = str(value).strip()
    match = TIME_PATTERN.match(text)
    if match is None:
        raise ValueError(
            f"Cannot parse time value {text!r}. Expected HH:MM:SS[.fraction] "
            "or HH.MM.SS[.fraction]."
        )
    fraction = match.group("fraction") or ""
    fraction_ns = int((fraction + "000000000")[:9]) if fraction else 0
    return (
        int(match.group("hour")) * 3600 * 1_000_000_000
        + int(match.group("minute")) * 60 * 1_000_000_000
        + int(match.group("second")) * 1_000_000_000
        + fraction_ns
    )


def format_time_ns(value):
    total_seconds, nanoseconds = divmod(int(value), 1_000_000_000)
    hour, remainder = divmod(total_seconds, 3600)
    minute, second = divmod(remainder, 60)
    milliseconds = nanoseconds // 1_000_000
    return f"{hour:02d}:{minute:02d}:{second:02d}.{milliseconds:03d}"


def keep_session(time_ns, session):
    if session == "all":
        return True
    if session == "continuous":
        return any(start <= time_ns < end for start, end in SESSION_WINDOWS_NS.values())
    start, end = SESSION_WINDOWS_NS[session]
    return start <= time_ns < end


def read_data(path, session, clock_units_per_second):
    header = pd.read_csv(path, nrows=0)
    required = ["clock", "time", "stock_id"]
    missing = [column for column in required if column not in header.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    data = pd.read_csv(
        path,
        usecols=required,
        dtype={"clock": "int64", "time": "string", "stock_id": "int64"},
    )
    if data[required].isna().any().any():
        raise ValueError("clock, time, and stock_id must not contain missing values")
    data["event_time_ns"] = data["time"].map(parse_time_ns).astype("int64")
    data = data.loc[data["event_time_ns"].map(lambda value: keep_session(value, session))].copy()
    if data.empty:
        raise ValueError(f"No rows found for session {session}")
    data = data.sort_values("clock", kind="stable").reset_index(drop=True)
    data["native_time"] = data["event_time_ns"].map(format_time_ns)
    data["clock_gap"] = data["clock"].diff()
    data["clock_gap_seconds"] = data["clock_gap"] / clock_units_per_second
    return data


def quantile_row(values, prefix):
    values = pd.Series(values).dropna()
    if values.empty:
        return {f"{prefix}_{name}": np.nan for name in ("count", "min", "p01", "p10", "median", "p90", "p99", "max")}
    return {
        f"{prefix}_count": len(values),
        f"{prefix}_min": values.min(),
        f"{prefix}_p01": values.quantile(0.01),
        f"{prefix}_p10": values.quantile(0.10),
        f"{prefix}_median": values.median(),
        f"{prefix}_p90": values.quantile(0.90),
        f"{prefix}_p99": values.quantile(0.99),
        f"{prefix}_max": values.max(),
    }


def native_time_groups(data):
    rows = []
    assignments = []
    for group_id, (time_ns, frame) in enumerate(
        data.groupby("event_time_ns", sort=True, observed=True), start=1
    ):
        frame = frame.sort_values("clock", kind="stable")
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        rows.append(
            {
                "native_time_group_id": group_id,
                "native_time": format_time_ns(time_ns),
                "event_time_ns": int(time_ns),
                "record_count": len(frame),
                "unique_stock_count": int(frame["stock_id"].nunique()),
                "duplicate_stock_rows": len(frame) - frame["stock_id"].nunique(),
                "first_clock": int(frame["clock"].iloc[0]),
                "last_clock": int(frame["clock"].iloc[-1]),
                "clock_span": int(frame["clock"].iloc[-1] - frame["clock"].iloc[0]),
                "clock_order_descents": int(np.count_nonzero(stocks[1:] <= stocks[:-1]))
                if len(stocks) > 1
                else 0,
                "stock_ids_strictly_increasing": bool(np.all(stocks[1:] > stocks[:-1]))
                if len(stocks) > 1
                else True,
            }
        )
        for rank, row in enumerate(frame.itertuples(index=False), start=1):
            assignments.append(
                {
                    "native_time_group_id": group_id,
                    "native_time": format_time_ns(time_ns),
                    "event_time_ns": int(time_ns),
                    "arrival_rank_in_native_time": rank,
                    "clock": int(row.clock),
                    "stock_id": int(row.stock_id),
                }
            )
    summary = pd.DataFrame(rows)
    summary["time_gap_seconds"] = summary["event_time_ns"].diff() / 1_000_000_000
    return summary, pd.DataFrame(assignments)


def split_clock_segments(data, threshold_seconds, clock_units_per_second):
    threshold_clock = threshold_seconds * clock_units_per_second
    boundary = data["clock_gap"].fillna(0).gt(threshold_clock)
    segment_id = boundary.cumsum().astype("int64") + 1
    result = data.copy()
    result["clock_segment_id"] = segment_id
    return result, threshold_clock


def summarize_clock_segments(data, threshold_seconds, clock_units_per_second):
    segmented, threshold_clock = split_clock_segments(
        data, threshold_seconds, clock_units_per_second
    )
    rows = []
    for segment_id, frame in segmented.groupby("clock_segment_id", sort=True, observed=True):
        native_times = frame["event_time_ns"].nunique()
        rows.append(
            {
                "threshold_seconds": threshold_seconds,
                "threshold_clock_units": threshold_clock,
                "clock_segment_id": int(segment_id),
                "record_count": len(frame),
                "unique_stock_count": int(frame["stock_id"].nunique()),
                "duplicate_stock_rows": len(frame) - frame["stock_id"].nunique(),
                "native_time_count": int(native_times),
                "first_native_time": format_time_ns(frame["event_time_ns"].iloc[0]),
                "last_native_time": format_time_ns(frame["event_time_ns"].iloc[-1]),
                "native_time_span_seconds": (
                    frame["event_time_ns"].iloc[-1] - frame["event_time_ns"].iloc[0]
                )
                / 1_000_000_000,
                "first_clock": int(frame["clock"].iloc[0]),
                "last_clock": int(frame["clock"].iloc[-1]),
                "clock_span": int(frame["clock"].iloc[-1] - frame["clock"].iloc[0]),
                "fraction_rows_in_dominant_native_time": frame["event_time_ns"].value_counts(
                    normalize=True
                ).iloc[0],
            }
        )
    return pd.DataFrame(rows), segmented


def threshold_scan(data, thresholds, clock_units_per_second):
    rows = []
    for threshold in thresholds:
        details, _ = summarize_clock_segments(
            data, threshold, clock_units_per_second
        )
        if details.empty:
            continue
        rows.append(
            {
                "threshold_seconds": threshold,
                "threshold_clock_units": threshold * clock_units_per_second,
                "segment_count": len(details),
                "median_records_per_segment": details["record_count"].median(),
                "p90_records_per_segment": details["record_count"].quantile(0.90),
                "median_unique_stocks_per_segment": details["unique_stock_count"].median(),
                "p90_unique_stocks_per_segment": details["unique_stock_count"].quantile(0.90),
                "median_native_times_per_segment": details["native_time_count"].median(),
                "fraction_single_native_time_segments": details["native_time_count"].eq(1).mean(),
                "fraction_segments_with_duplicate_stock": details["duplicate_stock_rows"].gt(0).mean(),
                "median_dominant_native_time_fraction": details[
                    "fraction_rows_in_dominant_native_time"
                ].median(),
                "max_segment_clock_span": details["clock_span"].max(),
            }
        )
    return pd.DataFrame(rows)


def write_detail_assignments(data, thresholds, clock_units_per_second, out):
    for threshold in thresholds:
        segmented, threshold_clock = split_clock_segments(
            data, threshold, clock_units_per_second
        )
        label = f"{threshold:g}s".replace(".", "p")
        columns = [
            "clock_segment_id",
            "clock",
            "clock_gap",
            "clock_gap_seconds",
            "native_time",
            "event_time_ns",
            "stock_id",
        ]
        segmented[columns].to_csv(out / f"clock_segment_assignments_{label}.csv", index=False)
        details, _ = summarize_clock_segments(
            data, threshold, clock_units_per_second
        )
        details.to_csv(out / f"clock_segment_summary_{label}.csv", index=False)


def write_plots(data, native_summary, scan, out):
    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    gaps = data["clock_gap_seconds"].dropna()
    if not gaps.empty:
        axes[0, 0].hist(gaps.clip(lower=0), bins=80, color="#4c78a8")
        axes[0, 0].set_title("Consecutive arrival clock gaps")
        axes[0, 0].set_xlabel("seconds")
        axes[0, 0].set_ylabel("row transitions")

        positive = gaps[gaps > 0]
        if not positive.empty:
            axes[0, 1].hist(np.log10(positive), bins=80, color="#59a14f")
            axes[0, 1].set_title("Positive clock gaps on log10 scale")
            axes[0, 1].set_xlabel("log10(seconds)")
            axes[0, 1].set_ylabel("row transitions")

    if not native_summary.empty:
        axes[1, 0].hist(
            native_summary["unique_stock_count"],
            bins=min(60, max(1, native_summary["unique_stock_count"].nunique())),
            color="#f28e2b",
        )
        axes[1, 0].set_title("Stocks per native time value")
        axes[1, 0].set_xlabel("unique stocks")
        axes[1, 0].set_ylabel("native time count")

    if not scan.empty:
        axes[1, 1].plot(scan["threshold_seconds"], scan["segment_count"], ".-", label="segments")
        axes[1, 1].set_xscale("log")
        axes[1, 1].set_title("Clock-gap threshold scan")
        axes[1, 1].set_xlabel("threshold seconds")
        axes[1, 1].set_ylabel("segment count")
        axes[1, 1].grid(alpha=0.25)
    for axis in axes.flat:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(out / "shanghai_time_clock_group_diagnostics.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/3.csv"))
    parser.add_argument("--session", choices=("all", "continuous", "am", "pm"), default="continuous")
    parser.add_argument("--clock-units-per-second", type=float, default=1_000_000.0)
    parser.add_argument(
        "--thresholds-seconds",
        type=float,
        nargs="+",
        default=list(DEFAULT_THRESHOLDS_SECONDS),
    )
    parser.add_argument(
        "--detail-thresholds-seconds",
        type=float,
        nargs="+",
        default=list(DEFAULT_DETAIL_THRESHOLDS_SECONDS),
    )
    parser.add_argument("--out", type=Path, default=Path("results_shanghai_time_clock_groups"))
    args = parser.parse_args()
    if args.clock_units_per_second <= 0:
        parser.error("clock-units-per-second must be positive")

    try:
        data = read_data(args.csv, args.session, args.clock_units_per_second)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    out = args.out / args.csv.stem / "49_shanghai_time_clock_group_diagnostics" / args.session
    out.mkdir(parents=True, exist_ok=True)
    native_summary, native_assignments = native_time_groups(data)
    native_summary.to_csv(out / "native_time_group_summary.csv", index=False)
    native_assignments.to_csv(out / "native_time_group_assignments.csv", index=False)
    pd.DataFrame(
        {
            "clock": data["clock"],
            "clock_gap": data["clock_gap"],
            "clock_gap_seconds": data["clock_gap_seconds"],
            "native_time": data["native_time"],
            "stock_id": data["stock_id"],
        }
    ).to_csv(out / "arrival_clock_gap_events.csv", index=False)

    scan = threshold_scan(
        data, args.thresholds_seconds, args.clock_units_per_second
    )
    scan.to_csv(out / "clock_gap_threshold_scan.csv", index=False)
    write_detail_assignments(
        data,
        args.detail_thresholds_seconds,
        args.clock_units_per_second,
        out,
    )
    write_plots(data, native_summary, scan, out)

    gaps = data["clock_gap_seconds"].dropna()
    summary = {
        "csv": str(args.csv),
        "session": args.session,
        "row_count": len(data),
        "unique_stock_count": int(data["stock_id"].nunique()),
        "native_time_count": len(native_summary),
        "median_stocks_per_native_time": native_summary["unique_stock_count"].median(),
        "p90_stocks_per_native_time": native_summary["unique_stock_count"].quantile(0.90),
        "fraction_native_times_with_multiple_stocks": native_summary[
            "unique_stock_count"
        ].gt(1).mean(),
        "clock_units_per_second": args.clock_units_per_second,
    }
    summary.update(quantile_row(gaps, "clock_gap_seconds"))
    pd.DataFrame([summary]).to_csv(out / "run_summary.csv", index=False)

    print(
        f"Rows scanned: {len(data):,} | unique stocks: {data['stock_id'].nunique():,} | "
        f"native time values: {len(native_summary):,}"
    )
    print(
        f"Native time median stocks: {native_summary['unique_stock_count'].median():g} | "
        f"clock-gap median: {gaps.median():g} s"
    )
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
