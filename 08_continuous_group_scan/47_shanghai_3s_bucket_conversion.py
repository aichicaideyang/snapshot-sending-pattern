"""Convert event-level Shanghai records into fixed-width snapshot buckets.

The conversion is deliberately separate from the original CSV.  Each event is
assigned to a time bucket by flooring its exchange/event time to a three-second
grid.  For example, ``09.30.08.050`` belongs to ``09:30:06.000`` and
``09.30.09.100`` belongs to ``09:30:09.000``.

Rows inside a bucket are ordered by ``clock``.  If a stock appears more than
once in one bucket, the first arrival is kept by default because the grouping
algorithms use the arrival sequence.  ``--deduplicate last`` is available for
the alternative latest-state interpretation.

The output CSV keeps the original columns and replaces only ``time`` with the
bucket label, so it can be passed to the existing grouping scripts.  Summary
tables and plots are written beside it for checking how much information the
3-second normalization merges.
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
    "am": (9 * 3600 * 1_000_000_000 + 30 * 60 * 1_000_000_000,
            11 * 3600 * 1_000_000_000 + 30 * 60 * 1_000_000_000),
    "pm": (13 * 3600 * 1_000_000_000,
            14 * 3600 * 1_000_000_000 + 57 * 60 * 1_000_000_000),
}


def parse_time_ns(value):
    """Parse HH:MM:SS[.fraction] or HH.MM.SS[.fraction] to nanoseconds."""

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
    """Format nanoseconds from midnight as HH:MM:SS.fff."""

    value = int(value)
    total_seconds, nanoseconds = divmod(value, 1_000_000_000)
    hour, remainder = divmod(total_seconds, 3600)
    minute, second = divmod(remainder, 60)
    milliseconds = nanoseconds // 1_000_000
    return f"{hour:02d}:{minute:02d}:{second:02d}.{milliseconds:03d}"


def keep_session(time_ns, session):
    if session == "all":
        return True
    if session == "continuous":
        return any(
            start <= time_ns < end for start, end in SESSION_WINDOWS_NS.values()
        )
    start, end = SESSION_WINDOWS_NS[session]
    return start <= time_ns < end


def parse_anchor_ns(value):
    return parse_time_ns(value)


def read_and_bucket(path, session, bucket_seconds, anchor, deduplicate):
    header = pd.read_csv(path, nrows=0)
    required = ["clock", "time", "stock_id"]
    missing = [column for column in required if column not in header.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    data = pd.read_csv(
        path,
        dtype={"clock": "int64", "time": "string", "stock_id": "int64"},
    )
    if data[required].isna().any().any():
        raise ValueError("clock, time, and stock_id must not contain missing values")

    data["event_time_ns"] = data["time"].map(parse_time_ns).astype("int64")
    data = data.loc[data["event_time_ns"].map(lambda value: keep_session(value, session))].copy()
    if data.empty:
        raise ValueError(f"No rows found for session {session}")

    bucket_ns = int(round(bucket_seconds * 1_000_000_000))
    if bucket_ns <= 0:
        raise ValueError("bucket-seconds must be positive")
    anchor_ns = int(anchor)
    data["bucket_ns"] = (
        (data["event_time_ns"] - anchor_ns) // bucket_ns * bucket_ns + anchor_ns
    )

    # The file's clock defines the observed sequence. Stable sorting preserves
    # source order when two rows share a clock value.
    data = data.sort_values("clock", kind="stable").reset_index(drop=True)
    before = data.copy()
    data = data.drop_duplicates(["bucket_ns", "stock_id"], keep=deduplicate)
    data = data.sort_values(["bucket_ns", "clock"], kind="stable").reset_index(drop=True)
    data["time"] = data["bucket_ns"].map(format_time_ns)
    return data, before, bucket_ns


def count_descents(values):
    if len(values) < 2:
        return 0
    return int(np.count_nonzero(values[1:] <= values[:-1]))


def build_bucket_summary(before, converted):
    raw_summary = before.groupby("bucket_ns", sort=True, observed=True).agg(
        raw_record_count=("stock_id", "size"),
        raw_unique_stock_count=("stock_id", "nunique"),
        raw_unique_time_count=("event_time_ns", "nunique"),
        raw_time_min_ns=("event_time_ns", "min"),
        raw_time_max_ns=("event_time_ns", "max"),
        raw_first_clock=("clock", "min"),
        raw_last_clock=("clock", "max"),
    )
    converted_summary = converted.groupby("bucket_ns", sort=True, observed=True).agg(
        converted_record_count=("stock_id", "size"),
        converted_unique_stock_count=("stock_id", "nunique"),
        converted_first_clock=("clock", "min"),
        converted_last_clock=("clock", "max"),
    )
    result = raw_summary.join(converted_summary, how="left").reset_index()
    result["bucket_time"] = result["bucket_ns"].map(format_time_ns)
    result["raw_clock_span"] = result["raw_last_clock"] - result["raw_first_clock"]
    result["converted_clock_span"] = (
        result["converted_last_clock"] - result["converted_first_clock"]
    )
    result["records_removed_by_dedup"] = (
        result["raw_record_count"] - result["converted_record_count"]
    )
    result["raw_time_span_seconds"] = (
        result["raw_time_max_ns"] - result["raw_time_min_ns"]
    ) / 1_000_000_000
    return result[
        [
            "bucket_time",
            "bucket_ns",
            "raw_record_count",
            "converted_record_count",
            "records_removed_by_dedup",
            "raw_unique_stock_count",
            "converted_unique_stock_count",
            "raw_unique_time_count",
            "raw_time_min_ns",
            "raw_time_max_ns",
            "raw_time_span_seconds",
            "raw_first_clock",
            "raw_last_clock",
            "raw_clock_span",
            "converted_first_clock",
            "converted_last_clock",
            "converted_clock_span",
        ]
    ]


def build_order_summary(converted):
    rows = []
    for bucket_ns, frame in converted.groupby("bucket_ns", sort=True, observed=True):
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        rows.append(
            {
                "bucket_time": format_time_ns(bucket_ns),
                "bucket_ns": int(bucket_ns),
                "record_count": len(frame),
                "unique_stock_count": int(frame["stock_id"].nunique()),
                "stock_id_min": int(stocks.min()),
                "stock_id_max": int(stocks.max()),
                "clock_order_descents": count_descents(stocks),
                "stock_ids_strictly_increasing": bool(np.all(stocks[1:] > stocks[:-1]))
                if len(stocks) > 1
                else True,
                "first_clock": int(frame["clock"].iloc[0]),
                "last_clock": int(frame["clock"].iloc[-1]),
            }
        )
    return pd.DataFrame(rows)


def write_plots(bucket_summary, order_summary, out):
    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    if not bucket_summary.empty:
        axes[0, 0].hist(
            bucket_summary["converted_record_count"],
            bins=min(60, max(1, bucket_summary["converted_record_count"].nunique())),
            color="#4c78a8",
        )
        axes[0, 0].set_title("Stocks per converted 3-second bucket")
        axes[0, 0].set_xlabel("stocks")
        axes[0, 0].set_ylabel("bucket count")

        axes[0, 1].hist(
            bucket_summary["records_removed_by_dedup"],
            bins=min(60, max(1, bucket_summary["records_removed_by_dedup"].nunique())),
            color="#e15759",
        )
        axes[0, 1].set_title("Rows removed by within-bucket deduplication")
        axes[0, 1].set_xlabel("removed rows")
        axes[0, 1].set_ylabel("bucket count")

        axes[1, 0].plot(
            bucket_summary["bucket_time"],
            bucket_summary["raw_time_span_seconds"],
            ".-",
            color="#59a14f",
        )
        axes[1, 0].set_title("Raw event-time span inside each bucket")
        axes[1, 0].set_xlabel("bucket")
        axes[1, 0].set_ylabel("seconds")
        axes[1, 0].tick_params(axis="x", rotation=70)

    if not order_summary.empty:
        axes[1, 1].plot(
            order_summary["bucket_time"],
            order_summary["clock_order_descents"],
            ".-",
            color="#f28e2b",
        )
        axes[1, 1].set_title("Stock-id descents after 3-second conversion")
        axes[1, 1].set_xlabel("bucket")
        axes[1, 1].set_ylabel("descents")
        axes[1, 1].tick_params(axis="x", rotation=70)

    for axis in axes.flat:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(out / "shanghai_3s_bucket_diagnostics.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("./.data/3.csv"))
    parser.add_argument("--session", choices=("all", "continuous", "am", "pm"), default="continuous")
    parser.add_argument("--bucket-seconds", type=float, default=3.0)
    parser.add_argument("--bucket-anchor", default="00:00:00.000")
    parser.add_argument("--deduplicate", choices=("first", "last"), default="first")
    parser.add_argument("--out", type=Path, default=Path("results_shanghai_3s_bucket"))
    args = parser.parse_args()

    try:
        anchor_ns = parse_anchor_ns(args.bucket_anchor)
        converted, before, bucket_ns = read_and_bucket(
            args.csv,
            args.session,
            args.bucket_seconds,
            anchor_ns,
            args.deduplicate,
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    out = args.out / args.csv.stem / "47_shanghai_3s_bucket_conversion" / args.session
    out.mkdir(parents=True, exist_ok=True)
    output_columns = [column for column in converted.columns if column not in ("event_time_ns", "bucket_ns")]
    converted[output_columns].to_csv(out / "converted_3s.csv", index=False)

    bucket_summary = build_bucket_summary(before, converted)
    order_summary = build_order_summary(converted)
    bucket_summary.to_csv(out / "bucket_summary.csv", index=False)
    order_summary.to_csv(out / "bucket_order_summary.csv", index=False)
    write_plots(bucket_summary, order_summary, out)

    summary = {
        "csv": str(args.csv),
        "session": args.session,
        "bucket_seconds": args.bucket_seconds,
        "bucket_anchor": args.bucket_anchor,
        "deduplicate": args.deduplicate,
        "raw_row_count": len(before),
        "converted_row_count": len(converted),
        "rows_removed_by_dedup": len(before) - len(converted),
        "raw_unique_stock_count": int(before["stock_id"].nunique()),
        "converted_unique_stock_count": int(converted["stock_id"].nunique()),
        "raw_unique_time_count": int(before["event_time_ns"].nunique()),
        "converted_bucket_count": int(converted["bucket_ns"].nunique()),
        "median_raw_times_per_bucket": bucket_summary["raw_unique_time_count"].median(),
        "median_stocks_per_bucket": bucket_summary["converted_unique_stock_count"].median(),
        "fraction_buckets_strictly_increasing": order_summary[
            "stock_ids_strictly_increasing"
        ].mean(),
    }
    pd.DataFrame([summary]).to_csv(out / "run_summary.csv", index=False)

    print(
        f"Raw rows: {len(before):,} | converted rows: {len(converted):,} | "
        f"buckets: {converted['bucket_ns'].nunique():,}"
    )
    print(
        f"Rows removed: {len(before) - len(converted):,} | "
        f"median stocks/bucket: {bucket_summary['converted_unique_stock_count'].median():g}"
    )
    print(f"Converted CSV: {out / 'converted_3s.csv'}")


if __name__ == "__main__":
    main()
