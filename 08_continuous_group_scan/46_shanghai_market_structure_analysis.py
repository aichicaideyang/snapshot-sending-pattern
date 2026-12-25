"""Inspect Shanghai-market stock-code and timing structure without a 3-second assumption.

The earlier files use an exact ``time`` value as a snapshot identifier.  That is
appropriate for the first data source, where one time value is repeated for a
whole batch.  Shanghai data may contain sub-second time values such as
``09:30:08.050`` and ``09:30:08.150``.  This script therefore keeps two clocks
separate:

* ``time`` is parsed as the market/event time and analysed by exact time value.
* ``clock`` is used for the observed row arrival order and arrival gaps.

The script does not infer a group count or a push period.  It reports evidence
that can be used to decide whether an exact time value is a batch, a per-stock
event timestamp, or a vendor-side timing label.
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SESSION_WINDOWS = {
    "am": ((9 * 3600 + 30 * 60), (11 * 3600 + 30 * 60)),
    "pm": ((13 * 3600), (14 * 3600 + 57 * 60)),
}
TIME_PATTERN = re.compile(
    r"^\s*(?P<hour>\d{1,2})[.:](?P<minute>\d{2})[.:](?P<second>\d{2})"
    r"(?:[.:](?P<fraction>\d+))?\s*$"
)


def parse_time_value(value):
    """Return seconds from midnight for HH:MM:SS[.fraction] or dot-separated time."""

    text = str(value).strip()
    match = TIME_PATTERN.match(text)
    if match is None:
        # Accommodate a possible date prefix while keeping the time component.
        match = TIME_PATTERN.search(text)
    if match is None:
        return np.nan
    fraction = match.group("fraction") or ""
    fraction_value = float(f"0.{fraction}") if fraction else 0.0
    return (
        int(match.group("hour")) * 3600
        + int(match.group("minute")) * 60
        + int(match.group("second"))
        + fraction_value
    )


def keep_session(seconds, session):
    if session == "all":
        return True
    if session == "continuous":
        return any(start <= seconds < end for start, end in SESSION_WINDOWS.values())
    start, end = SESSION_WINDOWS[session]
    return start <= seconds < end


def read_data(path, session, max_rows=None):
    header = pd.read_csv(path, nrows=0)
    required = ["clock", "time", "stock_id"]
    missing = [column for column in required if column not in header.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    data = pd.read_csv(
        path,
        usecols=required,
        dtype={"time": "string", "stock_id": "int64"},
        nrows=max_rows,
    )
    data["clock"] = pd.to_numeric(data["clock"], errors="raise").astype("int64")
    if data[required].isna().any().any():
        raise ValueError("clock, time, and stock_id must not contain missing values")
    data["time_raw"] = data["time"].astype(str).str.strip()
    data["time_seconds"] = data["time_raw"].map(parse_time_value)
    if data["time_seconds"].isna().any():
        bad = data.loc[data["time_seconds"].isna(), "time_raw"].iloc[0]
        raise ValueError(
            f"Cannot parse time value {bad!r}. Expected HH:MM:SS[.fraction] "
            "or HH.MM.SS[.fraction]."
        )
    data = data.loc[data["time_seconds"].map(lambda value: keep_session(value, session))].copy()
    if data.empty:
        raise ValueError(f"No rows found for session {session}")
    # Arrival order is defined by clock.  Stable sorting preserves the source
    # order when two records have the same clock value.
    return data.sort_values("clock", kind="stable").reset_index(drop=True)


def count_descents(stocks):
    if len(stocks) < 2:
        return 0
    return int(np.count_nonzero(stocks[1:] <= stocks[:-1]))


def time_group_summary(data):
    rows = []
    for group_index, (time_seconds, frame) in enumerate(
        data.groupby("time_seconds", sort=True, observed=True), start=1
    ):
        frame = frame.sort_values("clock", kind="stable")
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        rows.append(
            {
                "time_group_index": group_index,
                "time_seconds": float(time_seconds),
                "time_raw_first": str(frame["time_raw"].iloc[0]),
                "record_count": len(frame),
                "unique_stock_count": int(frame["stock_id"].nunique()),
                "first_clock": int(frame["clock"].iloc[0]),
                "last_clock": int(frame["clock"].iloc[-1]),
                "clock_span": int(frame["clock"].iloc[-1] - frame["clock"].iloc[0]),
                "stock_id_min": int(stocks.min()),
                "stock_id_max": int(stocks.max()),
                "clock_order_descents": count_descents(stocks),
                "clock_order_runs": count_descents(stocks) + 1,
                "stock_ids_strictly_increasing": bool(np.all(stocks[1:] > stocks[:-1]))
                if len(stocks) > 1
                else True,
            }
        )
    result = pd.DataFrame(rows)
    result["time_gap_seconds"] = result["time_seconds"].diff()
    result["first_clock_gap"] = result["first_clock"].diff()
    return result


def stock_distribution(data):
    stocks = data["stock_id"].astype(int).astype(str).str.zfill(6)
    frame = data.copy()
    frame["code_prefix_1"] = stocks.str[:1]
    frame["code_prefix_2"] = stocks.str[:2]
    frame["code_prefix_3"] = stocks.str[:3]
    frame["code_bucket_1000"] = (frame["stock_id"] // 1000) * 1000
    groups = []
    for level, column in (
        ("prefix_1", "code_prefix_1"),
        ("prefix_2", "code_prefix_2"),
        ("prefix_3", "code_prefix_3"),
        ("bucket_1000", "code_bucket_1000"),
    ):
        grouped = frame.groupby(column, sort=True, observed=True)
        rows = []
        for key, group in grouped:
            rows.append(
                {
                    "level": level,
                    "bucket": str(key),
                    "unique_stock_count": int(group["stock_id"].nunique()),
                    "row_count": len(group),
                    "unique_time_count": int(group["time_seconds"].nunique()),
                    "first_time_seconds": float(group["time_seconds"].min()),
                    "last_time_seconds": float(group["time_seconds"].max()),
                    "mean_rows_per_time": len(group) / group["time_seconds"].nunique(),
                }
            )
        groups.extend(rows)
    return pd.DataFrame(groups)


def stock_occurrence_summary(data):
    rows = []
    for stock_id, group in data.groupby("stock_id", sort=True, observed=True):
        group = group.sort_values("clock", kind="stable")
        clock_gaps = group["clock"].diff().dropna()
        time_gaps = group["time_seconds"].diff().dropna()
        rows.append(
            {
                "stock_id": int(stock_id),
                "row_count": len(group),
                "unique_time_count": int(group["time_seconds"].nunique()),
                "first_time_seconds": float(group["time_seconds"].min()),
                "last_time_seconds": float(group["time_seconds"].max()),
                "first_clock": int(group["clock"].min()),
                "last_clock": int(group["clock"].max()),
                "mean_time_gap_seconds": time_gaps.mean() if len(time_gaps) else np.nan,
                "median_time_gap_seconds": time_gaps.median() if len(time_gaps) else np.nan,
                "mean_clock_gap": clock_gaps.mean() if len(clock_gaps) else np.nan,
                "median_clock_gap": clock_gaps.median() if len(clock_gaps) else np.nan,
            }
        )
    return pd.DataFrame(rows)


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


def clock_gap_threshold_scan(data, clock_units_per_second):
    gaps = data["clock"].diff().dropna()
    thresholds_seconds = [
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
    ]
    rows = []
    for threshold_seconds in thresholds_seconds:
        threshold_clock = threshold_seconds * clock_units_per_second
        boundary = gaps > threshold_clock
        rows.append(
            {
                "threshold_seconds": threshold_seconds,
                "threshold_clock_units": threshold_clock,
                "boundary_count": int(boundary.sum()),
                "implied_batch_count": int(boundary.sum()) + 1,
                "boundary_rate": float(boundary.mean()) if len(boundary) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def save_plots(data, groups, distribution, out, sample_limit, clock_units_per_second):
    prefix = distribution.loc[distribution["level"].eq("prefix_3")].copy()
    prefix = prefix.sort_values("unique_stock_count", ascending=False).head(30)
    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    if not prefix.empty:
        axes[0, 0].bar(prefix["bucket"].astype(str), prefix["unique_stock_count"])
        axes[0, 0].tick_params(axis="x", rotation=60)
    axes[0, 0].set_title("Unique stocks by first three code digits")
    axes[0, 0].set_ylabel("unique stock count")
    axes[0, 0].grid(axis="y", alpha=0.25)

    size_values = groups["record_count"]
    axes[0, 1].hist(size_values, bins=min(50, max(1, size_values.nunique())), color="#4c78a8")
    axes[0, 1].set_title("Rows per exact time value")
    axes[0, 1].set_xlabel("records")
    axes[0, 1].set_ylabel("time-value count")
    axes[0, 1].grid(axis="y", alpha=0.25)

    time_gaps = groups["time_gap_seconds"].dropna()
    if not time_gaps.empty:
        axes[1, 0].hist(time_gaps, bins=60, color="#59a14f")
    axes[1, 0].set_title("Gap between distinct event-time values")
    axes[1, 0].set_xlabel("seconds")
    axes[1, 0].set_ylabel("count")
    axes[1, 0].grid(axis="y", alpha=0.25)

    clock_gaps = data["clock"].diff().dropna()
    clock_seconds = clock_gaps / clock_units_per_second
    if not clock_seconds.empty:
        axes[1, 1].hist(clock_seconds.clip(lower=0), bins=60, color="#f28e2b")
    axes[1, 1].set_title("Gap between consecutive rows by clock")
    axes[1, 1].set_xlabel("clock gap in seconds")
    axes[1, 1].set_ylabel("count")
    axes[1, 1].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(out / "shanghai_structure_overview.png", dpi=180)
    plt.close(figure)

    sample = data.head(sample_limit).copy()
    figure, axis = plt.subplots(figsize=(14, 5))
    axis.scatter(sample["time_seconds"], np.arange(len(sample)), s=4, alpha=0.5)
    axis.set_title("Observed row arrival rank against event time")
    axis.set_xlabel("time seconds from midnight")
    axis.set_ylabel("arrival rank by clock")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(out / "event_time_vs_arrival_rank.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--session", choices=("all", "continuous", "am", "pm"), default="all")
    parser.add_argument("--clock-units-per-second", type=float, default=1_000_000.0)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--plot-sample-limit", type=int, default=100_000)
    parser.add_argument("--out", type=Path, default=Path("results_shanghai_market_structure"))
    args = parser.parse_args()

    try:
        data = read_data(args.csv, args.session, args.max_rows)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    groups = time_group_summary(data)
    distribution = stock_distribution(data)
    occurrences = stock_occurrence_summary(data)
    row_clock_gaps = data["clock"].diff().dropna()
    unique_time_gaps = groups["time_gap_seconds"].dropna()
    clock_gap_seconds = row_clock_gaps / args.clock_units_per_second

    out = args.out / args.csv.stem / "46_shanghai_market_structure" / args.session
    out.mkdir(parents=True, exist_ok=True)
    groups.to_csv(out / "exact_time_group_summary.csv", index=False)
    distribution.to_csv(out / "stock_id_distribution.csv", index=False)
    occurrences.to_csv(out / "stock_occurrence_summary.csv", index=False)
    clock_gap_threshold_scan(data, args.clock_units_per_second).to_csv(
        out / "clock_gap_threshold_scan.csv", index=False
    )
    pd.DataFrame(
        {
            "clock_gap": row_clock_gaps,
            "clock_gap_seconds": clock_gap_seconds,
        }
    ).to_csv(out / "clock_gap_events.csv", index=False)
    pd.DataFrame(
        {
            "time_gap_seconds": unique_time_gaps,
            "first_clock_gap": groups["first_clock_gap"].dropna().to_numpy(),
        }
    ).to_csv(out / "event_time_gap_events.csv", index=False)

    prefix3 = data["stock_id"].astype(int).astype(str).str.zfill(6).str[:3]
    mode_time_gap = unique_time_gaps.mode().iloc[0] if not unique_time_gaps.empty else np.nan
    summary = {
        "csv": str(args.csv),
        "session": args.session,
        "row_count": len(data),
        "unique_stock_count": int(data["stock_id"].nunique()),
        "unique_time_count": int(data["time_seconds"].nunique()),
        "time_group_count": len(groups),
        "median_records_per_exact_time": groups["record_count"].median(),
        "p90_records_per_exact_time": groups["record_count"].quantile(0.90),
        "fraction_rows_in_time_groups_with_multiple_records": float(
            data["time_seconds"].map(data["time_seconds"].value_counts()).gt(1).mean()
        ),
        "time_gap_mode_seconds": mode_time_gap,
        "time_gap_median_seconds": unique_time_gaps.median(),
        "time_gap_p10_seconds": unique_time_gaps.quantile(0.10),
        "time_gap_p90_seconds": unique_time_gaps.quantile(0.90),
        "clock_units_per_second": args.clock_units_per_second,
        "clock_gap_median_seconds": clock_gap_seconds.median(),
        "clock_gap_p90_seconds": clock_gap_seconds.quantile(0.90),
        "clock_gap_positive_rate": float((row_clock_gaps > 0).mean()) if len(row_clock_gaps) else np.nan,
        "stock_id_min": int(data["stock_id"].min()),
        "stock_id_max": int(data["stock_id"].max()),
        "stock_ids_starting_with_6": int(prefix3.str.startswith("6").sum()),
        "stock_ids_not_starting_with_6": int((~prefix3.str.startswith("6")).sum()),
        "mean_descents_per_exact_time": groups["clock_order_descents"].mean(),
        "fraction_exact_time_groups_strictly_increasing": groups[
            "stock_ids_strictly_increasing"
        ].mean(),
    }
    summary.update(quantile_row(unique_time_gaps, "time_gap"))
    summary.update(quantile_row(clock_gap_seconds, "clock_gap_seconds"))
    pd.DataFrame([summary]).to_csv(out / "run_summary.csv", index=False)
    save_plots(
        data,
        groups,
        distribution,
        out,
        args.plot_sample_limit,
        args.clock_units_per_second,
    )

    print(f"Rows scanned: {len(data):,} | unique stocks: {data['stock_id'].nunique():,}")
    print(
        f"Distinct time values: {data['time_seconds'].nunique():,} | "
        f"median rows/time: {groups['record_count'].median():g}"
    )
    print(
        f"Time-gap median: {unique_time_gaps.median():g} s | "
        f"clock-gap median: {clock_gap_seconds.median():g} s"
    )
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
