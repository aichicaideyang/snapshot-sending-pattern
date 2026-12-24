"""Analyze snapshot cadence, contents, arrival times, and observable state changes."""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SESSION_WINDOWS = {
    "am": ("09:30:00.000", "11:30:00.000"),
    "pm": ("13:00:00.000", "14:57:00.000"),
}
STATE_COLUMNS = ("cum_volume", "cum_amount", "last_price")


def keep_time(value, session):
    if session == "continuous":
        return any(start <= value < end for start, end in SESSION_WINDOWS.values())
    start, end = SESSION_WINDOWS[session]
    return start <= value < end


def parse_time_seconds(values):
    """Parse HH:MM:SS[.fraction] strings into seconds from midnight."""

    pattern = re.compile(
        r"^(?P<hour>\d{1,2}):(?P<minute>\d{2}):(?P<second>\d{2})"
        r"(?:\.(?P<fraction>\d+))?$"
    )
    parsed = []
    for value in values.astype(str):
        match = pattern.match(value)
        if match is None:
            parsed.append(np.nan)
            continue
        fraction = match.group("fraction") or ""
        fraction_value = float(f"0.{fraction}") if fraction else 0.0
        parsed.append(
            int(match.group("hour")) * 3600
            + int(match.group("minute")) * 60
            + int(match.group("second"))
            + fraction_value
        )
    return pd.Series(parsed, index=values.index, dtype="float64")


def read_data(path, session):
    header = pd.read_csv(path, nrows=0)
    required = ["clock", "time", "stock_id"]
    missing = [column for column in required if column not in header.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    state_columns = [column for column in STATE_COLUMNS if column in header.columns]
    columns = required + state_columns
    dtype = {"clock": "int64", "time": "string", "stock_id": "int64"}
    data = pd.read_csv(path, usecols=columns, dtype=dtype)
    if data[required].isna().any().any():
        raise ValueError("clock, time, and stock_id must not contain missing values")
    data["time"] = data["time"].astype(str)
    data = data.loc[data["time"].map(lambda value: keep_time(value, session))].copy()
    if data.empty:
        raise ValueError(f"No snapshots found for session {session}")

    data["time_seconds"] = parse_time_seconds(data["time"])
    if data["time_seconds"].isna().any():
        bad = data.loc[data["time_seconds"].isna(), "time"].iloc[0]
        raise ValueError(f"Cannot parse time value {bad!r}. Expected HH:MM:SS[.fraction]")

    # A snapshot is identified by time. Keep the first arrival of a stock within
    # one snapshot, matching the convention used by the other analyses.
    data = data.sort_values(["time_seconds", "clock"], kind="stable")
    data = data.drop_duplicates(["time", "stock_id"], keep="first")
    data = data.sort_values(["time_seconds", "clock"], kind="stable").reset_index(drop=True)
    return data, state_columns


def build_snapshot_tables(data, window_seconds):
    event_frames = []
    snapshots = []
    for snapshot_index, (time, frame) in enumerate(
        data.groupby("time", sort=False, observed=True)
    ):
        frame = frame.sort_values("clock", kind="stable").reset_index(drop=True)
        frame["snapshot_index"] = snapshot_index
        frame["arrival_rank"] = np.arange(1, len(frame) + 1, dtype=np.int64)
        first_clock = int(frame["clock"].iloc[0])
        last_clock = int(frame["clock"].iloc[-1])
        duration_clock = last_clock - first_clock
        frame["arrival_offset_clock"] = frame["clock"] - first_clock
        if duration_clock > 0:
            frame["normalized_arrival"] = frame["arrival_offset_clock"] / duration_clock
        else:
            frame["normalized_arrival"] = 0.0
        if len(frame) > 1:
            frame["arrival_rank_fraction"] = (frame["arrival_rank"] - 1) / (len(frame) - 1)
        else:
            frame["arrival_rank_fraction"] = 0.0
        event_frames.append(frame)
        snapshots.append(
            {
                "snapshot_index": snapshot_index,
                "time": str(time),
                "time_seconds": float(frame["time_seconds"].iloc[0]),
                "stock_count": len(frame),
                "first_clock": first_clock,
                "last_clock": last_clock,
                "duration_clock": duration_clock,
            }
        )

    summary = pd.DataFrame(snapshots)
    summary["inter_snapshot_gap_seconds"] = summary["time_seconds"].diff()
    summary["inter_snapshot_gap_clock"] = summary["first_clock"].diff()
    summary["cadence_error_seconds"] = summary["inter_snapshot_gap_seconds"] - window_seconds
    summary["within_window_gap"] = summary["inter_snapshot_gap_seconds"].le(window_seconds).astype("boolean")
    summary.loc[summary["inter_snapshot_gap_seconds"].isna(), "within_window_gap"] = pd.NA

    events = pd.concat(event_frames, ignore_index=True)
    events = events[
        [
            "snapshot_index",
            "time",
            "time_seconds",
            "stock_id",
            "clock",
            "arrival_rank",
            "arrival_offset_clock",
            "normalized_arrival",
            "arrival_rank_fraction",
        ]
        + [column for column in STATE_COLUMNS if column in events.columns]
    ]
    events = events.merge(
        summary[
            ["snapshot_index", "stock_count", "duration_clock", "inter_snapshot_gap_seconds"]
        ],
        on="snapshot_index",
        how="left",
    )
    return summary, events


def build_window_summary(summary, events, window_seconds):
    stock_sets = {
        int(index): set(frame["stock_id"].astype(int))
        for index, frame in events.groupby("snapshot_index", sort=True)
    }
    rows = []
    for row in summary.itertuples(index=False):
        current_index = int(row.snapshot_index)
        current_stocks = stock_sets[current_index]
        previous_indices = [
            int(previous.snapshot_index)
            for previous in summary.itertuples(index=False)
            if previous.snapshot_index < current_index
            and row.time_seconds - previous.time_seconds <= window_seconds
        ]
        previous_union = set().union(*(stock_sets[index] for index in previous_indices))
        overlap = current_stocks & previous_union
        new_stocks = current_stocks - previous_union
        rows.append(
            {
                "snapshot_index": current_index,
                "time": row.time,
                "time_seconds": row.time_seconds,
                "current_stock_count": len(current_stocks),
                "previous_window_snapshot_count": len(previous_indices),
                "previous_window_first_snapshot_index": min(previous_indices)
                if previous_indices
                else np.nan,
                "previous_window_last_snapshot_index": max(previous_indices)
                if previous_indices
                else np.nan,
                "previous_window_union_count": len(previous_union),
                "current_in_previous_window_count": len(overlap),
                "new_vs_previous_window_count": len(new_stocks),
                "current_in_previous_window_rate": len(overlap) / len(current_stocks)
                if current_stocks
                else np.nan,
                "new_vs_previous_window_rate": len(new_stocks) / len(current_stocks)
                if current_stocks
                else np.nan,
                "window_seconds": window_seconds,
            }
        )
    return pd.DataFrame(rows)


def values_equal(left, right):
    left_missing = pd.isna(left)
    right_missing = pd.isna(right)
    if bool(left_missing) and bool(right_missing):
        return True
    if bool(left_missing) or bool(right_missing):
        return False
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return str(left) == str(right)


def format_value(value):
    if pd.isna(value):
        return ""
    return str(value)


def build_state_and_gap_events(events, state_columns):
    gap_rows = []
    state_rows = []
    previous_by_stock = {}
    for row in events.sort_values(["time_seconds", "clock"], kind="stable").itertuples(index=False):
        stock_id = int(row.stock_id)
        previous = previous_by_stock.get(stock_id)
        if previous is not None:
            gap_rows.append(
                {
                    "stock_id": stock_id,
                    "previous_snapshot_index": previous["snapshot_index"],
                    "snapshot_index": int(row.snapshot_index),
                    "previous_time": previous["time"],
                    "time": row.time,
                    "previous_time_seconds": previous["time_seconds"],
                    "time_seconds": float(row.time_seconds),
                    "appearance_gap_seconds": float(row.time_seconds - previous["time_seconds"]),
                    "snapshot_gap_count": int(row.snapshot_index - previous["snapshot_index"]),
                    "previous_clock": previous["clock"],
                    "clock": int(row.clock),
                    "appearance_gap_clock": int(row.clock - previous["clock"]),
                }
            )
            if state_columns:
                changed_columns = [
                    column
                    for column in state_columns
                    if not values_equal(previous[column], getattr(row, column))
                ]
                changed = bool(changed_columns)
            else:
                changed_columns = []
                changed = pd.NA
            state_row = {
                "stock_id": stock_id,
                "previous_snapshot_index": previous["snapshot_index"],
                "snapshot_index": int(row.snapshot_index),
                "previous_time": previous["time"],
                "time": row.time,
                "clock": int(row.clock),
                "state_changed": changed,
                "changed_columns": ",".join(changed_columns),
            }
            for column in state_columns:
                state_row[f"previous_{column}"] = format_value(previous[column])
                state_row[f"current_{column}"] = format_value(getattr(row, column))
            state_rows.append(state_row)
        previous_by_stock[stock_id] = {
            column: getattr(row, column) for column in ["snapshot_index", "time", "time_seconds", "clock"] + list(state_columns)
        }
    gap_columns = [
        "stock_id",
        "previous_snapshot_index",
        "snapshot_index",
        "previous_time",
        "time",
        "previous_time_seconds",
        "time_seconds",
        "appearance_gap_seconds",
        "snapshot_gap_count",
        "previous_clock",
        "clock",
        "appearance_gap_clock",
    ]
    state_columns_for_output = [
        "stock_id",
        "previous_snapshot_index",
        "snapshot_index",
        "previous_time",
        "time",
        "clock",
        "state_changed",
        "changed_columns",
    ]
    for column in state_columns:
        state_columns_for_output.extend([f"previous_{column}", f"current_{column}"])
    return (
        pd.DataFrame(gap_rows, columns=gap_columns),
        pd.DataFrame(state_rows, columns=state_columns_for_output),
    )


def add_state_counts(window_summary, state_events, state_columns):
    if not state_columns:
        window_summary["state_changed_count"] = np.nan
        window_summary["state_change_rate"] = np.nan
        window_summary["state_fields_available"] = False
        return window_summary
    changed = state_events.loc[state_events["state_changed"].eq(True)]
    counts = changed.groupby("snapshot_index").size().rename("state_changed_count")
    window_summary = window_summary.join(counts, on="snapshot_index")
    window_summary["state_changed_count"] = window_summary["state_changed_count"].fillna(0).astype(int)
    window_summary["state_change_rate"] = (
        window_summary["state_changed_count"] / window_summary["current_stock_count"]
    )
    window_summary["state_fields_available"] = True
    return window_summary


def plot_cadence_and_size(summary, out, window_seconds):
    x = summary["snapshot_index"].to_numpy()
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    axes[0].plot(x, summary["inter_snapshot_gap_seconds"], marker=".", linewidth=0.8, color="#4c78a8")
    axes[0].axhline(window_seconds, color="#e45756", linestyle="--", label=f"target window = {window_seconds:g}s")
    axes[0].set_ylabel("seconds")
    axes[0].set_title("Snapshot cadence")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(x, summary["stock_count"], linewidth=0.9, color="#59a14f")
    axes[1].set_xlabel("snapshot index")
    axes[1].set_ylabel("stocks per snapshot")
    axes[1].set_title("Number of stocks sent in each snapshot")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "snapshot_cadence_and_size.png", dpi=180)
    plt.close(fig)


def plot_arrival_distributions(events, summary, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    offsets = events["arrival_offset_clock"].to_numpy()
    axes[0].hist(offsets, bins=80, color="#4c78a8", alpha=0.85)
    axes[0].set_xlabel("arrival offset from snapshot first (clock units)")
    axes[0].set_ylabel("stock arrivals")
    axes[0].set_title("All within-snapshot arrival offsets")

    normalized = events["normalized_arrival"].clip(0, 1).to_numpy()
    axes[1].hist(normalized, bins=50, color="#f28e2b", alpha=0.85)
    axes[1].set_xlabel("normalized arrival within snapshot")
    axes[1].set_ylabel("stock arrivals")
    axes[1].set_title("Relative position inside each snapshot")

    duration = summary["duration_clock"].to_numpy()
    axes[2].hist(duration, bins=50, color="#59a14f", alpha=0.85)
    axes[2].set_xlabel("snapshot duration (clock units)")
    axes[2].set_ylabel("snapshots")
    axes[2].set_title("Within-snapshot duration")
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "arrival_time_distributions.png", dpi=180)
    plt.close(fig)


def plot_window_analysis(window_summary, out, window_seconds):
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    x = window_summary["snapshot_index"].to_numpy()
    axes[0].plot(x, window_summary["current_stock_count"], label="current snapshot", color="#4c78a8")
    axes[0].plot(
        x,
        window_summary["previous_window_union_count"],
        label=f"union in previous {window_seconds:g}s",
        color="#f28e2b",
    )
    axes[0].plot(
        x,
        window_summary["new_vs_previous_window_count"],
        label="new vs previous window",
        color="#e45756",
    )
    axes[0].set_ylabel("stock count")
    axes[0].set_title("Current snapshot versus the preceding time window")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        x,
        window_summary["current_in_previous_window_rate"],
        label="current already seen in window",
        color="#59a14f",
    )
    axes[1].plot(
        x,
        window_summary["new_vs_previous_window_rate"],
        label="new share",
        color="#e15759",
    )
    if window_summary["state_fields_available"].any():
        axes[1].plot(
            x,
            window_summary["state_change_rate"],
            label="state changed since previous appearance",
            color="#b279a2",
        )
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_xlabel("snapshot index")
    axes[1].set_ylabel("rate")
    axes[1].set_title("Overlap and observable state-change rates")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "rolling_three_second_update_analysis.png", dpi=180)
    plt.close(fig)


def write_run_summary(
    out,
    csv_path,
    session,
    window_seconds,
    data,
    snapshot_summary,
    arrival_events,
    window_summary,
    state_columns,
):
    gaps = snapshot_summary["inter_snapshot_gap_seconds"].dropna()
    summary = {
        "csv": str(csv_path),
        "session": session,
        "window_seconds": window_seconds,
        "state_columns_available": ",".join(state_columns),
        "snapshot_count": len(snapshot_summary),
        "stock_universe_count": int(data["stock_id"].nunique()),
        "arrival_event_count": len(arrival_events),
        "mean_stock_count": snapshot_summary["stock_count"].mean(),
        "median_stock_count": snapshot_summary["stock_count"].median(),
        "min_stock_count": snapshot_summary["stock_count"].min(),
        "max_stock_count": snapshot_summary["stock_count"].max(),
        "mean_inter_snapshot_gap_seconds": gaps.mean() if len(gaps) else np.nan,
        "median_inter_snapshot_gap_seconds": gaps.median() if len(gaps) else np.nan,
        "p10_inter_snapshot_gap_seconds": gaps.quantile(0.10) if len(gaps) else np.nan,
        "p90_inter_snapshot_gap_seconds": gaps.quantile(0.90) if len(gaps) else np.nan,
        "within_window_gap_rate": snapshot_summary["within_window_gap"].dropna().mean(),
        "mean_current_in_previous_window_rate": window_summary[
            "current_in_previous_window_rate"
        ].mean(),
        "mean_new_vs_previous_window_rate": window_summary["new_vs_previous_window_rate"].mean(),
        "state_change_analysis_available": bool(state_columns),
    }
    if state_columns:
        summary["total_state_changed_events"] = int(window_summary["state_changed_count"].sum())
        summary["mean_state_change_rate"] = window_summary["state_change_rate"].mean()
    else:
        summary["total_state_changed_events"] = np.nan
        summary["mean_state_change_rate"] = np.nan
    pd.DataFrame([summary]).to_csv(out / "run_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/2.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--window-seconds", type=float, default=3.0)
    parser.add_argument("--out", type=Path, default=Path("results_snapshot_logic"))
    args = parser.parse_args()
    if args.window_seconds <= 0:
        parser.error("--window-seconds must be positive")

    try:
        data, state_columns = read_data(args.csv, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    snapshot_summary, arrival_events = build_snapshot_tables(data, args.window_seconds)
    window_summary = build_window_summary(snapshot_summary, arrival_events, args.window_seconds)
    gap_events, state_events = build_state_and_gap_events(arrival_events, state_columns)
    window_summary = add_state_counts(window_summary, state_events, state_columns)

    out = args.out / args.csv.stem / "39_snapshot_sending_logic_analysis" / args.session
    out.mkdir(parents=True, exist_ok=True)
    snapshot_summary.to_csv(out / "snapshot_summary.csv", index=False)
    arrival_events.to_csv(out / "snapshot_arrival_events.csv", index=False)
    window_summary.to_csv(out / "snapshot_three_second_window_summary.csv", index=False)
    gap_events.to_csv(out / "stock_appearance_gap_events.csv", index=False)
    state_events.to_csv(out / "state_change_events.csv", index=False)
    plot_cadence_and_size(snapshot_summary, out, args.window_seconds)
    plot_arrival_distributions(arrival_events, snapshot_summary, out)
    plot_window_analysis(window_summary, out, args.window_seconds)
    write_run_summary(
        out,
        args.csv,
        args.session,
        args.window_seconds,
        data,
        snapshot_summary,
        arrival_events,
        window_summary,
        state_columns,
    )

    gaps = snapshot_summary["inter_snapshot_gap_seconds"].dropna()
    print(f"Session: {args.session} | snapshots: {len(snapshot_summary):,}")
    print(f"Stocks in universe: {data['stock_id'].nunique():,}")
    print(f"State columns: {', '.join(state_columns) if state_columns else 'none'}")
    if len(gaps):
        print(
            "Inter-snapshot gap seconds: "
            f"mean={gaps.mean():.4f}, median={gaps.median():.4f}, "
            f"p10={gaps.quantile(0.10):.4f}, p90={gaps.quantile(0.90):.4f}"
        )
    print(
        "Previous-window overlap: "
        f"mean={window_summary['current_in_previous_window_rate'].mean():.4f}, "
        f"new share mean={window_summary['new_vs_previous_window_rate'].mean():.4f}"
    )
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
