"""Analyze Shanghai arrival-time patterns by stock-code prefix.

The default prefix width is three digits, so 601xxx, 602xxx and 603xxx are
analyzed separately. Event time is used to define three-second cycles and
millisecond slots. When clock is present, the script also compares the first
arrival of each prefix within every cycle and within every exact native time.

The input is streamed. A temporary SQLite table keeps one aggregate row per
stock and three-second cycle, so the full raw file is not retained in memory.
"""

import argparse
import csv
import importlib
import sqlite3
import tempfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = importlib.import_module("56_shanghai_second_phase_groups")
NS_PER_MILLISECOND = 1_000_000
MILLISECONDS_PER_SECOND = 1_000


def add_csv_rows(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_prefix(stock_id, prefix_digits):
    if not 1 <= prefix_digits <= 6:
        raise ValueError("--prefix-digits must be between 1 and 6")
    text = f"{int(stock_id):06d}"
    return text[:prefix_digits]


def sql_upsert_stock_rows(connection, rows, has_clock):
    if has_clock:
        query = """
            INSERT INTO stock_cycles(
                cycle_id, stock_id, prefix, row_count, first_event_ns,
                last_event_ns, first_clock, last_clock
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cycle_id, stock_id) DO UPDATE SET
                row_count = stock_cycles.row_count + excluded.row_count,
                first_event_ns = MIN(stock_cycles.first_event_ns, excluded.first_event_ns),
                last_event_ns = MAX(stock_cycles.last_event_ns, excluded.last_event_ns),
                first_clock = MIN(stock_cycles.first_clock, excluded.first_clock),
                last_clock = MAX(stock_cycles.last_clock, excluded.last_clock)
        """
    else:
        query = """
            INSERT INTO stock_cycles(
                cycle_id, stock_id, prefix, row_count, first_event_ns,
                last_event_ns, first_clock, last_clock
            ) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL)
            ON CONFLICT(cycle_id, stock_id) DO UPDATE SET
                row_count = stock_cycles.row_count + excluded.row_count,
                first_event_ns = MIN(stock_cycles.first_event_ns, excluded.first_event_ns),
                last_event_ns = MAX(stock_cycles.last_event_ns, excluded.last_event_ns)
        """
    connection.executemany(query, rows)


def sql_upsert_native_rows(connection, rows, has_clock):
    if has_clock:
        query = """
            INSERT INTO native_prefix(
                event_ns, prefix, row_count, first_clock, last_clock
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(event_ns, prefix) DO UPDATE SET
                row_count = native_prefix.row_count + excluded.row_count,
                first_clock = MIN(native_prefix.first_clock, excluded.first_clock),
                last_clock = MAX(native_prefix.last_clock, excluded.last_clock)
        """
    else:
        query = """
            INSERT INTO native_prefix(
                event_ns, prefix, row_count, first_clock, last_clock
            ) VALUES (?, ?, ?, NULL, NULL)
            ON CONFLICT(event_ns, prefix) DO UPDATE SET
                row_count = native_prefix.row_count + excluded.row_count
        """
    connection.executemany(query, rows)


def aggregate(
    path,
    session,
    anchor_ns,
    period_seconds,
    prefix_digits,
    clock_units_per_second,
    chunk_size,
    out,
):
    header = pd.read_csv(path, nrows=0)
    required = {"stock_id", "time"}
    missing = required.difference(header.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    has_clock = "clock" in header.columns
    usecols = ["stock_id", "time"] + (["clock"] if has_clock else [])
    period_ns = period_seconds * BASE.NS_PER_SECOND
    row_count = 0
    prefix_rows = Counter()
    prefix_stocks = defaultdict(set)
    prefix_phase_rows = Counter()
    prefix_millisecond_rows = Counter()

    with tempfile.TemporaryDirectory(prefix="stock-prefix-", dir=out) as temp:
        connection = sqlite3.connect(Path(temp) / "prefix.sqlite")
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute(
            """
            CREATE TABLE stock_cycles(
                cycle_id INTEGER NOT NULL,
                stock_id INTEGER NOT NULL,
                prefix TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                first_event_ns INTEGER NOT NULL,
                last_event_ns INTEGER NOT NULL,
                first_clock INTEGER,
                last_clock INTEGER,
                PRIMARY KEY(cycle_id, stock_id)
            ) WITHOUT ROWID
            """
        )
        connection.execute(
            """
            CREATE TABLE native_prefix(
                event_ns INTEGER NOT NULL,
                prefix TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                first_clock INTEGER,
                last_clock INTEGER,
                PRIMARY KEY(event_ns, prefix)
            ) WITHOUT ROWID
            """
        )

        reader = pd.read_csv(
            path,
            usecols=usecols,
            dtype={
                "stock_id": "int64",
                "time": "string",
                **({"clock": "int64"} if has_clock else {}),
            },
            chunksize=chunk_size,
        )
        for chunk_number, chunk in enumerate(reader, start=1):
            if chunk[["stock_id", "time"]].isna().any().any():
                raise ValueError(f"Missing stock_id or time in CSV chunk {chunk_number}")
            if has_clock and chunk["clock"].isna().any():
                raise ValueError(f"Missing clock in CSV chunk {chunk_number}")

            event_ns = chunk["time"].map(BASE.parse_time_ns).astype("int64")
            keep = event_ns.map(lambda value: BASE.keep_session(value, session))
            chunk = chunk.loc[keep].copy()
            event_ns = event_ns.loc[keep]
            if chunk.empty:
                continue

            stocks = chunk["stock_id"].to_numpy(dtype=np.int64)
            event_values = event_ns.to_numpy(dtype=np.int64)
            relative_ns = event_values - anchor_ns
            cycle_ids = np.floor_divide(relative_ns, period_ns)
            phase = np.floor_divide(relative_ns, BASE.NS_PER_SECOND) % period_seconds
            millisecond = (
                np.floor_divide(event_values, NS_PER_MILLISECOND)
                % MILLISECONDS_PER_SECOND
            )
            prefixes = np.array(
                [format_prefix(stock, prefix_digits) for stock in stocks],
                dtype=object,
            )
            frame = pd.DataFrame(
                {
                    "cycle_id": cycle_ids,
                    "stock_id": stocks,
                    "prefix": prefixes,
                    "event_ns": event_values,
                    "phase": phase,
                    "millisecond": millisecond,
                }
            )
            if has_clock:
                frame["clock"] = chunk["clock"].to_numpy(dtype=np.int64)
            row_count += len(frame)

            for prefix, group in frame.groupby("prefix", sort=False, observed=True):
                prefix = str(prefix)
                prefix_rows[prefix] += len(group)
                prefix_stocks[prefix].update(group["stock_id"].unique().tolist())
            for key, count in (
                frame.groupby(["prefix", "phase"], sort=False, observed=True)
                .size()
                .items()
            ):
                prefix_phase_rows[(str(key[0]), int(key[1]))] += int(count)
            for key, count in (
                frame.groupby(["prefix", "phase", "millisecond"], sort=False, observed=True)
                .size()
                .items()
            ):
                prefix_millisecond_rows[
                    (str(key[0]), int(key[1]), int(key[2]))
                ] += int(count)

            stock_keys = ["cycle_id", "stock_id", "prefix"]
            stock_agg_spec = {
                "row_count": ("stock_id", "size"),
                "first_event_ns": ("event_ns", "min"),
                "last_event_ns": ("event_ns", "max"),
            }
            if has_clock:
                stock_agg_spec["first_clock"] = ("clock", "min")
                stock_agg_spec["last_clock"] = ("clock", "max")
            stock_aggregates = (
                frame.groupby(stock_keys, sort=False, observed=True)
                .agg(**stock_agg_spec)
                .reset_index()
            )
            stock_rows = []
            for row in stock_aggregates.itertuples(index=False):
                values = row._asdict()
                stock_rows.append(
                    (
                        int(values["cycle_id"]),
                        int(values["stock_id"]),
                        str(values["prefix"]),
                        int(values["row_count"]),
                        int(values["first_event_ns"]),
                        int(values["last_event_ns"]),
                        *((
                            int(values["first_clock"]),
                            int(values["last_clock"]),
                        ) if has_clock else ()),
                    )
                )
            sql_upsert_stock_rows(connection, stock_rows, has_clock)

            native_agg_spec = {"row_count": ("prefix", "size")}
            if has_clock:
                native_agg_spec["first_clock"] = ("clock", "min")
                native_agg_spec["last_clock"] = ("clock", "max")
            native_aggregates = (
                frame.groupby(["event_ns", "prefix"], sort=False, observed=True)
                .agg(**native_agg_spec)
                .reset_index()
            )
            native_rows = []
            for row in native_aggregates.itertuples(index=False):
                values = row._asdict()
                native_rows.append(
                    (
                        int(values["event_ns"]),
                        str(values["prefix"]),
                        int(values["row_count"]),
                        *((
                            int(values["first_clock"]),
                            int(values["last_clock"]),
                        ) if has_clock else ()),
                    )
                )
            sql_upsert_native_rows(connection, native_rows, has_clock)
            connection.commit()

        if not row_count:
            raise ValueError(f"No rows found for session {session}")

        cycle_df = pd.read_sql_query(
            """
            SELECT cycle_id, prefix, SUM(row_count) AS record_count,
                   COUNT(*) AS unique_stock_count,
                   MIN(first_event_ns) AS first_event_ns,
                   MAX(last_event_ns) AS last_event_ns,
                   MIN(first_clock) AS first_clock,
                   MAX(last_clock) AS last_clock
            FROM stock_cycles
            GROUP BY cycle_id, prefix
            ORDER BY cycle_id, prefix
            """,
            connection,
        )
        native_df = pd.read_sql_query(
            """
            SELECT event_ns, prefix, row_count, first_clock, last_clock
            FROM native_prefix
            ORDER BY event_ns, prefix
            """,
            connection,
        )
        stock_cycle_count = pd.read_sql_query(
            "SELECT prefix, COUNT(*) AS unique_stock_cycle_count "
            "FROM stock_cycles GROUP BY prefix",
            connection,
        )
        connection.close()

    cycle_df["prefix"] = cycle_df["prefix"].astype(str)
    native_df["prefix"] = native_df["prefix"].astype(str)
    cycle_df["cycle_id"] = cycle_df["cycle_id"].astype(int)
    native_df["event_ns"] = native_df["event_ns"].astype(np.int64)

    cycle_global_clock = {}
    if has_clock:
        cycle_global_clock = (
            cycle_df.groupby("cycle_id", sort=False)["first_clock"].min().to_dict()
        )
    cycle_summary = []
    for row in cycle_df.itertuples(index=False):
        record = {
            "cycle_id": int(row.cycle_id),
            "cycle_start": BASE.format_time_ns(
                anchor_ns + int(row.cycle_id) * period_ns
            ),
            "prefix": str(row.prefix),
            "record_count": int(row.record_count),
            "unique_stock_count": int(row.unique_stock_count),
            "first_event_time": BASE.format_time_ns(int(row.first_event_ns)),
            "last_event_time": BASE.format_time_ns(int(row.last_event_ns)),
            "first_clock": "" if pd.isna(row.first_clock) else int(row.first_clock),
            "last_clock": "" if pd.isna(row.last_clock) else int(row.last_clock),
            "first_clock_offset": "",
            "last_clock_offset": "",
            "first_clock_offset_seconds": "",
            "last_clock_offset_seconds": "",
            "first_arrival_rank": "",
        }
        if has_clock and not pd.isna(row.first_clock):
            base_clock = int(cycle_global_clock[int(row.cycle_id)])
            record["first_clock_offset"] = int(row.first_clock) - base_clock
            record["last_clock_offset"] = int(row.last_clock) - base_clock
            record["first_clock_offset_seconds"] = (
                record["first_clock_offset"] / clock_units_per_second
            )
            record["last_clock_offset_seconds"] = (
                record["last_clock_offset"] / clock_units_per_second
            )
        cycle_summary.append(record)

    if has_clock:
        by_cycle = defaultdict(list)
        for row in cycle_summary:
            if row["first_clock"] != "":
                by_cycle[row["cycle_id"]].append(row)
        for rows in by_cycle.values():
            rows.sort(key=lambda row: (row["first_clock"], row["prefix"]))
            for rank, row in enumerate(rows, start=1):
                row["first_arrival_rank"] = rank

    def pair_order_summary(frame, time_column, event_label):
        summary = defaultdict(Counter)
        events = []
        for event_value, group in frame.groupby(time_column, sort=True, observed=True):
            if len(group) < 2 or not has_clock:
                continue
            first = {
                str(row.prefix): int(row.first_clock)
                for row in group.itertuples(index=False)
            }
            for prefix_a, prefix_b in combinations(sorted(first), 2):
                clock_a = first[prefix_a]
                clock_b = first[prefix_b]
                key = (prefix_a, prefix_b)
                stats = summary[key]
                stats["tested"] += 1
                if clock_a < clock_b:
                    direction = f"{prefix_a}_first"
                    stats["a_first"] += 1
                elif clock_b < clock_a:
                    direction = f"{prefix_b}_first"
                    stats["b_first"] += 1
                else:
                    direction = "tie"
                    stats["ties"] += 1
                event_time = (
                    BASE.format_time_ns(anchor_ns + int(event_value) * period_ns)
                    if time_column == "cycle_id"
                    else BASE.format_time_ns(int(event_value))
                )
                events.append(
                    {
                        event_label: int(event_value),
                        "event_time": event_time,
                        "prefix_a": prefix_a,
                        "prefix_b": prefix_b,
                        "clock_a": clock_a,
                        "clock_b": clock_b,
                        "direction": direction,
                    }
                )
        rows = []
        for (prefix_a, prefix_b), stats in sorted(summary.items()):
            reversal = bool(stats["a_first"] and stats["b_first"])
            rows.append(
                {
                    "prefix_a": prefix_a,
                    "prefix_b": prefix_b,
                    "tested_event_count": stats["tested"],
                    "a_first_count": stats["a_first"],
                    "b_first_count": stats["b_first"],
                    "tie_count": stats["ties"],
                    "reversal_count": int(reversal),
                    "stable_order": not reversal,
                    "dominant_order": (
                        f"{prefix_a}_first"
                        if stats["a_first"] > stats["b_first"]
                        else f"{prefix_b}_first"
                        if stats["b_first"] > stats["a_first"]
                        else "tie_or_equal"
                    ),
                }
            )
        return rows, events

    cycle_order_summary, cycle_order_events = pair_order_summary(
        cycle_df, "cycle_id", "cycle_id"
    )
    native_order_summary, native_order_events = pair_order_summary(
        native_df, "event_ns", "event_ns"
    )

    native_df["millisecond_slot"] = (
        np.floor_divide(native_df["event_ns"], NS_PER_MILLISECOND)
        % MILLISECONDS_PER_SECOND
    ).astype(int)
    native_df["phase"] = (
        np.floor_divide(native_df["event_ns"] - anchor_ns, BASE.NS_PER_SECOND)
        % period_seconds
    ).astype(int)
    native_slot = (
        native_df.groupby(["prefix", "phase", "millisecond_slot"], sort=True)
        .agg(
            unique_native_time_count=("event_ns", "nunique"),
            native_time_first=("event_ns", "min"),
            native_time_last=("event_ns", "max"),
        )
        .reset_index()
    )
    slot_rows = pd.DataFrame(
        [
            {
                "prefix": prefix,
                "phase": phase,
                "millisecond_slot": millisecond,
                "record_count": count,
            }
            for (prefix, phase, millisecond), count in prefix_millisecond_rows.items()
        ]
    )
    if slot_rows.empty:
        slot_summary = native_slot
        slot_summary["record_count"] = 0
    else:
        slot_summary = slot_rows.merge(
            native_slot,
            on=["prefix", "phase", "millisecond_slot"],
            how="outer",
        ).fillna({"record_count": 0, "unique_native_time_count": 0})
    slot_summary["record_count"] = slot_summary["record_count"].astype(int)
    slot_summary["unique_native_time_count"] = slot_summary[
        "unique_native_time_count"
    ].astype(int)
    slot_summary["first_time"] = slot_summary["native_time_first"].map(
        lambda value: BASE.format_time_ns(value) if pd.notna(value) else ""
    )
    slot_summary["last_time"] = slot_summary["native_time_last"].map(
        lambda value: BASE.format_time_ns(value) if pd.notna(value) else ""
    )
    slot_summary = slot_summary.drop(
        columns=["native_time_first", "native_time_last"]
    ).sort_values(["prefix", "phase", "millisecond_slot"])

    cycle_prefix = cycle_df.groupby("prefix", sort=True)
    native_prefix = native_df.groupby("prefix", sort=True)
    stock_cycle_count["prefix"] = stock_cycle_count["prefix"].astype(str)
    stock_cycle_count = stock_cycle_count.set_index("prefix")[
        "unique_stock_cycle_count"
    ]
    prefixes = sorted(set(prefix_rows) | set(cycle_df["prefix"]) | set(native_df["prefix"]))
    prefix_summary = []
    for prefix in prefixes:
        native_group = native_prefix.get_group(prefix)
        cycles_group = cycle_prefix.get_group(prefix)
        phase_values = [
            prefix_phase_rows[(prefix, phase)] for phase in range(period_seconds)
        ]
        milliseconds = Counter(
            {
                millisecond: count
                for (group_prefix, phase, millisecond), count in prefix_millisecond_rows.items()
                if group_prefix == prefix
            }
        )
        modal = ",".join(
            f"{millisecond}:{count}"
            for millisecond, count in milliseconds.most_common(5)
        )
        row = {
            "prefix": prefix,
            "row_count": int(prefix_rows[prefix]),
            "unique_stock_count": len(prefix_stocks[prefix]),
            "unique_native_time_count": int(native_group["event_ns"].nunique()),
            "unique_cycle_count": int(cycles_group["cycle_id"].nunique()),
            "unique_stock_cycle_count": int(stock_cycle_count.get(prefix, 0)),
            "first_event_time": BASE.format_time_ns(int(native_group["event_ns"].min())),
            "last_event_time": BASE.format_time_ns(int(native_group["event_ns"].max())),
            "observed_millisecond_slot_count": len(milliseconds),
            "modal_millisecond_slots": modal,
        }
        for phase, count in enumerate(phase_values):
            row[f"phase{phase}_row_count"] = int(count)
        if has_clock:
            row["first_clock"] = int(cycles_group["first_clock"].min())
            row["last_clock"] = int(cycles_group["last_clock"].max())
            row["clock_span"] = row["last_clock"] - row["first_clock"]
        else:
            row["first_clock"] = ""
            row["last_clock"] = ""
            row["clock_span"] = ""
        prefix_summary.append(row)

    run_summary = {
        "input": str(path),
        "session": session,
        "anchor": BASE.format_time_ns(anchor_ns),
        "period_seconds": period_seconds,
        "prefix_digits": prefix_digits,
        "clock_present": has_clock,
        "clock_units_per_second": clock_units_per_second if has_clock else "",
        "row_count": row_count,
        "prefix_count": len(prefixes),
        "cycle_count": int(cycle_df["cycle_id"].nunique()),
        "native_time_count": int(native_df["event_ns"].nunique()),
        "cycle_prefix_order_pair_count": len(cycle_order_summary),
        "native_time_prefix_order_pair_count": len(native_order_summary),
    }
    return {
        "prefix_summary": prefix_summary,
        "cycle_summary": cycle_summary,
        "slot_summary": slot_summary.to_dict("records"),
        "cycle_order_summary": cycle_order_summary,
        "cycle_order_events": cycle_order_events,
        "native_order_summary": native_order_summary,
        "native_order_events": native_order_events,
        "run_summary": [run_summary],
    }


def write_plots(result, out):
    prefix = pd.DataFrame(result["prefix_summary"])
    slots = pd.DataFrame(result["slot_summary"])
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)
    if not prefix.empty:
        phases = [
            column for column in prefix.columns if column.startswith("phase")
            and column.endswith("_row_count")
        ]
        x = np.arange(len(prefix))
        bottom = np.zeros(len(prefix))
        for column in phases:
            values = prefix[column].to_numpy(dtype=float)
            axes[0].bar(x, values, bottom=bottom, label=column, width=0.7)
            bottom += values
        axes[0].set_xticks(x, prefix["prefix"].tolist())
        axes[0].set(
            title="Rows by stock-code prefix and second phase",
            xlabel="Stock-code prefix",
            ylabel="Rows",
        )
        axes[0].legend()
    if not slots.empty:
        pivot = slots.pivot_table(
            index="prefix",
            columns="millisecond_slot",
            values="record_count",
            aggfunc="sum",
            fill_value=0,
        )
        axes[1].imshow(
            np.log1p(pivot.to_numpy(dtype=float)),
            aspect="auto",
            interpolation="nearest",
            cmap="viridis",
        )
        axes[1].set(
            title="Log row count by prefix and millisecond slot",
            xlabel="Observed millisecond-slot columns",
            ylabel="Stock-code prefix",
        )
        axes[1].set_yticks(np.arange(len(pivot.index)), pivot.index.tolist())
    fig.savefig(out / "stock_prefix_arrival_patterns.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("../data/3.csv"))
    parser.add_argument(
        "--session", choices=("continuous", "am", "pm", "all"), default="continuous"
    )
    parser.add_argument("--anchor", default="09:30:00")
    parser.add_argument("--period-seconds", type=int, default=3)
    parser.add_argument("--prefix-digits", type=int, default=3)
    parser.add_argument("--clock-units-per-second", type=float, default=1_000_000)
    parser.add_argument("--chunk-size", type=int, default=250_000)
    parser.add_argument(
        "--out", type=Path, default=Path("results/shanghai_stock_prefix_arrival")
    )
    args = parser.parse_args()
    if args.period_seconds <= 0:
        raise ValueError("--period-seconds must be positive")
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    result = aggregate(
        args.csv,
        args.session,
        BASE.parse_time_ns(args.anchor),
        args.period_seconds,
        args.prefix_digits,
        args.clock_units_per_second,
        args.chunk_size,
        args.out,
    )

    add_csv_rows(
        args.out / "prefix_summary.csv",
        list(result["prefix_summary"][0]),
        result["prefix_summary"],
    )
    add_csv_rows(
        args.out / "prefix_cycle_summary.csv",
        list(result["cycle_summary"][0]),
        result["cycle_summary"],
    )
    add_csv_rows(
        args.out / "prefix_time_slot_summary.csv",
        list(result["slot_summary"][0]),
        result["slot_summary"],
    )
    add_csv_rows(
        args.out / "prefix_cycle_order_summary.csv",
        list(result["cycle_order_summary"][0])
        if result["cycle_order_summary"]
        else [
            "prefix_a",
            "prefix_b",
            "tested_event_count",
            "a_first_count",
            "b_first_count",
            "tie_count",
            "reversal_count",
            "stable_order",
            "dominant_order",
        ],
        result["cycle_order_summary"],
    )
    add_csv_rows(
        args.out / "prefix_cycle_order_events.csv",
        [
            "cycle_id",
            "event_time",
            "prefix_a",
            "prefix_b",
            "clock_a",
            "clock_b",
            "direction",
        ],
        result["cycle_order_events"],
    )
    add_csv_rows(
        args.out / "prefix_native_time_order_summary.csv",
        list(result["native_order_summary"][0])
        if result["native_order_summary"]
        else [
            "prefix_a",
            "prefix_b",
            "tested_event_count",
            "a_first_count",
            "b_first_count",
            "tie_count",
            "reversal_count",
            "stable_order",
            "dominant_order",
        ],
        result["native_order_summary"],
    )
    add_csv_rows(
        args.out / "prefix_native_time_order_events.csv",
        [
            "event_ns",
            "event_time",
            "prefix_a",
            "prefix_b",
            "clock_a",
            "clock_b",
            "direction",
        ],
        result["native_order_events"],
    )
    add_csv_rows(
        args.out / "run_summary.csv",
        list(result["run_summary"][0]),
        result["run_summary"],
    )
    write_plots(result, args.out)

    summary = result["run_summary"][0]
    print(f"Rows: {summary['row_count']}")
    print(f"Prefixes: {summary['prefix_count']}")
    print(f"Cycles: {summary['cycle_count']}")
    print(f"Native times: {summary['native_time_count']}")
    print("Prefix summary:")
    for row in result["prefix_summary"]:
        print(
            f"  {row['prefix']}: stocks={row['unique_stock_count']}, "
            f"rows={row['row_count']}, cycles={row['unique_cycle_count']}, "
            f"modal_ms={row['modal_millisecond_slots']}"
        )
    if summary["clock_present"]:
        print("Cycle prefix order:")
        for row in result["cycle_order_summary"]:
            print(
                f"  {row['prefix_a']} vs {row['prefix_b']}: "
                f"a_first={row['a_first_count']}, "
                f"b_first={row['b_first_count']}, "
                f"reversal={row['reversal_count']}"
            )
    else:
        print("Clock column not found, order comparisons were skipped.")
    print(f"Output: {args.out}")


if __name__ == "__main__":
    main()
