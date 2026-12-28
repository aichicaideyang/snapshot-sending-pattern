"""Test fixed stock groups defined by the millisecond part of time.

The exact millisecond slot is the three-digit value after the seconds field.
For example, 09:30:00.720 and 09:30:00.920 are different slots. Records are
also assigned to a three-second cycle so that a stock can be checked across
repeated cycles without relying on CSV row order.

The default uses one-millisecond slots. The --millisecond-bucket-ms option can
group nearby millisecond values when an exploratory coarser scan is useful.
"""

import argparse
import csv
import importlib
import sqlite3
import tempfile
from collections import Counter, defaultdict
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


def aggregate(
    path,
    session,
    anchor_ns,
    period_seconds,
    millisecond_bucket_ms,
    chunk_size,
    out,
):
    header = pd.read_csv(path, nrows=0)
    required = {"stock_id", "time"}
    missing = required.difference(header.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    if not 1 <= millisecond_bucket_ms <= MILLISECONDS_PER_SECOND:
        raise ValueError("--millisecond-bucket-ms must be between 1 and 1000")
    if MILLISECONDS_PER_SECOND % millisecond_bucket_ms:
        raise ValueError(
            "--millisecond-bucket-ms must divide 1000 for unambiguous slot labels"
        )

    period_ns = period_seconds * BASE.NS_PER_SECOND
    slot_count = MILLISECONDS_PER_SECOND // millisecond_bucket_ms
    slot_rows = np.zeros(slot_count, dtype=np.int64)
    slot_stocks = [set() for _ in range(slot_count)]
    stock_ids = set()
    first_time = {}
    last_time = {}
    row_count = 0

    with tempfile.TemporaryDirectory(prefix="millisecond-slot-", dir=out) as temp:
        connection = sqlite3.connect(Path(temp) / "observations.sqlite")
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute(
            """
            CREATE TABLE observations (
                cycle_id INTEGER NOT NULL,
                slot_id INTEGER NOT NULL,
                stock_id INTEGER NOT NULL,
                PRIMARY KEY (cycle_id, slot_id, stock_id)
            ) WITHOUT ROWID
            """
        )

        reader = pd.read_csv(
            path,
            usecols=["stock_id", "time"],
            dtype={"stock_id": "int64", "time": "string"},
            chunksize=chunk_size,
        )
        for chunk_number, chunk in enumerate(reader, start=1):
            if chunk[["stock_id", "time"]].isna().any().any():
                raise ValueError(f"Missing stock_id or time in CSV chunk {chunk_number}")

            event_ns = chunk["time"].map(BASE.parse_time_ns).astype("int64")
            keep = event_ns.map(lambda value: BASE.keep_session(value, session))
            chunk = chunk.loc[keep].copy()
            event_ns = event_ns.loc[keep]
            if chunk.empty:
                continue

            relative_ns = event_ns.to_numpy(dtype=np.int64) - anchor_ns
            cycle_id = np.floor_divide(relative_ns, period_ns)
            millisecond = (
                np.floor_divide(event_ns.to_numpy(dtype=np.int64), NS_PER_MILLISECOND)
                % MILLISECONDS_PER_SECOND
            )
            slot_id = np.floor_divide(millisecond, millisecond_bucket_ms)
            stocks = chunk["stock_id"].to_numpy(dtype=np.int64)
            times = event_ns.to_numpy(dtype=np.int64)
            row_count += len(chunk)
            slot_rows += np.bincount(slot_id, minlength=slot_count)

            for stock, event_time, slot in zip(stocks, times, slot_id):
                stock = int(stock)
                event_time = int(event_time)
                slot = int(slot)
                stock_ids.add(stock)
                slot_stocks[slot].add(stock)
                first_time[stock] = min(first_time.get(stock, event_time), event_time)
                last_time[stock] = max(last_time.get(stock, event_time), event_time)

            unique_rows = (
                pd.DataFrame(
                    {"cycle_id": cycle_id, "slot_id": slot_id, "stock_id": stocks}
                )
                .drop_duplicates()
                .itertuples(index=False, name=None)
            )
            connection.executemany(
                "INSERT OR IGNORE INTO observations(cycle_id, slot_id, stock_id) "
                "VALUES (?, ?, ?)",
                unique_rows,
            )
            connection.commit()

        if not row_count:
            raise ValueError(f"No rows found for session {session}")

        unique_observations = connection.execute(
            "SELECT COUNT(*) FROM observations"
        ).fetchone()[0]
        cycle_slot_counts = defaultdict(int)
        for cycle, slot, count in connection.execute(
            "SELECT cycle_id, slot_id, COUNT(*) FROM observations "
            "GROUP BY cycle_id, slot_id ORDER BY cycle_id, slot_id"
        ):
            cycle_slot_counts[(int(cycle), int(slot))] = int(count)

        stock_slot_cycles = Counter()
        for stock, slot, count in connection.execute(
            "SELECT stock_id, slot_id, COUNT(*) FROM observations "
            "GROUP BY stock_id, slot_id"
        ):
            stock_slot_cycles[(int(stock), int(slot))] = int(count)

        conflicts = []
        cross_slot_counts = Counter()
        for cycle, stock, slots in connection.execute(
            "SELECT cycle_id, stock_id, GROUP_CONCAT(slot_id) "
            "FROM observations GROUP BY cycle_id, stock_id "
            "HAVING COUNT(*) > 1 ORDER BY cycle_id, stock_id"
        ):
            cycle = int(cycle)
            stock = int(stock)
            values = tuple(sorted(int(value) for value in slots.split(",")))
            cross_slot_counts[stock] += 1
            conflicts.append(
                {
                    "cycle_id": cycle,
                    "cycle_start": BASE.format_time_ns(
                        anchor_ns + cycle * period_ns
                    ),
                    "stock_id": stock,
                    "millisecond_slots": ",".join(
                        str(value * millisecond_bucket_ms) for value in values
                    ),
                    "slot_count": len(values),
                }
            )
        connection.close()

    cycle_summary = [
        {
            "cycle_id": cycle,
            "cycle_start": BASE.format_time_ns(anchor_ns + cycle * period_ns),
            "millisecond_slot": slot * millisecond_bucket_ms,
            "unique_stock_count": count,
        }
        for (cycle, slot), count in sorted(cycle_slot_counts.items())
    ]
    profiles = []
    for stock in sorted(stock_ids):
        slot_cycles = [
            stock_slot_cycles[(stock, slot)] for slot in range(slot_count)
        ]
        observed = [slot for slot, count in enumerate(slot_cycles) if count]
        maximum = max(slot_cycles)
        dominant = [slot for slot, count in enumerate(slot_cycles) if count == maximum]
        total_cycles = sum(slot_cycles)
        status = (
            "fixed_millisecond"
            if len(observed) == 1
            else "unique_dominant_millisecond"
            if len(dominant) == 1
            else "ambiguous_tie"
        )
        profiles.append(
            {
                "stock_id": stock,
                "first_time": BASE.format_time_ns(first_time[stock]),
                "last_time": BASE.format_time_ns(last_time[stock]),
                "observed_slot_count": len(observed),
                "observed_millisecond_slots": ",".join(
                    str(slot * millisecond_bucket_ms) for slot in observed
                ),
                "dominant_millisecond": (
                    dominant[0] * millisecond_bucket_ms if len(dominant) == 1 else ""
                ),
                "dominant_cycle_count": maximum,
                "total_slot_cycles": total_cycles,
                "millisecond_purity": (
                    maximum / total_cycles if total_cycles else np.nan
                ),
                "cross_slot_cycle_count": cross_slot_counts[stock],
                "assignment_status": status,
            }
        )

    slot_summary = []
    for slot in range(slot_count):
        slot_cycles = sum(
            1
            for cycle, observed_slot in cycle_slot_counts
            if observed_slot == slot
        )
        stock_cycle_count = sum(
            count
            for (stock, observed_slot), count in stock_slot_cycles.items()
            if observed_slot == slot
        )
        slot_summary.append(
            {
                "millisecond_slot": slot * millisecond_bucket_ms,
                "row_count": int(slot_rows[slot]),
                "unique_stock_count": len(slot_stocks[slot]),
                "unique_cycle_count": slot_cycles,
                "unique_stock_cycle_count": stock_cycle_count,
                "mean_unique_stocks_per_cycle": (
                    stock_cycle_count / slot_cycles if slot_cycles else np.nan
                ),
            }
        )

    groups = [
        {
            "group_id": int(row["dominant_millisecond"]) // millisecond_bucket_ms + 1,
            "millisecond_slot": row["dominant_millisecond"],
            "stock_id": row["stock_id"],
        }
        for row in profiles
        if row["assignment_status"] != "ambiguous_tie"
    ]
    strict_stock_ids = {
        row["stock_id"]
        for row in profiles
        if row["assignment_status"] == "fixed_millisecond"
    }
    strict_groups = [
        row for row in groups if row["stock_id"] in strict_stock_ids
    ]
    run_summary = {
        "input": str(path),
        "session": session,
        "anchor": BASE.format_time_ns(anchor_ns),
        "period_seconds": period_seconds,
        "millisecond_bucket_ms": millisecond_bucket_ms,
        "row_count": row_count,
        "unique_stock_count": len(stock_ids),
        "cycle_count": len({cycle for cycle, slot in cycle_slot_counts}),
        "unique_stock_cycle_slot_count": unique_observations,
        "duplicate_rows_within_stock_cycle_slot": row_count - unique_observations,
        "cross_slot_stock_cycle_count": len(conflicts),
        "fixed_millisecond_stock_count": sum(
            row["assignment_status"] == "fixed_millisecond" for row in profiles
        ),
        "unique_dominant_stock_count": sum(
            row["assignment_status"] != "ambiguous_tie" for row in profiles
        ),
        "ambiguous_tie_stock_count": sum(
            row["assignment_status"] == "ambiguous_tie" for row in profiles
        ),
    }
    return {
        "slot_summary": slot_summary,
        "cycle_summary": cycle_summary,
        "stock_profiles": profiles,
        "groups": sorted(
            groups, key=lambda row: (row["group_id"], row["stock_id"])
        ),
        "strict_groups": sorted(
            strict_groups, key=lambda row: (row["group_id"], row["stock_id"])
        ),
        "conflicts": conflicts,
        "run_summary": [run_summary],
    }


def write_plots(result, out):
    slots = pd.DataFrame(result["slot_summary"])
    profiles = pd.DataFrame(result["stock_profiles"])
    observed = slots.loc[slots["row_count"] > 0]
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), constrained_layout=True)
    axes[0].bar(
        observed["millisecond_slot"],
        observed["unique_stock_count"],
        width=0.8,
        color="#4472C4",
    )
    axes[0].set(
        title="Unique stocks observed at each millisecond slot",
        xlabel="Millisecond within second",
        ylabel="Unique stocks",
    )
    if not profiles.empty:
        axes[1].hist(
            profiles["millisecond_purity"].dropna(),
            bins=np.linspace(0, 1, 21),
            color="#70AD47",
            edgecolor="white",
        )
    axes[1].set(
        title="Millisecond-slot purity by stock",
        xlabel="dominant slot cycles / all slot cycles",
        ylabel="Stock count",
    )
    fig.savefig(out / "millisecond_slot_coverage.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("../data/3.csv"))
    parser.add_argument(
        "--session", choices=("continuous", "am", "pm", "all"), default="continuous"
    )
    parser.add_argument("--anchor", default="09:30:00")
    parser.add_argument("--period-seconds", type=int, default=3)
    parser.add_argument("--millisecond-bucket-ms", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=250_000)
    parser.add_argument(
        "--out", type=Path, default=Path("results/shanghai_millisecond_slots")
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
        args.millisecond_bucket_ms,
        args.chunk_size,
        args.out,
    )

    add_csv_rows(
        args.out / "millisecond_slot_summary.csv",
        list(result["slot_summary"][0]),
        result["slot_summary"],
    )
    add_csv_rows(
        args.out / "millisecond_cycle_summary.csv",
        list(result["cycle_summary"][0]),
        result["cycle_summary"],
    )
    add_csv_rows(
        args.out / "stock_millisecond_profile.csv",
        list(result["stock_profiles"][0]),
        result["stock_profiles"],
    )
    for name, rows in (
        ("millisecond_groups", result["groups"]),
        ("millisecond_groups_strict", result["strict_groups"]),
    ):
        add_csv_rows(
            args.out / f"{name}.csv",
            ["group_id", "millisecond_slot", "stock_id"],
            rows,
        )
    add_csv_rows(
        args.out / "millisecond_conflicts.csv",
        [
            "cycle_id",
            "cycle_start",
            "stock_id",
            "millisecond_slots",
            "slot_count",
        ],
        result["conflicts"],
    )
    add_csv_rows(
        args.out / "run_summary.csv",
        list(result["run_summary"][0]),
        result["run_summary"],
    )
    write_plots(result, args.out)

    summary = result["run_summary"][0]
    counts = Counter(row["assignment_status"] for row in result["stock_profiles"])
    print(f"Rows: {summary['row_count']}")
    print(f"Stocks: {summary['unique_stock_count']}")
    print(f"Cycles: {summary['cycle_count']}")
    print("Observed millisecond slots:")
    for row in result["slot_summary"]:
        if row["row_count"]:
            print(
                f"  .{row['millisecond_slot']:03d}: rows={row['row_count']}, "
                f"stocks={row['unique_stock_count']}, "
                f"cycles={row['unique_cycle_count']}"
            )
    print(
        "Assignments:",
        ", ".join(
            f"{key}={counts[key]}"
            for key in (
                "fixed_millisecond",
                "unique_dominant_millisecond",
                "ambiguous_tie",
            )
        ),
    )
    print(f"Cross-slot stock/cycle conflicts: {len(result['conflicts'])}")
    print(f"Output: {args.out}")


if __name__ == "__main__":
    main()
