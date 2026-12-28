"""Test fixed stock groups defined by the second within a 3-second cycle.

For a 3-second cycle anchored at 09:30:00, times ending in

    ...:00.xxx, ...:03.xxx, ...:06.xxx, ...

belong to phase 0.  The corresponding seconds ending in 1 and 2 belong to
phases 1 and 2.  The millisecond part is retained in the diagnostics, but it
does not change the phase.  This script checks whether each stock stays in one
phase over the day.

The input is streamed and unique stock/cycle/phase observations are kept in a
temporary SQLite table.  This avoids building all stock pairs or keeping all
CSV rows in memory.
"""

import argparse
import csv
import re
import sqlite3
import tempfile
from collections import Counter, defaultdict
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
NS_PER_SECOND = 1_000_000_000
SESSION_WINDOWS_NS = {
    "am": (
        (9 * 3600 + 30 * 60) * NS_PER_SECOND,
        (11 * 3600 + 30 * 60) * NS_PER_SECOND,
    ),
    "pm": (
        13 * 3600 * NS_PER_SECOND,
        (14 * 3600 + 57 * 60) * NS_PER_SECOND,
    ),
}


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
        int(match.group("hour")) * 3600 * NS_PER_SECOND
        + int(match.group("minute")) * 60 * NS_PER_SECOND
        + int(match.group("second")) * NS_PER_SECOND
        + fraction_ns
    )


def format_time_ns(value):
    total_seconds, nanoseconds = divmod(int(value), NS_PER_SECOND)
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


def add_csv_rows(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)



def aggregate(path, session, anchor_ns, period_seconds, chunk_size, out):
    header = pd.read_csv(path, nrows=0)
    required = {"stock_id", "time"}
    missing = required.difference(header.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")

    period_ns = period_seconds * NS_PER_SECOND
    phase_count = period_seconds
    phase_rows = np.zeros(phase_count, dtype=np.int64)
    phase_stocks = [set() for _ in range(phase_count)]
    stock_phase_rows = Counter()
    stock_ids = set()
    first_time = {}
    last_time = {}
    row_count = 0

    with tempfile.TemporaryDirectory(prefix="second-phase-", dir=out) as temp:
        connection = sqlite3.connect(Path(temp) / "observations.sqlite")
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute(
            """
            CREATE TABLE observations (
                cycle_id INTEGER NOT NULL,
                phase INTEGER NOT NULL,
                stock_id INTEGER NOT NULL,
                PRIMARY KEY (cycle_id, phase, stock_id)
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
            event_ns = chunk["time"].map(parse_time_ns).astype("int64")
            keep = event_ns.map(lambda value: keep_session(value, session))
            chunk = chunk.loc[keep].copy()
            event_ns = event_ns.loc[keep]
            if chunk.empty:
                continue

            relative_ns = event_ns.to_numpy(dtype=np.int64) - anchor_ns
            cycle_id = np.floor_divide(relative_ns, period_ns)
            phase = np.floor_divide(relative_ns, NS_PER_SECOND) % phase_count
            stocks = chunk["stock_id"].to_numpy(dtype=np.int64)
            times = event_ns.to_numpy(dtype=np.int64)
            rows = len(chunk)
            row_count += rows

            phase_rows += np.bincount(phase, minlength=phase_count)
            for stock, event_time, offset in zip(stocks, times, phase):
                stock = int(stock)
                event_time = int(event_time)
                offset = int(offset)
                stock_ids.add(stock)
                phase_stocks[offset].add(stock)
                stock_phase_rows[(stock, offset)] += 1
                first_time[stock] = min(first_time.get(stock, event_time), event_time)
                last_time[stock] = max(last_time.get(stock, event_time), event_time)

            unique_rows = (
                pd.DataFrame(
                    {"cycle_id": cycle_id, "phase": phase, "stock_id": stocks}
                )
                .drop_duplicates()
                .itertuples(index=False, name=None)
            )
            connection.executemany(
                "INSERT OR IGNORE INTO observations(cycle_id, phase, stock_id) "
                "VALUES (?, ?, ?)",
                unique_rows,
            )
            connection.commit()

        if not row_count:
            raise ValueError(f"No rows found for session {session}")

        unique_observations = connection.execute(
            "SELECT COUNT(*) FROM observations"
        ).fetchone()[0]
        cycle_phase_rows = defaultdict(lambda: np.zeros(phase_count, dtype=np.int64))
        for cycle, offset, count in connection.execute(
            "SELECT cycle_id, phase, COUNT(*) FROM observations "
            "GROUP BY cycle_id, phase ORDER BY cycle_id, phase"
        ):
            cycle_phase_rows[int(cycle)][int(offset)] = int(count)

        stock_phase_cycles = Counter()
        for stock, offset, count in connection.execute(
            "SELECT stock_id, phase, COUNT(*) FROM observations "
            "GROUP BY stock_id, phase"
        ):
            stock_phase_cycles[(int(stock), int(offset))] = int(count)

        conflict_rows = []
        cross_phase_counts = Counter()
        for cycle, stock, phases in connection.execute(
            "SELECT cycle_id, stock_id, GROUP_CONCAT(phase) "
            "FROM observations GROUP BY cycle_id, stock_id "
            "HAVING COUNT(*) > 1 ORDER BY cycle_id, stock_id"
        ):
            phase_values = tuple(sorted(int(value) for value in phases.split(",")))
            cycle = int(cycle)
            stock = int(stock)
            cross_phase_counts[stock] += 1
            conflict_rows.append(
                {
                    "cycle_id": cycle,
                    "cycle_start": format_time_ns(anchor_ns + cycle * period_ns),
                    "stock_id": stock,
                    "phases": ",".join(map(str, phase_values)),
                    "phase_count": len(phase_values),
                }
            )
        connection.close()

    cycle_rows = []
    for cycle, counts in sorted(cycle_phase_rows.items()):
        record = {
            "cycle_id": cycle,
            "cycle_start": format_time_ns(anchor_ns + cycle * period_ns),
            "record_count": int(counts.sum()),
            "present_phase_count": int(np.count_nonzero(counts)),
            "missing_phases": ",".join(
                str(offset) for offset, count in enumerate(counts) if not count
            ),
        }
        for offset, count in enumerate(counts):
            record[f"phase{offset}_unique_stocks"] = int(count)
        cycle_rows.append(record)

    profiles = []
    for stock in sorted(stock_ids):
        row_counts = [stock_phase_rows[(stock, offset)] for offset in range(phase_count)]
        cycle_counts = [
            stock_phase_cycles[(stock, offset)] for offset in range(phase_count)
        ]
        observed = [offset for offset, count in enumerate(cycle_counts) if count]
        maximum = max(cycle_counts)
        dominant = [offset for offset, count in enumerate(cycle_counts) if count == maximum]
        total_cycles = sum(cycle_counts)
        status = (
            "fixed_phase"
            if len(observed) == 1
            else "unique_dominant_phase"
            if len(dominant) == 1
            else "ambiguous_tie"
        )
        profile = {
            "stock_id": stock,
            "first_time": format_time_ns(first_time[stock]),
            "last_time": format_time_ns(last_time[stock]),
            "observed_phase_count": len(observed),
            "observed_phases": ",".join(map(str, observed)),
            "dominant_phase": dominant[0] if len(dominant) == 1 else "",
            "dominant_cycle_count": maximum,
            "total_phase_cycles": total_cycles,
            "phase_purity": maximum / total_cycles if total_cycles else np.nan,
            "cross_phase_cycle_count": cross_phase_counts[stock],
            "assignment_status": status,
        }
        for offset in range(phase_count):
            profile[f"phase{offset}_rows"] = row_counts[offset]
            profile[f"phase{offset}_cycles"] = cycle_counts[offset]
        profiles.append(profile)

    # Keep row and cycle metrics adjacent for readability.
    profile_columns = [
        column
        for offset in range(phase_count)
        for column in (f"phase{offset}_rows", f"phase{offset}_cycles")
    ] + [
        "stock_id",
        "first_time",
        "last_time",
        "observed_phase_count",
        "observed_phases",
        "dominant_phase",
        "dominant_cycle_count",
        "total_phase_cycles",
        "phase_purity",
        "cross_phase_cycle_count",
        "assignment_status",
    ]
    profiles = [{column: row[column] for column in profile_columns} for row in profiles]

    phase_summary = []
    for offset in range(phase_count):
        phase_cycles = sum(
            1 for counts in cycle_phase_rows.values() if counts[offset] > 0
        )
        stock_cycle_count = sum(
            count for (stock, phase), count in stock_phase_cycles.items() if phase == offset
        )
        phase_summary.append(
            {
                "phase": offset,
                "second_in_cycle": offset,
                "row_count": int(phase_rows[offset]),
                "unique_stock_count": len(phase_stocks[offset]),
                "unique_cycle_count": phase_cycles,
                "unique_stock_cycle_count": stock_cycle_count,
                "mean_unique_stocks_per_cycle": (
                    stock_cycle_count / phase_cycles if phase_cycles else np.nan
                ),
            }
        )

    groups = [
        {
            "group_id": int(row["dominant_phase"]) + 1,
            "stock_id": row["stock_id"],
        }
        for row in profiles
        if row["assignment_status"] != "ambiguous_tie"
    ]
    strict_stock_ids = {
        profile["stock_id"]
        for profile in profiles
        if profile["assignment_status"] == "fixed_phase"
    }
    strict_groups = [
        row for row in groups if row["stock_id"] in strict_stock_ids
    ]
    summary = {
        "input": str(path),
        "session": session,
        "anchor": format_time_ns(anchor_ns),
        "period_seconds": period_seconds,
        "row_count": row_count,
        "unique_stock_count": len(stock_ids),
        "cycle_count": len(cycle_rows),
        "unique_stock_cycle_phase_count": unique_observations,
        "duplicate_rows_within_stock_cycle_phase": row_count - unique_observations,
        "cross_phase_stock_cycle_count": len(conflict_rows),
        "fixed_phase_stock_count": sum(
            row["assignment_status"] == "fixed_phase" for row in profiles
        ),
        "unique_dominant_stock_count": sum(
            row["assignment_status"] != "ambiguous_tie" for row in profiles
        ),
        "ambiguous_tie_stock_count": sum(
            row["assignment_status"] == "ambiguous_tie" for row in profiles
        ),
    }

    output = {
        "phase_summary": phase_summary,
        "cycle_summary": cycle_rows,
        "stock_phase_profile": profiles,
        "phase_groups": sorted(groups, key=lambda row: (row["group_id"], row["stock_id"])),
        "phase_groups_strict": sorted(
            strict_groups, key=lambda row: (row["group_id"], row["stock_id"])
        ),
        "phase_conflicts": conflict_rows,
        "run_summary": [summary],
    }
    return output


def write_plot(result, out, period_seconds):
    phase_summary = pd.DataFrame(result["phase_summary"])
    cycles = pd.DataFrame(result["cycle_summary"])
    profiles = pd.DataFrame(result["stock_phase_profile"])
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), constrained_layout=True)
    offsets = phase_summary["phase"].to_numpy()
    axes[0].bar(offsets, phase_summary["unique_stock_count"], color="#4472C4")
    axes[0].set(
        title="Unique stocks observed in each second of the 3-second cycle",
        xlabel="Second offset within cycle",
        ylabel="Unique stocks",
        xticks=offsets,
    )
    if not cycles.empty:
        for offset in offsets:
            axes[1].plot(
                cycles["cycle_id"],
                cycles[f"phase{offset}_unique_stocks"],
                label=f"phase {offset}",
                linewidth=0.8,
            )
    axes[1].set(
        title=f"Unique stocks per cycle, period={period_seconds}s",
        xlabel="Cycle ID",
        ylabel="Unique stocks",
    )
    axes[1].legend()
    fig.savefig(out / "second_phase_cycle_plot.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    if not profiles.empty:
        ax.hist(
            profiles["phase_purity"].dropna(),
            bins=np.linspace(0, 1, 21),
            color="#70AD47",
            edgecolor="white",
        )
    ax.set(
        title="Stock phase purity",
        xlabel="dominant phase cycles / all phase cycles",
        ylabel="Stock count",
    )
    fig.savefig(out / "second_phase_purity.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("../data/3.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm", "all"), default="continuous")
    parser.add_argument("--anchor", default="09:30:00")
    parser.add_argument("--period-seconds", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=250_000)
    parser.add_argument(
        "--out", type=Path, default=Path("results/shanghai_second_phase_groups")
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
        parse_time_ns(args.anchor),
        args.period_seconds,
        args.chunk_size,
        args.out,
    )
    phase_count = args.period_seconds
    add_csv_rows(
        args.out / "second_phase_summary.csv",
        list(result["phase_summary"][0]),
        result["phase_summary"],
    )
    add_csv_rows(
        args.out / "second_phase_cycle_summary.csv",
        list(result["cycle_summary"][0]),
        result["cycle_summary"],
    )
    add_csv_rows(
        args.out / "stock_second_phase_profile.csv",
        list(result["stock_phase_profile"][0]),
        result["stock_phase_profile"],
    )
    for name in ("second_phase_groups", "second_phase_groups_strict"):
        add_csv_rows(args.out / f"{name}.csv", ["group_id", "stock_id"], result[name.replace("second_", "")])
    conflict_fields = ["cycle_id", "cycle_start", "stock_id", "phases", "phase_count"]
    add_csv_rows(args.out / "second_phase_conflicts.csv", conflict_fields, result["phase_conflicts"])
    add_csv_rows(args.out / "run_summary.csv", list(result["run_summary"][0]), result["run_summary"])
    write_plot(result, args.out, args.period_seconds)

    phase_summary = result["phase_summary"]
    profiles = result["stock_phase_profile"]
    print(f"Rows: {result['run_summary'][0]['row_count']}")
    print(f"Stocks: {result['run_summary'][0]['unique_stock_count']}")
    print(f"Cycles: {result['run_summary'][0]['cycle_count']}")
    print("Phase summary:")
    for row in phase_summary:
        print(
            f"  phase {row['phase']} ({row['second_in_cycle']}s): "
            f"rows={row['row_count']}, stocks={row['unique_stock_count']}, "
            f"cycles={row['unique_cycle_count']}"
        )
    counts = Counter(row["assignment_status"] for row in profiles)
    print(
        "Assignments:",
        ", ".join(f"{key}={counts[key]}" for key in (
            "fixed_phase", "unique_dominant_phase", "ambiguous_tie"
        )),
    )
    print(f"Cross-phase stock/cycle conflicts: {len(result['phase_conflicts'])}")
    print(f"Output: {args.out}")


if __name__ == "__main__":
    main()
