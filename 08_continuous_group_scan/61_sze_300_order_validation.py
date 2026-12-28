"""Check whether all non-300 records arrive strictly before 300xxx at each time.

Use every row of one trading day, including repeat updates. Compare integer
clock extrema, so neither input order nor ties can manufacture an ordering.
"""

import argparse
import csv
import importlib
import math
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


TIME = importlib.import_module("49_shanghai_time_clock_group_diagnostics")


def collect_bounds(path, session, chunk_size):
    """Merge chunk extrema by native time, including nonadjacent chunks."""
    bounds = defaultdict(dict)
    types = {"time": "string", "clock": "int64", "stock_id": "int64"}
    with pd.read_csv(
        path, usecols=list(types), dtype=types, chunksize=chunk_size
    ) as reader:
        for chunk in reader:
            if chunk.isna().any().any():
                raise ValueError("Missing time, clock or stock_id")
            chunk["is_300"] = chunk["stock_id"].between(300_000, 300_999)
            stats = chunk.groupby(["time", "is_300"], sort=False)["clock"].agg(
                ["size", "idxmin", "idxmax"]
            )
            for (time, is_300), size, first, last in stats.itertuples(name=None):
                ns = TIME.parse_time_ns(time)
                if not TIME.keep_session(ns, session):
                    continue
                side = "300" if is_300 else "non300"
                row = bounds[ns]
                count = f"{side}_rows"
                row[count] = row.get(count, 0) + size
                for edge, index in (("first", first), ("last", last)):
                    key = f"{edge}_{side}"
                    value = int(chunk.at[index, "clock"])
                    old = row.get(f"{key}_clock")
                    if old is None or (value < old if edge == "first" else value > old):
                        row[f"{key}_clock"] = value
                        row[f"{key}_stock_id"] = int(chunk.at[index, "stock_id"])
    if not bounds:
        raise ValueError(f"No records in session {session}")
    return bounds


def check_time(ns, bounds, units_per_second):
    time = TIME.format_time_ns(ns)
    if ns % 1_000_000:
        time += f"{ns % 1_000_000:06d}".rstrip("0")
    row = {
        "time": time,
        "status": None,
        "violation_kind": None,
        "gap_clock": None,
        "gap_us": None,
    }
    for side in ("non300", "300"):
        row[f"{side}_rows"] = bounds.get(f"{side}_rows", 0)
        for edge in ("first", "last"):
            for field in ("stock_id", "clock"):
                key = f"{edge}_{side}_{field}"
                row[key] = bounds.get(key)

    if not row["non300_rows"]:
        row["status"] = "only_300"
    elif not row["300_rows"]:
        row["status"] = "only_non300"
    else:
        gap = row["first_300_clock"] - row["last_non300_clock"]
        row["gap_clock"] = gap
        row["gap_us"] = gap * 1_000_000 / units_per_second
        if gap < 0:
            row["status"] = "violation"
            reverse_gap = row["first_non300_clock"] - row["last_300_clock"]
            if reverse_gap > 0:
                row["violation_kind"] = "reversed"
            elif reverse_gap == 0:
                row["violation_kind"] = "reverse_tie"
            else:
                row["violation_kind"] = "interleaved"
        else:
            row["status"] = "pass" if gap > 0 else "tie"
    return row


def summarize(rows, session):
    counts = Counter(row["status"] for row in rows)
    kinds = Counter(row["violation_kind"] for row in rows)
    gaps = [row["gap_us"] for row in rows if row["gap_clock"] is not None]
    if counts["violation"]:
        verdict = "FAIL"
    elif not gaps:
        verdict = "NO_COMPARABLE_TIMES"
    elif counts["tie"] or len(gaps) < len(rows):
        verdict = "INCONCLUSIVE"
    else:
        verdict = "PASS"
    return {
        "session": session,
        "verdict": verdict,
        "total_times": len(rows),
        "both_present": len(gaps),
        "strict_pass": counts["pass"],
        "violations": counts["violation"],
        "interleaved": kinds["interleaved"],
        "reversed": kinds["reversed"],
        "reverse_tie": kinds["reverse_tie"],
        "ties": counts["tie"],
        "only_non300": counts["only_non300"],
        "only_300": counts["only_300"],
        "min_gap_us": min(gaps, default=None),
    }


def write_rows(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def plot_gaps(rows, path):
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 4.5), constrained_layout=True)
    ax.axhline(0, color="#64748b", lw=1, zorder=0)
    for status, color, label in (
        ("pass", "#087f75", "Non-300 first"),
        ("violation", "#c33133", "Order violated"),
        ("tie", "#d68a04", "Boundary tie"),
    ):
        indices = [i for i, row in enumerate(rows) if row["status"] == status]
        if indices:
            ax.scatter(
                indices,
                [rows[i]["gap_us"] for i in indices],
                color=color,
                s=12,
                label=f"{label} ({len(indices)})",
            )
    ticks = sorted({i * (len(rows) - 1) // 6 for i in range(7)})
    ax.set_xticks(ticks, [rows[i]["time"] for i in ticks])
    ax.set(
        xlim=(-0.5, len(rows) - 0.5),
        ylabel="First 300xxx − last non-300 (µs)",
        xlabel="Native time in chronological order",
        title="SZE arrival gap between non-300 and 300xxx",
    )
    if any(row["gap_clock"] is not None for row in rows):
        ax.legend(loc="best")
    else:
        ax.text(
            0.5,
            0.6,
            "No time contains both groups",
            transform=ax.transAxes,
            ha="center",
        )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(path, session, chunk_size, units_per_second, out):
    bounds = collect_bounds(path, session, chunk_size)
    rows = [check_time(ns, bounds[ns], units_per_second) for ns in sorted(bounds)]
    summary = summarize(rows, session)
    violations = sorted(
        (row for row in rows if row["status"] == "violation"),
        key=lambda row: row["gap_clock"],
    )
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "summary.csv", list(summary), [summary])
    write_rows(out / "time_summary.csv", list(rows[0]), rows)
    write_rows(out / "violations.csv", list(rows[0]), violations)
    plot_gaps(rows, out / "boundary_gap.png")

    print(f"{session}  {summary['verdict']}  total_times={len(rows)}")
    print(
        f"strict_pass={summary['strict_pass']}/{summary['both_present']} comparable  "
        f"violations={summary['violations']}  ties={summary['ties']}  "
        f"only_non300={summary['only_non300']}  only_300={summary['only_300']}"
    )
    for row in violations[:5]:
        print(
            f"{row['time']}  {row['violation_kind']}  gap={row['gap_us']:g} us  "
            f"first 300xxx {row['first_300_stock_id']:06d} @ {row['first_300_clock']}  "
            f"last non300 {row['last_non300_stock_id']:06d} @ {row['last_non300_clock']}"
        )
    print(f"Saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/2.csv"))
    parser.add_argument(
        "--session", choices=("all", "continuous", "am", "pm"), default="all"
    )
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--clock-units-per-second", type=float, default=1_000_000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    if (
        not math.isfinite(args.clock_units_per_second)
        or args.clock_units_per_second <= 0
    ):
        parser.error("--clock-units-per-second must be finite and positive")
    out = (
        args.out
        or Path("results")
        / args.csv.stem
        / "61_sze_300_order_validation"
        / args.session
    )
    try:
        run(args.csv, args.session, args.chunk_size, args.clock_units_per_second, out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
