"""Check for IDs below 700 after both 000700 and 000701 arrive at each native SZE time."""

import argparse
import csv
import importlib
from collections import Counter
from pathlib import Path

import numpy as np


SOURCE = importlib.import_module("62_continuous_run_counts")


def first_position(positions):
    return int(positions[0]) if len(positions) else None


def check_time(ns, pairs, cutoff, include_range=False):
    # Inspect every update. Deduplicating first would hide a late repeat.
    clocks, stocks = pairs[np.argsort(pairs[:, 0], kind="stable")].T
    low = np.flatnonzero(stocks < cutoff)
    at_cutoff = np.flatnonzero(stocks == cutoff)
    last = int(low[-1]) if len(low) else None
    # Either ID can arrive first. Later updates never reset the boundary.
    first_cutoff = first_position(at_cutoff)
    first_next = first_position(np.flatnonzero(stocks == cutoff + 1))
    both = None
    if first_cutoff is not None and first_next is not None:
        both = max(first_cutoff, first_next)
    triggers = [(f"both_{cutoff}_{cutoff + 1}", both)]
    if include_range:
        triggers.append((f"ge_{cutoff + 1}", first_position(np.flatnonzero(stocks > cutoff))))
    time = SOURCE.format_time(ns)
    continuous = SOURCE.TIME.keep_session(ns, "continuous")
    for name, start in triggers:
        row = dict(
            time=time,
            continuous=continuous,
            check=name,
            status=None,
            low_rows=len(low),
            high_rows=len(stocks) - len(low) - len(at_cutoff),
            cutoff_rows=len(at_cutoff),
            first_cutoff_clock=int(clocks[first_cutoff]) if first_cutoff is not None else None,
            first_next_clock=int(clocks[first_next]) if first_next is not None else None,
            trigger_stock_id=int(stocks[start]) if start is not None else None,
            trigger_rank=start + 1 if start is not None else None,
            trigger_clock=int(clocks[start]) if start is not None else None,
            last_low_stock_id=int(stocks[last]) if last is not None else None,
            last_low_rank=last + 1 if last is not None else None,
            last_low_clock=int(clocks[last]) if last is not None else None,
            gap_clock=None,
            late_rows=None,
            late_first_stocks=None,
        )
        late_ids = ""
        if start is None:
            row["status"] = "NO_TRIGGER"
        elif last is None:
            row["status"] = "NO_LOW"
            row["late_rows"] = row["late_first_stocks"] = 0
        else:
            gap = row["trigger_clock"] - row["last_low_clock"]
            row["gap_clock"] = gap
            row["status"] = "PASS" if gap > 0 else "TIE" if gap == 0 else "FAIL"
            row["late_rows"] = row["late_first_stocks"] = 0
            if gap < 0:
                # A tie with the trigger row cannot establish a strict reversal.
                late = low[clocks[low] > clocks[start]]
                first = low[np.unique(stocks[low], return_index=True)[1]]
                row["late_rows"] = len(late)
                row["late_first_stocks"] = int(np.count_nonzero(clocks[first] > clocks[start]))
                late_ids = "|".join(str(int(s)) for s in stocks[late])
        yield row, late_ids


def summarize(rows, session, check):
    sample = [r for r in rows if r["check"] == check and (session == "all" or r["continuous"])]
    counts = Counter(r["status"] for r in sample)
    tested = counts["PASS"] + counts["TIE"] + counts["FAIL"]
    if counts["FAIL"]:
        verdict = "FAIL"
    elif not tested:
        verdict = "NO_COMPARABLE_TIMES"
    elif counts["TIE"]:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "PASS_ON_TESTED"
    return dict(
        session=session,
        check=check,
        verdict=verdict,
        total_times=len(sample),
        tested=tested,
        strict_pass=counts["PASS"],
        violations=counts["FAIL"],
        first_only_violations=sum(bool(r["late_first_stocks"]) for r in sample),
        ties=counts["TIE"],
        no_trigger=counts["NO_TRIGGER"],
        no_low=counts["NO_LOW"],
        late_rows=sum(r["late_rows"] or 0 for r in sample),
        max_late_rows=max((r["late_rows"] or 0 for r in sample), default=0),
    )


def run(path, cutoff, chunk_size, out, include_range=False):
    rows = []
    with SOURCE.snapshot_reader(path, chunk_size, "all") as read:
        out.mkdir(parents=True, exist_ok=True)
        with (out / "violations.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            for ns, pairs in read():
                for row, late_ids in check_time(ns, pairs, cutoff, include_range):
                    if not rows:
                        writer.writerow([*row, "late_stock_ids"])
                    rows.append(row)
                    if late_ids:
                        writer.writerow([*row.values(), late_ids])
    if not rows:
        raise ValueError("No snapshots in the input CSV")

    checks = list(dict.fromkeys(r["check"] for r in rows))
    summaries = [
        summarize(rows, session, check) for session in ("all", "continuous") for check in checks
    ]
    for filename, data in (("by_time.csv", rows), ("summary.csv", summaries)):
        with (out / filename).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    lines = [
        f"both_{cutoff}_{cutoff+1} flags IDs < {cutoff} after both {cutoff:06d} and "
        f"{cutoff+1:06d} have arrived in the same snapshot. Skip if either ID is missing."
    ]
    if include_range:
        lines.append(f"ge_{cutoff+1}: additional check starting at the first ID >= {cutoff+1}.")
    for s in summaries:
        lines.append(
            f"{s['session']} {s['check']} {s['verdict']}  "
            f"strict_pass={s['strict_pass']}/{s['tested']}  violations={s['violations']}  "
            f"first_only_violations={s['first_only_violations']}  ties={s['ties']}  "
            f"no_trigger={s['no_trigger']}  no_low={s['no_low']}"
        )
    for check in checks:
        example = next((r for r in rows if r["check"] == check and r["status"] == "FAIL"), None)
        if example:
            lines.append(
                f"First {check} violation at {example['time']}  "
                f"{example['trigger_stock_id']:06d} @ {example['trigger_clock']} -> "
                f"{example['last_low_stock_id']:06d} @ {example['last_low_clock']}  "
                f"late_rows={example['late_rows']}"
            )
    text = "\n".join(lines) + "\n"
    (out / "diagnosis.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"Saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("../data/2.csv"))
    parser.add_argument(
        "--cutoff",
        type=int,
        default=700,
        help="Flag IDs below the cutoff only after both cutoff and cutoff + 1 have appeared",
    )
    parser.add_argument(
        "--include-range",
        action="store_true",
        help="Also check from the first ID above the cutoff, even if the exact next ID is missing",
    )
    parser.add_argument("--chunk-size", type=int, default=50_000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.chunk_size <= 0 or args.cutoff < 0:
        parser.error("Use a positive chunk size and a nonnegative cutoff")
    out = args.out or Path("results/72_sze_id_boundary") / args.csv.stem / str(args.cutoff)
    try:
        run(args.csv, args.cutoff, args.chunk_size, out, args.include_range)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
