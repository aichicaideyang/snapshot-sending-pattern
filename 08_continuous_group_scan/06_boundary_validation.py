"""Check whether long arrival gaps recur between the same stocks in continuous trading."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def find_candidates(rounds, reference_times, args):
    candidates = []
    seen = set()
    for time in reference_times:
        ids, gaps, cuts = rounds[time]
        edges = np.r_[0, cuts, len(ids)]
        sizes = np.diff(edges)
        eligible = np.flatnonzero(
            (sizes[:-1] >= args.min_side) & (sizes[1:] >= args.min_side)
        )
        largest = np.argsort(-gaps[cuts[eligible] - 1], kind="stable")
        for i in eligible[largest[:args.top_gaps]]:
            cut = edges[i + 1]
            left = ids[max(edges[i], cut - args.anchor_stocks):cut]
            right = ids[cut:min(edges[i + 2], cut + args.anchor_stocks)]
            key = frozenset((frozenset(left), frozenset(right)))
            if key in seen:
                continue
            seen.add(key)
            candidates.append((time, int(gaps[cut - 1]), left, right))
    return candidates


def check_boundary(left, right, positions, gaps, batch_sizes, args):
    left_pos = positions[left]
    right_pos = positions[right]
    left_pos = left_pos[left_pos >= 0]
    right_pos = right_pos[right_pos >= 0]
    result = {
        "left_present": len(left_pos), "right_present": len(right_pos),
        "status": "insufficient_stocks", "reverse": None,
        "span_gaps": None, "gap_index": None, "gap_us": None, "rank_window_baseline": None,
    }
    if min(len(left_pos), len(right_pos)) < args.min_side:
        return result

    if left_pos.max() < right_pos.min():
        start, end, reverse = left_pos.max(), right_pos.min(), False
    elif right_pos.max() < left_pos.min():
        start, end, reverse = right_pos.max(), left_pos.min(), True
    else:
        result["status"] = "interleaved"
        return result

    index = start + int(np.argmax(gaps[start:end]))
    gap = int(gaps[index])
    span = end - start
    # A window with no long gap fits entirely inside one threshold-defined batch.
    windows_without_gap = np.maximum(batch_sizes - span, 0).sum()
    baseline = 1 - windows_without_gap / (len(gaps) + 1 - span)
    result.update(
        status="recurred" if gap > args.gap_us else "no_long_gap",
        reverse=reverse, span_gaps=span, gap_index=index, gap_us=gap,
        rank_window_baseline=baseline,
    )
    return result


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv", type=Path, help="Raw CSV for one trading day, sorted by clock")
parser.add_argument("--session", choices=["continuous", "am", "pm"], default="continuous")
parser.add_argument("--gap-us", type=int, default=1000, help="Strict lower bound for a long gap (default: 1000)")
parser.add_argument("--anchor-stocks", type=int, default=8, help="Stocks recorded on each side of a reference gap")
parser.add_argument("--min-side", type=int, default=2, help="Minimum observed reference stocks on each side")
parser.add_argument("--top-gaps", type=int, default=5, help="Maximum candidate gaps per reference round")
parser.add_argument("--reference-times", nargs="+", help="Reference time labels within the first half")
parser.add_argument("--out", type=Path, default=Path("results"))
args = parser.parse_args()
if min(args.gap_us, args.top_gaps, args.min_side) < 1 or args.anchor_stocks < args.min_side:
    parser.error("Gap, top gaps and minimum side must be positive, and anchor stocks must cover minimum side")

df = pd.read_csv(
    args.csv, usecols=["clock", "time", "stock_id"],
    dtype={"clock": "int64", "time": str, "stock_id": str},
).drop_duplicates(["time", "stock_id"])
am = df["time"].ge("09:30:00.000") & df["time"].lt("11:30:00.000")
pm = df["time"].ge("13:00:00.000") & df["time"].lt("14:57:00.000")
data = df.loc[{"continuous": am | pm, "am": am, "pm": pm}[args.session]]
stocks = pd.Index(data["stock_id"].unique())
rounds = {}
for time, frame in data.groupby("time", sort=True):
    ids = stocks.get_indexer(frame["stock_id"])
    gaps = np.diff(frame["clock"].to_numpy())
    cuts = np.flatnonzero(gaps > args.gap_us) + 1
    rounds[time] = ids, gaps, cuts

times = list(rounds)
midpoint = len(times) // 2
if not midpoint:
    parser.error("At least two rounds are needed to split discovery and validation")
train, test = times[:midpoint], times[midpoint:]
reference_times = args.reference_times
if reference_times is None:
    # Choose the highest-coverage round in each part of the discovery half.
    parts = np.array_split(train, min(3, len(train)))
    reference_times = [max(part, key=lambda time: len(rounds[time][0])) for part in parts]
elif not set(reference_times).issubset(train):
    parser.error("--reference-times must match round labels in the first half of the selected session")
candidates = find_candidates(rounds, reference_times, args)

positions = np.empty(len(stocks), dtype=int)
checks = []
round_rows = []
for time in test:
    ids, gaps, cuts = rounds[time]
    positions.fill(-1)
    positions[ids] = np.arange(len(ids))
    batch_sizes = np.diff(np.r_[0, cuts, len(ids)])
    round_rows.append({"time": time, "stocks": len(ids), "batch_count": len(batch_sizes)})
    for number, (_, _, left, right) in enumerate(candidates, start=1):
        check = check_boundary(left, right, positions, gaps, batch_sizes, args)
        index = check.pop("gap_index")
        checks.append({
            "boundary_id": number, "time": time, **check,
            "stock_before_gap": stocks[ids[index]] if index is not None else None,
            "stock_after_gap": stocks[ids[index + 1]] if index is not None else None,
        })

detail = pd.DataFrame(checks, columns=[
    "boundary_id", "time", "left_present", "right_present", "status", "reverse",
    "span_gaps", "gap_us", "rank_window_baseline", "stock_before_gap", "stock_after_gap",
])
summary_rows = []
for number, part in detail.groupby("boundary_id", sort=False):
    time, gap, left, right = candidates[number - 1]
    eligible = part[part["status"].ne("insufficient_stocks")]
    separated = eligible[eligible["status"].ne("interleaved")]
    recurred = separated["status"].eq("recurred")
    rate = recurred.mean()
    baseline = separated["rank_window_baseline"].mean()
    summary_rows.append({
        "boundary_id": number, "reference_time": time, "reference_gap_us": gap,
        "left_stocks": " ".join(stocks.take(left)), "right_stocks": " ".join(stocks.take(right)),
        "test_rounds": len(part), "eligible_rounds": len(eligible),
        "separated_rounds": len(separated), "recurrence_rounds": int(recurred.sum()),
        "recurrence_rate": recurred.sum() / len(eligible) if len(eligible) else np.nan,
        "long_gap_rate_when_separated": rate, "rank_window_baseline": baseline,
        "excess_when_separated": rate - baseline, "median_span_gaps": separated["span_gaps"].median(),
    })

summary = pd.DataFrame(summary_rows, columns=[
    "boundary_id", "reference_time", "reference_gap_us", "left_stocks", "right_stocks",
    "test_rounds", "eligible_rounds", "separated_rounds", "recurrence_rounds", "recurrence_rate",
    "long_gap_rate_when_separated", "rank_window_baseline", "excess_when_separated", "median_span_gaps",
])
round_report = pd.DataFrame(round_rows)
out = args.out / args.csv.stem / "06_boundary_validation" / args.session / f"{args.gap_us}us"
out.mkdir(parents=True, exist_ok=True)
summary.to_csv(out / "boundary_validation.csv", index=False)
detail.to_csv(out / "boundary_rounds.csv", index=False)
round_report.to_csv(out / "round_summary.csv", index=False)

print(f"Discovery rounds: {len(train)} | validation rounds: {len(test)}")
print(f"Reference times: {', '.join(reference_times)}")
print(f"{len(candidates)} candidate boundaries | long gap > {args.gap_us:,} µs")
print(f"Validation batch counts (median and range): {round_report.batch_count.median():g} "
      f"({round_report.batch_count.min()}–{round_report.batch_count.max()})")
if summary.empty:
    print("No reference boundaries passed the gap and minimum-side rules.")
else:
    print(summary[[
        "boundary_id", "reference_gap_us", "eligible_rounds", "separated_rounds",
        "recurrence_rate", "excess_when_separated",
    ]].to_string(index=False, float_format=lambda value: f"{value:.3f}"))
print(f"Saved to {out}")
