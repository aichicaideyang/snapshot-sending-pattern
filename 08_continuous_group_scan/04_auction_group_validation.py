"""Test whether groups from an opening or closing auction recur during continuous trading."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def continuous_mask(time):
    am = (time >= "09:30:00.000") & (time < "11:30:00.000")
    pm = (time >= "13:00:00.000") & (time < "14:57:00.000")
    return am | pm


def prepare_round(frame):
    frame = frame.set_index("stock_id")
    frame["rank"] = np.arange(1, len(frame) + 1)
    frame["gap_us"] = frame["clock"].diff()
    return frame


def count_pairs(sizes):
    return int((sizes * (sizes - 1) // 2).sum())


def compare(current, reference):
    # Keep the gap and batch of each arrival from the original round.
    common = current.join(reference, how="inner")
    ref_groups = common.groupby("reference_group", sort=False)
    ref_sizes = ref_groups.size()
    observed_groups = common.groupby("group", sort=False)
    ref_pairs = count_pairs(ref_sizes)
    observed_pairs = count_pairs(observed_groups.size())
    kept_pairs = count_pairs(common.groupby(["reference_group", "group"], sort=False).size())
    union = ref_pairs + observed_pairs - kept_pairs

    descents = ref_groups["reference_rank"].diff().lt(0)
    tested = int(ref_sizes.ge(2).sum())
    inverted = common.loc[descents, "reference_group"].nunique()
    ids = common["reference_group"]
    blocks = ids[ids.ne(ids.shift())]

    # Only score timing on truly adjacent arrivals with two known reference labels.
    consecutive = common["rank"].diff().eq(1)
    within = common.loc[consecutive & ids.eq(ids.shift()), "gap_us"]
    between = common.loc[consecutive & ids.ne(ids.shift()), "gap_us"]
    return {
        "common_stocks": len(common),
        "reference_groups_present": len(ref_sizes),
        "current_groups_present": observed_groups.ngroups,
        "reference_same_pairs": ref_pairs,
        "current_same_pairs": observed_pairs,
        "kept_pairs": kept_pairs,
        "membership_jaccard": kept_pairs / union if union else np.nan,
        "pair_recall": kept_pairs / ref_pairs if ref_pairs else np.nan,
        "pair_precision": kept_pairs / observed_pairs if observed_pairs else np.nan,
        "split_reference_groups": int(ref_groups["group"].nunique().gt(1).sum()),
        "mixed_current_groups": int(observed_groups["reference_group"].nunique().gt(1).sum()),
        "interleaved_reference_groups": blocks[blocks.duplicated()].nunique(),
        "tested_groups": tested,
        "order_ok_fraction": (tested - inverted) / tested if tested else np.nan,
        "within_gap_count": len(within),
        "within_gap_p95_us": within.quantile(0.95),
        "between_gap_count": len(between),
        "between_gap_p05_us": between.quantile(0.05),
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv", type=Path, help="Raw CSV for one trading day, sorted by clock")
parser.add_argument("--auction-time", required=True, help="Reference snapshot label, e.g. 09:29:03.000")
parser.add_argument("--auction-gap-us", type=float, default=100, help="Auction cut threshold in microseconds (default: 100)")
parser.add_argument("--continuous-gap-us", type=float, help="Validation cut threshold in microseconds (default: auction threshold)")
parser.add_argument("--continuous-reference-time", help="Continuous reference label (default: highest stock coverage)")
parser.add_argument("--out", type=Path, default=Path("results"))
args = parser.parse_args()
continuous_gap_us = args.continuous_gap_us if args.continuous_gap_us is not None else args.auction_gap_us

df = pd.read_csv(
    args.csv, usecols=["clock", "time", "stock_id"],
    dtype={"clock": "int64", "time": str, "stock_id": str},
).drop_duplicates(["time", "stock_id"])
continuous = continuous_mask(df["time"])
auction_rows = df.loc[~continuous & df["time"].eq(args.auction_time)]
if auction_rows.empty:
    parser.error("--auction-time must match a snapshot outside continuous trading")
auction = prepare_round(auction_rows)
auction["group"] = 1 + auction["gap_us"].gt(args.auction_gap_us).cumsum()
group_count = int(auction["group"].iloc[-1])

rounds = df.loc[continuous].groupby("time", sort=False)
sizes = rounds.size()
if len(sizes) < 2:
    parser.error("At least two continuous rounds are needed for reference and validation")
continuous_reference_time = args.continuous_reference_time or sizes.idxmax()
if sizes.get(continuous_reference_time, 0) < group_count:
    parser.error("The continuous reference must exist and have at least as many stocks as auction groups")
continuous_reference = prepare_round(rounds.get_group(continuous_reference_time))
# Match the auction group count by cutting at the largest gaps in the continuous reference.
cuts = continuous_reference["gap_us"].iloc[1:].nlargest(group_count - 1).index
continuous_reference["group"] = 1 + np.cumsum(continuous_reference.index.isin(cuts))

auction_labels = auction[["group", "rank"]].add_prefix("reference_")
continuous_labels = continuous_reference[["group", "rank"]].add_prefix("reference_")
shared = auction_labels.index.intersection(continuous_labels.index)
comparisons = {
    "auction": auction_labels,
    "auction_matched": auction_labels.loc[shared],
    "continuous_matched": continuous_labels.loc[shared],
}

rows = []
for time, frame in rounds:
    if time == continuous_reference_time:
        continue
    current = prepare_round(frame)
    current["group"] = 1 + current["gap_us"].gt(continuous_gap_us).cumsum()
    for comparison, reference in comparisons.items():
        rows.append({
            "time": time,
            "session": "am" if time < "12:00:00.000" else "pm",
            "comparison": comparison,
            "stocks": len(current),
            "current_groups": int(current["group"].iloc[-1]),
            **compare(current, reference),
        })

report = pd.DataFrame(rows)
summary = report.groupby("comparison", sort=False).agg(
    rounds=("time", "size"),
    median_common_stocks=("common_stocks", "median"),
    median_reference_groups_present=("reference_groups_present", "median"),
    median_current_groups_present=("current_groups_present", "median"),
    jaccard_rounds=("membership_jaccard", "count"),
    mean_membership_jaccard=("membership_jaccard", "mean"),
    mean_pair_recall=("pair_recall", "mean"),
    mean_pair_precision=("pair_precision", "mean"),
    mean_interleaved_reference_groups=("interleaved_reference_groups", "mean"),
    mean_order_ok_fraction=("order_ok_fraction", "mean"),
)
tag = args.auction_time.replace(":", "")
out = args.out / args.csv.stem / "04_auction_group_validation" / tag
out.mkdir(parents=True, exist_ok=True)
pd.concat([
    auction.assign(source="auction"),
    continuous_reference.assign(source="continuous"),
]).reset_index().to_csv(out / "reference_groups.csv", index=False)
report.to_csv(out / "round_validation.csv", index=False)
summary.to_csv(out / "summary.csv")

print(f"Auction reference {args.auction_time} | {len(auction):,} stocks | {group_count} groups")
print(f"Continuous reference {continuous_reference_time} | {len(continuous_reference):,} stocks | {group_count} groups")
print(f"Cut thresholds (µs) | auction {args.auction_gap_us:g} | validation {continuous_gap_us:g}")
print(summary.to_string(float_format=lambda value: f"{value:.3f}"))
print(f"Saved to {out}")
