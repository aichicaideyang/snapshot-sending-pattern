"""Identify batches in each daily CSV and compare batch membership across shared stocks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("files", nargs="+", type=Path, help="Daily CSV files, reference day first")
parser.add_argument("--gap-us", type=float, default=100, help="Gap threshold in microseconds (default: 100)")
parser.add_argument("--out", type=Path, default=Path("results"))
args = parser.parse_args()
out = args.out / args.files[0].stem / "06_cross_day"
out.mkdir(parents=True, exist_ok=True)


def pairs(counts):
    return (counts * (counts - 1) // 2).sum()


def score(ref, current):
    # Count pairs among shared stocks so batch labels can change between rounds.
    both = current.join(ref, how="inner", rsuffix="_ref", sort=False)
    old = pairs(both.groupby("batch_ref").size())
    new = pairs(both.groupby("batch").size())
    kept = pairs(both.groupby(["batch_ref", "batch"]).size())
    union = old + new - kept
    ordered = both.sort_values("rank")
    descents = ordered.groupby("batch_ref")["rank_ref"].diff().lt(0)
    blocks = ordered.batch_ref[ordered.batch_ref.ne(ordered.batch_ref.shift())]
    return {
        "common_stocks": len(both), "same_batch_pairs_ref": old, "same_batch_pairs_now": new,
        "kept_pairs": kept, "jaccard": kept / union if union else np.nan,
        "inverted_groups": ordered.loc[descents, "batch_ref"].nunique(),
        "split_groups": blocks[blocks.duplicated()].nunique(),
    }


rows = []
members = []
reference = None
for path in args.files:
    df = pd.read_csv(
        path, usecols=["clock", "time", "stock_id"],
        dtype={"clock": "int64", "time": str, "stock_id": str},
    ).drop_duplicates(["time", "stock_id"])
    sizes = df.groupby("time", sort=False).size()
    total = df.stock_id.nunique()
    # For each day, use full rounds if available or the rounds with maximum coverage.
    selected = sizes.index[sizes == sizes.max()]
    for time, g in df[df.time.isin(selected)].groupby("time", sort=False):
        batch = 1 + (g.clock.diff() > args.gap_us).cumsum()
        current = pd.DataFrame({"stock_id": g.stock_id, "rank": np.arange(1, len(g) + 1),
                                "batch": batch}).set_index("stock_id")
        members.append(current.assign(file=path.name, time=time))
        if reference is None:
            reference = current
            print(f"Reference: {path.name} {time}, {len(g)} stocks, {batch.iloc[-1]} batches")
            continue
        rows.append({"file": path.name, "time": time, "coverage": len(g) / total,
                     "batches": batch.iloc[-1], **score(reference, current)})
    del df

pd.concat(members).to_csv(out / "members.csv")
if rows:
    report = pd.DataFrame(rows)
    report.to_csv(out / "comparisons.csv", index=False)
    print(report.groupby("file", sort=False)[["batches", "jaccard", "inverted_groups", "split_groups"]].median())
else:
    print("Only the reference round is available. Add another trading day to compare batches.")
print(out)
