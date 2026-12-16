"""Plot gaps between arrivals and compare batch counts across gap thresholds."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv", type=Path, help="Raw CSV for one trading day")
parser.add_argument("--time", help="Round time, e.g. 09:30:00.000 (default: first round with most stocks)")
parser.add_argument("--gap-us", type=float, default=100, help="Gap threshold in microseconds (default: 100)")
parser.add_argument("--out", type=Path, default=Path("results"))
args = parser.parse_args()
out = args.out / args.csv.stem / "02_gaps"
out.mkdir(parents=True, exist_ok=True)

# Rows are sorted by clock. Keep the first arrival per stock in each round.
df = pd.read_csv(
    args.csv, usecols=["clock", "time", "stock_id"],
    dtype={"clock": "int64", "time": str, "stock_id": str},
).drop_duplicates(["time", "stock_id"])

sizes = df.groupby("time", sort=False).size()
time = args.time or sizes.idxmax()
g = df.loc[df.time == time].copy().reset_index(drop=True)
g["rank"] = np.arange(1, len(g) + 1)
g["prev_stock"] = g.stock_id.shift()
g["gap_us"] = g.clock.diff().astype("Int64")
g["batch"] = 1 + g.gap_us.gt(args.gap_us).fillna(False).astype(int).cumsum()
g.to_csv(out / "gaps.csv", index=False)

# Compute gaps within each round so the first arrival has no preceding gap.
gaps = df.groupby("time", sort=False).clock.diff()
counts = sizes.to_frame("stocks")
counts["is_full"] = sizes == df.stock_id.nunique()
for threshold in sorted({10, 25, 50, 100, 200, 500, 1000, args.gap_us}):
    counts[f"batches_{threshold:g}us"] = 1 + gaps.gt(threshold).groupby(df.time, sort=False).sum()
counts.to_csv(out / "batch_counts.csv")

fig, (ax, hist) = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
fig.suptitle(f"{time}   |   {len(g):,} stocks   |   {g.batch.iloc[-1]} candidate batches")
gap = g.gap_us.iloc[1:].to_numpy(dtype=np.int64)
ax.vlines(g["rank"].iloc[1:], 0, gap, color="#126b84", linewidth=0.8)
ax.axhline(args.gap_us, color="#bc532b", ls="--", label=f"Gap > {args.gap_us:g} µs")
ax.set(xlabel="Arrival rank", ylabel="Gap to previous stock (µs)")
ax.legend()
if len(gap):
    edges = np.geomspace(0.9, gap.max() + 1, 55)
    hist.hist(gap, bins=edges, color="#126b84", log=True)
hist.axvline(args.gap_us, color="#bc532b", ls="--")
hist.set(xscale="log", xlabel="Gap (µs, log scale)", ylabel="Count (log scale)")
fig.savefig(out / "gaps.png", dpi=180)
print(counts.loc[[time]].to_string())
print(g.iloc[1:].nlargest(10, "gap_us")[["rank", "prev_stock", "stock_id", "gap_us"]].to_string(index=False))
print(out)
