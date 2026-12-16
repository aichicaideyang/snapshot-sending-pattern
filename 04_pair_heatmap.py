"""Measure how often stock pairs appear together, arrive in a given order, or arrive consecutively."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv", type=Path, help="Raw CSV for one trading day")
parser.add_argument("--session", choices=["full", "am", "pm", "continuous", "all"], default="full")
parser.add_argument("--min-common", type=int, default=2, help="Minimum shared rounds per displayed pair")
parser.add_argument("--out", type=Path, default=Path("results"))
args = parser.parse_args()
out = args.out / args.csv.stem / "04_pair_heatmap" / args.session
out.mkdir(parents=True, exist_ok=True)

# Rows are sorted by clock. Keep the first arrival per stock in each round.
df = pd.read_csv(
    args.csv, usecols=["clock", "time", "stock_id"],
    dtype={"clock": "int64", "time": str, "stock_id": str},
).drop_duplicates(["time", "stock_id"])

# Use the earliest round with maximum coverage to order both axes across sessions.
sizes = df.groupby("time", sort=False).size()
ref = sizes.idxmax()
stocks = pd.Index(df.loc[df.time == ref, "stock_id"])
stocks = stocks.union(pd.Index(df.stock_id.unique()), sort=False)
n = len(stocks)
am = (df.time >= "09:30:00.000") & (df.time < "11:30:00.000")
pm = (df.time >= "13:00:00.000") & (df.time < "14:57:00.000")
full = sizes.index[sizes == n]
if args.session == "full":
    df = df[df.time.isin(full)]
elif args.session != "all":
    df = df[{"am": am, "pm": pm, "continuous": am | pm}[args.session]]
if df.empty:
    raise SystemExit("No rounds in the selected session. Try --session continuous or --session all.")

# Missing ranks are NaN, so absent stocks contribute to neither order count.
before = np.zeros((n, n), dtype=np.uint32)
adjacent = np.zeros_like(before)
gap_sum = np.zeros((n, n), dtype=np.int64)
pos = np.empty(n, dtype=np.float32)
rounds = df.groupby("time", sort=False)
for _, g in rounds:
    ids = stocks.get_indexer(g.stock_id)
    pos.fill(np.nan)
    pos[ids] = np.arange(len(ids))
    before += pos[:, None] < pos[None, :]
    adjacent[ids[:-1], ids[1:]] += 1
    gap_sum[ids[:-1], ids[1:]] += np.diff(g.clock.to_numpy())

common = before + before.T
neighbors = adjacent + adjacent.T


def ratio(num, den):
    result = np.full(den.shape, np.nan, dtype=np.float32)
    return np.divide(num, den, out=result, where=den > 0)


prob = ratio(before, common)
stability = np.abs(2 * prob - 1)
adj_prob = ratio(neighbors, common)
mean_gap = ratio(gap_sum + gap_sum.T, neighbors)
np.savez_compressed(out / "pairs.npz", stock_id=stocks.to_numpy(dtype=str), common=common,
                    p_before=prob, stability=stability, p_adjacent=adj_prob, adjacent_gap_us=mean_gap)
pd.DataFrame({
    "rank": np.arange(1, n), "stock_a": stocks[:-1], "stock_b": stocks[1:],
    "common": common.diagonal(1), "p_before": prob.diagonal(1),
    "stability": stability.diagonal(1), "p_adjacent": adj_prob.diagonal(1),
    "adjacent_gap_us": mean_gap.diagonal(1),
}).to_csv(out / "reference_neighbors.csv", index=False)

for name, matrix, palette in [("stability", stability, "Blues"), ("p_before", prob, "RdBu_r")]:
    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    cmap = plt.get_cmap(palette).with_extremes(bad="#bdbdbd")
    data = np.ma.masked_where(common < args.min_common, matrix)
    image = ax.imshow(data, cmap=cmap, vmin=0, vmax=1, interpolation="nearest",
                      extent=(0.5, n + 0.5, n + 0.5, 0.5))
    ax.set(title=f"{args.session}   |   {len(rounds)} rounds   |   min. common = {args.min_common}",
           xlabel=f"Stock B index (reference {ref})", ylabel="Stock A index")
    label = "Order stability" if name == "stability" else "P(A before B | both observed)"
    fig.colorbar(image, ax=ax, label=label, shrink=0.8)
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
print(f"{n} stocks, {len(rounds)} rounds, reference {ref}  ->  {out}")
