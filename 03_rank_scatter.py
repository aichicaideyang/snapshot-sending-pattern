"""Compare arrival ranks for stocks in both rounds and check the order across all full rounds."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv", type=Path, help="Raw CSV for one trading day")
parser.add_argument("--times", nargs=2, metavar=("FIRST", "SECOND"), help="Two round times to compare")
parser.add_argument("--out", type=Path, default=Path("results"))
args = parser.parse_args()
out = args.out / args.csv.stem / "03_rank_scatter"
out.mkdir(parents=True, exist_ok=True)

# Rows are sorted by clock. Keep the first arrival per stock in each round.
df = pd.read_csv(
    args.csv, usecols=["clock", "time", "stock_id"],
    dtype={"clock": "int64", "time": str, "stock_id": str},
).drop_duplicates(["time", "stock_id"])

sizes = df.groupby("time", sort=False).size()
full = sizes.index[sizes == df.stock_id.nunique()]
if args.times:
    first, second = args.times
elif len(full) >= 2:
    first, second = full[:2]
else:
    first, second = sizes.nlargest(2).index
    print("Fewer than two full rounds. Comparing the two rounds with the most stocks.")

# Rank the shared stocks in their original arrival order in each round.
a = pd.Index(df.loc[df.time == first, "stock_id"])
b = pd.Index(df.loc[df.time == second, "stock_id"])
a = a[a.isin(b)]
b = b[b.isin(a)]
x = np.arange(1, len(a) + 1)
y = b.get_indexer(a) + 1
pd.DataFrame({"stock_id": a, "rank_1": x, "rank_2": y, "shift": y - x}).to_csv(
    out / "rank_pairs.csv", index=False
)
inversions = np.triu(y[:, None] > y[None, :], k=1).sum()
fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
ax.plot(x, x, "--", color="0.65", linewidth=1)
ax.scatter(x, y, s=6, color="#126b84")
ax.set(aspect="equal", xlabel=f"Rank at {first}", ylabel=f"Rank at {second}",
       title=f"{len(a):,} common stocks   |   {inversions:,} inverted pairs")
fig.savefig(out / "rank_scatter.png", dpi=180)
print(f"{first} vs {second}: {len(a)} common stocks, {inversions} inverted pairs")

# Compare each full round with the first. A single descent can span many inverted pairs.
if len(full):
    ref = pd.Index(df.loc[df.time == full[0], "stock_id"])
    rows = []
    for time, g in df[df.time.isin(full)].groupby("time", sort=False):
        pos = ref.get_indexer(g.stock_id)
        moved = np.count_nonzero(pos != np.arange(len(pos)))
        descents = np.count_nonzero(np.diff(pos) < 0)
        rows.append((time, moved, descents, descents + 1))
    report = pd.DataFrame(rows, columns=["time", "moved_stocks", "descents", "runs"])
    report.to_csv(out / "full_order.csv", index=False)
    print(f"Reference {full[0]}: {(report.moved_stocks == 0).sum()} / {len(full)} match (incl. reference)")
    print("runs summary:")
    print(report["runs"].describe().to_string())
    print("runs distribution:")
    print(report["runs"].value_counts().sort_index().to_string())
    print("descents summary:")
    print(report["descents"].describe().to_string())
    print("moved_stocks summary:")
    print(report["moved_stocks"].describe().to_string())
print(out)
