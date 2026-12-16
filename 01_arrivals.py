"""Measure stock coverage by round and plot cumulative arrivals for one round."""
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
parser.add_argument("--out", type=Path, default=Path("results"))
args = parser.parse_args()
out = args.out / args.csv.stem / "01_arrivals"
out.mkdir(parents=True, exist_ok=True)

# Rows are sorted by clock. Keep the first arrival per stock in each round.
df = pd.read_csv(
    args.csv, usecols=["clock", "time", "stock_id"],
    dtype={"clock": "int64", "time": str, "stock_id": str},
).drop_duplicates(["time", "stock_id"])

rounds = df.groupby("time", sort=False).clock.agg(stocks="size", first_us="min", last_us="max")
total = df.stock_id.nunique()
rounds["coverage"] = rounds.stocks / total
rounds["is_full"] = rounds.stocks == total
rounds["duration_us"] = rounds.last_us - rounds.first_us
rounds.to_csv(out / "rounds.csv")

time = args.time or rounds.stocks.idxmax()
g = df.loc[df.time == time].copy()
g["rank"] = np.arange(1, len(g) + 1)
g["elapsed_us"] = g.clock - g.clock.iloc[0]
g.to_csv(out / "arrivals.csv", index=False)

fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
ax.step(g.elapsed_us, g["rank"], where="post", color="#126b84")
ax.set(title=f"{time}   |   {len(g):,} / {total:,} stocks",
       xlabel="Time from first arrival (µs)", ylabel="Cumulative stocks")
ax.grid(alpha=0.2)
fig.savefig(out / "arrivals.png", dpi=180)
print(f"{total} stocks, {len(rounds)} rounds, {rounds.is_full.sum()} full")
print(f"{time}: {len(g)} stocks in {g.elapsed_us.iloc[-1]} µs  ->  {out}")
